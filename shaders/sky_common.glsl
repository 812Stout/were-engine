// Sky integration along a view ray: air in front of the clouds, the cloud layer (clouds + air),
// and the air behind it, in that order, with one running transmittance - so clouds are seen
// through the haze in front of them (aerial perspective) and hide the sky behind them.
//
// Crepuscular rays: air samples below the cloud deck look up the cloud shadow map (optical depth
// of the cloud layer along the sun direction): the haze is lit only where sunlight passes
// between clouds, so shafts appear exactly where the clouds leave gaps - no screen-space effect.

#ifndef SKY_COMMON_GLSL
#define SKY_COMMON_GLSL

#include "weather_common.glsl"
#include "clouds.glsl"

// Mip level for the Milky Way map (the caller sets it: 0 for the camera's sky view, ~1 for the cube).
float gSkyBackgroundLod = 0.0;
// The camera's sky view needs the cloud transmittance of the whole view ray (SkyResult.cloudTransmittance):
// the composite dims the Sun disc (~3e5 x the sky's radiance), the Moon and the stars by it. The lit march
// stops once the ray is 99.7 % opaque (the rest of its radiance is negligible), which left the transmittance
// at ~0.003 - enough for the Sun to shine through a rain deck of optical depth 56 as a white dot
// (RENDERING_REGRESSION_RECOVERY.md, S1). With this flag the march continues density-only (coarse steps, no
// lighting, base shape) until the cloud transmittance is below 1e-7 or the ray leaves the layer. The cube
// (lighting only) does not need it.
bool gExactCloudTransmittance = false;

// Cloud shadow map: optical depth through the cloud layer above a point, along the KEY light (the Sun
// by day, the Moon by night). Covers weather.shadowMap.z metres around weather.shadowMap.xy (cloud space).
float cloudShadowDepthAt(vec2 q) {
    vec2 uv = (q - weather.shadowMap.xy) / weather.shadowMap.z + 0.5;
    // Beyond the map: the average optical depth of the sky (keeps distant haze plausible). The
    // outer quarter of the map fades into it - a hard edge would draw straight bright bands
    // (false shafts) into the haze.
    float average = -log(max(regionalLightVisibility(keyLight()), 1e-6));
    float edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0;
    if (edge >= 1.0) return average;
    return mix(textureLod(cloudShadowMap, uv, 0.0).r, average, smoothstep(0.75, 1.0, edge));
}

// Visibility of light i (0 Sun, 1 Moon) through the clouds at a planet-frame point (1 above the
// deck). The key light uses the cloud shadow map (local cloud shadows, crepuscular rays); the other
// light the statistical regional value (it is the weaker one by definition).
float cloudLightVisibility(vec3 p, int light);
float cloudSunVisibility(vec3 p) { return cloudLightVisibility(p, 0); }
float cloudKeyVisibility(vec3 p) { return cloudLightVisibility(p, keyLight()); }
float cloudLightVisibility(vec3 p, int light) {
    float h = cloudAltitude(p);
    float base = weather.cloudLayer.x, top = weather.cloudLayer.y;
    if (h >= top) return 1.0;
    if (light != keyLight()) return h > base ? cloudFarLightTransmittance(h, light) : regionalLightVisibility(light);
    if ((weather.flags.x & WEATHER_FLAG_SHADOW_MAP) == 0u) return 1.0;
    vec3 L = celestialDirection(light);
    float sunY = max(L.y, 0.03);
    // Project along the sun onto the cloud base (the map stores, per base point, the optical depth
    // along the sun ray that starts there). Below the base: up towards the sun; inside the layer:
    // back down to the base point whose sun ray passes through p. The first version looked up
    // points inside the layer at their own column - so a gap in the map lit a VERTICAL column of
    // air up to the layer top (up to 8-12 km tall): the bright, narrow "waterfall" streaks between
    // clouds. Shafts follow the sun direction now.
    vec2 q = cloudSpace(p) + L.xz / sunY * (base - h);
    float depth = cloudShadowDepthAt(q);
    // Inside the layer only part of the column is above the point.
    if (h > base) depth *= wSaturate((top - h) / (top - base));
    return exp(-depth);
}

// Statistical cloud medium for the part of a view ray that crosses the cloud layer beyond the
// explicitly ray-marched clouds (beyond the weather map window / the march budget: the last
// fraction of a degree above the horizon, 60-200 km away). Atomic mix of the measured area-mean
// extinction per altitude (at these path lengths broken clouds overlap into a wall anyway); the
// source is the layer's mean cloud radiance: the sunlit share of the cloud surface (beam
// transmittance of the far field x 1/2 for the faces turned away) with the octave phase sum, plus
// the diffuse light of cloudAmbient(). Without it the explicit clouds ended at the window and a
// clear band of sky - sunlit at dawn - opened along the horizon under any deck.
void integrateCloudFarField(vec3 o, vec3 d, float t0, float t1, float jitter, float nu, vec3 hazeAmbient,
                            inout vec3 radiance, inout vec3 transmittance, inout float cloudT) {
    if (t1 <= t0 || !cloudStatsValid()) return;
    const int kSteps = 6;
    float dt = (t1 - t0) / float(kSteps);
    float octaves = cloudOctaves(nu, 0.0);
    bool moonOn = moonLightActive();
    float moonOctaves = moonOn ? cloudOctaves(dot(d, weather.moonDirection.xyz), 0.0) : 0.0;
    for (int i = 0; i < kSteps; ++i) {
        vec3 p = o + d * (t0 + (float(i) + jitter) * dt);
        float h = cloudAltitude(p);
        AirSample air = airAt(h);
        vec4 stats = cloudLayerStats(h);
        float sigma = stats.w;
        CloudSample c;
        c.density = stats.z / max(weather.cloudMisc.y, 1e-6);
        c.hf = 0.5;
        c.above = 0.0;
        c.below = 0.0;
        vec3 cloudL = celestialLightAt(p, 0) * (0.5 * octaves * cloudFarLightTransmittance(h, 0)) + cloudAmbient(h, c);
        if (moonOn) cloudL += celestialLightAt(p, 1) * (0.5 * moonOctaves * cloudFarLightTransmittance(h, 1));
        vec3 S = sigma * 0.99 * cloudL + airInscatterAll(air, p, d, 0.0, 0.0, hazeAmbient);
        vec3 extinction = air.extinction + vec3(sigma);
        vec3 Tstep = exp(-extinction * dt);
        radiance += transmittance * (S - S * Tstep) / max(extinction, vec3(1e-9));
        transmittance *= Tstep;
        cloudT *= exp(-sigma * dt);
    }
}

struct SkyResult {
    vec3 radiance;
    float cloudTransmittance; // luminance transmittance of the cloud layer along the ray
    vec3 transmittance;       // total
    float cloudDistance;      // metres to the first significant cloud density (for reprojection), 0 = none
    int marchSteps;           // cloud march iterations taken (diagnostics)
};

// Integrates the air between t0 and t1 along o + d t with 'steps' jittered samples.
void integrateAir(vec3 o, vec3 d, float t0, float t1, int steps, float jitter, float nu, vec3 ambient,
                  inout vec3 radiance, inout vec3 transmittance) {
    if (t1 <= t0) return;
    float len = t1 - t0;
    float prev = t0;
    for (int i = 0; i < steps; ++i) {
        // Quadratic distribution: more samples near the start (dense low air, nearby shafts).
        float f = (float(i) + jitter) / float(steps);
        float f1 = (float(i) + 1.0) / float(steps);
        float t = t0 + len * f * f;
        float tEnd = t0 + len * f1 * f1;
        float dt = tEnd - prev;
        prev = tEnd;
        vec3 p = o + d * t;
        float h = length(p) - kPlanetRadius;
        AirSample a = airAt(h);
        vec3 S = airInscatterAll(a, p, d, cloudLightVisibility(p, 0), moonLightActive() ? cloudLightVisibility(p, 1) : 0.0, ambient);
        vec3 Tstep = exp(-a.extinction * dt);
        vec3 Sint = (S - S * Tstep) / max(a.extinction, vec3(1e-9));
        radiance += transmittance * Sint;
        transmittance *= Tstep;
    }
}

// Full sky along direction d (world / planet frame, +Y up) from the camera.
// viewSteps: cloud march budget; lightSteps: cone samples towards the sun; airSteps per segment.
SkyResult renderSky(vec3 d, int viewSteps, int lightSteps, int airSteps, float jitter) {
    SkyResult result;
    result.radiance = vec3(0.0);
    result.transmittance = vec3(1.0);
    result.cloudTransmittance = 1.0;
    result.cloudDistance = 0.0;
    result.marchSteps = 0;
    // Diagnostic view: the haze alone (clouds cast their shadows into it but are not drawn).
    bool volumetricOnly = weather.flags.w == WEATHER_DEBUG_VOLUMETRIC;

    vec3 o = planetCamera();
    float camH = length(o) - kPlanetRadius;
    float nu = dot(d, weather.sunDirection.xyz);
    // Higher-order scattering source of the haze: the rendered sky's average radiance.
    vec3 hazeAmbient = skyAverageRadiance();

    vec2 atmo = raySphere(o, d, kAtmosphereTop);
    float tEnd = max(atmo.y, 0.0);
    vec2 ground = raySphere(o, d, kPlanetRadius);
    bool hitsGround = ground.x > 0.0;
    if (hitsGround) tEnd = ground.x;

    // Cloud layer segment.
    float base = weather.cloudLayer.x, top = weather.cloudLayer.y;
    float tc0 = -1.0, tc1 = -1.0;
    if (weather.cloudLayer.z > 0.001 || weather.cloudShape.w > 0.001) {
        vec2 sb = raySphere(o, d, kPlanetRadius + base);
        vec2 st = raySphere(o, d, kPlanetRadius + top);
        if (camH < base) {
            tc0 = sb.y;
            tc1 = st.y;
            if (hitsGround) tc0 = -1.0; // looking down below the deck
        } else if (camH < top) {
            tc0 = 0.0;
            tc1 = sb.x > 0.0 ? sb.x : st.y;
        } else {
            tc0 = st.x;
            tc1 = sb.x > 0.0 ? sb.x : st.y;
        }
    }
    bool clouds = tc0 >= 0.0 && tc1 > tc0;
    // Explicit ray marching covers the weather map window (the map fades out from 0.82 of its
    // half-extent) and the march budget; the rest of the layer crossing is statistical.
    float tLayerEnd = tc1;
    if (clouds) {
        float horizontal = length(d.xz);
        float tWindow = horizontal > 1e-4 ? 0.8 * 0.5 * kWeatherMapExtent / horizontal : 1e9;
        tc1 = min(tc1, min(tc0 + weather.cloudMisc.z, max(tWindow, tc0)));
    }

    // Air below / in front of the cloud deck. Crepuscular rays live in the first ~25 km (the cloud
    // shadow map covers 40 km): that part gets its own, denser set of samples. The first version
    // spread 10 samples over the whole segment - up to 140 km for a horizontal ray - so one
    // sample's shadow-map lookup stood for kilometres of haze, and shafts broke into fragments
    // with abrupt brightness steps (measured with weather_preview --reconstruct: the cloud-shadowed
    // haze was the largest noise source of the golden-hour sky).
    float tAir = clouds ? tc0 : tEnd;
    float tNear = min(tAir, 25000.0);
    integrateAir(o, d, 0.0, tNear, airSteps + airSteps / 2, jitter, nu, hazeAmbient, result.radiance, result.transmittance);
    integrateAir(o, d, tNear, tAir, clouds ? airSteps / 2 : airSteps, jitter, nu, hazeAmbient, result.radiance, result.transmittance);
    if (clouds) {
        // --- clouds -----------------------------------------------------------------------
        float sigmaScale = weather.cloudMisc.y;
        // Step length from the distance (a pixel covers more cloud far away), not from the length of
        // the layer crossing: billows are ~100-500 m, whatever the view angle. viewSteps scales the
        // detail; the loop is bounded (GPU watchdog safety) and empty space is crossed in coarse
        // steps without detail noise.
        float stepScale = 72.0 / float(max(viewSteps, 8));
        float t = tc0 + (40.0 * stepScale) * jitter;
        float cloudT = 1.0;
        int emptyRun = 0;
        bool opaque = false; // past the lit march's cut-off: density only (gExactCloudTransmittance)
        for (int i = 0; i < viewSteps * 4 && t < tc1; ++i) {
            if (opaque) {
                float dsCoarse = (40.0 + t * 0.0025) * stepScale * 4.0;
                float sigmaC = cloudDensity(o + d * (t + dsCoarse * 0.5), 1).density * sigmaScale;
                cloudT *= exp(-sigmaC * dsCoarse);
                result.transmittance *= exp(-sigmaC * dsCoarse);
                t += dsCoarse;
                result.marchSteps = i + 1;
                if (cloudT < 1e-7) { cloudT = 0.0; break; }
                continue;
            }
            float fine = (40.0 + t * 0.0025) * stepScale;
            float ds = fine * (emptyRun > 2 ? 4.0 : 1.0);
            vec3 p = o + d * (t + ds * 0.5);
            CloudSample c = cloudDensity(p, emptyRun > 2 ? 1 : 0);
            result.marchSteps = i + 1;
            float h = length(p) - kPlanetRadius;
            AirSample a = airAt(h);
            vec3 extinction = a.extinction;
            vec3 S = vec3(0.0);
            bool inCloud = c.density > 0.0;
            if (inCloud && volumetricOnly) {
                c.density = 0.0; // keep the coarse stepping and the shadowed haze, drop the cloud itself
                emptyRun = 0;
            }
            if (c.density > 0.0) {
                if (emptyRun > 2) {
                    // Coarse probe found cloud: step back to the start of the coarse step and resume
                    // at full resolution. At least 7 empty fine steps (more than the 4 stepped back)
                    // must follow before coarse stepping resumes, so the march always progresses
                    // even where the eroded density is zero but the coarse one is not.
                    t = max(tc0, t - ds);
                    emptyRun = -4;
                    continue;
                }
                emptyRun = min(emptyRun, 0); // inside cloud: stay at full resolution
                float sigma = c.density * sigmaScale;
                extinction += vec3(sigma);
                // Albedo ~0.99: almost all extinction is scattering.
                S += sigma * 0.99 * cloudScattering(p, c, d, lightSteps);
                if (result.cloudDistance == 0.0) result.cloudDistance = t;
                cloudT *= exp(-sigma * ds);
            } else {
                emptyRun++;
            }
            S += inCloud ? airInscatterAll(a, p, d, 0.0, 0.0, hazeAmbient)
                         : airInscatterAll(a, p, d, cloudLightVisibility(p, 0), moonLightActive() ? cloudLightVisibility(p, 1) : 0.0, hazeAmbient);
            vec3 Tstep = exp(-extinction * ds);
            vec3 Sint = (S - S * Tstep) / max(extinction, vec3(1e-9));
            result.radiance += result.transmittance * Sint;
            result.transmittance *= Tstep;
            t += ds;
            if (max(result.transmittance.r, max(result.transmittance.g, result.transmittance.b)) < 0.003) {
                if (!gExactCloudTransmittance || cloudT < 1e-7) break;
                opaque = true;
            }
        }
        bool marchedThrough = t >= tc1;
        if (marchedThrough && !volumetricOnly)
            integrateCloudFarField(o, d, tc1, tLayerEnd, jitter, nu, hazeAmbient, result.radiance, result.transmittance, cloudT);
        result.cloudTransmittance = cloudT;

        if (max(result.transmittance.r, max(result.transmittance.g, result.transmittance.b)) >= 0.003)
            integrateAir(o, d, marchedThrough ? tLayerEnd : tc1, tEnd, airSteps, jitter, nu, hazeAmbient, result.radiance, result.transmittance);
    }

    // Thin cirrus at ~9 km: a textured, sunlit veil (single scattering, forward-peaked ice).
    if (weather.cloudMisc.x > 0.001 && !hitsGround && !volumetricOnly) {
        vec2 sc = raySphere(o, d, kPlanetRadius + 9000.0);
        if (sc.y > 0.0) {
            vec3 p = o + d * sc.y;
            vec2 q = cloudSpace(p) * 0.6 + vec2(weather.cloudMotion.z * 40.0, 0.0);
            vec4 n = textureLod(shapeNoise, vec3(q / 26000.0, 0.31), 0.0);
            float streak = textureLod(detailNoise, vec3(q.x / 9000.0, q.y / 2600.0, 0.6), 0.0).r;
            float cover = wSaturate(wRemap(n.g * 0.7 + streak * 0.3, 1.0 - weather.cloudMisc.x, 1.0, 0.0, 1.0));
            float opticalDepth = cover * 0.35;
            // Ice crystals above everything: the Sun and the Moon (shadowed by the cloud layer below only
            // when the light is low enough for the beam to cross it) and the sky light from above.
            float nuMoon = dot(d, weather.moonDirection.xyz);
            vec3 L = celestialLightAt(p, 0) * (0.5 * phaseHg(nu, 0.7) + 0.5 * phaseHg(nu, 0.1)) * cloudFarLightTransmittance(9000.0, 0) +
                     (weather.skyAboveClouds.rgb + weather.moonSkyAboveClouds.rgb) * (0.5 / W_PI);
            if (moonLightActive())
                L += celestialLightAt(p, 1) * (0.5 * phaseHg(nuMoon, 0.7) + 0.5 * phaseHg(nuMoon, 0.1)) * cloudFarLightTransmittance(9000.0, 1);
            float Tc = exp(-opticalDepth);
            result.radiance += result.transmittance * L * (1.0 - Tc);
            result.transmittance *= Tc;
            result.cloudTransmittance *= Tc;
        }
    }

    // The ground below the horizon (cube map / lighting only: the camera view has geometry there),
    // lit by the sun through the clouds and the measured sky light.
    if (hitsGround) result.radiance += result.transmittance * (weather.mieAbsorption.w / W_PI) * groundIrradianceTotal();
    // Beyond the atmosphere (sky directions): airglow and the Milky Way / diffuse starlight, through
    // everything in front of them - air, haze, precipitation, clouds (result.transmittance). Catalogue
    // stars and the Moon are drawn by the composite (points / an analytic disc).
    else if (weather.flags.w != WEATHER_DEBUG_SKYGLOW) {
        vec3 background = milkyWayRadiance(d, gSkyBackgroundLod);
        if (weather.flags.w == WEATHER_DEBUG_MILKY_WAY) result.radiance = vec3(0.0);
        else background += airglowRadiance(d);
        result.radiance += result.transmittance * background;
    }
    return result;
}

#endif // SKY_COMMON_GLSL
