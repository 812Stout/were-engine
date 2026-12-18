// Sky integration along a view ray (rebuilt 2026-12-02 for multiple cloud layers): the air in front of
// the clouds, every cloud layer the ray crosses (clouds + the air inside the layer), the air between
// layers, and the clear air behind the top layer, with one running transmittance - clouds are seen
// through the haze in front of them (aerial perspective) and hide the sky behind them.
//
// The clear air behind the top layer (from its exit to space) depends only on the view direction, so it
// comes from the sky-view LUT (atmo_skyview.comp) unless the reference quality is selected, in which case
// it is integrated explicitly like everything else.
//
// Crepuscular rays: air samples below / between the layers look up the cloud shadow map (optical depth of
// the layers above a point along the key light): the haze is lit only where sunlight passes between
// clouds, so shafts appear exactly where the clouds leave gaps - no screen-space effect.

#ifndef SKY_COMMON_GLSL
#define SKY_COMMON_GLSL

#include "weather_common.glsl"
#include "clouds.glsl"

// Mip level for the Milky Way map (the caller sets it: 0 for the camera's sky view, ~1.5 for the cube).
float gSkyBackgroundLod = 0.0;
// The camera's sky view needs the cloud transmittance of the whole view ray (the composite dims the Sun
// disc, the Moon and the stars by it): past the lit march's cut-off the march continues density-only.
bool gExactCloudTransmittance = false;

// Cloud shadow map (cloud_shadow.comp): channel k = optical depth along the KEY light through the layers
// k and above, for the light ray through each point of the lowest layer's base plane; weather.shadowMap.z
// metres around weather.shadowMap.xy (world ground frame). Beyond the map: the statistical value.
vec4 statisticalShadowDepths(vec3 L) {
    vec4 s = vec4(0.0);
    float acc = 0.0;
    int n = cloudLayerCount();
    for (int j = kMaxCloudLayers - 1; j >= 0; --j) {
        if (j < n) {
            acc += -log(max(layerPathTransmittance(j, vec3(0.0, kPlanetRadius + layerBase(j) + 1.0, 0.0), L), 1e-6));
        }
        s[j] = acc;
    }
    return s;
}
vec4 cloudShadowDepthsAt(vec2 q, vec3 L) {
    vec2 uv = (q - weather.shadowMap.xy) / weather.shadowMap.z + 0.5;
    float edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0;
    if (edge < 0.75) return textureLod(cloudShadowMap, uv, 0.0);
    // The outer quarter fades into the statistical value (a hard edge draws false shafts).
    vec4 statistical = statisticalShadowDepths(L);
    if (edge >= 1.0) return statistical;
    return mix(textureLod(cloudShadowMap, uv, 0.0), statistical, smoothstep(0.75, 1.0, edge));
}

// Visibility of light i (0 Sun, 1 Moon) through the clouds at a planet-frame point (1 above all layers).
// The key light uses the cloud shadow map (local shadows, crepuscular rays); the other light the
// statistical value of the layers above.
float cloudLightVisibility(vec3 p, int light) {
    int n = cloudLayerCount();
    if (n == 0) return 1.0;
    float h = cloudAltitude(p);
    if (h >= weather.cloudLayer.y) return 1.0;
    vec3 L = celestialDirection(light);
    if (light != keyLight() || (weather.flags.x & WEATHER_FLAG_SHADOW_MAP) == 0u) return otherLayersTransmittance(p, L, -1);
    // The first layer whose top is above the point.
    int k = 0;
    for (int j = 0; j < kMaxCloudLayers; ++j) {
        if (j >= n) break;
        k = j;
        if (layerTop(j) > h) break;
    }
    float sunY = max(L.y, 0.03);
    vec2 q = worldGround(p) + L.xz / sunY * (weather.cloudLayer.x - h);
    vec4 depths = cloudShadowDepthsAt(q, L);
    float upper = k + 1 < n ? depths[min(k + 1, 3)] : 0.0;
    float depth = depths[k];
    // Inside layer k only part of its column lies above the point.
    if (h > layerBase(k)) depth = upper + (depth - upper) * wSaturate((layerTop(k) - h) / max(layerTop(k) - layerBase(k), 1.0));
    return exp(-max(depth, 0.0));
}
float cloudSunVisibility(vec3 p) { return cloudLightVisibility(p, 0); }
float cloudKeyVisibility(vec3 p) { return cloudLightVisibility(p, keyLight()); }

struct SkyResult {
    vec3 radiance;
    float cloudTransmittance; // luminance transmittance of the cloud layers along the ray
    vec3 transmittance;       // total
    float cloudDistance;      // metres to the first significant cloud density (for reprojection), 0 = none
    int marchSteps;           // cloud march iterations taken (diagnostics)
};

// Integrates the air between t0 and t1 along o + d t with 'steps' jittered samples (quadratic spacing:
// more samples near the start - dense low air, nearby shafts).
void integrateAir(vec3 o, vec3 d, float t0, float t1, int steps, float jitter, inout vec3 radiance, inout vec3 transmittance) {
    if (t1 <= t0 || steps <= 0) return;
    float len = t1 - t0;
    float prev = t0;
    bool moonOn = moonLightActive();
    for (int i = 0; i < steps; ++i) {
        float f = (float(i) + jitter) / float(steps);
        float f1 = (float(i) + 1.0) / float(steps);
        float t = t0 + len * f * f;
        float tEnd = t0 + len * f1 * f1;
        float dt = tEnd - prev;
        prev = tEnd;
        vec3 p = o + d * t;
        AirSample a = airAt(length(p) - kPlanetRadius);
        vec3 S = airInscatterAll(a, p, d, cloudLightVisibility(p, 0), moonOn ? cloudLightVisibility(p, 1) : 0.0);
        vec3 Tstep = exp(-a.extinction * dt);
        radiance += transmittance * (S - S * Tstep) / max(a.extinction, vec3(1e-12));
        transmittance *= Tstep;
    }
}

// Statistical cloud medium for the part of a layer crossing beyond the explicitly marched clouds (beyond
// the weather map window / the march budget: the last fraction of a degree above the horizon, 60-200 km
// away): the measured area-mean extinction per altitude, lit by the layer's mean cloud radiance.
void integrateCloudFarField(int layer, vec3 o, vec3 d, float t0, float t1, float jitter,
                            inout vec3 radiance, inout vec3 transmittance, inout float cloudT) {
    if (t1 <= t0 || !cloudStatsValid()) return;
    const int kSteps = 6;
    float dt = (t1 - t0) / float(kSteps);
    bool moonOn = moonLightActive();
    for (int i = 0; i < kSteps; ++i) {
        vec3 p = o + d * (t0 + (float(i) + jitter) * dt);
        float h = cloudAltitude(p);
        AirSample air = airAt(h);
        vec4 stats = cloudLayerStats(layer, h);
        float sigma = stats.w;
        CloudSample c = emptyCloud();
        c.sigma = stats.z;
        c.hf = 0.5;
        vec3 cloudL = cloudAmbient(layer, p, c, d);
        for (int l = 0; l < 2; ++l) {
            if (l == 1 && !moonOn) break;
            vec3 L = celestialDirection(l);
            // Half of the cloud surface faces the light; the far field and the other layers block it.
            cloudL += celestialLightAt(p, l) * (0.5 * cloudOctaves(layer, dot(d, L), 0.0) * layerPathTransmittance(layer, p, L) *
                                               otherLayersTransmittance(p, L, layer));
        }
        vec3 S = sigma * cloudL + airInscatterAll(air, p, d, 0.0, 0.0);
        vec3 extinction = air.extinction + vec3(sigma);
        vec3 Tstep = exp(-extinction * dt);
        radiance += transmittance * (S - S * Tstep) / max(extinction, vec3(1e-12));
        transmittance *= Tstep;
        cloudT *= exp(-sigma * dt);
    }
}

// Where the sky-view LUT's segment starts along d (atmo_skyview.comp uses the same definition): the exit
// from the top cloud layer when the camera is below it and the ray goes up into the sky, else the camera.
float skyViewLutStart(vec3 o, vec3 d) {
    int n = cloudLayerCount();
    float camH = length(o) - kPlanetRadius;
    if (n == 0 || camH >= weather.cloudLayer.y) return 0.0;
    if (raySphere(o, d, kPlanetRadius).x > 0.0) return 0.0;
    return max(raySphere(o, d, kPlanetRadius + weather.cloudLayer.y).y, 0.0);
}
// Sky-view LUT texture coordinate of direction d (256 x 128): u = azimuth, v = elevation relative to the
// camera's horizon with a square-root mapping that concentrates texels at the horizon (Hillaire 2020).
vec2 skyViewUv(vec3 d, float camR) {
    float horizon = -acos(clamp(kPlanetRadius / camR, -1.0, 1.0)); // elevation of the geometric horizon
    float e = asin(clamp(d.y, -1.0, 1.0));
    float v;
    if (e >= horizon) v = 0.5 + 0.5 * sqrt(wSaturate((e - horizon) / (0.5 * W_PI - horizon)));
    else v = 0.5 - 0.5 * sqrt(wSaturate((horizon - e) / (horizon + 0.5 * W_PI)));
    float u = atan(d.x, d.z) / (2.0 * W_PI) + 0.5;
    return vec2(u, 0.5 / 128.0 + v * (127.0 / 128.0));
}

struct CloudInterval {
    float t0, t1;
    int layer;
};

// Full sky along direction d (world / planet frame, +Y up) from the camera.
// viewSteps: cloud march budget; lightSteps: cone samples towards the light; airSteps per air segment.
SkyResult renderSky(vec3 d, int viewSteps, int lightSteps, int airSteps, float jitter) {
    SkyResult result;
    result.radiance = vec3(0.0);
    result.transmittance = vec3(1.0);
    result.cloudTransmittance = 1.0;
    result.cloudDistance = 0.0;
    result.marchSteps = 0;
    bool volumetricOnly = weather.flags.w == WEATHER_DEBUG_VOLUMETRIC;

    vec3 o = planetCamera();
    float camR = length(o);
    float camH = camR - kPlanetRadius;
    vec2 atmo = raySphere(o, d, kAtmosphereTop);
    float tEnd = max(atmo.y, 0.0);
    vec2 ground = raySphere(o, d, kPlanetRadius);
    bool hitsGround = ground.x > 0.0;
    if (hitsGround) tEnd = ground.x;

    // --- the ray's intervals inside the cloud layers, sorted ----------------------------------------
    CloudInterval intervals[8];
    int count = 0;
    int n = cloudLayerCount();
    for (int j = 0; j < kMaxCloudLayers; ++j) {
        if (j >= n) break;
        float Rb = kPlanetRadius + layerBase(j), Rt = kPlanetRadius + layerTop(j);
        vec2 sb = raySphere(o, d, Rb), st = raySphere(o, d, Rt);
        if (camH < layerBase(j)) {
            if (!hitsGround && sb.y > 0.0) intervals[count++] = CloudInterval(sb.y, st.y, j);
        } else if (camH < layerTop(j)) {
            intervals[count++] = CloudInterval(0.0, sb.x > 0.0 ? sb.x : st.y, j);
        } else if (st.x > 0.0) {
            intervals[count++] = CloudInterval(st.x, sb.x > 0.0 ? sb.x : st.y, j);
            if (sb.x > 0.0 && !hitsGround && count < 8) intervals[count++] = CloudInterval(sb.y, st.y, j);
        }
    }
    for (int a = 1; a < 8; ++a) {
        if (a >= count) break;
        CloudInterval key = intervals[a];
        int b = a - 1;
        while (b >= 0 && intervals[b].t0 > key.t0) {
            intervals[b + 1] = intervals[b];
            --b;
        }
        intervals[b + 1] = key;
    }

    bool useLut = (weather.flags.x & (WEATHER_FLAG_SKY_VIEW_LUT | WEATHER_FLAG_REFERENCE)) == WEATHER_FLAG_SKY_VIEW_LUT;
    float lutStart = skyViewLutStart(o, d);
    if (count > 0 && intervals[count - 1].t1 > lutStart + 1.0) useLut = false; // clouds behind the LUT's start

    float t = 0.0;
    float cloudT = 1.0;
    int budget = viewSteps * 4;
    float stepScale = 72.0 / float(max(viewSteps, 8));
    bool stopped = false;
    bool moonOn = moonLightActive();
    for (int k = 0; k < 8; ++k) {
        if (k >= count || stopped) break;
        CloudInterval iv = intervals[k];
        int layer = iv.layer;
        float tc0 = max(iv.t0, t), tc1 = min(iv.t1, tEnd);
        if (tc1 <= tc0) continue;
        // Air in front of this layer. Crepuscular rays live in the first ~25 km: a denser sample set there.
        float tNear = min(tc0, max(t, 25000.0));
        if (t < tNear) integrateAir(o, d, t, tNear, k == 0 ? airSteps + airSteps / 2 : airSteps / 2, jitter, result.radiance, result.transmittance);
        integrateAir(o, d, max(t, tNear), tc0, airSteps / 2, jitter, result.radiance, result.transmittance);
        t = tc0;

        // Explicit marching covers the weather map window and the march budget; the rest of the crossing
        // is statistical.
        float tLayerEnd = tc1;
        float horizontal = length(d.xz);
        float tWindow = horizontal > 1e-4 ? 0.8 * 0.5 * kWeatherMapExtent / horizontal : 1e9;
        float tMarchEnd = min(tc1, min(tc0 + weather.cloudMisc.z, max(tWindow, tc0)));
        float tc = tc0 + (40.0 * stepScale) * jitter;
        int emptyRun = 0;
        gSlowCache = true;
        gSlowAge = 0;
        bool opaque = false;
        for (int i = 0; i < 1024; ++i) {
            if (budget <= 0 || tc >= tMarchEnd) break;
            --budget;
            ++result.marchSteps;
            if (opaque) {
                float dsCoarse = (40.0 + tc * 0.0025) * stepScale * 4.0;
                float sigmaC = cloudDensity(o + d * (tc + dsCoarse * 0.5), layer, 1).sigma;
                cloudT *= exp(-sigmaC * dsCoarse);
                result.transmittance *= exp(-sigmaC * dsCoarse);
                tc += dsCoarse;
                if (cloudT < 1e-7) { cloudT = 0.0; break; }
                continue;
            }
            float fine = (40.0 + tc * 0.0025) * stepScale;
            float ds = fine * (emptyRun > 2 ? 4.0 : 1.0);
            vec3 p = o + d * (tc + ds * 0.5);
            CloudSample c = cloudDensity(p, layer, emptyRun > 2 ? 1 : 0);
            AirSample a = airAt(cloudAltitude(p));
            vec3 extinction = a.extinction;
            vec3 S = vec3(0.0);
            bool inCloud = c.sigma > 0.0;
            if (inCloud && volumetricOnly) {
                c.sigma = 0.0;
                emptyRun = 0;
            }
            if (c.sigma > 0.0) {
                if (emptyRun > 2) {
                    // A coarse probe found cloud: step back and resume at full resolution (at least 7 fine
                    // steps follow before coarse stepping resumes, so the march always progresses).
                    tc = max(tc0, tc - ds);
                    emptyRun = -4;
                    continue;
                }
                emptyRun = min(emptyRun, 0);
                extinction += vec3(c.sigma);
                // Adaptive light march: samples seen through < 30 % transmittance contribute little - a shorter
                // cone (the statistical far field covers the rest of the path).
                float seen = max(result.transmittance.r, max(result.transmittance.g, result.transmittance.b));
                int steps = seen > 0.3 ? lightSteps : max(lightSteps - 2, 3);
                S += c.sigma * 0.999 * cloudScattering(p, layer, c, d, steps); // albedo of water / ice ~0.999
                gSlowAge = (gSlowAge + 1) % kSlowPeriod;
                if (result.cloudDistance == 0.0) result.cloudDistance = tc;
                cloudT *= exp(-c.sigma * ds);
            } else {
                emptyRun++;
            }
            S += inCloud ? airInscatterAll(a, p, d, 0.0, 0.0)
                         : airInscatterAll(a, p, d, cloudLightVisibility(p, 0), moonOn ? cloudLightVisibility(p, 1) : 0.0);
            vec3 Tstep = exp(-extinction * ds);
            result.radiance += result.transmittance * (S - S * Tstep) / max(extinction, vec3(1e-12));
            result.transmittance *= Tstep;
            tc += ds;
            if (max(result.transmittance.r, max(result.transmittance.g, result.transmittance.b)) < 0.003) {
                if (!gExactCloudTransmittance || cloudT < 1e-7) {
                    stopped = true;
                    break;
                }
                opaque = true;
            }
        }
        gSlowCache = false;
        if (stopped) break;
        // The rest of the crossing - beyond the window / march distance, or after the budget ran out (long grazing
        // rays inside a thin layer seen from near its altitude) - is the layer's statistical medium. (Treating a
        // budget-exhausted remainder as clear air drew hard, block-shaped steps along the horizon.)
        if (tc < tLayerEnd && !opaque && !volumetricOnly)
            integrateCloudFarField(layer, o, d, tc, tLayerEnd, jitter, result.radiance, result.transmittance, cloudT);
        else if (tc < tLayerEnd && !opaque)
            integrateAir(o, d, tc, tLayerEnd, 2, jitter, result.radiance, result.transmittance);
        t = tLayerEnd;
    }
    result.cloudTransmittance = cloudT;

    bool visible = max(result.transmittance.r, max(result.transmittance.g, result.transmittance.b)) >= 0.003;
    if (visible && !stopped) {
        if (useLut && t <= lutStart + 1.0) {
            // Air between the last layer and the LUT's start (0 when the last layer was the top one).
            if (lutStart > t) integrateAir(o, d, t, lutStart, airSteps / 2, jitter, result.radiance, result.transmittance);
            result.radiance += result.transmittance * textureLod(skyViewLut, skyViewUv(d, camR), 0.0).rgb;
            // Transmittance of the LUT's segment (for the background): ratio of the band transmittances.
            vec3 pStart = o + d * lutStart;
            float rS = length(pStart);
            vec3 tToSpace = hitsGround ? vec3(0.0) : transmittanceToSpace(rS, dot(pStart / rS, d));
            result.transmittance *= tToSpace;
        } else {
            integrateAir(o, d, t, tEnd, airSteps + (count == 0 ? airSteps : 0), jitter, result.radiance, result.transmittance);
        }
    } else if (stopped) {
        result.transmittance = vec3(0.0);
    }

    // The ground below the horizon (cube map / lighting only: the camera view has geometry there), lit by
    // the sun through the clouds and the measured sky light.
    if (hitsGround) {
        vec3 pg = o + d * ground.x;
        result.radiance += result.transmittance * (weather.ozoneAbsorption.w / W_PI) *
                           (weather.groundIrradiance.rgb * (max(weather.sunDirection.y, 0.0) * cloudLightVisibility(pg, 0)) + skyIrradianceDown());
    }
    // Beyond the atmosphere: airglow and the Milky Way / diffuse starlight, through everything in front.
    else if (weather.flags.w != WEATHER_DEBUG_SKYGLOW) {
        vec3 background = milkyWayRadiance(d, gSkyBackgroundLod);
        if (weather.flags.w == WEATHER_DEBUG_MILKY_WAY) result.radiance = vec3(0.0);
        else background += airglowRadiance(d);
        result.radiance += result.transmittance * background;
    }
    return result;
}

#endif // SKY_COMMON_GLSL
