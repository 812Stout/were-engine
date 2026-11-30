// Volumetric clouds: density field and lighting (included after weather_common.glsl).
//
// Density = weather map (where clouds are, how tall each cell grows) x height profile
//           x base shape noise (Perlin-Worley, low-frequency Worley fBm) eroded by detail
//           noise (Worley fBm: wispy at the base, inverted - billowy, "cauliflower" - higher up).
// This is the layered noise model of Schneider ("The Real-time Volumetric Cloudscapes of Horizon
// Zero Dawn", 2015 / "Nubis", 2017), with a weather map extended for convective towers: cells of
// a Worley field grow to individual heights, grouped by a large-scale cluster field, so a
// cumulonimbus preset produces walls of towers of different heights rather than one layer.
//
// Lighting per sample (Hillaire 2016, "Physically Based Sky, Atmosphere and Cloud Rendering"):
//   sun    sunlight that reached the sample through the AIR (transmittance LUT at the sample's
//          altitude: low parts of a cloud at sunset get deep orange light, tall tops stay golden)
//          x Beer-Lambert transmittance through the CLOUD towards the sun: an explicit cone march
//            near the sample (45 m doubling segments, ~3-11 km) and, for the rest of the path
//            through the layer - up to hundreds of kilometres when the sun is low - the
//            statistical transmittance of the measured cloud field (cloud_layer.comp, Markov
//            mixture of cloud and gaps). Without it a 6 am sun shone under any storm deck as soon
//            as the first ~3 km towards it had a gap: the "golden storm" bug.
//          x dual-lobe Henyey-Greenstein phase (strong forward peak: silver linings near the sun)
//          with the multiple-scattering approximation of Wrenninge et al. (4 octaves: each
//          octave scatters less, is extinguished less and is less forward-peaked). The far-field
//          transmittance applies to every octave unscaled: distant clouds block the beam itself.
//   diffuse  the light a cloud layer diffuses downwards (and the ground reflects back up), from
//          two-stream / diffusion theory: sky light and sunlight entering at the layer top,
//          transmitted 1 / (1 + 3/4 (1 - g) tau) through the optical depth tau above the sample
//          (the larger of the layer's mean and the sample's own column). Deep in a deck and at its
//          base this is the only light left - grey-blue at dawn, dim under a storm - and it is
//          what lights the ground below (the sky cube sees the deck base).
//   lightning  an isotropic flash source inside the cloud deck.
// Integration: energy-conserving analytic integral of in-scattering over each step (Hillaire).

#ifndef CLOUDS_GLSL
#define CLOUDS_GLSL

// Horizontal cloud-space position (metres) of a planet-frame point: the camera's world position
// plus the wind drift, so clouds stay fixed in the world and move with the wind.
vec2 cloudSpace(vec3 p) {
    return p.xz + weather.cameraPosition.xz / weather.cameraPosition.w - weather.cloudMotion.xy;
}

float cloudAltitude(vec3 p) { return length(p) - kPlanetRadius; }

// Weather maps (weather_map.comp): map 1 R presence, G cloud top (fraction of the layer),
// B anvil, A per-cell random; map 2 R cloud base (fraction of the layer), G local cloud type,
// B density multiplier, A erosion multiplier. 1024^2 windows of 160 km around the camera.
layout(set = WEATHER_SET, binding = 9) uniform sampler2D weatherMap2;
const float kWeatherMapExtent = 160000.0;

vec2 weatherMapUv(vec2 q) {
    // weather.shadowMap.xy holds the (snapped) map centre in cloud space for both maps.
    return (q - weather.shadowMap.xy) / kWeatherMapExtent + 0.5;
}

vec4 sampleWeatherMap(vec2 q) {
    vec2 uv = weatherMapUv(q);
    vec4 w = textureLod(weatherMap, uv, 0.0);
    // Fade out towards the window border (beyond ~70 km clouds are lost in the haze anyway).
    float edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0;
    w.r *= 1.0 - smoothstep(0.82, 0.98, edge);
    return w;
}

// Local cloud family weights from the local type (weather_map.comp uses the same thresholds).
vec3 cloudFamilies(float localType) {
    float st = 1.0 - smoothstep(0.1, 0.28, localType);
    float cu = smoothstep(0.38, 0.55, localType);
    return vec3(st, max(1.0 - st - cu, 0.0), cu); // stratus, stratocumulus, cumulus
}

// Vertical profile within a column (x = 0 at the cloud base .. 1 at its top).
float cloudProfile(float x, vec3 families) {
    // Cumulus: a flat, sharp base (the lifting condensation level), full body, rounded top.
    float cu = smoothstep(0.0, 0.06, x) * (1.0 - smoothstep(0.62, 1.0, x));
    // Stratocumulus: flat base, lumpy top (from the erosion), a shallow body.
    float sc = smoothstep(0.0, 0.08, x) * (1.0 - smoothstep(0.5, 1.0, x));
    // Stratus: a thin sheet, soft top and bottom.
    float st = smoothstep(0.0, 0.2, x) * (1.0 - smoothstep(0.45, 1.0, x));
    return families.x * st + families.y * sc + families.z * cu;
}

struct CloudSample {
    float density;  // 0..~1 (multiply by the extinction coefficient)
    float hf;       // height fraction within the cloud column
    float above;    // metres of this cloud column above the sample
    float below;    // metres of this cloud column below the sample
};

// lod: 0 full detail, 1 no detail erosion (light march / empty-space skipping / shadow map).
CloudSample cloudDensity(vec3 p, int lod) {
    CloudSample s;
    s.density = 0.0;
    s.hf = 0.0;
    s.above = 0.0;
    s.below = 0.0;
    float base = weather.cloudLayer.x, top = weather.cloudLayer.y;
    float h = cloudAltitude(p);
    float hf = (h - base) / (top - base);
    if (hf <= 0.0 || hf >= 1.0) return s;

    vec2 q = cloudSpace(p);
    vec4 wm = sampleWeatherMap(q);
    float presence = wm.r;
    if (presence <= 0.002) return s;
    vec4 wb = textureLod(weatherMap2, weatherMapUv(q), 0.0);

    // This column's cloud: its own base and top (fractions of the layer) and family.
    float columnBase = wb.r;
    float columnTop = max(wm.g, columnBase + 0.03);
    float x = (hf - columnBase) / max(columnTop - columnBase, 0.02);
    // Anvil: the tallest cumulonimbus towers spread out under the tropopause (top of the layer).
    float anvil = weather.cloudShape.w * wm.b * smoothstep(0.78, 0.95, hf) * (1.0 - smoothstep(0.97, 1.0, hf));
    if ((x <= 0.0 || x >= 1.0) && anvil <= 0.0) return s;
    vec3 families = cloudFamilies(wb.g);
    float profile = x > 0.0 && x < 1.0 ? cloudProfile(x, families) : 0.0;
    // Kept below saturation: with full coverage the shape noise could not carve the boundary and
    // clouds would be smooth extrusions of the weather map. Fill factor: cumulus ~0.56 (lobes with
    // gaps) to 0.74 (cumulonimbus cores), stratocumulus 0.7, stratus 0.8, and a near-solid deck as
    // the overall coverage approaches overcast.
    float fill = families.x * 0.8 + families.y * 0.7 + families.z * mix(0.56, 0.74, smoothstep(0.6, 1.0, wb.g));
    fill = max(fill, mix(0.56, 0.9, smoothstep(0.8, 1.0, weather.cloudLayer.z)));
    float coverage = max(presence * profile, anvil * 0.85) * fill;
    if (coverage <= 0.002) return s;

    // Wind shear: towers lean downwind with height.
    float dirRad = atan(weather.wind.x, weather.wind.y);
    vec2 shear = vec2(sin(dirRad), cos(dirRad)) * (hf * (top - base) * 0.12);
    float scale = max(weather.cloudMotion.w, 0.2);
    // Stratiform clouds are wider than tall: their shape noise is stretched horizontally.
    float stretch = 1.0 + 0.6 * families.x + 0.3 * families.y;
    vec3 shapePos = vec3((q + shear) / stretch, h) / (4200.0 * scale);
    // Slow evolution: the noise field drifts slightly against the wind and rises (convection).
    shapePos += vec3(0.013, 0.021 + 0.03 * weather.cloudShape.y, -0.009) * weather.cloudMotion.z + wm.a * 0.37;
    vec4 n = textureLod(shapeNoise, shapePos, 0.0);
    // Noise channels are standardised (mean 0.5, std 0.2): the shape value is a billowy field
    // with known statistics, and 1 - coverage is the fill threshold.
    float lowFbm = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
    float shape = wSaturate(n.r * 0.75 + lowFbm * 0.25);
    float cloud = wSaturate(wRemap(shape, 1.0 - coverage, 1.0, 0.0, 1.0)) * coverage;
    if (cloud <= 0.0) return s;

    float xc = wSaturate(x);
    if (lod == 0) {
        vec3 detailPos = vec3(q + shear * 1.3, h) / (520.0 * mix(1.0, scale, 0.5));
        detailPos += vec3(0.11, 0.17 + 0.2 * weather.cloudShape.y, 0.05) * weather.cloudMotion.z * 3.0;
        vec3 d = textureLod(detailNoise, detailPos, 0.0).rgb;
        float detail = d.r * 0.625 + d.g * 0.25 + d.b * 0.125;
        // Wispy, torn edges low in the cloud; rounded billows (inverted Worley) higher up.
        float billow = mix(detail, 1.0 - detail, wSaturate(xc * 3.0));
        float erosion = mix(0.12, 0.5, weather.cloudShape.z) * mix(0.6, 1.0, weather.cloudShape.y) * wb.a;
        cloud = wSaturate(wRemap(cloud, billow * erosion, 1.0, 0.0, 1.0));
    }
    // Denser cores higher up in convective cells; thin at the very base.
    float gradient = mix(0.45, 1.0, smoothstep(0.0, 0.3, xc));
    s.density = cloud * gradient * wb.b * weather.cloudLayer.w;
    s.hf = xc;
    float columnMetres = max(columnTop - columnBase, 0.02) * (top - base);
    s.above = (1.0 - xc) * columnMetres;
    s.below = xc * columnMetres;
    return s;
}

// Optical depth towards the sun from p: 'steps' segments of doubling length (cone march; 6 steps
// ~2.8 km, 8 steps ~11.5 km). farTransmittance: the statistical transmittance of the rest of the
// path through the layer, from where the march ends (1 once it has left the layer).
float cloudLightDepthDir(vec3 p, vec3 L, int light, int steps, out float farTransmittance) {
    float depth = 0.0;
    float t = 0.0;
    float segment = 45.0;
    for (int i = 0; i < steps; ++i) {
        float sample_t = t + segment * 0.5;
        CloudSample c = cloudDensity(p + L * sample_t, i < 2 ? 0 : 1);
        depth += c.density * segment;
        t += segment;
        segment *= 2.0;
    }
    float hEnd = cloudAltitude(p + L * t);
    // A path that dips below the base (light below the horizon) has left the layer: the air's
    // transmittance (celestialLightAt) handles the rest.
    farTransmittance = (hEnd < weather.cloudLayer.x && L.y < 0.0) ? 1.0 : cloudFarLightTransmittance(hEnd, light);
    return depth * weather.cloudMisc.y;
}
float cloudLightDepth(vec3 p, int steps, out float farTransmittance) {
    return cloudLightDepthDir(p, weather.sunDirection.xyz, 0, steps, farTransmittance);
}

// Diffuse light inside the cloud layer at a sample (isotropic radiance, two-stream): half the
// sphere sees the light coming down through the optical depth above (sky light on the layer top
// and the sun- and moonlight scattered out of their beams), half the light coming up through the
// depth below (reflected by the ground, and the artificial light of a city: light pollution lights
// cloud bases from below). The optical depths are the larger of the layer's area mean at this
// altitude (decks) and the sample's own column (an isolated cumulus shades its own base), the
// column's from the larger of the sample's and the measured mean in-cloud extinction (the thin
// base of a cumulus stands under a denser body). Light diffusing down a FINITE cloud also leaves
// through its sides: the downward flux of the plane-parallel solution is scaled by
// width / (width + height) of the cloud (mean cloud chord from the statistics; ~1 for a deck,
// ~0.4 for a fair-weather cumulus) - a 3D escape approximation.
float cloudBeamDiffuse(float tauAbove, float tDown, float mu0) {
    float direct = exp(-min(tauAbove / max(mu0, 0.02), 80.0));
    return max(max(direct, min(1.0, (0.5 + 0.75 * mu0) * tDown)) - direct, 0.0);
}
vec3 cloudAmbient(float h, CloudSample c) {
    vec4 stats = cloudLayerStats(h);
    float sigma = max(c.density * weather.cloudMisc.y, stats.z);
    vec3 far = cloudFarField(h);
    float tauAbove = max(far.y, sigma * c.above);
    float tauBelow = max(far.z, sigma * c.below);
    float escape = stats.y / (stats.y + c.above + c.below);
    const float g = 0.85;
    float tDown = 1.0 / (1.0 + 0.75 * (1.0 - g) * tauAbove);
    float tUp = 1.0 / (1.0 + 0.75 * (1.0 - g) * tauBelow);
    float muSun = max(weather.sunDirection.y, 0.0), muMoon = max(weather.moonDirection.y, 0.0);
    vec3 beams = weather.sunAboveClouds.rgb * (muSun * cloudBeamDiffuse(tauAbove, tDown, muSun));
    if (moonLightActive()) beams += weather.moonAboveClouds.rgb * (muMoon * cloudBeamDiffuse(tauAbove, tDown, muMoon));
    vec3 down = ((weather.skyAboveClouds.rgb + weather.moonSkyAboveClouds.rgb) * tDown + beams) * escape;
    float base = weather.cloudLayer.x;
    vec3 up = (weather.mieAbsorption.w * groundIrradianceTotal() + W_PI * artificialLightField(base)) * tUp;
    return (down + up) * (0.5 / W_PI) + lightningSkyRadiance() * 0.5;
}

// Phase function used for the sun (dual-lobe HG; g scaled per multiple-scattering octave).
float cloudPhase(float nu, float scale) {
    return mix(phaseHg(nu, -0.2 * scale), phaseHg(nu, 0.82 * scale), 0.68);
}

// Octave sum (Wrenninge et al.): octave i scatters a^i, is extinguished b^i, phase eccentricity c^i.
// A thick cloud reflects most of the light diffusely after many scattering events; with a = 0.6 /
// b = 0.4 the higher orders carry light deep into the cloud.
float cloudOctaves(float nu, float lightDepth) {
    float sum = 0.0;
    float a = 1.0, b = 1.0, g = 1.0;
    for (int i = 0; i < 4; ++i) {
        sum += a * cloudPhase(nu, g) * exp(-lightDepth * b);
        a *= 0.6;
        b *= 0.4;
        g *= 0.5;
    }
    return sum;
}

// Light i's beam scattered towards the viewer (direction -d) at a cloud sample, per unit extinction.
// Explicit cone march blended with the statistical estimate by the light's march weight (CPU:
// WeatherFrame::sunMarchWeight / moonMarchWeight). The march runs for the light that dominates at
// cloud altitude - both only in the narrow twilight band where they are comparable - so moonlit clouds
// cost no more than sunlit ones.
vec3 cloudBeamScattering(vec3 p, CloudSample c, vec3 d, int light, int lightSteps) {
    float weight = celestialMarchWeight(light);
    if (weight < 0.0) return vec3(0.0);
    vec3 E = celestialLightAt(p, light);
    if (E.r + E.g + E.b < 1e-20) return vec3(0.0);
    vec3 L = celestialDirection(light);
    float nu = dot(d, L);
    float term = 0.0;
    if (weight < 1.0) term += (1.0 - weight) * cloudOctaves(nu, 0.0) * cloudFarLightTransmittance(cloudAltitude(p), light);
    if (weight > 0.0) {
        float farT;
        float lightDepth = cloudLightDepthDir(p, L, light, lightSteps, farT);
        term += weight * cloudOctaves(nu, lightDepth) * farT;
    }
    // Powder (Schneider): the dark fringes between billows facing away from the light.
    float powder = 1.0 - exp(-c.density * weather.cloudMisc.y * 160.0);
    term *= mix(1.0, powder, weather.cloudMisc.w * 0.5 * (1.0 - wSaturate(nu)));
    return E * term;
}

// Radiance scattered towards the viewer per unit extinction at a cloud sample (multiply by sigma_s),
// for view direction d: the Sun's and the Moon's beams, diffuse light, lightning.
vec3 cloudScattering(vec3 p, CloudSample c, vec3 d, int lightSteps) {
    vec3 result = cloudBeamScattering(p, c, d, 0, lightSteps) + cloudBeamScattering(p, c, d, 1, lightSteps) + cloudAmbient(cloudAltitude(p), c);
    // Lightning: an isotropic source inside the deck.
    if (weather.lightning.w > 0.0) {
        vec3 flashPos = vec3(weather.lightning.x, kPlanetRadius + weather.lightning.y, weather.lightning.z);
        float dist = length(p - flashPos);
        result += vec3(0.75, 0.82, 1.0) * (weather.lightning.w * 900.0 * exp(-dist / 1800.0) / (4.0 * W_PI));
    }
    return result;
}

#endif // CLOUDS_GLSL
