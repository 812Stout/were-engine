// Volumetric clouds: density field and lighting of up to kMaxCloudLayers independent layers
// (included after weather_common.glsl). Rebuilt 2026-12-02 (ATMOSPHERE_OVERHAUL_REPORT.md sec. 4-5).
//
// DENSITY (per layer, weather.cloudLayers[i]):
//   weather map slice i (weather_map.comp; 160 km around the camera in the layer's own cloud space, which
//   drifts with the layer's own wind): presence, column top, column base, local cloud type
//   x vertical profile of the local family (stratus / stratocumulus-altocumulus / cumulus-cumulonimbus)
//   x 3D Perlin-Worley shape noise, ANISOTROPIC: stretched along the layer's band axis (rolls, bands and
//     streets of stratiform and altocumulus decks; isotropic for cumulus), flattened vertically for
//     stratiform families, DOMAIN-WARPED by a low-frequency vector noise (warpNoise) so that boundaries
//     are irregular instead of following the noise lattice
//   x undulating column base and top: the base of a stratocumulus / altocumulus deck is not a plane but
//     rolls hundreds of metres deep - the faces of those rolls catch the grazing twilight sun (the lit
//     salmon undersides of the reference photographs); a flat base would receive it at ~1 deg incidence
//   eroded by Worley detail noise (wispy low in a column, billowy higher up); wind shear displaces the
//     upper part of every column along the layer's shear direction.
//   Cirrus (kind 1): thin ice layer, fibrous (strongly stretched, strongly warped) noise.
//   Statistics standardised (weather_noise.comp: mean 0.5, sd 0.2) so 1 - coverage is a fill threshold.
//
// LIGHTING per sample (Hillaire 2016 / Wrenninge et al. 2013 / Jendersie & d'Eon 2023):
//   beam     light i (Sun, Moon) that reached the sample through the AIR (spectral transmittance LUT at
//            the sample's own position: the planet's shadow and the long, reddened twilight paths come
//            from there) x Beer-Lambert transmittance through the sample's own layer (explicit cone march,
//            then the statistical far field of the measured field) x the statistical transmittance of
//            every OTHER layer the ray crosses (weather_common.glsl otherLayersTransmittance: inter-layer
//            shadows) x the approximate Mie phase function of droplets, summed over multiple-scattering
//            octaves (each octave scatters a^k, is extinguished b^k, has its asymmetry scaled c^k).
//   diffuse  two-stream: the diffuse light falling onto the layer top (clear sky above + light diffused
//            by the layers above; cloud_layer.comp mode 2) and the beam converted to diffuse light inside
//            the layer, transmitted 1 / (1 + 3/4 (1 - g) tau) through the optical depth above the sample;
//            from below the light reflected by the ground and the lower layers' tops. Directional: the
//            radiance scattered towards the viewer weights the downward and upward fields with a
//            first-order phase expansion (0.5 +- 0.75 g_eff cos), so a cloud base seen from below shows
//            the forward-scattered light of the deck above it.
//   No hard-coded colours anywhere: a sunset cloud's colour is the transmittance LUT's.

#ifndef CLOUDS_GLSL
#define CLOUDS_GLSL

float cloudAltitude(vec3 p) { return length(p) - kPlanetRadius; }

// Family weights of a local cloud type: x stratus, y stratocumulus / altocumulus, z cumulus (incl. Cb), w cumulonimbus.
vec4 cloudFamilies(float t) {
    float st = 1.0 - smoothstep(0.08, 0.24, t);
    float cu = smoothstep(0.40, 0.58, t);
    return vec4(st, max(1.0 - st - cu, 0.0), cu, smoothstep(0.7, 1.0, t));
}

// Vertical profile within a column (x = 0 at its base .. 1 at its top).
float cloudProfile(float x, vec4 f) {
    float st = smoothstep(0.0, 0.25, x) * (1.0 - smoothstep(0.45, 1.0, x));
    float sc = smoothstep(0.0, 0.14, x) * (1.0 - smoothstep(0.42, 1.0, x));
    float cu = smoothstep(0.0, 0.05, x) * (1.0 - smoothstep(0.6, 1.0, x));
    return f.x * st + f.y * sc + f.z * cu;
}

struct CloudSample {
    float sigma;    // extinction coefficient (1/m)
    float hf;       // height fraction within the cloud column
    float above;    // metres of this cloud column above the sample
    float below;    // metres of this cloud column below the sample
};

CloudSample emptyCloud() {
    CloudSample s;
    s.sigma = 0.0;
    s.hf = 0.0;
    s.above = 0.0;
    s.below = 0.0;
    return s;
}

// Band frame of layer i: (along the band axis, across it) in metres.
vec2 bandFrame(int i, vec2 q) {
    vec2 axis = weather.cloudLayers[i].form.xy;
    return vec2(dot(q, axis), dot(q, vec2(-axis.y, axis.x)));
}

// lod: 0 full detail, 1 no detail erosion (light march / empty-space skipping / shadow map / statistics).
CloudSample cloudDensity(vec3 p, int i, int lod) {
    CloudSample s = emptyCloud();
    vec4 alt = weather.cloudLayers[i].altitude;
    float base = alt.x, top = alt.y;
    float h = cloudAltitude(p);
    if (h <= base || h >= top) return s;
    float thickness = top - base;
    vec4 shape = weather.cloudLayers[i].shape;
    vec4 motion = weather.cloudLayers[i].motion;
    vec4 form = weather.cloudLayers[i].form;
    vec4 mapInfo = weather.cloudLayers[i].mapInfo;
    vec4 shearDir = weather.cloudLayers[i].shearDir;

    // Wind shear: the upper part of every column is carried further along the shear direction.
    vec2 q = layerCloudSpace(p, i) + shearDir.xy * ((h - base) * mapInfo.w);
    vec4 wm = sampleWeatherMap(i, q);
    float presence = wm.r;
    if (presence <= 0.003) return s;

    vec4 fam = cloudFamilies(wm.a);
    float scale = max(motion.w, 0.2);
    float evolution = motion.z;
    vec2 bf = bandFrame(i, q);
    bool ice = mapInfo.z > 0.5;
    // Anisotropy: stratiform families follow the band axis fully, cumulus barely.
    float stretch = ice ? form.z : mix(1.0, form.z, fam.x + 0.85 * fam.y + 0.15 * fam.z);

    // Low-frequency vector noise: domain warp and the undulation of the base / top (rolls).
    vec3 warpPos = vec3(bf.x / (9000.0 * scale * stretch), h / 6000.0 + evolution * 0.004, bf.y / (9000.0 * scale));
    vec3 warp = textureLod(warpNoise, warpPos, 0.0).xyz - 0.5; // ~ +-0.5, sd ~0.15
    // Rolls: the base / top undulate at the scale of the deck's elements (~2-3 km across the bands,
    // elongated along them), so their sun-facing slopes are 10-25 deg steep - steep enough to catch a
    // grazing twilight sun that a flat base would receive at ~1 deg incidence.
    float undulation = form.w;
    vec3 rollPos = vec3(bf.x / (2600.0 * scale * sqrt(stretch)), evolution * 0.01 + 0.37 * float(i), bf.y / (2200.0 * scale));
    vec2 roll = textureLod(warpNoise, rollPos, 0.0).xy - 0.5;
    float columnBase = base + wm.b * thickness + undulation * clamp(0.5 + 2.4 * roll.x + 0.8 * warp.x, 0.0, 1.0);
    float columnTop = base + max(wm.g, wm.b + 0.04) * thickness - undulation * 0.5 * clamp(0.5 - 2.4 * roll.y, 0.0, 1.0);
    columnTop = max(columnTop, columnBase + 0.03 * thickness);
    float x = (h - columnBase) / max(columnTop - columnBase, 1.0);
    // Anvil: the towers that reach the top of the layer (tropopause) spread out beneath it.
    float anvil = shape.w * smoothstep(0.78, 0.95, (h - base) / thickness) * (1.0 - smoothstep(0.97, 1.0, (h - base) / thickness)) * fam.w *
                  smoothstep(0.8, 0.98, wm.g);
    if ((x <= 0.0 || x >= 1.0) && anvil <= 0.0) return s;
    float xc = wSaturate(x);

    float coverage;
    float cloud;
    if (ice) {
        // Cirrus: fibrous ice. Very strong stretch along the band axis and a strong warp (hooks).
        float profile = smoothstep(0.0, 0.3, xc) * (1.0 - smoothstep(0.55, 1.0, xc));
        coverage = presence * profile;
        if (coverage <= 0.003) return s;
        vec3 fp = vec3(bf.x / (6000.0 * scale * stretch), h / 1500.0, bf.y / (1800.0 * scale)) + warp * 0.9;
        fp += vec3(0.011, 0.0, -0.007) * evolution;
        vec4 n = textureLod(shapeNoise, fp, 0.0);
        float fibre = n.g * 0.5 + n.b * 0.3 + n.a * 0.2;
        cloud = wSaturate(wRemap(fibre, 1.0 - coverage, 1.0, 0.0, 1.0)) * coverage;
    } else {
        float profile = (x > 0.0 && x < 1.0) ? cloudProfile(x, fam) : 0.0;
        // Fill factor: lobed cumulus leave gaps in their footprint, decks less so; overcast closes.
        float fill = fam.x * 0.82 + fam.y * 0.72 + fam.z * mix(0.56, 0.74, fam.w);
        fill = max(fill, mix(0.56, 0.9, smoothstep(0.8, 1.0, alt.z)));
        coverage = max(presence * profile, anvil * 0.85) * fill;
        if (coverage <= 0.003) return s;
        // Shape noise: horizontal scale ~4.2 km x layer scale, stretched along the bands; stratiform
        // families have a finer vertical structure (layers are wider than tall).
        float vertical = mix(0.35, 1.0, fam.z);
        vec3 sp = vec3(bf.x / (4200.0 * scale * stretch), h / (4200.0 * scale * vertical), bf.y / (4200.0 * scale));
        sp += warp * 0.55; // domain warp (in noise periods): irregular, flowing boundaries
        sp += vec3(0.013, 0.021 + 0.03 * shape.y, -0.009) * evolution;
        vec4 n = textureLod(shapeNoise, sp, 0.0);
        float lowFbm = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
        float shapeValue = wSaturate(n.r * 0.75 + lowFbm * 0.25);
        cloud = wSaturate(wRemap(shapeValue, 1.0 - coverage, 1.0, 0.0, 1.0)) * coverage;
    }
    if (cloud <= 0.0) return s;

    if (lod == 0) {
        float detailScale = max(shearDir.w, 100.0);
        vec3 dp = vec3(bf.x / (detailScale * sqrt(stretch)), h / (detailScale * (ice ? 0.4 : 0.8)), bf.y / detailScale);
        dp += warp * 1.7 + vec3(0.11, 0.17 + 0.2 * shape.y, 0.05) * evolution * 3.0;
        vec3 dn = textureLod(detailNoise, dp, 0.0).rgb;
        float detail = dn.r * 0.625 + dn.g * 0.25 + dn.b * 0.125;
        // Wispy, torn edges low in a column; rounded billows (inverted Worley) higher up.
        float billow = mix(detail, 1.0 - detail, wSaturate(xc * 3.0));
        float erosion = mix(0.12, 0.5, shape.z) * mix(0.75, 1.0, fam.z) * (ice ? 1.3 : 1.0);
        cloud = wSaturate(wRemap(cloud, billow * erosion, 1.0, 0.0, 1.0));
    }
    // Denser cores higher up in convective cells; thin at the very base (stratiform: uniform).
    float gradient = mix(1.0, mix(0.45, 1.0, smoothstep(0.0, 0.3, xc)), fam.z);
    s.sigma = cloud * gradient * alt.w;
    s.hf = xc;
    float columnMetres = max(columnTop - columnBase, 1.0);
    s.above = (1.0 - xc) * columnMetres;
    s.below = xc * columnMetres;
    return s;
}

// --- lighting ------------------------------------------------------------------------------------

// Slowly varying lighting terms (the large-scale far field of the beams, the other layers' shadows, the
// beam at the column base): they change over kilometres, so a camera-view march evaluates them every
// kSlowPeriod in-cloud samples and reuses them in between (gSlowCache on, gSlowAge advanced by the march;
// 2026-12-02 optimisation, ~4x fewer weather-map lookups). Other callers: always fresh.
const int kSlowPeriod = 4;
bool gSlowCache = false;
int gSlowAge = 0;
float gSlowFarT[2] = float[2](1.0, 1.0);
float gSlowOtherT[2] = float[2](1.0, 1.0);
vec3 gSlowBase[2] = vec3[2](vec3(0.0), vec3(0.0));
bool slowFresh() { return !gSlowCache || gSlowAge == 0; }

// Phase function of layer i (water droplets or ice), asymmetry scaled by 'scale'.
float cloudPhase(int i, float nu, float scale) {
    if (weather.cloudLayers[i].mapInfo.z > 0.5) return phaseIce(nu, scale);
    return phaseCloudDroplets(nu, weather.cloudLayers[i].shearDir.z, scale);
}

// Multiple-scattering octaves (Wrenninge et al. 2013; a <= b keeps it energy conserving).
float cloudOctaves(int i, float nu, float opticalDepth) {
    float sum = 0.0;
    float a = 1.0, b = 1.0, c = 1.0;
    for (int k = 0; k < 5; ++k) {
        sum += a * cloudPhase(i, nu, c) * exp(-opticalDepth * b);
        a *= 0.5;
        b *= 0.5;
        c *= 0.5;
    }
    return sum;
}

// Optical depth towards light direction L from p within layer i: 'steps' segments of doubling length
// (cone march; 6 steps ~2.8 km, 8 steps ~11.5 km). farTransmittance: the statistical transmittance of
// the rest of the path through the layer (1 once the march has left it).
float cloudLightDepth(vec3 p, int i, vec3 L, int light, int steps, out float farTransmittance) {
    float depth = 0.0;
    float t = 0.0;
    float segment = 45.0;
    for (int k = 0; k < steps; ++k) {
        CloudSample c = cloudDensity(p + L * (t + segment * 0.5), i, k < 2 ? 0 : 1);
        depth += c.sigma * segment;
        t += segment;
        segment *= 2.0;
    }
    // The rest of the path through this layer, from the large-scale distribution (incl. a far re-entry of a
    // ray that grazes under the deck towards a low sun).
    if (slowFresh()) gSlowFarT[light] = layerPathTransmittance(i, p + L * t, L);
    farTransmittance = gSlowFarT[light];
    return depth;
}

// Fraction of a beam entering at the top that leaves a cloud column of optical depth tauAbove as
// diffuse light (two-stream; mu0 = cosine of the light's zenith angle).
float cloudBeamDiffuse(float tauAbove, float tDown, float mu0) {
    float direct = exp(-min(tauAbove / max(mu0, 0.02), 80.0));
    return max(max(direct, min(1.0, (0.5 + 0.75 * mu0) * tDown)) - direct, 0.0);
}

// Diffuse light scattered towards the viewer (direction d) at a cloud sample of layer i, per unit
// extinction (see the header: two-stream, directional).
vec3 cloudAmbient(int i, vec3 p, CloudSample c, vec3 d) {
    float h = cloudAltitude(p);
    vec3 up = p / length(p);
    vec4 stats = cloudLayerStats(i, h);
    vec3 far = cloudFarField(i, h);
    float sigma = max(c.sigma, stats.z);
    float tauAbove = max(far.y, sigma * c.above);
    float tauBelow = max(far.z, sigma * c.below);
    float escape = stats.y / (stats.y + c.above + c.below);
    const float g = 0.85;
    float tDown = 1.0 / (1.0 + 0.75 * (1.0 - g) * tauAbove);
    float tUp = 1.0 / (1.0 + 0.75 * (1.0 - g) * tauBelow);
    vec3 topDiffuse, upAtBase, sunTop, moonTop;
    if (cloudStatsValid()) {
        topDiffuse = profileTexel(i, 4, 0).rgb;
        upAtBase = profileTexel(i, 4, 2).rgb;
        sunTop = profileTexel(i, 4, 3).rgb;
        moonTop = profileTexel(i, 4, 4).rgb;
    } else {
        float rTop = kPlanetRadius + layerTop(i);
        topDiffuse = clearSkyAbove(rTop, weather.sunDirection.y) * weather.solarIrradiance.rgb;
        sunTop = celestialLightAt(vec3(0.0, rTop, 0.0), 0);
        moonTop = vec3(0.0);
        upAtBase = topDiffuse * 0.3 * weather.ozoneAbsorption.w;
    }
    float muSun = max(dot(up, weather.sunDirection.xyz), 0.0);
    float muMoon = max(dot(up, weather.moonDirection.xyz), 0.0);
    vec3 down = topDiffuse * tDown + sunTop * (muSun * cloudBeamDiffuse(tauAbove, tDown, muSun));
    if (moonLightActive()) down += moonTop * (muMoon * cloudBeamDiffuse(tauAbove, tDown, muMoon));
    down *= escape;
    vec3 upward = (upAtBase + W_PI * artificialLightField(layerBase(i))) * tUp;
    // Beams entering through the BASE (a sun under the layer's local horizon, i.e. twilight): projected onto
    // the rough base (half of the roll slopes face the light: 0.5 sin(slope - elevation)) at this sample's
    // own column base - where the planet's shadow and the long reddened path are evaluated - and diffused
    // up through the optical depth below the sample (the same two-stream conversion as at the top). The
    // cone march alone carries grazing light only a few metres in: the octaves attenuate along kilometres
    // of deck, while real light diffuses ~a transport mean free path (~100 m) into every lit roll.
    float slope = atan(2.0 * weather.cloudLayers[i].form.w / (2400.0 * max(weather.cloudLayers[i].motion.w, 0.2))) + 0.1;
    vec3 basePoint = p - up * c.below;
    for (int l = 0; l < 2; ++l) {
        if (l == 1 && !moonLightActive()) break;
        vec3 L = celestialDirection(l);
        float muL = dot(up, L);
        float muEff = 0.5 * max(sin(slope - asin(clamp(muL, -1.0, 1.0))), 0.0);
        if (muEff <= 1e-4) continue;
        // Blocked by this layer itself when the light comes from above the base (it would cross the deck)
        // and by the other layers on its way. Slowly varying: cached along a camera march.
        if (slowFresh()) {
            vec3 E = celestialLightAt(basePoint, l);
            gSlowBase[l] = E.r + E.g + E.b < 1e-20 ? vec3(0.0)
                                                   : E * (layerPathTransmittance(i, basePoint - up * 2.0, L) * otherLayersTransmittance(basePoint, L, i));
        }
        upward += gSlowBase[l] * (muEff * cloudBeamDiffuse(tauBelow, tUp, muEff));
    }
    // Directional weighting (first-order phase expansion, g_eff = 0.5 for diffuse light in cloud).
    float vy = dot(d, up);
    vec3 result = down * ((0.5 + 0.375 * vy) / W_PI) + upward * ((0.5 - 0.375 * vy) / W_PI);
    return result + lightningSkyRadiance() * 0.5;
}

// Light i's beam scattered towards the viewer at a cloud sample of layer i, per unit extinction: the
// explicit cone march blended with the statistical estimate by the light's march weight (CPU), times
// the transmittance of the other layers.
vec3 cloudBeamScattering(vec3 p, int layer, CloudSample c, vec3 d, int light, int lightSteps) {
    float weight = celestialMarchWeight(light);
    if (weight < 0.0) return vec3(0.0);
    vec3 E = celestialLightAt(p, light);
    if (E.r + E.g + E.b < 1e-20) return vec3(0.0);
    vec3 L = celestialDirection(light);
    float nu = dot(d, L);
    float term = 0.0;
    if (weight < 1.0) term += (1.0 - weight) * cloudOctaves(layer, nu, 0.0) * layerPathTransmittance(layer, p, L);
    if (weight > 0.0) {
        float farT;
        float depth = cloudLightDepth(p, layer, L, light, lightSteps, farT);
        term += weight * cloudOctaves(layer, nu, depth) * farT;
    }
    if (term <= 0.0) return vec3(0.0);
    if (slowFresh()) gSlowOtherT[light] = otherLayersTransmittance(p, L, layer);
    return E * (term * gSlowOtherT[light]);
}

// Radiance scattered towards the viewer per unit extinction at a cloud sample (multiply by sigma_s).
vec3 cloudScattering(vec3 p, int layer, CloudSample c, vec3 d, int lightSteps) {
    // Diagnostic views 'direct' / 'indirect' apply to the clouds too: beams only / diffuse light only.
    bool directOnly = weather.flags.w == WEATHER_DEBUG_DIRECT, indirectOnly = weather.flags.w == WEATHER_DEBUG_INDIRECT;
    vec3 result = vec3(0.0);
    if (!indirectOnly) result += cloudBeamScattering(p, layer, c, d, 0, lightSteps) + cloudBeamScattering(p, layer, c, d, 1, lightSteps);
    if (!directOnly) result += cloudAmbient(layer, p, c, d);
    if (weather.lightning.w > 0.0) {
        vec3 flashPos = vec3(weather.lightning.x, kPlanetRadius + weather.lightning.y, weather.lightning.z);
        float dist = length(p - flashPos);
        result += vec3(0.75, 0.82, 1.0) * (weather.lightning.w * 900.0 * exp(-dist / 1800.0) / (4.0 * W_PI));
    }
    return result;
}

#endif // CLOUDS_GLSL
