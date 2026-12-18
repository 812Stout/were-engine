// Surface response to the weather (included after weather_common.glsl): rain occlusion, wetness,
// standing water with rain ripples, runoff flow and snow cover, from the hydrology grid
// (src/weather/hydrology.h). Used by the path tracer at every path vertex (so reflections of
// wet surfaces are wet too) and by the composite (rain occlusion of the streaks, drips, debug
// views).
//
// Wet materials (after Lagarde, "Water drop 2b - Dynamic rain and its effects", 2013):
//   porous dielectrics (rough stone, plaster, wood) absorb water: the diffuse albedo darkens
//   strongly and the surface becomes only a little glossier; non-porous surfaces (metal, glazed
//   tile, smooth stone) keep their albedo and get a smooth water film. Standing water replaces the
//   surface with a smooth dielectric (water, F0 ~ 0.02) over the darkened, submerged material;
//   its normal carries the expanding rings of raindrop impacts and, where water runs, a flowing
//   ripple pattern along the runoff direction.
//
// Revised 2026-11-15:
//   - two layers per grid cell: the top surface and the sheltered ground under a cover; a point
//     takes its water / wetness from the layer it lies on, so ground under an arcade is wet where
//     water flowed in or wind-driven rain and spray reached it (it was dry by construction)
//   - rain occlusion follows the wind's slant (drops enter under an eave on the windward side)
//   - walls: splash-up / capillary wetting of their lowest ~30 cm from the ground at their foot,
//     also under cover; rivulets of runoff down exposed walls and slopes
//   - impact ripples on thin water films and below drip lines, not only on puddles

#ifndef WEATHER_SURFACE_GLSL
#define WEATHER_SURFACE_GLSL

struct HydroSample {
    float water;      // metres of standing water
    float wetness;    // 0..1
    float snow;       // 0..1 cover
    vec2 flow;        // m/s
    float drip;       // mm/s of water falling onto the surface from an edge above
    bool exposed;     // rain reaches this point
    bool onLayer;     // the point lies on a modelled surface (top layer or sheltered ground)
    bool sheltered;   // ... and that surface is ground under a cover
};

float wHash12(ivec2 p) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    return float(h & 0xFFFFFFu) / 16777215.0;
}
vec4 wHash42(ivec2 p) {
    return vec4(wHash12(p), wHash12(p + ivec2(71, 13)), wHash12(p + ivec2(-37, 101)), wHash12(p + ivec2(193, -59)));
}
float wValueNoise(vec2 x) {
    ivec2 i = ivec2(floor(x));
    vec2 f = fract(x);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(wHash12(i), wHash12(i + ivec2(1, 0)), u.x), mix(wHash12(i + ivec2(0, 1)), wHash12(i + ivec2(1, 1)), u.x), u.y);
}

bool hydroValid() { return (weather.flags.x & WEATHER_FLAG_HYDROLOGY) != 0u; }

ivec2 hydroCells() { return ivec2(int(weather.hydroGrid.w), int(weather.hydroGrid2.x)); }

// Texel of a cell's top layer (rows 0..height-1) or of its sheltered ground (rows height..2 height-1).
uvec4 hydroTexel(ivec2 c) {
    ivec2 size = hydroCells();
    return texelFetch(hydrologyGrid, clamp(c, ivec2(0), size - 1), 0);
}
uvec4 hydroShelterTexel(ivec2 c) {
    ivec2 size = hydroCells();
    return texelFetch(hydrologyGrid, clamp(c, ivec2(0), size - 1) + ivec2(0, size.y), 0);
}

ivec2 hydroCellOf(vec3 p) { return ivec2(floor((p.xz - weather.hydroGrid.xy) / weather.hydroGrid.z)); }
bool hydroInside(ivec2 c) { return all(greaterThanEqual(c, ivec2(0))) && all(lessThan(c, hydroCells())); }

// Top-most surface height (scene units) of the cell containing scene position p; -1e30 outside.
float hydroTopHeight(vec3 p) {
    ivec2 c = hydroCellOf(p);
    if (!hydroInside(c)) return -1e30;
    return uintBitsToFloat(hydroTexel(c).x);
}

// Whether scene position p is under the open sky (not below its cell's top surface): sunlight and
// sky light for the haze. Outside the grid: open sky.
bool hydroOpenSky(vec3 p) {
    if (!hydroValid()) return true;
    return p.y >= hydroTopHeight(p) - 0.3 * weather.cameraPosition.w;
}

// Whether rain reaches scene position p (not under a cover). Outside the grid: open sky. Drops fall
// slanted by the wind (~6.5 m/s fall speed): under a cover, p still gets rain when the column the
// drops came through - upwind, at the cover's height - is lower than the cover (they passed
// beside its edge).
bool rainReaches(vec3 p) {
    if (!hydroValid()) return true;
    float tolerance = 0.3 * weather.cameraPosition.w;
    float top = hydroTopHeight(p);
    if (p.y >= top - tolerance) return true;
    vec2 slant = weather.wind.xy / 6.5;
    if (dot(slant, slant) < 1e-4) return false;
    float rise = min(top - p.y, 50.0 * weather.cameraPosition.w);
    vec3 upwind = p - vec3(slant.x, 0.0, slant.y) * rise;
    return hydroTopHeight(upwind) < top - tolerance;
}

// The texel of the layer of cell c that a point at height y lies on (within 'tolerance'): the top
// surface (or anything above it: open air), else the sheltered ground. False if neither.
bool hydroLayerTexel(ivec2 c, float y, float tolerance, out uvec4 t, out bool sheltered) {
    sheltered = false;
    t = hydroTexel(c);
    if (y >= uintBitsToFloat(t.x) - tolerance) return true;
    uvec4 g = hydroShelterTexel(c);
    float ground = uintBitsToFloat(g.x);
    if (ground > -1e29 && abs(y - ground) <= tolerance) {
        t = g;
        sheltered = true;
        return true;
    }
    return false;
}

// Water / wetness / snow / flow / drips at scene position p, bilinear over the four nearest cells,
// each contributing the layer the point lies on (cells whose surfaces are elsewhere - a roof edge
// beside the street, the street below a roof - are left out). For a wall, rain exposure is tested
// just in front of it along its normal.
HydroSample sampleHydrology(vec3 p, vec3 Ng) {
    HydroSample s;
    s.water = 0.0;
    s.flow = vec2(0.0);
    s.drip = 0.0;
    s.onLayer = false;
    s.sheltered = false;
    float forced = weather.precipitation.z;
    float falling = weather.precipitation.x > 0.0 ? 1.0 : 0.0;
    if (!hydroValid()) {
        s.wetness = forced >= 0.0 ? forced : falling;
        s.snow = wSaturate(weather.precipitation.y * 2.0);
        s.exposed = true;
        s.onLayer = true;
        return s;
    }
    float tolerance = 0.3 * weather.cameraPosition.w;
    vec3 probe = Ng.y > 0.5 ? p : p + vec3(Ng.x, 0.0, Ng.z) * (weather.hydroGrid.z * 1.5);
    s.exposed = rainReaches(vec3(probe.x, p.y, probe.z));
    vec2 g = (p.xz - weather.hydroGrid.xy) / weather.hydroGrid.z - 0.5;
    ivec2 c = ivec2(floor(g));
    vec2 f = fract(g);
    float water = 0.0, wet = 0.0, snow = 0.0, drip = 0.0, weightSum = 0.0, shelteredWeight = 0.0;
    vec2 flow = vec2(0.0);
    for (int k = 0; k < 4; ++k) {
        ivec2 o = ivec2(k & 1, k >> 1);
        float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        uvec4 t;
        bool sheltered;
        if (!hydroLayerTexel(c + o, p.y, tolerance, t, sheltered)) continue;
        vec2 waterDrip = unpackHalf2x16(t.y);
        vec2 ws = unpackUnorm2x16(t.z);
        water += waterDrip.x * w;
        drip += waterDrip.y * w;
        wet += ws.x * w;
        snow += ws.y * w;
        flow += unpackHalf2x16(t.w) * w;
        weightSum += w;
        shelteredWeight += sheltered ? w : 0.0;
    }
    if (weightSum > 1e-4) {
        float inv = 1.0 / weightSum;
        water *= inv;
        drip *= inv;
        wet *= inv;
        snow *= inv;
        flow *= inv;
        s.onLayer = true;
        s.sheltered = shelteredWeight > 0.5 * weightSum;
    }
    // GPU safety: these values shape the shading normal and so the next ray's direction. Written
    // so that a NaN or infinity in the grid becomes "dry and still" (comparisons with NaN are false).
    s.water = water > 0.0 ? min(water, 100.0) : 0.0;
    s.drip = drip > 0.0 ? min(drip, 1000.0) : 0.0;
    wet = wet > 0.0 ? min(wet, 1.0) : 0.0;
    s.wetness = forced >= 0.0 ? min(forced, 1.0) : wet;
    s.snow = snow > 0.0 ? min(snow, 1.0) : 0.0;
    s.flow = dot(flow, flow) < 100.0 ? flow : vec2(0.0);
    return s;
}

// The ground at the foot of a wall point (the surface in front of it, top layer or sheltered
// ground, at or below the point): its wetness and the point's height above it (metres).
// Returns false where there is no such surface.
bool wallFoot(vec3 p, vec3 Ng, out float footWetness, out float heightAbove) {
    footWetness = 0.0;
    heightAbove = 1e9;
    if (!hydroValid()) return false;
    float ws = weather.cameraPosition.w;
    ivec2 c = hydroCellOf(p + vec3(Ng.x, 0.0, Ng.z) * (weather.hydroGrid.z * 1.5));
    if (!hydroInside(c)) return false;
    uvec4 t = hydroTexel(c);
    float top = uintBitsToFloat(t.x);
    if (p.y < top - 0.3 * ws) {
        uvec4 g = hydroShelterTexel(c);
        float ground = uintBitsToFloat(g.x);
        if (!(ground > -1e29) || p.y < ground - 0.3 * ws) return false;
        t = g;
        top = ground;
    }
    float wet = unpackUnorm2x16(t.z).x;
    footWetness = wet > 0.0 ? min(wet, 1.0) : 0.0;
    heightAbove = max(p.y - top, 0.0) / ws;
    return true;
}

// Height-field gradient of raindrop ripples on standing water at p (metres, XZ). Rings expand at
// ~0.25 m/s (capillary-gravity waves of a few cm wavelength) and decay within ~0.7 s; drops land
// at random times in a jittered grid, two offset layers so rings overlap irregularly.
vec2 rippleGradient(vec2 p, float time, float rain) {
    if (rain < 0.05) return vec2(0.0);
    float rate = wSaturate(rain / 25.0);
    vec2 gradient = vec2(0.0);
    const float cellSize = 0.3;
    const float k = 2.0 * W_PI / 0.035;   // ring wavelength 3.5 cm
    const float width = 0.02;
    for (int layer = 0; layer < 2; ++layer) {
        vec2 x = p / cellSize + vec2(0.37, 0.71) * float(layer);
        ivec2 c = ivec2(floor(x));
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                ivec2 id = c + ivec2(i, j);
                vec4 h = wHash42(id + ivec2(layer * 913, layer * 377));
                // Light rain: few drops; heavy rain: a new ring every ~0.35 s per cell.
                if (h.w > 0.25 + 0.75 * rate) continue;
                float period = mix(1.8, 0.35, rate) * (0.7 + 0.6 * h.z);
                float age = fract(time / period + h.w * 7.0) * period;
                vec2 center = vec2(id) + 0.15 + 0.7 * h.xy;
                vec2 dv = (x - center) * cellSize;
                float r = length(dv);
                float R = age * 0.25;
                float s = r - R;
                float envelope = exp(-(s * s) / (width * width));
                float amplitude = 0.0007 * exp(-age * 4.5);
                float dhdr = amplitude * (k * cos(k * s) * envelope + sin(k * s) * envelope * (-2.0 * s / (width * width)));
                gradient += dhdr * dv / max(r, 1e-4);
            }
    }
    return gradient;
}

// Gradient of the rippled surface of running water (scrolling noise along the flow, two phases
// cross-faded so the pattern never visibly loops).
vec2 flowGradient(vec2 p, vec2 flow, float time) {
    float speed = length(flow);
    if (speed < 0.02) return vec2(0.0);
    vec2 dir = flow / speed;
    vec2 side = vec2(-dir.y, dir.x);
    vec2 result = vec2(0.0);
    for (int phase = 0; phase < 2; ++phase) {
        float t = fract(time * 0.6 + float(phase) * 0.5);
        float weight = 1.0 - abs(t * 2.0 - 1.0);
        vec2 q = p - flow * (t * 1.6) + float(phase) * vec2(3.1, 1.7);
        // Elongated across the flow: standing wavelets.
        vec2 local = vec2(dot(q, dir) / 0.05, dot(q, side) / 0.12);
        float e = 0.01;
        float n0 = wValueNoise(local);
        float nx = wValueNoise(local + vec2(e, 0.0));
        float ny = wValueNoise(local + vec2(0.0, e));
        vec2 gLocal = vec2(nx - n0, ny - n0) / e;
        result += weight * (dir * gLocal.x / 0.05 + side * gLocal.y / 0.12);
    }
    return result * 0.0012 * wSaturate(speed * 2.0);
}

// One scale of rivulets: streams on average 'spacing' metres apart running down the fall line.
// u across, v along the fall line (metres, v grows downwards). Returns the water coverage 0..1 and
// in 'slope' the derivative of the stream's height profile across it (per metre).
float rivuletLayer(float u, float v, float spacing, float intensity, float time, int seed, out float slope) {
    slope = 0.0;
    // Streams wander sideways as they run down (surface irregularities hold and deflect them).
    float meander = (wValueNoise(vec2(u / spacing * 0.5 + float(seed) * 7.1, v / 0.9)) - 0.5) * spacing * 0.9;
    float x = (u + meander) / spacing;
    ivec2 id = ivec2(int(floor(x)), seed * 7919);
    vec4 h = wHash42(id);
    // Not every column carries a stream, and streams break into segments (they start and stop where
    // the surface sheds or holds water): more and longer streams in heavier rain.
    float segment = wValueNoise(vec2(float(id.x) * 3.7 + float(seed) * 11.3, v / mix(0.4, 1.2, h.z)));
    float streamOn = step(h.x, mix(0.25, 0.85, intensity)) * smoothstep(0.62 - 0.4 * intensity, 0.7 - 0.4 * intensity, segment);
    if (streamOn <= 0.0) return 0.0;
    float centre = 0.25 + 0.5 * h.y;
    float halfWidth = mix(0.08, 0.22, h.w) * mix(0.7, 1.0, intensity); // fraction of the spacing
    float d = (fract(x) - centre) / halfWidth;
    if (abs(d) >= 1.0) return 0.0;
    // Surges: water arrives in pulses that run down the stream at ~0.6-1 m/s.
    float surge = 0.65 + 0.35 * sin(6.2831853 * (v - time * mix(0.6, 1.0, h.z)) / 0.45 + h.y * 6.28);
    slope = streamOn * surge * (-2.0 * d) / (halfWidth * spacing);
    return (1.0 - d * d) * surge * streamOn; // rounded cross-section
}

// Rivulets of rainwater on a wall or sloped surface: thin streams near the top edge that merge into
// fewer, wider ones further down (runLength: metres below the edge the water comes from). Material
// scale only - nothing is simulated per drop. Returns the coverage; 'tilt' receives the shading
// normal offset of the streams' rounded water surface.
float surfaceRivulets(vec3 position, vec3 Ng, float runLength, float intensity, float time, out vec3 tilt) {
    tilt = vec3(0.0);
    if (intensity <= 0.0) return 0.0;
    vec3 fall = vec3(0.0, -1.0, 0.0) + Ng * Ng.y; // gravity projected onto the surface
    float fallLength = length(fall);
    if (fallLength < 0.05) return 0.0;
    fall /= fallLength;
    vec3 across = normalize(cross(Ng, fall));
    float metres = 1.0 / weather.cameraPosition.w;
    float u = dot(position, across) * metres;
    float v = dot(position, fall) * metres;
    float merge = smoothstep(0.3, 3.0, runLength);
    float slopeThin, slopeWide;
    float thin = rivuletLayer(u, v, 0.06, intensity, time, 1, slopeThin);
    float wide = rivuletLayer(u, v, 0.2, intensity, time, 2, slopeWide);
    float coverage = mix(thin, wide, merge);
    // Water film ~0.4 mm thick in thin streams, ~1 mm in merged ones.
    float thickness = mix(0.0004, 0.001, merge);
    vec3 offset = -across * (mix(slopeThin, slopeWide, merge) * thickness);
    float len = length(offset);
    tilt = len > 0.6 ? offset * (0.6 / len) : offset;
    return coverage;
}

// Runoff on an exposed wall or steep face: rivulet coverage (and in 'tilt' the normal offset of their
// water), from the rain driven onto it and the water running over the edge of the surface above it
// (the top of the cell behind the face: its roof, parapet or sill).
float wallRunoff(vec3 position, vec3 Ng, HydroSample h, out vec3 tilt) {
    tilt = vec3(0.0);
    if (!h.exposed) return 0.0;
    float metres = 1.0 / weather.cameraPosition.w;
    vec2 wind = weather.wind.xy;
    float facing = length(wind) > 0.1 ? wSaturate(dot(normalize(Ng.xz + 1e-5), -normalize(wind)) * 0.5 + 0.5) : 0.5;
    float runLength = 2.0, runoff = 0.0;
    if (hydroValid()) {
        ivec2 behind = hydroCellOf(position - vec3(Ng.x, 0.0, Ng.z) * (weather.hydroGrid.z * 0.75));
        if (hydroInside(behind)) {
            uvec4 t = hydroTexel(behind);
            float top = uintBitsToFloat(t.x);
            runLength = clamp((top - position.y) * metres, 0.0, 30.0);
            runoff = smoothstep(0.0002, 0.003, unpackHalf2x16(t.y).x);
        }
    }
    float intensity = wSaturate(max(wSaturate(weather.precipitation.x / 12.0) * mix(0.4, 1.0, facing), runoff) * wSaturate(h.wetness * 1.5));
    return surfaceRivulets(position, Ng, runLength, intensity, weather.wind.w, tilt);
}

// Applies wetness, puddles, flow and snow to a path vertex's material.
void applyWeatherSurface(vec3 position, vec3 Ng, inout vec3 N, inout vec3 baseColor, inout float roughness, inout float metallic) {
    if ((weather.flags.x & WEATHER_FLAG_SURFACES) == 0u) return;
    if (Ng.y < -0.3) return; // undersides stay dry
    HydroSample h = sampleHydrology(position, Ng);
    float metres = 1.0 / weather.cameraPosition.w;
    vec2 pm = position.xz * metres;
    float time = weather.wind.w;
    float rain = weather.precipitation.x;
    float upFacing = smoothstep(0.3, 0.7, Ng.y);

    // Up-facing surfaces: the wetness of the layer they lie on (top surface or sheltered ground);
    // surfaces on neither (an upper floor under a roof) stay dry.
    float layerWet = h.onLayer ? h.wetness : 0.0;
    // Walls and steep faces.
    float wallWet = 0.0;
    float rivulet = 0.0;
    vec3 rivuletTilt = vec3(0.0);
    if (upFacing < 1.0) {
        if (h.exposed) {
            // Wind-driven rain wets the side facing into the wind, in streaks.
            vec2 wind = weather.wind.xy;
            float facing = length(wind) > 0.1 ? wSaturate(dot(normalize(Ng.xz + 1e-5), -normalize(wind)) * 0.5 + 0.5) : 0.5;
            float streaks = wValueNoise(vec2(dot(position.xz, vec2(-Ng.z, Ng.x)) * metres / 0.08, position.y * metres / 1.5));
            wallWet = h.wetness * (0.25 + 0.75 * facing * mix(0.6, 1.0, streaks));
            rivulet = wallRunoff(position, Ng, h, rivuletTilt);
        }
        // Splash-up and capillary rise wet the lowest ~30 cm of a wall from the ground at its foot -
        // also under cover, where that ground is wet from inflowing water or spray.
        float footWet, above;
        if (wallFoot(position, Ng, footWet, above))
            wallWet = max(wallWet, footWet * (1.0 - smoothstep(0.05, 0.35 + 0.1 * wValueNoise(pm / 0.2), above)));
    }
    float W = wSaturate(mix(wallWet, layerWet, upFacing));
    // Irregular wet/dry boundaries: water spreads along pores and joints, not along grid cells.
    W = wSaturate(W + (wValueNoise(pm / 0.12 + position.y * metres * 3.1) - 0.5) * 0.4 * smoothstep(0.0, 0.25, W) * (1.0 - smoothstep(0.6, 1.0, W)));
    W = max(W, rivulet);

    float porosity = (1.0 - metallic) * smoothstep(0.25, 0.75, roughness);
    baseColor *= mix(1.0, mix(0.88, 0.42, porosity), W);
    roughness = mix(roughness, min(roughness, mix(0.06, 0.3, porosity)), W);

    // Raindrop impacts: rain where it reaches the surface, and drips below edges (mm/s -> mm/h).
    float impactRain = (h.exposed ? rain : 0.0) + min(h.drip * 3600.0, 60.0);
    // Standing water (up-facing surfaces only), broken up below the grid resolution.
    if (upFacing > 0.5 && h.water > 0.0) {
        float n = wValueNoise(pm / 0.35) * 0.6 + wValueNoise(pm / 1.3 + 7.3) * 0.4;
        float puddle = smoothstep(0.6, 1.4, h.water * 1000.0 * 0.45 + (n - 0.5) * 1.6) * upFacing;
        if (puddle > 0.0) {
            vec2 g = rippleGradient(pm, time, impactRain) + flowGradient(pm, h.flow, time);
            vec3 waterNormal = normalize(vec3(-g.x, 1.0, -g.y));
            baseColor = mix(baseColor, baseColor * 0.55, puddle);
            roughness = mix(roughness, 0.015, puddle);
            metallic = mix(metallic, 0.0, puddle);
            N = normalize(mix(N, waterNormal, puddle));
        } else if (W > 0.5) {
            // A thin film: impact rings are damped quickly in it (weaker), plus the flow.
            vec2 g = rippleGradient(pm, time, impactRain) * 0.35 + flowGradient(pm, h.flow, time);
            N = normalize(N + vec3(-g.x, 0.0, -g.y) * W);
        }
    } else if (W > 0.5 && upFacing > 0.5) {
        vec2 g = rippleGradient(pm, time, impactRain) * 0.35 + flowGradient(pm, h.flow, time);
        N = normalize(N + vec3(-g.x, 0.0, -g.y) * W);
    } else if (W > 0.5 && length(h.flow) > 0.05) {
        // A thin moving film: smooth and rippled along the flow.
        vec2 g = flowGradient(pm, h.flow, time);
        N = normalize(N + vec3(-g.x, 0.0, -g.y) * W);
    }
    // Rivulets: a smooth water surface with a rounded cross-section.
    if (rivulet > 0.0) {
        roughness = mix(roughness, 0.03, rivulet);
        metallic = mix(metallic, 0.0, rivulet);
        N = normalize(N + rivuletTilt * rivulet);
    }

    // Snow cover on up-facing exposed surfaces.
    float snow = h.snow * smoothstep(0.35, 0.8, Ng.y) * (h.onLayer ? 1.0 : 0.0);
    if (snow > 0.0) {
        float breakup = smoothstep(0.2, 0.8, snow + (wValueNoise(pm / 0.25) - 0.5) * 0.5);
        baseColor = mix(baseColor, vec3(0.86, 0.88, 0.9), breakup);
        roughness = mix(roughness, 0.75, breakup);
        metallic = mix(metallic, 0.0, breakup);
        N = normalize(mix(N, Ng, breakup));
    }
    // GPU safety: whatever happened above, the BSDF gets a unit normal and sane material values
    // (a NaN normal would become a NaN ray direction).
    float n2 = dot(N, N);
    if (!(n2 > 0.25 && n2 < 4.0)) N = Ng;
    roughness = roughness >= 0.0 ? min(roughness, 1.0) : 0.015;
    metallic = metallic >= 0.0 ? min(metallic, 1.0) : 0.0;
    baseColor = mix(vec3(0.0), baseColor, greaterThanEqual(baseColor, vec3(0.0)));
}

// Sky visibility for the rasterizer, which has no sky occlusion: the share of five points around
// the surface (centre and 1.5 m away, lifted 10 cm off it along the normal) that lie under the open
// sky according to the hydrology grid's top surfaces, with a floor of 0.25 for light reaching
// covered places through openings. A coarse approximation (the path tracer traces the real
// occlusion); without it the full sky dome lit the inside of arcades blue.
float weatherSkyVisibility(vec3 p, vec3 n) {
    if (!hydroValid()) return 1.0;
    float ws = weather.cameraPosition.w;
    vec3 base = p + n * (0.1 * ws);
    float open = hydroOpenSky(base) ? 1.0 : 0.0;
    open += hydroOpenSky(base + vec3(1.5, 0.0, 0.0) * ws) ? 1.0 : 0.0;
    open += hydroOpenSky(base - vec3(1.5, 0.0, 0.0) * ws) ? 1.0 : 0.0;
    open += hydroOpenSky(base + vec3(0.0, 0.0, 1.5) * ws) ? 1.0 : 0.0;
    open += hydroOpenSky(base - vec3(0.0, 0.0, 1.5) * ws) ? 1.0 : 0.0;
    return mix(0.25, 1.0, open / 5.0);
}

#endif // WEATHER_SURFACE_GLSL
