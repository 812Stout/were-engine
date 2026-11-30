#version 460

// HDR -> display. Applies exposure and a tone curve, or passes debug views through untouched.
// Writes linear colour when the target is the sRGB swapchain, or sRGB-encoded colour with luma
// in alpha when the target is the intermediate image that FXAA reads.
layout(set = 0, binding = 0) uniform sampler2D hdrColor;

layout(push_constant) uniform PushConstants {
    float exposure;     // linear scale (2^EV)
    uint tonemapper;    // 0 = ACES (Narkowicz fit), 1 = Reinhard, 2 = clamp
    uint mode;          // 0 = tone map, 1 = pass through (material debug views), 2 = overdraw heat map
    uint encodeForFxaa;
    float nightVisionCdPerUnit; // 0 = off
} pc;

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 reinhard(vec3 x) {
    return x / (1.0 + x);
}

// Night vision (perceptual model, separate from the physically based radiance): below ~3 cd/m^2 the
// rods take over from the cones (mesopic), below ~0.01 cd/m^2 colour vision is gone (scotopic). The
// rods' luminance V follows Jensen et al. 2000 (from CIE XYZ: V = Y (1.33 (1 + (Y + Z) / X) - 1.68),
// normalised so that white keeps its luminance); the colour is blended towards that neutral grey with a
// log-luminance weight. Only desaturation and the rods' spectral weighting (blue-green surfaces look
// relatively brighter) - no blue tint is added.
vec3 nightVision(vec3 rgb, float cdPerUnit) {
    vec3 xyz = mat3(0.4124, 0.2126, 0.0193, 0.3576, 0.7152, 0.1192, 0.1805, 0.0722, 0.9505) * max(rgb, 0.0);
    float Y = xyz.y;
    if (Y <= 0.0) return rgb;
    float V = Y * (1.33 * (1.0 + (xyz.y + xyz.z) / max(xyz.x, 1e-12)) - 1.68) / 2.31;
    float logL = log(max(Y * cdPerUnit, 1e-9)) / log(10.0);
    float scotopic = clamp((log(3.0) / log(10.0) - logL) / (log(3.0) / log(10.0) + 2.0), 0.0, 1.0); // 3 .. 0.01 cd/m^2
    scotopic = scotopic * scotopic * (3.0 - 2.0 * scotopic);
    return mix(rgb, vec3(max(V, 0.0)), scotopic);
}

vec3 heatColor(float t) {
    t = clamp(t, 0.0, 1.0);
    return clamp(vec3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

void main() {
    vec3 hdr = texelFetch(hdrColor, ivec2(gl_FragCoord.xy), 0).rgb;
    vec3 color;
    if (pc.mode == 2u) {
        // 1 fragment = dark blue ... 16 or more fragments = red; nothing drawn = black.
        float count = hdr.r;
        color = count < 0.5 ? vec3(0.0) : heatColor((count - 1.0) / 15.0);
    } else if (pc.mode == 1u) {
        color = clamp(hdr, 0.0, 1.0);
    } else {
        if (pc.nightVisionCdPerUnit > 0.0) hdr = nightVision(hdr, pc.nightVisionCdPerUnit);
        vec3 x = max(hdr * pc.exposure, 0.0);
        color = pc.tonemapper == 0u ? aces(x) : pc.tonemapper == 1u ? reinhard(x) : clamp(x, 0.0, 1.0);
    }

    if (pc.encodeForFxaa != 0u) {
        vec3 encoded = linearToSrgb(color);
        outColor = vec4(encoded, dot(encoded, vec3(0.299, 0.587, 0.114)));
    } else {
        outColor = vec4(color, 1.0);
    }
}
