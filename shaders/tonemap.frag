#version 460

// HDR -> display. Applies exposure and a tone curve, or passes debug views through untouched.
// Writes linear colour when the target is the sRGB swapchain, or sRGB-encoded colour with luma
// in alpha when the target is the intermediate image that FXAA reads.
layout(set = 0, binding = 0) uniform sampler2D hdrColor;

layout(push_constant) uniform PushConstants {
    float exposure;     // linear scale (2^EV)
    uint tonemapper;    // 0 = ACES (Narkowicz fit), 1 = Reinhard, 2 = clamp, 3 = ACES (Hill fit), 4 = AgX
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

// ACES RRT + ODT fit by Stephen Hill: the mixing matrices desaturate highlights.
vec3 acesHill(vec3 c) {
    const mat3 input_ = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    const mat3 output_ = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    c = input_ * c;
    c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081);
    return clamp(output_ * c, 0.0, 1.0);
}

// AgX (Troy Sobotka), the polynomial fit by Benjamin Wrensch. 1.0 of input is about 1.0 of the ACES
// curve's: scene 0.18 lands on display 0.18. Returns display-linear colour.
vec3 agx(vec3 c) {
    const mat3 inset = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772,
                            0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 outset = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417,
                             -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minEv = -12.47393, maxEv = 4.026069;
    c = clamp((log2(max(inset * c, vec3(1e-10))) - minEv) / (maxEv - minEv), 0.0, 1.0);
    vec3 x2 = c * c, x4 = x2 * x2;
    c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
    // The 'punchy' look: the base transform is meant to be graded.
    c = pow(max(c, vec3(0.0)), vec3(1.35));
    c = mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, 1.4);
    return clamp(pow(max(outset * c, vec3(0.0)), vec3(2.2)), 0.0, 1.0);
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
        color = pc.tonemapper == 0u ? aces(x) : pc.tonemapper == 1u ? reinhard(x) : pc.tonemapper == 3u ? acesHill(x) : pc.tonemapper == 4u ? agx(x) : clamp(x, 0.0, 1.0);
    }

    if (pc.encodeForFxaa != 0u) {
        vec3 encoded = linearToSrgb(color);
        outColor = vec4(encoded, dot(encoded, vec3(0.299, 0.587, 0.114)));
    } else {
        outColor = vec4(color, 1.0);
    }
}
