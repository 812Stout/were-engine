#version 460

// FXAA, following the structure of Timothy Lottes' FXAA 3.11 "quality" variant: find a luma
// edge, search along it for its end points and blend across the edge by the estimated
// coverage. Input is sRGB-encoded colour with luma in alpha (see tonemap.frag); output is
// linear colour for the sRGB swapchain.
layout(set = 0, binding = 0) uniform sampler2D ldrColor;

layout(push_constant) uniform PushConstants {
    vec2 rcpFrame;          // 1 / resolution
    float subpixel;         // amount of sub-pixel aliasing removal (0 = off, 1 = soft)
    float edgeThreshold;    // minimum local contrast relative to the maximum luma
    float edgeThresholdMin; // minimum absolute contrast (skips dark areas)
} pc;

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

const int STEPS = 12;
const float STEP_SIZES[STEPS] = float[STEPS](1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0, 8.0);

vec3 srgbToLinear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

float lumaAt(vec2 uv) { return textureLod(ldrColor, uv, 0.0).a; }

void main() {
    vec2 posM = inUV;
    vec4 rgbyM = textureLod(ldrColor, posM, 0.0);
    float lumaM = rgbyM.a;
    float lumaS = textureLodOffset(ldrColor, posM, 0.0, ivec2(0, 1)).a;
    float lumaE = textureLodOffset(ldrColor, posM, 0.0, ivec2(1, 0)).a;
    float lumaN = textureLodOffset(ldrColor, posM, 0.0, ivec2(0, -1)).a;
    float lumaW = textureLodOffset(ldrColor, posM, 0.0, ivec2(-1, 0)).a;

    float rangeMax = max(max(lumaN, lumaW), max(lumaE, max(lumaS, lumaM)));
    float rangeMin = min(min(lumaN, lumaW), min(lumaE, min(lumaS, lumaM)));
    float range = rangeMax - rangeMin;
    if (range < max(pc.edgeThresholdMin, rangeMax * pc.edgeThreshold)) {
        outColor = vec4(srgbToLinear(rgbyM.rgb), 1.0);
        return;
    }

    float lumaNW = textureLodOffset(ldrColor, posM, 0.0, ivec2(-1, -1)).a;
    float lumaSE = textureLodOffset(ldrColor, posM, 0.0, ivec2(1, 1)).a;
    float lumaNE = textureLodOffset(ldrColor, posM, 0.0, ivec2(1, -1)).a;
    float lumaSW = textureLodOffset(ldrColor, posM, 0.0, ivec2(-1, 1)).a;

    // Is the edge horizontal or vertical?
    float lumaNS = lumaN + lumaS;
    float lumaWE = lumaW + lumaE;
    float lumaNESE = lumaNE + lumaSE;
    float lumaNWNE = lumaNW + lumaNE;
    float lumaNWSW = lumaNW + lumaSW;
    float lumaSWSE = lumaSW + lumaSE;
    float edgeHorz = abs(-2.0 * lumaW + lumaNWSW) + abs(-2.0 * lumaM + lumaNS) * 2.0 + abs(-2.0 * lumaE + lumaNESE);
    float edgeVert = abs(-2.0 * lumaS + lumaSWSE) + abs(-2.0 * lumaM + lumaWE) * 2.0 + abs(-2.0 * lumaN + lumaNWNE);
    bool horzSpan = edgeHorz >= edgeVert;

    // Sub-pixel aliasing estimate from the 3x3 neighbourhood.
    float subpixA = (lumaNS + lumaWE) * 2.0 + lumaNWSW + lumaNESE;
    float subpixB = subpixA * (1.0 / 12.0) - lumaM;
    float subpixC = clamp(abs(subpixB) / range, 0.0, 1.0);
    float subpixF = (-2.0 * subpixC + 3.0) * subpixC * subpixC;
    float subpixH = subpixF * subpixF * pc.subpixel;

    // Pick the side of the edge with the stronger gradient.
    if (!horzSpan) {
        lumaN = lumaW;
        lumaS = lumaE;
    }
    float lengthSign = horzSpan ? pc.rcpFrame.y : pc.rcpFrame.x;
    float gradientN = lumaN - lumaM;
    float gradientS = lumaS - lumaM;
    bool pairN = abs(gradientN) >= abs(gradientS);
    float gradient = max(abs(gradientN), abs(gradientS));
    if (pairN) lengthSign = -lengthSign;
    float lumaNN = (pairN ? lumaN : lumaS) + lumaM;

    // Search along the edge in both directions for its end points.
    vec2 posB = posM;
    if (horzSpan) posB.y += lengthSign * 0.5;
    else posB.x += lengthSign * 0.5;
    vec2 offNP = horzSpan ? vec2(pc.rcpFrame.x, 0.0) : vec2(0.0, pc.rcpFrame.y);
    vec2 posN = posB - offNP * STEP_SIZES[0];
    vec2 posP = posB + offNP * STEP_SIZES[0];
    float gradientScaled = gradient * 0.25;
    float lumaEndN = lumaAt(posN) - lumaNN * 0.5;
    float lumaEndP = lumaAt(posP) - lumaNN * 0.5;
    bool doneN = abs(lumaEndN) >= gradientScaled;
    bool doneP = abs(lumaEndP) >= gradientScaled;
    if (!doneN) posN -= offNP * STEP_SIZES[1];
    if (!doneP) posP += offNP * STEP_SIZES[1];
    for (int i = 2; i < STEPS && !(doneN && doneP); ++i) {
        if (!doneN) lumaEndN = lumaAt(posN) - lumaNN * 0.5;
        if (!doneP) lumaEndP = lumaAt(posP) - lumaNN * 0.5;
        doneN = doneN || abs(lumaEndN) >= gradientScaled;
        doneP = doneP || abs(lumaEndP) >= gradientScaled;
        if (!doneN) posN -= offNP * STEP_SIZES[i];
        if (!doneP) posP += offNP * STEP_SIZES[i];
    }

    // Blend across the edge by how far this pixel is from the nearer end point.
    float dstN = horzSpan ? posM.x - posN.x : posM.y - posN.y;
    float dstP = horzSpan ? posP.x - posM.x : posP.y - posM.y;
    bool lumaMLTZero = (lumaM - lumaNN * 0.5) < 0.0;
    bool goodSpan = (dstN < dstP) ? ((lumaEndN < 0.0) != lumaMLTZero) : ((lumaEndP < 0.0) != lumaMLTZero);
    float pixelOffset = -min(dstN, dstP) / (dstP + dstN) + 0.5;
    float pixelOffsetSubpix = max(goodSpan ? pixelOffset : 0.0, subpixH);

    if (horzSpan) posM.y += pixelOffsetSubpix * lengthSign;
    else posM.x += pixelOffsetSubpix * lengthSign;
    outColor = vec4(srgbToLinear(textureLod(ldrColor, posM, 0.0).rgb), 1.0);
}
