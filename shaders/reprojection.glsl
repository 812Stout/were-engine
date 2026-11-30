#ifndef SPZ_REPROJECTION_GLSL
#define SPZ_REPROJECTION_GLSL

// Also compiled as C++ by render_safety_test.cpp, so the CPU tests exercise the
// same arithmetic as the shaders. 65504 is finite and exactly representable in
// float16. As a pixel offset it puts history outside supported render extents.
bool validReprojectionW(float w) {
    return w >= 0.00001f && w <= 1.0e30f; // comparisons also reject NaN and infinity
}

vec2 reprojectionMotion(vec4 currentClip, vec4 previousClip, vec2 size) {
    const float limit = 65504.0f;
    if (!validReprojectionW(currentClip.w) || !validReprojectionW(previousClip.w))
        return vec2(limit);
    vec2 motion = (vec2(previousClip.x, previousClip.y) / previousClip.w -
                   vec2(currentClip.x, currentClip.y) / currentClip.w) * 0.5f * size;
    // Check the destination range, not just float32 finiteness. Reject the whole
    // reprojection so an invalid component cannot accidentally sample history.
    if (!(motion.x >= -limit && motion.x <= limit && motion.y >= -limit && motion.y <= limit))
        return vec2(limit);
    return motion;
}

float reprojectionDepth16(float depth) {
    return depth > 0.0f && depth <= 65504.0f ? depth : 0.0f;
}

#endif
