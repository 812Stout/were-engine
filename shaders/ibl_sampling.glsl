// Monte Carlo sampling helpers for the image-based lighting precomputation
// (env_prefilter.comp, env_brdf_lut.comp). These generate sample directions only; the BRDF
// terms that weight the samples come from pbr_brdf.glsl (reserved for manual implementation).

#ifndef IBL_SAMPLING_GLSL
#define IBL_SAMPLING_GLSL

#ifndef PI
#define PI 3.14159265359
#endif

// Van der Corput radical inverse in base 2.
float radicalInverse(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

// Low-discrepancy 2D point set.
vec2 hammersley(uint i, uint count) {
    return vec2(float(i) / float(count), radicalInverse(i));
}

// Half vector around n distributed proportionally to the GGX lobe of the given perceptual
// roughness (alpha = roughness^2), i.e. with density D(h) * dot(n, h).
vec3 sampleGgxHalfVector(vec2 xi, vec3 n, float roughness) {
    float alpha = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cosTheta = sqrt((1.0 - xi.y) / (1.0 + (alpha * alpha - 1.0) * xi.y));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    vec3 hTangent = vec3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    vec3 up = abs(n.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(up, n));
    vec3 b = cross(n, t);
    return normalize(t * hTangent.x + b * hTangent.y + n * hTangent.z);
}

#endif // IBL_SAMPLING_GLSL
