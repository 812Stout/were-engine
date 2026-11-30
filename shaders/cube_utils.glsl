// Cube map and equirectangular helpers shared by the environment compute shaders.
// Face order and orientation follow the Vulkan cube map convention, so directions produced
// here round-trip through samplerCube lookups.

#ifndef CUBE_UTILS_GLSL
#define CUBE_UTILS_GLSL

#ifndef PI
#define PI 3.14159265359
#endif

// Direction through texel coordinate st (0..1) of a cube face (0..5 = +X -X +Y -Y +Z -Z).
vec3 cubeDirection(uint face, vec2 st) {
    float sc = st.x * 2.0 - 1.0;
    float tc = st.y * 2.0 - 1.0;
    vec3 dir;
    switch (face) {
    case 0u: dir = vec3(1.0, -tc, -sc); break;
    case 1u: dir = vec3(-1.0, -tc, sc); break;
    case 2u: dir = vec3(sc, 1.0, tc); break;
    case 3u: dir = vec3(sc, -1.0, -tc); break;
    case 4u: dir = vec3(sc, -tc, 1.0); break;
    default: dir = vec3(-sc, -tc, -1.0); break;
    }
    return normalize(dir);
}

// Equirectangular (latitude-longitude) texture coordinate of a direction. +Y is up, v = 0 is
// the top row of the image (the zenith).
vec2 equirectUV(vec3 dir) {
    float u = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;
    float v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    return vec2(u, v);
}

// Orthonormal basis around n (tangent, bitangent).
void basisAround(vec3 n, out vec3 t, out vec3 b) {
    vec3 up = abs(n.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

#endif // CUBE_UTILS_GLSL
