// The full-resolution fire field: simulation textures, or NanoVDB grids read through PNanoVDB.
// Included after fire_common.glsl by the passes that need detail (fire_march.comp, fire_medium.comp).

#ifndef FIRE_FIELD_GLSL
#define FIRE_FIELD_GLSL

layout(set = FIRE_SET, binding = 1, std430) readonly buffer FireBlackbody { vec4 fireBlackbody[FIRE_LUT_SIZE]; };
layout(set = FIRE_SET, binding = 2) uniform sampler3D fireScalars[FIRE_MAX_VOLUMES];
layout(set = FIRE_SET, binding = 8, std430) readonly buffer FireVdbPool { uint fireVdbWords[]; };

// --- NanoVDB -----------------------------------------------------------------------------------
// All frames live in one pool buffer; a grid is addressed by the word offset it starts at.
struct pnanovdb_buf_t { uint base; };
uint pnanovdb_buf_read_uint32(pnanovdb_buf_t buf, uint byteOffset) { return fireVdbWords[buf.base + (byteOffset >> 2u)]; }
uvec2 pnanovdb_buf_read_uint64(pnanovdb_buf_t buf, uint byteOffset) {
    return uvec2(fireVdbWords[buf.base + (byteOffset >> 2u)], fireVdbWords[buf.base + (byteOffset >> 2u) + 1u]);
}
void pnanovdb_buf_write_uint32(pnanovdb_buf_t buf, uint byteOffset, uint value) {}
void pnanovdb_buf_write_uint64(pnanovdb_buf_t buf, uint byteOffset, uvec2 value) {}
#define PNANOVDB_GLSL
#define PNANOVDB_BUF_CUSTOM
// The header leaves these two to whoever supplies the buffer accessors.
#define pnanovdb_grid_type_t uint
#define PNANOVDB_GRID_TYPE_GET(grid_typeIn, nameIn) pnanovdb_grid_type_constants[grid_typeIn].nameIn
#include "nanovdb/PNanoVDB.h"

// (density, kelvin, flame), trilinear. 'index' in voxel index space (values at integer coordinates).
// 'dim' returns the size of the node the point is in when that node is empty (1 = data here).
vec3 fireSampleVdb(uint wordOffset, vec3 index, float ambient, out int dim) {
    pnanovdb_buf_t buf;
    buf.base = wordOffset;
    pnanovdb_grid_handle_t grid;
    grid.address.byte_offset = 0u;
    pnanovdb_tree_handle_t tree = pnanovdb_grid_get_tree(buf, grid);
    pnanovdb_readaccessor_t accessor;
    pnanovdb_readaccessor_init(accessor, pnanovdb_tree_get_root(buf, tree));
    vec3 f = floor(index);
    ivec3 base = ivec3(clamp(f, vec3(-2.0e6), vec3(2.0e6)));
    vec3 w = index - f;
    dim = int(pnanovdb_readaccessor_get_dim(PNANOVDB_GRID_TYPE_VEC3F, buf, accessor, base));
    if (dim > 1 && !pnanovdb_readaccessor_is_active(PNANOVDB_GRID_TYPE_VEC3F, buf, accessor, base) &&
        all(equal((base + 1) / max(dim, 1), base / max(dim, 1))))
        return vec3(0.0, ambient, 0.0); // the whole interpolation footprint is in one empty node
    dim = 1;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 8; ++i) {
        ivec3 o = ivec3(i & 1, (i >> 1) & 1, i >> 2);
        vec3 b = mix(1.0 - w, w, vec3(o));
        float weight = b.x * b.y * b.z;
        if (weight <= 0.0) continue;
        pnanovdb_address_t address = pnanovdb_readaccessor_get_value_address(PNANOVDB_GRID_TYPE_VEC3F, buf, accessor, base + o);
        sum += weight * pnanovdb_read_vec3(buf, address);
    }
    return sum;
}

// --- field -> optics ---------------------------------------------------------------------------

struct FireSample {
    vec3 emission;   // radiance per unit length
    float soot;      // absorption of luminous soot
    float smoke;     // extinction of smoke
    float kelvin;    // gas temperature
};

vec3 fireBlackbodyRadiance(float kelvin) {
    float x = (kelvin - FIRE_LUT_MIN) / (FIRE_LUT_MAX - FIRE_LUT_MIN) * float(FIRE_LUT_SIZE) - 0.5;
    if (x < 0.0) return vec3(0.0); // below 500 K thermal emission is invisible (1e-7 cd/m^2)
    int i = clamp(int(x), 0, FIRE_LUT_SIZE - 2);
    return exp2(mix(fireBlackbody[i].rgb, fireBlackbody[i + 1].rgb, clamp(x - float(i), 0.0, 1.0)));
}

// Field values at a world position inside volume v. 'emptySize' > 0: nothing within that distance.
FireSample fireFieldSample(uint v, vec3 position, out float emptySize) {
    vec3 raw; // density, kelvin, flame
    float ambient = fire.volumes[v].temperature.z;
    emptySize = 0.0;
    if (fire.volumes[v].source.x == 1u) {
        int dimA, dimB;
        raw = fireSampleVdb(fire.volumes[v].source.y, (fire.volumes[v].worldToIndexA * vec4(position, 1.0)).xyz, ambient, dimA);
        if (fire.volumes[v].look.z > 0.0) {
            vec3 next = fireSampleVdb(fire.volumes[v].source.z, (fire.volumes[v].worldToIndexB * vec4(position, 1.0)).xyz, ambient, dimB);
            raw = mix(raw, next, fire.volumes[v].look.z);
            dimA = min(dimA, dimB);
        }
        if (dimA > 1) emptySize = fire.volumes[v].extent.w * float(dimA) * 0.5;
    } else {
        vec4 s = textureLod(fireScalars[nonuniformEXT(v)], (fire.volumes[v].worldToBox * vec4(position, 1.0)).xyz, 0.0);
        // Smoke leaves the simulated box gradually instead of ending at its invisible walls.
        vec3 box = (fire.volumes[v].worldToBox * vec4(position, 1.0)).xyz;
        vec2 side = min(box.xz, 1.0 - box.xz);
        s.xzw *= smoothstep(0.0, 0.14, min(side.x, side.y)) * smoothstep(0.0, 0.2, 1.0 - box.y);
        raw = vec3(s.z, ambient + s.x, s.w * fire.volumes[v].temperature.w);
    }
    FireSample result;
    float heat = max(raw.y - ambient, 0.0);
    result.kelvin = ambient + heat;
    float emitter = result.kelvin * fire.volumes[v].temperature.x + fire.volumes[v].temperature.y;
    result.soot = max(raw.z, 0.0) * fire.volumes[v].optics.x;
    result.smoke = max(raw.x, 0.0) * fire.volumes[v].optics.z * fire.volumes[v].optics.y;
    // Kirchhoff: emission = absorption x Planck. Hot smoke glows through its absorbing part.
    vec3 absorption = vec3(result.soot) + result.smoke * (1.0 - fire.volumes[v].albedo.rgb);
    result.emission = absorption * fireBlackbodyRadiance(emitter) * fire.volumes[v].optics.w;
    return result;
}

#endif // FIRE_FIELD_GLSL
