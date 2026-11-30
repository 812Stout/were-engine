// Fragment-shader side of the material system, shared by the legacy shader (mesh.frag) and
// the PBR shader (mesh_pbr.frag): the per-frame textures, the interpolated vertex inputs and
// the code that turns them into a shading-ready surface description, including parallax
// occlusion mapping and the sun's visibility (cascaded shadow maps or ray queries).
//
// Include after common.glsl. Requires GL_EXT_nonuniform_qualifier, and GL_EXT_ray_query when
// compiled with RAY_TRACING defined (the *_rt.frag.spv variants, used on devices with hardware
// ray tracing).

#ifndef SURFACE_GLSL
#define SURFACE_GLSL

// --- per-frame textures (set 0) ---------------------------------------------------------------
layout(set = 0, binding = 1) uniform sampler2DArrayShadow shadowMap;  // one layer per cascade
layout(set = 0, binding = 2) uniform samplerCube irradianceMap;       // cosine-convolved environment
layout(set = 0, binding = 3) uniform samplerCube prefilteredMap;      // roughness in the mip chain
layout(set = 0, binding = 4) uniform sampler2D brdfLut;               // split-sum scale/bias
layout(set = 0, binding = 5) uniform samplerCube environmentMap;      // the sky itself
#ifdef RAY_TRACING
layout(set = 0, binding = 6) uniform accelerationStructureEXT sceneTlas;
#endif

// --- material textures (set 1) ----------------------------------------------------------------
layout(set = 1, binding = 2) uniform sampler2D textures[];

#ifdef RAY_TRACING
#include "rt_scene.glsl"
#endif

// --- vertex shader outputs --------------------------------------------------------------------
layout(location = 0) in vec3 inWorldPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inTangent;
layout(location = 3) in vec2 inUV;
layout(location = 4) in vec4 inColor;
layout(location = 5) flat in uint inMaterial;

// Everything a lighting model needs to know about the point being shaded.
struct Surface {
    vec3 position;        // world space
    vec3 normal;          // world space shading normal (normal map applied), unit length
    vec3 geometryNormal;  // world space interpolated vertex normal, facing the viewer
    vec3 view;            // unit vector from the surface towards the camera
    vec3 baseColor;       // linear
    float alpha;
    float metallic;       // 0 = dielectric, 1 = metal
    float roughness;      // perceptual roughness, clamped to [0.045, 1]
    float occlusion;      // ambient occlusion from the material, 1 = unoccluded
    vec3 emissive;        // linear radiance
    uint flags;           // MATERIAL_FLAG_*
    float parallaxShadow; // sun visibility from parallax self-shadowing, 1 = lit (or POM inactive)
};

// Values the debug views show; filled in by loadSurface() and sunVisibility().
struct SurfaceDebug {
    float shadowMapVisibility; // cascaded shadow maps, 1 if not evaluated
    float rayTracedVisibility; // ray queries, 1 if not evaluated
    float rayCount;            // shadow rays traced for this fragment
    bool parallax;             // parallax occlusion mapping ran for this fragment
    float parallaxHeight;      // height map value at the displaced UV
    vec2 parallaxOffset;       // UV displacement relative to the parallax depth scale
    float parallaxLayers;      // layers marched / maximum layers
};
SurfaceDebug surfaceDebug;

// --- parallax occlusion mapping -----------------------------------------------------------------
//
// Compiled in with PARALLAX_MAPPING only: the renderer binds those shader variants in frames
// where a material actually uses a height map. Carrying the march in every scene shader costs
// about a tenth of the scene pass even when no material takes the branch.
//
// The height map (1 = surface, 0 = deepest point) is ray marched in tangent space along the
// view direction through 'layers' depth slices; the hit is refined by intersecting the ray
// with the line between the last two samples. All lookups use the screen-space derivatives of
// the undisplaced UV (textureGrad), so mip selection stays stable inside the loop and across
// the discontinuities the displacement creates.
//
// This changes shading only: the rasterized depth, the silhouette, shadow maps, ray-traced
// shadows and the path tracer still see the flat triangle.

#ifdef PARALLAX_MAPPING

float parallaxDepth(uint heightTexture, vec2 uv, vec2 uvDx, vec2 uvDy) {
    return 1.0 - textureGrad(textures[nonuniformEXT(heightTexture)], uv, uvDx, uvDy).r;
}

// viewTS: unit vector towards the camera in tangent space (z > 0). depthScale: UV distance
// that corresponds to the full height range. Returns the displaced UV and the depth of the hit.
vec2 parallaxOcclusionMapping(uint heightTexture, vec2 uv, vec2 uvDx, vec2 uvDy, vec3 viewTS, float depthScale,
                              out float hitDepth, out float layersUsed) {
    // More layers at grazing angles, where the ray crosses more of the height field.
    float layerCount = ceil(mix(frame.pomParams.z, frame.pomParams.y, clamp(viewTS.z, 0.0, 1.0)));
    layerCount = clamp(layerCount, 1.0, 256.0);
    float layerStep = 1.0 / layerCount;
    // UV travelled while descending through the whole height range. Limiting 1/z bounds the
    // stretch (and the texture swimming) at very shallow view angles.
    vec2 uvStep = viewTS.xy / max(viewTS.z, 0.15) * depthScale * layerStep;

    float rayDepth = 0.0;
    float surfaceDepth = parallaxDepth(heightTexture, uv, uvDx, uvDy);
    float previousSurfaceDepth = surfaceDepth;
    vec2 current = uv;
    int count = int(layerCount);
    int steps = 0;
    for (; steps < count && rayDepth < surfaceDepth; ++steps) {
        previousSurfaceDepth = surfaceDepth;
        current -= uvStep;
        rayDepth += layerStep;
        surfaceDepth = parallaxDepth(heightTexture, current, uvDx, uvDy);
    }
    layersUsed = float(steps);
    if (steps == 0) {
        hitDepth = 0.0;
        return uv;
    }
    // Intersect the ray with the height profile between the last two samples.
    float after = surfaceDepth - rayDepth;                           // <= 0: the ray is below the surface
    float before = previousSurfaceDepth - (rayDepth - layerStep);    // >= 0: it was above
    float t = (before - after) > 1e-6 ? clamp(before / (before - after), 0.0, 1.0) : 1.0;
    hitDepth = rayDepth - layerStep * (1.0 - t);
    return current + uvStep * (1.0 - t);
}

// Soft self-shadowing: marches from the displaced point towards the light and measures how
// far the height field rises above the ray. Returns the light's visibility in [0, 1].
float parallaxSelfShadow(uint heightTexture, vec2 uv, vec2 uvDx, vec2 uvDy, vec3 lightTS, float depthScale,
                         float hitDepth) {
    if (lightTS.z <= 0.0 || hitDepth <= 0.002) return 1.0; // back-facing light: N.L handles it; on top: nothing above
    float stepCount = clamp(ceil(mix(frame.pomParams2.z, 4.0, clamp(lightTS.z, 0.0, 1.0))), 1.0, 64.0);
    // UV distance to climb from the hit depth back to the top of the height range.
    vec2 uvTravel = lightTS.xy / max(lightTS.z, 0.15) * depthScale * hitDepth;
    float occlusion = 0.0;
    int count = int(stepCount);
    for (int i = 1; i <= count; ++i) {
        float t = float(i) / stepCount;
        float rayDepth = hitDepth * (1.0 - t);
        float surfaceDepth = parallaxDepth(heightTexture, uv + uvTravel * t, uvDx, uvDy);
        // How far the surface is above the ray; occluders near the shaded point weigh more,
        // which gives a penumbra that widens with distance.
        occlusion = max(occlusion, (rayDepth - surfaceDepth - 0.01) * (1.0 - 0.5 * t));
    }
    return 1.0 - clamp(occlusion * 12.0 * frame.pomParams.w, 0.0, 1.0);
}

#endif // PARALLAX_MAPPING

// Material texture lookup. Displaced coordinates need the derivatives of the undisplaced UV
// (see above); everything else uses the implicit derivatives, which is the faster path and
// what the rasterizer did before parallax mapping existed.
vec4 sampleMaterialTexture(uint index, bool displaced, vec2 uv, vec2 uvDx, vec2 uvDy) {
#ifdef PARALLAX_MAPPING
    if (displaced) return textureGrad(textures[nonuniformEXT(index)], uv, uvDx, uvDy);
#endif
    return texture(textures[nonuniformEXT(index)], uv);
}

// Samples the material and builds the surface. Discards the fragment for alpha-masked
// materials below their cutoff.
Surface loadSurface() {
    Material material = materials[inMaterial];
    Surface s;
    s.flags = material.flags;
    s.position = inWorldPosition;
    s.view = normalize(frame.cameraPosition.xyz - inWorldPosition);
    s.parallaxShadow = 1.0;

    surfaceDebug.shadowMapVisibility = 1.0;
    surfaceDebug.rayTracedVisibility = 1.0;
    surfaceDebug.rayCount = 0.0;
    surfaceDebug.parallax = false;
    surfaceDebug.parallaxHeight = 0.0;
    surfaceDebug.parallaxOffset = vec2(0.0);
    surfaceDebug.parallaxLayers = 0.0;

    // Derivatives of the undisplaced inputs, taken before any branching.
    vec2 uvDx = dFdx(inUV);
    vec2 uvDy = dFdy(inUV);
    vec3 positionDx = dFdx(inWorldPosition);
    vec3 positionDy = dFdy(inWorldPosition);

    // Geometric normal, flipped for back faces of double-sided materials.
    s.geometryNormal = normalize(inNormal);
    if (!gl_FrontFacing) s.geometryNormal = -s.geometryNormal;

    // Tangent frame for normal mapping and parallax mapping.
    vec3 T = vec3(0.0);
    vec3 B = vec3(0.0);
#ifdef PARALLAX_MAPPING
    bool heightMapped = (material.flags & MATERIAL_FLAG_HAS_HEIGHT_MAP) != 0u && (frame.flags & FRAME_FLAG_POM) != 0u;
#else
    const bool heightMapped = false;
#endif
    if ((material.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u || heightMapped) {
        if (dot(inTangent.xyz, inTangent.xyz) > 1e-6) {
            T = normalize(inTangent.xyz - s.geometryNormal * dot(s.geometryNormal, inTangent.xyz));
            B = cross(s.geometryNormal, T) * inTangent.w;
        } else {
            // No vertex tangents: derive a tangent frame from screen-space derivatives.
            vec3 dp2perp = cross(positionDy, s.geometryNormal);
            vec3 dp1perp = cross(s.geometryNormal, positionDx);
            T = dp2perp * uvDx.x + dp1perp * uvDy.x;
            B = dp2perp * uvDx.y + dp1perp * uvDy.y;
            float invMax = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-12));
            T *= invMax;
            B *= invMax;
        }
    }

    // --- parallax occlusion mapping: displace the texture coordinate ---------------------------
    vec2 uv = inUV;
#ifdef PARALLAX_MAPPING
    if (heightMapped) {
        // Fade the effect out with distance: far away it costs samples and only adds noise.
        float fade = 1.0 - smoothstep(frame.pomParams2.x, frame.pomParams2.y, distance(frame.cameraPosition.xyz, inWorldPosition));
        float depthScale = frame.pomParams.x * material.heightScale * fade;
        // The directions on the surface in which u and v increase, solved from the screen-space
        // derivatives (dP = dP/du * du + dP/dv * dv). The march must follow the texture's own
        // axes; the vertex bitangent cannot be used for that because its sign depends on the
        // asset's tangent convention (in glTF it usually runs against v).
        float uvDeterminant = uvDx.x * uvDy.y - uvDy.x * uvDx.y;
        float uvSign = uvDeterminant < 0.0 ? -1.0 : 1.0;
        vec3 Tu = (positionDx * uvDy.y - positionDy * uvDx.y) * uvSign;
        vec3 Bv = (positionDy * uvDx.x - positionDx * uvDy.x) * uvSign;
        vec3 Tn = Tu * inversesqrt(max(dot(Tu, Tu), 1e-30));
        vec3 Bn = Bv * inversesqrt(max(dot(Bv, Bv), 1e-30));
        vec3 viewTS = vec3(dot(s.view, Tn), dot(s.view, Bn), dot(s.view, s.geometryNormal));
        if (depthScale > 1e-7 && viewTS.z > 1e-3 && abs(uvDeterminant) > 1e-20) {
            float hitDepth;
            float layersUsed;
            uv = parallaxOcclusionMapping(material.heightTexture, inUV, uvDx, uvDy, viewTS, depthScale, hitDepth, layersUsed);
            // Textures that do not tile must not wrap around at the border of the surface.
            if ((material.flags & MATERIAL_FLAG_UV_CLAMP) != 0u) uv = clamp(uv, vec2(0.0), vec2(1.0));

            if ((frame.flags & FRAME_FLAG_POM_SELF_SHADOW) != 0u) {
                vec3 L = normalize(frame.sunDirection.xyz);
                vec3 lightTS = vec3(dot(L, Tn), dot(L, Bn), dot(L, s.geometryNormal));
                s.parallaxShadow = parallaxSelfShadow(material.heightTexture, uv, uvDx, uvDy, lightTS, depthScale, hitDepth);
            }
            surfaceDebug.parallax = true;
            surfaceDebug.parallaxOffset = (uv - inUV) / depthScale;
            surfaceDebug.parallaxLayers = layersUsed / max(frame.pomParams.z, 1.0);
        }
        surfaceDebug.parallaxHeight = textureGrad(textures[nonuniformEXT(material.heightTexture)], uv, uvDx, uvDy).r;
    }
#endif

    // --- material textures at the (possibly displaced) coordinate ------------------------------
    vec4 baseColor = sampleMaterialTexture(material.baseColorTexture, heightMapped, uv, uvDx, uvDy) * material.baseColorFactor;
    if ((frame.flags & FRAME_FLAG_VERTEX_COLORS) != 0u) baseColor *= inColor;
    if ((material.flags & MATERIAL_FLAG_ALPHA_MASK) != 0u && baseColor.a < material.alphaCutoff) discard;
    s.baseColor = baseColor.rgb;
    s.alpha = (material.flags & MATERIAL_FLAG_ALPHA_BLEND) != 0u ? baseColor.a : 1.0;
    // Rasterizer approximation of transmission: blended, mostly see-through (the path tracer
    // computes the real reflection / refraction).
    if ((material.flags & MATERIAL_FLAG_TRANSMISSIVE) != 0u) s.alpha *= 1.0 - 0.85 * clamp(material.transmission.x, 0.0, 1.0);

    s.normal = s.geometryNormal;
    if ((material.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
        // Normal maps store x and y only (BC5 has two channels); z follows from unit length.
        vec3 tangentNormal;
        tangentNormal.xy = sampleMaterialTexture(material.normalTexture, heightMapped, uv, uvDx, uvDy).xy * 2.0 - 1.0;
        tangentNormal.z = sqrt(max(1.0 - dot(tangentNormal.xy, tangentNormal.xy), 0.0));
        tangentNormal.xy *= material.normalScale;
        s.normal = normalize(T * tangentNormal.x + B * tangentNormal.y + s.geometryNormal * tangentNormal.z);
    }

    // glTF packs roughness in G and metalness in B.
    vec4 metalRough = sampleMaterialTexture(material.metallicRoughnessTexture, heightMapped, uv, uvDx, uvDy);
    s.roughness = clamp(metalRough.g * material.roughnessFactor, 0.045, 1.0);
    s.metallic = clamp(metalRough.b * material.metallicFactor, 0.0, 1.0);

    float occlusion = sampleMaterialTexture(material.occlusionTexture, heightMapped, uv, uvDx, uvDy).r;
    s.occlusion = mix(1.0, occlusion, material.occlusionStrength);

    s.emissive = sampleMaterialTexture(material.emissiveTexture, heightMapped, uv, uvDx, uvDy).rgb * material.emissiveFactor;
    return s;
}

// --- sun shadows: cascaded shadow maps ---------------------------------------------------------

// Returns the sun's visibility in [0, 1] (1 = fully lit) and the cascade that was sampled.
float shadowMapVisibility(vec3 worldPosition, vec3 geometryNormal, out uint cascade) {
    uint cascadeCount = uint(frame.shadowParams.w);
    float viewDepth = -(frame.view * vec4(worldPosition, 1.0)).z;
    cascade = cascadeCount - 1u;
    for (uint i = 0u; i < cascadeCount; ++i) {
        if (viewDepth < frame.cascadeSplits[i]) {
            cascade = i;
            break;
        }
    }
    float shadowEnd = frame.cascadeSplits[cascadeCount - 1u];
    if (viewDepth >= shadowEnd) return 1.0;

    // Offsetting the receiver along its normal by a few shadow texels removes acne on surfaces
    // that graze the light without the peter-panning a large depth bias would cause.
    float NdotL = dot(geometryNormal, normalize(frame.sunDirection.xyz));
    float offsetScale = frame.shadowParams.y * frame.cascadeTexelWorld[cascade] * clamp(1.0 - NdotL, 0.2, 1.0);
    vec4 clip = frame.cascadeViewProj[cascade] * vec4(worldPosition + geometryNormal * offsetScale, 1.0);
    vec3 coord = vec3(clip.xy * 0.5 + 0.5, clip.z);
    if (coord.z >= 1.0) return 1.0;

    // Percentage-closer filtering: each tap is a hardware 2x2 bilinear comparison.
    int radius = int(frame.shadowParams.z);
    float texel = frame.shadowParams.x;
    float sum = 0.0;
    for (int y = -radius; y <= radius; ++y)
        for (int x = -radius; x <= radius; ++x)
            sum += texture(shadowMap, vec4(coord.xy + vec2(x, y) * texel, float(cascade), coord.z));
    float taps = float((2 * radius + 1) * (2 * radius + 1));
    float visibility = sum / taps;

    // Fade out over the last tenth of the shadow distance instead of ending abruptly.
    return mix(visibility, 1.0, smoothstep(shadowEnd * 0.9, shadowEnd, viewDepth));
}

// --- sun shadows: hardware ray tracing (ray queries) -------------------------------------------

#ifdef RAY_TRACING

// 1 if nothing blocks the ray, 0 otherwise. Opaque geometry terminates the traversal inside
// the acceleration structure; only alpha-tested and blended triangles come back as candidates.
float traceShadowRay(vec3 origin, vec3 direction, float maxDistance) {
    rayQueryEXT query;
    rayQueryInitializeEXT(query, sceneTlas, gl_RayFlagsTerminateOnFirstHitEXT, 0xFFu, origin, 0.0, direction, maxDistance);
    uint candidates = 0u;
    while (rayQueryProceedEXT(query)) {
        // GPU safety: at most 256 non-opaque candidates per shadow ray; beyond that it counts as blocked.
        if (++candidates > 256u) return 0.0;
        if (rayQueryGetIntersectionTypeEXT(query, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
        uint geometryIndex = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query, false)) +
                             uint(rayQueryGetIntersectionGeometryIndexEXT(query, false));
        RtGeometry geometry = rtGeometries[geometryIndex];
        // Blended surfaces (decals) cast no shadow, as in the shadow map passes.
        if ((geometry.flags & RT_GEOMETRY_ALPHA_BLEND) != 0u) continue;
        // Non-opaque for another reason (a point light's fixture, see rt_scene.glsl): it blocks the sun.
        if ((geometry.flags & RT_GEOMETRY_ALPHA_MASK) == 0u) {
            rayQueryConfirmIntersectionEXT(query);
            continue;
        }
        // Alpha-masked: the hit counts only where the material is opaque enough (texture alpha
        // times factor times vertex colour alpha, as everywhere else).
        Material material = materials[geometry.material];
        uint primitive = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, false));
        vec2 barycentrics = rayQueryGetIntersectionBarycentricsEXT(query, false);
        vec2 uv = rtTriangleUv(geometry, primitive, barycentrics);
        float alpha = textureLod(textures[nonuniformEXT(material.baseColorTexture)], uv, 0.0).a * material.baseColorFactor.a;
        if ((frame.flags & FRAME_FLAG_VERTEX_COLORS) != 0u) alpha *= rtTriangleVertexAlpha(geometry, primitive, barycentrics);
        if (alpha >= material.alphaCutoff) rayQueryConfirmIntersectionEXT(query);
    }
    return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}

// Sun visibility from one hard shadow ray, or from several rays spread over the sun's disc.
float rayTracedVisibility(vec3 worldPosition, vec3 geometryNormal) {
    vec3 L = normalize(frame.sunDirection.xyz);
    // A surface that faces away from the sun is unlit without tracing anything.
    if (dot(geometryNormal, L) <= 0.0) return 0.0;

    // Leave the surface robustly (floating point), plus a small world-space bias that hides
    // the faceting of coarsely tessellated curved surfaces (the shadow terminator).
    vec3 origin = rtOffsetRayOrigin(worldPosition, geometryNormal) + geometryNormal * frame.rtParams.x;
    const float maxDistance = 1.0e4;

    int rays = int(frame.rtParams.w);
    float radius = frame.rtParams.z;
    if (rays <= 0 || radius <= 0.0) {
        surfaceDebug.rayCount += 1.0;
        return traceShadowRay(origin, L, maxDistance);
    }

    // Soft shadows: directions on a Vogel disc inside the sun's cone, rotated per pixel
    // (interleaved gradient noise) so banding turns into fine noise.
    vec3 up = abs(L.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 X = normalize(cross(up, L));
    vec3 Y = cross(L, X);
    float rotation = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float spread = tan(radius);
    float sum = 0.0;
    for (int i = 0; i < rays; ++i) {
        float r = sqrt((float(i) + 0.5) / float(rays)) * spread;
        float phi = float(i) * 2.39996323 + rotation;
        sum += traceShadowRay(origin, normalize(L + (X * cos(phi) + Y * sin(phi)) * r), maxDistance);
    }
    surfaceDebug.rayCount += float(rays);
    return sum / float(rays);
}

#endif // RAY_TRACING

// Returns the sun's visibility in [0, 1] (1 = fully lit) with the technique the frame selects,
// and the shadow cascade that covers the point (0 when shadow maps are not evaluated).
float sunVisibility(vec3 worldPosition, vec3 geometryNormal, out uint cascade) {
    cascade = 0u;
    bool mapsAvailable = (frame.flags & FRAME_FLAG_SHADOWS) != 0u;
    bool raysAvailable = false;
#ifdef RAY_TRACING
    raysAvailable = (frame.flags & FRAME_FLAG_RT_SHADOWS) != 0u;
#endif
    // Split-screen comparison: shadow maps left of the divider, ray traced to the right.
    bool compare = (frame.flags & FRAME_FLAG_SHADOW_COMPARE) != 0u;
    bool useRays = raysAvailable && (!mapsAvailable || !compare || gl_FragCoord.x >= frame.rtParams.y);
    bool useMaps = mapsAvailable && !useRays;
    if (frame.debugView == DEBUG_VIEW_SHADOW_DIFFERENCE) {
        useMaps = mapsAvailable;
        useRays = raysAvailable;
    }

    float visibility = 1.0;
    if (useMaps) {
        surfaceDebug.shadowMapVisibility = shadowMapVisibility(worldPosition, geometryNormal, cascade);
        visibility = surfaceDebug.shadowMapVisibility;
    }
#ifdef RAY_TRACING
    if (useRays) {
        surfaceDebug.rayTracedVisibility = rayTracedVisibility(worldPosition, geometryNormal);
        visibility = surfaceDebug.rayTracedVisibility;
    }
#endif
    return visibility;
}

// --- debug views -------------------------------------------------------------------------------

vec3 heatColor(float t) {
    t = clamp(t, 0.0, 1.0);
    return clamp(vec3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), 0.0, 1.0);
}

// Writes the colour of a material/diagnostic debug view. Returns false for views that are
// produced by the normal lighting path (lit, lighting only).
bool debugViewColor(Surface s, float visibility, uint cascade, out vec3 color) {
    color = vec3(0.0);
    switch (frame.debugView) {
    case DEBUG_VIEW_ALBEDO: color = s.baseColor; return true;
    case DEBUG_VIEW_NORMAL: color = pow(s.normal * 0.5 + 0.5, vec3(2.2)); return true;
    case DEBUG_VIEW_GEOMETRY_NORMAL: color = pow(s.geometryNormal * 0.5 + 0.5, vec3(2.2)); return true;
    case DEBUG_VIEW_ROUGHNESS: color = vec3(pow(s.roughness, 2.2)); return true;
    case DEBUG_VIEW_METALLIC: color = vec3(pow(s.metallic, 2.2)); return true;
    case DEBUG_VIEW_UV: color = vec3(fract(inUV), 0.0); return true;
    case DEBUG_VIEW_DEPTH: color = depthViewColor(length(frame.cameraPosition.xyz - inWorldPosition)); return true;
    case DEBUG_VIEW_OCCLUSION: color = vec3(pow(s.occlusion, 2.2)); return true;
    case DEBUG_VIEW_EMISSIVE: color = s.emissive; return true;
    case DEBUG_VIEW_SHADOW_FACTOR: color = vec3(visibility * s.parallaxShadow); return true;
    case DEBUG_VIEW_RT_SHADOW: color = vec3(surfaceDebug.rayTracedVisibility); return true;
    case DEBUG_VIEW_SHADOW_DIFFERENCE: {
        // Black = both techniques agree; towards red = the shadow map is darker than the ray
        // traced result, towards blue = it is brighter (light leaking, missing contact shadows).
        float difference = surfaceDebug.shadowMapVisibility - surfaceDebug.rayTracedVisibility;
        float luma = 0.04 + 0.08 * dot(s.baseColor, vec3(0.2126, 0.7152, 0.0722));
        color = vec3(luma) + vec3(max(-difference, 0.0), 0.0, max(difference, 0.0));
        return true;
    }
    case DEBUG_VIEW_RAY_COUNT:
        // Rasterizer: shadow rays per fragment. Blue = 1 ray, red = 16; dark = none.
        color = surfaceDebug.rayCount < 0.5 ? vec3(0.02) : heatColor((surfaceDebug.rayCount - 1.0) / 15.0);
        return true;
    case DEBUG_VIEW_POM_HEIGHT: {
        float luma = dot(s.baseColor, vec3(0.2126, 0.7152, 0.0722));
        // Materials without a height map are tinted blue so they cannot be mistaken for height data.
        color = (s.flags & MATERIAL_FLAG_HAS_HEIGHT_MAP) != 0u ? vec3(pow(surfaceDebug.parallaxHeight, 2.2))
                                                              : vec3(0.02, 0.03, 0.08) + 0.05 * luma;
        return true;
    }
    case DEBUG_VIEW_POM_DISPLACEMENT: {
        float luma = dot(s.baseColor, vec3(0.2126, 0.7152, 0.0722));
        // Red/green = direction and amount of the UV shift (grey = none), blue = share of the
        // layer budget that was marched.
        color = surfaceDebug.parallax ? vec3(clamp(0.5 + surfaceDebug.parallaxOffset * 0.25, 0.0, 1.0), surfaceDebug.parallaxLayers)
                                      : vec3(0.02, 0.03, 0.08) + 0.05 * luma;
        return true;
    }
    case DEBUG_VIEW_SHADOW_CASCADES: {
        const vec3 tints[4] = vec3[4](vec3(1.0, 0.25, 0.25), vec3(0.25, 1.0, 0.25), vec3(0.3, 0.4, 1.0),
                                      vec3(1.0, 0.9, 0.2));
        float viewDepth = -(frame.view * vec4(s.position, 1.0)).z;
        bool covered = (frame.flags & FRAME_FLAG_SHADOWS) != 0u &&
                       viewDepth < frame.cascadeSplits[uint(frame.shadowParams.w) - 1u];
        vec3 tint = covered ? tints[cascade] : vec3(0.5);
        float luma = dot(s.baseColor, vec3(0.2126, 0.7152, 0.0722));
        color = tint * (0.15 + 0.85 * luma) * (0.35 + 0.65 * visibility);
        return true;
    }
    case DEBUG_VIEW_MIP_LEVEL: {
        // Blue = mip 0 (full resolution in use), red = mip 8 and beyond. Queried only here: the
        // view is selected by a uniform, so derivatives stay well defined.
        uint texture = materials[inMaterial].baseColorTexture;
        float lod = textureQueryLod(textures[nonuniformEXT(texture)], inUV).x;
        color = heatColor(lod / 8.0) * (0.3 + 0.7 * dot(s.baseColor, vec3(0.333)));
        return true;
    }
    case DEBUG_VIEW_LIGHT_COUNT: {
        uint count = 0u;
        for (uint i = 0u; i < frame.lightCount; ++i) {
            vec3 toLight = frame.lights[i].positionRange.xyz - s.position;
            if (dot(toLight, toLight) < frame.lights[i].positionRange.w * frame.lights[i].positionRange.w) ++count;
        }
        // Blue = 1 light, red = 8 or more; black = no point light reaches the pixel.
        color = count == 0u ? vec3(0.02) : heatColor(float(count - 1u) / 7.0);
        return true;
    }
    default: return false;
    }
}

#endif // SURFACE_GLSL
