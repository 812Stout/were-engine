// =============================================================================================
//  pbr_brdf.glsl - metallic-roughness BRDF (Cook-Torrance specular with GGX + Lambert diffuse)
// =============================================================================================
//
// The five building blocks every physically based path in the renderer shares:
//
//   shaders/mesh_pbr.frag      rasterized shading: sun, point lights, image-based lighting
//   shaders/pathtrace.rgen     path tracing: BSDF evaluation and sampling PDFs
//   shaders/env_prefilter.comp picks source mips while prefiltering the specular environment
//   shaders/env_brdf_lut.comp  integrates the split-sum BRDF lookup table
//   shaders/brdf_validate.comp numerical validation (run with --validate-brdf)
//
// PBR_BRDF_IMPLEMENTED below gates the C++ side: CMake reads it, and with 1 the renderer
// generates the prefiltered environment map and BRDF LUT and offers the PBR shading model.
//
// CONVENTIONS (shared by every caller)
//   - All vectors are unit length and in world space.
//   - Dot products are passed in already clamped to [0, 1]. NdotV and NdotL may be exactly 0
//     at grazing angles, so every division is guarded.
//   - 'roughness' is the PERCEPTUAL roughness from the material (glTF metallicRoughness G
//     channel times roughnessFactor), clamped to [0.045, 1] by the callers. The GGX width is
//     alpha = roughness^2 (the Disney/glTF remapping), used identically by D and G and by
//     both direct and image-based lighting.
//   - F0 is the specular reflectance at normal incidence (RGB); callers derive it as
//     mix(vec3(0.04), baseColor, metallic).
//
// VALIDATED PROPERTIES (brdf_validate.comp checks these on the GPU for six roughness values)
//   - D integrates to 1 over the hemisphere when weighted by NdotH.
//   - G lies in [0, 1], is symmetric in (v, l) and tends to 1 at normal incidence.
//   - fresnelSchlick(F0, 1) = F0 and fresnelSchlick(F0, 0) = 1, monotonic in between.
//   - The specular lobe alone (F0 = 1) and specular + diffuse (white dielectric) never reflect
//     more energy than they receive; no input in the valid range produces NaN or infinity.
//   Single scattering only: rough metals lose some energy (no multiple-scattering term).
//
// DIFFUSE / SPECULAR COUPLING
//   The diffuse weight k_d = (1 - F)(1 - metallic) is only energy conserving if F describes the
//   light that does NOT enter the surface. Using the microfacet term F(v.h) for that (a common
//   shortcut) fails at grazing view angles: the validation measured an albedo of 1.55 for a
//   smooth white dielectric. Callers therefore pass diffuseFresnel(): light must transmit into
//   the surface at the light angle and back out at the view angle.
//
// =============================================================================================

#ifndef PBR_BRDF_GLSL
#define PBR_BRDF_GLSL

// 1 = implemented and validated. CMake (CMakeLists.txt) reads this line.
#define PBR_BRDF_IMPLEMENTED 1

#ifndef PI
#define PI 3.14159265359
#endif

// ---------------------------------------------------------------------------------------------
// 1. GGX / Trowbridge-Reitz normal distribution function  D(h)
//
//        D = alpha^2 / (pi * ((n.h)^2 * (alpha^2 - 1) + 1)^2)
//
//    Density of microfacet normals around the half vector. Reference: Walter et al.,
//    "Microfacet Models for Refraction through Rough Surfaces" (2007).
// ---------------------------------------------------------------------------------------------
float distributionGGX(float NdotH, float roughness) {
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    // (n.h)^2 * (alpha^2 - 1) + 1, written to stay accurate when alpha^2 is tiny and n.h -> 1.
    float d = (NdotH * alpha2 - NdotH) * NdotH + 1.0;
    return alpha2 / max(PI * d * d, 1e-12);
}

// ---------------------------------------------------------------------------------------------
// 2. Smith geometry (masking-shadowing) function  G(l, v), height-correlated form
//
//        G = 2 (n.l)(n.v) / ( (n.v) sqrt(a2 + (1 - a2)(n.l)^2) + (n.l) sqrt(a2 + (1 - a2)(n.v)^2) )
//
//    Fraction of microfacets visible from both the light and the viewer. The height-correlated
//    form accounts for masking and shadowing being correlated on the same microsurface, which
//    the separable Schlick-GGX product overestimates. The same alpha = roughness^2 is used for
//    direct lighting and for the BRDF LUT integration. Reference: Heitz, "Understanding the
//    Masking-Shadowing Function in Microfacet-Based BRDFs" (2014).
// ---------------------------------------------------------------------------------------------
float geometrySmith(float NdotV, float NdotL, float roughness) {
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    float lambdaV = NdotL * sqrt(alpha2 + (1.0 - alpha2) * NdotV * NdotV);
    float lambdaL = NdotV * sqrt(alpha2 + (1.0 - alpha2) * NdotL * NdotL);
    float denominator = lambdaV + lambdaL;
    return denominator > 1e-7 ? clamp(2.0 * NdotL * NdotV / denominator, 0.0, 1.0) : 0.0;
}

// ---------------------------------------------------------------------------------------------
// 3. Schlick's Fresnel approximation  F
//
//        F = F0 + (1 - F0) (1 - cosTheta)^5
//
//    cosTheta is v.h for direct lighting and n.v for image-based lighting.
//    Reference: Schlick, "An Inexpensive BRDF Model for Physically-based Rendering" (1994).
// ---------------------------------------------------------------------------------------------
vec3 fresnelSchlick(vec3 F0, float cosTheta) {
    float f = 1.0 - clamp(cosTheta, 0.0, 1.0);
    float f2 = f * f;
    return F0 + (vec3(1.0) - F0) * (f2 * f2 * f);
}

// ---------------------------------------------------------------------------------------------
// 4. Cook-Torrance specular BRDF
//
//        f_spec = D G F / (4 (n.v)(n.l))
//
//    Value per steradian; the caller multiplies by radiance * (n.l). F is passed in so the
//    caller can reuse it for the diffuse weight. The denominator is floored: at grazing
//    angles G falls to zero at the same rate, so the limit is finite.
//    Reference: Cook & Torrance, "A Reflectance Model for Computer Graphics" (1982).
// ---------------------------------------------------------------------------------------------
vec3 cookTorranceSpecular(float NdotV, float NdotL, float NdotH, vec3 F, float roughness) {
    float D = distributionGGX(NdotH, roughness);
    float G = geometrySmith(NdotV, NdotL, roughness);
    return F * (D * G / max(4.0 * NdotV * NdotL, 1e-5));
}

// ---------------------------------------------------------------------------------------------
// 5. Diffuse energy conservation  k_d
//
//        k_d = (1 - F) (1 - metallic)
//
//    Weight of the Lambertian term (baseColor / pi): light reflected specularly (F) is not
//    available for diffuse reflection, and metals have no diffuse response at all.
// ---------------------------------------------------------------------------------------------
vec3 diffuseEnergyConservation(vec3 F, float metallic) {
    return (vec3(1.0) - clamp(F, 0.0, 1.0)) * (1.0 - clamp(metallic, 0.0, 1.0));
}

// ---------------------------------------------------------------------------------------------
// Fresnel term for the diffuse weight of a light arriving at n.l and leaving at n.v:
//
//        F_d = 1 - (1 - F(n.l)) (1 - F(n.v))
//
// i.e. k_d = (1 - F(n.l)) (1 - F(n.v)) (1 - metallic): transmission in times transmission out.
// Symmetric in (l, v), so the BRDF stays reciprocal.
// ---------------------------------------------------------------------------------------------
vec3 diffuseFresnel(vec3 F0, float NdotV, float NdotL) {
    return vec3(1.0) - (vec3(1.0) - fresnelSchlick(F0, NdotL)) * (vec3(1.0) - fresnelSchlick(F0, NdotV));
}

#endif // PBR_BRDF_GLSL
