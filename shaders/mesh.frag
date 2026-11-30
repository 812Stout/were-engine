#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#ifdef RAY_TRACING
#extension GL_EXT_ray_query : require // sun shadows from ray queries (mesh*_rt.frag.spv)
#endif

// Legacy lighting model (Phase 1, kept as an alternative to the PBR shader):
// Lambert diffuse + normalized Blinn-Phong specular whose exponent follows the roughness,
// with sun shadows (shadow maps or ray queries), material occlusion, diffuse environment
// lighting and parallax occlusion mapping from surface.glsl.
// Output is linear HDR radiance; exposure and tone mapping happen in tonemap.frag.

#include "common.glsl"
#include "surface.glsl"

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

vec3 shadeBlinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 diffuseColor, vec3 specularColor, float roughness) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    vec3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float alpha = roughness * roughness;
    float shininess = clamp(2.0 / max(alpha * alpha, 1e-4) - 2.0, 1.0, 2048.0);
    float specular = (shininess + 8.0) / (8.0 * PI) * pow(NdotH, shininess);
    return (diffuseColor / PI + specularColor * specular) * radiance * NdotL;
}

void main() {
    Surface s = loadSurface();

    uint cascade;
    float visibility = sunVisibility(s.position, s.geometryNormal, cascade);

    vec3 debugColor;
    if (debugViewColor(s, visibility, cascade, debugColor)) {
        outColor = vec4(debugColor, s.alpha);
        return;
    }

    vec3 albedo = frame.debugView == DEBUG_VIEW_LIGHTING ? vec3(0.6) : s.baseColor;
    vec3 diffuseColor = albedo * (1.0 - s.metallic);
    vec3 specularColor = mix(vec3(0.04), albedo, s.metallic);

    // Ambient: the environment's irradiance map (stores E / pi, so albedo * value is the
    // Lambert response) or the Phase 1 two-colour hemisphere.
    vec3 ambient;
    if ((frame.flags & FRAME_FLAG_ENVIRONMENT_LIGHTING) != 0u)
        ambient = texture(irradianceMap, s.normal).rgb * frame.environmentParams.x;
    else
        ambient = mix(frame.ambientGround.rgb, frame.ambientSky.rgb, s.normal.y * 0.5 + 0.5);
    vec3 color = ambient * (diffuseColor + specularColor * 0.5) * s.occlusion;

    color += visibility * s.parallaxShadow *
             shadeBlinnPhong(s.normal, s.view, normalize(frame.sunDirection.xyz), frame.sunColor.rgb, diffuseColor,
                             specularColor, s.roughness);

    for (uint i = 0u; i < frame.lightCount; ++i) {
        vec3 toLight = frame.lights[i].positionRange.xyz - s.position;
        float distanceSq = dot(toLight, toLight);
        float attenuation = pointLightAttenuation(distanceSq, frame.lights[i].positionRange.w);
        if (attenuation <= 0.0) continue;
        color += shadeBlinnPhong(s.normal, s.view, toLight * inversesqrt(max(distanceSq, 1e-8)),
                                 frame.lights[i].color.rgb * attenuation, diffuseColor, specularColor, s.roughness);
    }

    color += s.emissive;
    outColor = vec4(color * frame.environmentParams.w, s.alpha); // pre-exposed HDR (render_settings.h)
}
