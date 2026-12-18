cmake_minimum_required(VERSION 3.24)
project(SponzaRenderer VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Development builds: validation layers, assertions and the debug tooling default to on.
option(SPONZA_DEV_BUILD "Enable Vulkan validation, assertions and debug tooling by default" ON)
option(SPONZA_ENABLE_PROFILING "Compile in the CPU/GPU profilers" ON)
set(SPONZA_DEFAULT_SCENE "${CMAKE_SOURCE_DIR}/assets/test_scenes/fire_demo/fire_demo.gltf"
    CACHE FILEPATH "Scene loaded when --scene is not given")

find_package(VulkanHeaders CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(unofficial-openfbx CONFIG REQUIRED)
find_path(CGLTF_INCLUDE_DIR "cgltf.h" REQUIRED)
find_path(STB_INCLUDE_DIR "stb_image.h" REQUIRED)

set(_vcpkg_prefix "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}")
find_program(GLSLANG_EXECUTABLE NAMES glslang glslangValidator
             HINTS "${_vcpkg_prefix}/tools/glslang" REQUIRED)

add_executable(sponza_renderer
    src/main.cpp
    src/core/log.cpp
    src/core/hang_watchdog.cpp
    src/debug/scene_validation.cpp
    src/core/assert.cpp
    src/core/window.cpp
    src/core/application.cpp
    src/core/application_ui.cpp
    src/core/application_explore.cpp
    src/core/application_audit.cpp
    src/core/application_bench.cpp
    src/core/settings_file.cpp
    src/camera/free_camera.cpp
    src/renderer/vk_common.cpp
    src/renderer/vulkan_context.cpp
    src/renderer/swapchain.cpp
    src/renderer/gpu_resources.cpp
    src/renderer/pipeline.cpp
    src/renderer/gpu_scene.cpp
    src/renderer/acceleration_structures.cpp
    src/renderer/path_tracer.cpp
    src/renderer/raster_gbuffer.cpp
    src/renderer/screen_space_lighting.cpp
    src/renderer/rt_compile_guard.cpp
    src/renderer/gpu_breadcrumbs.cpp
    src/core/window_state.cpp
    src/renderer/rt_compile_guard_test.cpp
    src/renderer/denoiser.cpp
    src/renderer/ray_reconstruction.cpp
    src/renderer/render_safety_test.cpp
    src/renderer/light_sampling.cpp
    src/debug/image_metrics.cpp
    src/renderer/shadow_maps.cpp
    src/renderer/environment.cpp
    src/renderer/brdf_validation.cpp
    src/renderer/post_process.cpp
    src/renderer/renderer.cpp
    src/scene/scene_loader.cpp
    src/scene/fbx_loader.cpp
    src/scene/texture_processing.cpp
    src/scene/material_overrides.cpp
    src/debug/debug_markers.cpp
    src/debug/cpu_profiler.cpp
    src/debug/gpu_profiler.cpp
    src/debug/debug_font.cpp
    src/debug/debug_draw.cpp
    src/debug/debug_renderer.cpp
    src/debug/performance_overlay.cpp
    src/debug/dev_ui.cpp
    src/explore/collision_world.cpp
    src/explore/character_controller.cpp
    src/audio/audio_library.cpp
    src/audio/audio_engine.cpp
    src/audio/environment_audio.cpp
    src/audio/weather_audio.cpp
    src/weather/weather_params.cpp
    src/weather/atmosphere_model.cpp
    src/weather/spectral.cpp
    src/weather/cloud_optics.cpp
    src/weather/astronomy.cpp
    src/weather/hydrology.cpp
    src/weather/weather_system.cpp
    src/weather/weather_test.cpp
    src/renderer/weather_renderer.cpp
    src/core/application_weather.cpp
    src/fire/fire_params.cpp
    src/fire/fire_blackbody.cpp
    src/fire/vdb_frame.cpp
    src/fire/vdb_stream.cpp
    src/fire/fire_test.cpp
    src/renderer/fire_simulation.cpp
    src/renderer/fire_renderer.cpp
    src/renderer/camera_optics.cpp
    src/renderer/volumetric_lighting.cpp
    src/core/application_fire.cpp
    # Dear ImGui Vulkan backend, vendored unmodified and compiled against volk (see its README).
    third_party/imgui_backends/imgui_impl_vulkan.cpp
)
set_source_files_properties(third_party/imgui_backends/imgui_impl_vulkan.cpp PROPERTIES COMPILE_OPTIONS "/W0")
# miniaudio + stb_vorbis implementations: the optimizer-stage warning C4701 inside stb_vorbis ignores #pragma warning.
set_source_files_properties(src/audio/audio_engine.cpp PROPERTIES COMPILE_OPTIONS "/wd4701;/wd4703")

target_include_directories(sponza_renderer PRIVATE src third_party/imgui_backends ${CGLTF_INCLUDE_DIR}
                           ${STB_INCLUDE_DIR})
target_link_libraries(sponza_renderer PRIVATE
    Vulkan::Headers volk::volk_headers GPUOpen::VulkanMemoryAllocator glfw glm::glm imgui::imgui unofficial::openfbx::openfbx)

set(SHADER_SRC_DIR "${CMAKE_SOURCE_DIR}/shaders")
set(PBR_BRDF_FILE "${SHADER_SRC_DIR}/pbr_brdf.glsl")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PBR_BRDF_FILE}")
file(STRINGS "${PBR_BRDF_FILE}" pbr_define REGEX "^[ \t]*#[ \t]*define[ \t]+PBR_BRDF_IMPLEMENTED[ \t]+")
if(NOT pbr_define MATCHES "PBR_BRDF_IMPLEMENTED[ \t]+([01])([ \t]|$)")
    message(FATAL_ERROR "Expected PBR_BRDF_IMPLEMENTED to be 0 or 1 in ${PBR_BRDF_FILE}")
endif()
set(pbr_implemented "${CMAKE_MATCH_1}")

target_compile_definitions(sponza_renderer PRIVATE
    SPZ_PBR_BRDF_IMPLEMENTED=${pbr_implemented}
    IMGUI_IMPL_VULKAN_USE_VOLK
    VK_NO_PROTOTYPES
    VMA_STATIC_VULKAN_FUNCTIONS=0
    VMA_DYNAMIC_VULKAN_FUNCTIONS=1
    GLFW_INCLUDE_NONE
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    GLM_ENABLE_EXPERIMENTAL
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
    SPZ_DEV_BUILD=$<BOOL:${SPONZA_DEV_BUILD}>
    SPZ_ENABLE_ASSERTS=$<BOOL:${SPONZA_DEV_BUILD}>
    SPZ_ENABLE_PROFILING=$<BOOL:${SPONZA_ENABLE_PROFILING}>
    SPZ_DEFAULT_SCENE="${SPONZA_DEFAULT_SCENE}"
    SPZ_DEFAULT_CACHE_DIR="${CMAKE_SOURCE_DIR}/cache"
    SPZ_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

# ---------------------------------------------------------------------------------------------
# NVIDIA DLSS Ray Reconstruction (optional): the NGX SDK from github.com/NVIDIA/DLSS, used
# unmodified under the NVIDIA RTX SDKs License (see README). Without it the engine builds and
# runs with the custom denoiser only.
# ---------------------------------------------------------------------------------------------
set(WERE_DLSS_SDK_DIR "${CMAKE_SOURCE_DIR}/sdk_downloads/dlss" CACHE PATH "NVIDIA DLSS SDK (NGX) root")
set(_ngx_lib "${WERE_DLSS_SDK_DIR}/lib/Windows_x86_64/x64/nvsdk_ngx_d.lib")
set(_ngx_dll "${WERE_DLSS_SDK_DIR}/lib/Windows_x86_64/rel/nvngx_dlssd.dll")
if(WIN32 AND EXISTS "${WERE_DLSS_SDK_DIR}/include/nvsdk_ngx_vk.h" AND EXISTS "${_ngx_lib}" AND EXISTS "${_ngx_dll}")
    message(STATUS "DLSS Ray Reconstruction: NGX SDK found at ${WERE_DLSS_SDK_DIR}")
    target_compile_definitions(sponza_renderer PRIVATE WERE_HAS_DLSS=1)
    target_include_directories(sponza_renderer SYSTEM PRIVATE "${WERE_DLSS_SDK_DIR}/include")
    # nvsdk_ngx_d: dynamic CRT (/MD), matching both presets.
    target_link_libraries(sponza_renderer PRIVATE "${_ngx_lib}" advapi32)
    target_link_options(sponza_renderer PRIVATE /ignore:4099) # the SDK library ships without PDBs
    add_custom_command(TARGET sponza_renderer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_ngx_dll}" "$<TARGET_FILE_DIR:sponza_renderer>"
        COMMENT "Copying nvngx_dlssd.dll (DLSS Ray Reconstruction) next to the executable"
        VERBATIM)
else()
    message(STATUS "DLSS Ray Reconstruction: NGX SDK not found (WERE_DLSS_SDK_DIR=${WERE_DLSS_SDK_DIR}); custom denoiser only")
    target_compile_definitions(sponza_renderer PRIVATE WERE_HAS_DLSS=0)
endif()

# ---------------------------------------------------------------------------------------------
# Volumetric fire: OpenVDB reads .vdb sequences (Blender, Houdini), NanoVDB (vendored, header only)
# is the GPU format. Without OpenVDB the engine still renders its own fire simulations.
# ---------------------------------------------------------------------------------------------
target_include_directories(sponza_renderer SYSTEM PRIVATE third_party/nanovdb)
list(APPEND CMAKE_MODULE_PATH "${_vcpkg_prefix}/share/openvdb")
find_package(OpenVDB QUIET)
if(TARGET OpenVDB::openvdb)
    message(STATUS "Volumetric fire: OpenVDB found, .vdb sequences supported")
    target_compile_definitions(sponza_renderer PRIVATE WERE_HAS_OPENVDB=1)
    target_link_libraries(sponza_renderer PRIVATE OpenVDB::openvdb)
    # OpenVDB's find module names blosc without its target: a static build then lacks the library.
    find_package(blosc CONFIG QUIET)
    if(TARGET blosc_static)
        target_link_libraries(sponza_renderer PRIVATE blosc_static)
    endif()
    if(MSVC)
        set_source_files_properties(src/fire/vdb_frame.cpp PROPERTIES COMPILE_OPTIONS "/bigobj;/wd4146;/wd4996")
    endif()
else()
    message(STATUS "Volumetric fire: OpenVDB not found; .vdb sequences are not supported by this build")
    target_compile_definitions(sponza_renderer PRIVATE WERE_HAS_OPENVDB=0)
endif()

if(MSVC)
    target_compile_options(sponza_renderer PRIVATE /W4 /permissive- /utf-8 /MP
        /wd4100   # unreferenced formal parameter
        /wd4324   # structure padded due to alignment
    )
endif()

# ---------------------------------------------------------------------------------------------
# Shaders: GLSL -> SPIR-V next to the executable (bin/shaders/*.spv)
# ---------------------------------------------------------------------------------------------
set(SHADER_OUT_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders")
set(SHADER_SOURCES
    mesh.vert mesh.frag mesh_pbr.frag overdraw.frag
    shadow.vert shadow_masked.frag shadow_preview.vert shadow_preview.frag
    sky.vert sky.frag fullscreen.vert tonemap.frag fxaa.frag
    env_equirect_to_cube.comp env_irradiance.comp env_prefilter.comp env_brdf_lut.comp brdf_validate.comp
    debug_line.vert debug_line.frag debug_2d.vert debug_2d.frag
    # Path tracing pipeline (hardware ray tracing) and its accumulation pass.
    pathtrace.rgen pathtrace.rchit pathtrace.rahit pathtrace.rmiss pathtrace_shadow.rmiss pt_accumulate.comp
    denoise_temporal.comp denoise_variance.comp denoise_atrous.comp denoise_composite.comp denoise_taa.comp
    atmo_transmittance.comp atmo_multiscatter.comp atmo_skyview.comp weather_noise.comp weather_map.comp cloud_shadow.comp sky_render.comp sky_resolve.comp
    weather_composite.comp cloud_layer.comp sky_lighting.comp star_splat.comp scene_meter.comp
    # Hybrid renderer: raster G-buffer infrastructure (stage 1).
    hiz_build.comp gbuffer_debug.comp
    # Hybrid renderer: screen-space indirect lighting and reflections (stage 2).
    ssilvb_trace.comp ssilvb_temporal.comp ssilvb_denoise.comp ssr_trace.comp ssr_temporal.comp ssl_resolve.comp
    # Volumetric fire and smoke.
    fire_medium.comp fire_cells.comp fire_cdf.comp fire_light.comp fire_march.comp fire_temporal.comp fire_filter.comp
    fire_composite.comp
    # Camera optics: bloom, lens flare.
    optics_down.comp optics_up.comp optics_sun.comp optics_ghost.vert optics_ghost.frag optics_composite.comp
    # Volumetric lighting: light shafts in dust, haze and the weather's air.
    volumetric_guide.comp volumetric_enclosure.comp volumetric_trace.comp volumetric_temporal.comp volumetric_filter.comp
    volumetric_composite.comp)

set(SHADER_OUTPUTS "")
# compile_shader(<source> <output name> [defines...])
function(compile_shader shader output)
    set(_out "${SHADER_OUT_DIR}/${output}.spv")
    set(_defines "")
    foreach(define ${ARGN})
        list(APPEND _defines "-D${define}")
    endforeach()
    add_custom_command(
        OUTPUT "${_out}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_OUT_DIR}"
        COMMAND "${GLSLANG_EXECUTABLE}" -V --target-env vulkan1.3 "-I${SHADER_SRC_DIR}"
                "-I${CMAKE_SOURCE_DIR}/third_party/nanovdb" ${_defines}
                --depfile "${_out}.d" -o "${_out}" "${SHADER_SRC_DIR}/${shader}"
        DEPENDS "${SHADER_SRC_DIR}/${shader}"
        DEPFILE "${_out}.d"
        COMMENT "Compiling shader ${output}"
        VERBATIM)
    list(APPEND SHADER_OUTPUTS "${_out}")
    set(SHADER_OUTPUTS "${SHADER_OUTPUTS}" PARENT_SCOPE)
endfunction()

foreach(shader ${SHADER_SOURCES})
    compile_shader(${shader} ${shader})
endforeach()
# Variants of the scene shaders with ray-query sun shadows, used on devices with hardware ray
# tracing (they need the acceleration structure and geometry bindings).
# Scene fragment shader variants: a frame binds the leanest one that covers what it does.
compile_shader(mesh.frag mesh_rt.frag RAY_TRACING)
compile_shader(shadow.vert shadow_masked.vert ALPHA_TESTED)
# Path tracer ray generation variants: [_ser] shader execution reordering, [_env] environment
# importance sampling, [_glass] transmission (scenes with transmissive materials), [_ris] the
# experimental emissive RIS, [_rr] DLSS Ray Reconstruction guide buffers, [_split] the custom
# denoiser's separate specular signal, [_wx] weather, [_fire] volumetric fire. Dormant code costs registers (occupancy), so each frame
# binds the leanest variant that covers what it does. pathtrace.rgen itself is the plain one.
foreach(ser IN ITEMS "" "_ser")
    foreach(env IN ITEMS "" "_env")
        foreach(glass IN ITEMS "" "_glass")
            foreach(ris IN ITEMS "" "_ris")
              foreach(mode IN ITEMS "" "_rr" "_split")
               foreach(wx IN ITEMS "" "_wx")
                foreach(fire IN ITEMS "" "_fire")
                set(_name "pathtrace${ser}${env}${glass}${ris}${mode}${wx}${fire}.rgen")
                if(_name STREQUAL "pathtrace.rgen" OR (ris AND fire)) # fire has its own light sampling: no RIS variants
                    continue()
                endif()
                set(_defs "")
                if(mode STREQUAL "_rr")
                    list(APPEND _defs RR_GUIDES)
                elseif(mode STREQUAL "_split")
                    list(APPEND _defs SPECULAR_SPLIT)
                endif()
                if(ser)
                    list(APPEND _defs SHADER_EXECUTION_REORDERING)
                endif()
                if(env)
                    list(APPEND _defs ENVIRONMENT_SAMPLING)
                endif()
                if(glass)
                    list(APPEND _defs TRANSMISSION)
                endif()
                if(ris)
                    list(APPEND _defs RIS_SAMPLING)
                endif()
                if(wx)
                    list(APPEND _defs WEATHER)
                endif()
                if(fire)
                    list(APPEND _defs FIRE)
                endif()
                compile_shader(pathtrace.rgen ${_name} ${_defs})
                endforeach()
               endforeach()
              endforeach()
            endforeach()
        endforeach()
    endforeach()
endforeach()
compile_shader(mesh_pbr.frag mesh_pbr_rt.frag RAY_TRACING)
compile_shader(mesh.frag mesh_pom.frag PARALLAX_MAPPING)
compile_shader(mesh_pbr.frag mesh_pbr_pom.frag PARALLAX_MAPPING)
compile_shader(mesh.frag mesh_rt_pom.frag RAY_TRACING PARALLAX_MAPPING)
compile_shader(mesh_pbr.frag mesh_pbr_rt_pom.frag RAY_TRACING PARALLAX_MAPPING)
# Weather variants of the PBR scene shader (weather set bound as set 3): cloud-shadowed sun, the
# measured sky light, reflections of the procedural sky, wet surfaces.
compile_shader(mesh_pbr.frag mesh_pbr_wx.frag WEATHER)
compile_shader(ssl_resolve.comp ssl_resolve_wx.comp WEATHER)
compile_shader(mesh_pbr.frag mesh_pbr_rt_wx.frag RAY_TRACING WEATHER)
compile_shader(mesh_pbr.frag mesh_pbr_pom_wx.frag PARALLAX_MAPPING WEATHER)
compile_shader(mesh_pbr.frag mesh_pbr_rt_pom_wx.frag RAY_TRACING PARALLAX_MAPPING WEATHER)
# Volumetric fire: the light grid with ray-query shadows, and one shader per simulation pass.
compile_shader(fire_light.comp fire_light_rt.comp RAY_TRACING)
compile_shader(optics_sun.comp optics_sun_rt.comp RAY_TRACING)
# Volumetric lighting: [_rt] ray-query visibility (else the shadow maps), [_wx] weather.
foreach(shader IN ITEMS volumetric_guide volumetric_trace)
    compile_shader(${shader}.comp ${shader}_rt.comp RAY_TRACING)
    compile_shader(${shader}.comp ${shader}_wx.comp WEATHER)
endforeach()
compile_shader(volumetric_trace.comp volumetric_trace_rt_wx.comp RAY_TRACING WEATHER)
foreach(pass IN ITEMS clear solid advect_vel advect_scl maccormack maccormack_vel react curl confine divergence pressure project)
    string(TOUPPER "PASS_${pass}" _pass_define)
    compile_shader(fire_sim.comp fire_sim_${pass}.comp ${_pass_define})
endforeach()
add_custom_target(shaders ALL DEPENDS ${SHADER_OUTPUTS})
add_dependencies(sponza_renderer shaders)

# ---------------------------------------------------------------------------------------------
# Validation layer: there is no system-wide Vulkan SDK on this machine, so the layer built by
# vcpkg is copied next to the executable and found at runtime through VK_ADD_LAYER_PATH.
# ---------------------------------------------------------------------------------------------
# The layer DLL depends on the other DLLs in that directory (SPIRV-Tools, mimalloc, ...).
file(GLOB VALIDATION_LAYER_FILES
    "${_vcpkg_prefix}/bin/VkLayer_khronos_validation.json"
    "${_vcpkg_prefix}/bin/*.dll")
list(FILTER VALIDATION_LAYER_FILES EXCLUDE REGEX "vulkan-1\\.dll$")
if(EXISTS "${_vcpkg_prefix}/bin/VkLayer_khronos_validation.json")
    add_custom_command(TARGET sponza_renderer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${VALIDATION_LAYER_FILES}
                "$<TARGET_FILE_DIR:sponza_renderer>"
        COMMENT "Copying Vulkan validation layer next to the executable"
        VERBATIM)
else()
    message(WARNING "VkLayer_khronos_validation not found under ${_vcpkg_prefix}/bin - "
                    "validation will only work if a Vulkan SDK is installed system-wide.")
endif()

# CPU renderer of the PRE-OVERHAUL weather sky (Phase 7 model): a port of the sky / cloud shaders as they
# were before the atmosphere overhaul of 2026-12-02. Kept as a legacy before/after reference; it is NOT
# in step with the current shaders (ATMOSPHERE_OVERHAUL_REPORT.md sec. 9).
add_executable(weather_preview
    tools/weather_preview/weather_preview.cpp
    src/weather/weather_params.cpp
    src/weather/atmosphere_model.cpp
    src/weather/spectral.cpp
    src/weather/cloud_optics.cpp
    src/weather/astronomy.cpp
    src/weather/hydrology.cpp
    src/weather/weather_system.cpp
    src/core/log.cpp
    src/core/assert.cpp)
target_include_directories(weather_preview PRIVATE src ${STB_INCLUDE_DIR})
target_link_libraries(weather_preview PRIVATE glm::glm)
target_compile_definitions(weather_preview PRIVATE GLM_FORCE_RADIANS GLM_ENABLE_EXPERIMENTAL NOMINMAX _CRT_SECURE_NO_WARNINGS
    SPZ_ENABLE_ASSERTS=1 SPZ_DEV_BUILD=1 SPZ_ENABLE_PROFILING=0)
if(MSVC)
    target_compile_options(weather_preview PRIVATE /W4 /permissive- /utf-8 /O2 /wd4100 /fp:fast)
endif()

# Statistical comparison of rendered skies with reference photographs (atmosphere overhaul, 2026-12-02).
add_executable(sky_compare tools/sky_compare/sky_compare.cpp tools/sky_compare/stb_impl.cpp)
target_include_directories(sky_compare PRIVATE ${STB_INCLUDE_DIR})
target_compile_definitions(sky_compare PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(sky_compare PRIVATE /W4 /permissive- /utf-8 /O2)
endif()

# Offline preparation of the astronomical assets (assets/sky -> assets/sky/generated): star catalogue,
# Milky Way map (calibrated, catalogue stars removed), Moon albedo and normals. CPU only.
find_package(libdeflate CONFIG REQUIRED)
add_executable(sky_assets tools/sky_assets/sky_assets.cpp)
target_link_libraries(sky_assets PRIVATE libdeflate::libdeflate_shared)
target_compile_definitions(sky_assets PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(sky_assets PRIVATE /W4 /permissive- /utf-8 /O2)
endif()
