cmake_minimum_required(VERSION 3.24)
project(SponzaRenderer VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Development builds: validation layers, assertions and the debug tooling default to on.
option(SPONZA_DEV_BUILD "Enable Vulkan validation, assertions and debug tooling by default" ON)
option(SPONZA_ENABLE_PROFILING "Compile in the CPU/GPU profilers" ON)
set(SPONZA_DEFAULT_SCENE "${CMAKE_SOURCE_DIR}/../main1_sponza/NewSponza_Main_glTF_003.gltf"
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
    src/renderer/rt_compile_guard.cpp
    src/renderer/gpu_breadcrumbs.cpp
    src/core/window_state.cpp
    src/renderer/rt_compile_guard_test.cpp
    src/renderer/denoiser.cpp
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
    src/weather/cloud_optics.cpp
    src/weather/astronomy.cpp
    src/weather/hydrology.cpp
    src/weather/weather_system.cpp
    src/weather/weather_test.cpp
    src/renderer/weather_renderer.cpp
    src/core/application_weather.cpp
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
    weather_lut.comp weather_noise.comp weather_map.comp cloud_shadow.comp sky_render.comp sky_resolve.comp
    weather_composite.comp cloud_layer.comp sky_lighting.comp star_splat.comp scene_meter.comp)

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
        COMMAND "${GLSLANG_EXECUTABLE}" -V --target-env vulkan1.3 "-I${SHADER_SRC_DIR}" ${_defines}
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
# experimental emissive RIS, [_split] the custom
# denoiser's separate specular signal. Dormant code costs registers (occupancy), so each frame
# binds the leanest variant that covers what it does. pathtrace.rgen itself is the plain one.
foreach(ser IN ITEMS "" "_ser")
    foreach(env IN ITEMS "" "_env")
        foreach(glass IN ITEMS "" "_glass")
            foreach(ris IN ITEMS "" "_ris")
              foreach(mode IN ITEMS "" "_split")
               foreach(wx IN ITEMS "" "_wx")
                set(_name "pathtrace${ser}${env}${glass}${ris}${mode}${wx}.rgen")
                if(_name STREQUAL "pathtrace.rgen")
                    continue()
                endif()
                set(_defs "")
                if(mode STREQUAL "_split")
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
                compile_shader(pathtrace.rgen ${_name} ${_defs})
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
compile_shader(mesh_pbr.frag mesh_pbr_rt_wx.frag RAY_TRACING WEATHER)
compile_shader(mesh_pbr.frag mesh_pbr_pom_wx.frag PARALLAX_MAPPING WEATHER)
compile_shader(mesh_pbr.frag mesh_pbr_rt_pom_wx.frag RAY_TRACING PARALLAX_MAPPING WEATHER)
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

# CPU reference renderer of the weather sky (Phase 7): a port of the sky / cloud shaders that renders
# presets to PNG without a GPU. Kept in step with shaders/clouds.glsl and sky_common.glsl.
add_executable(weather_preview
    tools/weather_preview/weather_preview.cpp
    src/weather/weather_params.cpp
    src/weather/atmosphere_model.cpp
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

# Offline preparation of the astronomical assets (assets/sky -> assets/sky/generated): star catalogue,
# Milky Way map (calibrated, catalogue stars removed), Moon albedo and normals. CPU only.
find_package(libdeflate CONFIG REQUIRED)
add_executable(sky_assets tools/sky_assets/sky_assets.cpp)
target_link_libraries(sky_assets PRIVATE libdeflate::libdeflate_shared)
target_compile_definitions(sky_assets PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(sky_assets PRIVATE /W4 /permissive- /utf-8 /O2)
endif()
