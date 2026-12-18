// Developer interface panels (Dear ImGui), shown with F10. Every control edits the live state
// the renderer reads each frame; settings that need GPU resources recreated (shadow map
// resolution, vsync, texture size/compression) are applied safely by the renderer or by an
// explicit reload. Features that are not available are shown disabled with the reason.
#include "core/application.h"

#include "core/log.h"
#include "debug/cpu_profiler.h"
#include "debug/debug_draw.h"
#include "scene/scene.h"

#include <imgui.h>

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>

namespace core {

namespace {

const char* const kTabNames[] = {"Rendering", "Lighting & PBR", "Shadows", "Textures & Memory", "Debug Views",
                                 "Profiling", "Ray Tracing", "Parallax Mapping", "Exploration / Audio", "Weather", "Fire"};

std::string mib(uint64_t bytes) { return std::format("{:.0f} MiB", static_cast<double>(bytes) / (1024.0 * 1024.0)); }

void helpMarker(const char* text) {
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    ImGui::SetItemTooltip("%s", text);
}

// Text explaining why the previous (disabled) control is unavailable.
void disabledReason(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.9f, 0.55f, 0.2f, 1.0f));
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

bool combo(const char* label, uint32_t* value, const char* const* names, uint32_t count) {
    int current = static_cast<int>(*value);
    const bool changed = ImGui::Combo(label, &current, names, static_cast<int>(count));
    if (changed) *value = static_cast<uint32_t>(current);
    return changed;
}

template <typename E>
bool enumCombo(const char* label, E* value, uint32_t count, const char* (*nameOf)(E)) {
    bool changed = false;
    if (ImGui::BeginCombo(label, nameOf(*value))) {
        for (uint32_t i = 0; i < count; ++i) {
            const E item = static_cast<E>(i);
            if (ImGui::Selectable(nameOf(item), item == *value)) {
                *value = item;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    return changed;
}

// Label of a debug view for the active renderer: views it cannot produce are marked.
std::string debugViewLabel(gfx::DebugView view, bool pathTraced) {
    std::string label = gfx::debugViewName(view);
    if (!gfx::debugViewSupported(view, pathTraced))
        label += gfx::debugViewSupported(view, !pathTraced) ? (pathTraced ? "  (raster only)" : "  (path tracer only)") : "";
    return label;
}

// Debug view selector: views the active renderer cannot produce are listed but disabled.
bool debugViewCombo(const char* label, gfx::DebugView* view, bool pathTraced) {
    bool changed = false;
    if (ImGui::BeginCombo(label, debugViewLabel(*view, pathTraced).c_str())) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(gfx::DebugView::Count); ++i) {
            const auto item = static_cast<gfx::DebugView>(i);
            const bool supported = gfx::debugViewSupported(item, pathTraced);
            ImGui::BeginDisabled(!supported);
            if (ImGui::Selectable(debugViewLabel(item, pathTraced).c_str(), item == *view)) {
                *view = item;
                changed = true;
            }
            ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }
    return changed;
}

} // namespace

void Application::buildDevUi() {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + viewport->WorkSize.x - 470.0f, viewport->WorkPos.y + 10.0f),
                            ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(460.0f, viewport->WorkSize.y - 20.0f), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Developer Tools (F10)")) {
        ImGui::End();
        return;
    }

    const prof::CpuProfiler& cpu = prof::CpuProfiler::get();
    const prof::GpuProfiler& gpu = m_renderer->gpuProfiler();
    ImGui::Text("%.0f fps  |  frame %.2f ms  |  GPU %s", cpu.fps(), cpu.averageFrameMs(),
                gpu.enabled() ? std::format("{:.2f} ms", gpu.averageFrameMs()).c_str() : "n/a");

    if (ImGui::BeginTabBar("tabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
        using Panel = void (Application::*)();
        const Panel panels[] = {&Application::uiRendering, &Application::uiLighting, &Application::uiShadows,
                                &Application::uiTextures, &Application::uiDebugVisualization, &Application::uiProfiling,
                                &Application::uiRayTracing, &Application::uiParallax, &Application::uiExploration,
                                &Application::uiWeather, &Application::uiFire};
        for (int i = 0; i < static_cast<int>(std::size(panels)); ++i) {
            const ImGuiTabItemFlags flags = m_uiTabRequest == i ? ImGuiTabItemFlags_SetSelected : 0;
            if (ImGui::BeginTabItem(kTabNames[i], nullptr, flags)) {
                (this->*panels[i])();
                ImGui::EndTabItem();
            }
        }
        m_uiTabRequest = -1;
        ImGui::EndTabBar();
    }

    ImGui::Separator();
    if (ImGui::Button("Save settings")) saveSettings();
    ImGui::SameLine();
    if (ImGui::Button("Load settings")) {
        m_settingsFile.load(m_settingsPath);
        m_overlay.mode = static_cast<dbg::PerformanceOverlay::Mode>(m_overlayMode);
        m_renderer->setVsync(m_vsync);
        if (!gfx::kPbrAvailable) m_settings.shadingModel = gfx::ShadingModel::Legacy;
        m_pendingTextureSize = m_maxTextureSize;
        m_pendingCompression = m_compressTextures;
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset to defaults")) resetSettings();
    ImGui::TextDisabled("%s", m_settingsPath.string().c_str());
    helpMarker("Saved on exit in interactive runs. Command-line options override the file. Self-test, benchmark and "
               "--frames runs never read or write it. Texture size/compression from the file apply at start-up.");
    ImGui::End();
}

void Application::uiRendering() {
    const VkExtent2D extent = m_renderer->extent();
    ImGui::Text("%s  |  %ux%u  |  %s", m_context.deviceName.c_str(), extent.width, extent.height,
                gfx::presentModeName(m_renderer->swapchain().presentMode));

    ImGui::SeparatorText("Output");
    const bool rayTracing = m_renderer->rayTracingAvailable();
    ImGui::BeginDisabled(!rayTracing);
    enumCombo("Renderer (T)", &m_settings.renderMode, static_cast<uint32_t>(gfx::RenderMode::Count), gfx::renderModeName);
    ImGui::EndDisabled();
    if (!rayTracing) disabledReason("Path tracing needs hardware ray tracing (see the Ray Tracing tab).");
    const bool pathTraced = m_renderer->stats().pathTraced;
    debugViewCombo("Debug view", &m_settings.debugView, pathTraced);
    if (!gfx::debugViewSupported(m_settings.debugView, pathTraced))
        disabledReason("This view is not produced by the active renderer: it shows the lit image.");
    if (m_settings.debugView == gfx::DebugView::HiZMin || m_settings.debugView == gfx::DebugView::HiZMax) {
        int level = static_cast<int>(m_settings.hybrid.hizDebugLevel);
        if (ImGui::SliderInt("Hi-Z level", &level, 0, 12)) m_settings.hybrid.hizDebugLevel = static_cast<uint32_t>(level);
        helpMarker("Level of the min/max depth pyramid shown (0 = full resolution; clamped to the pyramid's last level).");
    }
    if (m_settings.renderMode == gfx::RenderMode::Hybrid && ImGui::TreeNode("Screen-space lighting (hybrid)")) {
        gfx::HybridSettings& h = m_settings.hybrid;
        ImGui::Checkbox("SSILVB indirect light + AO", &h.ssilvb);
        helpMarker("Screen-space indirect lighting with visibility bitmasks: one bounce of near-field light from last "
                   "frame's image (more over frames), directional occlusion of the sky and a bent normal.");
        ImGui::BeginDisabled(!h.ssilvb);
        int slices = static_cast<int>(h.ssilvbSlices), steps = static_cast<int>(h.ssilvbSteps);
        if (ImGui::SliderInt("Slices", &slices, 1, 4)) h.ssilvbSlices = static_cast<uint32_t>(slices);
        if (ImGui::SliderInt("Steps per side", &steps, 2, 16)) h.ssilvbSteps = static_cast<uint32_t>(steps);
        ImGui::SliderFloat("Radius (m)", &h.ssilvbRadius, 0.25f, 10.0f, "%.2f");
        ImGui::SliderFloat("Thickness (m)", &h.ssilvbThickness, 0.05f, 2.0f, "%.2f");
        ImGui::SliderFloat("Bounce intensity", &h.ssilvbIntensity, 0.0f, 2.0f, "%.2f");
        ImGui::EndDisabled();
        ImGui::Checkbox("Screen-space reflections", &h.ssr);
        helpMarker("Hi-Z traced reflections (GGX-sampled by roughness), blended over the environment by confidence.");
        ImGui::BeginDisabled(!h.ssr);
        ImGui::SliderFloat("Roughness cutoff", &h.ssrRoughnessCutoff, 0.05f, 1.0f, "%.2f");
        ImGui::SliderFloat("Hit thickness (m)", &h.ssrThickness, 0.02f, 2.0f, "%.2f");
        ImGui::EndDisabled();
        ImGui::Checkbox("Temporal accumulation", &h.temporal);
        ImGui::SameLine();
        ImGui::Checkbox("Spatial denoise", &h.denoise);
        ImGui::TreePop();
    }
    bool vsync = m_renderer->vsync();
    if (ImGui::Checkbox("VSync", &vsync)) m_renderer->setVsync(vsync);
    helpMarker("Recreates the swapchain. Off uses the immediate (or mailbox) present mode.");
    ImGui::BeginDisabled(pathTraced);
    ImGui::Checkbox("FXAA (raster only)", &m_settings.fxaa);
    ImGui::EndDisabled();
    helpMarker("Post-process anti-aliasing after tone mapping (FXAA 3.11 quality variant). Rasterizer only: the "
               "path tracer anti-aliases by accumulating jittered samples and FXAA is never applied to it.");
    ImGui::BeginDisabled(!m_renderer->environment().loaded());
    ImGui::Checkbox("Sky (environment background)", &m_settings.showSky);
    ImGui::EndDisabled();
    if (!m_renderer->environment().loaded()) disabledReason("No HDR environment is loaded.");
    ImGui::ColorEdit3("Background (no sky)", &m_settings.clearColor.x, ImGuiColorEditFlags_Float);

    ImGui::SeparatorText("Geometry");
    ImGui::BeginDisabled(!m_context.wireframeSupported || pathTraced);
    ImGui::Checkbox("Wireframe (raster only)", &m_settings.wireframe);
    ImGui::EndDisabled();
    if (!m_context.wireframeSupported) disabledReason("fillModeNonSolid is not supported by this GPU.");
    ImGui::BeginDisabled(pathTraced);
    ImGui::Checkbox("Frustum culling (raster only)", &m_settings.frustumCulling);
    bool frozen = m_cullingFrozen;
    if (ImGui::Checkbox("Freeze culling frustum", &frozen)) freezeCulling(frozen);
    ImGui::EndDisabled();
    if (pathTraced)
        disabledReason("Path tracing traces rays against every TLAS instance: geometry outside the view still casts "
                       "shadows, reflects and bounces light, so there is no camera-frustum culling to switch.");
    else
        ImGui::TextDisabled("%u of %u draws visible after culling, %u shadow draws", m_renderer->stats().visibleDraws,
                            m_renderer->stats().totalDraws, m_renderer->stats().shadowDrawCalls);
    ImGui::Checkbox("Vertex colours (COLOR_0)", &m_settings.useVertexColors);

    ImGui::SeparatorText("Camera");
    ImGui::Text("Position (%.2f, %.2f, %.2f)", m_camera.position.x, m_camera.position.y, m_camera.position.z);
    ImGui::SliderFloat("Move speed (m/s)", &m_camera.moveSpeed, 0.1f, 50.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    float fovDegrees = glm::degrees(m_camera.fovY);
    if (ImGui::SliderFloat("Vertical FOV", &fovDegrees, 20.0f, 110.0f, "%.0f deg")) m_camera.fovY = glm::radians(fovDegrees);
    for (size_t i = 0; i < m_scene->cameras.size(); ++i) {
        if (i > 0) ImGui::SameLine();
        if (ImGui::Button(std::format("Cam {}", i + 1).c_str())) selectSceneCamera(static_cast<int>(i));
        ImGui::SetItemTooltip("%s", m_scene->cameras[i].name.c_str());
    }
    if (ImGui::Button("Screenshot (F12)"))
        m_renderer->requestScreenshot(m_options.executableDirectory / "screenshots" /
                                      std::format("screenshot_{:03}.png", m_screenshotCounter++));
}

void Application::uiLighting() {
    ImGui::SeparatorText("Shading model");
    if (m_renderer->stats().pathTraced)
        disabledReason("Raster only: the path tracer always shades with the PBR BRDF of pbr_brdf.glsl.");
    int model = static_cast<int>(m_settings.shadingModel);
    if (ImGui::RadioButton("Legacy (Lambert + Blinn-Phong)", model == 0)) setShadingModel(gfx::ShadingModel::Legacy);
    ImGui::BeginDisabled(!gfx::kPbrAvailable);
    if (ImGui::RadioButton("PBR metallic-roughness (pbr_brdf.glsl)", model == 1)) setShadingModel(gfx::ShadingModel::Pbr);
    ImGui::EndDisabled();
    if (!gfx::kPbrAvailable)
        disabledReason("Disabled at build time: PBR_BRDF_IMPLEMENTED is 0 in shaders/pbr_brdf.glsl.");

    ImGui::SeparatorText("Sun (directional light)");
    ImGui::BeginDisabled(!m_renderer->hasSceneSun());
    ImGui::Checkbox("Use the scene's directional light", &m_settings.useSceneSunDirection);
    ImGui::EndDisabled();
    if (!m_settings.useSceneSunDirection || !m_renderer->hasSceneSun()) {
        glm::vec3 dir = glm::normalize(m_settings.sunDirection);
        float azimuth = glm::degrees(std::atan2(dir.x, dir.z));
        float elevation = glm::degrees(std::asin(std::clamp(dir.y, -1.0f, 1.0f)));
        bool changed = ImGui::SliderFloat("Azimuth", &azimuth, -180.0f, 180.0f, "%.0f deg");
        changed |= ImGui::SliderFloat("Elevation", &elevation, 1.0f, 90.0f, "%.0f deg");
        if (changed) {
            const float a = glm::radians(azimuth), e = glm::radians(elevation);
            m_settings.sunDirection = glm::vec3(std::cos(e) * std::sin(a), std::sin(e), std::cos(e) * std::cos(a));
        }
    }
    const glm::vec3 sun = m_renderer->sunDirection(m_settings);
    ImGui::Text("Direction towards the sun (%.2f, %.2f, %.2f)", sun.x, sun.y, sun.z);
    const bool envSun = m_renderer->environment().loaded() && m_renderer->environment().info().sunPixels > 0;
    ImGui::BeginDisabled(!envSun);
    ImGui::Checkbox("Strength and colour from the HDR's sun", &m_settings.sunFromEnvironment);
    ImGui::EndDisabled();
    helpMarker("The sun disc measured in the HDR environment is removed from the ambient irradiance map and "
               "applied through this shadowed directional light instead, so its energy is neither lost nor counted "
               "twice. Scaled by the environment intensity.");
    const bool manualSun = !(m_settings.sunFromEnvironment && envSun);
    ImGui::BeginDisabled(!manualSun);
    ImGui::ColorEdit3("Sun colour", &m_settings.sunColor.x, ImGuiColorEditFlags_Float);
    ImGui::SliderFloat("Sun intensity", &m_settings.sunIntensity, 0.0f, 20.0f, "%.2f");
    ImGui::EndDisabled();
    const glm::vec3 irradiance = m_renderer->sunIrradiance(m_settings);
    ImGui::Text("Sun irradiance in use (%.2f, %.2f, %.2f)", irradiance.r, irradiance.g, irradiance.b);

    ImGui::SeparatorText("HDR environment");
    const gfx::Environment& env = m_renderer->environment();
    if (env.loaded()) {
        const gfx::EnvironmentInfo& info = env.info();
        ImGui::Text("%s  (%ux%u)", info.path.filename().string().c_str(), info.sourceWidth, info.sourceHeight);
        ImGui::Text("Average luminance %.3f, peak %.0f", info.averageLuminance, info.maxLuminance);
        ImGui::Text("Brightest direction (%.2f, %.2f, %.2f)", info.brightestDirection.x, info.brightestDirection.y,
                    info.brightestDirection.z);
        ImGui::Text("Sun disc: %u px above luminance %.0f, irradiance %.2f", info.sunPixels, info.sunThreshold,
                    0.2126f * info.sunIrradiance.r + 0.7152f * info.sunIrradiance.g + 0.0722f * info.sunIrradiance.b);
        ImGui::Text("Sky irradiance (upward, sun excluded) %.2f",
                    0.2126f * info.skyIrradianceUp.r + 0.7152f * info.skyIrradianceUp.g + 0.0722f * info.skyIrradianceUp.b);
        helpMarker("Usually the sun of the HDR photo. The renderer lights the scene with the glTF directional light; "
                   "the two need not agree.");
        ImGui::Text("Generated in %.2f s (decode %.2f s), %s of VRAM", info.generateSeconds, info.loadSeconds,
                    mib(env.memoryBytes()).c_str());
        ImGui::Checkbox("Environment lighting (irradiance)", &m_settings.environmentLighting);
        ImGui::SliderFloat("Environment intensity", &m_settings.environmentIntensity, 0.0f, 4.0f, "%.2f");
    } else {
        disabledReason("No environment loaded (no .hdr next to the scene, or --environment off).");
    }
    if (env.specularReady()) {
        ImGui::Text("Specular IBL: prefiltered map (%.0f mips) and BRDF LUT generated.", env.prefilteredMaxMip() + 1.0f);
        if (!m_brdfLutTexture) m_brdfLutTexture = m_devUi.addTexture(env.lutSampler(), env.brdfLutView());
        ImGui::Image(static_cast<ImTextureID>(reinterpret_cast<uintptr_t>(m_brdfLutTexture)), ImVec2(128, 128));
        ImGui::SetItemTooltip("BRDF LUT: x = NdotV, y = roughness, red = scale, green = bias");
    } else {
        ImGui::BeginDisabled();
        ImGui::TextWrapped("Specular IBL (prefiltered environment + BRDF LUT): not generated.");
        ImGui::EndDisabled();
        disabledReason("Needs a loaded environment and PBR_BRDF_IMPLEMENTED 1 in shaders/pbr_brdf.glsl.");
    }

    ImGui::SeparatorText("Hemisphere ambient");
    const bool envLighting = m_settings.environmentLighting && env.loaded();
    ImGui::BeginDisabled(envLighting);
    ImGui::ColorEdit3("Sky colour", &m_settings.ambientSky.x, ImGuiColorEditFlags_Float);
    ImGui::ColorEdit3("Ground colour", &m_settings.ambientGround.x, ImGuiColorEditFlags_Float);
    ImGui::EndDisabled();
    if (envLighting) ImGui::TextDisabled("Used only while environment lighting is off.");

    ImGui::SeparatorText("Point lights");
    ImGui::SliderFloat("Lamp flux (lm)", &m_settings.lampLumens, 0.0f, 20000.0f, "%.0f lm", ImGuiSliderFlags_Logarithmic);
    helpMarker("Luminous flux of every light without an authored intensity (Sponza's lanterns, FBX lights): an isotropic "
               "lamp, I = flux / 4 pi candela. 600 lm ~ a 40-60 W incandescent bulb. glTF intensities are candela and used "
               "as authored. Same by day and by night: daylight makes lamps look weak, they do not get weaker.");
    ImGui::SliderFloat("Influence cutoff (lux)", &m_settings.lightCutoffLux, 1e-4f, 1.0f, "%.4f", ImGuiSliderFlags_Logarithmic);
    helpMarker("A light's range (without an authored one) is where its illuminance falls to this value; attenuation is the "
               "inverse square law inside it.");

    // --- material inspector -------------------------------------------------------------------
    ImGui::SeparatorText("Material inspector");
    {
        const int count = static_cast<int>(m_scene->materials.size());
        m_inspectMaterial = std::clamp(m_inspectMaterial, 0, std::max(count - 1, 0));
        if (ImGui::Button("Pick at screen centre")) {
            explore::RayHit hit;
            if (m_collision.raycast(m_camera.position, m_camera.forward(), 10000.0f, hit, true) && hit.material >= 0)
                m_inspectMaterial = hit.material;
        }
        helpMarker("The material of the surface in the middle of the view (collision ray, glass included).");
        if (count > 0) {
            scene::Material& m = m_scene->materials[static_cast<size_t>(m_inspectMaterial)];
            if (ImGui::BeginCombo("Material", m.name.c_str())) {
                for (int i = 0; i < count; ++i)
                    if (ImGui::Selectable(m_scene->materials[static_cast<size_t>(i)].name.c_str(), i == m_inspectMaterial)) m_inspectMaterial = i;
                ImGui::EndCombo();
            }
            bool changed = ImGui::ColorEdit4("Base colour factor", &m.baseColorFactor.x, ImGuiColorEditFlags_Float);
            changed |= ImGui::SliderFloat("Roughness factor", &m.roughnessFactor, 0.0f, 1.0f);
            changed |= ImGui::SliderFloat("Metallic factor", &m.metallicFactor, 0.0f, 1.0f);
            changed |= ImGui::SliderFloat("Normal scale", &m.normalScale, 0.0f, 2.0f);
            changed |= ImGui::SliderFloat("Emissive strength", &m.emissiveStrength, 0.0f, 50.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
            if (changed) m_renderer->updateMaterial(static_cast<uint32_t>(m_inspectMaterial), m);
            ImGui::TextDisabled("Factors multiply the textures. Both renderers update; the path tracer restarts its "
                                "accumulation. Not saved to the scene files.");
        }
    }

    ImGui::SeparatorText("Exposure and tone mapping");
    ImGui::SliderFloat("Exposure (EV)", &m_settings.exposureEv, -6.0f, 6.0f, "%+.2f");
    enumCombo("Tone mapper", &m_settings.tonemapper, static_cast<uint32_t>(gfx::Tonemapper::Count), gfx::tonemapperName);

    gfx::VolumetricSettings& v = m_settings.volumetrics;
    ImGui::SeparatorText("Volumetric lighting");
    ImGui::Checkbox("Light shafts", &v.enabled);
    helpMarker("Sun, sky and lamps scattered by dust, haze and mist, shadowed by the scene. Off: no passes, no memory.");
    ImGui::BeginDisabled(!v.enabled);
    enumCombo("Shaft quality", &v.quality, static_cast<uint32_t>(gfx::VolumetricQuality::Count), gfx::volumetricQualityName);
    {
        const gfx::VolumetricSettings shown = gfx::resolveVolumetricQuality(v);
        gfx::VolumetricSettings edit = shown;
        const auto count = [](const char* label, uint32_t* target, int lowest, int highest) {
            int number = static_cast<int>(*target);
            if (!ImGui::SliderInt(label, &number, lowest, highest)) return false;
            *target = static_cast<uint32_t>(std::clamp(number, lowest, highest));
            return true;
        };
        bool changed = count("Resolution 1 /", &edit.resolutionDivisor, 1, 4);
        changed |= count("Dust samples", &edit.dustSamples, 0, 64);
        changed |= count("Haze samples", &edit.airSamples, 0, 64);
        changed |= count("Lamp samples", &edit.lampSamples, 0, 8);
        changed |= count("Sky samples", &edit.skySamples, 0, 8);
        changed |= count("Filter passes", &edit.filterPasses, 0, 4);
        if (changed) {
            v = edit;
            v.quality = gfx::VolumetricQuality::Custom;
        }
    }
    ImGui::SliderFloat("Dust density", &v.density, 0.0f, 10.0f, "%.2f x", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Dust albedo", &v.albedo, 0.0f, 1.0f);
    helpMarker("Share of the blocked light that is scattered on; the rest is absorbed. Household dust: about 0.95.");
    ImGui::SliderFloat("Anisotropy (g)", &v.anisotropy, -0.95f, 0.95f);
    helpMarker("Henyey-Greenstein. 0 scatters evenly; towards 1 shafts are brightest when looking towards the light.");
    ImGui::SliderFloat("Sun shafts", &v.sunIntensity, 0.0f, 10.0f, "%.2f x");
    ImGui::SliderFloat("Lamp glow", &v.lampIntensity, 0.0f, 10.0f, "%.2f x");
    ImGui::SliderFloat("Sky shafts", &v.skyIntensity, 0.0f, 10.0f, "%.2f x");
    ImGui::SliderFloat("Dust currents", &v.densityVariation, 0.0f, 1.0f);
    ImGui::SliderFloat("Outdoor haze (1/m)", &v.haze, 0.0f, 0.2f, "%.4f", ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("Shafts in the weather's air", &v.weatherAir);
    ImGui::SliderFloat("Haze range (m)", &v.range, 5.0f, 300.0f, "%.0f");
    ImGui::Checkbox("Temporal accumulation", &v.temporal);
    ImGui::BeginDisabled(!v.temporal);
    int historyFrames = static_cast<int>(v.historyFrames);
    if (ImGui::SliderInt("History (frames)", &historyFrames, 1, 64)) v.historyFrames = static_cast<uint32_t>(std::clamp(historyFrames, 1, 64));
    ImGui::EndDisabled();
    ImGui::Checkbox("Dust over the whole scene", &v.sceneDust);
    helpMarker("Used where the scene brings no dust volumes of its own.");
    ImGui::SliderFloat("Scene dust (1/m)", &v.sceneDustDensity, 0.0f, 0.2f, "%.4f", ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("Scene dust only indoors", &v.sceneDustEnclosedOnly);
    const char* const views[] = {"image", "scattered light", "transmittance"};
    int shaftView = static_cast<int>(std::min(v.debugView, 2u));
    if (ImGui::Combo("Shaft view", &shaftView, views, 3)) v.debugView = static_cast<uint32_t>(shaftView);
    ImGui::EndDisabled();

    gfx::CameraOpticsSettings& o = m_settings.optics;
    ImGui::SeparatorText("Camera lens");
    ImGui::Checkbox("Lens effects", &o.enabled);
    ImGui::BeginDisabled(!o.enabled);
    ImGui::SliderFloat("White balance (K)", &o.whiteBalance, 1800.0f, 15000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
    helpMarker("Colour temperature of the light that looks white. 6500 = daylight (no change). Around 3200 a fire-lit scene looks "
               "the way a camera set to warm light records it.");
    ImGui::Checkbox("Bloom", &o.bloom);
    ImGui::BeginDisabled(!o.bloom);
    ImGui::SliderFloat("Bloom strength", &o.bloomStrength, 0.0f, 0.3f, "%.3f", ImGuiSliderFlags_Logarithmic);
    helpMarker("Share of the light the lens scatters over the image. Clean modern lenses: 0.01 - 0.02; a dusty or old one: 0.05 and more.");
    ImGui::SliderFloat("Bloom width", &o.bloomScatter, 0.0f, 1.0f);
    ImGui::EndDisabled();
    ImGui::Checkbox("Lens flare", &o.lensFlare);
    ImGui::BeginDisabled(!o.lensFlare);
    ImGui::SliderFloat("Ghosts", &o.ghostIntensity, 0.0f, 5.0f, "%.2f");
    helpMarker("Sunlight reflected between the lens's glass surfaces, traced through a real 50 mm f/2 lens. 1 = physical.");
    ImGui::SliderFloat("Starburst", &o.starburst, 0.0f, 5.0f, "%.2f");
    const char* const coatings[] = {"uncoated", "single coated", "multi-coated"};
    int coating = static_cast<int>(std::min(o.lensCoating, 2u));
    if (ImGui::Combo("Lens coating", &coating, coatings, 3)) o.lensCoating = static_cast<uint32_t>(coating);
    ImGui::SliderFloat("Aperture f/", &o.fNumber, 2.0f, 22.0f, "%.1f");
    int blades = static_cast<int>(o.apertureBlades);
    if (ImGui::SliderInt("Aperture blades", &blades, 3, 16)) o.apertureBlades = static_cast<uint32_t>(std::clamp(blades, 3, 16));
    ImGui::SliderFloat("Blade curvature", &o.bladeCurvature, 0.0f, 1.0f);
    ImGui::EndDisabled();
    ImGui::SliderFloat("Vignette", &o.vignette, 0.0f, 1.0f);
    ImGui::SliderFloat("Chromatic aberration", &o.chromaticAberration, 0.0f, 3.0f);
    ImGui::SliderFloat("Film grain", &o.filmGrain, 0.0f, 2.0f);
    ImGui::EndDisabled();
}

void Application::uiShadows() {
    gfx::ShadowSettings& s = m_settings.shadows;
    const gfx::ShadowMaps& shadows = m_renderer->shadows();
    if (m_renderer->stats().pathTraced)
        disabledReason("Raster only: the path tracer computes sun shadows with its own shadow rays (sun radius: Ray "
                       "Tracing tab). These settings apply when rasterizing.");
    ImGui::Checkbox("Enabled (F6)", &s.enabled);
    ImGui::BeginDisabled(!s.enabled);
    ImGui::BeginDisabled(!m_renderer->rayTracingAvailable());
    enumCombo("Technique (H)", &s.technique, static_cast<uint32_t>(gfx::ShadowTechnique::Count), gfx::shadowTechniqueName);
    ImGui::EndDisabled();
    helpMarker("Ray-traced shadows and the comparison mode are configured in the Ray Tracing tab. The settings below "
               "apply to the cascaded shadow maps.");

    ImGui::SeparatorText("Cascades");
    int cascades = static_cast<int>(s.cascadeCount);
    if (ImGui::SliderInt("Cascade count", &cascades, 1, static_cast<int>(gfx::kMaxShadowCascades)))
        s.cascadeCount = static_cast<uint32_t>(cascades);
    static const uint32_t kResolutions[] = {512, 1024, 2048, 4096};
    static const char* const kResolutionNames[] = {"512", "1024", "2048", "4096"};
    uint32_t resolutionIndex = 2;
    for (uint32_t i = 0; i < 4; ++i)
        if (kResolutions[i] == s.resolution) resolutionIndex = i;
    if (combo("Resolution per cascade", &resolutionIndex, kResolutionNames, 4)) s.resolution = kResolutions[resolutionIndex];
    helpMarker("Changing it recreates the shadow map array (the GPU is idled once).");
    ImGui::SliderFloat("Shadow distance (m)", &s.maxDistance, 5.0f, 200.0f, "%.0f");
    ImGui::SliderFloat("Split lambda", &s.splitLambda, 0.0f, 1.0f, "%.2f");
    helpMarker("0 = uniform cascade splits, 1 = logarithmic.");
    ImGui::Checkbox("Stabilize (snap to texels)", &s.stabilize);
    helpMarker("Removes shimmering of shadow edges while the camera moves.");
    ImGui::Checkbox("Frustum-cull casters per cascade", &s.cullCasters);

    ImGui::SeparatorText("Filtering and bias");
    static const char* const kPcfNames[] = {"1 tap (hardware 2x2)", "3x3 taps", "5x5 taps", "7x7 taps"};
    combo("PCF kernel", &s.pcfRadius, kPcfNames, 4);
    ImGui::SliderFloat("Depth bias (constant)", &s.depthBiasConstant, 0.0f, 10.0f, "%.2f");
    ImGui::SliderFloat("Depth bias (slope)", &s.depthBiasSlope, 0.0f, 10.0f, "%.2f");
    ImGui::SliderFloat("Normal offset (texels)", &s.normalOffset, 0.0f, 5.0f, "%.2f");

    ImGui::SeparatorText("Visualization");
    ImGui::Checkbox("Shadow map preview (F8)", &m_settings.shadowMapPreview);
    ImGui::Checkbox("Cascade bounds (debug lines)", &m_showCascadeBounds);
    if (ImGui::Button("Cascade colour view")) m_settings.debugView = gfx::DebugView::ShadowCascades;
    ImGui::SameLine();
    if (ImGui::Button("Sun visibility view")) m_settings.debugView = gfx::DebugView::ShadowFactor;
    ImGui::SameLine();
    if (ImGui::Button("Lit")) m_settings.debugView = gfx::DebugView::Lit;
    ImGui::EndDisabled();

    ImGui::SeparatorText("Current cascades");
    if (ImGui::BeginTable("cascades", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders)) {
        ImGui::TableSetupColumn("#");
        ImGui::TableSetupColumn("Range (m)");
        ImGui::TableSetupColumn("Radius (m)");
        ImGui::TableSetupColumn("Texel (cm)");
        ImGui::TableHeadersRow();
        for (uint32_t i = 0; i < shadows.cascadeCount(); ++i) {
            const gfx::ShadowCascade& c = shadows.cascades()[i];
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%u", i);
            ImGui::TableNextColumn();
            ImGui::Text("%.2f - %.2f", c.splitNear, c.splitFar);
            ImGui::TableNextColumn();
            ImGui::Text("%.2f", c.radius);
            ImGui::TableNextColumn();
            ImGui::Text("%.2f", c.texelWorld * 100.0f);
        }
        ImGui::EndTable();
    }
    const gfx::RenderStats& stats = m_renderer->stats();
    ImGui::Text("%u draw calls, %.2fM triangles (all cascades)", stats.shadowDrawCalls, stats.shadowTriangles / 1e6);
    ImGui::Text("Shadow maps: %ux%u x %u layers, %s", shadows.resolution(), shadows.resolution(), gfx::kMaxShadowCascades,
                mib(shadows.memoryBytes()).c_str());
    ImGui::Text("GPU time: %.3f ms", m_renderer->gpuProfiler().averageMs("Shadows"));
}

void Application::uiTextures() {
    const gfx::GpuScene& scene = m_renderer->gpuScene();
    ImGui::SeparatorText("Scene textures");
    ImGui::Text("BC7 %s, BC5 %s on this GPU", m_context.bc7Supported ? "supported" : "unsupported",
                m_context.bc5Supported ? "supported" : "unsupported");
    ImGui::Text("%u textures, %u block compressed, largest %u px", scene.textureCount, scene.compressedTextureCount,
                scene.maxTextureDimension);
    ImGui::Text("Texture memory %s, last upload %.2f s", mib(scene.textureBytes).c_str(), scene.textureUploadSeconds);
    ImGui::Text("Active: size cap %s, %s", m_maxTextureSize ? std::to_string(m_maxTextureSize).c_str() : "source",
                m_compressTextures ? "BC7/BC5" : "uncompressed");

    static const uint32_t kSizes[] = {1024, 2048, 0};
    static const char* const kSizeNames[] = {"1024", "2048", "4096 (source)"};
    uint32_t sizeIndex = 1;
    for (uint32_t i = 0; i < 3; ++i)
        if (kSizes[i] == m_pendingTextureSize) sizeIndex = i;
    if (combo("Size cap", &sizeIndex, kSizeNames, 3)) m_pendingTextureSize = kSizes[sizeIndex];
    const bool compressionAvailable = m_context.bc7Supported || m_context.bc5Supported;
    ImGui::BeginDisabled(!compressionAvailable);
    ImGui::Checkbox("Block compression (BC7 colour / BC5 normals)", &m_pendingCompression);
    ImGui::EndDisabled();
    if (!compressionAvailable) disabledReason("This GPU does not support BC texture formats.");
    const bool pending = m_pendingTextureSize != m_maxTextureSize || m_pendingCompression != m_compressTextures;
    ImGui::BeginDisabled(!pending);
    if (ImGui::Button("Reload textures")) {
        m_maxTextureSize = m_pendingTextureSize;
        m_compressTextures = m_pendingCompression;
        reloadTextures();
    }
    ImGui::EndDisabled();
    helpMarker("Rebuilds every texture (from the disk cache when this size/format was built before; otherwise "
               "decoding and compressing the 4096 px sources takes several seconds) and re-uploads them.");
    if (!m_textureStatus.empty()) ImGui::TextWrapped("Last reload: %s", m_textureStatus.c_str());

    ImGui::SeparatorText("GPU memory");
    const gfx::GpuMemoryStats memory = m_context.queryMemoryStats();
    if (memory.budgetAvailable && memory.budgetBytes > 0) {
        const float fraction = static_cast<float>(memory.usedBytes) / static_cast<float>(memory.budgetBytes);
        ImGui::ProgressBar(fraction, ImVec2(-1.0f, 0.0f),
                           std::format("{} of {} budget", mib(memory.usedBytes), mib(memory.budgetBytes)).c_str());
        helpMarker("Process-wide device-local usage and budget reported by VK_EXT_memory_budget.");
    } else {
        ImGui::TextDisabled("VK_EXT_memory_budget unavailable: no process-wide numbers.");
    }
    ImGui::Text("Renderer allocations %s (%s in VkDeviceMemory blocks)", mib(memory.allocatedBytes).c_str(),
                mib(memory.reservedBytes).c_str());
    const gfx::GpuMemoryBreakdown breakdown = m_renderer->memoryBreakdown();
    if (ImGui::BeginTable("memory", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders)) {
        const auto row = [](const char* name, uint64_t bytes) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(name);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(mib(bytes).c_str());
        };
        row("Textures", breakdown.textures);
        row("Geometry", breakdown.geometry);
        row("Shadow maps", breakdown.shadowMaps);
        row("Environment maps", breakdown.environment);
        row("Render targets", breakdown.renderTargets);
        row("Acceleration structures", breakdown.accelerationStructures);
        row("Path tracer images", breakdown.pathTracer);
        row("Fire and smoke", breakdown.fire);
        ImGui::EndTable();
    }
}

void Application::uiDebugVisualization() {
    ImGui::SeparatorText("Diagnostic views");
    struct ViewHelp {
        gfx::DebugView view;
        const char* help;
    };
    static const ViewHelp kViews[] = {
        {gfx::DebugView::Lit, "Normal lighting."},
        {gfx::DebugView::ShadowCascades, "Tint = cascade sampled (red, green, blue, yellow); grey = beyond the shadow "
                                         "distance. Darker = in shadow."},
        {gfx::DebugView::ShadowFactor, "Sun visibility after PCF: white = lit, black = shadowed."},
        {gfx::DebugView::MipLevel, "Base colour mip the GPU selects: blue = mip 0 (full resolution) ... red = mip 8+."},
        {gfx::DebugView::LightCount, "Point lights whose range reaches the pixel: blue = 1 ... red = 8+, black = none."},
        {gfx::DebugView::Overdraw, "Fragments shaded per pixel (depth-tested, in draw order): blue = 1 ... red = 16+."},
        {gfx::DebugView::Albedo, "Base colour."},
        {gfx::DebugView::Normal, "Shading normal after normal mapping."},
        {gfx::DebugView::Roughness, "Perceptual roughness."},
        {gfx::DebugView::Metallic, "Metalness."},
        {gfx::DebugView::Occlusion, "Material ambient occlusion (white when the material has none)."},
        {gfx::DebugView::Lighting, "Lighting on a uniform grey surface."},
        {gfx::DebugView::RtShadow, "Sun visibility from ray queries (needs hardware ray tracing)."},
        {gfx::DebugView::ShadowDifference, "Shadow map minus ray-traced visibility: red = the shadow map is darker, blue = "
                                           "it is brighter (light leaks, missing contact shadows), dark = they agree."},
        {gfx::DebugView::RayCount, "Rays per pixel. Rasterizer: shadow rays (blue = 1 ... red = 16). Path tracer: all "
                                   "rays of a path (blue = 1 ... red = 32). Vulkan does not expose BVH traversal steps."},
        {gfx::DebugView::PtSamples, "Path tracer: accumulated samples per pixel on a logarithmic scale up to the limit."},
        {gfx::DebugView::Depth, "Distance from the camera: white near, black far (logarithmic)."},
        {gfx::DebugView::DirectLighting, "Path tracer: emission and direct light (sun, sky, lights) at the first hit."},
        {gfx::DebugView::IndirectLighting, "Path tracer: light that bounced at least once more before reaching the first hit."},
        {gfx::DebugView::InstanceId, "Path tracer: one colour per top-level instance, shaded per geometry of its BLAS."},
        {gfx::DebugView::DenoiseVariance, "Path tracer reconstruction: relative noise of the accumulated mean."},
        {gfx::DebugView::DenoiseHistory, "Path tracer reconstruction: frames of history per pixel."},
        {gfx::DebugView::MotionVectors, "Path tracer reconstruction: screen-space motion of each pixel's surface."},
        {gfx::DebugView::PomHeight, "Parallax mapping: the height map at the displaced UV; blue-ish = material without "
                                    "height data."},
        {gfx::DebugView::PomDisplacement, "Parallax mapping: red/green = UV shift (grey = none), blue = share of the layer "
                                          "budget that was marched."},
    };
    const bool pathTraced = m_renderer->stats().pathTraced;
    for (const ViewHelp& item : kViews) {
        ImGui::BeginDisabled(!gfx::debugViewSupported(item.view, pathTraced));
        if (ImGui::RadioButton(debugViewLabel(item.view, pathTraced).c_str(), m_settings.debugView == item.view))
            m_settings.debugView = item.view;
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("%s", item.help);
    }
    ImGui::TextDisabled("All %u views: F3 / Shift+F3, or Rendering > Debug view.",
                        static_cast<uint32_t>(gfx::DebugView::Count));

    ImGui::SeparatorText("Overlays");
    ImGui::Checkbox("Shadow map preview", &m_settings.shadowMapPreview);
    if (m_settings.shadowMapPreview && !m_settings.shadows.enabled) disabledReason("Shadows are off (F6).");
    ImGui::Checkbox("Shadow cascade bounds", &m_showCascadeBounds);
    ImGui::Checkbox("Point light ranges (light influence)", &m_showLightRanges);
    ImGui::Checkbox("Scene debug draw (bounds, lights, cameras)", &m_sceneDebugDraw);
    static const char* const kOverlayNames[] = {"Off", "Compact", "Full"};
    int overlay = static_cast<int>(m_overlay.mode);
    if (ImGui::Combo("Text overlay (F1)", &overlay, kOverlayNames, 3))
        m_overlay.mode = static_cast<dbg::PerformanceOverlay::Mode>(overlay);
    if (ImGui::Button("Drop a debug marker (G)")) {
        const glm::vec3 position = m_camera.position + m_camera.forward() * 2.0f;
        dbg::debugDraw().sphere(position, 0.25f, dbg::colors::Yellow, dbg::DepthMode::Tested, 6.0f);
        dbg::debugDraw().axes(glm::translate(glm::mat4(1.0f), position), 0.4f, dbg::DepthMode::AlwaysOnTop, 6.0f);
    }
}

void Application::uiProfiling() {
    prof::CpuProfiler& cpu = prof::CpuProfiler::get();
    prof::GpuProfiler& gpu = m_renderer->gpuProfiler();

    ImGui::SeparatorText("Profilers");
    bool cpuEnabled = cpu.enabled();
    if (ImGui::Checkbox("CPU profiler", &cpuEnabled)) cpu.setEnabled(cpuEnabled);
    bool gpuEnabled = gpu.enabled();
    ImGui::BeginDisabled(!gpu.supported());
    if (ImGui::Checkbox("GPU timestamps", &gpuEnabled)) gpu.setEnabled(gpuEnabled);
    ImGui::EndDisabled();
    if (!gpu.supported()) disabledReason("The graphics queue cannot write timestamps.");
    bool statsEnabled = gpu.statisticsEnabled();
    ImGui::BeginDisabled(!gpu.statisticsSupported());
    if (ImGui::Checkbox("Pipeline statistics", &statsEnabled)) gpu.setStatisticsEnabled(statsEnabled);
    ImGui::EndDisabled();
    if (!gpu.statisticsSupported()) disabledReason("pipelineStatisticsQuery is not supported by this GPU.");
    if (ImGui::Button("Dump profile to log (F5)")) {
        cpu.dumpToLog("frame");
        gpu.dumpToLog("frame");
    }

    ImGui::SeparatorText("Frame time");
    const auto& history = cpu.frameHistory();
    const float scale = std::max(2.0f * 1000.0f / 60.0f, cpu.maxFrameMs());
    ImGui::PlotLines("##frame", history.data(), static_cast<int>(history.size()), static_cast<int>(cpu.historyHead()),
                     std::format("frame {:.2f} ms (min {:.2f}, max {:.2f})", cpu.averageFrameMs(), cpu.minFrameMs(),
                                 cpu.maxFrameMs())
                         .c_str(),
                     0.0f, scale, ImVec2(-1.0f, 60.0f));
    float cpuWorkMax = 0.0f;
    for (float v : m_cpuWorkHistory) cpuWorkMax = std::max(cpuWorkMax, v);
    ImGui::PlotLines("##cpuwork", m_cpuWorkHistory.data(), static_cast<int>(m_cpuWorkHistory.size()),
                     static_cast<int>(m_cpuWorkHead), "main thread CPU work (excl. waits)", 0.0f,
                     std::max(cpuWorkMax, 1.0f), ImVec2(-1.0f, 50.0f));

    ImGui::SeparatorText("GPU passes");
    if (!gpu.enabled() || gpu.results().empty()) {
        ImGui::TextDisabled("No GPU timings (profiler off or results pending).");
    } else if (ImGui::BeginTable("gpu", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Pass", ImGuiTableColumnFlags_WidthStretch, 2.0f);
        ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthFixed, 50.0f);
        ImGui::TableSetupColumn("avg", ImGuiTableColumnFlags_WidthFixed, 50.0f);
        ImGui::TableSetupColumn("history", ImGuiTableColumnFlags_WidthStretch, 2.0f);
        ImGui::TableHeadersRow();
        for (const prof::GpuScopeResult& result : gpu.results()) {
            const prof::GpuScopeHistory& h = gpu.histories()[result.history];
            float maxMs = 0.01f;
            for (float v : h.samples) maxMs = std::max(maxMs, v);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%*s%s", static_cast<int>(result.depth) * 2, "", result.name);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", result.ms);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", result.avgMs);
            ImGui::TableNextColumn();
            ImGui::PushID(static_cast<int>(result.history));
            ImGui::PlotLines("##h", h.samples.data(), static_cast<int>(h.samples.size()), static_cast<int>(h.head),
                             nullptr, 0.0f, maxMs, ImVec2(-1.0f, 18.0f));
            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    ImGui::SeparatorText("Pipeline statistics");
    bool anyStats = false;
    for (uint32_t s = 0; s < static_cast<uint32_t>(prof::StatsScope::Count); ++s) {
        const prof::PipelineStatistics& st = gpu.statistics(static_cast<prof::StatsScope>(s));
        if (!st.valid) continue;
        anyStats = true;
        ImGui::Text("%s", prof::statsScopeName(static_cast<prof::StatsScope>(s)));
        ImGui::Indent();
        ImGui::Text("IA vertices %.2fM, primitives %.2fM", st.inputVertices / 1e6, st.inputPrimitives / 1e6);
        ImGui::Text("VS invocations %.2fM, clipped primitives %.2fM", st.vertexInvocations / 1e6,
                    st.clippingPrimitives / 1e6);
        ImGui::Text("FS invocations %.2fM", st.fragmentInvocations / 1e6);
        ImGui::Unindent();
    }
    if (!anyStats) ImGui::TextDisabled("No statistics collected (disabled, unsupported or pending).");

    ImGui::SeparatorText("CPU scopes (main thread)");
    for (const prof::CpuThreadFrame& thread : cpu.lastFrame().threads) {
        if (thread.name != "main") continue;
        if (ImGui::BeginTable("cpu", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Scope", ImGuiTableColumnFlags_WidthStretch, 3.0f);
            ImGui::TableSetupColumn("avg ms", ImGuiTableColumnFlags_WidthFixed, 55.0f);
            ImGui::TableSetupColumn("max ms", ImGuiTableColumnFlags_WidthFixed, 55.0f);
            ImGui::TableHeadersRow();
            for (const prof::CpuScopeStat& scope : thread.scopes) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                if (scope.idle) ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                ImGui::Text("%*s%s", static_cast<int>(scope.depth) * 2, "", scope.name);
                if (scope.idle) ImGui::PopStyleColor();
                ImGui::TableNextColumn();
                ImGui::Text("%.3f", scope.avgMs);
                ImGui::TableNextColumn();
                ImGui::Text("%.3f", scope.maxMs);
            }
            ImGui::EndTable();
        }
    }
}

} // namespace core

namespace core {

void Application::uiRayTracing() {
    gfx::RenderSettings& s = m_settings;
    const bool available = m_renderer->rayTracingAvailable();
    const gfx::RenderStats& stats = m_renderer->stats();
    const prof::GpuProfiler& gpu = m_renderer->gpuProfiler();
    const VkExtent2D extent = m_renderer->extent();

    ImGui::TextWrapped("Hardware ray tracing: %s", m_context.rayTracingStatus.c_str());
    {
        const gfx::PathTracer& pathTracer = m_renderer->pathTracer();
        ImGui::TextWrapped("Path tracing: %s", !m_context.rayTracingEnabled ? "unavailable"
                                               : !pathTracer.available()    ? "UNAVAILABLE (see the log)"
                                               : pathTracer.shaderExecutionReordering() ? "available, with shader execution reordering"
                                                                                        : "available, without shader execution reordering");
        if (!pathTracer.compatNote().empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.6f, 0.3f, 1.0f));
            ImGui::TextWrapped("%s", pathTracer.compatNote().c_str());
            ImGui::PopStyleColor();
        }
    }
    if (!available)
        disabledReason("Ray-traced shadows and path tracing are unavailable on this device/configuration; the renderer "
                       "rasterizes with shadow maps. Nothing is approximated in screen space instead.");
    const bool busy = m_experiment.kind != Experiment::None;
    ImGui::BeginDisabled(!available || busy);

    // --- renderer selection -----------------------------------------------------------------
    ImGui::SeparatorText("Renderer (T)");
    int mode = static_cast<int>(s.renderMode);
    if (ImGui::RadioButton("Rasterization", mode == 0)) s.renderMode = gfx::RenderMode::Raster;
    ImGui::SameLine();
    if (ImGui::RadioButton("Hybrid (in development)", mode == 2)) s.renderMode = gfx::RenderMode::Hybrid;
    ImGui::SameLine();
    if (ImGui::RadioButton("Path tracing", mode == 1)) s.renderMode = gfx::RenderMode::PathTraced;
    helpMarker("Path tracing replaces the scene and shadow passes. Exposure and tone mapping still apply; FXAA does not.\n"
               "Hybrid is in development (docs/WERE_ROADMAP.md): it currently renders like rasterization. Its G-buffer, "
               "motion vectors and Hi-Z can be inspected in the Debug Views tab.");
    ImGui::SliderFloat("Sun angular radius", &s.sunAngularRadius, 0.0f, 5.0f, "%.2f deg");
    helpMarker("Radius of the sun's disc (the real sun: 0.27). Used by the path tracer and by soft ray-traced shadows. "
               "0 = a point-like sun with perfectly hard shadows.");

    // --- sun shadows ------------------------------------------------------------------------
    ImGui::SeparatorText("Sun shadows in the rasterizer (H)");
    enumCombo("Technique", &s.shadows.technique, static_cast<uint32_t>(gfx::ShadowTechnique::Count), gfx::shadowTechniqueName);
    if (!s.shadows.enabled) disabledReason("Shadows are disabled (Shadows tab / F6).");
    ImGui::SliderFloat("Ray origin bias (m)", &s.shadows.rtNormalBias, 0.0f, 0.02f, "%.4f");
    helpMarker("Shadow rays start slightly above the surface along its normal. The floating-point safe offset is always "
               "applied; this adds a world-space distance that hides the faceting of coarse curved meshes.");
    ImGui::Checkbox("Soft shadows (sample the sun's disc)", &s.shadows.rtSoft);
    ImGui::BeginDisabled(!s.shadows.rtSoft);
    int rays = static_cast<int>(s.shadows.rtSoftRays);
    if (ImGui::SliderInt("Rays per fragment", &rays, 1, 16)) s.shadows.rtSoftRays = static_cast<uint32_t>(rays);
    ImGui::EndDisabled();
    helpMarker("Not denoised or accumulated: with few rays the penumbra is visibly noisy. Hard shadows use 1 ray.");
    if (s.shadows.technique == gfx::ShadowTechnique::Compare)
        ImGui::SliderFloat("Comparison divider", &s.shadows.compareSplit, 0.0f, 1.0f, "%.2f");
    ImGui::TextDisabled("Alpha-masked geometry is tested against its texture; blended decals cast no shadow.");
    if (ImGui::Button("Lit")) s.debugView = gfx::DebugView::Lit;
    ImGui::SameLine();
    if (ImGui::Button("RT visibility")) s.debugView = gfx::DebugView::RtShadow;
    ImGui::SameLine();
    if (ImGui::Button("Difference")) s.debugView = gfx::DebugView::ShadowDifference;
    ImGui::SameLine();
    if (ImGui::Button("Ray count")) s.debugView = gfx::DebugView::RayCount;
    ImGui::Text("This frame: %s%s", stats.shadowMapsRendered ? "shadow maps " : "", stats.rayTracedShadows ? "ray queries" : "");

    if (ImGui::Button("Measure shadow cost (A/B)")) startExperiment(Experiment::Shadows, 20, 100);
    helpMarker("Ray-queried shadows run inside the scene pass, so they have no GPU timer scope of their own. This renders "
               "the current view without shadows, with shadow maps and with ray-traced shadows (about 120 frames each) "
               "and compares the measured GPU frame times.");
    if (m_shadowTimingValid && ImGui::BeginTable("shadowtiming", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders)) {
        ImGui::TableSetupColumn("Variant");
        ImGui::TableSetupColumn("GPU frame");
        ImGui::TableSetupColumn("Scene pass");
        ImGui::TableSetupColumn("Shadow pass");
        ImGui::TableHeadersRow();
        for (const ExperimentResult& r : m_shadowTiming) {
            if (r.samples == 0) continue;
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(r.label);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f ms", r.frameMs);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f ms", r.sceneMs);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f ms", r.shadowMs);
        }
        ImGui::EndTable();
        ImGui::Text("Cost over no shadows: shadow maps %+.3f ms%s", m_shadowTiming[1].frameMs - m_shadowTiming[0].frameMs,
                    m_shadowTiming[2].samples
                        ? std::format(", ray traced {:+.3f} ms", m_shadowTiming[2].frameMs - m_shadowTiming[0].frameMs).c_str()
                        : "");
    }

    // --- path tracer ------------------------------------------------------------------------
    ImGui::SeparatorText("Path tracer");
    gfx::PathTracerSettings& pt = s.pathTracer;
    const gfx::PathTracer& tracer = m_renderer->pathTracer();
    if (stats.pathTraced && tracer.reconstructing()) {
        const uint32_t still = std::min(tracer.staticFrames() + 1, pt.denoiser.historyCap);
        ImGui::ProgressBar(static_cast<float>(still) / static_cast<float>(std::max(pt.denoiser.historyCap, 1u)), ImVec2(-1.0f, 0.0f),
                           std::format("reconstruction: {} frames of history at a still camera ({} spp each)", still,
                                       stats.pathTracerFrameSamples).c_str());
        ImGui::Text("%u frames since the last restart  |  %u restarts, last: %s", stats.pathTracerSamples / std::max(pt.samplesPerFrame, 1u),
                    tracer.resetCount(), tracer.lastResetReason().c_str());
    } else if (stats.pathTraced) {
        const std::string label = pt.maxSamples ? std::format("{} / {} samples", stats.pathTracerSamples, pt.maxSamples)
                                                : std::format("{} samples", stats.pathTracerSamples);
        const float fraction = pt.maxSamples ? static_cast<float>(stats.pathTracerSamples) / static_cast<float>(pt.maxSamples)
                                             : 1.0f;
        ImGui::ProgressBar(fraction, ImVec2(-1.0f, 0.0f), label.c_str());
        ImGui::Text("%s  |  %u restarts, last: %s", stats.pathTracerFrameSamples ? "accumulating" : "sample limit reached",
                    tracer.resetCount(), tracer.lastResetReason().c_str());
    } else {
        ImGui::TextDisabled("Not active (renderer: rasterization).");
    }
    if (ImGui::Button("Reset accumulation (R)")) m_renderer->resetPathTracer("reset requested");
    int spp = static_cast<int>(pt.samplesPerFrame);
    if (ImGui::SliderInt("Samples per pixel per frame", &spp, 1, 16)) pt.samplesPerFrame = static_cast<uint32_t>(spp);
    int bounces = static_cast<int>(pt.maxBounces);
    if (ImGui::SliderInt("Max bounces", &bounces, 0, 16)) pt.maxBounces = static_cast<uint32_t>(bounces);
    helpMarker("Indirect bounces after the first hit. 0 = direct light from the sun and point lights only (the sky "
               "needs at least one bounce).");
    int maxSamples = static_cast<int>(pt.maxSamples);
    if (ImGui::InputInt("Sample limit (0 = none)", &maxSamples, 64, 1024)) pt.maxSamples = static_cast<uint32_t>(std::max(maxSamples, 0));
    helpMarker("Tracing stops once this many samples are accumulated; the image stays on screen at no GPU cost. Raising "
               "the limit continues the same accumulation.");
    ImGui::Checkbox("Sample the sun directly (next-event estimation)", &pt.sunNee);
    ImGui::BeginDisabled(!pt.sunNee);
    ImGui::Checkbox("Multiple importance sampling for the sun", &pt.sunMis);
    ImGui::EndDisabled();
    helpMarker("All three combinations are unbiased estimators of the same image: direct sampling + MIS (best), direct "
               "sampling only, BSDF sampling only (very noisy for a small sun). Useful for validation. A sun of radius 0 "
               "is always sampled directly.");
    enumCombo("Point light sampling", &pt.lightSampling, static_cast<uint32_t>(gfx::LightSampling::Count),
              gfx::lightSamplingName);
    helpMarker("Each path vertex sends one shadow ray to a point light or an emissive triangle. Uniform: any light whose "
               "range reaches the vertex, with equal probability (Phase 3). Power-weighted: in proportion to the light's "
               "unoccluded contribution (intensity x falloff x cosine). Both are unbiased; power-weighted is less noisy.");
    ImGui::Checkbox("Importance-sample the environment", &pt.environmentNee);
    int envBounces = static_cast<int>(pt.environmentNeeMaxBounce);
    ImGui::BeginDisabled(!pt.environmentNee);
    if (ImGui::SliderInt("... up to bounce", &envBounces, 0, 16)) pt.environmentNeeMaxBounce = static_cast<uint32_t>(envBounces);
    ImGui::EndDisabled();
    helpMarker("One shadow ray per vertex towards a sky direction drawn from the HDR's luminance (sun disc excluded), "
               "combined with BSDF rays by multiple importance sampling. Off: the sky is only found by BSDF rays.");
    ImGui::Checkbox("Sample emissive triangles", &pt.emissiveNee);
    {
        int ris = static_cast<int>(pt.risCandidates);
        ImGui::BeginDisabled(!pt.emissiveNee);
        if (ImGui::SliderInt("RIS candidates (experimental)", &ris, 0, 16)) pt.risCandidates = static_cast<uint32_t>(ris);
        ImGui::EndDisabled();
        helpMarker("Phase 5 ReSTIR DI evaluation: resampled importance sampling of emissive triangles (candidates from "
                   "the power table, one chosen by its unshadowed contribution). 0 = the default sampler. No temporal / "
                   "spatial reuse; see the README for the measured comparison.");
    }
    helpMarker("Emissive surfaces are sampled explicitly (area-weighted by emitted power) and combined with BSDF hits by "
               "MIS. Sponza's only emitters are the light bulbs, which sit inside the lantern glass.");
    ImGui::Text("Emissive triangles: %u  |  point lights with a fixture: %u of %u", m_renderer->emissiveTriangleCount(),
                m_renderer->fixtureLightCount(), m_renderer->pointLightCount());
    helpMarker("A light's fixture (the glass and the bulb of the lantern that encloses it) is part of the emitter: its "
               "shadow rays pass through it. The lantern's metal frame and every other surface still cast shadows.");
    int rouletteStart = static_cast<int>(pt.rouletteStartBounce);
    if (ImGui::SliderInt("Russian roulette from bounce", &rouletteStart, 0, 8)) pt.rouletteStartBounce = static_cast<uint32_t>(rouletteStart);
    ImGui::Checkbox("Russian roulette", &pt.russianRoulette);
    ImGui::SliderFloat("Indirect radiance clamp", &pt.radianceClamp, 0.0f, 100.0f, pt.radianceClamp > 0.0f ? "%.1f" : "off");
    helpMarker("Limits the luminance of indirect contributions to suppress fireflies. Off = unbiased.");
    ImGui::Checkbox("Deterministic sampling", &pt.deterministic);
    helpMarker("Every accumulation uses the same random sequence, so the same view gives exactly the same image. Off: "
               "each restart draws a new sequence.");
    int seed = static_cast<int>(pt.seed);
    if (ImGui::InputInt("Seed", &seed)) pt.seed = static_cast<uint32_t>(std::max(seed, 0));
    ImGui::TextDisabled("Reference accumulation restarts on camera, lighting, material, geometry, resolution or path "
                        "tracing setting changes; reconstruction keeps its history across camera motion. Neither restarts "
                        "on UI, overlay, profiling, exposure or tone mapping changes.");
    if (ImGui::Button("Albedo")) s.debugView = gfx::DebugView::Albedo;
    ImGui::SameLine();
    if (ImGui::Button("Normals")) s.debugView = gfx::DebugView::Normal;
    ImGui::SameLine();
    if (ImGui::Button("Roughness")) s.debugView = gfx::DebugView::Roughness;
    ImGui::SameLine();
    if (ImGui::Button("Rays")) s.debugView = gfx::DebugView::RayCount;
    ImGui::SameLine();
    if (ImGui::Button("Samples")) s.debugView = gfx::DebugView::PtSamples;

    // --- denoiser ---------------------------------------------------------------------------
    ImGui::SeparatorText("Denoising and temporal reconstruction");
    gfx::DenoiserSettings& dn = pt.denoiser;
    const bool rrAvailable = tracer.rayReconstructionAvailable();
    gfx::DenoiserBackend backend = dn.backend;
    if (enumCombo("Reconstruction", &backend, static_cast<uint32_t>(gfx::DenoiserBackend::Count), gfx::denoiserBackendName))
        dn.backend = backend;
    helpMarker("DLSS Ray Reconstruction: NVIDIA's neural denoiser (NGX SDK, RTX GPUs, DLAA mode at the render "
               "resolution) fed with the path tracer's noisy radiance and guide buffers (albedos, normal + roughness, "
               "depth, motion, mirror hit distance). Where it is unavailable the custom SVGF-style denoiser is used.");
    const bool rrActive = dn.backend == gfx::DenoiserBackend::DlssRayReconstruction && rrAvailable;
    if (dn.backend == gfx::DenoiserBackend::DlssRayReconstruction && !rrAvailable)
        ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "DLSS-RR unavailable: %s. Using the custom denoiser.",
                           tracer.rayReconstructionStatus().c_str());
    if (rrActive) {
        static const uint32_t kPresets[] = {0, 4, 5, 6};
        static const char* const kPresetNames[] = {"Driver default", "D (measured best here)", "E", "F"};
        int presetIndex = 0;
        for (int i = 0; i < 4; ++i)
            if (kPresets[i] == dn.rrPreset) presetIndex = i;
        if (ImGui::Combo("DLSS-RR preset", &presetIndex, kPresetNames, 4)) dn.rrPreset = kPresets[presetIndex];
        helpMarker("Render preset of the network. D scored best on the quality benchmark (PSNR / temporal error while "
                   "moving); E flickers least on a still camera; the driver default is F at the time of writing. "
                   "Changing it recreates the feature (history restarts).");
        static const float kScales[] = {1.0f, 0.667f, 0.58f, 0.5f, 0.333f};
        static const char* const kScaleNames[] = {"DLAA (native, 100%)", "Quality (67%)", "Balanced (58%)",
                                                  "Performance (50%)", "Ultra Performance (33%)"};
        int scaleIndex = 0;
        for (int i = 1; i < 5; ++i)
            if (std::abs(kScales[i] - dn.rrRenderScale) < std::abs(kScales[scaleIndex] - dn.rrRenderScale)) scaleIndex = i;
        if (ImGui::Combo("DLSS-RR upscaling", &scaleIndex, kScaleNames, 5)) dn.rrRenderScale = kScales[scaleIndex];
        helpMarker("Traces rays at a fraction of the output resolution per axis and lets DLSS-RR reconstruct the full "
                   "image. Ray dispatch cost scales with the pixel count: Quality traces about 45% of the rays, "
                   "Performance 25%. Changing it reallocates the path tracer images (history restarts).");
        if (tracer.rayReconstructionActive()) {
            const VkExtent2D re = tracer.renderExtent();
            ImGui::Text("Tracing at %ux%u", re.width, re.height);
        }
        if (tracer.rayReconstructionActive())
            ImGui::Text("DLSS-RR %.3f ms, %.0f MiB (guide images + NGX)", gpu.averageMs("DLSS Ray Reconstruction"),
                        static_cast<double>(tracer.rayReconstructionBytes()) / 1048576.0);
    }
    ImGui::Checkbox("Denoising (spatial a-trous filter)", &dn.spatial);
    ImGui::SameLine();
    ImGui::Checkbox("Temporal accumulation", &dn.temporal);
    helpMarker("Both off = the unbiased progressive reference (restarts when the camera moves). Temporal only: history "
               "reprojected across camera motion, no spatial filter. Denoising only: one frame, filtered. Both: SVGF-style "
               "reconstruction. A still camera converges to the reference in all temporal modes.");
    ImGui::BeginDisabled(!dn.spatial && !dn.temporal);
    ImGui::BeginDisabled(rrActive);
    if (rrActive) ImGui::TextDisabled("Custom denoiser settings (inactive while DLSS Ray Reconstruction is used):");
    if (ImGui::Checkbox("Separate specular signal (experimental)", &dn.specularSignal)) {}
    helpMarker("Denoise the light of the specular lobe separately: reprojected through the reflected point and filtered "
               "within the reflection's footprint. Measured: no gain on the bundled scenes (<= 3 % glossy pixels) for "
               "2.5-5 ms more ray dispatch, hence off.");
    ImGui::SameLine();
    ImGui::Checkbox("Halton jitter", &dn.haltonJitter);
    helpMarker("One Halton sub-pixel offset per frame for the whole image (as DLSS-RR needs) instead of a random offset "
               "per pixel. Measured within noise of the default.");
    gfx::DenoiserQuality quality = dn.quality;
    if (enumCombo("Denoiser quality", &quality, static_cast<uint32_t>(gfx::DenoiserQuality::Count), gfx::denoiserQualityName))
        gfx::applyDenoiserQuality(dn, quality);
    int iterations = static_cast<int>(dn.iterations);
    if (ImGui::SliderInt("A-trous iterations", &iterations, 0, 8)) {
        dn.iterations = static_cast<uint32_t>(iterations);
        dn.quality = gfx::DenoiserQuality::Custom;
    }
    if (ImGui::Checkbox("5x5 kernel (else 3x3)", &dn.wideKernel)) dn.quality = gfx::DenoiserQuality::Custom;
    ImGui::SliderFloat("Luminance edge stopping", &dn.phiColor, 0.5f, 32.0f, "%.1f sigma");
    ImGui::SliderFloat("Normal edge stopping", &dn.phiNormal, 1.0f, 256.0f, "%.0f");
    ImGui::SliderFloat("Plane distance tolerance", &dn.phiDepth, 0.05f, 8.0f, "%.2f px");
    int historyCap = static_cast<int>(dn.historyCap);
    if (ImGui::SliderInt("History (still camera)", &historyCap, 1, 1024)) dn.historyCap = static_cast<uint32_t>(historyCap);
    int movingCap = static_cast<int>(dn.movingHistoryCap);
    if (ImGui::SliderInt("History (moving surfaces)", &movingCap, 1, 128)) dn.movingHistoryCap = static_cast<uint32_t>(movingCap);
    helpMarker("Frames a pixel's mean may average. Where the surface moves on screen the history is resampled every frame, "
               "so a shorter cap keeps it sharp; a still camera keeps accumulating towards the converged image.");
    ImGui::SliderFloat("History rejection: depth", &dn.depthTolerance, 0.001f, 0.2f, "%.3f (relative)");
    ImGui::SliderFloat("History rejection: normal", &dn.normalTolerance, 0.0f, 1.0f, "cos %.2f");
    helpMarker("A reprojected history sample is only reused if its depth matches within this fraction and its normal "
               "within this cosine; otherwise the pixel counts as disoccluded and restarts.");
    ImGui::Checkbox("Temporal anti-aliasing", &dn.taa);
    ImGui::SameLine();
    ImGui::Checkbox("Sub-pixel jitter", &dn.jitter);
    ImGui::SliderFloat("TAA current-frame weight", &dn.taaBlend, 0.02f, 1.0f, "%.2f");
    ImGui::Checkbox("Compare raw | denoised", &dn.compare);
    if (dn.compare) ImGui::SliderFloat("Divider", &dn.compareSplit, 0.0f, 1.0f, "%.2f");
    if (ImGui::Button("Raw")) s.debugView = gfx::DebugView::DenoiseRaw;
    ImGui::SameLine();
    if (ImGui::Button("Temporal")) s.debugView = gfx::DebugView::DenoiseTemporal;
    ImGui::SameLine();
    if (ImGui::Button("Denoised")) s.debugView = gfx::DebugView::Lit;
    ImGui::SameLine();
    if (ImGui::Button("Variance")) s.debugView = gfx::DebugView::DenoiseVariance;
    ImGui::SameLine();
    if (ImGui::Button("History")) s.debugView = gfx::DebugView::DenoiseHistory;
    ImGui::SameLine();
    if (ImGui::Button("Motion")) s.debugView = gfx::DebugView::MotionVectors;
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    ImGui::EndDisabled();

    // --- performance (measured) -------------------------------------------------------------
    ImGui::SeparatorText("Ray tracing performance (GPU timestamps)");
    const float pathMs = gpu.averageMs("Path Tracing");
    const float dispatchMs = gpu.averageMs("Ray Dispatch");
    const float accumulateMs = gpu.averageMs("Accumulation");
    if (stats.pathTraced && stats.pathTracerFrameSamples > 0 && dispatchMs > 0.0f && tracer.reconstructing()) {
        ImGui::Text("Path tracing %.3f ms: ray dispatch %.3f ms", pathMs, dispatchMs);
        static const char* const kPasses[] = {"DLSS Ray Reconstruction", "Denoise Temporal", "Denoise Variance", "Denoise A-Trous 1", "Denoise A-Trous 2",
                                              "Denoise A-Trous 3", "Denoise A-Trous 4", "Denoise A-Trous 5", "Denoise A-Trous 6",
                                              "Denoise A-Trous 7", "Denoise A-Trous 8", "Denoise Composite", "TAA"};
        float reconstruction = 0.0f;
        for (const char* pass : kPasses) {
            const float ms = gpu.averageMs(pass);
            if (ms <= 0.0f) continue;
            reconstruction += ms;
            ImGui::BulletText("%s %.3f ms", pass, ms);
        }
        ImGui::Text("Reconstruction total %.3f ms", reconstruction);
        const gfx::DenoiserStats& ds = tracer.denoiserStats();
        if (ds.valid && !tracer.rayReconstructionActive())
            ImGui::Text("History reused %.1f %% of surface pixels (disoccluded %.1f %%), mean history %.1f frames",
                        100.0 * ds.reusedPixels / ds.surfacePixels, 100.0 * (ds.surfacePixels - ds.reusedPixels) / ds.surfacePixels,
                        ds.meanHistory);
        const double paths = static_cast<double>(extent.width) * extent.height * stats.pathTracerFrameSamples;
        ImGui::Text("%.1f million paths per second (%ux%u x %u spp)", paths / (dispatchMs * 1e-3) / 1e6, extent.width,
                    extent.height, stats.pathTracerFrameSamples);
    } else if (stats.pathTraced && stats.pathTracerFrameSamples > 0 && dispatchMs > 0.0f) {
        ImGui::Text("Path tracing %.3f ms: ray dispatch %.3f ms, accumulation %.3f ms", pathMs, dispatchMs, accumulateMs);
        const double paths = static_cast<double>(extent.width) * extent.height * stats.pathTracerFrameSamples;
        ImGui::Text("%.1f million paths per second (%ux%u x %u spp)", paths / (dispatchMs * 1e-3) / 1e6, extent.width,
                    extent.height, stats.pathTracerFrameSamples);
    } else if (stats.pathTraced) {
        ImGui::TextDisabled("Idle: the sample limit is reached, nothing is traced.");
    } else {
        ImGui::TextDisabled("Path tracing timings appear while the path tracer is active.");
        ImGui::Text("Scene pass %.3f ms (includes ray-queried shadows when enabled), shadow maps %.3f ms",
                    gpu.averageMs("Scene Pass"), stats.shadowMapsRendered ? gpu.averageMs("Shadows") : 0.0f);
    }

    // --- acceleration structures --------------------------------------------------------------
    ImGui::SeparatorText("Acceleration structures");
    if (!available) {
        ImGui::TextDisabled("Not built.");
        return;
    }
    const gfx::AccelerationStats& as = m_renderer->accelerationStats();
    ImGui::Text("%u BLAS (one per mesh), %u geometries (%u non-opaque)", as.blasCount, as.geometryCount,
                as.nonOpaqueGeometryCount);
    ImGui::Text("TLAS: %u instances (one per scene node with a mesh)", as.instanceCount);
    ImGui::Text("%.2fM triangles in BLASes, %.2fM reachable through the TLAS", as.blasTriangles / 1e6,
                as.instancedTriangles / 1e6);
    if (ImGui::BeginTable("asmemory", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders)) {
        const auto row = [](const char* name, const std::string& value) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(name);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(value.c_str());
        };
        const auto mibf = [](uint64_t bytes) { return std::format("{:.2f} MiB", static_cast<double>(bytes) / (1024.0 * 1024.0)); };
        row("BLAS memory", mibf(as.blasBytes));
        row("BLAS before compaction", as.compacted ? mibf(as.blasBytesUncompacted) : std::string("not compacted"));
        row("TLAS memory", mibf(as.tlasBytes));
        row("Instance buffer + geometry table", std::format("{:.1f} KiB", (as.instanceBufferBytes + as.geometryTableBytes) / 1024.0));
        row("Build scratch (freed after the build)", mibf(as.scratchBytes));
        row("Path tracer images + SBT", mibf(m_renderer->pathTracer().memoryBytes()));
        if (as.gpuTimingsValid) {
            row("BLAS build (GPU)", std::format("{:.2f} ms in {} batches", as.blasBuildGpuMs, as.buildBatches));
            row("BLAS compaction (GPU)", std::format("{:.2f} ms", as.compactionGpuMs));
            row("TLAS build (GPU)", std::format("{:.3f} ms", as.tlasBuildGpuMs));
        }
        row("Build, wall clock incl. submission", std::format("{:.1f} ms", as.totalCpuMs));
        row("Path tracing pipeline creation", std::format("{:.1f} ms", m_renderer->pathTracer().pipelineCreateMs()));
        ImGui::EndTable();
    }
    ImGui::TextDisabled("Built once at scene load (static scene); nothing is rebuilt per frame.");
}

void Application::uiParallax() {
    gfx::ParallaxSettings& pom = m_settings.parallax;
    const gfx::GpuScene& gpuScene = m_renderer->gpuScene();
    const gfx::RenderStats& stats = m_renderer->stats();
    const bool busy = m_experiment.kind != Experiment::None;
    if (stats.pathTraced)
        disabledReason("Raster only: the path tracer shades the flat surface with its normal map (parallax occlusion "
                       "mapping is a rasterizer effect).");

    ImGui::TextWrapped("Parallax occlusion mapping displaces texture lookups along the view ray through a height map. "
                       "It runs in the rasterizer for materials that have height data.");
    ImGui::Text("%u material%s with a height map  |  %s", gpuScene.heightMappedMaterialCount,
                gpuScene.heightMappedMaterialCount == 1 ? "" : "s",
                stats.parallaxMapping ? "active this frame" : stats.pathTraced ? "inactive (path tracing)" : "inactive");
    if (gpuScene.heightMappedMaterialCount == 0)
        disabledReason("No material has height data. glTF has no height map slot and Intel Sponza ships none (its normal "
                       "maps are not height maps and are never used as such). Assign a height map below or enable the "
                       "test material.");

    ImGui::BeginDisabled(busy);
    ImGui::SeparatorText("Settings (J)");
    ImGui::Checkbox("Enable parallax occlusion mapping", &pom.enabled);
    static const char* const kPresetNames[] = {"Low (4-16 layers)", "Medium (8-32)", "High (16-64)", "Ultra (32-128)", "Custom"};
    uint32_t preset = static_cast<uint32_t>(pom.preset);
    if (combo("Quality preset", &preset, kPresetNames, 5)) gfx::applyParallaxPreset(pom, static_cast<gfx::ParallaxPreset>(preset));
    ImGui::SliderFloat("Height scale (m)", &pom.heightScale, 0.0f, 0.15f, "%.3f");
    helpMarker("World-space distance between the lowest and highest point of a height map. Converted to texture space "
               "per material from the size of its UV mapping, so the relief has the same depth everywhere.");
    int minLayers = static_cast<int>(pom.minLayers), maxLayers = static_cast<int>(pom.maxLayers);
    bool layersChanged = ImGui::SliderInt("Min layers (facing)", &minLayers, 1, 128);
    layersChanged |= ImGui::SliderInt("Max layers (grazing)", &maxLayers, 1, 256);
    if (layersChanged) {
        pom.minLayers = static_cast<uint32_t>(minLayers);
        pom.maxLayers = static_cast<uint32_t>(std::max(maxLayers, minLayers));
        pom.preset = gfx::ParallaxPreset::Custom;
    }
    helpMarker("The ray march uses the minimum when looking straight at the surface and the maximum at grazing angles. "
               "The hit is refined by interpolating between the last two samples.");
    ImGui::Checkbox("Self-shadowing (towards the sun)", &pom.selfShadow);
    ImGui::BeginDisabled(!pom.selfShadow);
    ImGui::SliderFloat("Self-shadow strength", &pom.selfShadowStrength, 0.0f, 2.0f, "%.2f");
    ImGui::EndDisabled();
    ImGui::DragFloatRange2("Distance fade (m)", &pom.fadeStart, &pom.fadeEnd, 0.25f, 0.0f, 200.0f, "from %.1f", "to %.1f");
    helpMarker("The relief flattens out between these distances and no height samples are taken beyond: far away it "
               "would cost time and shimmer.");

    ImGui::SeparatorText("Visualization");
    if (ImGui::Button("Lit")) m_settings.debugView = gfx::DebugView::Lit;
    ImGui::SameLine();
    if (ImGui::Button("Height")) m_settings.debugView = gfx::DebugView::PomHeight;
    ImGui::SameLine();
    if (ImGui::Button("UV displacement")) m_settings.debugView = gfx::DebugView::PomDisplacement;

    // --- material selection and height map assignment -----------------------------------------
    ImGui::SeparatorText("Material");
    const std::vector<scene::Material>& base = m_materialBase.materials;
    m_uiMaterial = std::clamp(m_uiMaterial, 0, std::max(static_cast<int>(base.size()) - 1, 0));
    if (!base.empty() && ImGui::BeginCombo("Material", base[m_uiMaterial].name.c_str())) {
        for (int i = 0; i < static_cast<int>(base.size()); ++i) {
            const bool hasHeight = m_scene->materials[i].heightTexture >= 0;
            if (ImGui::Selectable(std::format("{}{}", base[i].name, hasHeight ? "  [height map]" : "").c_str(), i == m_uiMaterial))
                m_uiMaterial = i;
        }
        ImGui::EndCombo();
    }
    if (!base.empty()) {
        const scene::Material& material = m_scene->materials[m_uiMaterial];
        const std::string& name = base[m_uiMaterial].name;
        ImGui::Text("UV mapping: %.2f m per UV unit  |  height map: %s", material.uvWorldScale,
                    material.heightTexture >= 0 ? m_scene->textures[material.heightTexture].name.c_str() : "none");

        ImGui::InputText("Height map file", m_heightMapPathInput.data(), m_heightMapPathInput.size());
        helpMarker("A greyscale image (PNG, JPG, TGA, ...): white = high, black = low. Images that look like tangent-space "
                   "normal maps are refused. The scene's own files are not modified.");
        ImGui::SliderFloat("Material height multiplier", &m_heightMapScaleInput, 0.1f, 4.0f, "%.2f");
        if (ImGui::Button("Assign to this material") && m_heightMapPathInput[0] != '\0') {
            std::erase_if(m_heightMaps, [&](const scene::HeightMapAssignment& a) { return a.material == name; });
            m_heightMaps.push_back({name, std::filesystem::path(m_heightMapPathInput.data()), m_heightMapScaleInput});
            reloadTextures();
        }
        ImGui::SameLine();
        const bool assigned = std::any_of(m_heightMaps.begin(), m_heightMaps.end(),
                                          [&](const scene::HeightMapAssignment& a) { return a.material == name; });
        ImGui::BeginDisabled(!assigned);
        if (ImGui::Button("Remove height map")) {
            std::erase_if(m_heightMaps, [&](const scene::HeightMapAssignment& a) { return a.material == name; });
            reloadTextures();
        }
        ImGui::EndDisabled();

        ImGui::SeparatorText("Test material");
        ImGui::TextWrapped("Procedural paving stones: base colour, normal map and height map generated from one height "
                           "field, applied to a material at runtime.");
        const bool onThis = m_pomTestEnabled && m_pomTestMaterial == m_uiMaterial;
        if (ImGui::Button(onThis ? "Regenerate on this material" : "Apply to this material")) {
            m_pomTestEnabled = true;
            m_pomTestMaterial = m_uiMaterial;
            reloadTextures();
        }
        helpMarker("The generated normal map matches the relief at the height scale in effect when it is applied; "
                   "regenerate after changing the height scale.");
        ImGui::SameLine();
        ImGui::BeginDisabled(!m_pomTestEnabled);
        if (ImGui::Button("Remove test material")) {
            m_pomTestEnabled = false;
            reloadTextures();
        }
        ImGui::EndDisabled();
        if (m_pomTestEnabled) ImGui::Text("Applied to '%s'", base[std::clamp(m_pomTestMaterial, 0, static_cast<int>(base.size()) - 1)].name.c_str());
    }
    if (!m_pomStatus.empty()) ImGui::TextWrapped("Status: %s", m_pomStatus.c_str());
    ImGui::TextDisabled("Assigning or removing re-uploads the scene's textures (a moment's pause).");

    // --- measured cost ------------------------------------------------------------------------
    ImGui::SeparatorText("Performance");
    ImGui::BeginDisabled(gpuScene.heightMappedMaterialCount == 0);
    if (ImGui::Button("Measure parallax cost (A/B)")) startExperiment(Experiment::Parallax, 20, 100);
    ImGui::EndDisabled();
    helpMarker("Parallax mapping runs inside the scene pass. This renders the current view with it off and on (about "
               "120 frames each) and compares the measured GPU times.");
    if (m_pomTimingValid) {
        ImGui::Text("Scene pass: %.3f ms off, %.3f ms on", m_pomTiming[0].sceneMs, m_pomTiming[1].sceneMs);
        ImGui::Text("GPU frame: %.3f ms off, %.3f ms on  (cost %+.3f ms)", m_pomTiming[0].frameMs, m_pomTiming[1].frameMs,
                    m_pomTiming[1].frameMs - m_pomTiming[0].frameMs);
    }
    ImGui::EndDisabled();

    ImGui::SeparatorText("Limitations");
    ImGui::TextWrapped("Rasterizer only. The effect changes texture lookups, not geometry: silhouettes, the depth buffer, "
                       "shadow maps, ray-traced shadows and the path tracer all see the flat surface (the acceleration "
                       "structures contain the original triangles). Shadows cast onto the relief land on the flat "
                       "surface; self-shadowing inside the relief is from the sun only.");
}


// ---------------------------------------------------------------------------------------------
// Exploration / Audio
// ---------------------------------------------------------------------------------------------

void Application::uiExploration() {
    // --- scene -------------------------------------------------------------------------------------
    ImGui::SeparatorText("Scene");
    {
        static int selected = -1;
        const std::filesystem::path current = std::filesystem::weakly_canonical(m_scenePath);
        if (selected < 0 || selected >= static_cast<int>(m_sceneChoices.size()))
            for (size_t i = 0; i < m_sceneChoices.size(); ++i)
                if (m_sceneChoices[i].second == current) selected = static_cast<int>(i);
        const char* preview = selected >= 0 && selected < static_cast<int>(m_sceneChoices.size())
                                  ? m_sceneChoices[static_cast<size_t>(selected)].first.c_str()
                                  : "";
        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::BeginCombo("##scene", preview)) {
            for (size_t i = 0; i < m_sceneChoices.size(); ++i)
                if (ImGui::Selectable(m_sceneChoices[i].first.c_str(), static_cast<int>(i) == selected)) selected = static_cast<int>(i);
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        const bool loaded = selected >= 0 && selected < static_cast<int>(m_sceneChoices.size()) &&
                            m_sceneChoices[static_cast<size_t>(selected)].second == current;
        ImGui::BeginDisabled(selected < 0 || loaded);
        if (ImGui::Button("Load scene")) m_pendingScene = m_sceneChoices[static_cast<size_t>(selected)].second;
        ImGui::EndDisabled();
        helpMarker("Replaces the scene (blocks for a few seconds; the Bistro takes longest). Audio keeps playing. "
                   "Scenes are found in assets/scenes: Intel Sponza and the Bistro_v5_2 FBX files.");
        if (!m_sceneStatus.empty()) ImGui::TextDisabled("%s", m_sceneStatus.c_str());
        if (m_collision.valid())
            ImGui::TextDisabled("Collision: %u triangles (%u non-opaque left out), %.0f MiB, built in %.0f ms", m_collision.triangleCount(),
                                m_collision.excludedTriangles(), static_cast<double>(m_collision.memoryBytes()) / 1048576.0,
                                m_collision.buildMs());
    }

    // --- camera ------------------------------------------------------------------------------------
    ImGui::SeparatorText("Camera");
    bool exploring = m_exploring;
    if (ImGui::RadioButton("Free-fly", !exploring)) setExploration(false);
    ImGui::SameLine();
    ImGui::BeginDisabled(!m_collision.valid());
    if (ImGui::RadioButton("Exploration (X)", exploring)) setExploration(true);
    ImGui::EndDisabled();
    helpMarker("Exploration: W/A/S/D walk, mouse look, Shift sprint, Ctrl crouch, Space jump, Esc releases the mouse "
               "(left click captures it again), X back to free-fly. Free-fly: hold right mouse or Tab to look, Q/E down/up.");
    if (m_exploring) {
        ImGui::Text("%s  |  %.2f m/s  |  ground: %s", m_player.grounded() ? "on the ground" : "in the air", m_player.horizontalSpeed(),
                    m_sceneAudio.materialName(m_player.groundMaterial()).c_str());
        ImGui::TextDisabled("%u steps, %.0f m walked", m_player.stepCount(), m_player.distanceWalked());
        if (ImGui::Button("Respawn at the start point")) {
            glm::vec3 feet;
            float yaw = m_camera.yaw;
            if (findSpawnPoint(feet, yaw)) {
                m_player.spawn(m_collision, feet, yaw);
                m_camera.yaw = yaw;
                m_renderer->resetPathTracer("player respawned");
            }
        }
    }
    explore::ControllerSettings& c = m_controller;
    ImGui::SliderFloat("Walk speed", &c.walkSpeed, 0.5f, 4.0f, "%.2f m/s");
    float sprintSpeed = c.walkSpeed * c.sprintMultiplier;
    if (ImGui::SliderFloat("Sprint speed", &sprintSpeed, c.walkSpeed, c.walkSpeed * 4.0f, "%.2f m/s"))
        c.sprintMultiplier = sprintSpeed / std::max(c.walkSpeed, 0.01f);
    float sensitivity = m_camera.lookSensitivity * 1000.0f;
    if (ImGui::SliderFloat("Mouse sensitivity", &sensitivity, 0.3f, 8.0f, "%.2f mrad/px")) m_camera.lookSensitivity = sensitivity / 1000.0f;
    if (ImGui::SliderFloat("Camera height", &c.eyeHeight, 1.2f, 2.0f, "%.2f m")) c.standingHeight = c.eyeHeight + 0.13f;
    helpMarker("Eye height above the feet when standing; the capsule is 13 cm taller.");
    ImGui::BeginDisabled(!c.headBob);
    ImGui::SliderFloat("Head bob intensity", &c.headBobAmount, 0.0f, 2.0f, "%.2f");
    ImGui::EndDisabled();
    ImGui::SliderFloat("Jump strength", &c.jumpSpeed, 0.0f, 6.0f, "%.2f m/s");
    ImGui::SameLine();
    ImGui::TextDisabled("%.2f m", c.jumpSpeed * c.jumpSpeed / (2.0f * std::max(c.gravity, 0.1f)));
    ImGui::SliderFloat("Gravity", &c.gravity, 1.0f, 25.0f, "%.2f m/s2");
    ImGui::SliderFloat("Free-fly speed", &m_camera.moveSpeed, 0.1f, 50.0f, "%.1f m/s", ImGuiSliderFlags_Logarithmic);

    // --- audio -------------------------------------------------------------------------------------
    ImGui::SeparatorText("Audio");
    const audio::EnvironmentAudioStats& st = m_sceneAudio.stats();
    const audio::AudioDiscovery& discovery = m_sceneAudio.discovery();
    ImGui::TextWrapped("Device: %s", m_audioStatus.c_str());
    if (!discovery.rootExists) disabledReason(std::format("Audio folder not found: {}", discovery.root.string()).c_str());
    else if (m_audioEngine.available() && !st.loaded) ImGui::TextDisabled("Decoding audio assets...");
    else if (st.loaded)
        ImGui::TextDisabled("%u files decoded in %.1f s (%.0f s of audio, %.0f MiB)", st.filesDecoded, st.loadSeconds, st.secondsDecoded,
                            static_cast<double>(st.bytes) / 1048576.0);
    // Output meters: what each bus actually delivers to the mixer (the device callback's output).
    if (m_audioEngine.available()) {
        static const char* const busLabels[] = {"Ambience", "Birds", "Footsteps", "Wind", "Buffeting"};
        for (size_t b = 0; b < m_uiLevelDb.size(); ++b) {
            const float db = m_uiLevelDb[b];
            ImGui::ProgressBar(std::clamp((db + 70.0f) / 70.0f, 0.0f, 1.0f), ImVec2(160.0f, 0.0f),
                               db > -119.0f ? std::format("{:.0f} dBFS", db).c_str() : "silent");
            ImGui::SameLine();
            ImGui::TextUnformatted(busLabels[b]);
        }
        helpMarker("RMS level each bus delivers to the mixer, measured in the audio callback (before the master volume).");
    }
    if (ImGui::TreeNode("Audio files")) {
        if (st.loaded) {
            for (const audio::AudioFileReport& r : st.files) {
                const ImVec4 colour = r.loaded ? ImVec4(0.55f, 0.85f, 0.55f, 1.0f)
                                               : (r.detail.starts_with("discovered") || r.detail.starts_with("not needed")
                                                      ? ImVec4(0.6f, 0.6f, 0.6f, 1.0f)
                                                      : ImVec4(0.95f, 0.45f, 0.35f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_Text, colour);
                ImGui::TextWrapped("%s %s [%s]: %s", r.loaded ? "+" : "-", r.file.c_str(), r.role.c_str(), r.detail.c_str());
                ImGui::PopStyleColor();
            }
        } else {
            for (const audio::AudioFile& file : discovery.files)
                ImGui::BulletText("%s  [%s]", file.relative.c_str(), audio::audioCategoryName(file.category));
        }
        for (const std::string& skipped : discovery.skipped) ImGui::BulletText("skipped: %s", skipped.c_str());
        if (discovery.files.empty()) ImGui::TextDisabled("none");
        if (!st.missing.empty()) {
            ImGui::SeparatorText("Still needs recordings");
            for (const std::string& m : st.missing) ImGui::BulletText("%s", m.c_str());
        }
        ImGui::TreePop();
    }
    audio::EnvironmentAudioSettings& a = m_audioSettings;
    const bool device = m_audioEngine.available();
    ImGui::BeginDisabled(!device);
    ImGui::SliderFloat("Master", &a.master, 0.0f, 1.0f);
    ImGui::SliderFloat("Ambience", &a.ambience, 0.0f, 1.0f);
    ImGui::BeginDisabled(st.loaded && st.birdSources == 0);
    ImGui::SliderFloat("Birds", &a.birds, 0.0f, 1.0f);
    ImGui::EndDisabled();
    ImGui::BeginDisabled(st.loaded && std::all_of(st.footstepSamples.begin(), st.footstepSamples.end(), [](uint32_t n) { return n == 0; }));
    ImGui::SliderFloat("Footsteps", &a.footsteps, 0.0f, 1.0f);
    ImGui::EndDisabled();
    ImGui::BeginDisabled(st.loaded && !st.windBed);
    ImGui::SliderFloat("Wind", &a.windAmbience, 0.0f, 1.0f);
    ImGui::EndDisabled();
    if (st.loaded && !st.windBed) disabledReason("No wind recordings at all (ambience/wind).");
    else if (st.windFromMicrophone)
        helpMarker("Environmental wind derived from the microphone wind recording (no dedicated wind ambience recordings).");
    ImGui::BeginDisabled(st.loaded && !st.buffetingAvailable);
    ImGui::Checkbox("Wind buffeting", &a.buffetingEnabled);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.5f);
    ImGui::SliderFloat("Buffeting volume", &a.buffeting, 0.0f, 1.0f);
    ImGui::SliderFloat("Buffeting intensity", &a.buffetingIntensity, 0.0f, 1.0f);
    helpMarker("Wind striking the camera's microphone (a listener effect from the microphone wind recordings): stronger "
               "facing into the wind and in gusts, weaker facing away and where buildings shelter the listener upwind.");
    ImGui::EndDisabled();
    if (st.loaded && !st.buffetingAvailable) disabledReason("No microphone wind recordings (ambience/wind/*mic*).");
    ImGui::Checkbox("Spatial audio", &a.spatial);
    helpMarker("Off: positional sounds play centred (distance attenuation stays).");
    ImGui::SameLine();
    ImGui::Checkbox("Show emitters", &a.debugEmitters);
    ImGui::EndDisabled();
    if (!device) disabledReason("No audio output: the controls apply once a device is available (restart without --no-audio).");

    if (ImGui::TreeNode("Wind and birds")) {
        float windYaw = glm::degrees(std::atan2(a.wind.direction.x, -a.wind.direction.z));
        if (ImGui::SliderFloat("Wind blows towards", &windYaw, -180.0f, 180.0f, "%.0f deg")) {
            const float r = glm::radians(windYaw);
            a.wind.direction = glm::vec3(std::sin(r), 0.0f, -std::cos(r));
        }
        helpMarker("Compass angle of the direction the wind blows towards (0 = -Z, 90 = +X). Static for now; a weather "
                   "system can drive audio::WindParameters later.");
        ImGui::SliderFloat("Wind speed", &a.wind.speed, 0.0f, 20.0f, "%.1f m/s");
        ImGui::SliderFloat("Gustiness", &a.wind.gustiness, 0.0f, 1.0f);
        ImGui::SliderFloat("Gust frequency", &a.wind.gustFrequency, 0.02f, 1.0f, "%.2f /s");
        ImGui::SliderInt("Max overlapping bird calls", &a.maxBirdCalls, 0, 8);
        ImGui::DragFloatRange2("Call interval", &a.birdIntervalMin, &a.birdIntervalMax, 0.1f, 0.5f, 120.0f, "%.1f s", "%.1f s");
        ImGui::TextDisabled("outdoor %.2f (sky above %.2f), wind exposure %.2f, gust %.2f", st.outdoor, st.skyOpenness, st.windExposure,
                            st.gust);
        ImGui::TextDisabled("buffeting: facing %.2f, drive %.2f, level %.2f", st.facing, st.buffetingDrive, st.buffetingLevel);
        ImGui::TextDisabled("%u bird calls active, %u started; %u footsteps, %u landings, %u jumps played", st.activeBirdCalls,
                            st.birdCallsStarted, st.footstepsPlayed, st.landingsPlayed, st.jumpsPlayed);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Emitters")) {
        ImGui::Text("%zu bird emitters (%s)", m_sceneAudio.emitters().size(), st.emittersFromFile ? "from file" : "placed automatically");
        if (ImGui::Button("Place automatically")) m_sceneAudio.placeEmittersAutomatically();
        ImGui::SameLine();
        if (ImGui::Button("Save to file")) {
            const std::filesystem::path file = audioConfigFile("_emitters.txt");
            m_audioStatus = m_sceneAudio.saveEmitters(file) ? std::format("{} (emitters saved to {})", m_audioStatus, file.string())
                                                           : std::format("{} (could not write {})", m_audioStatus, file.string());
        }
        helpMarker("Emitters come from assets/audio_config/<scene>_emitters.txt when it exists (one per line: "
                   "'bird_roof|bird_tree|bird x y z [loudness]'), otherwise from the scene geometry: rooftops found by "
                   "downward rays and canopies of materials named like trees or foliage.");
        ImGui::TextDisabled("%s", audioConfigFile("_emitters.txt").string().c_str());
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Footstep surfaces")) {
        const char* surfaces[] = {"concrete", "wood", "gravel", "grass", "dirt", "tile"};
        int fallback = static_cast<int>(a.fallbackSurface);
        if (ImGui::Combo("Fallback surface", &fallback, surfaces, 6)) a.fallbackSurface = static_cast<audio::Surface>(fallback);
        helpMarker("Used for materials whose names do not identify a surface. Surfaces without recordings play the "
                   "nearest one that has them (tile -> concrete, grass -> dirt, ...).");
        ImGui::TextDisabled("samples: concrete %u, wood %u, gravel %u, grass %u, dirt %u, tile %u", st.footstepSamples[0],
                            st.footstepSamples[1], st.footstepSamples[2], st.footstepSamples[3], st.footstepSamples[4],
                            st.footstepSamples[5]);
        if (m_exploring) m_uiSurfaceMaterial = m_player.groundMaterial();
        if (m_uiSurfaceMaterial >= 0) {
            int surface = static_cast<int>(m_sceneAudio.surfaceForMaterial(m_uiSurfaceMaterial, a.fallbackSurface));
            if (ImGui::Combo(std::format("'{}'", m_sceneAudio.materialName(m_uiSurfaceMaterial)).c_str(), &surface, surfaces, 6))
                m_sceneAudio.setSurfaceOverride(m_uiSurfaceMaterial, static_cast<audio::Surface>(surface));
            helpMarker("Surface of the material under the player. Changing it adds an override.");
        } else {
            ImGui::TextDisabled("Walk in exploration mode to edit the surface under the player.");
        }
        if (!st.lastSurface.empty()) ImGui::TextDisabled("last step: %s", st.lastSurface.c_str());
        if (ImGui::Button("Save surface overrides")) m_sceneAudio.saveSurfaceOverrides(audioConfigFile("_surfaces.txt"));
        ImGui::TextDisabled("%s", audioConfigFile("_surfaces.txt").string().c_str());
        ImGui::TreePop();
    }

    // --- camera effects ----------------------------------------------------------------------------
    ImGui::SeparatorText("Camera effects");
    ImGui::Checkbox("Head bob", &c.headBob);
    helpMarker("Exploration mode: a small dip of the camera at each footstep (intensity above).");
}

} // namespace core
