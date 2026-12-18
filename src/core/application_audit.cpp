// Path tracing control audit (--pt-audit): for every developer control, render the path tracer in
// state A and in state B (same deterministic seed, accumulation restarted before each capture)
// and compare the images. A control that affects the path-traced output changes the image; one
// that does not leaves it bit-identical. Each control carries the expected behaviour:
//
//   changes      must change the path-traced image (lighting, path tracer, denoiser, views)
//   raster only  must not change it (and is disabled / labelled in the UI while path tracing)
//   post         acts after the path tracer (exposure, tone mapping): compared on the final
//                8-bit image instead of the HDR target
//
// Every result is logged as "PTAUDIT <group> | <control> | expected ... | measured ... | PASS|FAIL".
#include "core/application.h"

#include "core/log.h"
#include "scene/scene.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <stb_image.h> // implementation in texture_processing.cpp
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <cmath>

namespace core {

namespace {

constexpr int kAuditFrames = 8;          // reference accumulation frames before a capture
constexpr int kAuditReconstructFrames = 12;

} // namespace

void Application::buildAuditItems() {
    using S = gfx::RenderSettings;
    using E = AuditItem::Expect;
    auto& items = m_audit.items;
    const auto add = [&](const char* group, std::string name, E expect, std::function<void(S&)> a, std::function<void(S&)> b,
                         bool reconstruct = false, bool ldr = false) {
        items.push_back({group, std::move(name), expect, std::move(a), std::move(b), reconstruct, ldr});
    };
    const auto none = [](S&) {};
    const auto manualSun = [](S& s) {
        s.useSceneSunDirection = false;
        s.sunFromEnvironment = false;
        s.sunDirection = glm::normalize(glm::vec3(0.3f, 1.0f, 0.2f));
        s.sunColor = glm::vec3(1.0f, 0.95f, 0.85f);
        s.sunIntensity = 4.0f;
    };

    // --- lighting ---------------------------------------------------------------------------------
    add("lighting", "sun direction", E::Changes, manualSun, [=](S& s) {
        manualSun(s);
        s.sunDirection = glm::normalize(glm::vec3(-0.6f, 0.8f, 0.4f));
    });
    add("lighting", "sun colour", E::Changes, manualSun, [=](S& s) {
        manualSun(s);
        s.sunColor = glm::vec3(1.0f, 0.4f, 0.2f);
    });
    add("lighting", "sun intensity", E::Changes, manualSun, [=](S& s) {
        manualSun(s);
        s.sunIntensity = 8.0f;
    });
    add("lighting", "sun strength from the HDR", E::Changes, [](S& s) { s.sunFromEnvironment = true; },
        [](S& s) { s.sunFromEnvironment = false; });
    add("lighting", "sun angular radius", E::Changes, [](S& s) { s.sunAngularRadius = 0.27f; }, [](S& s) { s.sunAngularRadius = 3.0f; });
    add("lighting", "environment lighting", E::Changes, none, [](S& s) { s.environmentLighting = false; });
    add("lighting", "environment intensity", E::Changes, none, [](S& s) { s.environmentIntensity = 2.0f; });
    add("lighting", "hemisphere ambient (environment lighting off)", E::Changes, [](S& s) { s.environmentLighting = false; },
        [](S& s) {
            s.environmentLighting = false;
            s.ambientSky = glm::vec3(0.9f, 0.2f, 0.1f);
        });
    // Point light controls only matter where the scene has point lights.
    size_t pointLights = 0;
    for (const scene::Light& light : m_scene->lights) pointLights += light.type != scene::LightType::Directional ? 1 : 0;
    const E withLights = pointLights ? E::Changes : E::NotApplicable;
    add("lighting", "point light default lumens", withLights, none, [](S& s) { s.lampLumens = 20000.0f; });
    add("lighting", "point light cutoff", withLights, none, [](S& s) { s.lightCutoffLux = 50.0f; });
    add("lighting", "sky background", E::Changes, none, [](S& s) { s.showSky = false; });
    add("lighting", "background colour (sky off)", E::Changes, [](S& s) { s.showSky = false; }, [](S& s) {
        s.showSky = false;
        s.clearColor = glm::vec3(1.0f, 0.0f, 0.5f);
    });
    add("lighting", "exposure", E::Post, none, [](S& s) { s.exposureEv = 2.0f; }, false, true);
    add("lighting", "tone mapper", E::Post, none, [](S& s) { s.tonemapper = gfx::Tonemapper::Reinhard; }, false, true);

    // --- path tracer --------------------------------------------------------------------------------
    add("path tracer", "samples per frame", E::Changes, none, [](S& s) { s.pathTracer.samplesPerFrame = 4; });
    add("path tracer", "max bounces", E::Changes, none, [](S& s) { s.pathTracer.maxBounces = 1; });
    add("path tracer", "sun next-event estimation", E::Changes, none, [](S& s) { s.pathTracer.sunNee = false; });
    // With the real sun (0.27 degrees) BSDF rays almost never hit the disc and the MIS weight of
    // the sun samples rounds to 1: measured with a large sun, where both strategies matter.
    add("path tracer", "sun MIS (5 degree sun)", E::Changes, [](S& s) { s.sunAngularRadius = 5.0f; }, [](S& s) {
        s.sunAngularRadius = 5.0f;
        s.pathTracer.sunMis = false;
    });
    add("path tracer", "Russian roulette", E::Changes, none, [](S& s) { s.pathTracer.russianRoulette = false; });
    add("path tracer", "radiance clamp", E::Changes, none, [](S& s) { s.pathTracer.radianceClamp = 0.5f; });
    add("path tracer", "seed", E::Changes, none, [](S& s) { s.pathTracer.seed = 1234; });
    add("path tracer", "light sampling", withLights, none, [](S& s) { s.pathTracer.lightSampling = gfx::LightSampling::Uniform; });
    add("path tracer", "environment NEE", E::Changes, none, [](S& s) { s.pathTracer.environmentNee = true; });
    add("path tracer", "emissive NEE", E::Changes, none, [](S& s) { s.pathTracer.emissiveNee = false; });
    add("path tracer", "Russian roulette start bounce", E::Changes, none, [](S& s) { s.pathTracer.rouletteStartBounce = 1; });
    add("path tracer", "vertex colours", E::Changes, none, [](S& s) { s.useVertexColors = false; });

    // --- denoiser (reconstruction) ---------------------------------------------------------------------
    add("denoiser", "reconstruction vs reference", E::Changes, none, [](S& s) {
        s.pathTracer.denoiser.spatial = true;
        s.pathTracer.denoiser.temporal = true;
    });
    add("denoiser", "spatial filter", E::Changes, none, [](S& s) { s.pathTracer.denoiser.spatial = false; }, true);
    add("denoiser", "quality", E::Changes, none, [](S& s) { gfx::applyDenoiserQuality(s.pathTracer.denoiser, gfx::DenoiserQuality::Low); }, true);
    add("denoiser", "colour edge stopping", E::Changes, none, [](S& s) { s.pathTracer.denoiser.phiColor = 40.0f; }, true);
    add("denoiser", "TAA", E::Changes, none, [](S& s) { s.pathTracer.denoiser.taa = false; }, true);
    add("denoiser", "jitter", E::Changes, none, [](S& s) { s.pathTracer.denoiser.jitter = false; }, true);
    add("denoiser", "split-screen comparison", E::Changes, none, [](S& s) { s.pathTracer.denoiser.compare = true; }, true);
    add("denoiser", "separate specular signal", E::Changes, none, [](S& s) { s.pathTracer.denoiser.specularSignal = true; }, true);
    add("denoiser", "Halton jitter", E::Changes, none, [](S& s) { s.pathTracer.denoiser.haltonJitter = true; }, true);
    // DLSS Ray Reconstruction (the base state uses the custom backend so the items above test it).
    const bool rrAvailable = m_renderer->pathTracer().rayReconstructionAvailable();
    const auto useRr = [](S& s) { s.pathTracer.denoiser.backend = gfx::DenoiserBackend::DlssRayReconstruction; };
    add("denoiser", "backend: DLSS Ray Reconstruction", rrAvailable ? E::Changes : E::NotApplicable, none, useRr, true);
    items.back().noiseTolerant = true;
    add("denoiser", "DLSS-RR preset", rrAvailable ? E::Changes : E::NotApplicable,
        [useRr](S& s) { useRr(s); s.pathTracer.denoiser.rrPreset = 4; },
        [useRr](S& s) { useRr(s); s.pathTracer.denoiser.rrPreset = 6; }, true);
    items.back().noiseTolerant = true;
    // Custom-denoiser settings must not change the DLSS-RR image beyond its run-to-run noise.
    add("denoiser", "custom settings under DLSS-RR", rrAvailable ? E::RasterOnly : E::NotApplicable, useRr,
        [useRr](S& s) { useRr(s); s.pathTracer.denoiser.phiColor = 40.0f; s.pathTracer.denoiser.taa = false; }, true);
    items.back().noiseTolerant = true;

    // --- raster-only controls: must not touch the path-traced image ---------------------------------
    add("raster only", "FXAA", E::RasterOnly, [](S& s) { s.fxaa = true; }, [](S& s) { s.fxaa = false; }, false, true);
    add("raster only", "wireframe", E::RasterOnly, none, [](S& s) { s.wireframe = true; });
    add("raster only", "frustum culling", E::RasterOnly, none, [](S& s) { s.frustumCulling = false; });
    add("raster only", "shading model (legacy)", E::RasterOnly, none, [](S& s) { s.shadingModel = gfx::ShadingModel::Legacy; });
    add("raster only", "shadow maps", E::RasterOnly, none, [](S& s) { s.shadows.enabled = !s.shadows.enabled; });
    add("raster only", "shadow technique", E::RasterOnly, none, [](S& s) { s.shadows.technique = gfx::ShadowTechnique::RayTraced; });
    add("raster only", "parallax occlusion mapping", E::RasterOnly, none, [](S& s) { s.parallax.enabled = !s.parallax.enabled; });

    // --- debug views ----------------------------------------------------------------------------------
    for (uint32_t i = 1; i < static_cast<uint32_t>(gfx::DebugView::Count); ++i) {
        const auto view = static_cast<gfx::DebugView>(i);
        const bool supported = gfx::debugViewSupported(view, true);
        // The reconstruction views need the denoiser path.
        const bool reconstruct = view == gfx::DebugView::DenoiseRaw || view == gfx::DebugView::DenoiseTemporal ||
                                 view == gfx::DebugView::DenoiseVariance || view == gfx::DebugView::DenoiseHistory ||
                                 view == gfx::DebugView::MotionVectors;
        add("debug view", std::string("view: ") + gfx::debugViewName(view), supported ? E::Changes : E::RasterOnly, none,
            [view](S& s) { s.debugView = view; }, reconstruct);
    }
    // Motion vectors are zero for a still camera: give the B side a moved camera.
    for (AuditItem& item : items)
        if (item.name == std::string("view: motion vectors")) item.moveCamera = true;

    // --- materials (material inspector) ---------------------------------------------------------------
    m_audit.materialItem = static_cast<int>(items.size());
    add("material", "roughness factor (material inspector)", E::Changes, none, none);
    add("material", "base colour factor (material inspector)", E::Changes, none, none);
}

void Application::ptAuditStep(int frame) {
    (void)frame;
    PtAudit& a = m_audit;
    if (!a.started) {
        a.started = true;
        if (!m_renderer->rayTracingAvailable()) {
            LOG_ERROR("audit", "PTAUDIT needs hardware ray tracing");
            a.done = true;
            m_window.requestClose();
            return;
        }
        a.base = m_settings;
        a.base.renderMode = gfx::RenderMode::PathTraced;
        a.base.debugView = gfx::DebugView::Lit;
        a.base.pathTracer.denoiser.spatial = false; // reference accumulation: deterministic, comparable
        a.base.pathTracer.denoiser.temporal = false;
        a.base.pathTracer.denoiser.backend = gfx::DenoiserBackend::Custom; // DLSS-RR has its own items
        a.base.pathTracer.deterministic = true;
        a.baseCamera = m_camera;
        // Overlays draw changing text (frame times) into the final image: off for the comparisons.
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Off;
        m_sceneDebugDraw = false;
        m_devUi.setVisible(false);
        buildAuditItems();
        // The material items edit the material at the centre of the view (or material 0).
        a.material = 0;
        explore::RayHit hit;
        if (m_collision.raycast(m_camera.position, m_camera.forward(), 1000.0f, hit) && hit.material >= 0) a.material = hit.material;
        LOG_INFO("audit", "PTAUDIT material items edit '{}'", m_scene->materials[static_cast<size_t>(a.material)].name);
        LOG_INFO("audit", "PTAUDIT {} controls, path traced at {}x{}", a.items.size(), m_renderer->extent().width,
                 m_renderer->extent().height);
    }
    if (a.done) return;
    if (a.item >= a.items.size()) {
        LOG_INFO("audit", "PTAUDIT SUMMARY: {} controls, {} as expected, {} not", a.items.size(), a.items.size() - a.failures,
                 a.failures);
        a.done = true;
        m_window.requestClose();
        return;
    }
    AuditItem& item = a.items[a.item];
    const bool materialItem = static_cast<int>(a.item) >= a.materialItem;

    // Waiting for a capture?
    if (a.capturing) {
        if (item.ldr ? m_renderer->screenshotPending() : (m_renderer->hdrReadbackPending() || m_renderer->hdrReadbackFrame() == a.readbackBefore))
            return;
        a.capturing = false;
        if (item.ldr) {
            int w = 0, h = 0, n = 0;
            stbi_uc* pixels = stbi_load(a.screenshotPath.string().c_str(), &w, &h, &n, 3);
            std::vector<uint8_t>& target = a.side == 0 ? a.ldrA : a.ldrB;
            target.assign(pixels, pixels + (pixels ? static_cast<size_t>(w) * h * 3 : 0));
            if (pixels) stbi_image_free(pixels);
        } else {
            (a.side == 0 ? a.hdrA : a.hdrB) = m_renderer->hdrReadback();
        }
        if (a.side == 0) {
            a.side = 1;
            a.frames = 0;
            return;
        }
        // Compare.
        bool changed = false;
        std::string measured;
        if (item.ldr) {
            double diff = 0.0;
            const size_t n = std::min(a.ldrA.size(), a.ldrB.size());
            for (size_t i = 0; i < n; ++i) diff += std::abs(static_cast<int>(a.ldrA[i]) - static_cast<int>(a.ldrB[i]));
            diff = n ? diff / static_cast<double>(n) : 0.0;
            changed = diff > 0.0;
            measured = changed ? std::format("final image changed (mean |diff| {:.2f} / 255)", diff) : "final image identical";
        } else {
            dbg::ImageMetrics m;
            const bool ok = dbg::compareImages(a.hdrB, a.hdrA, m);
            double maxDiff = 0.0;
            for (size_t i = 0; ok && i < a.hdrA.rgb.size(); ++i) maxDiff = std::max(maxDiff, static_cast<double>(std::abs(a.hdrA.rgb[i] - a.hdrB.rgb[i])));
            changed = ok && maxDiff > 0.0;
            // DLSS-RR is not bit-identical between two restarts (measured ~56 dB apart): its
            // items count a change only below 50 dB, and "no effect" as at least 50 dB.
            if (ok && item.noiseTolerant) changed = m.psnr < 50.0;
            measured = !ok ? "comparison failed"
                       : maxDiff > 0.0 ? std::format("path-traced image changed (relMSE {:.3g}, PSNR {:.1f} dB){}", m.relMse, m.psnr,
                                                     item.noiseTolerant ? (changed ? " - beyond the DLSS-RR run-to-run noise (50 dB)"
                                                                                   : " - within the DLSS-RR run-to-run noise (>= 50 dB)")
                                                                        : "")
                                       : "path-traced image bit-identical";
        }
        const bool expectChange = item.expect == AuditItem::Expect::Changes || item.expect == AuditItem::Expect::Post;
        const bool pass = expectChange ? changed : !changed;
        const char* expected = item.expect == AuditItem::Expect::Changes       ? "changes the path-traced image"
                               : item.expect == AuditItem::Expect::Post        ? "changes the final image (post process)"
                               : item.expect == AuditItem::Expect::NotApplicable ? "no effect: nothing in this scene it applies to (no point lights)"
                                                                                 : "no effect while path tracing (raster only, disabled in the UI)";
        if (!pass) ++a.failures;
        if (pass)
            LOG_INFO("audit", "PTAUDIT {} | {} | expected: {} | measured: {} | PASS", item.group, item.name, expected, measured);
        else
            LOG_ERROR("audit", "PTAUDIT {} | {} | expected: {} | measured: {} | FAIL", item.group, item.name, expected, measured);
        // Restore.
        if (materialItem && a.materialSaved) {
            m_renderer->updateMaterial(static_cast<uint32_t>(a.material), a.savedMaterial);
            m_scene->materials[static_cast<size_t>(a.material)] = a.savedMaterial;
            a.materialSaved = false;
        }
        m_camera = a.baseCamera;
        ++a.item;
        a.side = 0;
        a.frames = 0;
        return;
    }

    if (a.frames == 0) {
        // Apply this side's state, restart accumulation.
        gfx::RenderSettings s = a.base;
        if (item.reconstruct) {
            s.pathTracer.denoiser.spatial = true;
            s.pathTracer.denoiser.temporal = true;
        }
        (a.side == 0 ? item.a : item.b)(s);
        m_settings = s;
        m_camera = a.baseCamera;
        if (item.moveCamera && a.side == 1) a.cameraMove = true;
        if (materialItem) {
            if (!a.materialSaved) {
                a.savedMaterial = m_scene->materials[static_cast<size_t>(a.material)];
                a.materialSaved = true;
            }
            scene::Material m = a.savedMaterial;
            if (a.side == 1) {
                if (static_cast<int>(a.item) == a.materialItem) m.roughnessFactor = m.roughnessFactor > 0.5f ? 0.05f : 1.0f;
                else m.baseColorFactor = glm::vec4(1.0f, 0.1f, 0.1f, m.baseColorFactor.a);
            }
            m_scene->materials[static_cast<size_t>(a.material)] = m;
            m_renderer->updateMaterial(static_cast<uint32_t>(a.material), m);
        }
        m_renderer->resetPathTracer("audit");
    }
    // Motion vectors: move the camera a little every frame on the B side.
    if (a.cameraMove && a.side == 1) m_camera.yaw += 0.01f;
    ++a.frames;
    if (a.frames >= (item.reconstruct ? kAuditReconstructFrames : kAuditFrames)) {
        a.capturing = true;
        a.cameraMove = false;
        if (item.ldr) {
            a.screenshotPath = m_options.executableDirectory / "screenshots" / std::format("audit_{}.png", a.side);
            m_renderer->requestScreenshot(a.screenshotPath);
        } else {
            a.readbackBefore = m_renderer->hdrReadbackFrame();
            m_renderer->requestHdrReadback();
        }
    }
}

} // namespace core

// =============================================================================================
// Glass test (--glass-test, assets/test_scenes/glass_test): measured transmission
// =============================================================================================
namespace core {

void Application::glassTestStep(int frame) {
    constexpr int kSamples = 384;
    if (frame == 1) {
        m_settings.renderMode = gfx::RenderMode::PathTraced;
        m_settings.pathTracer.denoiser.spatial = false; // reference accumulation
        m_settings.pathTracer.denoiser.temporal = false;
        m_settings.debugView = gfx::DebugView::Lit;
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Off;
    }
    // Two renders: the scene with the panes, then glass_test_reference.gltf (no vertical panes)
    // with the same camera; the transmission is the ratio of the same pixels.
    if (m_glassPhase == 0 && frame == kSamples) {
        m_glassReadbackBefore = m_renderer->hdrReadbackFrame();
        m_renderer->requestHdrReadback();
        m_glassPhase = 1;
    }
    if (m_glassPhase == 1 && !m_renderer->hdrReadbackPending() && m_renderer->hdrReadbackFrame() != m_glassReadbackBefore) {
        m_glassWith = m_renderer->hdrReadback();
        const camera::FreeCamera keep = m_camera;
        const std::filesystem::path reference = m_scenePath.parent_path() / "glass_test_reference.gltf";
        if (!switchScene(reference)) {
            LOG_ERROR("glass", "GLASS: cannot load '{}'", reference.string());
            m_glassFailures = 1;
            m_glassDone = true;
            m_window.requestClose();
            return;
        }
        m_camera = keep;
        m_glassStart = frame;
        m_glassPhase = 2;
    }
    if (m_glassPhase == 2 && frame == m_glassStart + kSamples) {
        m_glassReadbackBefore = m_renderer->hdrReadbackFrame();
        m_renderer->requestHdrReadback();
        m_glassPhase = 3;
    }
    if (m_glassPhase != 3 || m_glassDone || m_renderer->hdrReadbackPending() || m_renderer->hdrReadbackFrame() == m_glassReadbackBefore) return;
    m_glassDone = true;
    const dbg::HdrImage& reference = m_renderer->hdrReadback();
    const dbg::HdrImage& img = m_glassWith;
    const int W = static_cast<int>(img.width), H = static_cast<int>(img.height);
    const float aspect = static_cast<float>(W) / static_cast<float>(std::max(H, 1));
    const glm::mat4 viewProj = m_camera.projection(aspect) * m_camera.view();
    // Mean colour of a w x h pixel box around the projection of a world point.
    const auto regionOf = [&](const dbg::HdrImage& image, glm::vec3 p, int w, int h, std::vector<float>* columns) {
        const glm::vec4 clip = viewProj * glm::vec4(p, 1.0f);
        const int cx = static_cast<int>((clip.x / clip.w * 0.5f + 0.5f) * static_cast<float>(W));
        const int cy = static_cast<int>((clip.y / clip.w * 0.5f + 0.5f) * static_cast<float>(H));
        glm::dvec3 sum(0.0);
        int n = 0;
        for (int x = cx - w / 2; x < cx + w / 2; ++x) {
            double column = 0.0;
            for (int y = cy - h / 2; y < cy + h / 2; ++y) {
                if (x < 0 || y < 0 || x >= W || y >= H) continue;
                const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3;
                const glm::dvec3 c(image.rgb[i], image.rgb[i + 1], image.rgb[i + 2]);
                sum += c;
                column += 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
                ++n;
            }
            if (columns) columns->push_back(static_cast<float>(column / std::max(h, 1)));
        }
        return n ? glm::vec3(sum / static_cast<double>(n)) : glm::vec3(0.0f);
    };
    const auto region = [&](glm::vec3 p, int w, int h, std::vector<float>* columns = nullptr) { return regionOf(img, p, w, h, columns); };
    const auto refRegion = [&](glm::vec3 p, int w, int h, std::vector<float>* columns = nullptr) { return regionOf(reference, p, w, h, columns); };
    const auto lum = [](glm::vec3 c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; };
    const auto contrast = [](const std::vector<float>& v) {
        if (v.empty()) return 0.0f;
        const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
        return (*hi - *lo) / std::max(*hi + *lo, 1e-6f);
    };
    const int rw = std::max(W / 16, 8), rh = std::max(H / 30, 4);
    int failures = 0;
    const auto check = [&](const char* name, bool pass, const std::string& detail) {
        failures += pass ? 0 : 1;
        if (pass) LOG_INFO("glass", "GLASS CHECK {}: PASS {}", name, detail);
        else LOG_ERROR("glass", "GLASS CHECK {}: FAIL {}", name, detail);
    };
    // Clear pane: luminance through it vs the same backdrop above it.
    std::vector<float> clearColumns, frostedColumns;
    const glm::vec3 clear = region({-2.2f, 1.7f, -2.0f}, rw, rh, &clearColumns), clearRef = refRegion({-2.2f, 1.7f, -2.0f}, rw, rh);
    const float clearRatio = lum(clear) / std::max(lum(clearRef), 1e-6f);
    check("clear thin glass transmits (1 - F)^2 ~ 0.92 (+ its reflection)", clearRatio > 0.88f && clearRatio < 1.0f,
          std::format("through glass / without = {:.3f} (luminance {:.4f} / {:.4f})", clearRatio, lum(clear), lum(clearRef)));
    // Frosted: the stripes behind blur away.
    region({0.0f, 1.7f, -2.0f}, rw, rh, &frostedColumns);
    std::vector<float> refColumns;
    refRegion({0.0f, 1.7f, -2.0f}, rw, rh, &refColumns);
    check("frosted glass blurs what is behind", contrast(frostedColumns) < 0.5f * contrast(clearColumns),
          std::format("stripe contrast {:.3f} behind frosted glass, {:.3f} behind clear glass, {:.3f} without glass",
                      contrast(frostedColumns), contrast(clearColumns), contrast(refColumns)));
    // Tinted volume: per-channel Beer-Lambert (attenuation colour at 0.1 m through a 0.1 m slab).
    const glm::vec3 tinted = region({2.2f, 1.7f, -2.0f}, rw, rh), tintedRef = refRegion({2.2f, 1.7f, -2.0f}, rw, rh);
    const glm::vec3 t = tinted / glm::max(tintedRef, glm::vec3(1e-6f));
    const glm::vec3 expected = glm::vec3(0.25f, 0.6f, 0.95f) * 0.92f;
    check("tinted volume absorbs per channel (Beer-Lambert)",
          std::abs(t.r - expected.r) < 0.08f && std::abs(t.g - expected.g) < 0.12f && std::abs(t.b - expected.b) < 0.15f && t.r < t.g && t.g < t.b,
          std::format("transmittance r {:.3f} g {:.3f} b {:.3f} (expected about {:.2f} {:.2f} {:.2f})", t.r, t.g, t.b, expected.r,
                      expected.g, expected.b));
    // Sun through a horizontal pane: its shadow keeps most of the light, an opaque slab's does not.
    const float sun = lum(region({-0.7f, 0.0f, 1.12f}, rw / 2, rh));
    const float underGlass = lum(region({1.08f, 0.0f, 1.12f}, rw / 2, rh));
    const float underOpaque = lum(region({-2.52f, 0.0f, 1.12f}, rw / 2, rh));
    check("sunlight through glass (shadow rays filtered)", underGlass / sun > 0.75f && underGlass / sun < 0.98f && underOpaque / sun < underGlass / sun - 0.3f,
          std::format("ground under the glass pane {:.3f}, under the opaque slab {:.3f} of full sun", underGlass / sun, underOpaque / sun));
    LOG_INFO("glass", "GLASS SUMMARY: {} checks failed", failures);
    m_glassFailures = failures;
    m_window.requestClose();
}


// --history-test (hybrid stage 1): the raster G-buffer's temporal history must reset - motion
// vectors zeroed for that frame, the reason logged - exactly on the events that break it, and
// never otherwise. The camera pans throughout, so every frame has real motion. Events:
// a path-traced frame, a camera cut, a window resize, a scene reload, and a Raster <-> Hybrid
// switch (both rasterize: must NOT reset).
void Application::historyTestStep(int frame) {
    const auto observe = [&] {
        const uint32_t resets = m_renderer->historyResets();
        const uint64_t motion = m_renderer->motionResets();
        // State left by the previous frame (rendered after the last call).
        if (resets != m_historyResetCount) m_historyResets.emplace_back(frame - 1, m_renderer->lastHistoryReset());
        if (motion != m_historyMotionResets && resets == m_historyResetCount)
            m_historyResets.emplace_back(frame - 1, "(motion zeroed without a logged reset)");
        m_historyResetCount = resets;
        m_historyMotionResets = motion;
    };
    if (frame == 1) {
        m_settings.renderMode = gfx::RenderMode::Hybrid;
        m_options.cameraPanPerFrame = 0.002f;
        m_historyResetCount = m_renderer->historyResets();
        m_historyMotionResets = m_renderer->motionResets();
        return;
    }
    observe();
    switch (frame) {
    case 40: m_settings.renderMode = gfx::RenderMode::PathTraced; break;
    case 41:
        m_settings.renderMode = gfx::RenderMode::Hybrid;
        m_historyEvents.push_back({41, "raster frames not consecutive"});
        break;
    case 80:
        m_camera.position += glm::vec3(30.0f, 0.0f, 0.0f);
        m_historyEvents.push_back({80, "camera cut"});
        break;
    case 120:
        m_window.setSize(1280, 720);
        m_historyEvents.push_back({120, "resolution changed"});
        break;
    case 200: {
        const camera::FreeCamera keep = m_camera;
        if (!switchScene(m_scenePath)) ++m_historyFailures;
        m_camera = keep;
        m_historyEvents.push_back({200, "scene changed"});
        break;
    }
    case 260: m_settings.renderMode = gfx::RenderMode::Raster; m_historyEvents.push_back({260, ""}); break;
    case 280: m_settings.renderMode = gfx::RenderMode::Hybrid; m_historyEvents.push_back({280, ""}); break;
    default: break;
    }
    if (frame != 320) return;
    // Every expected reset must appear within a few frames of its event (a resize takes effect when
    // the swapchain is recreated, a scene reload may take a frame); every observed reset must
    // belong to an event (start-up resets before frame 2 excepted).
    std::vector<bool> used(m_historyResets.size(), false);
    for (const HistoryEvent& e : m_historyEvents) {
        bool found = false;
        for (size_t i = 0; i < m_historyResets.size(); ++i) {
            const auto& [f, reason] = m_historyResets[i];
            if (f >= e.frame && f <= e.frame + 8 && reason == e.expect) {
                found = true;
                used[i] = true;
            }
        }
        const bool ok = e.expect.empty() ? true : found;
        LOG_INFO("history", "HISTORY TEST: event at frame {} expects {}: {}", e.frame,
                 e.expect.empty() ? std::string("no reset") : "'" + e.expect + "'", ok ? "ok" : "MISSING");
        if (!ok) ++m_historyFailures;
    }
    for (size_t i = 0; i < m_historyResets.size(); ++i) {
        if (used[i] || m_historyResets[i].first < 2) continue;
        LOG_INFO("history", "HISTORY TEST: unexpected reset at frame {}: '{}'", m_historyResets[i].first, m_historyResets[i].second);
        ++m_historyFailures;
    }
    LOG_INFO("history", "HISTORY TEST: {} ({} resets observed, {} motion-zeroed frames)",
             m_historyFailures == 0 ? "PASS" : "FAIL", m_historyResets.size(), m_renderer->motionResets());
    m_window.requestClose();
}

} // namespace core
