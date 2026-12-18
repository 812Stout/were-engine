// Reproducible image-quality benchmark (--quality-path): one scripted camera path per scene,
// relative to the scene's start view, so the same file works whatever the scene's units.
//
//   --quality-reference   for every checkpoint frame c and c + 1: put the camera at that frame's
//                         pose, accumulate --quality-ref-spp samples per pixel with the unbiased
//                         reference accumulation, save ref_<frame>.pfm (+ a PNG) in --quality-dir
//   (evaluation)          run the path in real time with the configured renderer settings; at
//                         every checkpoint compare against the references (PSNR, SSIM, relMSE,
//                         mean ratio, detail = gradient energy ratio, temporal error of the pair
//                         c, c + 1), over the 'still' range measure frame-to-frame change
//                         (flicker), and average the GPU pass timings of the frames that were
//                         not read back. Results: QBENCH log lines + <dir>/results.csv.
//
// Path file (text, '#' comments):
//   key <frame> <forward> <right> <up> <yaw degrees> <pitch degrees>   (metres; linear in between)
//   check <frame> <label>
//   still <first frame> <last frame>
//   end <frame>
#include "core/application.h"

#include "core/log.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace core {

bool Application::loadQualityPath(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        LOG_ERROR("quality", "QBENCH: cannot open path file '{}'", path.string());
        return false;
    }
    QualityBench& q = m_quality;
    std::string line;
    while (std::getline(in, line)) {
        if (const size_t hash = line.find('#'); hash != std::string::npos) line.resize(hash);
        std::istringstream s(line);
        std::string kind;
        if (!(s >> kind)) continue;
        if (kind == "key") {
            QualityKey k;
            s >> k.frame >> k.offset.x >> k.offset.y >> k.offset.z >> k.yawDeg >> k.pitchDeg;
            q.keys.push_back(k);
        } else if (kind == "check") {
            QualityCheck c;
            s >> c.frame >> c.label;
            q.checks.push_back(c);
        } else if (kind == "still") {
            s >> q.stillFrom >> q.stillTo;
        } else if (kind == "end") {
            s >> q.length;
        }
    }
    std::sort(q.keys.begin(), q.keys.end(), [](const QualityKey& a, const QualityKey& b) { return a.frame < b.frame; });
    if (q.keys.empty() || q.length <= 0) {
        LOG_ERROR("quality", "QBENCH: '{}' needs at least one key and an end frame", path.string());
        return false;
    }
    LOG_INFO("quality", "QBENCH path '{}': {} keys, {} checkpoints, still {}..{}, {} frames", path.filename().string(),
             q.keys.size(), q.checks.size(), q.stillFrom, q.stillTo, q.length);
    return true;
}

void Application::qualityBenchApplyPose(int frame) {
    const QualityBench& q = m_quality;
    QualityKey pose = q.keys.front();
    if (frame >= q.keys.back().frame) {
        pose = q.keys.back();
    } else if (frame > q.keys.front().frame) {
        for (size_t i = 0; i + 1 < q.keys.size(); ++i) {
            const QualityKey& a = q.keys[i];
            const QualityKey& b = q.keys[i + 1];
            if (frame < a.frame || frame > b.frame) continue;
            const float t = b.frame > a.frame ? static_cast<float>(frame - a.frame) / static_cast<float>(b.frame - a.frame) : 1.0f;
            pose.offset = glm::mix(a.offset, b.offset, t);
            pose.yawDeg = a.yawDeg + (b.yawDeg - a.yawDeg) * t;
            pose.pitchDeg = a.pitchDeg + (b.pitchDeg - a.pitchDeg) * t;
            break;
        }
    }
    // Offsets along the start view's heading (horizontal), in metres scaled to scene units.
    const glm::vec3 forward = q.startForward;
    const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
    const float scale = m_worldScale > 0.0f ? m_worldScale : 1.0f;
    m_camera.position = q.startPosition + scale * (pose.offset.x * forward + pose.offset.y * right + pose.offset.z * glm::vec3(0, 1, 0));
    m_camera.yaw = q.startYaw + glm::radians(pose.yawDeg);
    m_camera.pitch = q.startPitch + glm::radians(pose.pitchDeg);
}

void Application::qualityBenchStep(int frame) {
    QualityBench& q = m_quality;
    if (q.done) return;
    if (!q.started) {
        q.started = true;
        if (!loadQualityPath(m_options.qualityPath) || m_options.qualityDir.empty()) {
            if (m_options.qualityDir.empty()) LOG_ERROR("quality", "QBENCH needs --quality-dir");
            q.done = true;
            m_window.requestClose();
            return;
        }
        q.startPosition = m_camera.position;
        q.startYaw = m_camera.yaw;
        q.startPitch = m_camera.pitch;
        const glm::vec3 f = m_camera.forward();
        q.startForward = glm::length(glm::vec2(f.x, f.z)) > 1e-4f ? glm::normalize(glm::vec3(f.x, 0.0f, f.z)) : glm::vec3(0, 0, -1);
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Off;
        m_settings.renderMode = gfx::RenderMode::PathTraced;
        m_settings.debugView = gfx::DebugView::Lit;
        std::error_code ec;
        std::filesystem::create_directories(m_options.qualityDir, ec);
        if (m_options.qualityReference) {
            for (const QualityCheck& c : q.checks) {
                q.refFrames.push_back(c.frame);
                q.refFrames.push_back(c.frame + 1);
            }
            std::sort(q.refFrames.begin(), q.refFrames.end());
            q.refFrames.erase(std::unique(q.refFrames.begin(), q.refFrames.end()), q.refFrames.end());
            LOG_INFO("quality", "QBENCH rendering {} references at {} spp into '{}'", q.refFrames.size(),
                     m_options.qualityReferenceSpp, m_options.qualityDir.string());
        }
    }
    const auto checkAt = [&](int f) -> const QualityCheck* {
        for (const QualityCheck& c : q.checks)
            if (c.frame == f) return &c;
        return nullptr;
    };

    if (m_options.qualityReference) {
        if (q.refIndex >= q.refFrames.size()) {
            q.done = true;
            LOG_INFO("quality", "QBENCH references done");
            m_window.requestClose();
            return;
        }
        const int poseFrame = q.refFrames[q.refIndex];
        qualityBenchApplyPose(poseFrame);
        gfx::PathTracerSettings& pt = m_settings.pathTracer;
        pt.denoiser.spatial = false;
        pt.denoiser.temporal = false;
        pt.samplesPerFrame = 16;
        pt.maxSamples = static_cast<uint32_t>(m_options.qualityReferenceSpp);
        if (!q.refRequested && frame > q.refPhaseStart + 2 &&
            m_renderer->pathTracer().accumulatedSamples() >= static_cast<uint32_t>(m_options.qualityReferenceSpp)) {
            q.readbackBefore = m_renderer->hdrReadbackFrame();
            m_renderer->requestHdrReadback();
            if (const QualityCheck* c = checkAt(poseFrame))
                m_renderer->requestScreenshot(m_options.qualityDir / ("ref_" + c->label + ".png"));
            q.refRequested = true;
            q.pendingFrame = frame;
        }
        return;
    }

    // --- evaluation ------------------------------------------------------------------------------
    if (frame >= q.length) {
        qualityBenchFinish();
        return;
    }
    qualityBenchApplyPose(frame);
    const bool still = q.stillFrom >= 0 && frame >= q.stillFrom && frame <= q.stillTo;
    const bool capture = checkAt(frame) || checkAt(frame - 1) || still;
    if (capture) {
        q.readbackBefore = m_renderer->hdrReadbackFrame();
        m_renderer->requestHdrReadback();
        q.pendingFrame = frame;
        if (const QualityCheck* c = checkAt(frame); c && m_options.qualityCaptureFrom < 0)
            m_renderer->requestScreenshot(m_options.qualityDir / (m_options.qualityLabel + "_" + c->label + ".png"));
    }
    // Moving-camera capture: every frame of the range as JPEG (a capture run; its timings include the copies).
    if (m_options.qualityCaptureFrom >= 0 && frame >= m_options.qualityCaptureFrom && frame <= m_options.qualityCaptureTo)
        m_renderer->requestScreenshot(m_options.qualityDir / std::format("{}_f{:03}.jpg", m_options.qualityLabel, frame));
}

void Application::qualityBenchAfterFrame(int frame) {
    QualityBench& q = m_quality;
    if (q.done || !q.started) return;
    const float exposure = std::exp2(m_settings.exposureEv);

    if (m_options.qualityReference) {
        if (q.pendingFrame != frame || m_renderer->hdrReadbackFrame() == q.readbackBefore) return;
        q.pendingFrame = -1;
        const int poseFrame = q.refFrames[q.refIndex];
        const std::filesystem::path file = m_options.qualityDir / std::format("ref_{}.pfm", poseFrame);
        if (!dbg::writePfm(file, m_renderer->hdrReadback()))
            LOG_ERROR("quality", "QBENCH cannot write '{}'", file.string());
        else
            LOG_INFO("quality", "QBENCH reference {}/{}: frame {} ({} spp) -> {}", q.refIndex + 1, q.refFrames.size(), poseFrame,
                     m_renderer->pathTracer().accumulatedSamples(), file.filename().string());
        ++q.refIndex;
        q.refRequested = false;
        q.refPhaseStart = frame + 1;
        return;
    }

    const bool captured = q.pendingFrame == frame && m_renderer->hdrReadbackFrame() != q.readbackBefore;
    // GPU timing of frames that were not read back (a readback waits for the GPU).
    if (!captured && q.pendingFrame != frame && frame >= 30) {
        const prof::GpuProfiler& gpu = m_renderer->gpuProfiler();
        if (!gpu.results().empty()) {
            q.gpuMs += gpu.frameMs();
            ++q.gpuFrames;
            for (const prof::GpuScopeResult& result : gpu.results()) {
                auto& pass = q.passes[result.name];
                pass.first += result.ms;
                ++pass.second;
            }
        }
    }
    if (!captured) return;
    q.pendingFrame = -1;
    dbg::HdrImage image = m_renderer->hdrReadback();
    dbg::scaleImage(image, exposure);

    if (q.stillFrom >= 0 && frame >= q.stillFrom && frame <= q.stillTo) {
        if (q.stillPrevious.valid()) {
            const double change = dbg::meanAbsoluteChange(image, q.stillPrevious);
            q.stillSum += change;
            q.stillMax = std::max(q.stillMax, change);
            ++q.stillCount;
        }
        q.stillPrevious = image;
    }
    for (const QualityCheck& c : q.checks) {
        if (frame == c.frame) q.outputs[c.frame] = image;
        if (frame != c.frame + 1) continue;
        dbg::HdrImage ref0, ref1;
        const bool haveRefs = dbg::readPfm(m_options.qualityDir / std::format("ref_{}.pfm", c.frame), ref0) &&
                              dbg::readPfm(m_options.qualityDir / std::format("ref_{}.pfm", c.frame + 1), ref1);
        if (!haveRefs) {
            LOG_ERROR("quality", "QBENCH missing references for checkpoint '{}' (run with --quality-reference first)", c.label);
            continue;
        }
        dbg::scaleImage(ref0, exposure);
        dbg::scaleImage(ref1, exposure);
        const dbg::HdrImage& out0 = q.outputs[c.frame];
        dbg::ImageMetrics m;
        if (!dbg::compareImages(out0, ref0, m)) continue;
        const double grad = dbg::edgeDetailRatio(out0, ref0);
        if (m_options.qualitySaveHdr)
            dbg::writePfm(m_options.qualityDir / std::format("{}_{}.pfm", m_options.qualityLabel, c.frame), out0);
        const double temporal = dbg::temporalError(out0, image, ref0, ref1);
        const double refChange = dbg::meanAbsoluteChange(ref1, ref0);
        q.psnrSum += m.psnr;
        q.ssimSum += m.ssim;
        q.temporalSum += temporal;
        q.gradSum += grad;
        ++q.metricCount;
        LOG_INFO("quality",
                 "QBENCH {} check {} (frame {}): PSNR {:.2f} dB, SSIM {:.4f}, relMSE {:.5f}, mean ratio {:.4f}, detail {:.3f}, "
                 "temporal error {:.3f} (reference change {:.3f})",
                 m_options.qualityLabel, c.label, c.frame, m.psnr, m.ssim, m.relMse, m.meanRatio, grad, temporal, refChange);
        std::ofstream csv(m_options.qualityDir / "results.csv", std::ios::app);
        csv << std::format("{},{},{},{},{:.3f},{:.5f},{:.6f},{:.5f},{:.4f},{:.4f},{:.4f}\n", m_options.qualityLabel,
                           m_scenePath.stem().string(), c.label, c.frame, m.psnr, m.ssim, m.relMse, m.meanRatio, grad, temporal,
                           refChange);
    }
}

void Application::qualityBenchFinish() {
    QualityBench& q = m_quality;
    q.done = true;
    const gfx::GpuMemoryStats memory = m_context.queryMemoryStats();
    const double n = std::max(q.metricCount, 1);
    std::string passes;
    for (const char* name : {"Path Tracing", "Ray Dispatch", "DLSS Ray Reconstruction", "Denoise Temporal", "Denoise Variance",
                             "Denoise Composite", "TAA"}) {
        const auto it = q.passes.find(name);
        if (it == q.passes.end() || it->second.second == 0) continue;
        passes += std::format(", {} {:.3f} ms", name, it->second.first / it->second.second);
    }
    double atrous = 0.0;
    for (const auto& [name, value] : q.passes)
        if (name.rfind("Denoise A-Trous", 0) == 0 && value.second > 0) atrous += value.first / value.second;
    if (atrous > 0.0) passes += std::format(", a-trous total {:.3f} ms", atrous);
    const double gpu = q.gpuFrames ? q.gpuMs / q.gpuFrames : 0.0;
    LOG_INFO("quality",
             "QBENCH {} summary ({}): mean PSNR {:.2f} dB, mean SSIM {:.4f}, mean detail {:.3f}, mean temporal error {:.3f}, "
             "still flicker {:.4f} (max {:.4f}, {} pairs), GPU {:.2f} ms/frame ({:.1f} fps){}, process VRAM {:.0f} MiB",
             m_options.qualityLabel, m_scenePath.stem().string(), q.psnrSum / n, q.ssimSum / n, q.gradSum / n, q.temporalSum / n,
             q.stillCount ? q.stillSum / q.stillCount : 0.0, q.stillMax, q.stillCount, gpu, gpu > 0.0 ? 1000.0 / gpu : 0.0,
             passes, memory.usedBytes / 1048576.0);
    std::ofstream csv(m_options.qualityDir / "summary.csv", std::ios::app);
    csv << std::format("{},{},{:.3f},{:.5f},{:.4f},{:.4f},{:.5f},{:.3f},{:.0f}{}\n", m_options.qualityLabel,
                       m_scenePath.stem().string(), q.psnrSum / n, q.ssimSum / n, q.gradSum / n, q.temporalSum / n,
                       q.stillCount ? q.stillSum / q.stillCount : 0.0, gpu, memory.usedBytes / 1048576.0, passes);
    m_window.requestClose();
}

} // namespace core
