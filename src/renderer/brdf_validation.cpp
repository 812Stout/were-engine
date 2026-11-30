#include "renderer/brdf_validation.h"

#include "core/log.h"
#include "renderer/gpu_resources.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <chrono>
#include <cstring>

namespace gfx {

BrdfValidationReport validateBrdf(VulkanContext& context, const std::filesystem::path& shaderDirectory) {
    const auto start = std::chrono::steady_clock::now();
    VkDevice device = context.device;
    constexpr uint32_t kResultCount = 64;

    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    Buffer results{};
    float values[kResultCount] = {};

    const auto cleanup = [&] {
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (shader) vkDestroyShaderModule(device, shader, nullptr);
        if (pool) vkDestroyDescriptorPool(device, pool, nullptr);
        if (pipelineLayout) vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        if (setLayout) vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
        destroyBuffer(context, results);
    };

    try {
        const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                                                   nullptr};
        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = 1;
        layoutInfo.pBindings = &binding;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &setLayout));

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &setLayout;
        VK_CHECK(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout));

        const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool));

        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocInfo.descriptorPool = pool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &setLayout;
        VK_CHECK(vkAllocateDescriptorSets(device, &allocInfo, &set));

        results = createBuffer(context, kResultCount * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               BufferMemory::GpuToCpu, "BRDF Validation Results");
        std::memset(results.mapped, 0, kResultCount * sizeof(float));
        const VkDescriptorBufferInfo bufferInfo{results.handle, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = set;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &bufferInfo;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

        shader = loadShaderModule(context, shaderDirectory / "brdf_validate.comp.spv");
        pipeline = createComputePipeline(context, shader, pipelineLayout, "BRDF Validation");

        context.immediateSubmit([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &set, 0, nullptr);
            vkCmdDispatch(cmd, 1, 1, 1);
        });
        VK_CHECK(vmaInvalidateAllocation(context.allocator, results.allocation, 0, VK_WHOLE_SIZE));
        std::memcpy(values, results.mapped, sizeof(values));
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();

    BrdfValidationReport report;
    const auto check = [&report](std::string name, float value, float lo, float hi) {
        // NaN fails every comparison, so it fails the check.
        report.checks.push_back({std::move(name), value, lo, hi, value >= lo && value <= hi});
    };
    static const float kRoughness[6] = {0.045f, 0.1f, 0.25f, 0.5f, 0.75f, 1.0f};
    for (int r = 0; r < 6; ++r) {
        const float* v = values + r * 8;
        const std::string tag = std::format("roughness {:.3f}: ", kRoughness[r]);
        // The smoothest lobe is 2e-3 wide in alpha: single precision limits the integral to ~3%.
        check(tag + "integral of D (n.h) over the hemisphere", v[0], 0.97f, 1.03f);
        check(tag + "max specular albedo, F0 = 1 (energy conservation)", v[1], 0.0f, 1.01f);
        // Single scattering loses energy on rough surfaces at grazing angles (0.31 at roughness 1).
        check(tag + "min specular albedo, F0 = 1 (lobe not lost)", v[2], 0.2f, 1.01f);
        check(tag + "max albedo of specular + diffuse, white dielectric", v[3], 0.0f, 1.01f);
        check(tag + "max G", v[4], 0.0f, 1.0001f);
        check(tag + "min G", v[5], 0.0f, 1.0001f);
        check(tag + "G symmetry error", v[6], 0.0f, 1e-5f);
        check(tag + "non-finite values over the angle grid", v[7], 0.0f, 0.0f);
    }
    check("Fresnel at normal incidence equals F0 (0.04)", values[48], 0.0399f, 0.0401f);
    check("Fresnel at grazing incidence equals 1", values[49], 0.9999f, 1.0001f);
    check("Fresnel monotonicity violations", values[50], 0.0f, 0.0f);
    check("diffuse weight of a metal", values[51], 0.0f, 0.0f);
    check("diffuse weight of a dielectric with F = 0", values[52], 1.0f, 1.0f);
    check("non-finite values at extreme inputs", values[53], 0.0f, 0.0f);
    check("G at normal incidence, smoothest surface", values[54], 0.999f, 1.0001f);

    report.passed = true;
    for (const BrdfCheck& c : report.checks) report.passed = report.passed && c.passed;
    report.milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    uint32_t failures = 0;
    for (const BrdfCheck& c : report.checks) {
        if (c.passed) {
            LOG_DEBUG("brdf", "ok    {:<58} {:.5f}  (expected {:.4f} .. {:.4f})", c.name, c.value, c.expectedMin,
                      c.expectedMax);
        } else {
            ++failures;
            LOG_ERROR("brdf", "FAIL  {:<58} {:.5f}  (expected {:.4f} .. {:.4f})", c.name, c.value, c.expectedMin,
                      c.expectedMax);
        }
    }
    // The headline numbers, so the log shows real measurements rather than just "passed".
    LOG_INFO("brdf", "BRDF validation: D normalization {:.4f} / {:.4f} / {:.4f} / {:.4f} / {:.4f} / {:.4f} "
             "(roughness 0.045 .. 1)",
             values[0], values[8], values[16], values[24], values[32], values[40]);
    LOG_INFO("brdf", "BRDF validation: max specular albedo (F0 = 1) {:.4f} / {:.4f} / {:.4f} / {:.4f} / {:.4f} / {:.4f}",
             values[1], values[9], values[17], values[25], values[33], values[41]);
    LOG_INFO("brdf", "BRDF validation: max specular + diffuse albedo (white dielectric) {:.4f} / {:.4f} / {:.4f} / "
             "{:.4f} / {:.4f} / {:.4f}",
             values[3], values[11], values[19], values[27], values[35], values[43]);
    LOG_INFO("brdf", "BRDF validation {}: {} of {} checks passed in {:.0f} ms ({} samples per estimate)",
             report.passed ? "PASSED" : "FAILED", report.checks.size() - failures, report.checks.size(),
             report.milliseconds, static_cast<int>(values[55]));
    return report;
}

} // namespace gfx
