#include "debug/dev_ui.h"

#include "core/assert.h"
#include "core/log.h"
#include "renderer/vulkan_context.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <cmath>

namespace dbg {

namespace {

void checkVkResult(VkResult result) {
    if (result != VK_SUCCESS) LOG_ERROR("ui", "ImGui Vulkan backend: {}", gfx::vkResultToString(result));
}

// ImGui's colours are authored for a UNORM target. The swapchain is sRGB, which encodes again,
// so convert the style to linear once to keep the intended look.
void convertStyleToLinear(ImGuiStyle& style) {
    for (ImVec4& color : style.Colors) {
        color.x = std::pow(color.x, 2.2f);
        color.y = std::pow(color.y, 2.2f);
        color.z = std::pow(color.z, 2.2f);
    }
}

} // namespace

void DevUi::init(gfx::VulkanContext& context, GLFWwindow* window, VkFormat colorFormat, uint32_t imageCount,
                 float contentScale, const std::filesystem::path& layoutFile) {
    SPZ_ASSERT(!m_initialized);
    m_context = &context;
    m_imageCount = std::max(imageCount, 2u);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    m_layoutFile = layoutFile.string();
    io.IniFilename = m_layoutFile.c_str();

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;
    style.ScaleAllSizes(contentScale);
    style.FontScaleDpi = contentScale;
    convertStyleToLinear(style);

    // A proportional system font when available; ImGui's built-in font otherwise.
    const char* fontPath = "C:/Windows/Fonts/segoeui.ttf";
    if (std::filesystem::exists(fontPath) && io.Fonts->AddFontFromFileTTF(fontPath, 16.0f))
        LOG_DEBUG("ui", "UI font: {}", fontPath);
    else
        io.Fonts->AddFontDefault();

    // Callbacks are chained: the window keeps receiving its own input events.
    ImGui_ImplGlfw_InitForVulkan(window, true);
    m_initialized = true;
    initVulkanBackend(colorFormat);
    LOG_INFO("ui", "Dear ImGui {} initialized (F10 toggles the developer interface; layout in '{}')", IMGUI_VERSION,
             m_layoutFile);
}

void DevUi::initVulkanBackend(VkFormat colorFormat) {
    m_colorFormat = colorFormat;
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = m_context->instance;
    info.PhysicalDevice = m_context->physicalDevice;
    info.Device = m_context->device;
    info.QueueFamily = m_context->graphicsQueueFamily;
    info.Queue = m_context->graphicsQueue;
    info.DescriptorPoolSize = 32; // the backend creates and owns its pool
    info.MinImageCount = 2;
    info.ImageCount = m_imageCount;
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &m_colorFormat;
    info.CheckVkResultFn = checkVkResult;
    if (!ImGui_ImplVulkan_Init(&info)) SPZ_FATAL("ImGui_ImplVulkan_Init failed");
    m_vulkanInitialized = true;
}

void DevUi::setColorFormat(VkFormat format) {
    if (!m_initialized || format == m_colorFormat) return;
    gfx::waitIdleForShutdown(m_context->device, "vkDeviceWaitIdle (developer UI pipeline recreation)");
    ImGui_ImplVulkan_Shutdown();
    m_vulkanInitialized = false;
    initVulkanBackend(format);
}

void DevUi::shutdown() {
    if (!m_initialized) return;
    gfx::waitIdleForShutdown(m_context->device, "vkDeviceWaitIdle (developer UI shutdown)");
    if (m_vulkanInitialized) ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    m_vulkanInitialized = false;
    m_initialized = false;
    m_frameReady = false;
}

bool DevUi::wantsMouse() const { return m_initialized && m_visible && ImGui::GetIO().WantCaptureMouse; }
bool DevUi::wantsKeyboard() const { return m_initialized && m_visible && ImGui::GetIO().WantCaptureKeyboard; }

void DevUi::beginFrame() {
    SPZ_ASSERT(m_initialized);
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void DevUi::endFrame() {
    ImGui::Render();
    m_frameReady = true;
}

void DevUi::record(VkCommandBuffer cmd) {
    if (!m_frameReady) return;
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
    m_frameReady = false;
}

VkDescriptorSet DevUi::addTexture(VkSampler sampler, VkImageView view) {
    return ImGui_ImplVulkan_AddTexture(sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void DevUi::removeTexture(VkDescriptorSet set) {
    if (set) ImGui_ImplVulkan_RemoveTexture(set);
}

} // namespace dbg
