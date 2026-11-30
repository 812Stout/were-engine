#include "debug/debug_markers.h"

namespace dbg {

namespace {
VkDevice g_device = VK_NULL_HANDLE;
bool g_enabled = false;

VkDebugUtilsLabelEXT makeLabel(const char* name, const glm::vec4& color) {
    VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    label.pLabelName = name;
    label.color[0] = color.r;
    label.color[1] = color.g;
    label.color[2] = color.b;
    label.color[3] = color.a;
    return label;
}
} // namespace

void initMarkers(VkDevice device, bool enabled) {
    g_device = device;
    g_enabled = enabled && device != VK_NULL_HANDLE && vkSetDebugUtilsObjectNameEXT != nullptr &&
                vkCmdBeginDebugUtilsLabelEXT != nullptr;
}

bool markersEnabled() { return g_enabled; }

void setObjectName(VkObjectType type, uint64_t handle, const char* name) {
    if (!g_enabled || handle == 0 || !name) return;
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = name;
    vkSetDebugUtilsObjectNameEXT(g_device, &info);
}

void beginLabel(VkCommandBuffer cmd, const char* name, const glm::vec4& color) {
    if (!g_enabled) return;
    const VkDebugUtilsLabelEXT label = makeLabel(name, color);
    vkCmdBeginDebugUtilsLabelEXT(cmd, &label);
}

void endLabel(VkCommandBuffer cmd) {
    if (!g_enabled) return;
    vkCmdEndDebugUtilsLabelEXT(cmd);
}

void insertLabel(VkCommandBuffer cmd, const char* name, const glm::vec4& color) {
    if (!g_enabled) return;
    const VkDebugUtilsLabelEXT label = makeLabel(name, color);
    vkCmdInsertDebugUtilsLabelEXT(cmd, &label);
}

} // namespace dbg
