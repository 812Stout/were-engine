// GPU debug markers through VK_EXT_debug_utils: object names and labelled command regions.
// These show up in RenderDoc, Nsight and in validation layer messages. Every call is a cheap
// no-op when the extension is not enabled.
#pragma once

#include "renderer/vk_common.h"

#include <glm/glm.hpp>

#include <string>

namespace dbg {

// Call once after device creation. 'enabled' must be false if VK_EXT_debug_utils is absent.
void initMarkers(VkDevice device, bool enabled);
bool markersEnabled();

void setObjectName(VkObjectType type, uint64_t handle, const char* name);

// Works for dispatchable handles (pointers) and non-dispatchable ones (64-bit integers).
template <typename Handle>
void setObjectName(VkObjectType type, Handle handle, const std::string& name) {
    setObjectName(type, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(handle)), name.c_str());
}

void beginLabel(VkCommandBuffer cmd, const char* name, const glm::vec4& color = glm::vec4(1.0f));
void endLabel(VkCommandBuffer cmd);
void insertLabel(VkCommandBuffer cmd, const char* name, const glm::vec4& color = glm::vec4(1.0f));

// RAII command region.
class ScopedLabel {
public:
    ScopedLabel(VkCommandBuffer cmd, const char* name, const glm::vec4& color = glm::vec4(1.0f))
        : m_cmd(cmd) {
        beginLabel(cmd, name, color);
    }
    ~ScopedLabel() { endLabel(m_cmd); }
    ScopedLabel(const ScopedLabel&) = delete;
    ScopedLabel& operator=(const ScopedLabel&) = delete;

private:
    VkCommandBuffer m_cmd;
};

} // namespace dbg
