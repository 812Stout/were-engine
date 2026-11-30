// Free-fly camera: WASD + mouse look. Right-handed, Y up, looks down -Z at yaw = pitch = 0.
#pragma once

#include <glm/glm.hpp>

namespace core {
class Window;
}

namespace camera {

class FreeCamera {
public:
    glm::vec3 position{0.0f, 1.6f, 0.0f};
    float yaw = 0.0f;                 // radians, positive turns right
    float pitch = 0.0f;               // radians, positive looks up
    float fovY = glm::radians(60.0f);
    float nearZ = 0.05f;
    float farZ = 500.0f;
    float moveSpeed = 4.0f;           // metres per second
    float lookSensitivity = 0.0022f;  // radians per pixel

    // W/A/S/D move, E/Space up, Q/Ctrl down, Shift fast, Alt slow, mouse wheel changes speed.
    // Mouse look is applied only while the cursor is captured.
    void update(const core::Window& window, float dt);
    // Mouse look only (the exploration mode moves the camera itself).
    void applyMouseLook(const core::Window& window);

    // Adopt position, orientation and field of view from a camera-to-world matrix.
    void setFromWorldMatrix(const glm::mat4& world, float yfov);
    void lookAt(const glm::vec3& eye, const glm::vec3& target);

    glm::vec3 forward() const;
    glm::vec3 right() const;
    glm::mat4 view() const;
    // Vulkan clip space: depth 0..1, Y flipped so +Y is up on screen.
    glm::mat4 projection(float aspect) const;
};

} // namespace camera
