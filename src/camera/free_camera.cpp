#include "camera/free_camera.h"

#include "core/window.h"

#include <GLFW/glfw3.h>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace camera {

glm::vec3 FreeCamera::forward() const {
    const float cp = std::cos(pitch);
    return glm::vec3(cp * std::sin(yaw), std::sin(pitch), -cp * std::cos(yaw));
}

glm::vec3 FreeCamera::right() const {
    return glm::normalize(glm::cross(forward(), glm::vec3(0.0f, 1.0f, 0.0f)));
}

void FreeCamera::applyMouseLook(const core::Window& window) {
    if (!window.cursorCaptured()) return;
    const glm::vec2 delta = window.mouseDelta();
    yaw += delta.x * lookSensitivity;
    pitch -= delta.y * lookSensitivity;
    const float limit = glm::half_pi<float>() - 0.01f;
    pitch = std::clamp(pitch, -limit, limit);
    yaw = std::remainder(yaw, glm::two_pi<float>());
}

void FreeCamera::update(const core::Window& window, float dt) {
    applyMouseLook(window);

    if (const float scroll = window.scrollDelta(); scroll != 0.0f)
        moveSpeed = std::clamp(moveSpeed * std::pow(1.2f, scroll), 0.1f, 200.0f);

    glm::vec3 move(0.0f);
    const glm::vec3 f = forward();
    const glm::vec3 r = right();
    if (window.keyDown(GLFW_KEY_W)) move += f;
    if (window.keyDown(GLFW_KEY_S)) move -= f;
    if (window.keyDown(GLFW_KEY_D)) move += r;
    if (window.keyDown(GLFW_KEY_A)) move -= r;
    if (window.keyDown(GLFW_KEY_E) || window.keyDown(GLFW_KEY_SPACE)) move.y += 1.0f;
    if (window.keyDown(GLFW_KEY_Q) || window.keyDown(GLFW_KEY_LEFT_CONTROL)) move.y -= 1.0f;

    if (glm::dot(move, move) > 0.0f) {
        float speed = moveSpeed;
        if (window.keyDown(GLFW_KEY_LEFT_SHIFT)) speed *= 4.0f;
        if (window.keyDown(GLFW_KEY_LEFT_ALT)) speed *= 0.25f;
        position += glm::normalize(move) * speed * dt;
    }
}

void FreeCamera::setFromWorldMatrix(const glm::mat4& world, float yfov) {
    position = glm::vec3(world[3]);
    const glm::vec3 f = glm::normalize(-glm::vec3(world[2])); // cameras look down their local -Z
    yaw = std::atan2(f.x, -f.z);
    pitch = std::asin(std::clamp(f.y, -1.0f, 1.0f));
    if (yfov > 0.0f) fovY = yfov;
}

void FreeCamera::lookAt(const glm::vec3& eye, const glm::vec3& target) {
    position = eye;
    const glm::vec3 f = glm::normalize(target - eye);
    yaw = std::atan2(f.x, -f.z);
    pitch = std::asin(std::clamp(f.y, -1.0f, 1.0f));
}

glm::mat4 FreeCamera::view() const {
    return glm::lookAtRH(position, position + forward(), glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 FreeCamera::projection(float aspect) const {
    glm::mat4 proj = glm::perspectiveRH_ZO(fovY, aspect, nearZ, farZ);
    proj[1][1] *= -1.0f;
    return proj;
}

} // namespace camera
