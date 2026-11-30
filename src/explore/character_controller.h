// First-person character controller: an invisible capsule that walks, sprints, crouches and
// jumps through the collision world. No player model - the camera is the player's eyes.
//
// "Floating capsule" design:
//   body        a capsule from step height above the feet up to the head. Walls, ceilings and
//               anything above step height push it out (penetration resolution against the
//               triangles it overlaps, a few iterations per step).
//   ground      five rays down from inside the body (centre + four around it). The highest
//               walkable hit within step height (+ a snap distance while walking) carries the
//               feet. Steps up to the step height are climbed and downward steps and slopes are
//               followed without the capsule ever touching them; surfaces steeper than the slope
//               limit are not ground, so the player slides off them.
//   simulation  fixed 120 Hz steps (frame-rate independent); the rendered eye position is
//               interpolated between the last two steps, mouse look is applied per frame.
//   camera      eye height eases between standing and crouching; stepping up or down a stair
//               moves the camera smoothly instead of popping; optional head bob follows the gait.
//
// Events (steps, jumps, landings with impact speed and ground material) drive footstep audio.
#pragma once

#include "explore/collision_world.h"

#include <glm/glm.hpp>

#include <vector>

namespace explore {

struct ControllerSettings {
    float walkSpeed = 1.6f;        // m/s
    float sprintMultiplier = 2.4f; // sprint speed = walk speed x this
    float crouchMultiplier = 0.5f;
    float acceleration = 10.0f;    // m/s^2 on the ground
    float deceleration = 14.0f;
    float airControl = 0.15f;      // fraction of ground acceleration while airborne
    float jumpSpeed = 3.0f;        // m/s upwards (about 0.46 m with standard gravity)
    float gravity = 9.81f;
    float radius = 0.30f;          // capsule
    float standingHeight = 1.78f;
    float crouchHeight = 1.15f;
    float eyeHeight = 1.65f;       // camera height above the feet when standing
    float stepHeight = 0.35f;
    float maxSlopeDegrees = 46.0f;
    float crouchTime = 0.22f;      // s to crouch or stand up
    bool headBob = true;
    float headBobAmount = 1.0f;    // 1 = subtle (about 1.5 cm walking, 3 cm sprinting)
    // Scene units per real metre. Lengths and speeds above are given in scene units by the
    // caller; this scales the controller's own constants (snap distance, stride, head bob).
    float worldScale = 1.0f;
};

struct ControllerInput {
    glm::vec2 move{0.0f}; // x = right, y = forward, each -1..1
    float yaw = 0.0f;     // camera yaw (radians), movement is relative to it
    bool sprint = false;
    bool crouch = false;
    bool jump = false;    // edge: pressed this frame
};

struct FootstepEvent {
    enum class Type { Step, Jump, Land } type = Type::Step;
    int material = -1;    // ground material under the player
    float speed = 0.0f;   // horizontal speed (steps) or impact speed (landings), m/s
    bool sprinting = false;
    bool leftFoot = false;
};

class CharacterController {
public:
    // Places the feet on the ground below (or at) 'position'. Returns false if nothing is below.
    bool spawn(const CollisionWorld& world, const glm::vec3& position, float yaw);

    // Advances the simulation by dt (fixed sub-steps) and appends events.
    void update(const CollisionWorld& world, const ControllerInput& input, const ControllerSettings& settings, float dt,
                std::vector<FootstepEvent>& events);

    // Camera position this frame (interpolated, eye height, step smoothing, head bob).
    glm::vec3 eyePosition(const ControllerSettings& settings) const;
    // Puts the feet at 'feet' in the air (no ground snapping, zero velocity): the player falls.
    void place(const glm::vec3& feet);

    glm::vec3 feet() const { return m_feet; }
    glm::vec3 velocity() const { return m_velocity; }
    bool grounded() const { return m_grounded; }
    float crouchAmount() const { return m_crouch; }
    int groundMaterial() const { return m_groundMaterial; }
    glm::vec3 groundNormal() const { return m_groundNormal; }
    float horizontalSpeed() const { return glm::length(glm::vec2(m_velocity.x, m_velocity.z)); }
    uint32_t stepCount() const { return m_stepCount; }
    float distanceWalked() const { return m_distanceWalked; }
    bool spawned() const { return m_spawned; }

private:
    void fixedStep(const CollisionWorld& world, const ControllerInput& input, const ControllerSettings& settings, float dt,
                   std::vector<FootstepEvent>& events);
    bool probeGround(const CollisionWorld& world, const glm::vec3& feet, float above, float below, float minNormalY,
                     float& groundY, glm::vec3& normal, int& material) const;
    void resolveBody(const CollisionWorld& world, const ControllerSettings& settings, float height);
    bool headroom(const CollisionWorld& world, const ControllerSettings& settings, float height) const;
    float currentHeight(const ControllerSettings& settings) const;

    glm::vec3 m_feet{0.0f};
    glm::vec3 m_previousFeet{0.0f};
    glm::vec3 m_velocity{0.0f};
    glm::vec3 m_groundNormal{0.0f, 1.0f, 0.0f};
    int m_groundMaterial = -1;
    bool m_grounded = false;
    bool m_spawned = false;
    bool m_jumpQueued = false;
    float m_jumpCooldown = 0.0f;
    float m_crouch = 0.0f;          // 0 = standing, 1 = crouched
    float m_previousCrouch = 0.0f;
    float m_accumulator = 0.0f;
    float m_stepOffset = 0.0f;      // camera lag after a step up (negative) or down (positive)
    float m_gaitDistance = 0.0f;    // distance since the last footstep
    float m_gaitPhase = 0.0f;       // 0..1 between footsteps (head bob)
    float m_bobAmplitude = 0.0f;
    float m_fallStartY = 0.0f;
    float m_lastSpeed = 0.0f;
    bool m_leftFoot = false;
    uint32_t m_stepCount = 0;
    float m_distanceWalked = 0.0f;
    mutable std::vector<Contact> m_contacts;
    float m_probeRadius = 0.21f;
};

} // namespace explore
