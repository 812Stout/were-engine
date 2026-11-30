#include "explore/character_controller.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>

namespace explore {

namespace {

constexpr float kFixedStep = 1.0f / 120.0f;
constexpr float kMaxFrameTime = 0.1f;   // longer frames (hitches) are clamped
constexpr float kSnapDistance = 0.06f;  // extra ground snap below the feet while walking
constexpr float kSkin = 0.002f;

float smootherStep(float t) { return t * t * (3.0f - 2.0f * t); }

// Step length of a natural gait: about 0.7 m at a walk, 1.1 m at a run.
float stepLength(float speed) { return std::clamp(0.42f + 0.17f * speed, 0.5f, 1.45f); }
// The same in scene units.
float strideLength(float speed, float k) { return k * stepLength(speed / k); }

} // namespace

float CharacterController::currentHeight(const ControllerSettings& s) const {
    return glm::mix(s.standingHeight, s.crouchHeight, smootherStep(m_crouch));
}

bool CharacterController::probeGround(const CollisionWorld& world, const glm::vec3& feet, float above, float below,
                                      float minNormalY, float& groundY, glm::vec3& normal, int& material) const {
    // Centre plus four rays at 70 % of the radius: the highest walkable surface carries the feet,
    // so a small gap under the centre does not drop the player and an edge is still stood on.
    const float r = m_probeRadius;
    const glm::vec2 offsets[5] = {{0.0f, 0.0f}, {r, 0.0f}, {-r, 0.0f}, {0.0f, r}, {0.0f, -r}};
    bool found = false;
    for (const glm::vec2& o : offsets) {
        const glm::vec3 origin(feet.x + o.x, feet.y + above, feet.z + o.y);
        RayHit hit;
        if (!world.raycast(origin, glm::vec3(0.0f, -1.0f, 0.0f), above + below, hit)) continue;
        if (hit.normal.y < minNormalY) continue;
        if (!found || hit.position.y > groundY) {
            groundY = hit.position.y;
            normal = hit.normal;
            material = hit.material;
            found = true;
        }
    }
    return found;
}

void CharacterController::resolveBody(const CollisionWorld& world, const ControllerSettings& s, float height) {
    // Capsule body from step height above the feet to the top of the head.
    for (int iteration = 0; iteration < 4; ++iteration) {
        const glm::vec3 a = m_feet + glm::vec3(0.0f, s.stepHeight + s.radius, 0.0f);
        const glm::vec3 b = m_feet + glm::vec3(0.0f, std::max(height - s.radius, s.stepHeight + s.radius + 0.01f), 0.0f);
        world.capsuleContacts(a, b, s.radius, m_contacts);
        if (m_contacts.empty()) return;
        // Push out along the deepest contact, then re-test (handles corners).
        const Contact* deepest = &m_contacts[0];
        for (const Contact& c : m_contacts)
            if (c.depth > deepest->depth) deepest = &c;
        glm::vec3 n = deepest->normal;
        // The body only pushes sideways or down: standing on things is the ground probe's job.
        // A floor-like contact on the body (a slope steeper than the walkable limit, a ledge) still
        // pushes back horizontally.
        if (n.y > 0.0f) {
            n.y = 0.0f;
            const float len = glm::length(n);
            if (len < 1e-4f) return;
            n /= len;
        }
        m_feet += n * (deepest->depth + kSkin * s.worldScale);
        const float into = glm::dot(m_velocity, n);
        if (into < 0.0f) m_velocity -= n * into;
    }
}

bool CharacterController::headroom(const CollisionWorld& world, const ControllerSettings& s, float height) const {
    const glm::vec3 a = m_feet + glm::vec3(0.0f, s.stepHeight + s.radius, 0.0f);
    const glm::vec3 b = m_feet + glm::vec3(0.0f, height - s.radius, 0.0f);
    world.capsuleContacts(a, b, s.radius * 0.95f, m_contacts);
    for (const Contact& c : m_contacts)
        if (c.normal.y < -0.3f) return false; // something above
    return true;
}

bool CharacterController::spawn(const CollisionWorld& world, const glm::vec3& position, float /*yaw*/) {
    if (!world.valid()) return false;
    float groundY = 0.0f;
    glm::vec3 normal(0.0f, 1.0f, 0.0f);
    int material = -1;
    const float minNormalY = 0.5f;
    // Down from just above the given point; failing that, from high above it.
    bool found = probeGround(world, position, 0.5f, 200.0f, minNormalY, groundY, normal, material);
    if (!found) found = probeGround(world, glm::vec3(position.x, world.bounds().max.y + 1.0f, position.z), 0.0f,
                                    world.bounds().max.y - world.bounds().min.y + 2.0f, minNormalY, groundY, normal, material);
    if (!found) return false;
    m_feet = glm::vec3(position.x, groundY, position.z);
    m_previousFeet = m_feet;
    m_velocity = glm::vec3(0.0f);
    m_grounded = true;
    m_groundNormal = normal;
    m_groundMaterial = material;
    m_crouch = m_previousCrouch = 0.0f;
    m_accumulator = 0.0f;
    m_stepOffset = 0.0f;
    m_gaitDistance = 0.0f;
    m_spawned = true;
    return true;
}

void CharacterController::place(const glm::vec3& feet) {
    m_feet = m_previousFeet = feet;
    m_velocity = glm::vec3(0.0f);
    m_grounded = false;
    m_fallStartY = feet.y;
    m_accumulator = 0.0f;
    m_stepOffset = 0.0f;
    m_spawned = true;
}

void CharacterController::update(const CollisionWorld& world, const ControllerInput& input, const ControllerSettings& settings,
                                 float dt, std::vector<FootstepEvent>& events) {
    if (!m_spawned || !world.valid()) return;
    if (input.jump) m_jumpQueued = true;
    m_accumulator += std::min(dt, kMaxFrameTime);
    while (m_accumulator >= kFixedStep) {
        m_previousFeet = m_feet;
        m_previousCrouch = m_crouch;
        fixedStep(world, input, settings, kFixedStep, events);
        m_accumulator -= kFixedStep;
    }
    // Camera smoothing that runs per frame.
    m_stepOffset *= std::exp(-std::min(dt, kMaxFrameTime) / 0.07f);
    if (std::abs(m_stepOffset) < 1e-4f) m_stepOffset = 0.0f;
}

void CharacterController::fixedStep(const CollisionWorld& world, const ControllerInput& input, const ControllerSettings& s,
                                    float dt, std::vector<FootstepEvent>& events) {
    const float minNormalY = std::cos(glm::radians(s.maxSlopeDegrees));

    // --- crouch (stand up only where there is room) ---------------------------------------------
    float crouchTarget = input.crouch ? 1.0f : 0.0f;
    if (crouchTarget < m_crouch && !headroom(world, s, s.standingHeight)) crouchTarget = m_crouch;
    const float crouchRate = dt / std::max(s.crouchTime, 0.01f);
    m_crouch = crouchTarget > m_crouch ? std::min(m_crouch + crouchRate, crouchTarget) : std::max(m_crouch - crouchRate, crouchTarget);
    const float height = currentHeight(s);

    // --- horizontal velocity towards the wish velocity -------------------------------------------
    glm::vec2 move = input.move;
    if (glm::dot(move, move) > 1.0f) move = glm::normalize(move);
    const glm::vec3 forward(std::sin(input.yaw), 0.0f, -std::cos(input.yaw));
    const glm::vec3 right(std::cos(input.yaw), 0.0f, std::sin(input.yaw));
    const bool sprinting = input.sprint && move.y > 0.1f && m_crouch < 0.5f;
    float speed = s.walkSpeed * (sprinting ? s.sprintMultiplier : 1.0f);
    speed *= glm::mix(1.0f, s.crouchMultiplier, m_crouch);
    const glm::vec3 wish = (forward * move.y + right * move.x) * speed;
    glm::vec3 horizontal(m_velocity.x, 0.0f, m_velocity.z);
    const glm::vec3 delta = wish - horizontal;
    const bool accelerating = glm::dot(wish, wish) > glm::dot(horizontal, horizontal) * 0.98f && glm::dot(wish, wish) > 1e-6f;
    float rate = (accelerating ? s.acceleration : s.deceleration) * dt;
    if (!m_grounded) rate *= s.airControl;
    const float deltaLength = glm::length(delta);
    if (deltaLength > 0.0f) horizontal += delta * std::min(1.0f, rate / deltaLength);
    m_velocity.x = horizontal.x;
    m_velocity.z = horizontal.z;

    // --- jump -------------------------------------------------------------------------------------
    m_jumpCooldown = std::max(m_jumpCooldown - dt, 0.0f);
    if (m_jumpQueued) {
        m_jumpQueued = false;
        if (m_grounded && m_jumpCooldown <= 0.0f && m_crouch < 0.5f) {
            m_velocity.y = s.jumpSpeed;
            m_grounded = false;
            m_jumpCooldown = 0.25f;
            m_fallStartY = m_feet.y;
            FootstepEvent e;
            e.type = FootstepEvent::Type::Jump;
            e.material = m_groundMaterial;
            e.speed = glm::length(glm::vec2(m_velocity.x, m_velocity.z)) / s.worldScale;
            e.sprinting = sprinting;
            events.push_back(e);
        }
    }
    if (!m_grounded) m_velocity.y = std::max(m_velocity.y - s.gravity * dt, -50.0f);

    // --- move: horizontal in sub-steps (no tunnelling through thin walls), then vertical ------------
    const glm::vec3 before = m_feet;
    const float horizontalDistance = glm::length(glm::vec2(m_velocity.x, m_velocity.z)) * dt;
    const int subSteps = std::max(1, static_cast<int>(std::ceil(horizontalDistance / (s.radius * 0.5f))));
    for (int i = 0; i < subSteps; ++i) {
        m_feet += glm::vec3(m_velocity.x, 0.0f, m_velocity.z) * (dt / static_cast<float>(subSteps));
        resolveBody(world, s, height);
    }
    const float verticalSpeedBefore = m_velocity.y;
    m_feet.y += m_velocity.y * dt;
    if (m_velocity.y > 0.0f) {
        // Head against a ceiling: stop rising.
        const glm::vec3 headBefore = m_feet;
        resolveBody(world, s, height);
        if (m_feet.y < headBefore.y - 1e-5f || !headroom(world, s, height)) m_velocity.y = std::min(m_velocity.y, 0.0f);
    } else {
        resolveBody(world, s, height);
    }

    // --- ground ---------------------------------------------------------------------------------------
    const bool wasGrounded = m_grounded;
    float groundY = 0.0f;
    glm::vec3 normal(0.0f, 1.0f, 0.0f);
    int material = -1;
    const float snap = kSnapDistance * s.worldScale;
    const float below = (wasGrounded && m_velocity.y <= 0.0f) ? s.stepHeight + snap : snap * 0.5f;
    m_probeRadius = s.radius * 0.7f;
    const bool found = m_velocity.y <= 0.0f &&
                       probeGround(world, m_feet, s.stepHeight + 0.05f * s.worldScale, below, minNormalY, groundY, normal, material);
    if (found && groundY >= m_feet.y - below) {
        const float rise = groundY - m_feet.y;
        // Stepped up or down a stair: the feet follow at once, the camera eases after them.
        if (wasGrounded && std::abs(rise) > 0.04f * s.worldScale)
            m_stepOffset = std::clamp(m_stepOffset - rise, -0.5f * s.worldScale, 0.5f * s.worldScale);
        m_feet.y = groundY;
        m_velocity.y = 0.0f;
        m_grounded = true;
        m_groundNormal = normal;
        m_groundMaterial = material;
        if (!wasGrounded) {
            FootstepEvent e;
            e.type = FootstepEvent::Type::Land;
            e.material = material;
            e.speed = -std::min(verticalSpeedBefore, 0.0f) / s.worldScale; // real m/s for the audio
            e.sprinting = sprinting;
            events.push_back(e);
            m_gaitDistance = strideLength(horizontalDistance / dt, s.worldScale) * 0.5f; // next step half a stride later
        }
    } else {
        if (wasGrounded) m_fallStartY = m_feet.y;
        m_grounded = false;
    }

    // --- gait: a footstep each stride length of distance walked on the ground -----------------------
    // Only intended movement counts: the smaller of the distance actually moved and the walking
    // velocity, so collision push-outs (standing against a wall or in a corner) never make steps.
    const glm::vec2 moved(m_feet.x - before.x, m_feet.z - before.z);
    const float groundSpeed = std::min(glm::length(moved) / dt, glm::length(glm::vec2(m_velocity.x, m_velocity.z)));
    const float movedLength = groundSpeed * dt;
    m_lastSpeed = groundSpeed;
    if (m_grounded && groundSpeed > 0.25f * s.worldScale) {
        m_gaitDistance += movedLength;
        m_distanceWalked += movedLength;
        const float stride = strideLength(groundSpeed, s.worldScale);
        if (m_gaitDistance >= stride) {
            m_gaitDistance -= stride;
            m_leftFoot = !m_leftFoot;
            ++m_stepCount;
            FootstepEvent e;
            e.type = FootstepEvent::Type::Step;
            e.material = m_groundMaterial;
            e.speed = groundSpeed / s.worldScale;
            e.sprinting = sprinting;
            e.leftFoot = m_leftFoot;
            events.push_back(e);
        }
        m_gaitPhase = std::clamp(m_gaitDistance / stride, 0.0f, 1.0f);
        m_bobAmplitude += (std::clamp(groundSpeed / (4.0f * s.worldScale), 0.0f, 1.0f) - m_bobAmplitude) * std::min(1.0f, dt * 6.0f);
    } else {
        m_bobAmplitude *= std::exp(-dt * 6.0f);
        if (!m_grounded) m_gaitPhase = 0.0f;
    }
}

glm::vec3 CharacterController::eyePosition(const ControllerSettings& s) const {
    const float alpha = std::clamp(m_accumulator / kFixedStep, 0.0f, 1.0f);
    const glm::vec3 feet = glm::mix(m_previousFeet, m_feet, alpha);
    const float crouch = glm::mix(m_previousCrouch, m_crouch, alpha);
    const float crouchEye = s.eyeHeight * (s.crouchHeight / s.standingHeight);
    glm::vec3 eye = feet + glm::vec3(0.0f, glm::mix(s.eyeHeight, crouchEye, smootherStep(crouch)) + m_stepOffset, 0.0f);
    if (s.headBob && s.headBobAmount > 0.0f && m_bobAmplitude > 1e-3f) {
        // One dip per footstep, lowest at the foot strike (gait phase 0): about 1.7 cm at a walk,
        // 2.9 cm at a run with the default amount. Continuous across steps.
        const float amplitude = s.worldScale * s.headBobAmount * (0.008f + 0.022f * m_bobAmplitude) * std::min(m_bobAmplitude * 3.0f, 1.0f);
        eye.y -= amplitude * (0.5f + 0.5f * std::cos(m_gaitPhase * glm::two_pi<float>()));
    }
    return eye;
}

} // namespace explore
