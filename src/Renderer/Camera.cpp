#include "Renderer/Camera.h"

namespace vkgltf {

Camera::Camera() {}

void Camera::setOrthographicProjection(float left, float right, float top, float bottom, float nearPlane, float farPlane) {
    m_projectionMatrix = glm::mat4{1.0f};
    m_projectionMatrix[0][0] = 2.f / (right - left);
    m_projectionMatrix[1][1] = 2.f / (top - bottom);
    m_projectionMatrix[2][2] = 1.f / (farPlane - nearPlane);
    m_projectionMatrix[3][0] = -(right + left) / (right - left);
    m_projectionMatrix[3][1] = -(top + bottom) / (top - bottom);
    m_projectionMatrix[3][2] = -nearPlane / (farPlane - nearPlane);

    // Vulkan NDC has inverted Y compared to conventional math/GL conventions.
    m_projectionMatrix[1][1] *= -1.0f;
    m_near = nearPlane;
    m_far = farPlane;
}

void Camera::setPerspectiveProjection(float fovY, float aspect, float nearPlane, float farPlane) {
    m_fovY = fovY;
    m_aspect = aspect;
    m_near = nearPlane;
    m_far = farPlane;

    const float tanHalfFovy = tan(fovY / 2.f);
    m_projectionMatrix = glm::mat4{0.0f};
    m_projectionMatrix[0][0] = 1.f / (aspect * tanHalfFovy);
    m_projectionMatrix[1][1] = 1.f / tanHalfFovy;
    m_projectionMatrix[2][2] = farPlane / (farPlane - nearPlane);
    m_projectionMatrix[2][3] = 1.f;
    m_projectionMatrix[3][2] = -(farPlane * nearPlane) / (farPlane - nearPlane);

    // Vulkan NDC has inverted Y compared to conventional math/GL conventions.
    m_projectionMatrix[1][1] *= -1.0f;
}

void Camera::setViewDirection(glm::vec3 position, glm::vec3 direction, glm::vec3 up) {
    const glm::vec3 w{glm::normalize(direction)};
    const glm::vec3 u{glm::normalize(glm::cross(w, up))};
    const glm::vec3 v{glm::cross(u, w)};

    m_viewMatrix = glm::mat4{1.f};
    m_viewMatrix[0][0] = u.x;
    m_viewMatrix[1][0] = u.y;
    m_viewMatrix[2][0] = u.z;
    m_viewMatrix[0][1] = v.x;
    m_viewMatrix[1][1] = v.y;
    m_viewMatrix[2][1] = v.z;
    m_viewMatrix[0][2] = w.x;
    m_viewMatrix[1][2] = w.y;
    m_viewMatrix[2][2] = w.z;
    m_viewMatrix[3][0] = -glm::dot(u, position);
    m_viewMatrix[3][1] = -glm::dot(v, position);
    m_viewMatrix[3][2] = -glm::dot(w, position);

    m_inverseViewMatrix = glm::mat4{1.f};
    m_inverseViewMatrix[0][0] = u.x;
    m_inverseViewMatrix[0][1] = u.y;
    m_inverseViewMatrix[0][2] = u.z;
    m_inverseViewMatrix[1][0] = v.x;
    m_inverseViewMatrix[1][1] = v.y;
    m_inverseViewMatrix[1][2] = v.z;
    m_inverseViewMatrix[2][0] = w.x;
    m_inverseViewMatrix[2][1] = w.y;
    m_inverseViewMatrix[2][2] = w.z;
    m_inverseViewMatrix[3][0] = position.x;
    m_inverseViewMatrix[3][1] = position.y;
    m_inverseViewMatrix[3][2] = position.z;
}

void Camera::setViewTarget(glm::vec3 position, glm::vec3 target, glm::vec3 up) {
    setViewDirection(position, target - position, up);
}

void Camera::setViewYXZ(glm::vec3 position, glm::vec3 rotation) {
    const float c3 = glm::cos(rotation.z);
    const float s3 = glm::sin(rotation.z);
    const float c2 = glm::cos(rotation.x);
    const float s2 = glm::sin(rotation.x);
    const float c1 = glm::cos(rotation.y);
    const float s1 = glm::sin(rotation.y);
    const glm::vec3 u{(c1 * c3 + s1 * s2 * s3), (c2 * s3), (c1 * s2 * s3 - c3 * s1)};
    const glm::vec3 v{(c3 * s1 * s2 - c1 * s3), (c2 * c3), (c1 * c3 * s2 + s1 * s3)};
    const glm::vec3 w{(c2 * s1), (s2), (c1 * c2)};

    m_viewMatrix = glm::mat4{1.f};
    m_viewMatrix[0][0] = u.x;
    m_viewMatrix[1][0] = u.y;
    m_viewMatrix[2][0] = u.z;
    m_viewMatrix[0][1] = v.x;
    m_viewMatrix[1][1] = v.y;
    m_viewMatrix[2][1] = v.z;
    m_viewMatrix[0][2] = w.x;
    m_viewMatrix[1][2] = w.y;
    m_viewMatrix[2][2] = w.z;
    m_viewMatrix[3][0] = -glm::dot(u, position);
    m_viewMatrix[3][1] = -glm::dot(v, position);
    m_viewMatrix[3][2] = -glm::dot(w, position);

    m_inverseViewMatrix = glm::mat4{1.f};
    m_inverseViewMatrix[0][0] = u.x;
    m_inverseViewMatrix[0][1] = u.y;
    m_inverseViewMatrix[0][2] = u.z;
    m_inverseViewMatrix[1][0] = v.x;
    m_inverseViewMatrix[1][1] = v.y;
    m_inverseViewMatrix[1][2] = v.z;
    m_inverseViewMatrix[2][0] = w.x;
    m_inverseViewMatrix[2][1] = w.y;
    m_inverseViewMatrix[2][2] = w.z;
    m_inverseViewMatrix[3][0] = position.x;
    m_inverseViewMatrix[3][1] = position.y;
    m_inverseViewMatrix[3][2] = position.z;
}

// CameraController
CameraController::CameraController(float moveSpeed, float lookSpeed)
    : m_moveSpeed(moveSpeed), m_lookSpeed(lookSpeed) {}

void CameraController::moveInPlaneXZ(GLFWwindow* window, float dt, glm::vec3& position, glm::vec3& rotation) {
    glm::vec3 rotate{0};
    if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) rotate.y += 1.f;
    if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) rotate.y -= 1.f;
    if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) rotate.x += 1.f;
    if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) rotate.x -= 1.f;

    if (glm::dot(rotate, rotate) > std::numeric_limits<float>::epsilon()) {
        rotation += m_lookSpeed * dt * glm::normalize(rotate);
    }

    rotation.x = glm::clamp(rotation.x, -1.5f, 1.5f);
    rotation.y = glm::mod(rotation.y, glm::two_pi<float>());

    float yaw = rotation.y;
    const glm::vec3 forwardDir{sin(yaw), 0.f, cos(yaw)};
    const glm::vec3 rightDir{forwardDir.z, 0.f, -forwardDir.x};
    const glm::vec3 upDir{0.f, 1.f, 0.f};

    glm::vec3 moveDir{0.f};
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) moveDir += forwardDir;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) moveDir -= forwardDir;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) moveDir += rightDir;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) moveDir -= rightDir;
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) moveDir += upDir;
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) moveDir -= upDir;

    if (glm::dot(moveDir, moveDir) > std::numeric_limits<float>::epsilon()) {
        position += m_moveSpeed * dt * glm::normalize(moveDir);
    }
}

void CameraController::processMouseMovement(float xoffset, float yoffset, glm::vec3& rotation) {
    rotation.y += xoffset * m_lookSpeed * 0.01f;
    rotation.x -= yoffset * m_lookSpeed * 0.01f;

    rotation.x = glm::clamp(rotation.x, -1.5f, 1.5f);
    rotation.y = glm::mod(rotation.y, glm::two_pi<float>());
}

void CameraController::processScroll(float yoffset, float& distance) {
    distance -= yoffset * 0.5f;
    distance = glm::clamp(distance, 0.1f, 100.0f);
}

// OrbitCameraController
OrbitCameraController::OrbitCameraController(float distance, float rotationSpeed, float zoomSpeed)
    : m_distance(distance), m_rotationSpeed(rotationSpeed), m_zoomSpeed(zoomSpeed) {}

void OrbitCameraController::update(Camera& camera) {
    glm::vec3 position = getPosition();
    camera.setViewTarget(position, m_target, glm::vec3(0.0f, 1.0f, 0.0f));
}

void OrbitCameraController::processMouseMovement(float xoffset, float yoffset) {
    // Standard FPS direction: cursor-right rotates the camera to the
    // right (world appears to slide left). Callers that prefer the
    // "grab and pan" convention (e.g. LMB orbit) should negate xoffset
    // before passing it in.
    m_yaw += xoffset * m_rotationSpeed;
    m_pitch -= yoffset * m_rotationSpeed;

    m_pitch = glm::clamp(m_pitch, m_minPitch, m_maxPitch);
}

void OrbitCameraController::processScroll(float yoffset) {
    m_distance -= yoffset * m_zoomSpeed;
    m_distance = glm::clamp(m_distance, m_minDistance, m_maxDistance);
}

void OrbitCameraController::setPosition(const glm::vec3& position) {
    const glm::vec3 d = position - m_target;
    const float dist = glm::length(d);
    if (dist < 1e-6f) {
        return;
    }

    m_distance = glm::clamp(dist, m_minDistance, m_maxDistance);

    const float pitchRad = std::asin(glm::clamp(d.y / m_distance, -1.0f, 1.0f));
    const float yawRad = std::atan2(d.x, d.z);

    m_pitch = glm::clamp(glm::degrees(pitchRad), m_minPitch, m_maxPitch);
    m_yaw = glm::degrees(yawRad);
}

glm::vec3 OrbitCameraController::getPosition() const {
    float pitchRad = glm::radians(m_pitch);
    float yawRad = glm::radians(m_yaw);

    glm::vec3 position;
    position.x = m_target.x + m_distance * cos(pitchRad) * sin(yawRad);
    position.y = m_target.y + m_distance * sin(pitchRad);
    position.z = m_target.z + m_distance * cos(pitchRad) * cos(yawRad);

    return position;
}

} // namespace vkgltf
