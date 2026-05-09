#pragma once

#include "Core/Common.h"

namespace vkgltf {

class Camera {
public:
    Camera();

    void setOrthographicProjection(float left, float right, float top, float bottom, float nearPlane, float farPlane);
    void setPerspectiveProjection(float fovY, float aspect, float nearPlane, float farPlane);

    void setViewDirection(glm::vec3 position, glm::vec3 direction, glm::vec3 up = glm::vec3(0.f, 1.f, 0.f));
    void setViewTarget(glm::vec3 position, glm::vec3 target, glm::vec3 up = glm::vec3(0.f, 1.f, 0.f));
    void setViewYXZ(glm::vec3 position, glm::vec3 rotation);

    const glm::mat4& getProjection() const { return m_projectionMatrix; }
    const glm::mat4& getView() const { return m_viewMatrix; }
    const glm::mat4& getInverseView() const { return m_inverseViewMatrix; }
    glm::vec3 getPosition() const { return glm::vec3(m_inverseViewMatrix[3]); }

    float getNear() const { return m_near; }
    float getFar() const { return m_far; }
    float getFovY() const { return m_fovY; }
    float getAspect() const { return m_aspect; }

private:
    glm::mat4 m_projectionMatrix{1.f};
    glm::mat4 m_viewMatrix{1.f};
    glm::mat4 m_inverseViewMatrix{1.f};
    float m_near = 0.1f;
    float m_far = 1000.f;
    float m_fovY = glm::radians(45.f);
    float m_aspect = 1.f;
};

class CameraController {
public:
    CameraController(float moveSpeed = 5.0f, float lookSpeed = 1.5f);

    void moveInPlaneXZ(GLFWwindow* window, float dt, glm::vec3& position, glm::vec3& rotation);
    
    void setMoveSpeed(float speed) { m_moveSpeed = speed; }
    void setLookSpeed(float speed) { m_lookSpeed = speed; }

    void processMouseMovement(float xoffset, float yoffset, glm::vec3& rotation);
    void processScroll(float yoffset, float& distance);

private:
    float m_moveSpeed;
    float m_lookSpeed;
};

class OrbitCameraController {
public:
    OrbitCameraController(float distance = 5.0f, float rotationSpeed = 0.3f, float zoomSpeed = 1.0f);

    void update(Camera& camera);
    void processMouseMovement(float xoffset, float yoffset);
    void processScroll(float yoffset);
    void setTarget(const glm::vec3& target) { m_target = target; }
    void setDistance(float distance) { m_distance = glm::clamp(distance, m_minDistance, m_maxDistance); }
    void setRotation(float yaw, float pitch) { m_yaw = yaw; m_pitch = glm::clamp(pitch, m_minPitch, m_maxPitch); }

    const glm::vec3& getTarget() const { return m_target; }
    float getYaw() const { return m_yaw; }
    float getPitch() const { return m_pitch; }
    void setPosition(const glm::vec3& position);

    glm::vec3 getPosition() const;
    float getDistance() const { return m_distance; }

private:
    glm::vec3 m_target{0.0f};
    float m_distance;
    float m_yaw = 0.0f;
    float m_pitch = 0.0f;
    float m_rotationSpeed;
    float m_zoomSpeed;
    float m_minDistance = 0.01f;
    float m_maxDistance = 10000.0f;
    float m_minPitch = -89.0f;
    float m_maxPitch = 89.0f;
};

} // namespace vkgltf
