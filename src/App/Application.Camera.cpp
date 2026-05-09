#include "App/Application.h"

#include <GLFW/glfw3.h>
#include <imgui.h>

#include <algorithm>

namespace vkgltf {

void Application::updateCamera(float deltaTime) {
    if (ImGui::GetIO().WantCaptureKeyboard) {
        m_cameraController.update(m_camera);
        return;
    }

    GLFWwindow* window = m_window->getHandle();
    const bool altDown = (glfwGetKey(window, GLFW_KEY_LEFT_ALT) == GLFW_PRESS) ||
                         (glfwGetKey(window, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS);
    // UE-style: RMB-held unlocks WASD/QE fly-through. Keep the Alt
    // gate as an equivalent alternative for the existing habit, and
    // treat the persistent Move-mode toggle the same way. On top of
    // that, selection state: with no model selected there is nothing
    // the WASD keys could conflict with, so fly is unconditional.
    const bool flyKeysActive = (!m_selectedModel || altDown || m_rmbCameraActive || m_moveMode);

    bool changed = false;
    if (flyKeysActive && !m_modalTransformActive) {
        const float moveMul = std::max(0.0f, m_cameraMoveSpeedMul);
        const float lookMul = std::max(0.0f, m_cameraLookSpeedMul);
        float moveSpeed = std::max(0.25f, m_cameraController.getDistance() * 0.5f) * moveMul;
        float rotSpeedDeg = 90.0f * lookMul;
        float zoomSpeed = std::max(0.25f, m_cameraController.getDistance() * 0.8f) * moveMul;

        const bool shiftDown = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ||
                               (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
        if (shiftDown) {
            moveSpeed *= 3.0f;
            rotSpeedDeg *= 2.0f;
            zoomSpeed *= 3.0f;
        }

        const glm::vec3 target = m_cameraController.getTarget();
        glm::vec3 pos = m_cameraController.getPosition();
        glm::vec3 forward = target - pos;
        if (glm::length(forward) > 1e-6f) {
            forward = glm::normalize(forward);
        } else {
            forward = glm::vec3(0.0f, 0.0f, -1.0f);
        }

        const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
        glm::vec3 right = glm::cross(forward, worldUp);
        if (glm::length(right) > 1e-6f) {
            right = glm::normalize(right);
        } else {
            right = glm::vec3(1.0f, 0.0f, 0.0f);
        }
        glm::vec3 up = glm::cross(right, forward);
        if (glm::length(up) > 1e-6f) {
            up = glm::normalize(up);
        } else {
            up = worldUp;
        }

        glm::vec3 move{0.0f};
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) move += forward;
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) move -= forward;
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) move += right;
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) move -= right;
        if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) move += worldUp;
        if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) move -= worldUp;
        if (glm::length(move) > 1e-6f) {
            const glm::vec3 delta = glm::normalize(move) * (moveSpeed * deltaTime);
            m_cameraController.setTarget(target + delta);
            changed = true;
        }

        float yaw = m_cameraController.getYaw();
        float pitch = m_cameraController.getPitch();
        bool rotChanged = false;
        // Keyboard arrows rotate the camera in FPS convention (LEFT
        // = camera turns left, UP = camera looks up). With the orbit
        // math + first-person shift, "turn left" means yaw += (camera
        // walks CW around target so its forward rotates CCW), and
        // "look up" means pitch -= (camera drops below target so its
        // forward tilts up).
        if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) {
            yaw += rotSpeedDeg * deltaTime;
            rotChanged = true;
        }
        if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) {
            yaw -= rotSpeedDeg * deltaTime;
            rotChanged = true;
        }
        if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) {
            pitch -= rotSpeedDeg * deltaTime;
            rotChanged = true;
        }
        if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) {
            pitch += rotSpeedDeg * deltaTime;
            rotChanged = true;
        }
        if (rotChanged) {
            // First-person look for keyboard arrows: rotate in place
            // by compensating with a target shift, matching the RMB
            // drag behaviour so the two input paths feel identical.
            const glm::vec3 posBefore = m_cameraController.getPosition();
            m_cameraController.setRotation(yaw, pitch);
            const glm::vec3 posAfter = m_cameraController.getPosition();
            const glm::vec3 target = m_cameraController.getTarget();
            m_cameraController.setTarget(target + (posBefore - posAfter));
            changed = true;
        }

        float distance = m_cameraController.getDistance();
        const bool zoomIn = (glfwGetKey(window, GLFW_KEY_KP_ADD) == GLFW_PRESS) ||
                            (glfwGetKey(window, GLFW_KEY_EQUAL) == GLFW_PRESS);
        const bool zoomOut = (glfwGetKey(window, GLFW_KEY_KP_SUBTRACT) == GLFW_PRESS) ||
                             (glfwGetKey(window, GLFW_KEY_MINUS) == GLFW_PRESS);
        if (zoomIn) {
            distance -= zoomSpeed * deltaTime;
            m_cameraController.setDistance(distance);
            changed = true;
        }
        if (zoomOut) {
            distance += zoomSpeed * deltaTime;
            m_cameraController.setDistance(distance);
            changed = true;
        }
    }

    m_cameraController.update(m_camera);
}

} // namespace vkgltf
