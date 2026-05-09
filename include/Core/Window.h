#pragma once

#include "Core/Common.h"
#include <functional>

namespace vkgltf {

class Window {
public:
    Window(uint32_t width, uint32_t height, const std::string& title);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    bool shouldClose() const { return glfwWindowShouldClose(m_window); }
    void pollEvents() { glfwPollEvents(); }
    
    GLFWwindow* getHandle() const { return m_window; }
    VkExtent2D getExtent() const { return {m_width, m_height}; }
    uint32_t getWidth() const { return m_width; }
    uint32_t getHeight() const { return m_height; }
    VkExtent2D getWindowExtent() const { return {m_windowWidth, m_windowHeight}; }
    uint32_t getWindowWidth() const { return m_windowWidth; }
    uint32_t getWindowHeight() const { return m_windowHeight; }
    bool wasResized() const { return m_framebufferResized; }
    void resetResizedFlag() { m_framebufferResized = false; }
    float getAspectRatio() const { return static_cast<float>(m_width) / static_cast<float>(m_height); }

    void createSurface(VkInstance instance, VkSurfaceKHR* surface);

    using KeyCallback = std::function<void(int key, int action, int mods)>;
    using MouseButtonCallback = std::function<void(int button, int action, int mods)>;
    using CursorPosCallback = std::function<void(double xpos, double ypos)>;
    using ScrollCallback = std::function<void(double xoffset, double yoffset)>;

    void setKeyCallback(KeyCallback callback) { m_keyCallback = callback; }
    void setMouseButtonCallback(MouseButtonCallback callback) { m_mouseButtonCallback = callback; }
    void setCursorPosCallback(CursorPosCallback callback) { m_cursorPosCallback = callback; }
    void setScrollCallback(ScrollCallback callback) { m_scrollCallback = callback; }

    void setCursorMode(int mode) { glfwSetInputMode(m_window, GLFW_CURSOR, mode); }
    bool isKeyPressed(int key) const { return glfwGetKey(m_window, key) == GLFW_PRESS; }
    bool isMouseButtonPressed(int button) const { return glfwGetMouseButton(m_window, button) == GLFW_PRESS; }
    void getCursorPos(double& x, double& y) const { glfwGetCursorPos(m_window, &x, &y); }

private:
    static void framebufferResizeCallback(GLFWwindow* window, int width, int height);
    static void windowSizeCallback(GLFWwindow* window, int width, int height);
    static void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods);
    static void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods);
    static void cursorPosCallback(GLFWwindow* window, double xpos, double ypos);
    static void scrollCallback(GLFWwindow* window, double xoffset, double yoffset);

    GLFWwindow* m_window = nullptr;
    uint32_t m_width;
    uint32_t m_height;
    uint32_t m_windowWidth;
    uint32_t m_windowHeight;
    bool m_framebufferResized = false;

    KeyCallback m_keyCallback;
    MouseButtonCallback m_mouseButtonCallback;
    CursorPosCallback m_cursorPosCallback;
    ScrollCallback m_scrollCallback;
};

} // namespace vkgltf
