#include "Core/Window.h"

namespace vkgltf {

Window::Window(uint32_t width, uint32_t height, const std::string& title)
    : m_width(width), m_height(height), m_windowWidth(width), m_windowHeight(height) {
    if (!glfwInit()) {
        const char* desc = nullptr;
        const int err = glfwGetError(&desc);
        throw std::runtime_error(std::string("Failed to initialize GLFW")
            + (err != GLFW_NO_ERROR ? (std::string(" (glfw error ") + std::to_string(err) + ")") : "")
            + (desc ? (std::string(": ") + desc) : ""));
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

    m_window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
    if (!m_window) {
        const char* desc = nullptr;
        const int err = glfwGetError(&desc);
        glfwTerminate();
        throw std::runtime_error(std::string("Failed to create GLFW window")
            + (err != GLFW_NO_ERROR ? (std::string(" (glfw error ") + std::to_string(err) + ")") : "")
            + (desc ? (std::string(": ") + desc) : ""));
    }

    int winW = 0;
    int winH = 0;
    glfwGetWindowSize(m_window, &winW, &winH);
    if (winW > 0 && winH > 0) {
        m_windowWidth = static_cast<uint32_t>(winW);
        m_windowHeight = static_cast<uint32_t>(winH);
    }
    int fbW = 0;
    int fbH = 0;
    glfwGetFramebufferSize(m_window, &fbW, &fbH);
    if (fbW > 0 && fbH > 0) {
        m_width = static_cast<uint32_t>(fbW);
        m_height = static_cast<uint32_t>(fbH);
    }
    glfwSetWindowUserPointer(m_window, this);
    glfwSetFramebufferSizeCallback(m_window, framebufferResizeCallback);
    glfwSetWindowSizeCallback(m_window, windowSizeCallback);
    glfwSetKeyCallback(m_window, keyCallback);
    glfwSetMouseButtonCallback(m_window, mouseButtonCallback);
    glfwSetCursorPosCallback(m_window, cursorPosCallback);
    glfwSetScrollCallback(m_window, scrollCallback);
}

Window::~Window() {
    if (m_window) {
        glfwDestroyWindow(m_window);
        m_window = nullptr;
    }
    glfwTerminate();
}

void Window::createSurface(VkInstance instance, VkSurfaceKHR* surface) {
    if (glfwCreateWindowSurface(instance, m_window, nullptr, surface) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create window surface!");
    }
}

void Window::framebufferResizeCallback(GLFWwindow* window, int width, int height) {
    auto app = reinterpret_cast<Window*>(glfwGetWindowUserPointer(window));
    app->m_framebufferResized = true;
    app->m_width = static_cast<uint32_t>(width);
    app->m_height = static_cast<uint32_t>(height);
}

void Window::windowSizeCallback(GLFWwindow* window, int width, int height) {
    auto app = reinterpret_cast<Window*>(glfwGetWindowUserPointer(window));
    app->m_windowWidth = static_cast<uint32_t>(width);
    app->m_windowHeight = static_cast<uint32_t>(height);
}

void Window::keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    auto app = reinterpret_cast<Window*>(glfwGetWindowUserPointer(window));
    if (app->m_keyCallback) {
        app->m_keyCallback(key, action, mods);
    }
}

void Window::mouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
    auto app = reinterpret_cast<Window*>(glfwGetWindowUserPointer(window));
    if (app->m_mouseButtonCallback) {
        app->m_mouseButtonCallback(button, action, mods);
    }
}

void Window::cursorPosCallback(GLFWwindow* window, double xpos, double ypos) {
    auto app = reinterpret_cast<Window*>(glfwGetWindowUserPointer(window));
    if (app->m_cursorPosCallback) {
        app->m_cursorPosCallback(xpos, ypos);
    }
}

void Window::scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
    auto app = reinterpret_cast<Window*>(glfwGetWindowUserPointer(window));
    if (app->m_scrollCallback) {
        app->m_scrollCallback(xoffset, yoffset);
    }
}

} // namespace vkgltf
