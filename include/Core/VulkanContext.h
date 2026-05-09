#pragma once

#include "Core/Common.h"
#include "Core/Window.h"

#include <mutex>
#include <unordered_map>

namespace vkgltf {

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;
    std::optional<uint32_t> computeFamily;

    bool isComplete() const {
        return graphicsFamily.has_value() && presentFamily.has_value();
    }
};

struct SwapChainSupportDetails {
    VkSurfaceCapabilitiesKHR capabilities;
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR> presentModes;
};

class VulkanContext {
public:
    VulkanContext(Window& window, bool enableValidation = true, bool enableRayTracing = true);
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    VkInstance getInstance() const { return m_instance; }
    VkPhysicalDevice getPhysicalDevice() const { return m_physicalDevice; }
    VkDevice getDevice() const { return m_device; }
    VkSurfaceKHR getSurface() const { return m_surface; }
    VkQueue getGraphicsQueue() const { return m_graphicsQueue; }
    VkQueue getPresentQueue() const { return m_presentQueue; }
    VkQueue getComputeQueue() const { return m_computeQueue; }
    VkCommandPool getCommandPool() const { return m_commandPool; }
    QueueFamilyIndices getQueueFamilyIndices() const { return m_queueFamilyIndices; }
    
    VkPhysicalDeviceProperties getDeviceProperties() const { return m_deviceProperties; }
    VkPhysicalDeviceFeatures getDeviceFeatures() const { return m_deviceFeatures; }
    VkPhysicalDeviceMemoryProperties getMemoryProperties() const { return m_memoryProperties; }
    
    bool isRayTracingSupported() const { return m_rayTracingSupported; }
    bool isShaderAtomicFloatSupported() const { return m_shaderAtomicFloatSupported; }
    bool isDrawIndirectCountSupported() const { return m_drawIndirectCountSupported; }
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR getRayTracingProperties() const { return m_rayTracingProperties; }
    VkPhysicalDeviceAccelerationStructureFeaturesKHR getAccelerationStructureFeatures() const { return m_accelerationStructureFeatures; }

    SwapChainSupportDetails querySwapChainSupport() const;
    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) const;
    VkFormat findSupportedFormat(const std::vector<VkFormat>& candidates, VkImageTiling tiling, VkFormatFeatureFlags features) const;
    VkFormat findDepthFormat() const;

    VkCommandBuffer beginSingleTimeCommands() const;
    void endSingleTimeCommands(VkCommandBuffer commandBuffer) const;
    void submitQueue(VkQueue queue, const VkSubmitInfo& submitInfo, VkFence fence) const;
    VkResult presentQueue(const VkPresentInfoKHR& presentInfo) const;
    void waitQueueIdle(VkQueue queue) const;

    void waitIdle() const { vkDeviceWaitIdle(m_device); }

private:
    void createInstance();
    void setupDebugMessenger();
    void createSurface();
    void pickPhysicalDevice();
    void createLogicalDevice();
    void createCommandPool();

    bool checkValidationLayerSupport();
    std::vector<const char*> getRequiredExtensions();
    bool isDeviceSuitable(VkPhysicalDevice device);
    bool checkDeviceExtensionSupport(VkPhysicalDevice device);
    QueueFamilyIndices findQueueFamilies(VkPhysicalDevice device);
    int rateDeviceSuitability(VkPhysicalDevice device);

    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
        VkDebugUtilsMessageTypeFlagsEXT messageType,
        const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
        void* pUserData);

    Window& m_window;
    bool m_enableValidation;
    bool m_enableRayTracing;
    bool m_rayTracingSupported = false;
    bool m_shaderAtomicFloatSupported = false;
    bool m_drawIndirectCountSupported = false;

    VkInstance m_instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_graphicsQueue = VK_NULL_HANDLE;
    VkQueue m_presentQueue = VK_NULL_HANDLE;
    VkQueue m_computeQueue = VK_NULL_HANDLE;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    mutable std::mutex m_queueMutex;
    mutable std::mutex m_singleTimeCommandPoolMutex;
    mutable std::unordered_map<VkCommandBuffer, VkCommandPool> m_singleTimeCommandPools;

    QueueFamilyIndices m_queueFamilyIndices;
    VkPhysicalDeviceProperties m_deviceProperties{};
    VkPhysicalDeviceFeatures m_deviceFeatures{};
    VkPhysicalDeviceMemoryProperties m_memoryProperties{};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR m_rayTracingProperties{};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR m_accelerationStructureFeatures{};

    const std::vector<const char*> m_validationLayers = {
        "VK_LAYER_KHRONOS_validation"
    };

    std::vector<const char*> m_deviceExtensions = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME
    };

    const std::vector<const char*> m_rayTracingExtensions = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
        VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME,
        VK_KHR_SPIRV_1_4_EXTENSION_NAME,
        VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME
    };
};

} // namespace vkgltf
