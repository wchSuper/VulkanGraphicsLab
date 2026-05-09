#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"

namespace vkgltf {

class SwapChain {
public:
    SwapChain(VulkanContext& context, VkExtent2D windowExtent, VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT, bool preferImmediatePresentMode = false);
    SwapChain(VulkanContext& context, VkExtent2D windowExtent, std::shared_ptr<SwapChain> oldSwapChain,
              VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT, bool preferImmediatePresentMode = false);
    ~SwapChain();

    SwapChain(const SwapChain&) = delete;
    SwapChain& operator=(const SwapChain&) = delete;

    VkSwapchainKHR getSwapChain() const { return m_swapChain; }
    VkRenderPass getRenderPass() const { return m_renderPass; }
    VkFramebuffer getFramebuffer(size_t index) const { return m_framebuffers[index]; }
    VkImageView getImageView(size_t index) const { return m_imageViews[index]; }
    VkImage getImage(size_t index) const { return m_images[index]; }
    VkFormat getImageFormat() const { return m_imageFormat; }
    VkExtent2D getExtent() const { return m_extent; }
    size_t getImageCount() const { return m_images.size(); }
    float getAspectRatio() const { return static_cast<float>(m_extent.width) / static_cast<float>(m_extent.height); }

    VkSampleCountFlagBits getMsaaSamples() const { return m_msaaSamples; }

    VkPresentModeKHR getPresentMode() const { return m_presentMode; }
    const std::vector<VkPresentModeKHR>& getAvailablePresentModes() const { return m_availablePresentModes; }

    VkImage getDepthImage() const { return m_depthImage; }
    VkImageView getDepthImageView() const { return m_depthImageView; }
    VkFormat getDepthFormat() const { return m_depthFormat; }

    VkResult acquireNextImage(uint32_t* imageIndex, VkSemaphore semaphore);
    void submitDrawCommandBuffers(const VkCommandBuffer* buffers, VkSemaphore waitSemaphore, VkSemaphore signalSemaphore, VkFence fence);
    VkResult presentImage(uint32_t* imageIndex, VkSemaphore waitSemaphore);
    VkResult submitCommandBuffers(const VkCommandBuffer* buffers, uint32_t* imageIndex, 
                                   VkSemaphore waitSemaphore, VkSemaphore signalSemaphore, VkFence fence);

    bool compareSwapFormats(const SwapChain& other) const {
        return other.m_depthFormat == m_depthFormat && other.m_imageFormat == m_imageFormat;
    }

private:
    void init();
    void createSwapChain();
    void createImageViews();
    void createColorResources();
    void createDepthResources();
    void createRenderPass();
    void createFramebuffers();

    VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& availableFormats);
    VkPresentModeKHR chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& availablePresentModes);
    VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities);

    VulkanContext& m_context;
    VkExtent2D m_windowExtent;

    VkSwapchainKHR m_swapChain = VK_NULL_HANDLE;
    std::shared_ptr<SwapChain> m_oldSwapChain;

    std::vector<VkImage> m_images;
    std::vector<VkImageView> m_imageViews;
    VkFormat m_imageFormat;
    VkExtent2D m_extent;

    VkSampleCountFlagBits m_msaaSamples = VK_SAMPLE_COUNT_1_BIT;

    bool m_preferImmediatePresentMode = false;
    VkPresentModeKHR m_presentMode = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkPresentModeKHR> m_availablePresentModes;
    std::vector<VkImage> m_colorImages;
    std::vector<VkDeviceMemory> m_colorImageMemories;
    std::vector<VkImageView> m_colorImageViews;

    VkImage m_depthImage = VK_NULL_HANDLE;
    VkDeviceMemory m_depthImageMemory = VK_NULL_HANDLE;
    VkImageView m_depthImageView = VK_NULL_HANDLE;
    VkFormat m_depthFormat;

    VkRenderPass m_renderPass = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> m_framebuffers;
};

} // namespace vkgltf
