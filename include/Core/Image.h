#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"

#include <array>
#include <vector>

namespace vkgltf {

class Image {
public:
    struct PreparedCubemapData {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layerCount = 6;
        bool hdr = false;
        std::vector<unsigned char> ldrPixels;
        std::vector<float> hdrPixels;
    };

    Image(VulkanContext& context, uint32_t width, uint32_t height, uint32_t mipLevels,
          VkSampleCountFlagBits numSamples, VkFormat format, VkImageTiling tiling,
          VkImageUsageFlags usage, VkMemoryPropertyFlags properties,
          VkImageAspectFlags aspectFlags = VK_IMAGE_ASPECT_COLOR_BIT,
          VkImageCreateFlags flags = 0,
          uint32_t arrayLayers = 1,
          VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D);
    ~Image();

    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    Image(Image&& other) noexcept;
    Image& operator=(Image&& other) noexcept;

    VkImage getImage() const { return m_image; }
    VkImageView getImageView() const { return m_imageView; }
    VkDeviceMemory getMemory() const { return m_memory; }
    VkFormat getFormat() const { return m_format; }
    uint32_t getWidth() const { return m_width; }
    uint32_t getHeight() const { return m_height; }
    uint32_t getMipLevels() const { return m_mipLevels; }
    uint32_t getLayerCount() const { return m_layerCount; }

    void transitionLayout(VkImageLayout oldLayout, VkImageLayout newLayout);
    void copyFromBuffer(VkBuffer buffer);
    void generateMipmaps();

    static std::unique_ptr<Image> createTextureImage(VulkanContext& context, const std::string& filepath, bool generateMipmaps = true);
    static std::unique_ptr<Image> createTextureImageWithFormat(VulkanContext& context, const std::string& filepath, VkFormat format,
                                                               bool generateMipmaps = true);
    static std::unique_ptr<Image> createPanoramaTextureImage(VulkanContext& context, const std::string& filepath);
    static std::unique_ptr<Image> createTextureImageFromMemory(VulkanContext& context, const unsigned char* pixels, 
                                                                uint32_t width, uint32_t height, uint32_t channels,
                                                                bool generateMipmaps = true);
    static std::unique_ptr<Image> createTextureImageFromMemoryWithFormat(VulkanContext& context, const unsigned char* pixels,
                                                                         uint32_t width, uint32_t height, uint32_t channels,
                                                                         VkFormat format, bool generateMipmaps = true);
    static PreparedCubemapData prepareCubeMapDataFromEquirectangular(const std::string& filepath,
                                                                     uint32_t faceSize = 0);
    static std::unique_ptr<Image> createCubeMapImageFromPreparedData(VulkanContext& context,
                                                                     const PreparedCubemapData& data,
                                                                     bool generateMipmaps = true);
    static std::unique_ptr<Image> createCubeMapImageFromEquirectangular(VulkanContext& context, const std::string& filepath,
                                                                        uint32_t faceSize = 0, bool generateMipmaps = true);
    static std::unique_ptr<Image> createCubeMapImage(VulkanContext& context, const std::vector<std::string>& faces);
    static std::unique_ptr<Image> createCubeMapImage(VulkanContext& context, const std::vector<std::string>& faces,
                                                     const std::array<int, 6>& rotations, bool generateMipmaps = true);
    static std::unique_ptr<Image> createStorageImage(VulkanContext& context, uint32_t width, uint32_t height, VkFormat format);

private:
    VulkanContext& m_context;
    VkImage m_image = VK_NULL_HANDLE;
    VkImageView m_imageView = VK_NULL_HANDLE;
    VkDeviceMemory m_memory = VK_NULL_HANDLE;
    VkFormat m_format;
    uint32_t m_width;
    uint32_t m_height;
    uint32_t m_mipLevels;
    VkImageAspectFlags m_aspectFlags;
    uint32_t m_layerCount = 1;
};

class Sampler {
public:
    Sampler(VulkanContext& context, VkFilter magFilter = VK_FILTER_LINEAR,
            VkFilter minFilter = VK_FILTER_LINEAR,
            VkSamplerAddressMode addressMode = VK_SAMPLER_ADDRESS_MODE_REPEAT,
            float maxAnisotropy = 16.0f, uint32_t mipLevels = 1);
    ~Sampler();

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    VkSampler getSampler() const { return m_sampler; }

private:
    VulkanContext& m_context;
    VkSampler m_sampler = VK_NULL_HANDLE;
};

} // namespace vkgltf
