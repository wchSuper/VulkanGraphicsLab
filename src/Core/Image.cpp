#include "Core/Image.h"
#include "Core/Buffer.h"
#include "Core/Descriptors.h"
#include "Core/Pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstring>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace vkgltf {

namespace {

template <typename T>
std::vector<T> rotateFaceCopy(const T* src, int w, int h, int rotSteps) {
    rotSteps = ((rotSteps % 4) + 4) % 4;
    const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h) * 4;

    std::vector<T> out;
    out.resize(count);

    if (rotSteps == 0) {
        std::memcpy(out.data(), src, count * sizeof(T));
        return out;
    }

    if ((rotSteps == 1 || rotSteps == 3) && w != h) {
        throw std::runtime_error("Cubemap face rotation 90/270 requires square faces");
    }

    const int n = w;

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int sx = x;
            int sy = y;

            if (rotSteps == 1) {
                sx = y;
                sy = n - 1 - x;
            } else if (rotSteps == 2) {
                sx = w - 1 - x;
                sy = h - 1 - y;
            } else if (rotSteps == 3) {
                sx = n - 1 - y;
                sy = x;
            }

            const size_t dstIdx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4;
            const size_t srcIdx = (static_cast<size_t>(sy) * static_cast<size_t>(w) + static_cast<size_t>(sx)) * 4;
            std::memcpy(out.data() + dstIdx, src + srcIdx, 4 * sizeof(T));
        }
    }

    return out;
}

glm::vec3 cubemapDirection(uint32_t faceIndex, float u, float v) {
    switch (faceIndex) {
        case 0u: return glm::normalize(glm::vec3( 1.0f, -v,   -u));
        case 1u: return glm::normalize(glm::vec3(-1.0f, -v,    u));
        case 2u: return glm::normalize(glm::vec3(   u,  1.0f,  v));
        case 3u: return glm::normalize(glm::vec3(   u, -1.0f, -v));
        case 4u: return glm::normalize(glm::vec3(   u, -v,   1.0f));
        default: return glm::normalize(glm::vec3(  -u, -v,  -1.0f));
    }
}

glm::vec2 fluidX3dPanoramaUv(const glm::vec3& dirWorld) {
    constexpr float pi = 3.14159265358979323846f;
    constexpr float invPi = 1.0f / pi;
    constexpr float invTau = 0.5f / pi;
    glm::vec3 d = glm::normalize(glm::vec3(dirWorld.x, dirWorld.z, dirWorld.y));
    float u = std::atan2(d.x, d.y) * invTau + 0.5f;
    float v = 0.5f - std::asin(std::clamp(d.z, -1.0f, 1.0f)) * invPi;
    u -= std::floor(u);
    v = std::clamp(v, 0.0f, 1.0f);
    return glm::vec2(u, v);
}

glm::vec4 samplePanoramaBilinear(const float* pixels, int width, int height, const glm::vec2& uv) {
    const float x = uv.x * static_cast<float>(width);
    const float y = uv.y * static_cast<float>(height - 1);
    const int x0 = static_cast<int>(std::floor(x)) % width;
    const int x1 = (x0 + 1) % width;
    const int y0 = std::clamp(static_cast<int>(std::floor(y)), 0, height - 1);
    const int y1 = std::min(y0 + 1, height - 1);
    const float tx = x - std::floor(x);
    const float ty = y - std::floor(y);

    auto sampleAt = [&](int sx, int sy) {
        const size_t idx = (static_cast<size_t>(sy) * static_cast<size_t>(width) + static_cast<size_t>(sx)) * 4;
        return glm::vec4(pixels[idx + 0], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]);
    };

    const glm::vec4 c00 = sampleAt(x0, y0);
    const glm::vec4 c10 = sampleAt(x1, y0);
    const glm::vec4 c01 = sampleAt(x0, y1);
    const glm::vec4 c11 = sampleAt(x1, y1);
    const glm::vec4 cx0 = glm::mix(c00, c10, tx);
    const glm::vec4 cx1 = glm::mix(c01, c11, tx);
    return glm::mix(cx0, cx1, ty);
}

glm::vec4 samplePanoramaBilinear(const stbi_uc* pixels, int width, int height, const glm::vec2& uv) {
    const float x = uv.x * static_cast<float>(width);
    const float y = uv.y * static_cast<float>(height - 1);
    const int x0 = static_cast<int>(std::floor(x)) % width;
    const int x1 = (x0 + 1) % width;
    const int y0 = std::clamp(static_cast<int>(std::floor(y)), 0, height - 1);
    const int y1 = std::min(y0 + 1, height - 1);
    const float tx = x - std::floor(x);
    const float ty = y - std::floor(y);

    auto sampleAt = [&](int sx, int sy) {
        const size_t idx = (static_cast<size_t>(sy) * static_cast<size_t>(width) + static_cast<size_t>(sx)) * 4;
        return glm::vec4(
            static_cast<float>(pixels[idx + 0]),
            static_cast<float>(pixels[idx + 1]),
            static_cast<float>(pixels[idx + 2]),
            static_cast<float>(pixels[idx + 3]));
    };

    const glm::vec4 c00 = sampleAt(x0, y0);
    const glm::vec4 c10 = sampleAt(x1, y0);
    const glm::vec4 c01 = sampleAt(x0, y1);
    const glm::vec4 c11 = sampleAt(x1, y1);
    const glm::vec4 cx0 = glm::mix(c00, c10, tx);
    const glm::vec4 cx1 = glm::mix(c01, c11, tx);
    return glm::mix(cx0, cx1, ty);
}

uint32_t computeCubemapMipLevels(VulkanContext& context, uint32_t width, uint32_t height, bool hdr, bool& generateMipmaps) {
    uint32_t mipLevels = 1u;
    if (!generateMipmaps) {
        return mipLevels;
    }

    const VkFormat targetFormat = hdr ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R8G8B8A8_SRGB;
    VkFormatProperties formatProperties{};
    vkGetPhysicalDeviceFormatProperties(context.getPhysicalDevice(), targetFormat, &formatProperties);
    const bool supportsLinearBlit = (formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
    if (!supportsLinearBlit) {
        generateMipmaps = false;
        return mipLevels;
    }

    const uint32_t maxDim = std::max(width, height);
    mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(maxDim, 1u)))) + 1u;
    return mipLevels;
}

std::unique_ptr<Image> createFloatTextureImageFromMemoryWithFormat(VulkanContext& context,
                                                                   const float* pixels,
                                                                   uint32_t width,
                                                                   uint32_t height,
                                                                   VkFormat format,
                                                                   bool generateMips) {
    const VkDeviceSize imageSize = static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4ull * sizeof(float);

    uint32_t mipLevels = 1u;
    if (generateMips) {
        VkFormatProperties formatProperties{};
        vkGetPhysicalDeviceFormatProperties(context.getPhysicalDevice(), format, &formatProperties);
        const bool supportsLinearBlit = (formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        if (supportsLinearBlit) {
            mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1u;
        } else {
            generateMips = false;
        }
    }

    auto stagingBuffer = Buffer::createStagingBuffer(context, imageSize, pixels);

    auto image = std::make_unique<Image>(context, width, height, mipLevels, VK_SAMPLE_COUNT_1_BIT,
        format, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    image->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    image->copyFromBuffer(stagingBuffer->getBuffer());

    if (generateMips && mipLevels > 1u) {
        image->generateMipmaps();
    } else {
        image->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    return image;
}

std::unique_ptr<Image> loadPanoramaTextureImage(VulkanContext& context, const std::string& filepath, bool hdr) {
    if (!hdr) {
        return Image::createTextureImageWithFormat(context, filepath, VK_FORMAT_R8G8B8A8_SRGB, false);
    }

    int texWidth = 0;
    int texHeight = 0;
    int texChannels = 0;
    float* pixels = stbi_loadf(filepath.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
    if (!pixels) {
        throw std::runtime_error("Failed to load HDR panorama: " + filepath);
    }

    auto image = createFloatTextureImageFromMemoryWithFormat(context, pixels,
                                                             static_cast<uint32_t>(texWidth),
                                                             static_cast<uint32_t>(texHeight),
                                                             VK_FORMAT_R32G32B32A32_SFLOAT, false);
    stbi_image_free(pixels);
    return image;
}

VkImageView createTemporaryImageView(VulkanContext& context,
                                     VkImage image,
                                     VkFormat format,
                                     VkImageAspectFlags aspectMask,
                                     uint32_t baseMipLevel,
                                     uint32_t levelCount,
                                     uint32_t baseArrayLayer,
                                     uint32_t layerCount,
                                     VkImageViewType viewType) {
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = image;
    viewInfo.viewType = viewType;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = aspectMask;
    viewInfo.subresourceRange.baseMipLevel = baseMipLevel;
    viewInfo.subresourceRange.levelCount = levelCount;
    viewInfo.subresourceRange.baseArrayLayer = baseArrayLayer;
    viewInfo.subresourceRange.layerCount = layerCount;

    VkImageView imageView = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(context.getDevice(), &viewInfo, nullptr, &imageView));
    return imageView;
}

std::unique_ptr<Image> createCubeMapImageFromEquirectangularGpu(VulkanContext& context,
                                                                const std::string& filepath,
                                                                uint32_t faceSize,
                                                                bool hdr,
                                                                bool generateMipmaps) {
    const VkFormat targetFormat = hdr ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R8G8B8A8_SRGB;
    uint32_t mipLevels = computeCubemapMipLevels(context, faceSize, faceSize, hdr, generateMipmaps);

    auto panoramaImage = loadPanoramaTextureImage(context, filepath, hdr);
    Sampler panoramaSampler(context, VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f,
                            std::max(1u, panoramaImage->getMipLevels()));

    auto cubemap = std::make_unique<Image>(
        context,
        faceSize,
        faceSize,
        mipLevels,
        VK_SAMPLE_COUNT_1_BIT,
        targetFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        6u,
        VK_IMAGE_VIEW_TYPE_CUBE);

    cubemap->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    auto descriptorPool = DescriptorPool::Builder(context)
        .setMaxSets(1)
        .addPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1)
        .build();

    auto descriptorSetLayout = DescriptorSetLayout::Builder(context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();

    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkRenderPass renderPass = VK_NULL_HANDLE;

    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(int32_t);

    VkDescriptorSetLayout setLayouts[] = { descriptorSetLayout->getDescriptorSetLayout() };
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = setLayouts;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
    VK_CHECK(vkCreatePipelineLayout(context.getDevice(), &pipelineLayoutInfo, nullptr, &pipelineLayout));

    VkAttachmentDescription colorAttachment{};
    colorAttachment.format = targetFormat;
    colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    colorAttachment.initialLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    colorAttachment.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    VkAttachmentReference colorAttachmentRef{};
    colorAttachmentRef.attachment = 0;
    colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorAttachmentRef;

    VkSubpassDependency dependencies[2]{};
    dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[0].dstSubpass = 0;
    dependencies[0].srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dependencies[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    dependencies[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    dependencies[1].srcSubpass = 0;
    dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

    VkRenderPassCreateInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    renderPassInfo.attachmentCount = 1;
    renderPassInfo.pAttachments = &colorAttachment;
    renderPassInfo.subpassCount = 1;
    renderPassInfo.pSubpasses = &subpass;
    renderPassInfo.dependencyCount = 2;
    renderPassInfo.pDependencies = dependencies;
    VK_CHECK(vkCreateRenderPass(context.getDevice(), &renderPassInfo, nullptr, &renderPass));

    PipelineConfigInfo pipelineConfig{};
    Pipeline::defaultPipelineConfigInfo(pipelineConfig);
    pipelineConfig.bindingDescriptions.clear();
    pipelineConfig.attributeDescriptions.clear();
    pipelineConfig.renderPass = renderPass;
    pipelineConfig.pipelineLayout = pipelineLayout;
    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    pipelineConfig.depthStencilInfo.depthTestEnable = VK_FALSE;
    pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;

    std::array<VkImageView, 6> faceViews{};
    std::array<VkFramebuffer, 6> framebuffers{};

    {
        Pipeline pipeline(context, "shaders/postprocess/fullscreen.vert.spv", "shaders/environment/equirect_to_cubemap.frag.spv", pipelineConfig);

        VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
        VkDescriptorImageInfo panoramaInfo{};
        panoramaInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        panoramaInfo.imageView = panoramaImage->getImageView();
        panoramaInfo.sampler = panoramaSampler.getSampler();
        DescriptorWriter(*descriptorSetLayout, *descriptorPool)
            .writeImage(0, &panoramaInfo)
            .build(descriptorSet);

        for (uint32_t face = 0; face < 6u; ++face) {
            faceViews[face] = createTemporaryImageView(context, cubemap->getImage(), targetFormat, VK_IMAGE_ASPECT_COLOR_BIT,
                                                       0u, 1u, face, 1u, VK_IMAGE_VIEW_TYPE_2D);

            VkFramebufferCreateInfo framebufferInfo{};
            framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            framebufferInfo.renderPass = renderPass;
            framebufferInfo.attachmentCount = 1;
            framebufferInfo.pAttachments = &faceViews[face];
            framebufferInfo.width = faceSize;
            framebufferInfo.height = faceSize;
            framebufferInfo.layers = 1;
            VK_CHECK(vkCreateFramebuffer(context.getDevice(), &framebufferInfo, nullptr, &framebuffers[face]));
        }

        VkCommandBuffer commandBuffer = context.beginSingleTimeCommands();

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(faceSize);
        viewport.height = static_cast<float>(faceSize);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = {faceSize, faceSize};

        for (uint32_t face = 0; face < 6u; ++face) {
            VkRenderPassBeginInfo renderPassBeginInfo{};
            renderPassBeginInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            renderPassBeginInfo.renderPass = renderPass;
            renderPassBeginInfo.framebuffer = framebuffers[face];
            renderPassBeginInfo.renderArea.offset = {0, 0};
            renderPassBeginInfo.renderArea.extent = {faceSize, faceSize};

            vkCmdBeginRenderPass(commandBuffer, &renderPassBeginInfo, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
            vkCmdSetScissor(commandBuffer, 0, 1, &scissor);
            pipeline.bind(commandBuffer);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);

            const int32_t faceIndex = static_cast<int32_t>(face);
            vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(faceIndex), &faceIndex);
            vkCmdDraw(commandBuffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(commandBuffer);
        }

        context.endSingleTimeCommands(commandBuffer);
    }

    for (uint32_t face = 0; face < 6u; ++face) {
        if (framebuffers[face] != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(context.getDevice(), framebuffers[face], nullptr);
        }
        if (faceViews[face] != VK_NULL_HANDLE) {
            vkDestroyImageView(context.getDevice(), faceViews[face], nullptr);
        }
    }

    if (renderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(context.getDevice(), renderPass, nullptr);
    }
    if (pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(context.getDevice(), pipelineLayout, nullptr);
    }

    if (generateMipmaps && mipLevels > 1u) {
        cubemap->generateMipmaps();
    } else {
        cubemap->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    return cubemap;
}

}

Image::Image(VulkanContext& context, uint32_t width, uint32_t height, uint32_t mipLevels,
             VkSampleCountFlagBits numSamples, VkFormat format, VkImageTiling tiling,
             VkImageUsageFlags usage, VkMemoryPropertyFlags properties, VkImageAspectFlags aspectFlags,
             VkImageCreateFlags flags, uint32_t arrayLayers, VkImageViewType viewType)
    : m_context(context), m_width(width), m_height(height), m_mipLevels(mipLevels),
      m_format(format), m_aspectFlags(aspectFlags), m_layerCount(arrayLayers) {
    
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.flags = flags;
    imageInfo.extent.width = width;
    imageInfo.extent.height = height;
    imageInfo.extent.depth = 1;
    imageInfo.mipLevels = mipLevels;
    imageInfo.arrayLayers = arrayLayers;
    imageInfo.format = format;
    imageInfo.tiling = tiling;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = usage;
    imageInfo.samples = numSamples;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VK_CHECK(vkCreateImage(m_context.getDevice(), &imageInfo, nullptr, &m_image));

    VkMemoryRequirements memRequirements;
    vkGetImageMemoryRequirements(m_context.getDevice(), m_image, &memRequirements);

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memRequirements.size;
    allocInfo.memoryTypeIndex = m_context.findMemoryType(memRequirements.memoryTypeBits, properties);

    VK_CHECK(vkAllocateMemory(m_context.getDevice(), &allocInfo, nullptr, &m_memory));
    vkBindImageMemory(m_context.getDevice(), m_image, m_memory, 0);

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = m_image;
    viewInfo.viewType = viewType;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = aspectFlags;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = mipLevels;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = arrayLayers;

    VK_CHECK(vkCreateImageView(m_context.getDevice(), &viewInfo, nullptr, &m_imageView));
}

Image::~Image() {
    if (m_imageView != VK_NULL_HANDLE) {
        vkDestroyImageView(m_context.getDevice(), m_imageView, nullptr);
    }
    if (m_image != VK_NULL_HANDLE) {
        vkDestroyImage(m_context.getDevice(), m_image, nullptr);
    }
    if (m_memory != VK_NULL_HANDLE) {
        vkFreeMemory(m_context.getDevice(), m_memory, nullptr);
    }
}

Image::Image(Image&& other) noexcept
    : m_context(other.m_context), m_image(other.m_image), m_imageView(other.m_imageView),
      m_memory(other.m_memory), m_format(other.m_format), m_width(other.m_width),
      m_height(other.m_height), m_mipLevels(other.m_mipLevels), m_aspectFlags(other.m_aspectFlags),
      m_layerCount(other.m_layerCount) {
    other.m_image = VK_NULL_HANDLE;
    other.m_imageView = VK_NULL_HANDLE;
    other.m_memory = VK_NULL_HANDLE;
}

Image& Image::operator=(Image&& other) noexcept {
    if (this != &other) {
        if (m_imageView != VK_NULL_HANDLE) vkDestroyImageView(m_context.getDevice(), m_imageView, nullptr);
        if (m_image != VK_NULL_HANDLE) vkDestroyImage(m_context.getDevice(), m_image, nullptr);
        if (m_memory != VK_NULL_HANDLE) vkFreeMemory(m_context.getDevice(), m_memory, nullptr);

        m_image = other.m_image;
        m_imageView = other.m_imageView;
        m_memory = other.m_memory;
        m_format = other.m_format;
        m_width = other.m_width;
        m_height = other.m_height;
        m_mipLevels = other.m_mipLevels;
        m_aspectFlags = other.m_aspectFlags;
        m_layerCount = other.m_layerCount;

        other.m_image = VK_NULL_HANDLE;
        other.m_imageView = VK_NULL_HANDLE;
        other.m_memory = VK_NULL_HANDLE;
    }
    return *this;
}

void Image::transitionLayout(VkImageLayout oldLayout, VkImageLayout newLayout) {
    VkCommandBuffer commandBuffer = m_context.beginSingleTimeCommands();

    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = m_image;
    barrier.subresourceRange.aspectMask = m_aspectFlags;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = m_mipLevels;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = m_layerCount;

    VkPipelineStageFlags sourceStage;
    VkPipelineStageFlags destinationStage;

    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        destinationStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        destinationStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        sourceStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        destinationStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && newLayout == VK_IMAGE_LAYOUT_GENERAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                              VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        destinationStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    } else {
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        sourceStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        destinationStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }

    vkCmdPipelineBarrier(commandBuffer, sourceStage, destinationStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    m_context.endSingleTimeCommands(commandBuffer);
}

void Image::copyFromBuffer(VkBuffer buffer) {
    VkCommandBuffer commandBuffer = m_context.beginSingleTimeCommands();

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = m_layerCount;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {m_width, m_height, 1};

    vkCmdCopyBufferToImage(commandBuffer, buffer, m_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    m_context.endSingleTimeCommands(commandBuffer);
}

void Image::generateMipmaps() {
    VkFormatProperties formatProperties;
    vkGetPhysicalDeviceFormatProperties(m_context.getPhysicalDevice(), m_format, &formatProperties);

    if (!(formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
        throw std::runtime_error("Texture image format does not support linear blitting!");
    }

    VkCommandBuffer commandBuffer = m_context.beginSingleTimeCommands();

    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.image = m_image;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = m_layerCount;
    barrier.subresourceRange.levelCount = 1;

    int32_t mipWidth = m_width;
    int32_t mipHeight = m_height;

    for (uint32_t i = 1; i < m_mipLevels; i++) {
        barrier.subresourceRange.baseMipLevel = i - 1;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 
                             0, 0, nullptr, 0, nullptr, 1, &barrier);

        VkImageBlit blit{};
        blit.srcOffsets[0] = {0, 0, 0};
        blit.srcOffsets[1] = {mipWidth, mipHeight, 1};
        blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        blit.srcSubresource.mipLevel = i - 1;
        blit.srcSubresource.baseArrayLayer = 0;
        blit.srcSubresource.layerCount = m_layerCount;
        blit.dstOffsets[0] = {0, 0, 0};
        blit.dstOffsets[1] = {mipWidth > 1 ? mipWidth / 2 : 1, mipHeight > 1 ? mipHeight / 2 : 1, 1};
        blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        blit.dstSubresource.mipLevel = i;
        blit.dstSubresource.baseArrayLayer = 0;
        blit.dstSubresource.layerCount = m_layerCount;

        vkCmdBlitImage(commandBuffer, m_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       m_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);

        if (mipWidth > 1) mipWidth /= 2;
        if (mipHeight > 1) mipHeight /= 2;
    }

    barrier.subresourceRange.baseMipLevel = m_mipLevels - 1;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    m_context.endSingleTimeCommands(commandBuffer);
}

std::unique_ptr<Image> Image::createTextureImage(VulkanContext& context, const std::string& filepath, bool generateMips) {
    return createTextureImageWithFormat(context, filepath, VK_FORMAT_R8G8B8A8_SRGB, generateMips);
}

std::unique_ptr<Image> Image::createPanoramaTextureImage(VulkanContext& context, const std::string& filepath) {
    const bool hdr = stbi_is_hdr(filepath.c_str()) != 0;
    return loadPanoramaTextureImage(context, filepath, hdr);
}

std::unique_ptr<Image> Image::createTextureImageWithFormat(VulkanContext& context, const std::string& filepath, VkFormat format,
                                                           bool generateMips) {
    int texWidth, texHeight, texChannels;
    stbi_uc* pixels = stbi_load(filepath.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);

    if (!pixels) {
        throw std::runtime_error("Failed to load texture image: " + filepath);
    }

    auto image = createTextureImageFromMemoryWithFormat(context, pixels,
                                                        static_cast<uint32_t>(texWidth),
                                                        static_cast<uint32_t>(texHeight),
                                                        4, format, generateMips);
    stbi_image_free(pixels);
    return image;
}

std::unique_ptr<Image> Image::createTextureImageFromMemory(VulkanContext& context, const unsigned char* pixels,
                                                            uint32_t width, uint32_t height, uint32_t channels,
                                                            bool generateMips) {
    return createTextureImageFromMemoryWithFormat(context, pixels, width, height, channels, VK_FORMAT_R8G8B8A8_SRGB, generateMips);
}

std::unique_ptr<Image> Image::createTextureImageFromMemoryWithFormat(VulkanContext& context, const unsigned char* pixels,
                                                                     uint32_t width, uint32_t height, uint32_t channels,
                                                                     VkFormat format, bool generateMips) {
    (void)channels;
    VkDeviceSize imageSize = width * height * 4;
    uint32_t mipLevels = generateMips ? static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1 : 1;

    auto stagingBuffer = Buffer::createStagingBuffer(context, imageSize, pixels);

    auto image = std::make_unique<Image>(context, width, height, mipLevels, VK_SAMPLE_COUNT_1_BIT,
        format, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    image->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    image->copyFromBuffer(stagingBuffer->getBuffer());

    if (generateMips) {
        image->generateMipmaps();
    } else {
        image->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    return image;
}

Image::PreparedCubemapData Image::prepareCubeMapDataFromEquirectangular(const std::string& filepath,
                                                                        uint32_t faceSize) {
    int panoWidth = 0;
    int panoHeight = 0;
    int panoChannels = 0;
    const bool isHdr = stbi_is_hdr(filepath.c_str()) != 0;

    if (stbi_info(filepath.c_str(), &panoWidth, &panoHeight, &panoChannels) == 0) {
        throw std::runtime_error("Failed to read panorama info: " + filepath);
    }
    if (panoWidth <= 0 || panoHeight <= 0) {
        throw std::runtime_error("Invalid panorama size: " + filepath);
    }

    const uint32_t resolvedFaceSize = faceSize > 0 ? faceSize : static_cast<uint32_t>(std::max(1, std::min(panoWidth / 4, panoHeight / 2)));

    PreparedCubemapData data;
    data.width = resolvedFaceSize;
    data.height = resolvedFaceSize;
    data.layerCount = 6u;
    data.hdr = isHdr;

    if (isHdr) {
        float* panoPixels = stbi_loadf(filepath.c_str(), &panoWidth, &panoHeight, &panoChannels, STBI_rgb_alpha);
        if (!panoPixels) {
            throw std::runtime_error("Failed to load panorama: " + filepath);
        }

        data.hdrPixels.resize(static_cast<size_t>(resolvedFaceSize) * static_cast<size_t>(resolvedFaceSize) * 4ull * data.layerCount);
        for (uint32_t face = 0; face < data.layerCount; face++) {
            for (uint32_t y = 0; y < resolvedFaceSize; y++) {
                for (uint32_t x = 0; x < resolvedFaceSize; x++) {
                    const float u = 2.0f * ((static_cast<float>(x) + 0.5f) / static_cast<float>(resolvedFaceSize)) - 1.0f;
                    const float v = 2.0f * ((static_cast<float>(y) + 0.5f) / static_cast<float>(resolvedFaceSize)) - 1.0f;
                    const glm::vec3 dir = cubemapDirection(face, u, v);
                    const glm::vec2 uv = fluidX3dPanoramaUv(dir);
                    const glm::vec4 sample = samplePanoramaBilinear(panoPixels, panoWidth, panoHeight, uv);
                    const size_t idx = ((static_cast<size_t>(face) * static_cast<size_t>(resolvedFaceSize) + static_cast<size_t>(y)) * static_cast<size_t>(resolvedFaceSize) + static_cast<size_t>(x)) * 4ull;
                    data.hdrPixels[idx + 0] = sample.r;
                    data.hdrPixels[idx + 1] = sample.g;
                    data.hdrPixels[idx + 2] = sample.b;
                    data.hdrPixels[idx + 3] = sample.a;
                }
            }
        }
        stbi_image_free(panoPixels);
        return data;
    }

    stbi_uc* panoPixels = stbi_load(filepath.c_str(), &panoWidth, &panoHeight, &panoChannels, STBI_rgb_alpha);
    if (!panoPixels) {
        throw std::runtime_error("Failed to load panorama: " + filepath);
    }

    data.ldrPixels.resize(static_cast<size_t>(resolvedFaceSize) * static_cast<size_t>(resolvedFaceSize) * 4ull * data.layerCount);
    for (uint32_t face = 0; face < data.layerCount; face++) {
        for (uint32_t y = 0; y < resolvedFaceSize; y++) {
            for (uint32_t x = 0; x < resolvedFaceSize; x++) {
                const float u = 2.0f * ((static_cast<float>(x) + 0.5f) / static_cast<float>(resolvedFaceSize)) - 1.0f;
                const float v = 2.0f * ((static_cast<float>(y) + 0.5f) / static_cast<float>(resolvedFaceSize)) - 1.0f;
                const glm::vec3 dir = cubemapDirection(face, u, v);
                const glm::vec2 uv = fluidX3dPanoramaUv(dir);
                const glm::vec4 sample = samplePanoramaBilinear(panoPixels, panoWidth, panoHeight, uv);
                const size_t idx = ((static_cast<size_t>(face) * static_cast<size_t>(resolvedFaceSize) + static_cast<size_t>(y)) * static_cast<size_t>(resolvedFaceSize) + static_cast<size_t>(x)) * 4ull;
                data.ldrPixels[idx + 0] = static_cast<stbi_uc>(std::clamp(sample.r + 0.5f, 0.0f, 255.0f));
                data.ldrPixels[idx + 1] = static_cast<stbi_uc>(std::clamp(sample.g + 0.5f, 0.0f, 255.0f));
                data.ldrPixels[idx + 2] = static_cast<stbi_uc>(std::clamp(sample.b + 0.5f, 0.0f, 255.0f));
                data.ldrPixels[idx + 3] = static_cast<stbi_uc>(std::clamp(sample.a + 0.5f, 0.0f, 255.0f));
            }
        }
    }
    stbi_image_free(panoPixels);
    return data;
}

std::unique_ptr<Image> Image::createCubeMapImageFromPreparedData(VulkanContext& context,
                                                                 const PreparedCubemapData& data,
                                                                 bool generateMipmaps) {
    if (data.width == 0 || data.height == 0 || data.layerCount == 0) {
        throw std::runtime_error("Invalid prepared cubemap data");
    }

    const size_t expectedValueCount = static_cast<size_t>(data.width) * static_cast<size_t>(data.height) * 4ull * static_cast<size_t>(data.layerCount);
    if (data.hdr) {
        if (data.hdrPixels.size() < expectedValueCount) {
            throw std::runtime_error("Prepared HDR cubemap data is incomplete");
        }
    } else {
        if (data.ldrPixels.size() < expectedValueCount) {
            throw std::runtime_error("Prepared LDR cubemap data is incomplete");
        }
    }

    uint32_t mipLevels = computeCubemapMipLevels(context, data.width, data.height, data.hdr, generateMipmaps);

    if (data.hdr) {
        const VkDeviceSize imageSize = static_cast<VkDeviceSize>(data.hdrPixels.size() * sizeof(float));
        auto stagingBuffer = Buffer::createStagingBuffer(context, imageSize, data.hdrPixels.data());
        auto image = std::make_unique<Image>(
            context,
            data.width,
            data.height,
            mipLevels,
            VK_SAMPLE_COUNT_1_BIT,
            VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            data.layerCount,
            VK_IMAGE_VIEW_TYPE_CUBE);

        image->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        image->copyFromBuffer(stagingBuffer->getBuffer());
        if (generateMipmaps && mipLevels > 1u) {
            image->generateMipmaps();
        } else {
            image->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        return image;
    }

    const VkDeviceSize imageSize = static_cast<VkDeviceSize>(data.ldrPixels.size());
    auto stagingBuffer = Buffer::createStagingBuffer(context, imageSize, data.ldrPixels.data());
    auto image = std::make_unique<Image>(
        context,
        data.width,
        data.height,
        mipLevels,
        VK_SAMPLE_COUNT_1_BIT,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        data.layerCount,
        VK_IMAGE_VIEW_TYPE_CUBE);

    image->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    image->copyFromBuffer(stagingBuffer->getBuffer());
    if (generateMipmaps && mipLevels > 1u) {
        image->generateMipmaps();
    } else {
        image->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    return image;
}

std::unique_ptr<Image> Image::createCubeMapImageFromEquirectangular(VulkanContext& context, const std::string& filepath,
                                                                    uint32_t faceSize, bool generateMipmaps) {
    int panoWidth = 0;
    int panoHeight = 0;
    int panoChannels = 0;
    const bool isHdr = stbi_is_hdr(filepath.c_str()) != 0;

    if (stbi_info(filepath.c_str(), &panoWidth, &panoHeight, &panoChannels) == 0) {
        throw std::runtime_error("Failed to read panorama info: " + filepath);
    }
    if (panoWidth <= 0 || panoHeight <= 0) {
        throw std::runtime_error("Invalid panorama size: " + filepath);
    }

    const uint32_t resolvedFaceSize = faceSize > 0 ? faceSize : static_cast<uint32_t>(std::max(1, std::min(panoWidth / 4, panoHeight / 2)));
    const VkFormat targetFormat = isHdr ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R8G8B8A8_SRGB;

    VkFormatProperties formatProperties{};
    vkGetPhysicalDeviceFormatProperties(context.getPhysicalDevice(), targetFormat, &formatProperties);
    const bool supportsColorAttachment = (formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;

    if (!supportsColorAttachment) {
        PreparedCubemapData data = prepareCubeMapDataFromEquirectangular(filepath, resolvedFaceSize);
        return createCubeMapImageFromPreparedData(context, data, generateMipmaps);
    }

    return createCubeMapImageFromEquirectangularGpu(context, filepath, resolvedFaceSize, isHdr, generateMipmaps);
}

std::unique_ptr<Image> Image::createCubeMapImage(VulkanContext& context, const std::vector<std::string>& faces) {

    std::array<int, 6> rotations{};
    rotations.fill(0);
    return createCubeMapImage(context, faces, rotations);
}

std::unique_ptr<Image> Image::createCubeMapImage(VulkanContext& context, const std::vector<std::string>& faces,
                                                 const std::array<int, 6>& rotations, bool generateMipmaps) {
    if (faces.size() != 6) {
        throw std::runtime_error("Cubemap requires exactly 6 images");
    }

    int faceWidth = 0;
    int faceHeight = 0;
    bool isHdr = false;

    for (size_t i = 0; i < faces.size(); i++) {
        const bool faceHdr = stbi_is_hdr(faces[i].c_str()) != 0;
        if (i == 0) {
            isHdr = faceHdr;
        } else if (faceHdr != isHdr) {
            throw std::runtime_error("Cubemap faces must all be HDR or all be LDR");
        }

        int w = 0;
        int h = 0;
        int comp = 0;
        if (stbi_info(faces[i].c_str(), &w, &h, &comp) == 0) {
            throw std::runtime_error("Failed to read cubemap face info: " + faces[i]);
        }

        if (i == 0) {
            faceWidth = w;
            faceHeight = h;
        } else if (w != faceWidth || h != faceHeight) {
            throw std::runtime_error("All cubemap faces must have the same dimensions");
        }
    }

    const uint32_t layerCount = 6;
    uint32_t mipLevels = 1;
    if (generateMipmaps) {
        const VkFormat targetFormat = isHdr ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R8G8B8A8_SRGB;
        VkFormatProperties formatProperties{};
        vkGetPhysicalDeviceFormatProperties(context.getPhysicalDevice(), targetFormat, &formatProperties);
        const bool supportsLinearBlit = (formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        if (supportsLinearBlit) {
            const uint32_t maxDim = static_cast<uint32_t>(std::max(faceWidth, faceHeight));
            mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(maxDim, 1u)))) + 1;
        } else {
            generateMipmaps = false;
            mipLevels = 1;
        }
    }

    if (isHdr) {
        std::vector<float> packed;

        packed.resize(static_cast<size_t>(faceWidth) * static_cast<size_t>(faceHeight) * 4 * layerCount);

        for (size_t faceIndex = 0; faceIndex < faces.size(); faceIndex++) {
            int w, h, channels;
            float* pixels = stbi_loadf(faces[faceIndex].c_str(), &w, &h, &channels, STBI_rgb_alpha);
            if (!pixels) {
                throw std::runtime_error("Failed to load cubemap face: " + faces[faceIndex]);
            }

            if (w != faceWidth || h != faceHeight) {
                stbi_image_free(pixels);
                throw std::runtime_error("All cubemap faces must have the same dimensions");
            }

            const int rot = std::clamp(rotations[faceIndex], 0, 3);
            std::vector<float> rotated = rotateFaceCopy(pixels, faceWidth, faceHeight, rot);
            stbi_image_free(pixels);

            const size_t faceFloatCount = static_cast<size_t>(faceWidth) * static_cast<size_t>(faceHeight) * 4;
            const size_t dstOffset = faceIndex * faceFloatCount;
            std::memcpy(packed.data() + dstOffset, rotated.data(), faceFloatCount * sizeof(float));
        }

        const VkDeviceSize imageSize = static_cast<VkDeviceSize>(packed.size() * sizeof(float));
        auto stagingBuffer = Buffer::createStagingBuffer(context, imageSize, packed.data());

        auto image = std::make_unique<Image>(
            context,
            static_cast<uint32_t>(faceWidth),
            static_cast<uint32_t>(faceHeight),
            mipLevels,
            VK_SAMPLE_COUNT_1_BIT,
            VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            layerCount,
            VK_IMAGE_VIEW_TYPE_CUBE
        );

        image->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        image->copyFromBuffer(stagingBuffer->getBuffer());

        if (generateMipmaps && mipLevels > 1) {
            image->generateMipmaps();
        } else {
            image->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        return image;
    }

    std::vector<stbi_uc> packed;
    packed.resize(static_cast<size_t>(faceWidth) * static_cast<size_t>(faceHeight) * 4 * layerCount);
    for (size_t faceIndex = 0; faceIndex < faces.size(); faceIndex++) {
        int w, h, channels;
        stbi_uc* pixels = stbi_load(faces[faceIndex].c_str(), &w, &h, &channels, STBI_rgb_alpha);
        if (!pixels) {
            throw std::runtime_error("Failed to load cubemap face: " + faces[faceIndex]);
        }

        if (w != faceWidth || h != faceHeight) {
            stbi_image_free(pixels);
            throw std::runtime_error("All cubemap faces must have the same dimensions");
        }

        const int rot = std::clamp(rotations[faceIndex], 0, 3);
        std::vector<stbi_uc> rotated = rotateFaceCopy(pixels, faceWidth, faceHeight, rot);
        stbi_image_free(pixels);

        const size_t faceByteCount = static_cast<size_t>(faceWidth) * static_cast<size_t>(faceHeight) * 4;
        const size_t dstOffset = faceIndex * faceByteCount;
        std::memcpy(packed.data() + dstOffset, rotated.data(), faceByteCount);
    }

    const VkDeviceSize imageSize = static_cast<VkDeviceSize>(packed.size());
    auto stagingBuffer = Buffer::createStagingBuffer(context, imageSize, packed.data());

    auto image = std::make_unique<Image>(
        context,
        static_cast<uint32_t>(faceWidth),
        static_cast<uint32_t>(faceHeight),
        mipLevels,
        VK_SAMPLE_COUNT_1_BIT,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        layerCount,
        VK_IMAGE_VIEW_TYPE_CUBE
    );

    image->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    image->copyFromBuffer(stagingBuffer->getBuffer());
    if (generateMipmaps && mipLevels > 1) {
        image->generateMipmaps();
    } else {
        image->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    return image;
}

std::unique_ptr<Image> Image::createStorageImage(VulkanContext& context, uint32_t width, uint32_t height, VkFormat format) {
    auto image = std::make_unique<Image>(context, width, height, 1, VK_SAMPLE_COUNT_1_BIT,
        format, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    image->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    return image;
}

Sampler::Sampler(VulkanContext& context, VkFilter magFilter, VkFilter minFilter,
                 VkSamplerAddressMode addressMode, float maxAnisotropy, uint32_t mipLevels)
    : m_context(context) {
    
    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = magFilter;
    samplerInfo.minFilter = minFilter;
    samplerInfo.addressModeU = addressMode;
    samplerInfo.addressModeV = addressMode;
    samplerInfo.addressModeW = addressMode;
    samplerInfo.anisotropyEnable = maxAnisotropy > 1.0f ? VK_TRUE : VK_FALSE;
    samplerInfo.maxAnisotropy = std::min(maxAnisotropy, m_context.getDeviceProperties().limits.maxSamplerAnisotropy);
    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = static_cast<float>(mipLevels);
    samplerInfo.mipLodBias = 0.0f;

    VK_CHECK(vkCreateSampler(m_context.getDevice(), &samplerInfo, nullptr, &m_sampler));
}

Sampler::~Sampler() {
    if (m_sampler != VK_NULL_HANDLE) {
        vkDestroySampler(m_context.getDevice(), m_sampler, nullptr);
    }
}

} // namespace vkgltf
