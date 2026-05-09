#include "Renderer/MarchingCubesFluidRenderer.h"

namespace vkgltf {

MarchingCubesFluidRenderer::MarchingCubesFluidRenderer(
    VulkanContext& context,
    VkRenderPass renderPass,
    VkExtent2D extent,
    VkSampleCountFlagBits msaaSamples)
    : m_context(context), m_renderPass(renderPass), m_extent(extent), m_msaaSamples(msaaSamples) {
    createDescriptorPool();
    createDescriptorSetLayout();
    createPipelineLayout();
    createPipeline();

    createMaxDescriptorPool();
    createMaxDescriptorSetLayout();
    createMaxPipelineLayout();
    createMaxPipeline();

    createBlurDescriptorPool();
    createBlurDescriptorSetLayout();
    createBlurPipelineLayout();
    createBlurPipeline();
    createOrResizeDensityBuffer();
    createSoftDescriptorPool();
    createSoftDescriptorSetLayout();
    createSoftPipelineLayout();
    createSoftUniformBuffers();

    const unsigned char fallbackSceneColor[4] = {26u, 38u, 56u, 255u};
    m_fallbackSceneColorImage = Image::createTextureImageFromMemoryWithFormat(
        m_context,
        fallbackSceneColor,
        1u,
        1u,
        4u,
        VK_FORMAT_R8G8B8A8_UNORM,
        false);
    m_sceneColorSamplerResource = std::make_unique<Sampler>(
        m_context,
        VK_FILTER_LINEAR,
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        1.0f,
        1u);
    m_sceneColorView = m_fallbackSceneColorImage ? m_fallbackSceneColorImage->getImageView() : VK_NULL_HANDLE;
    m_sceneColorSampler = m_sceneColorSamplerResource ? m_sceneColorSamplerResource->getSampler() : VK_NULL_HANDLE;
    m_sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    const VkFormat depthFormat = m_context.findDepthFormat();
    m_fallbackSceneDepthImage = std::make_unique<Image>(
        m_context,
        1u,
        1u,
        1u,
        VK_SAMPLE_COUNT_1_BIT,
        depthFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);

    if (m_fallbackSceneDepthImage) {
        m_fallbackSceneDepthImage->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        VkCommandBuffer commandBuffer = m_context.beginSingleTimeCommands();
        VkClearDepthStencilValue clearValue{};
        clearValue.depth = 1.0f;
        clearValue.stencil = 0;

        VkImageSubresourceRange range{};
        range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        range.baseMipLevel = 0;
        range.levelCount = 1;
        range.baseArrayLayer = 0;
        range.layerCount = 1;

        vkCmdClearDepthStencilImage(
            commandBuffer,
            m_fallbackSceneDepthImage->getImage(),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &clearValue,
            1,
            &range);

        m_context.endSingleTimeCommands(commandBuffer);
        m_fallbackSceneDepthImage->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    m_sceneDepthSamplerResource = std::make_unique<Sampler>(
        m_context,
        VK_FILTER_NEAREST,
        VK_FILTER_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        1.0f,
        1u);
    m_sceneDepthView = m_fallbackSceneDepthImage ? m_fallbackSceneDepthImage->getImageView() : VK_NULL_HANDLE;
    m_sceneDepthSampler = m_sceneDepthSamplerResource ? m_sceneDepthSamplerResource->getSampler() : VK_NULL_HANDLE;
    m_sceneDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    m_fallbackEnvironmentMap = std::shared_ptr<Image>(
        new Image(
            m_context,
            1u,
            1u,
            1u,
            VK_SAMPLE_COUNT_1_BIT,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            6u,
            VK_IMAGE_VIEW_TYPE_CUBE));

    if (m_fallbackEnvironmentMap) {
        m_fallbackEnvironmentMap->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        VkCommandBuffer commandBuffer = m_context.beginSingleTimeCommands();
        VkClearColorValue clear{};
        clear.float32[0] = 0.32f;
        clear.float32[1] = 0.42f;
        clear.float32[2] = 0.58f;
        clear.float32[3] = 1.0f;
        VkImageSubresourceRange range{};
        range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        range.baseMipLevel = 0;
        range.levelCount = 1;
        range.baseArrayLayer = 0;
        range.layerCount = 6;
        vkCmdClearColorImage(
            commandBuffer,
            m_fallbackEnvironmentMap->getImage(),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &clear,
            1,
            &range);
        m_context.endSingleTimeCommands(commandBuffer);

        m_fallbackEnvironmentMap->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    m_environmentMap = m_fallbackEnvironmentMap;
    m_envSamplerResource = std::make_shared<Sampler>(
        m_context,
        VK_FILTER_LINEAR,
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_REPEAT,
        8.0f,
        (m_environmentMap ? m_environmentMap->getMipLevels() : 1u));
    m_environmentView = m_environmentMap ? m_environmentMap->getImageView() : VK_NULL_HANDLE;
    m_environmentSampler = m_envSamplerResource ? m_envSamplerResource->getSampler() : VK_NULL_HANDLE;
    m_environmentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    // Panorama: fallback to the scene-color 1x1 image so binding 5 is always valid.
    m_panoramaImage = nullptr;
    m_panoramaSamplerResource = std::make_shared<Sampler>(
        m_context,
        VK_FILTER_LINEAR,
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        1.0f,
        1u);
    m_panoramaView = m_fallbackSceneColorImage ? m_fallbackSceneColorImage->getImageView() : VK_NULL_HANDLE;
    m_panoramaSampler = m_panoramaSamplerResource ? m_panoramaSamplerResource->getSampler() : VK_NULL_HANDLE;
    m_panoramaLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    m_hasPanorama = false;

    createSoftDescriptorSets();
    createSoftPipeline(renderPass);
}

MarchingCubesFluidRenderer::~MarchingCubesFluidRenderer() {
    m_pipelineMax.reset();
    if (m_maxPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_maxPipelineLayout, nullptr);
        m_maxPipelineLayout = VK_NULL_HANDLE;
    }
    m_maxDescriptorSetLayout.reset();
    m_maxDescriptorPool.reset();
    m_maxDescriptorSets.clear();
    m_maxDensityBuffers.clear();

    m_pipelineBlur.reset();
    if (m_blurPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_blurPipelineLayout, nullptr);
        m_blurPipelineLayout = VK_NULL_HANDLE;
    }
    m_blurDescriptorSetLayout.reset();
    m_blurDescriptorPool.reset();
    m_blurDescriptorSetsAB.clear();
    m_blurDescriptorSetsBA.clear();
    m_densityBlurBuffer.reset();
    m_softPipeline.reset();
    if (m_softPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_softPipelineLayout, nullptr);
        m_softPipelineLayout = VK_NULL_HANDLE;
    }
    m_softDescriptorSetLayout.reset();
    m_softDescriptorPool.reset();
    m_softUniformBuffers.clear();
    m_softDescriptorSets.clear();
    m_sceneDepthSamplerResource.reset();
    m_sceneColorSamplerResource.reset();
    m_envSamplerResource.reset();
    m_environmentMap.reset();
    m_fallbackEnvironmentMap.reset();
    m_fallbackSceneDepthImage.reset();
    m_fallbackSceneColorImage.reset();

    if (m_pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_pipelineLayout, nullptr);
        m_pipelineLayout = VK_NULL_HANDLE;
    }

    m_descriptorSets.clear();
}

void MarchingCubesFluidRenderer::setGridResolution(uint32_t gridRes) {
    gridRes = std::clamp(gridRes, 8u, 256u);
    if (m_gridRes == gridRes) return;

    m_context.waitIdle();
    m_gridRes = gridRes;
    createOrResizeDensityBuffer();
}

VkBuffer MarchingCubesFluidRenderer::getDensityBuffer() const {
    return m_densityBuffer ? m_densityBuffer->getBuffer() : VK_NULL_HANDLE;
}

uint32_t MarchingCubesFluidRenderer::readMaxDensity(uint32_t frameIndex) {
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (idx >= m_maxDensityBuffers.size()) return 0u;
    if (!m_maxDensityBuffers[idx]) return 0u;

    Buffer& b = *m_maxDensityBuffers[idx];
    b.map();
    b.invalidate();
    const uint32_t v = *reinterpret_cast<const uint32_t*>(b.getMappedMemory());
    return std::min(v, m_weightScale);
}

void MarchingCubesFluidRenderer::recreatePipeline(VkRenderPass renderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples) {
    m_renderPass = renderPass;
    m_extent = extent;
    m_msaaSamples = msaaSamples;
    if (m_softPipelineLayout != VK_NULL_HANDLE) {
        createSoftPipeline(renderPass);
    }
}

void MarchingCubesFluidRenderer::setSceneColor(VkImageView sceneColorView, VkSampler sceneColorSampler, VkImageLayout sceneColorLayout) {
    if (sceneColorView != VK_NULL_HANDLE && sceneColorSampler != VK_NULL_HANDLE) {
        m_sceneColorView = sceneColorView;
        m_sceneColorSampler = sceneColorSampler;
        m_sceneColorLayout = sceneColorLayout;
    } else {
        m_sceneColorView = m_fallbackSceneColorImage ? m_fallbackSceneColorImage->getImageView() : VK_NULL_HANDLE;
        m_sceneColorSampler = m_sceneColorSamplerResource ? m_sceneColorSamplerResource->getSampler() : VK_NULL_HANDLE;
        m_sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    if (!m_softDescriptorSets.empty()) {
        vkDeviceWaitIdle(m_context.getDevice());
        updateSoftDescriptorSets();
    }
}

void MarchingCubesFluidRenderer::setEnvironmentCubemap(std::shared_ptr<Image> envMap) {
    if (envMap) {
        m_environmentMap = std::move(envMap);
    } else {
        m_environmentMap = m_fallbackEnvironmentMap;
    }

    const uint32_t mipLevels = m_environmentMap ? std::max(1u, m_environmentMap->getMipLevels()) : 1u;
    m_envSamplerResource = std::make_shared<Sampler>(
        m_context,
        VK_FILTER_LINEAR,
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_REPEAT,
        8.0f,
        mipLevels);
    m_environmentView = m_environmentMap ? m_environmentMap->getImageView() : VK_NULL_HANDLE;
    m_environmentSampler = m_envSamplerResource ? m_envSamplerResource->getSampler() : VK_NULL_HANDLE;
    m_environmentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    if (!m_softDescriptorSets.empty()) {
        vkDeviceWaitIdle(m_context.getDevice());
        updateSoftDescriptorSets();
    }
}

void MarchingCubesFluidRenderer::setPanoramaTexture(std::shared_ptr<Image> panorama) {
    if (panorama) {
        m_panoramaImage = std::move(panorama);
        m_hasPanorama = true;
    } else {
        m_panoramaImage = nullptr;
        m_hasPanorama = false;
    }

    m_panoramaSamplerResource = std::make_shared<Sampler>(
        m_context,
        VK_FILTER_LINEAR,
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        1.0f,
        (m_panoramaImage ? std::max(1u, m_panoramaImage->getMipLevels()) : 1u));
    m_panoramaView = m_panoramaImage ? m_panoramaImage->getImageView()
                   : (m_fallbackSceneColorImage ? m_fallbackSceneColorImage->getImageView() : VK_NULL_HANDLE);
    m_panoramaSampler = m_panoramaSamplerResource ? m_panoramaSamplerResource->getSampler() : VK_NULL_HANDLE;
    m_panoramaLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    if (!m_softDescriptorSets.empty()) {
        vkDeviceWaitIdle(m_context.getDevice());
        updateSoftDescriptorSets();
    }
}

void MarchingCubesFluidRenderer::setSceneDepth(VkImageView sceneDepthView, VkSampler sceneDepthSampler, VkImageLayout sceneDepthLayout) {
    if (sceneDepthView != VK_NULL_HANDLE && sceneDepthSampler != VK_NULL_HANDLE) {
        m_sceneDepthView = sceneDepthView;
        m_sceneDepthSampler = sceneDepthSampler;
        m_sceneDepthLayout = sceneDepthLayout;
    } else {
        m_sceneDepthView = m_fallbackSceneDepthImage ? m_fallbackSceneDepthImage->getImageView() : VK_NULL_HANDLE;
        m_sceneDepthSampler = m_sceneDepthSamplerResource ? m_sceneDepthSamplerResource->getSampler() : VK_NULL_HANDLE;
        m_sceneDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    if (!m_softDescriptorSets.empty()) {
        vkDeviceWaitIdle(m_context.getDevice());
        updateSoftDescriptorSets();
    }
}

void MarchingCubesFluidRenderer::resetSceneResources() {
    m_sceneColorView = m_fallbackSceneColorImage ? m_fallbackSceneColorImage->getImageView() : VK_NULL_HANDLE;
    m_sceneColorSampler = m_sceneColorSamplerResource ? m_sceneColorSamplerResource->getSampler() : VK_NULL_HANDLE;
    m_sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    m_sceneDepthView = m_fallbackSceneDepthImage ? m_fallbackSceneDepthImage->getImageView() : VK_NULL_HANDLE;
    m_sceneDepthSampler = m_sceneDepthSamplerResource ? m_sceneDepthSamplerResource->getSampler() : VK_NULL_HANDLE;
    m_sceneDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    if (!m_softDescriptorSets.empty()) {
        vkDeviceWaitIdle(m_context.getDevice());
        updateSoftDescriptorSets();
    }
}

void MarchingCubesFluidRenderer::recordDensity(
    VkCommandBuffer commandBuffer,
    uint32_t frameIndex,
    VkBuffer particleBuffer,
    uint32_t particleCount,
    uint32_t particleStrideBytes,
    const glm::vec3& boundsMin,
    const glm::vec3& boundsMax,
    float particleRadius) {

    if (!m_pipeline || m_pipelineLayout == VK_NULL_HANDLE) return;
    createOrResizeDensityBuffer();
    if (!m_densityBuffer || m_densityBuffer->getBuffer() == VK_NULL_HANDLE) return;
    if (m_descriptorSets.empty()) return;
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (idx >= m_descriptorSets.size() || m_descriptorSets[idx] == VK_NULL_HANDLE) return;
    if (particleBuffer == VK_NULL_HANDLE || particleCount == 0) {
        vkCmdFillBuffer(commandBuffer, m_densityBuffer->getBuffer(), 0, VK_WHOLE_SIZE, 0u);
        return;
    }

    updateDescriptorSet(idx, m_descriptorSets[idx], particleBuffer);

    vkCmdFillBuffer(commandBuffer, m_densityBuffer->getBuffer(), 0, VK_WHOLE_SIZE, 0u);

    {
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = m_densityBuffer->getBuffer();
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             1,
                             &barrier,
                             0,
                             nullptr);
    }

    struct PushConstants {
        alignas(16) glm::vec4 boundsMin;
        alignas(16) glm::vec4 boundsMax;
        alignas(16) glm::uvec4 params;
        alignas(16) glm::vec4 aux;
    } pc{};

    pc.boundsMin = glm::vec4(boundsMin, 0.0f);
    pc.boundsMax = glm::vec4(boundsMax, 0.0f);
    pc.params = glm::uvec4(m_gridRes, particleCount, std::max(16u, particleStrideBytes), m_weightScale);
    pc.aux = glm::vec4(particleRadius, 0.0f, 0.0f, 0.0f);

    m_pipeline->bind(commandBuffer);
    VkDescriptorSet set = m_descriptorSets[idx];
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);

    const uint32_t groupCountX = (particleCount + 255u) / 256u;
    vkCmdDispatch(commandBuffer, groupCountX, 1, 1);

    if (m_pipelineBlur && m_blurPipelineLayout != VK_NULL_HANDLE && m_densityBlurBuffer &&
        !m_blurDescriptorSetsAB.empty() && !m_blurDescriptorSetsBA.empty() &&
        idx < m_blurDescriptorSetsAB.size() && idx < m_blurDescriptorSetsBA.size() &&
        m_blurDescriptorSetsAB[idx] != VK_NULL_HANDLE && m_blurDescriptorSetsBA[idx] != VK_NULL_HANDLE) {

        struct BlurPush {
            alignas(16) glm::uvec4 params;
        } blurPc{};
        blurPc.params = glm::uvec4(m_gridRes, 0u, 0u, 0u);

        const uint32_t gx = (m_gridRes + 3u) / 4u;
        const uint32_t gy = (m_gridRes + 3u) / 4u;
        const uint32_t gz = (m_gridRes + 3u) / 4u;

        m_pipelineBlur->bind(commandBuffer);

        VkBufferMemoryBarrier densityWriteToRead{};
        densityWriteToRead.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        densityWriteToRead.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        densityWriteToRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        densityWriteToRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        densityWriteToRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        densityWriteToRead.buffer = m_densityBuffer->getBuffer();
        densityWriteToRead.offset = 0;
        densityWriteToRead.size = VK_WHOLE_SIZE;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             1,
                             &densityWriteToRead,
                             0,
                             nullptr);

        VkDescriptorSet setAB = m_blurDescriptorSetsAB[idx];
        VkDescriptorSet setBA = m_blurDescriptorSetsBA[idx];
        const int blurRounds = 2;

        for (int round = 0; round < blurRounds; round++) {
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_blurPipelineLayout, 0, 1, &setAB, 0, nullptr);
            vkCmdPushConstants(commandBuffer, m_blurPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlurPush), &blurPc);
            vkCmdDispatch(commandBuffer, gx, gy, gz);

            std::array<VkBufferMemoryBarrier, 2> abToBa{};
            abToBa[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            abToBa[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            abToBa[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            abToBa[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            abToBa[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            abToBa[0].buffer = m_densityBlurBuffer->getBuffer();
            abToBa[0].offset = 0;
            abToBa[0].size = VK_WHOLE_SIZE;

            abToBa[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            abToBa[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            abToBa[1].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            abToBa[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            abToBa[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            abToBa[1].buffer = m_densityBuffer->getBuffer();
            abToBa[1].offset = 0;
            abToBa[1].size = VK_WHOLE_SIZE;

            vkCmdPipelineBarrier(commandBuffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,
                                 0,
                                 nullptr,
                                 static_cast<uint32_t>(abToBa.size()),
                                 abToBa.data(),
                                 0,
                                 nullptr);

            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_blurPipelineLayout, 0, 1, &setBA, 0, nullptr);
            vkCmdPushConstants(commandBuffer, m_blurPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlurPush), &blurPc);
            vkCmdDispatch(commandBuffer, gx, gy, gz);

            if (round != blurRounds - 1) {
                std::array<VkBufferMemoryBarrier, 2> baToAb{};
                baToAb[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                baToAb[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                baToAb[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                baToAb[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                baToAb[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                baToAb[0].buffer = m_densityBuffer->getBuffer();
                baToAb[0].offset = 0;
                baToAb[0].size = VK_WHOLE_SIZE;

                baToAb[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                baToAb[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
                baToAb[1].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                baToAb[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                baToAb[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                baToAb[1].buffer = m_densityBlurBuffer->getBuffer();
                baToAb[1].offset = 0;
                baToAb[1].size = VK_WHOLE_SIZE;

                vkCmdPipelineBarrier(commandBuffer,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0,
                                     0,
                                     nullptr,
                                     static_cast<uint32_t>(baToAb.size()),
                                     baToAb.data(),
                                     0,
                                     nullptr);
            }
        }
    }

    if (m_pipelineMax && m_maxPipelineLayout != VK_NULL_HANDLE && !m_maxDescriptorSets.empty() &&
        idx < m_maxDescriptorSets.size() && m_maxDescriptorSets[idx] != VK_NULL_HANDLE &&
        idx < m_maxDensityBuffers.size() && m_maxDensityBuffers[idx]) {

        VkBuffer maxBuf = m_maxDensityBuffers[idx]->getBuffer();
        vkCmdFillBuffer(commandBuffer, maxBuf, 0, sizeof(uint32_t), 0u);

        VkBufferMemoryBarrier maxFillBarrier{};
        maxFillBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        maxFillBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        maxFillBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        maxFillBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        maxFillBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        maxFillBarrier.buffer = maxBuf;
        maxFillBarrier.offset = 0;
        maxFillBarrier.size = sizeof(uint32_t);

        VkBufferMemoryBarrier densityToRead{};
        densityToRead.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        densityToRead.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        densityToRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        densityToRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        densityToRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        densityToRead.buffer = m_densityBuffer->getBuffer();
        densityToRead.offset = 0;
        densityToRead.size = VK_WHOLE_SIZE;

        std::array<VkBufferMemoryBarrier, 2> barriers{maxFillBarrier, densityToRead};
        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             static_cast<uint32_t>(barriers.size()),
                             barriers.data(),
                             0,
                             nullptr);

        struct MaxPush {
            alignas(16) glm::uvec4 params;
        } maxPc{};
        maxPc.params = glm::uvec4(m_gridRes, 0u, 0u, 0u);

        m_pipelineMax->bind(commandBuffer);
        VkDescriptorSet maxSet = m_maxDescriptorSets[idx];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_maxPipelineLayout, 0, 1, &maxSet, 0, nullptr);
        vkCmdPushConstants(commandBuffer, m_maxPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MaxPush), &maxPc);
        const uint32_t cellCount = m_gridRes * m_gridRes * m_gridRes;
        const uint32_t gx = (cellCount + 255u) / 256u;
        vkCmdDispatch(commandBuffer, gx, 1, 1);

        VkBufferMemoryBarrier maxToHost{};
        maxToHost.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        maxToHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        maxToHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        maxToHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        maxToHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        maxToHost.buffer = maxBuf;
        maxToHost.offset = 0;
        maxToHost.size = sizeof(uint32_t);

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0,
                             0,
                             nullptr,
                             1,
                             &maxToHost,
                             0,
                             nullptr);
    }
}

void MarchingCubesFluidRenderer::renderSoftRaytrace(
    VkCommandBuffer commandBuffer,
    const Camera& camera,
    uint32_t frameIndex,
    const glm::vec3& boundsMin,
    const glm::vec3& boundsMax,
    float isoValue,
    const glm::vec4& color,
    const glm::vec3& mainLightDirection,
    const glm::vec3& mainLightColor,
    float mainLightIntensity,
    uint32_t quality) {

    if (!m_softPipeline || m_softPipelineLayout == VK_NULL_HANDLE) return;
    if (!m_densityBuffer || m_densityBuffer->getBuffer() == VK_NULL_HANDLE) return;
    if (m_softDescriptorSets.empty() || m_softUniformBuffers.empty()) return;

    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (idx >= m_softDescriptorSets.size() || idx >= m_softUniformBuffers.size()) return;
    if (m_softDescriptorSets[idx] == VK_NULL_HANDLE || !m_softUniformBuffers[idx]) return;

    MCSoftRtUBO ubo{};
    ubo.viewInverse = glm::inverse(camera.getView());
    ubo.projInverse = glm::inverse(camera.getProjection());
    ubo.cameraPos = glm::vec4(camera.getPosition(), 1.0f);
    ubo.color = color;
    ubo.boundsMin = glm::vec4(boundsMin, 1.0f);
    ubo.boundsMax = glm::vec4(boundsMax, 1.0f);
    ubo.paramsU = glm::uvec4(m_gridRes, m_hasPanorama ? 1u : 0u, std::min(quality, 2u), 0u);
    ubo.mainLightDirAndIntensity = glm::vec4(mainLightDirection, std::max(0.0f, mainLightIntensity));
    ubo.mainLightColor = glm::vec4(glm::max(mainLightColor, glm::vec3(0.0f)), 0.0f);

    // Beer-Lambert attenuation coefficient.
    // Softer than FluidX3D default (0.25 -> 0.35 transmittance at full path)
    // so more of the panorama shows through clearer water.
    // |ln(0.35)| / maxExtent ≈ 1.050 / maxExtent.
    // At full path: 35% sky + 65% absorption.  At half path: ~59% sky + 41% absorption.
    const glm::vec3 extent = glm::abs(boundsMax - boundsMin);
    const float maxExtent = std::max({extent.x, extent.y, extent.z, 1e-3f});
    const float attenuation = -std::log(0.35f) / maxExtent;

    ubo.paramsF = glm::vec4(isoValue, static_cast<float>(m_weightScale), 1.333f, attenuation);

    m_softUniformBuffers[idx]->map();
    m_softUniformBuffers[idx]->copyTo(&ubo, sizeof(ubo));
    m_softUniformBuffers[idx]->unmap();

    m_softPipeline->bind(commandBuffer);
    VkDescriptorSet set = m_softDescriptorSets[idx];
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_softPipelineLayout, 0, 1, &set, 0, nullptr);
    vkCmdDraw(commandBuffer, 3, 1, 0, 0);
}

void MarchingCubesFluidRenderer::createDescriptorPool() {
    m_descriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * MAX_FRAMES_IN_FLIGHT)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();
}

void MarchingCubesFluidRenderer::createMaxDescriptorPool() {
    m_maxDescriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * MAX_FRAMES_IN_FLIGHT)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();
}

void MarchingCubesFluidRenderer::createBlurDescriptorPool() {
    m_blurDescriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(2 * MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * MAX_FRAMES_IN_FLIGHT)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();
}

void MarchingCubesFluidRenderer::createDescriptorSetLayout() {
    m_setLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();
}

void MarchingCubesFluidRenderer::createMaxDescriptorSetLayout() {
    m_maxDescriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();
}

void MarchingCubesFluidRenderer::createBlurDescriptorSetLayout() {
    m_blurDescriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();
}

void MarchingCubesFluidRenderer::createPipelineLayout() {
    VkDescriptorSetLayout setLayout = m_setLayout->getDescriptorSetLayout();

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = 64;

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &setLayout;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &push;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_pipelineLayout));
}

void MarchingCubesFluidRenderer::createMaxPipelineLayout() {
    VkDescriptorSetLayout setLayout = m_maxDescriptorSetLayout->getDescriptorSetLayout();

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = 16;

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &setLayout;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &push;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_maxPipelineLayout));
}

void MarchingCubesFluidRenderer::createBlurPipelineLayout() {
    VkDescriptorSetLayout setLayout = m_blurDescriptorSetLayout->getDescriptorSetLayout();

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = 16;

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &setLayout;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &push;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_blurPipelineLayout));
}

void MarchingCubesFluidRenderer::createPipeline() {
    m_pipeline = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/mc_density.comp.spv", m_pipelineLayout);
}

void MarchingCubesFluidRenderer::createMaxPipeline() {
    m_pipelineMax = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/mc_density_max.comp.spv", m_maxPipelineLayout);
}

void MarchingCubesFluidRenderer::createBlurPipeline() {
    m_pipelineBlur = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/mc_blur_density.comp.spv", m_blurPipelineLayout);
}

void MarchingCubesFluidRenderer::createSoftDescriptorPool() {
    m_softDescriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_FRAMES_IN_FLIGHT)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();
}

void MarchingCubesFluidRenderer::createSoftDescriptorSetLayout() {
    m_softDescriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();
}

void MarchingCubesFluidRenderer::createSoftPipelineLayout() {
    std::vector<VkDescriptorSetLayout> setLayouts = {
        m_softDescriptorSetLayout->getDescriptorSetLayout(),
    };

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    info.pSetLayouts = setLayouts.data();

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_softPipelineLayout));
}

void MarchingCubesFluidRenderer::createSoftPipeline(VkRenderPass renderPass) {
    PipelineConfigInfo cfg{};
    Pipeline::defaultPipelineConfigInfo(cfg);

    cfg.multisampleInfo.rasterizationSamples = m_msaaSamples;
    cfg.renderPass = renderPass;
    cfg.pipelineLayout = m_softPipelineLayout;
    cfg.bindingDescriptions.clear();
    cfg.attributeDescriptions.clear();
    cfg.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    cfg.depthStencilInfo.depthTestEnable = VK_FALSE;
    cfg.depthStencilInfo.depthWriteEnable = VK_FALSE;
    Pipeline::enableAlphaBlending(cfg);

    m_softPipeline = std::make_unique<Pipeline>(
        m_context,
        "shaders/postprocess/fullscreen.vert.spv",
        "shaders/fluid/mc_soft_rt.frag.spv",
        cfg);
}

void MarchingCubesFluidRenderer::createSoftUniformBuffers() {
    m_softUniformBuffers.resize(MAX_FRAMES_IN_FLIGHT);
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        m_softUniformBuffers[i] = Buffer::createUniformBuffer(m_context, sizeof(MCSoftRtUBO));
    }
}

void MarchingCubesFluidRenderer::createSoftDescriptorSets() {
    m_softDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        if (m_softDescriptorSets[i] != VK_NULL_HANDLE) continue;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (m_softDescriptorPool->allocateDescriptor(m_softDescriptorSetLayout->getDescriptorSetLayout(), set)) {
            m_softDescriptorSets[i] = set;
        }
    }
    updateSoftDescriptorSets();
}

void MarchingCubesFluidRenderer::updateSoftDescriptorSets() {
    if (!m_softDescriptorPool || !m_softDescriptorSetLayout || !m_densityBuffer) return;

    for (size_t i = 0; i < m_softDescriptorSets.size(); i++) {
        if (m_softDescriptorSets[i] == VK_NULL_HANDLE || !m_softUniformBuffers[i]) continue;

        VkDescriptorBufferInfo uboInfo{};
        uboInfo.buffer = m_softUniformBuffers[i]->getBuffer();
        uboInfo.offset = 0;
        uboInfo.range = sizeof(MCSoftRtUBO);

        VkDescriptorImageInfo sceneColor{};
        sceneColor.sampler = m_sceneColorSampler;
        sceneColor.imageView = m_sceneColorView;
        sceneColor.imageLayout = m_sceneColorLayout;

        VkDescriptorImageInfo sceneDepth{};
        sceneDepth.sampler = m_sceneDepthSampler;
        sceneDepth.imageView = m_sceneDepthView;
        sceneDepth.imageLayout = m_sceneDepthLayout;

        VkDescriptorImageInfo environment{};
        environment.sampler = m_environmentSampler;
        environment.imageView = m_environmentView;
        environment.imageLayout = m_environmentLayout;

        VkDescriptorBufferInfo density{};
        density.buffer = m_densityBuffer->getBuffer();
        density.offset = 0;
        density.range = VK_WHOLE_SIZE;

        VkDescriptorImageInfo panorama{};
        panorama.sampler = m_panoramaSampler;
        panorama.imageView = m_panoramaView;
        panorama.imageLayout = m_panoramaLayout;

        DescriptorWriter(*m_softDescriptorSetLayout, *m_softDescriptorPool)
            .writeBuffer(0, &uboInfo)
            .writeImage(1, &sceneColor)
            .writeImage(2, &sceneDepth)
            .writeImage(3, &environment)
            .writeBuffer(4, &density)
            .writeImage(5, &panorama)
            .overwrite(m_softDescriptorSets[i]);
    }
}

void MarchingCubesFluidRenderer::createOrResizeDensityBuffer() {
    const VkDeviceSize cellCount = static_cast<VkDeviceSize>(m_gridRes) * static_cast<VkDeviceSize>(m_gridRes) * static_cast<VkDeviceSize>(m_gridRes);
    const VkDeviceSize bytes = cellCount * sizeof(uint32_t);

    if (m_densityBuffer && m_densityBlurBuffer && m_densityBuffer->getSize() == bytes && m_densityBlurBuffer->getSize() == bytes) {
        if (m_descriptorSets.empty()) {
            m_descriptorSets.resize(MAX_FRAMES_IN_FLIGHT, VK_NULL_HANDLE);
        }
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            if (m_descriptorSets[i] != VK_NULL_HANDLE) continue;
            VkDescriptorSet set = VK_NULL_HANDLE;
            if (m_descriptorPool->allocateDescriptor(m_setLayout->getDescriptorSetLayout(), set)) {
                m_descriptorSets[i] = set;
            }
        }

        bool needUpdateBlur = false;
        if (m_blurDescriptorSetsAB.empty()) {
            m_blurDescriptorSetsAB.resize(MAX_FRAMES_IN_FLIGHT, VK_NULL_HANDLE);
            needUpdateBlur = true;
        }
        if (m_blurDescriptorSetsBA.empty()) {
            m_blurDescriptorSetsBA.resize(MAX_FRAMES_IN_FLIGHT, VK_NULL_HANDLE);
            needUpdateBlur = true;
        }
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            if (m_blurDescriptorSetsAB[i] == VK_NULL_HANDLE) {
                VkDescriptorSet set = VK_NULL_HANDLE;
                if (m_blurDescriptorPool->allocateDescriptor(m_blurDescriptorSetLayout->getDescriptorSetLayout(), set)) {
                    m_blurDescriptorSetsAB[i] = set;
                    needUpdateBlur = true;
                }
            }
            if (m_blurDescriptorSetsBA[i] == VK_NULL_HANDLE) {
                VkDescriptorSet set = VK_NULL_HANDLE;
                if (m_blurDescriptorPool->allocateDescriptor(m_blurDescriptorSetLayout->getDescriptorSetLayout(), set)) {
                    m_blurDescriptorSetsBA[i] = set;
                    needUpdateBlur = true;
                }
            }
        }
        if (needUpdateBlur) {
            m_context.waitIdle();
            updateBlurDescriptorSets();
        }

        createOrResizeMaxBuffers();
        return;
    }

    if (m_densityBuffer || m_densityBlurBuffer) {
        m_context.waitIdle();
    }

    m_densityBuffer = std::make_unique<Buffer>(
        m_context,
        bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    m_densityBlurBuffer = std::make_unique<Buffer>(
        m_context,
        bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    m_descriptorSets.resize(MAX_FRAMES_IN_FLIGHT, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        if (m_descriptorSets[i] != VK_NULL_HANDLE) continue;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (!m_descriptorPool->allocateDescriptor(m_setLayout->getDescriptorSetLayout(), set)) {
            continue;
        }
        m_descriptorSets[i] = set;
    }
    m_densityDescriptorStates.assign(MAX_FRAMES_IN_FLIGHT, {});

    m_blurDescriptorSetsAB.resize(MAX_FRAMES_IN_FLIGHT, VK_NULL_HANDLE);
    m_blurDescriptorSetsBA.resize(MAX_FRAMES_IN_FLIGHT, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        if (m_blurDescriptorSetsAB[i] == VK_NULL_HANDLE) {
            VkDescriptorSet set = VK_NULL_HANDLE;
            if (m_blurDescriptorPool->allocateDescriptor(m_blurDescriptorSetLayout->getDescriptorSetLayout(), set)) {
                m_blurDescriptorSetsAB[i] = set;
            }
        }
        if (m_blurDescriptorSetsBA[i] == VK_NULL_HANDLE) {
            VkDescriptorSet set = VK_NULL_HANDLE;
            if (m_blurDescriptorPool->allocateDescriptor(m_blurDescriptorSetLayout->getDescriptorSetLayout(), set)) {
                m_blurDescriptorSetsBA[i] = set;
            }
        }
    }
    updateBlurDescriptorSets();

    createOrResizeMaxBuffers(true);
    if (!m_softDescriptorSets.empty()) {
        updateSoftDescriptorSets();
    }
}

void MarchingCubesFluidRenderer::createOrResizeMaxBuffers(bool forceDescriptorUpdate) {
    if (!m_densityBuffer || !m_maxDescriptorPool || !m_maxDescriptorSetLayout) return;
    bool needUpdate = false;

    if (m_maxDensityBuffers.size() != MAX_FRAMES_IN_FLIGHT) {
        m_maxDensityBuffers.resize(MAX_FRAMES_IN_FLIGHT);
        needUpdate = true;
    }
    if (m_maxDescriptorSets.size() != MAX_FRAMES_IN_FLIGHT) {
        m_maxDescriptorSets.assign(MAX_FRAMES_IN_FLIGHT, VK_NULL_HANDLE);
        needUpdate = true;
    }

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        if (!m_maxDensityBuffers[i]) {
            m_maxDensityBuffers[i] = std::make_unique<Buffer>(
                m_context,
                sizeof(uint32_t),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            needUpdate = true;
        }
        if (m_maxDescriptorSets[i] == VK_NULL_HANDLE) {
            VkDescriptorSet set = VK_NULL_HANDLE;
            if (m_maxDescriptorPool->allocateDescriptor(m_maxDescriptorSetLayout->getDescriptorSetLayout(), set)) {
                m_maxDescriptorSets[i] = set;
                needUpdate = true;
            }
        }
    }

    if (needUpdate || forceDescriptorUpdate) {
        m_context.waitIdle();
        updateMaxDescriptorSets();
    }
}

void MarchingCubesFluidRenderer::updateMaxDescriptorSets() {
    if (!m_densityBuffer) return;
    if (!m_maxDescriptorSetLayout) return;
    if (m_maxDescriptorSets.empty() || m_maxDensityBuffers.empty()) return;

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        if (i >= m_maxDescriptorSets.size() || i >= m_maxDensityBuffers.size()) break;
        if (m_maxDescriptorSets[i] == VK_NULL_HANDLE || !m_maxDensityBuffers[i]) continue;

        VkDescriptorBufferInfo density{};
        density.buffer = m_densityBuffer->getBuffer();
        density.offset = 0;
        density.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo maxBuf{};
        maxBuf.buffer = m_maxDensityBuffers[i]->getBuffer();
        maxBuf.offset = 0;
        maxBuf.range = sizeof(uint32_t);

        std::array<VkWriteDescriptorSet, 2> writes{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = m_maxDescriptorSets[i];
        writes[0].dstBinding = 0;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].descriptorCount = 1;
        writes[0].pBufferInfo = &density;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = m_maxDescriptorSets[i];
        writes[1].dstBinding = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].descriptorCount = 1;
        writes[1].pBufferInfo = &maxBuf;

        vkUpdateDescriptorSets(m_context.getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void MarchingCubesFluidRenderer::updateBlurDescriptorSets() {
    if (!m_densityBuffer || !m_densityBlurBuffer) return;
    if (!m_blurDescriptorSetLayout) return;

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        if (i >= m_blurDescriptorSetsAB.size() || i >= m_blurDescriptorSetsBA.size()) break;
        if (m_blurDescriptorSetsAB[i] == VK_NULL_HANDLE || m_blurDescriptorSetsBA[i] == VK_NULL_HANDLE) continue;

        VkDescriptorBufferInfo a{};
        a.buffer = m_densityBuffer->getBuffer();
        a.offset = 0;
        a.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo b{};
        b.buffer = m_densityBlurBuffer->getBuffer();
        b.offset = 0;
        b.range = VK_WHOLE_SIZE;

        // A -> B
        std::array<VkWriteDescriptorSet, 2> writesAB{};
        writesAB[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writesAB[0].dstSet = m_blurDescriptorSetsAB[i];
        writesAB[0].dstBinding = 0;
        writesAB[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writesAB[0].descriptorCount = 1;
        writesAB[0].pBufferInfo = &a;

        writesAB[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writesAB[1].dstSet = m_blurDescriptorSetsAB[i];
        writesAB[1].dstBinding = 1;
        writesAB[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writesAB[1].descriptorCount = 1;
        writesAB[1].pBufferInfo = &b;

        vkUpdateDescriptorSets(m_context.getDevice(), static_cast<uint32_t>(writesAB.size()), writesAB.data(), 0, nullptr);

        // B -> A
        std::array<VkWriteDescriptorSet, 2> writesBA{};
        writesBA[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writesBA[0].dstSet = m_blurDescriptorSetsBA[i];
        writesBA[0].dstBinding = 0;
        writesBA[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writesBA[0].descriptorCount = 1;
        writesBA[0].pBufferInfo = &b;

        writesBA[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writesBA[1].dstSet = m_blurDescriptorSetsBA[i];
        writesBA[1].dstBinding = 1;
        writesBA[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writesBA[1].descriptorCount = 1;
        writesBA[1].pBufferInfo = &a;

        vkUpdateDescriptorSets(m_context.getDevice(), static_cast<uint32_t>(writesBA.size()), writesBA.data(), 0, nullptr);
    }
}

void MarchingCubesFluidRenderer::updateDescriptorSet(uint32_t frameIndex, VkDescriptorSet set, VkBuffer particleBuffer) {
    if (set == VK_NULL_HANDLE) return;
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (m_densityDescriptorStates.size() != MAX_FRAMES_IN_FLIGHT) {
        m_densityDescriptorStates.assign(MAX_FRAMES_IN_FLIGHT, {});
    }

    VkBuffer densityBuffer = m_densityBuffer ? m_densityBuffer->getBuffer() : VK_NULL_HANDLE;
    if (idx < m_densityDescriptorStates.size() &&
        m_densityDescriptorStates[idx].particleBuffer == particleBuffer &&
        m_densityDescriptorStates[idx].densityBuffer == densityBuffer) {
        return;
    }

    VkDescriptorBufferInfo particles{};
    particles.buffer = particleBuffer;
    particles.offset = 0;
    particles.range = VK_WHOLE_SIZE;

    VkDescriptorBufferInfo density{};
    density.buffer = densityBuffer;
    density.offset = 0;
    density.range = VK_WHOLE_SIZE;

    std::array<VkWriteDescriptorSet, 2> writes{};

    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 0;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].descriptorCount = 1;
    writes[0].pBufferInfo = &particles;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = set;
    writes[1].dstBinding = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].descriptorCount = 1;
    writes[1].pBufferInfo = &density;

    vkUpdateDescriptorSets(m_context.getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    if (idx < m_densityDescriptorStates.size()) {
        m_densityDescriptorStates[idx].particleBuffer = particleBuffer;
        m_densityDescriptorStates[idx].densityBuffer = densityBuffer;
    }
}

} // namespace vkgltf
