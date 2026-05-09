#include "Renderer/ScreenSpaceFluidRenderer.h"

namespace vkgltf {

namespace {
struct CausticsPointsPushConstants {
    glm::mat4 viewProj{1.0f};
    glm::uvec4 gridInfo{0u};
};

VkRenderPass createR32RenderPass(VulkanContext& context) {
    VkAttachmentDescription colorAttachment{};
    colorAttachment.format = VK_FORMAT_R32_SFLOAT;
    colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    colorAttachment.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    colorAttachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkAttachmentReference colorRef{};
    colorRef.attachment = 0;
    colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;

    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    dependency.srcAccessMask = 0;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    renderPassInfo.attachmentCount = 1;
    renderPassInfo.pAttachments = &colorAttachment;
    renderPassInfo.subpassCount = 1;
    renderPassInfo.pSubpasses = &subpass;
    renderPassInfo.dependencyCount = 1;
    renderPassInfo.pDependencies = &dependency;

    VkRenderPass renderPass = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(context.getDevice(), &renderPassInfo, nullptr, &renderPass));
    return renderPass;
}

VkRenderPass createR32x2RenderPass(VulkanContext& context) {
    VkAttachmentDescription colorAttachments[2]{};
    for (int i = 0; i < 2; ++i) {
        colorAttachments[i].format = VK_FORMAT_R32_SFLOAT;
        colorAttachments[i].samples = VK_SAMPLE_COUNT_1_BIT;
        colorAttachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAttachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachments[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachments[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachments[i].initialLayout = VK_IMAGE_LAYOUT_GENERAL;
        colorAttachments[i].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    }

    VkAttachmentReference colorRefs[2]{};
    colorRefs[0].attachment = 0;
    colorRefs[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorRefs[1].attachment = 1;
    colorRefs[1].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 2;
    subpass.pColorAttachments = colorRefs;

    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    dependency.srcAccessMask = 0;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    renderPassInfo.attachmentCount = 2;
    renderPassInfo.pAttachments = colorAttachments;
    renderPassInfo.subpassCount = 1;
    renderPassInfo.pSubpasses = &subpass;
    renderPassInfo.dependencyCount = 1;
    renderPassInfo.pDependencies = &dependency;

    VkRenderPass renderPass = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(context.getDevice(), &renderPassInfo, nullptr, &renderPass));
    return renderPass;
}

VkRenderPass createRgba16fRenderPass(VulkanContext& context) {
    VkAttachmentDescription colorAttachment{};
    colorAttachment.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    colorAttachment.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    colorAttachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkAttachmentReference colorRef{};
    colorRef.attachment = 0;
    colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;

    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    dependency.srcAccessMask = 0;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    renderPassInfo.attachmentCount = 1;
    renderPassInfo.pAttachments = &colorAttachment;
    renderPassInfo.subpassCount = 1;
    renderPassInfo.pSubpasses = &subpass;
    renderPassInfo.dependencyCount = 1;
    renderPassInfo.pDependencies = &dependency;

    VkRenderPass renderPass = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(context.getDevice(), &renderPassInfo, nullptr, &renderPass));
    return renderPass;
}

}

void ScreenSpaceFluidRenderer::renderOffscreenAndFilter(
    VkCommandBuffer commandBuffer,
    const Camera& camera,
    uint32_t frameIndex,
    VkBuffer particleBuffer,
    uint32_t particleCount,
    uint32_t particleStride,
    float pointScale,
    float particleRadius,
    VkBuffer anisotropyBuffer,
    uint32_t anisotropyStride,
    const LightsUBO* lights) {

    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    updateUbo(idx, camera, pointScale, particleRadius);

    if (lights && idx < m_lightsBuffers.size() && m_lightsBuffers[idx]) {
        m_lightsBuffers[idx]->map();
        m_lightsBuffers[idx]->copyTo(lights, sizeof(*lights));
        m_lightsBuffers[idx]->unmap();
    }

    const bool canClearCaustics = (
        m_causticsRenderPass != VK_NULL_HANDLE &&
        idx < m_causticsFramebuffers.size() &&
        idx < m_causticsImages.size() &&
        m_causticsFramebuffers[idx] != VK_NULL_HANDLE &&
        m_causticsImages[idx]);

    const bool shouldRunFullCaustics = (
        m_causticsEnabled &&
        m_pbfCausticsIntensity > 1e-6f &&
        !m_useExternalCausticsTexture &&
        !m_useExternalCausticsPhotonBuffers &&
        canClearCaustics &&
        m_causticsPhotonsPipeline &&
        m_causticsPhotonsPipelineLayout != VK_NULL_HANDLE &&
        m_causticsPointsPipeline &&
        m_causticsPointsPipelineLayout != VK_NULL_HANDLE &&
        idx < m_causticsPhotonsDescriptorSets.size() &&
        idx < m_causticsPhotonBuffers.size() &&
        m_causticsPhotonBuffers[idx] &&
        m_causticsImages[idx]);

    if (canClearCaustics && !shouldRunFullCaustics) {
        VkRenderPassBeginInfo rp{};
        rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp.renderPass = m_causticsRenderPass;
        rp.framebuffer = m_causticsFramebuffers[idx];
        rp.renderArea.offset = {0, 0};
        rp.renderArea.extent = m_extent;

        VkClearValue clear{};
        clear.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        rp.clearValueCount = 1;
        rp.pClearValues = &clear;

        vkCmdBeginRenderPass(commandBuffer, &rp, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(commandBuffer);

        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = m_causticsImages[idx]->getImage();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             1,
                             &barrier);
    }

    if (particleBuffer == VK_NULL_HANDLE || particleCount == 0 || particleStride == 0) return;

    const bool useAniso = (anisotropyBuffer != VK_NULL_HANDLE && anisotropyStride != 0);

    if (!m_depthThicknessPipeline || m_particleStride != particleStride || (useAniso && m_anisotropyStride != anisotropyStride)) {
        m_particleStride = particleStride;
        m_anisotropyStride = useAniso ? anisotropyStride : m_anisotropyStride;
        createParticlePipelines();
    }

    if (idx >= m_roiDebug.size()) {
        m_roiDebug.resize(MAX_FRAMES_IN_FLIGHT);
    }
    m_roiDebug[idx] = RoiDebugInfo{};
    m_roiDebug[idx].fullDispatchW = m_ssfrExtent.width;
    m_roiDebug[idx].fullDispatchH = m_ssfrExtent.height;

    {
        VkRect2D ssfrRect{};
        ssfrRect.offset = {0, 0};
        ssfrRect.extent = m_ssfrExtent;
        uint32_t valid = 0;

        if (m_enableAdaptiveROI && idx < m_roiReadbackBuffers.size() && m_roiReadbackBuffers[idx] && m_roiReadbackBuffers[idx]->getMappedMemory()) {
            const RoiBufferGpu* roi = reinterpret_cast<const RoiBufferGpu*>(m_roiReadbackBuffers[idx]->getMappedMemory());
            if (roi->valid != 0 && roi->minX != 0xFFFFFFFFu && roi->minY != 0xFFFFFFFFu && roi->maxX >= roi->minX && roi->maxY >= roi->minY) {
                const int32_t pad = static_cast<int32_t>(m_filterRadius) + 16;
                const int32_t x0 = std::max<int32_t>(0, static_cast<int32_t>(roi->minX) - pad);
                const int32_t y0 = std::max<int32_t>(0, static_cast<int32_t>(roi->minY) - pad);
                const int32_t x1 = std::min<int32_t>(static_cast<int32_t>(m_ssfrExtent.width), static_cast<int32_t>(roi->maxX + 1u) + pad);
                const int32_t y1 = std::min<int32_t>(static_cast<int32_t>(m_ssfrExtent.height), static_cast<int32_t>(roi->maxY + 1u) + pad);
                if (x1 > x0 && y1 > y0) {
                    ssfrRect.offset = {x0, y0};
                    ssfrRect.extent = {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0)};
                    valid = 1;
                }
            }
        }

        if (idx >= m_roiSsfrRects.size()) {
            m_roiSsfrRects.resize(MAX_FRAMES_IN_FLIGHT);
            m_roiSwapRects.resize(MAX_FRAMES_IN_FLIGHT);
            m_roiValid.resize(MAX_FRAMES_IN_FLIGHT);
        }

        m_roiSsfrRects[idx] = ssfrRect;
        m_roiValid[idx] = valid;

        VkRect2D swapRect{};
        if (valid == 0) {
            swapRect.offset = {0, 0};
            swapRect.extent = m_extent;
        } else {
            const uint64_t x0 = static_cast<uint64_t>(static_cast<uint32_t>(ssfrRect.offset.x)) * static_cast<uint64_t>(m_resolutionDivisor);
            const uint64_t y0 = static_cast<uint64_t>(static_cast<uint32_t>(ssfrRect.offset.y)) * static_cast<uint64_t>(m_resolutionDivisor);
            const uint64_t x1 = static_cast<uint64_t>(static_cast<uint32_t>(ssfrRect.offset.x) + ssfrRect.extent.width) * static_cast<uint64_t>(m_resolutionDivisor);
            const uint64_t y1 = static_cast<uint64_t>(static_cast<uint32_t>(ssfrRect.offset.y) + ssfrRect.extent.height) * static_cast<uint64_t>(m_resolutionDivisor);

            const uint32_t sx0 = static_cast<uint32_t>(std::min<uint64_t>(x0, m_extent.width));
            const uint32_t sy0 = static_cast<uint32_t>(std::min<uint64_t>(y0, m_extent.height));
            const uint32_t sx1 = static_cast<uint32_t>(std::min<uint64_t>(x1, m_extent.width));
            const uint32_t sy1 = static_cast<uint32_t>(std::min<uint64_t>(y1, m_extent.height));

            swapRect.offset = {static_cast<int32_t>(sx0), static_cast<int32_t>(sy0)};
            swapRect.extent = {std::max(1u, sx1 - sx0), std::max(1u, sy1 - sy0)};
        }

        m_roiSwapRects[idx] = swapRect;
    }

    // Depth + thickness (MRT) pass
    {
        VkRenderPassBeginInfo rp{};
        rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp.renderPass = m_depthThicknessRenderPass;
        rp.framebuffer = m_depthThicknessFramebuffers[idx];
        rp.renderArea.offset = {0, 0};
        rp.renderArea.extent = m_ssfrExtent;

        VkClearValue clears[2]{};
        clears[0].color = {{1.0f, 0.0f, 0.0f, 0.0f}};
        clears[1].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        rp.clearValueCount = 2;
        rp.pClearValues = clears;

        vkCmdBeginRenderPass(commandBuffer, &rp, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(m_ssfrExtent.width);
        viewport.height = static_cast<float>(m_ssfrExtent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = m_ssfrExtent;
        vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        if (m_particlePipelineLayout != VK_NULL_HANDLE) {
            if (useAniso && m_depthThicknessPipelineAniso) {
                m_depthThicknessPipelineAniso->bind(commandBuffer);
            } else if (m_depthThicknessPipeline) {
                m_depthThicknessPipeline->bind(commandBuffer);
            }

            VkDescriptorSet set = m_particleDescriptorSets[idx];
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_particlePipelineLayout, 0, 1, &set, 0, nullptr);

            if (useAniso && m_depthThicknessPipelineAniso) {
                VkBuffer bufs[] = {particleBuffer, anisotropyBuffer};
                VkDeviceSize offsets[] = {0, 0};
                vkCmdBindVertexBuffers(commandBuffer, 0, 2, bufs, offsets);
                vkCmdDraw(commandBuffer, 4, particleCount, 0, 0);
            } else if (m_depthThicknessPipeline) {
                VkDeviceSize offsets[] = {0};
                vkCmdBindVertexBuffers(commandBuffer, 0, 1, &particleBuffer, offsets);
                vkCmdDraw(commandBuffer, particleCount, 1, 0, 0);
            }
        }

        vkCmdEndRenderPass(commandBuffer);
    }

    // Compute filter X then Y.
    {
        VkImageMemoryBarrier preBarriers[2]{};

        preBarriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        preBarriers[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        preBarriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        preBarriers[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        preBarriers[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        preBarriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[0].image = m_depthImages[idx]->getImage();
        preBarriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        preBarriers[0].subresourceRange.baseMipLevel = 0;
        preBarriers[0].subresourceRange.levelCount = 1;
        preBarriers[0].subresourceRange.baseArrayLayer = 0;
        preBarriers[0].subresourceRange.layerCount = 1;

        preBarriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        preBarriers[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        preBarriers[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        preBarriers[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        preBarriers[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        preBarriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[1].image = m_thicknessImages[idx]->getImage();
        preBarriers[1].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        preBarriers[1].subresourceRange.baseMipLevel = 0;
        preBarriers[1].subresourceRange.levelCount = 1;
        preBarriers[1].subresourceRange.baseArrayLayer = 0;
        preBarriers[1].subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             2,
                             preBarriers);
    }

    bool shouldRunRoi = m_enableAdaptiveROI;
    if (shouldRunRoi && idx < m_roiSsfrRects.size() && idx < m_roiValid.size() && m_roiValid[idx] != 0) {
        const uint64_t area = static_cast<uint64_t>(m_roiSsfrRects[idx].extent.width) * static_cast<uint64_t>(m_roiSsfrRects[idx].extent.height);
        const uint64_t fullArea = static_cast<uint64_t>(m_ssfrExtent.width) * static_cast<uint64_t>(m_ssfrExtent.height);
        if (fullArea > 0 && area * 100ull >= fullArea * 90ull) {
            shouldRunRoi = ((frameIndex & 7u) == 0u);
        }
    }

    m_roiDebug[idx].ranRoi = shouldRunRoi ? 1u : 0u;

    if (shouldRunRoi &&
        m_roiPipeline &&
        m_roiPipelineLayout != VK_NULL_HANDLE &&
        idx < m_roiBuffers.size() &&
        idx < m_roiReadbackBuffers.size() &&
        idx < m_roiDescriptorSets.size() &&
        m_roiBuffers[idx] &&
        m_roiReadbackBuffers[idx]) {

        RoiBufferGpu init{};
        init.minX = 0xFFFFFFFFu;
        init.minY = 0xFFFFFFFFu;
        init.maxX = 0u;
        init.maxY = 0u;
        init.valid = 0u;
        init.pad0 = 0u;

        vkCmdUpdateBuffer(commandBuffer, m_roiBuffers[idx]->getBuffer(), 0, sizeof(init), &init);

        {
            VkBufferMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = m_roiBuffers[idx]->getBuffer();
            barrier.offset = 0;
            barrier.size = sizeof(RoiBufferGpu);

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

        m_roiPipeline->bind(commandBuffer);
        VkDescriptorSet set = m_roiDescriptorSets[idx];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_roiPipelineLayout, 0, 1, &set, 0, nullptr);

        const uint32_t roiGroupX = (m_ssfrExtent.width + 31) / 32;
        const uint32_t roiGroupY = (m_ssfrExtent.height + 31) / 32;
        vkCmdDispatch(commandBuffer, roiGroupX, roiGroupY, 1);

        {
            VkBufferMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = m_roiBuffers[idx]->getBuffer();
            barrier.offset = 0;
            barrier.size = sizeof(RoiBufferGpu);

            vkCmdPipelineBarrier(commandBuffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,
                                 0,
                                 nullptr,
                                 1,
                                 &barrier,
                                 0,
                                 nullptr);
        }

        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = 0;
        region.size = sizeof(RoiBufferGpu);
        vkCmdCopyBuffer(commandBuffer, m_roiBuffers[idx]->getBuffer(), m_roiReadbackBuffers[idx]->getBuffer(), 1, &region);
    }

    VkRect2D dispatchRect{};
    if (m_enableAdaptiveROI && idx < m_roiSsfrRects.size() && m_roiValid[idx] != 0) {
        dispatchRect = m_roiSsfrRects[idx];
    } else {
        dispatchRect.offset = {0, 0};
        dispatchRect.extent = m_ssfrExtent;
    }

    const uint32_t groupCountX = (dispatchRect.extent.width + 7) / 8;
    const uint32_t groupCountY = (dispatchRect.extent.height + 7) / 8;
    const int32_t baseCoord[2] = { dispatchRect.offset.x, dispatchRect.offset.y };

    {
        const uint64_t area = static_cast<uint64_t>(dispatchRect.extent.width) * static_cast<uint64_t>(dispatchRect.extent.height);
        const uint64_t fullArea = static_cast<uint64_t>(m_ssfrExtent.width) * static_cast<uint64_t>(m_ssfrExtent.height);
        m_roiDebug[idx].valid = (m_enableAdaptiveROI && idx < m_roiValid.size()) ? m_roiValid[idx] : 0u;
        m_roiDebug[idx].x = dispatchRect.offset.x;
        m_roiDebug[idx].y = dispatchRect.offset.y;
        m_roiDebug[idx].w = dispatchRect.extent.width;
        m_roiDebug[idx].h = dispatchRect.extent.height;
        m_roiDebug[idx].coverage = (fullArea > 0) ? (static_cast<float>(area) / static_cast<float>(fullArea)) : 1.0f;
        m_roiDebug[idx].dispatchW = dispatchRect.extent.width;
        m_roiDebug[idx].dispatchH = dispatchRect.extent.height;
    }

    if (m_filterPipelineX && m_filterPipelineLayout != VK_NULL_HANDLE) {
        m_filterPipelineX->bind(commandBuffer);
        VkDescriptorSet set = m_filterXDescriptorSets[idx];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_filterPipelineLayout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(commandBuffer, m_filterPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(baseCoord), baseCoord);
        vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);
    }

    {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = m_filteredTmpImages[idx]->getImage();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             1,
                             &barrier);
    }

    if (m_filterPipelineY && m_filterPipelineLayout != VK_NULL_HANDLE) {
        m_filterPipelineY->bind(commandBuffer);
        VkDescriptorSet set = m_filterYDescriptorSets[idx];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_filterPipelineLayout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(commandBuffer, m_filterPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(baseCoord), baseCoord);
        vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);
    }

    {
        VkImageMemoryBarrier postBarrier{};
        postBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        postBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        postBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        postBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        postBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        postBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postBarrier.image = m_filteredDepthImages[idx]->getImage();
        postBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        postBarrier.subresourceRange.baseMipLevel = 0;
        postBarrier.subresourceRange.levelCount = 1;
        postBarrier.subresourceRange.baseArrayLayer = 0;
        postBarrier.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             1,
                             &postBarrier);
    }

    const bool thicknessFilterActive = (m_enableThicknessFilter || m_glassWaterShadingEnabled);

    if (m_thicknessFilterPipelineX && m_thicknessFilterPipelineLayout != VK_NULL_HANDLE) {
        if (thicknessFilterActive) {
            m_thicknessFilterPipelineX->bind(commandBuffer);
            VkDescriptorSet set = m_thicknessFilterXDescriptorSets[idx];
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_thicknessFilterPipelineLayout, 0, 1, &set, 0, nullptr);
            vkCmdPushConstants(commandBuffer, m_thicknessFilterPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(baseCoord), baseCoord);
            vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);
        }
    }

    if (thicknessFilterActive) {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = m_filteredThicknessTmpImages[idx]->getImage();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             1,
                             &barrier);
    }

    if (m_thicknessFilterPipelineY && m_thicknessFilterPipelineLayout != VK_NULL_HANDLE) {
        if (thicknessFilterActive) {
            m_thicknessFilterPipelineY->bind(commandBuffer);
            VkDescriptorSet set = m_thicknessFilterYDescriptorSets[idx];
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_thicknessFilterPipelineLayout, 0, 1, &set, 0, nullptr);
            vkCmdPushConstants(commandBuffer, m_thicknessFilterPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(baseCoord), baseCoord);
            vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);
        }
    }

    if (m_useGeneratedCausticsMask &&
        m_causticsMaskPipeline &&
        m_causticsMaskPipelineLayout != VK_NULL_HANDLE &&
        idx < m_causticsMaskDescriptorSets.size() &&
        idx < m_causticsMaskImages.size() &&
        m_causticsMaskImages[idx]) {

        if (thicknessFilterActive) {
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = m_filteredThicknessImages[idx]->getImage();
            barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            barrier.subresourceRange.baseMipLevel = 0;
            barrier.subresourceRange.levelCount = 1;
            barrier.subresourceRange.baseArrayLayer = 0;
            barrier.subresourceRange.layerCount = 1;

            vkCmdPipelineBarrier(commandBuffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,
                                 0,
                                 nullptr,
                                 0,
                                 nullptr,
                                 1,
                                 &barrier);
        }

        const uint32_t causticsGroupX = (m_ssfrExtent.width + 7) / 8;
        const uint32_t causticsGroupY = (m_ssfrExtent.height + 7) / 8;
        const int32_t causticsBaseCoord[2] = { 0, 0 };

        m_causticsMaskPipeline->bind(commandBuffer);
        VkDescriptorSet set = m_causticsMaskDescriptorSets[idx];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_causticsMaskPipelineLayout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(commandBuffer, m_causticsMaskPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(causticsBaseCoord), causticsBaseCoord);
        vkCmdDispatch(commandBuffer, causticsGroupX, causticsGroupY, 1);
    }

    if (!m_useExternalCausticsPhotonBuffers &&
        m_causticsEnabled &&
        m_pbfCausticsIntensity > 1e-6f &&
        m_causticsPhotonsPipeline &&
        m_causticsPhotonsPipelineLayout != VK_NULL_HANDLE &&
        m_causticsPointsPipeline &&
        m_causticsPointsPipelineLayout != VK_NULL_HANDLE &&
        m_causticsRenderPass != VK_NULL_HANDLE &&
        idx < m_causticsPhotonsDescriptorSets.size() &&
        idx < m_causticsPhotonBuffers.size() &&
        idx < m_causticsImages.size() &&
        idx < m_causticsFramebuffers.size() &&
        m_causticsPhotonBuffers[idx] &&
        m_causticsImages[idx] &&
        m_causticsFramebuffers[idx] != VK_NULL_HANDLE) {

        {
            VkBufferMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = m_causticsPhotonBuffers[idx]->getBuffer();
            barrier.offset = 0;
            barrier.size = VK_WHOLE_SIZE;

            vkCmdPipelineBarrier(commandBuffer,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,
                                 0,
                                 nullptr,
                                 1,
                                 &barrier,
                                 0,
                                 nullptr);
        }

        {
            const int32_t baseCoord0[2] = {0, 0};
            const uint32_t groupX = (m_ssfrExtent.width + 7) / 8;
            const uint32_t groupY = (m_ssfrExtent.height + 7) / 8;

            m_causticsPhotonsPipeline->bind(commandBuffer);
            VkDescriptorSet set = m_causticsPhotonsDescriptorSets[idx];
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_causticsPhotonsPipelineLayout, 0, 1, &set, 0, nullptr);
            vkCmdPushConstants(commandBuffer, m_causticsPhotonsPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(baseCoord0), baseCoord0);
            vkCmdDispatch(commandBuffer, groupX, groupY, 1);
        }

        {
            VkBufferMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = m_causticsPhotonBuffers[idx]->getBuffer();
            barrier.offset = 0;
            barrier.size = VK_WHOLE_SIZE;

            vkCmdPipelineBarrier(commandBuffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                                 0,
                                 0,
                                 nullptr,
                                 1,
                                 &barrier,
                                 0,
                                 nullptr);
        }
        rasterizeAndPostprocessCaustics(commandBuffer, camera, frameIndex, m_ssfrExtent);
    }

    {
        VkImageMemoryBarrier postBarriers[4]{};
        uint32_t barrierCount = 0;

        postBarriers[barrierCount].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        postBarriers[barrierCount].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        postBarriers[barrierCount].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        postBarriers[barrierCount].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        postBarriers[barrierCount].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        postBarriers[barrierCount].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postBarriers[barrierCount].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postBarriers[barrierCount].image = m_filteredDepthImages[idx]->getImage();
        postBarriers[barrierCount].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        postBarriers[barrierCount].subresourceRange.baseMipLevel = 0;
        postBarriers[barrierCount].subresourceRange.levelCount = 1;
        postBarriers[barrierCount].subresourceRange.baseArrayLayer = 0;
        postBarriers[barrierCount].subresourceRange.layerCount = 1;
        barrierCount++;

        if (thicknessFilterActive) {
            postBarriers[barrierCount].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            postBarriers[barrierCount].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            postBarriers[barrierCount].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            postBarriers[barrierCount].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            postBarriers[barrierCount].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            postBarriers[barrierCount].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postBarriers[barrierCount].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postBarriers[barrierCount].image = m_filteredThicknessImages[idx]->getImage();
            postBarriers[barrierCount].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            postBarriers[barrierCount].subresourceRange.baseMipLevel = 0;
            postBarriers[barrierCount].subresourceRange.levelCount = 1;
            postBarriers[barrierCount].subresourceRange.baseArrayLayer = 0;
            postBarriers[barrierCount].subresourceRange.layerCount = 1;
            barrierCount++;
        }

        if (m_useGeneratedCausticsMask && idx < m_causticsMaskImages.size() && m_causticsMaskImages[idx]) {
            postBarriers[barrierCount].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            postBarriers[barrierCount].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            postBarriers[barrierCount].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            postBarriers[barrierCount].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            postBarriers[barrierCount].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            postBarriers[barrierCount].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postBarriers[barrierCount].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postBarriers[barrierCount].image = m_causticsMaskImages[idx]->getImage();
            postBarriers[barrierCount].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            postBarriers[barrierCount].subresourceRange.baseMipLevel = 0;
            postBarriers[barrierCount].subresourceRange.levelCount = 1;
            postBarriers[barrierCount].subresourceRange.baseArrayLayer = 0;
            postBarriers[barrierCount].subresourceRange.layerCount = 1;
            barrierCount++;
        }

        if (idx < m_causticsImages.size() && m_causticsImages[idx]) {
            postBarriers[barrierCount].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            postBarriers[barrierCount].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            postBarriers[barrierCount].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            postBarriers[barrierCount].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            postBarriers[barrierCount].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            postBarriers[barrierCount].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postBarriers[barrierCount].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postBarriers[barrierCount].image = m_causticsImages[idx]->getImage();
            postBarriers[barrierCount].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            postBarriers[barrierCount].subresourceRange.baseMipLevel = 0;
            postBarriers[barrierCount].subresourceRange.levelCount = 1;
            postBarriers[barrierCount].subresourceRange.baseArrayLayer = 0;
            postBarriers[barrierCount].subresourceRange.layerCount = 1;
            barrierCount++;
        }

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             barrierCount,
                             postBarriers);
    }
}

void ScreenSpaceFluidRenderer::rasterizeAndPostprocessCaustics(
    VkCommandBuffer commandBuffer,
    const Camera& camera,
    uint32_t frameIndex,
    VkExtent2D photonExtent) {
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (!m_causticsEnabled ||
        m_pbfCausticsIntensity <= 1e-6f ||
        m_causticsPointsPipeline == nullptr ||
        m_causticsPointsPipelineLayout == VK_NULL_HANDLE ||
        m_causticsRenderPass == VK_NULL_HANDLE ||
        idx >= m_causticsPointsDescriptorSets.size() ||
        idx >= m_causticsImages.size() ||
        idx >= m_causticsFramebuffers.size() ||
        m_causticsImages[idx] == nullptr ||
        m_causticsFramebuffers[idx] == VK_NULL_HANDLE) {
        return;
    }

    if (photonExtent.width == 0 || photonExtent.height == 0) {
        return;
    }

    {
        VkRenderPassBeginInfo rp{};
        rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp.renderPass = m_causticsRenderPass;
        rp.framebuffer = m_causticsFramebuffers[idx];
        rp.renderArea.offset = {0, 0};
        rp.renderArea.extent = m_extent;

        VkClearValue clear{};
        clear.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        rp.clearValueCount = 1;
        rp.pClearValues = &clear;

        vkCmdBeginRenderPass(commandBuffer, &rp, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(m_extent.width);
        viewport.height = static_cast<float>(m_extent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = m_extent;
        vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        m_causticsPointsPipeline->bind(commandBuffer);

        CausticsPointsPushConstants pc{};
        pc.viewProj = camera.getProjection() * camera.getView();
        pc.gridInfo = glm::uvec4(photonExtent.width, photonExtent.height, 0u, 0u);
        vkCmdPushConstants(commandBuffer, m_causticsPointsPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(CausticsPointsPushConstants), &pc);

        VkDescriptorSet set = m_causticsPointsDescriptorSets[idx];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_causticsPointsPipelineLayout, 0, 1, &set, 0, nullptr);

        const uint32_t photonVertexCount = photonExtent.width * photonExtent.height * 3u;
        vkCmdDraw(commandBuffer, photonVertexCount, 1, 0, 0);

        vkCmdEndRenderPass(commandBuffer);
    }

    if (m_causticsDiscardPipeline && m_causticsBlurPipeline &&
        m_causticsDiscardPipelineLayout != VK_NULL_HANDLE &&
        m_causticsBlurPipelineLayout != VK_NULL_HANDLE &&
        idx < m_causticsDiscardDescriptorSets.size() &&
        idx < m_causticsBlurXDescriptorSets.size() &&
        idx < m_causticsBlurYDescriptorSets.size() &&
        idx < m_causticsBlurImages.size() &&
        m_causticsBlurImages[idx]) {

        struct DiscardPC {
            int32_t sizeX;
            int32_t sizeY;
            float   photonEnergy;
            int32_t minPhotons;
        };
        struct BlurPC {
            int32_t sizeX;
            int32_t sizeY;
            int32_t horizontal;
            int32_t pad0;
        };

        const uint32_t gx = (m_extent.width  + 7u) / 8u;
        const uint32_t gy = (m_extent.height + 7u) / 8u;

        auto imgBarrier = [](VkImage img, VkAccessFlags src, VkAccessFlags dst) {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.srcAccessMask = src;
            b.dstAccessMask = dst;
            b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            b.subresourceRange.baseMipLevel = 0;
            b.subresourceRange.levelCount = 1;
            b.subresourceRange.baseArrayLayer = 0;
            b.subresourceRange.layerCount = 1;
            return b;
        };

        const float basePhotonEnergy = 0.002f;

        {
            const bool runPhotonDiscard = (basePhotonEnergy > 1e-6f && m_causticsMinPhotons > 0);
            VkImageMemoryBarrier b = imgBarrier(
                m_causticsImages[idx]->getImage(),
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                runPhotonDiscard ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : VK_ACCESS_SHADER_READ_BIT);
            vkCmdPipelineBarrier(commandBuffer,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &b);
        }

        auto dispatchDiscard = [&]() {
            DiscardPC dpc{};
            dpc.sizeX = static_cast<int32_t>(m_extent.width);
            dpc.sizeY = static_cast<int32_t>(m_extent.height);
            dpc.photonEnergy = basePhotonEnergy;
            dpc.minPhotons = m_causticsMinPhotons;

            m_causticsDiscardPipeline->bind(commandBuffer);
            VkDescriptorSet set = m_causticsDiscardDescriptorSets[idx];
            vkCmdBindDescriptorSets(commandBuffer,
                VK_PIPELINE_BIND_POINT_COMPUTE, m_causticsDiscardPipelineLayout,
                0, 1, &set, 0, nullptr);
            vkCmdPushConstants(commandBuffer, m_causticsDiscardPipelineLayout,
                VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DiscardPC), &dpc);
            vkCmdDispatch(commandBuffer, gx, gy, 1);
        };

        const bool runPhotonDiscard = (basePhotonEnergy > 1e-6f && m_causticsMinPhotons > 0);
        if (runPhotonDiscard) {
            dispatchDiscard();

            VkImageMemoryBarrier b = imgBarrier(
                m_causticsImages[idx]->getImage(),
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
            vkCmdPipelineBarrier(commandBuffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &b);
        }

        m_causticsBlurPipeline->bind(commandBuffer);
        const int blurIters = std::max(0, m_causticsBlurIterations);
        for (int iter = 0; iter < blurIters; ++iter) {
            {
                BlurPC bpc{};
                bpc.sizeX = static_cast<int32_t>(m_extent.width);
                bpc.sizeY = static_cast<int32_t>(m_extent.height);
                bpc.horizontal = 1;
                bpc.pad0 = 0;

                VkDescriptorSet set = m_causticsBlurXDescriptorSets[idx];
                vkCmdBindDescriptorSets(commandBuffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE, m_causticsBlurPipelineLayout,
                    0, 1, &set, 0, nullptr);
                vkCmdPushConstants(commandBuffer, m_causticsBlurPipelineLayout,
                    VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlurPC), &bpc);
                vkCmdDispatch(commandBuffer, gx, gy, 1);
            }

            {
                VkImageMemoryBarrier bs[2];
                bs[0] = imgBarrier(m_causticsBlurImages[idx]->getImage(),
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                bs[1] = imgBarrier(m_causticsImages[idx]->getImage(),
                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                vkCmdPipelineBarrier(commandBuffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, 2, bs);
            }

            {
                BlurPC bpc{};
                bpc.sizeX = static_cast<int32_t>(m_extent.width);
                bpc.sizeY = static_cast<int32_t>(m_extent.height);
                bpc.horizontal = 0;
                bpc.pad0 = 0;

                VkDescriptorSet set = m_causticsBlurYDescriptorSets[idx];
                vkCmdBindDescriptorSets(commandBuffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE, m_causticsBlurPipelineLayout,
                    0, 1, &set, 0, nullptr);
                vkCmdPushConstants(commandBuffer, m_causticsBlurPipelineLayout,
                    VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlurPC), &bpc);
                vkCmdDispatch(commandBuffer, gx, gy, 1);
            }

            {
                const bool needBlurWriteBarrier = (iter + 1 < blurIters);
                VkImageMemoryBarrier bs[2];
                uint32_t bc = 0;
                bs[bc++] = imgBarrier(m_causticsImages[idx]->getImage(),
                    VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                if (needBlurWriteBarrier) {
                    bs[bc++] = imgBarrier(m_causticsBlurImages[idx]->getImage(),
                        VK_ACCESS_SHADER_READ_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT);
                }
                vkCmdPipelineBarrier(commandBuffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, bc, bs);
            }
        }

        if (runPhotonDiscard) {
            dispatchDiscard();
        }
    }

    {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = m_causticsImages[idx]->getImage();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &barrier);
    }
}

void ScreenSpaceFluidRenderer::renderCausticsFromPhotons(
    VkCommandBuffer commandBuffer,
    const Camera& camera,
    uint32_t frameIndex) {
    if (!m_useExternalCausticsPhotonBuffers) {
        return;
    }

    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (idx >= m_externalCausticsPhotonBuffers.size() ||
        m_externalCausticsPhotonBuffers[idx] == VK_NULL_HANDLE) {
        return;
    }

    rasterizeAndPostprocessCaustics(commandBuffer, camera, frameIndex, m_externalCausticsPhotonExtent);
}

void ScreenSpaceFluidRenderer::composite(VkCommandBuffer commandBuffer, uint32_t frameIndex, const LightsUBO& lights) {
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;

    if (!m_compositePipeline || m_compositePipelineLayout == VK_NULL_HANDLE) return;

    if (idx < m_lightsBuffers.size() && m_lightsBuffers[idx]) {
        m_lightsBuffers[idx]->map();
        m_lightsBuffers[idx]->copyTo(&lights, sizeof(lights));
        m_lightsBuffers[idx]->unmap();
    }

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(m_extent.width);
    viewport.height = static_cast<float>(m_extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

    VkRect2D scissor{};
    if (m_enableAdaptiveROI && idx < m_roiSwapRects.size() && idx < m_roiValid.size() && m_roiValid[idx] != 0) {
        scissor = m_roiSwapRects[idx];
    } else {
        scissor.offset = {0, 0};
        scissor.extent = m_extent;
    }
    vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

    m_compositePipeline->bind(commandBuffer);
    VkDescriptorSet set = m_compositeDescriptorSets[idx];
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_compositePipelineLayout, 0, 1, &set, 0, nullptr);

    vkCmdDraw(commandBuffer, 3, 1, 0, 0);
}

void ScreenSpaceFluidRenderer::compositeClear(VkCommandBuffer commandBuffer, uint32_t frameIndex, const LightsUBO& lights) {
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;

    if (!m_compositeClearPipeline || m_compositePipelineLayout == VK_NULL_HANDLE) return;

    if (idx < m_lightsBuffers.size() && m_lightsBuffers[idx]) {
        m_lightsBuffers[idx]->map();
        m_lightsBuffers[idx]->copyTo(&lights, sizeof(lights));
        m_lightsBuffers[idx]->unmap();
    }

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(m_extent.width);
    viewport.height = static_cast<float>(m_extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

    VkRect2D scissor{};
    if (m_enableAdaptiveROI && idx < m_roiSwapRects.size() && idx < m_roiValid.size() && m_roiValid[idx] != 0) {
        scissor = m_roiSwapRects[idx];
    } else {
        scissor.offset = {0, 0};
        scissor.extent = m_extent;
    }
    vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

    m_compositeClearPipeline->bind(commandBuffer);
    VkDescriptorSet set = m_compositeDescriptorSets[idx];
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_compositePipelineLayout, 0, 1, &set, 0, nullptr);
    vkCmdDraw(commandBuffer, 3, 1, 0, 0);
}

void ScreenSpaceFluidRenderer::createDescriptorPool() {
    m_descriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(MAX_FRAMES_IN_FLIGHT * 16)
        .addPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAX_FRAMES_IN_FLIGHT * 24)
        .addPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_FRAMES_IN_FLIGHT * 48)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, MAX_FRAMES_IN_FLIGHT * 24)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_FRAMES_IN_FLIGHT * 16)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();
}

void ScreenSpaceFluidRenderer::createDescriptorSetLayouts() {
    m_particleSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();

    m_filterSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    m_thicknessFilterSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    m_compositeSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(10, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();

    m_roiSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    m_causticsMaskSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    m_causticsPhotonsSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    m_causticsPointsSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT)
        .build();

    // PBF post-process: discard-too-few-photons reads/writes the caustics
    // accumulation image in-place; blur reads one storage image and writes
    // another (ping-pong).  Both use rgba16f storage images.
    m_causticsDiscardSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    m_causticsBlurSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();
}

void ScreenSpaceFluidRenderer::createPipelineLayouts() {
    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_particleSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_particlePipelineLayout));
    }

    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_filterSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VkPushConstantRange range{};
        range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        range.offset = 0;
        range.size = sizeof(int32_t) * 2;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_filterPipelineLayout));
    }

    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_thicknessFilterSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VkPushConstantRange range{};
        range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        range.offset = 0;
        range.size = sizeof(int32_t) * 2;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_thicknessFilterPipelineLayout));
    }

    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_compositeSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_compositePipelineLayout));
    }

    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_roiSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_roiPipelineLayout));
    }

    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_causticsMaskSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VkPushConstantRange range{};
        range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        range.offset = 0;
        range.size = sizeof(int32_t) * 2;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_causticsMaskPipelineLayout));
    }

    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_causticsPhotonsSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VkPushConstantRange range{};
        range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        range.offset = 0;
        range.size = sizeof(int32_t) * 2;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_causticsPhotonsPipelineLayout));
    }

    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_causticsPointsSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VkPushConstantRange range{};
        range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        range.offset = 0;
        range.size = sizeof(CausticsPointsPushConstants);
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_causticsPointsPipelineLayout));
    }

    // PBF discard pass push constants: (ivec2 size, float photonEnergy, int minPhotons) = 16 bytes
    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_causticsDiscardSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VkPushConstantRange range{};
        range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        range.offset = 0;
        range.size = sizeof(int32_t) * 2 + sizeof(float) + sizeof(int32_t); // 16 bytes
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_causticsDiscardPipelineLayout));
    }

    // PBF blur pass push constants: (ivec2 size, int horizontal, int pad0) = 16 bytes
    {
        std::vector<VkDescriptorSetLayout> setLayouts = { m_causticsBlurSetLayout->getDescriptorSetLayout() };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        info.pSetLayouts = setLayouts.data();
        VkPushConstantRange range{};
        range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        range.offset = 0;
        range.size = sizeof(int32_t) * 4; // 16 bytes
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_causticsBlurPipelineLayout));
    }
}

void ScreenSpaceFluidRenderer::createRenderPasses() {
    m_depthThicknessRenderPass = createR32x2RenderPass(m_context);
    m_depthRenderPass = createR32RenderPass(m_context);
    m_thicknessRenderPass = createR32RenderPass(m_context);
    m_causticsRenderPass = createRgba16fRenderPass(m_context);
}

void ScreenSpaceFluidRenderer::createPipelines() {
    createParticlePipelines();

    // Filters
    m_filterPipelineX = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/ssfr_filter_x.comp.spv", m_filterPipelineLayout);
    m_filterPipelineY = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/ssfr_filter_y.comp.spv", m_filterPipelineLayout);

    m_thicknessFilterPipelineX = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/ssfr_thickness_filter_x.comp.spv", m_thicknessFilterPipelineLayout);
    m_thicknessFilterPipelineY = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/ssfr_thickness_filter_y.comp.spv", m_thicknessFilterPipelineLayout);

    if (m_roiPipelineLayout != VK_NULL_HANDLE) {
        m_roiPipeline = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/ssfr_roi.comp.spv", m_roiPipelineLayout);
    }

    if (m_causticsMaskPipelineLayout != VK_NULL_HANDLE) {
        m_causticsMaskPipeline = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/ssfr_caustics_mask.comp.spv", m_causticsMaskPipelineLayout);
    }

    if (m_causticsPhotonsPipelineLayout != VK_NULL_HANDLE) {
        m_causticsPhotonsPipeline = std::make_unique<ComputePipeline>(m_context, "shaders/fluid/ssfr_caustics_photons.comp.spv", m_causticsPhotonsPipelineLayout);
    }

    if (m_causticsPointsPipelineLayout != VK_NULL_HANDLE && m_causticsRenderPass != VK_NULL_HANDLE) {
        PipelineConfigInfo pipelineConfig{};
        Pipeline::defaultPipelineConfigInfo(pipelineConfig);
        pipelineConfig.multisampleInfo.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        pipelineConfig.renderPass = m_causticsRenderPass;
        pipelineConfig.pipelineLayout = m_causticsPointsPipelineLayout;

        pipelineConfig.bindingDescriptions.clear();
        pipelineConfig.attributeDescriptions.clear();

        pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
        pipelineConfig.depthStencilInfo.depthTestEnable = VK_FALSE;
        pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;

        pipelineConfig.colorBlendAttachments.clear();
        VkPipelineColorBlendAttachmentState blend{};
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.colorBlendOp = VK_BLEND_OP_ADD;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.alphaBlendOp = VK_BLEND_OP_ADD;
        blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        pipelineConfig.colorBlendAttachments.push_back(blend);

        m_causticsPointsPipeline = std::make_unique<Pipeline>(
            m_context,
            "shaders/fluid/ssfr_caustics_points.vert.spv",
            "shaders/fluid/ssfr_caustics_points.frag.spv",
            pipelineConfig);
    }

    // PBF post-process compute pipelines (ported from
    // PositionBasedFluids/src/renderer/shader/sceneWithCaustics).
    if (m_causticsDiscardPipelineLayout != VK_NULL_HANDLE) {
        m_causticsDiscardPipeline = std::make_unique<ComputePipeline>(
            m_context, "shaders/fluid/ssfr_caustics_discard.comp.spv", m_causticsDiscardPipelineLayout);
    }
    if (m_causticsBlurPipelineLayout != VK_NULL_HANDLE) {
        m_causticsBlurPipeline = std::make_unique<ComputePipeline>(
            m_context, "shaders/fluid/ssfr_caustics_blur.comp.spv", m_causticsBlurPipelineLayout);
    }

    // Composite pipeline (fullscreen triangle)
    {
        PipelineConfigInfo pipelineConfig{};
        Pipeline::defaultPipelineConfigInfo(pipelineConfig);
        pipelineConfig.multisampleInfo.rasterizationSamples = m_msaaSamples;
        pipelineConfig.renderPass = m_swapchainRenderPass;
        pipelineConfig.pipelineLayout = m_compositePipelineLayout;

        pipelineConfig.bindingDescriptions.clear();
        pipelineConfig.attributeDescriptions.clear();

        pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
        pipelineConfig.depthStencilInfo.depthTestEnable = VK_TRUE;
        pipelineConfig.depthStencilInfo.depthWriteEnable = VK_TRUE;
        pipelineConfig.depthStencilInfo.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        m_compositePipeline = std::make_unique<Pipeline>(
            m_context,
            "shaders/postprocess/fullscreen.vert.spv",
            "shaders/fluid/ssfr_composite.frag.spv",
            pipelineConfig);
    }

    {
        PipelineConfigInfo pipelineConfig{};
        Pipeline::defaultPipelineConfigInfo(pipelineConfig);
        pipelineConfig.multisampleInfo.rasterizationSamples = m_msaaSamples;
        pipelineConfig.renderPass = m_swapchainRenderPass;
        pipelineConfig.pipelineLayout = m_compositePipelineLayout;

        pipelineConfig.bindingDescriptions.clear();
        pipelineConfig.attributeDescriptions.clear();

        pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
        pipelineConfig.depthStencilInfo.depthTestEnable = VK_TRUE;
        pipelineConfig.depthStencilInfo.depthWriteEnable = VK_TRUE;
        pipelineConfig.depthStencilInfo.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        m_compositeClearPipeline = std::make_unique<Pipeline>(
            m_context,
            "shaders/postprocess/fullscreen.vert.spv",
            "shaders/fluid/ssfr_composite_clear.frag.spv",
            pipelineConfig);
    }
}

void ScreenSpaceFluidRenderer::createParticlePipelines() {
    m_depthThicknessPipeline.reset();
    m_depthThicknessPipelineAniso.reset();
    m_depthPipeline.reset();
    m_thicknessPipeline.reset();

    if (m_particleStride == 0 || m_particlePipelineLayout == VK_NULL_HANDLE) return;

    // Particle depth + thickness MRT pipeline
    {
        PipelineConfigInfo pipelineConfig{};
        Pipeline::defaultPipelineConfigInfo(pipelineConfig);
        pipelineConfig.multisampleInfo.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        pipelineConfig.renderPass = m_depthThicknessRenderPass;
        pipelineConfig.pipelineLayout = m_particlePipelineLayout;

        pipelineConfig.bindingDescriptions.clear();
        pipelineConfig.attributeDescriptions.clear();

        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = m_particleStride;
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        pipelineConfig.bindingDescriptions.push_back(binding);

        VkVertexInputAttributeDescription attrib{};
        attrib.binding = 0;
        attrib.location = 0;
        attrib.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attrib.offset = 0;
        pipelineConfig.attributeDescriptions.push_back(attrib);

        pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;

        pipelineConfig.depthStencilInfo.depthTestEnable = VK_FALSE;
        pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;

        pipelineConfig.colorBlendAttachments.clear();

        VkPipelineColorBlendAttachmentState depthBlend{};
        depthBlend.blendEnable = VK_TRUE;
        depthBlend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        depthBlend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        depthBlend.colorBlendOp = VK_BLEND_OP_MIN;
        depthBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        depthBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        depthBlend.alphaBlendOp = VK_BLEND_OP_MIN;
        depthBlend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;

        VkPipelineColorBlendAttachmentState thicknessBlend{};
        thicknessBlend.blendEnable = VK_TRUE;
        thicknessBlend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        thicknessBlend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        thicknessBlend.colorBlendOp = VK_BLEND_OP_ADD;
        thicknessBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        thicknessBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        thicknessBlend.alphaBlendOp = VK_BLEND_OP_ADD;
        thicknessBlend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;

        pipelineConfig.colorBlendAttachments.push_back(depthBlend);
        pipelineConfig.colorBlendAttachments.push_back(thicknessBlend);

        m_depthThicknessPipeline = std::make_unique<Pipeline>(
            m_context,
            "shaders/fluid/ssfr_particles.vert.spv",
            "shaders/fluid/ssfr_particles_mrt.frag.spv",
            pipelineConfig);
    }

    // Particle depth + thickness MRT pipeline (anisotropic ellipsoid billboard)
    if (m_anisotropyStride != 0) {
        PipelineConfigInfo pipelineConfig{};
        Pipeline::defaultPipelineConfigInfo(pipelineConfig);
        pipelineConfig.multisampleInfo.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        pipelineConfig.renderPass = m_depthThicknessRenderPass;
        pipelineConfig.pipelineLayout = m_particlePipelineLayout;

        pipelineConfig.bindingDescriptions.clear();
        pipelineConfig.attributeDescriptions.clear();

        VkVertexInputBindingDescription binding0{};
        binding0.binding = 0;
        binding0.stride = m_particleStride;
        binding0.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
        pipelineConfig.bindingDescriptions.push_back(binding0);

        VkVertexInputBindingDescription binding1{};
        binding1.binding = 1;
        binding1.stride = m_anisotropyStride;
        binding1.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
        pipelineConfig.bindingDescriptions.push_back(binding1);

        VkVertexInputAttributeDescription attrib0{};
        attrib0.binding = 0;
        attrib0.location = 0;
        attrib0.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attrib0.offset = 0;
        pipelineConfig.attributeDescriptions.push_back(attrib0);

        VkVertexInputAttributeDescription attrib1{};
        attrib1.binding = 1;
        attrib1.location = 1;
        attrib1.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attrib1.offset = 0;
        pipelineConfig.attributeDescriptions.push_back(attrib1);

        VkVertexInputAttributeDescription attrib2{};
        attrib2.binding = 1;
        attrib2.location = 2;
        attrib2.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attrib2.offset = sizeof(float) * 4u;
        pipelineConfig.attributeDescriptions.push_back(attrib2);

        VkVertexInputAttributeDescription attrib3{};
        attrib3.binding = 1;
        attrib3.location = 3;
        attrib3.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attrib3.offset = sizeof(float) * 8u;
        pipelineConfig.attributeDescriptions.push_back(attrib3);

        pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;

        pipelineConfig.depthStencilInfo.depthTestEnable = VK_FALSE;
        pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;

        pipelineConfig.colorBlendAttachments.clear();

        VkPipelineColorBlendAttachmentState depthBlend{};
        depthBlend.blendEnable = VK_TRUE;
        depthBlend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        depthBlend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        depthBlend.colorBlendOp = VK_BLEND_OP_MIN;
        depthBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        depthBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        depthBlend.alphaBlendOp = VK_BLEND_OP_MIN;
        depthBlend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;

        VkPipelineColorBlendAttachmentState thicknessBlend{};
        thicknessBlend.blendEnable = VK_TRUE;
        thicknessBlend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        thicknessBlend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        thicknessBlend.colorBlendOp = VK_BLEND_OP_ADD;
        thicknessBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        thicknessBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        thicknessBlend.alphaBlendOp = VK_BLEND_OP_ADD;
        thicknessBlend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;

        pipelineConfig.colorBlendAttachments.push_back(depthBlend);
        pipelineConfig.colorBlendAttachments.push_back(thicknessBlend);

        m_depthThicknessPipelineAniso = std::make_unique<Pipeline>(
            m_context,
            "shaders/fluid/ssfr_particles_ani.vert.spv",
            "shaders/fluid/ssfr_particles_ani_mrt.frag.spv",
            pipelineConfig);
    }
}

void ScreenSpaceFluidRenderer::createUniformBuffers() {
    m_uniformBuffers.resize(MAX_FRAMES_IN_FLIGHT);
    m_lightsBuffers.resize(MAX_FRAMES_IN_FLIGHT);
    m_roiBuffers.resize(MAX_FRAMES_IN_FLIGHT);
    m_roiReadbackBuffers.resize(MAX_FRAMES_IN_FLIGHT);
    m_roiSsfrRects.resize(MAX_FRAMES_IN_FLIGHT);
    m_roiSwapRects.resize(MAX_FRAMES_IN_FLIGHT);
    m_roiValid.resize(MAX_FRAMES_IN_FLIGHT);
    m_roiDebug.resize(MAX_FRAMES_IN_FLIGHT);
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        m_uniformBuffers[i] = Buffer::createUniformBuffer(m_context, sizeof(SSFRUBO));
        m_lightsBuffers[i] = Buffer::createUniformBuffer(m_context, sizeof(LightsUBO));

        if (m_lightsBuffers[i]) {
            LightsUBO init{};
            m_lightsBuffers[i]->map();
            m_lightsBuffers[i]->copyTo(&init, sizeof(init));
            m_lightsBuffers[i]->unmap();
        }

        m_roiBuffers[i] = std::make_unique<Buffer>(
            m_context,
            sizeof(RoiBufferGpu),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        m_roiReadbackBuffers[i] = std::make_unique<Buffer>(
            m_context,
            sizeof(RoiBufferGpu),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (m_roiReadbackBuffers[i]) {
            RoiBufferGpu init{};
            init.minX = 0xFFFFFFFFu;
            init.minY = 0xFFFFFFFFu;
            init.maxX = 0u;
            init.maxY = 0u;
            init.valid = 0u;
            init.pad0 = 0u;
            m_roiReadbackBuffers[i]->map();
            m_roiReadbackBuffers[i]->copyTo(&init, sizeof(init));
            m_roiReadbackBuffers[i]->unmap();
        }

        m_roiSsfrRects[i].offset = {0, 0};
        m_roiSsfrRects[i].extent = m_ssfrExtent;
        m_roiSwapRects[i].offset = {0, 0};
        m_roiSwapRects[i].extent = m_extent;
    }
}

void ScreenSpaceFluidRenderer::createImages() {
    const uint32_t count = MAX_FRAMES_IN_FLIGHT;

    m_depthImages.resize(count);
    m_thicknessImages.resize(count);
    m_filteredTmpImages.resize(count);
    m_filteredDepthImages.resize(count);
    m_filteredThicknessTmpImages.resize(count);
    m_filteredThicknessImages.resize(count);
    m_causticsMaskImages.resize(count);
    m_causticsImages.resize(count);
    m_causticsBlurImages.resize(count);
    m_causticsPhotonBuffers.resize(count);

    for (uint32_t i = 0; i < count; i++) {
        m_depthImages[i] = Image::createStorageImage(m_context, m_ssfrExtent.width, m_ssfrExtent.height, VK_FORMAT_R32_SFLOAT);
        m_thicknessImages[i] = Image::createStorageImage(m_context, m_ssfrExtent.width, m_ssfrExtent.height, VK_FORMAT_R32_SFLOAT);

        m_filteredTmpImages[i] = Image::createStorageImage(m_context, m_ssfrExtent.width, m_ssfrExtent.height, VK_FORMAT_R32_SFLOAT);
        m_filteredDepthImages[i] = Image::createStorageImage(m_context, m_ssfrExtent.width, m_ssfrExtent.height, VK_FORMAT_R32_SFLOAT);
        m_filteredThicknessTmpImages[i] = Image::createStorageImage(m_context, m_ssfrExtent.width, m_ssfrExtent.height, VK_FORMAT_R32_SFLOAT);
        m_filteredThicknessImages[i] = Image::createStorageImage(m_context, m_ssfrExtent.width, m_ssfrExtent.height, VK_FORMAT_R32_SFLOAT);

        m_causticsMaskImages[i] = Image::createStorageImage(m_context, m_ssfrExtent.width, m_ssfrExtent.height, VK_FORMAT_R32_SFLOAT);

        m_causticsImages[i] = Image::createStorageImage(m_context, m_extent.width, m_extent.height, VK_FORMAT_R16G16B16A16_SFLOAT);
        // Ping-pong target for separable Gaussian blur; same format/size
        // as the caustics accumulation image.
        m_causticsBlurImages[i] = Image::createStorageImage(m_context, m_extent.width, m_extent.height, VK_FORMAT_R16G16B16A16_SFLOAT);

        const VkDeviceSize photonStride = sizeof(float) * 8u;
        const VkDeviceSize photonCount = static_cast<VkDeviceSize>(m_ssfrExtent.width) * static_cast<VkDeviceSize>(m_ssfrExtent.height) * 3ull;
        const VkDeviceSize photonBytes = photonStride * photonCount;
        m_causticsPhotonBuffers[i] = std::make_unique<Buffer>(
            m_context,
            photonBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
}

void ScreenSpaceFluidRenderer::createFramebuffers() {
    const uint32_t count = MAX_FRAMES_IN_FLIGHT;

    m_depthFramebuffers.clear();
    m_thicknessFramebuffers.clear();
    m_depthThicknessFramebuffers.resize(count);
    m_causticsFramebuffers.resize(count);

    for (uint32_t i = 0; i < count; i++) {
        VkImageView attachments[] = { m_depthImages[i]->getImageView(), m_thicknessImages[i]->getImageView() };
        VkFramebufferCreateInfo fb{};
        fb.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fb.renderPass = m_depthThicknessRenderPass;
        fb.attachmentCount = 2;
        fb.pAttachments = attachments;
        fb.width = m_ssfrExtent.width;
        fb.height = m_ssfrExtent.height;
        fb.layers = 1;
        VK_CHECK(vkCreateFramebuffer(m_context.getDevice(), &fb, nullptr, &m_depthThicknessFramebuffers[i]));

        {
            VkImageView causticsAttachments[] = { m_causticsImages[i]->getImageView() };
            VkFramebufferCreateInfo causticsFb{};
            causticsFb.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            causticsFb.renderPass = m_causticsRenderPass;
            causticsFb.attachmentCount = 1;
            causticsFb.pAttachments = causticsAttachments;
            causticsFb.width = m_extent.width;
            causticsFb.height = m_extent.height;
            causticsFb.layers = 1;
            VK_CHECK(vkCreateFramebuffer(m_context.getDevice(), &causticsFb, nullptr, &m_causticsFramebuffers[i]));
        }
    }
}

void ScreenSpaceFluidRenderer::createDescriptorSets() {
    const uint32_t count = MAX_FRAMES_IN_FLIGHT;

    if (m_descriptorPool) {
        m_descriptorPool->resetPool();
    }

    m_particleDescriptorSets.resize(count);
    m_filterXDescriptorSets.resize(count);
    m_filterYDescriptorSets.resize(count);
    m_thicknessFilterXDescriptorSets.resize(count);
    m_thicknessFilterYDescriptorSets.resize(count);
    m_causticsMaskDescriptorSets.resize(count);
    m_causticsPhotonsDescriptorSets.resize(count);
    m_causticsPointsDescriptorSets.resize(count);
    m_causticsDiscardDescriptorSets.resize(count);
    m_causticsBlurXDescriptorSets.resize(count);
    m_causticsBlurYDescriptorSets.resize(count);
    m_compositeDescriptorSets.resize(count);
    m_roiDescriptorSets.resize(count);

    for (uint32_t i = 0; i < count; i++) {
        {
            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(SSFRUBO);

            DescriptorWriter(*m_particleSetLayout, *m_descriptorPool)
                .writeBuffer(0, &uboInfo)
                .build(m_particleDescriptorSets[i]);
        }

        {
            VkDescriptorImageInfo inDepth{};
            inDepth.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            inDepth.imageView = m_depthImages[i]->getImageView();
            inDepth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo outImg{};
            outImg.sampler = VK_NULL_HANDLE;
            outImg.imageView = m_filteredTmpImages[i]->getImageView();
            outImg.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(SSFRUBO);

            DescriptorWriter(*m_filterSetLayout, *m_descriptorPool)
                .writeImage(0, &inDepth)
                .writeImage(1, &outImg)
                .writeBuffer(2, &uboInfo)
                .build(m_filterXDescriptorSets[i]);
        }

        {
            VkDescriptorImageInfo inDepth{};
            inDepth.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            inDepth.imageView = m_filteredTmpImages[i]->getImageView();
            inDepth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo outImg{};
            outImg.sampler = VK_NULL_HANDLE;
            outImg.imageView = m_filteredDepthImages[i]->getImageView();
            outImg.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(SSFRUBO);

            DescriptorWriter(*m_filterSetLayout, *m_descriptorPool)
                .writeImage(0, &inDepth)
                .writeImage(1, &outImg)
                .writeBuffer(2, &uboInfo)
                .build(m_filterYDescriptorSets[i]);
        }

        {
            VkDescriptorImageInfo inDepth{};
            inDepth.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            inDepth.imageView = m_filteredDepthImages[i]->getImageView();
            inDepth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo outImg{};
            outImg.sampler = VK_NULL_HANDLE;
            outImg.imageView = m_filteredThicknessTmpImages[i]->getImageView();
            outImg.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(SSFRUBO);

            VkDescriptorImageInfo inThickness{};
            inThickness.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            inThickness.imageView = m_thicknessImages[i]->getImageView();
            inThickness.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            DescriptorWriter(*m_thicknessFilterSetLayout, *m_descriptorPool)
                .writeImage(0, &inDepth)
                .writeImage(1, &outImg)
                .writeBuffer(2, &uboInfo)
                .writeImage(3, &inThickness)
                .build(m_thicknessFilterXDescriptorSets[i]);
        }

        {
            VkDescriptorImageInfo inDepth{};
            inDepth.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            inDepth.imageView = m_filteredDepthImages[i]->getImageView();
            inDepth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo outImg{};
            outImg.sampler = VK_NULL_HANDLE;
            outImg.imageView = m_filteredThicknessImages[i]->getImageView();
            outImg.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(SSFRUBO);

            VkDescriptorImageInfo inThickness{};
            inThickness.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            inThickness.imageView = m_filteredThicknessTmpImages[i]->getImageView();
            inThickness.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            DescriptorWriter(*m_thicknessFilterSetLayout, *m_descriptorPool)
                .writeImage(0, &inDepth)
                .writeImage(1, &outImg)
                .writeBuffer(2, &uboInfo)
                .writeImage(3, &inThickness)
                .build(m_thicknessFilterYDescriptorSets[i]);
        }

        {
            VkDescriptorImageInfo inThickness{};
            inThickness.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            const bool thicknessFilterActive = (m_enableThicknessFilter || m_glassWaterShadingEnabled);
            if (thicknessFilterActive && i < m_filteredThicknessImages.size() && m_filteredThicknessImages[i]) {
                inThickness.imageView = m_filteredThicknessImages[i]->getImageView();
            } else if (i < m_thicknessImages.size() && m_thicknessImages[i]) {
                inThickness.imageView = m_thicknessImages[i]->getImageView();
            } else {
                inThickness.imageView = VK_NULL_HANDLE;
            }
            inThickness.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo outMask{};
            outMask.sampler = VK_NULL_HANDLE;
            outMask.imageView = (i < m_causticsMaskImages.size() && m_causticsMaskImages[i]) ? m_causticsMaskImages[i]->getImageView() : VK_NULL_HANDLE;
            outMask.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            DescriptorWriter(*m_causticsMaskSetLayout, *m_descriptorPool)
                .writeImage(0, &inThickness)
                .writeImage(1, &outMask)
                .build(m_causticsMaskDescriptorSets[i]);
        }

        {
            VkDescriptorImageInfo rawDepth{};
            rawDepth.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            rawDepth.imageView = (i < m_filteredDepthImages.size() && m_filteredDepthImages[i]) ? m_filteredDepthImages[i]->getImageView() : VK_NULL_HANDLE;
            rawDepth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo rawThickness{};
            rawThickness.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            const bool thicknessFilterActive = (m_enableThicknessFilter || m_glassWaterShadingEnabled);
            rawThickness.imageView = (thicknessFilterActive && i < m_filteredThicknessImages.size() && m_filteredThicknessImages[i])
                ? m_filteredThicknessImages[i]->getImageView()
                : ((i < m_thicknessImages.size() && m_thicknessImages[i]) ? m_thicknessImages[i]->getImageView() : VK_NULL_HANDLE);
            rawThickness.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo sceneDepth{};
            sceneDepth.sampler = (m_sceneDepthSampler != VK_NULL_HANDLE) ? m_sceneDepthSampler
                : (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            sceneDepth.imageView = (m_sceneDepthView != VK_NULL_HANDLE) ? m_sceneDepthView
                : (m_fallbackSceneDepthImage ? m_fallbackSceneDepthImage->getImageView() : VK_NULL_HANDLE);
            sceneDepth.imageLayout = m_sceneDepthLayout;

            VkDescriptorImageInfo causticsMask{};
            causticsMask.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            causticsMask.imageView = (i < m_causticsMaskImages.size() && m_causticsMaskImages[i])
                ? m_causticsMaskImages[i]->getImageView()
                : ((i < m_thicknessImages.size() && m_thicknessImages[i]) ? m_thicknessImages[i]->getImageView() : VK_NULL_HANDLE);
            causticsMask.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(SSFRUBO);

            VkDescriptorBufferInfo lightsInfo{};
            lightsInfo.buffer = m_lightsBuffers[i]->getBuffer();
            lightsInfo.offset = 0;
            lightsInfo.range = sizeof(LightsUBO);

            VkDescriptorBufferInfo photonsInfo{};
            photonsInfo.buffer = (i < m_causticsPhotonBuffers.size() && m_causticsPhotonBuffers[i]) ? m_causticsPhotonBuffers[i]->getBuffer() : VK_NULL_HANDLE;
            photonsInfo.offset = 0;
            photonsInfo.range = VK_WHOLE_SIZE;

            DescriptorWriter(*m_causticsPhotonsSetLayout, *m_descriptorPool)
                .writeImage(0, &rawDepth)
                .writeImage(1, &rawThickness)
                .writeImage(2, &sceneDepth)
                .writeImage(3, &causticsMask)
                .writeBuffer(4, &uboInfo)
                .writeBuffer(5, &lightsInfo)
                .writeBuffer(6, &photonsInfo)
                .build(m_causticsPhotonsDescriptorSets[i]);
        }

        {
            VkDescriptorBufferInfo photonsInfo{};
            if (m_useExternalCausticsPhotonBuffers &&
                i < m_externalCausticsPhotonBuffers.size() &&
                m_externalCausticsPhotonBuffers[i] != VK_NULL_HANDLE) {
                photonsInfo.buffer = m_externalCausticsPhotonBuffers[i];
            } else {
                photonsInfo.buffer = (i < m_causticsPhotonBuffers.size() && m_causticsPhotonBuffers[i]) ? m_causticsPhotonBuffers[i]->getBuffer() : VK_NULL_HANDLE;
            }
            photonsInfo.offset = 0;
            photonsInfo.range = VK_WHOLE_SIZE;

            DescriptorWriter(*m_causticsPointsSetLayout, *m_descriptorPool)
                .writeBuffer(0, &photonsInfo)
                .build(m_causticsPointsDescriptorSets[i]);
        }

        {
            VkDescriptorImageInfo filtDepth{};
            filtDepth.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            filtDepth.imageView = m_filteredDepthImages[i]->getImageView();
            filtDepth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo thick{};
            thick.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            const bool thicknessFilterActive = (m_enableThicknessFilter || m_glassWaterShadingEnabled);
            thick.imageView = thicknessFilterActive ? m_filteredThicknessImages[i]->getImageView() : m_thicknessImages[i]->getImageView();
            thick.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(SSFRUBO);

            VkDescriptorBufferInfo lightsInfo{};
            lightsInfo.buffer = m_lightsBuffers[i]->getBuffer();
            lightsInfo.offset = 0;
            lightsInfo.range = sizeof(LightsUBO);

            VkDescriptorBufferInfo shadowUboInfo{};
            shadowUboInfo.buffer = m_sceneShadowUboBuffer;
            shadowUboInfo.offset = 0;
            shadowUboInfo.range = m_sceneShadowUboRange;

            VkDescriptorBufferInfo shadowObjectsInfo{};
            shadowObjectsInfo.buffer = m_sdfShadowObjectBuffer;
            shadowObjectsInfo.offset = 0;
            shadowObjectsInfo.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo shadowValuesInfo{};
            shadowValuesInfo.buffer = m_sdfShadowValueBuffer;
            shadowValuesInfo.offset = 0;
            shadowValuesInfo.range = VK_WHOLE_SIZE;

            VkDescriptorImageInfo sceneColor{};
            sceneColor.sampler = (m_sceneColorSampler != VK_NULL_HANDLE) ? m_sceneColorSampler : m_sampler->getSampler();
            sceneColor.imageView = (m_sceneColorView != VK_NULL_HANDLE) ? m_sceneColorView
                : (m_fallbackSceneColorImage ? m_fallbackSceneColorImage->getImageView() : VK_NULL_HANDLE);
            sceneColor.imageLayout = m_sceneColorLayout;

            VkDescriptorImageInfo rawDepth{};
            rawDepth.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            rawDepth.imageView = m_depthImages[i]->getImageView();
            rawDepth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo rawThickness{};
            rawThickness.sampler = (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            rawThickness.imageView = m_thicknessImages[i]->getImageView();
            rawThickness.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo sceneDepth{};
            sceneDepth.sampler = (m_sceneDepthSampler != VK_NULL_HANDLE) ? m_sceneDepthSampler
                : (m_depthSampler ? m_depthSampler->getSampler() : m_sampler->getSampler());
            sceneDepth.imageView = (m_sceneDepthView != VK_NULL_HANDLE) ? m_sceneDepthView
                : (m_fallbackSceneDepthImage ? m_fallbackSceneDepthImage->getImageView() : VK_NULL_HANDLE);
            sceneDepth.imageLayout = m_sceneDepthLayout;

            VkDescriptorImageInfo shadowMap{};
            shadowMap.sampler = (m_shadowMapSampler != VK_NULL_HANDLE) ? m_shadowMapSampler
                : (m_depthSampler ? m_depthSampler->getSampler() : (m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE));
            shadowMap.imageView = (m_shadowMapView != VK_NULL_HANDLE) ? m_shadowMapView
                : (m_fallbackSceneDepthImage ? m_fallbackSceneDepthImage->getImageView() : VK_NULL_HANDLE);
            shadowMap.imageLayout = m_shadowMapLayout;

            VkDescriptorImageInfo caustics{};
            if (m_useExternalCausticsTexture && i < m_externalCausticsViews.size() && m_externalCausticsViews[i] != VK_NULL_HANDLE) {
                caustics.sampler = (m_causticsSampler != VK_NULL_HANDLE) ? m_causticsSampler : m_sampler->getSampler();
                caustics.imageView = m_externalCausticsViews[i];
                caustics.imageLayout = m_causticsLayout;
            } else if (i < m_causticsImages.size() && m_causticsImages[i]) {
                caustics.sampler = (m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE);
                caustics.imageView = m_causticsImages[i]->getImageView();
                caustics.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            } else {
                caustics.sampler = (m_causticsSampler != VK_NULL_HANDLE) ? m_causticsSampler : m_sampler->getSampler();
                caustics.imageView = (m_causticsView != VK_NULL_HANDLE) ? m_causticsView
                    : (m_fallbackCausticsImage ? m_fallbackCausticsImage->getImageView() : VK_NULL_HANDLE);
                caustics.imageLayout = m_causticsLayout;
            }

            VkDescriptorImageInfo skybox{};
            skybox.sampler = (m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE);
            skybox.imageView = (m_skyboxCubemap ? m_skyboxCubemap->getImageView()
                : (m_fallbackSkyboxCubemap ? m_fallbackSkyboxCubemap->getImageView() : VK_NULL_HANDLE));
            skybox.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            DescriptorWriter(*m_compositeSetLayout, *m_descriptorPool)
                .writeImage(0, &filtDepth)
                .writeImage(1, &thick)
                .writeBuffer(2, &uboInfo)
                .writeBuffer(3, &lightsInfo)
                .writeImage(4, &sceneColor)
                .writeImage(5, &rawDepth)
                .writeImage(6, &rawThickness)
                .writeImage(7, &sceneDepth)
                .writeImage(8, &skybox)
                .writeImage(9, &caustics)
                .writeBuffer(10, &shadowUboInfo)
                .writeBuffer(11, &shadowObjectsInfo)
                .writeBuffer(12, &shadowValuesInfo)
                .writeImage(13, &shadowMap)
                .build(m_compositeDescriptorSets[i]);
        }

        {
            VkDescriptorImageInfo thicknessImg{};
            thicknessImg.sampler = VK_NULL_HANDLE;
            thicknessImg.imageView = m_thicknessImages[i]->getImageView();
            thicknessImg.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorBufferInfo roiInfo{};
            roiInfo.buffer = m_roiBuffers[i]->getBuffer();
            roiInfo.offset = 0;
            roiInfo.range = sizeof(RoiBufferGpu);

            DescriptorWriter(*m_roiSetLayout, *m_descriptorPool)
                .writeImage(1, &thicknessImg)
                .writeBuffer(2, &roiInfo)
                .build(m_roiDescriptorSets[i]);
        }

        // PBF discard descriptor set: in-place rgba16f storage image.
        {
            VkDescriptorImageInfo caustics{};
            caustics.sampler = VK_NULL_HANDLE;
            caustics.imageView = (i < m_causticsImages.size() && m_causticsImages[i])
                ? m_causticsImages[i]->getImageView() : VK_NULL_HANDLE;
            caustics.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            DescriptorWriter(*m_causticsDiscardSetLayout, *m_descriptorPool)
                .writeImage(0, &caustics)
                .build(m_causticsDiscardDescriptorSets[i]);
        }

        // PBF blur descriptor sets (ping-pong):
        //   X pass: input = m_causticsImages, output = m_causticsBlurImages
        //   Y pass: input = m_causticsBlurImages, output = m_causticsImages
        {
            VkDescriptorImageInfo causticsImg{};
            causticsImg.sampler = VK_NULL_HANDLE;
            causticsImg.imageView = (i < m_causticsImages.size() && m_causticsImages[i])
                ? m_causticsImages[i]->getImageView() : VK_NULL_HANDLE;
            causticsImg.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo blurImg{};
            blurImg.sampler = VK_NULL_HANDLE;
            blurImg.imageView = (i < m_causticsBlurImages.size() && m_causticsBlurImages[i])
                ? m_causticsBlurImages[i]->getImageView() : VK_NULL_HANDLE;
            blurImg.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            DescriptorWriter(*m_causticsBlurSetLayout, *m_descriptorPool)
                .writeImage(0, &causticsImg)
                .writeImage(1, &blurImg)
                .build(m_causticsBlurXDescriptorSets[i]);

            DescriptorWriter(*m_causticsBlurSetLayout, *m_descriptorPool)
                .writeImage(0, &blurImg)
                .writeImage(1, &causticsImg)
                .build(m_causticsBlurYDescriptorSets[i]);
        }
    }
}

void ScreenSpaceFluidRenderer::destroyFramebuffers() {
    for (auto fb : m_causticsFramebuffers) {
        if (fb != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(m_context.getDevice(), fb, nullptr);
        }
    }
    for (auto fb : m_depthFramebuffers) {
        if (fb != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(m_context.getDevice(), fb, nullptr);
        }
    }
    for (auto fb : m_thicknessFramebuffers) {
        if (fb != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(m_context.getDevice(), fb, nullptr);
        }
    }
    for (auto fb : m_depthThicknessFramebuffers) {
        if (fb != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(m_context.getDevice(), fb, nullptr);
        }
    }
    m_depthFramebuffers.clear();
    m_thicknessFramebuffers.clear();
    m_depthThicknessFramebuffers.clear();
    m_causticsFramebuffers.clear();
}

void ScreenSpaceFluidRenderer::destroyRenderPasses() {
    if (m_depthThicknessRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(m_context.getDevice(), m_depthThicknessRenderPass, nullptr);
        m_depthThicknessRenderPass = VK_NULL_HANDLE;
    }
    if (m_depthRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(m_context.getDevice(), m_depthRenderPass, nullptr);
        m_depthRenderPass = VK_NULL_HANDLE;
    }
    if (m_thicknessRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(m_context.getDevice(), m_thicknessRenderPass, nullptr);
        m_thicknessRenderPass = VK_NULL_HANDLE;
    }
    if (m_causticsRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(m_context.getDevice(), m_causticsRenderPass, nullptr);
        m_causticsRenderPass = VK_NULL_HANDLE;
    }
}

void ScreenSpaceFluidRenderer::destroyPipelineLayouts() {
    if (m_roiPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_roiPipelineLayout, nullptr);
        m_roiPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_causticsMaskPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_causticsMaskPipelineLayout, nullptr);
        m_causticsMaskPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_causticsPhotonsPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_causticsPhotonsPipelineLayout, nullptr);
        m_causticsPhotonsPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_causticsPointsPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_causticsPointsPipelineLayout, nullptr);
        m_causticsPointsPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_causticsDiscardPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_causticsDiscardPipelineLayout, nullptr);
        m_causticsDiscardPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_causticsBlurPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_causticsBlurPipelineLayout, nullptr);
        m_causticsBlurPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_compositePipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_compositePipelineLayout, nullptr);
        m_compositePipelineLayout = VK_NULL_HANDLE;
    }
    if (m_filterPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_filterPipelineLayout, nullptr);
        m_filterPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_thicknessFilterPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_thicknessFilterPipelineLayout, nullptr);
        m_thicknessFilterPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_particlePipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_particlePipelineLayout, nullptr);
        m_particlePipelineLayout = VK_NULL_HANDLE;
    }
}

void ScreenSpaceFluidRenderer::updateUbo(uint32_t frameIndex, const Camera& camera, float pointScale, float particleRadius) {
    SSFRUBO ubo{};
    ubo.view = camera.getView();
    ubo.proj = camera.getProjection();
    ubo.invProj = glm::inverse(camera.getProjection());
    ubo.invView = camera.getInverseView();
    const float heightScale = static_cast<float>(m_ssfrExtent.height) / std::max(1.0f, static_cast<float>(m_extent.height));
    ubo.pointScale = pointScale * heightScale;
    ubo.particleRadius = particleRadius;
    ubo.thicknessScale = m_thicknessScale;
    ubo.filterRadius = m_filterRadius;
    ubo.depthSigma = m_depthSigma;
    ubo.invScreenSize = glm::vec2(
        1.0f / std::max(1u, m_ssfrExtent.width),
        1.0f / std::max(1u, m_ssfrExtent.height)
    );

    ubo.foamParams0 = glm::vec4(
        m_surfaceFoamEnabled ? m_surfaceFoamIntensity : 0.0f,
        m_surfaceFoamGradLow,
        m_surfaceFoamGradHigh,
        m_surfaceFoamNoiseAmount
    );
    ubo.foamParams1 = glm::vec4(
        m_surfaceFoamNoiseScale,
        0.0f,
        0.0f,
        0.0f
    );

    float shadingMode = 0.0f;
    if (m_glassWaterShadingEnabled) {
        shadingMode = 2.0f;
    } else if (m_pbfShadingEnabled) {
        shadingMode = 1.0f;
    }
    ubo.pbfParams0 = glm::vec4(
        shadingMode,
        m_pbfRefractionIor,
        m_pbfRefractScale,
        m_pbfReflectWeight
    );
    ubo.pbfColorAtten = glm::vec4(
        m_pbfFluidColor,
        m_pbfAttenScale
    );

    ubo.pbfCaustics0 = glm::vec4(
        m_causticsEnabled ? m_pbfCausticsIntensity : 0.0f,
        m_pbfCausticsPhotonRadius,
        m_useExternalCausticsTexture ? 1.0f : 0.0f,
        m_causticsEnabled ? 1.0f : 0.0f
    );
    ubo.pbfCausticsIor = glm::vec4(
        m_pbfDispersionIor,
        0.0f
    );

    uint32_t rayFlags = 0u;
    if (m_raymarchRefractionEnabled) rayFlags |= 1u;
    if (m_raymarchReflectionEnabled) rayFlags |= 2u;
    ubo.ssfrRaymarchU0 = glm::uvec4(rayFlags, m_raymarchSteps, m_raymarchRefineSteps, m_ssfrDebugView);
    ubo.ssfrRaymarchF0 = glm::vec4(m_raymarchMaxDistance, m_raymarchDepthBias, m_raymarchStartOffset, 0.0f);

    m_uniformBuffers[frameIndex]->map();
    m_uniformBuffers[frameIndex]->copyTo(&ubo, sizeof(ubo));
    m_uniformBuffers[frameIndex]->unmap();
}

float ScreenSpaceFluidRenderer::getThicknessScale() const {
    return m_thicknessScale;
}

void ScreenSpaceFluidRenderer::setThicknessScale(float thicknessScale) {
    m_thicknessScale = thicknessScale;
}

uint32_t ScreenSpaceFluidRenderer::getFilterRadius() const {
    return m_filterRadius;
}

void ScreenSpaceFluidRenderer::setFilterRadius(uint32_t filterRadius) {
    // Must match MAX_RADIUS in the SSFR bilateral filter compute shaders.
    // The shared-memory tile is sized for 8 + 2*16 samples per axis; anything
    // larger would be silently clamped inside the shader and just waste shared
    // memory here, so clamp on the CPU side too.
    constexpr uint32_t kMaxFilterRadius = 16u;
    m_filterRadius = std::min(filterRadius, kMaxFilterRadius);
}

float ScreenSpaceFluidRenderer::getDepthSigma() const {
    return m_depthSigma;
}

void ScreenSpaceFluidRenderer::setDepthSigma(float depthSigma) {
    m_depthSigma = depthSigma;
}

uint32_t ScreenSpaceFluidRenderer::getSsfrDebugView() const {
    return m_ssfrDebugView;
}

void ScreenSpaceFluidRenderer::setSsfrDebugView(uint32_t view) {
    m_ssfrDebugView = view;
}

uint32_t ScreenSpaceFluidRenderer::getResolutionDivisor() const {
    return m_resolutionDivisor;
}

void ScreenSpaceFluidRenderer::setResolutionDivisor(uint32_t divisor) {
    divisor = std::max(1u, divisor);
    if (divisor != 1 && divisor != 2 && divisor != 4) {
        divisor = 2;
    }
    if (m_resolutionDivisor == divisor) return;

    m_resolutionDivisor = divisor;
    m_ssfrExtent = {
        std::max(1u, (m_extent.width + m_resolutionDivisor - 1) / m_resolutionDivisor),
        std::max(1u, (m_extent.height + m_resolutionDivisor - 1) / m_resolutionDivisor)
    };

    vkDeviceWaitIdle(m_context.getDevice());
    destroyFramebuffers();
    m_causticsFramebuffers.clear();
    m_causticsImages.clear();
    m_causticsBlurImages.clear();
    m_causticsPhotonBuffers.clear();
    m_causticsMaskImages.clear();
    m_filteredThicknessImages.clear();
    m_filteredThicknessTmpImages.clear();
    m_filteredDepthImages.clear();
    m_filteredTmpImages.clear();
    m_thicknessImages.clear();
    m_depthImages.clear();
    createImages();
    createFramebuffers();
    createDescriptorSets();

    for (size_t i = 0; i < m_roiValid.size(); i++) {
        m_roiValid[i] = 0;
        if (i < m_roiSsfrRects.size()) {
            m_roiSsfrRects[i].offset = {0, 0};
            m_roiSsfrRects[i].extent = m_ssfrExtent;
        }
        if (i < m_roiSwapRects.size()) {
            m_roiSwapRects[i].offset = {0, 0};
            m_roiSwapRects[i].extent = m_extent;
        }
        if (i < m_roiDebug.size()) {
            m_roiDebug[i] = RoiDebugInfo{};
        }
    }
}

bool ScreenSpaceFluidRenderer::isThicknessFilterEnabled() const {
    return (m_enableThicknessFilter || m_glassWaterShadingEnabled);
}

void ScreenSpaceFluidRenderer::setThicknessFilterEnabled(bool enabled) {
    if (m_enableThicknessFilter == enabled) return;
    m_enableThicknessFilter = enabled;
    vkDeviceWaitIdle(m_context.getDevice());
    createDescriptorSets();
}

bool ScreenSpaceFluidRenderer::isAdaptiveROIEnabled() const {
    return m_enableAdaptiveROI;
}

void ScreenSpaceFluidRenderer::setAdaptiveROIEnabled(bool enabled) {
    if (m_enableAdaptiveROI == enabled) return;
    m_enableAdaptiveROI = enabled;
    for (size_t i = 0; i < m_roiValid.size(); i++) {
        m_roiValid[i] = 0;
        if (i < m_roiSsfrRects.size()) {
            m_roiSsfrRects[i].offset = {0, 0};
            m_roiSsfrRects[i].extent = m_ssfrExtent;
        }
        if (i < m_roiSwapRects.size()) {
            m_roiSwapRects[i].offset = {0, 0};
            m_roiSwapRects[i].extent = m_extent;
        }
        if (i < m_roiDebug.size()) {
            m_roiDebug[i] = RoiDebugInfo{};
        }
    }
}

ScreenSpaceFluidRenderer::RoiDebugInfo ScreenSpaceFluidRenderer::getRoiDebugInfo(uint32_t frameIndex) const {
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (idx < m_roiDebug.size()) {
        return m_roiDebug[idx];
    }
    return RoiDebugInfo{};
}

} // namespace vkgltf
