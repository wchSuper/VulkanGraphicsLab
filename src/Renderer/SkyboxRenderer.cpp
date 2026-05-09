#include "Renderer/SkyboxRenderer.h"

#include <algorithm>
#include <cmath>

namespace vkgltf {

namespace {

glm::mat4 buildPerspectiveProjection(float fovY, float aspect, float nearPlane, float farPlane) {
    const float tanHalfFovy = std::tan(fovY * 0.5f);
    glm::mat4 projection{0.0f};
    projection[0][0] = 1.0f / (aspect * tanHalfFovy);
    projection[1][1] = 1.0f / tanHalfFovy;
    projection[2][2] = farPlane / (farPlane - nearPlane);
    projection[2][3] = 1.0f;
    projection[3][2] = -(farPlane * nearPlane) / (farPlane - nearPlane);
    projection[1][1] *= -1.0f;
    return projection;
}

} // namespace

SkyboxRenderer::SkyboxRenderer(VulkanContext& context, VkRenderPass renderPass, VkExtent2D extent,
                               VkSampleCountFlagBits msaaSamples)
    : m_context(context), m_extent(extent), m_msaaSamples(msaaSamples) {
    createDescriptorPool();
    createDescriptorSetLayout();
    createPipelineLayout();
    createPipelines(renderPass);
    createUniformBuffers();
}

SkyboxRenderer::~SkyboxRenderer() {
    m_cubemapPipeline.reset();
    m_panoramaPipeline.reset();

    if (m_pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_pipelineLayout, nullptr);
        m_pipelineLayout = VK_NULL_HANDLE;
    }

    m_descriptorSetLayout.reset();
    m_descriptorPool.reset();
}

void SkyboxRenderer::recreatePipeline(VkRenderPass renderPass, VkExtent2D extent,
                                     VkSampleCountFlagBits msaaSamples) {
    m_extent = extent;
    m_msaaSamples = msaaSamples;
    createPipelines(renderPass);
}

void SkyboxRenderer::setCubemap(std::shared_ptr<Image> cubemap) {
    m_visibleImage = std::move(cubemap);
    if (m_visibleImage) {
        m_visibleMode = VisibleSkyboxMode::Cubemap;
        m_sampler = std::make_shared<Sampler>(m_context, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
                                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 16.0f,
                                              std::max(1u, m_visibleImage->getMipLevels()));
    } else {
        m_visibleMode = VisibleSkyboxMode::None;
        m_sampler.reset();
    }
    createOrUpdateDescriptorSets();
}

void SkyboxRenderer::setPanorama(std::shared_ptr<Image> panorama) {
    m_visibleImage = std::move(panorama);
    if (m_visibleImage) {
        m_visibleMode = VisibleSkyboxMode::Panorama;
        m_sampler = std::make_shared<Sampler>(m_context, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
                                              VK_SAMPLER_ADDRESS_MODE_REPEAT, 16.0f,
                                              std::max(1u, m_visibleImage->getMipLevels()));
    } else {
        m_visibleMode = VisibleSkyboxMode::None;
        m_sampler.reset();
    }
    createOrUpdateDescriptorSets();
}

void SkyboxRenderer::setFlipVertical(bool flipVertical) {
    m_flipVertical = flipVertical;
}

void SkyboxRenderer::render(VkCommandBuffer commandBuffer, const Camera& camera, uint32_t frameIndex) {
    if (m_pipelineLayout == VK_NULL_HANDLE) return;
    if (!m_visibleImage || m_descriptorSets.empty()) return;

    Pipeline* activePipeline = nullptr;
    if (m_visibleMode == VisibleSkyboxMode::Panorama) {
        activePipeline = m_panoramaPipeline.get();
    } else if (m_visibleMode == VisibleSkyboxMode::Cubemap) {
        activePipeline = m_cubemapPipeline.get();
    }
    if (!activePipeline) return;

    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    updateUniformBuffer(idx, camera);

    activePipeline->bind(commandBuffer);

    VkDescriptorSet set = m_descriptorSets[idx];
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, 1, &set, 0, nullptr);

    vkCmdDraw(commandBuffer, 3, 1, 0, 0);
}

void SkyboxRenderer::createDescriptorPool() {
    m_descriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_FRAMES_IN_FLIGHT)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();
}

void SkyboxRenderer::createDescriptorSetLayout() {
    m_descriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();
}

void SkyboxRenderer::createPipelineLayout() {
    std::vector<VkDescriptorSetLayout> setLayouts = {
        m_descriptorSetLayout->getDescriptorSetLayout(),
    };

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    pipelineLayoutInfo.pSetLayouts = setLayouts.data();

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));
}

void SkyboxRenderer::createPipelines(VkRenderPass renderPass) {
    PipelineConfigInfo pipelineConfig{};
    Pipeline::defaultPipelineConfigInfo(pipelineConfig);

    pipelineConfig.bindingDescriptions.clear();
    pipelineConfig.attributeDescriptions.clear();

    pipelineConfig.multisampleInfo.rasterizationSamples = m_msaaSamples;
    pipelineConfig.renderPass = renderPass;
    pipelineConfig.pipelineLayout = m_pipelineLayout;

    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    pipelineConfig.depthStencilInfo.depthTestEnable = VK_FALSE;
    pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;

    m_cubemapPipeline = std::make_unique<Pipeline>(m_context, "shaders/environment/skybox.vert.spv", "shaders/environment/skybox.frag.spv", pipelineConfig);
    m_panoramaPipeline = std::make_unique<Pipeline>(m_context, "shaders/environment/skybox.vert.spv", "shaders/environment/skybox_panorama.frag.spv", pipelineConfig);
}

void SkyboxRenderer::createUniformBuffers() {
    m_uniformBuffers.resize(MAX_FRAMES_IN_FLIGHT);
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        m_uniformBuffers[i] = Buffer::createUniformBuffer(m_context, sizeof(SkyboxUBO));
    }
}

void SkyboxRenderer::createOrUpdateDescriptorSets() {
    if (!m_visibleImage || !m_sampler) return;

    if (!m_descriptorSets.empty()) {
        m_descriptorPool->freeDescriptors(m_descriptorSets);
    }

    m_descriptorSets.resize(MAX_FRAMES_IN_FLIGHT);

    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        VkDescriptorBufferInfo uboInfo{};
        uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
        uboInfo.offset = 0;
        uboInfo.range = sizeof(SkyboxUBO);

        VkDescriptorImageInfo imageInfo{};
        imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imageInfo.imageView = m_visibleImage->getImageView();
        imageInfo.sampler = m_sampler->getSampler();

        DescriptorWriter(*m_descriptorSetLayout, *m_descriptorPool)
            .writeBuffer(0, &uboInfo)
            .writeImage(1, &imageInfo)
            .build(m_descriptorSets[i]);
    }
}

void SkyboxRenderer::updateUniformBuffer(uint32_t frameIndex, const Camera& camera) {
    SkyboxUBO ubo{};
    ubo.invProj = glm::inverse(camera.getProjection());
    ubo.invView = camera.getInverseView();
    const float aspect = std::max(camera.getAspect(), 1.0e-6f);
    const float panoramaFovX = glm::radians(m_panoramaHorizontalFovDegrees);
    const float panoramaFovY = 2.0f * std::atan(std::tan(panoramaFovX * 0.5f) / aspect);
    const glm::mat4 panoramaProj = buildPerspectiveProjection(panoramaFovY, aspect, std::max(camera.getNear(), 0.001f), std::max(camera.getFar(), 1.0f));
    ubo.invSkyboxProj = glm::inverse(panoramaProj);
    ubo.flipVertical = m_flipVertical ? 1.0f : 0.0f;

    m_uniformBuffers[frameIndex]->map();
    m_uniformBuffers[frameIndex]->copyTo(&ubo, sizeof(ubo));
    m_uniformBuffers[frameIndex]->unmap();
}

} // namespace vkgltf
