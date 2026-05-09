#include "Renderer/PBRRenderer.h"
#include "Renderer/IBLGenerator.h"

#include <algorithm>

namespace vkgltf {

namespace {

bool sameDescriptorImageInfo(const VkDescriptorImageInfo& a, const VkDescriptorImageInfo& b) {
    return a.sampler == b.sampler &&
           a.imageView == b.imageView &&
           a.imageLayout == b.imageLayout;
}

}

PBRRenderer::PBRRenderer(VulkanContext& context, VkRenderPass sceneRenderPass, VkRenderPass compositeRenderPass, VkExtent2D extent,
                         VkSampleCountFlagBits msaaSamples)
    : m_context(context), m_extent(extent), m_msaaSamples(msaaSamples) {
    createDescriptorPool();
    createDescriptorSetLayouts();
    m_materialSystem = std::make_unique<MaterialSystem>(m_context, *m_descriptorPool);
    createPipelineLayout();
    createGpuDrivenNanitePipeline();
    createPipeline(sceneRenderPass);
    createGlassPipeline(compositeRenderPass);
    createLightGizmoPipeline(sceneRenderPass);
    createAxisGizmoPipeline(sceneRenderPass);
    createTransformGizmoPipeline(sceneRenderPass);
    createUniformBuffers();
    createDescriptorSets();

    // Initialize default light
    m_lightsUBO.numLights = 1;
    m_lightsUBO.lights[0].position = glm::vec4(5.0f, 5.0f, 5.0f, 1.0f);
    m_lightsUBO.lights[0].color = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    m_lightsUBO.lights[0].intensity = 5.0f;
    m_lightsUBO.lights[0].type = 0; // Directional
    m_lightsUBO.lights[0].direction = glm::vec4(glm::normalize(glm::vec3(-1.0f, -1.0f, -1.0f)), 0.0f);
}

PBRRenderer::~PBRRenderer() {
    m_gpuDrivenNanitePipeline.reset();
    m_pipelineGlassDoubleSided.reset();
    m_pipelineGlass.reset();

    m_pipelineAlphaBlend.reset();
    m_pipelineDoubleSided.reset();
    m_pipeline.reset();
    m_lightGizmoPipeline.reset();
    m_axisGizmoPipeline.reset();
    m_transformGizmoPipeline.reset();

    if (m_lightGizmoPipelineLayout) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_lightGizmoPipelineLayout, nullptr);
        m_lightGizmoPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_axisGizmoPipelineLayout) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_axisGizmoPipelineLayout, nullptr);
        m_axisGizmoPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_transformGizmoPipelineLayout) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_transformGizmoPipelineLayout, nullptr);
        m_transformGizmoPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_gpuDrivenNanitePipelineLayout) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_gpuDrivenNanitePipelineLayout, nullptr);
        m_gpuDrivenNanitePipelineLayout = VK_NULL_HANDLE;
    }
    vkDestroyPipelineLayout(m_context.getDevice(), m_pipelineLayout, nullptr);
}

void PBRRenderer::createDescriptorPool() {
    m_descriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(6000)
        .addPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 15000)
        .addPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5000)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();
}

void PBRRenderer::createDescriptorSetLayouts() {
    m_globalDescriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // irradiance
        .addBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // prefiltered
        .addBinding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // brdfLUT
        .addBinding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // environment cubemap
        .build();

    m_glassDescriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // sceneColor
        .addBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // sceneDepth
        .addBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();

    m_gpuDrivenNaniteDescriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();
}

void PBRRenderer::createPipelineLayout() {
    std::vector<VkDescriptorSetLayout> setLayouts = {
        m_globalDescriptorSetLayout->getDescriptorSetLayout(),
        m_materialSystem->getMaterialDescriptorSetLayout().getDescriptorSetLayout(),
        m_glassDescriptorSetLayout->getDescriptorSetLayout()
    };

    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(glm::mat4);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    pipelineLayoutInfo.pSetLayouts = setLayouts.data();
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));
}

void PBRRenderer::createGpuDrivenNanitePipeline() {
    if (!m_gpuDrivenNaniteDescriptorSetLayout) {
        return;
    }

    VkDescriptorSetLayout setLayout = m_gpuDrivenNaniteDescriptorSetLayout->getDescriptorSetLayout();

    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(GpuDrivenNanitePushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &setLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &pipelineLayoutInfo, nullptr, &m_gpuDrivenNanitePipelineLayout));
    m_gpuDrivenNanitePipeline = std::make_unique<ComputePipeline>(m_context, "shaders/nanite/nanite_cull.comp.spv", m_gpuDrivenNanitePipelineLayout);
}

void PBRRenderer::createPipeline(VkRenderPass renderPass) {
    PipelineConfigInfo pipelineConfig{};
    Pipeline::defaultPipelineConfigInfo(pipelineConfig);
    pipelineConfig.multisampleInfo.rasterizationSamples = m_msaaSamples;
    pipelineConfig.renderPass = renderPass;
    pipelineConfig.pipelineLayout = m_pipelineLayout;

    m_pipeline = std::make_unique<Pipeline>(m_context, "shaders/pbr/pbr.vert.spv", "shaders/pbr/pbr.frag.spv", pipelineConfig);

    // Double-sided pipeline
    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    m_pipelineDoubleSided = std::make_unique<Pipeline>(m_context, "shaders/pbr/pbr.vert.spv", "shaders/pbr/pbr.frag.spv", pipelineConfig);

    // Alpha blend pipeline
    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_BACK_BIT;
    Pipeline::enableAlphaBlending(pipelineConfig);
    pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;
    m_pipelineAlphaBlend = std::make_unique<Pipeline>(m_context, "shaders/pbr/pbr.vert.spv", "shaders/pbr/pbr.frag.spv", pipelineConfig);
}

void PBRRenderer::createGlassPipeline(VkRenderPass renderPass) {
    PipelineConfigInfo pipelineConfig{};
    Pipeline::defaultPipelineConfigInfo(pipelineConfig);
    pipelineConfig.multisampleInfo.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    pipelineConfig.renderPass = renderPass;
    pipelineConfig.pipelineLayout = m_pipelineLayout;

    Pipeline::enableAlphaBlending(pipelineConfig);
    pipelineConfig.depthStencilInfo.depthTestEnable = VK_TRUE;
    pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;

    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_BACK_BIT;
    m_pipelineGlass = std::make_unique<Pipeline>(m_context, "shaders/pbr/pbr_glass.vert.spv", "shaders/pbr/pbr_glass.frag.spv", pipelineConfig);

    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    m_pipelineGlassDoubleSided = std::make_unique<Pipeline>(m_context, "shaders/pbr/pbr_glass.vert.spv", "shaders/pbr/pbr_glass.frag.spv", pipelineConfig);
}

void PBRRenderer::createLightGizmoPipeline(VkRenderPass renderPass) {
    m_lightGizmoPipeline.reset();
    if (m_lightGizmoPipelineLayout) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_lightGizmoPipelineLayout, nullptr);
        m_lightGizmoPipelineLayout = VK_NULL_HANDLE;
    }

    std::vector<VkDescriptorSetLayout> setLayouts = {
        m_globalDescriptorSetLayout->getDescriptorSetLayout(),
    };

    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(float) * 8;

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    pipelineLayoutInfo.pSetLayouts = setLayouts.data();
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &pipelineLayoutInfo, nullptr, &m_lightGizmoPipelineLayout));

    PipelineConfigInfo pipelineConfig{};
    Pipeline::defaultPipelineConfigInfo(pipelineConfig);
    pipelineConfig.multisampleInfo.rasterizationSamples = m_msaaSamples;
    pipelineConfig.renderPass = renderPass;
    pipelineConfig.pipelineLayout = m_lightGizmoPipelineLayout;

    pipelineConfig.bindingDescriptions.clear();
    pipelineConfig.attributeDescriptions.clear();
    pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    pipelineConfig.depthStencilInfo.depthTestEnable = VK_TRUE;
    pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;
    Pipeline::enableAlphaBlending(pipelineConfig);

    m_lightGizmoPipeline = std::make_unique<Pipeline>(
        m_context,
        "shaders/debug/light_gizmo.vert.spv",
        "shaders/debug/light_gizmo.frag.spv",
        pipelineConfig
    );
}

void PBRRenderer::createAxisGizmoPipeline(VkRenderPass renderPass) {
    m_axisGizmoPipeline.reset();
    if (m_axisGizmoPipelineLayout) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_axisGizmoPipelineLayout, nullptr);
        m_axisGizmoPipelineLayout = VK_NULL_HANDLE;
    }

    std::vector<VkDescriptorSetLayout> setLayouts = {
        m_globalDescriptorSetLayout->getDescriptorSetLayout(),
    };

    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(float) * 8;

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    pipelineLayoutInfo.pSetLayouts = setLayouts.data();
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &pipelineLayoutInfo, nullptr, &m_axisGizmoPipelineLayout));

    PipelineConfigInfo pipelineConfig{};
    Pipeline::defaultPipelineConfigInfo(pipelineConfig);
    pipelineConfig.multisampleInfo.rasterizationSamples = m_msaaSamples;
    pipelineConfig.renderPass = renderPass;
    pipelineConfig.pipelineLayout = m_axisGizmoPipelineLayout;

    pipelineConfig.bindingDescriptions.clear();
    pipelineConfig.attributeDescriptions.clear();
    pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    pipelineConfig.depthStencilInfo.depthTestEnable = VK_FALSE;
    pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;
    Pipeline::enableAlphaBlending(pipelineConfig);

    m_axisGizmoPipeline = std::make_unique<Pipeline>(
        m_context,
        "shaders/debug/axis_gizmo.vert.spv",
        "shaders/debug/axis_gizmo.frag.spv",
        pipelineConfig
    );
}

void PBRRenderer::createTransformGizmoPipeline(VkRenderPass renderPass) {
    m_transformGizmoPipeline.reset();
    if (m_transformGizmoPipelineLayout) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_transformGizmoPipelineLayout, nullptr);
        m_transformGizmoPipelineLayout = VK_NULL_HANDLE;
    }

    std::vector<VkDescriptorSetLayout> setLayouts = {
        m_globalDescriptorSetLayout->getDescriptorSetLayout(),
    };

    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(TransformGizmoPushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    pipelineLayoutInfo.pSetLayouts = setLayouts.data();
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &pipelineLayoutInfo, nullptr, &m_transformGizmoPipelineLayout));

    PipelineConfigInfo pipelineConfig{};
    Pipeline::defaultPipelineConfigInfo(pipelineConfig);
    pipelineConfig.multisampleInfo.rasterizationSamples = m_msaaSamples;
    pipelineConfig.renderPass = renderPass;
    pipelineConfig.pipelineLayout = m_transformGizmoPipelineLayout;

    pipelineConfig.bindingDescriptions.clear();
    pipelineConfig.attributeDescriptions.clear();
    pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    pipelineConfig.depthStencilInfo.depthTestEnable = VK_FALSE;
    pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;
    Pipeline::enableAlphaBlending(pipelineConfig);

    m_transformGizmoPipeline = std::make_unique<Pipeline>(
        m_context,
        "shaders/debug/transform_gizmo.vert.spv",
        "shaders/debug/transform_gizmo.frag.spv",
        pipelineConfig
    );
}

void PBRRenderer::createUniformBuffers() {
    m_uniformBuffers.resize(MAX_FRAMES_IN_FLIGHT * 2);
    m_lightsBuffers.resize(MAX_FRAMES_IN_FLIGHT * 2);

    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT * 2; i++) {
        m_uniformBuffers[i] = Buffer::createUniformBuffer(m_context, sizeof(UniformBufferObject));
        m_lightsBuffers[i] = Buffer::createUniformBuffer(m_context, sizeof(LightsUBO));
    }
}

void PBRRenderer::createDescriptorSets() {
    if (!m_globalDescriptorSets.empty() || !m_glassDescriptorSets.empty()) {
        m_context.waitIdle();
        if (!m_globalDescriptorSets.empty()) {
            m_descriptorPool->freeDescriptors(m_globalDescriptorSets);
            m_globalDescriptorSets.clear();
        }
        if (!m_glassDescriptorSets.empty()) {
            m_descriptorPool->freeDescriptors(m_glassDescriptorSets);
            m_glassDescriptorSets.clear();
        }
        m_glassDescriptorCache.clear();
    }

    m_globalDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT * 2);

    if (!m_brdfLUT) {
        unsigned char defaultEnv[] = {128, 128, 128, 255};
        m_brdfLUT = Image::createTextureImageFromMemory(m_context, defaultEnv, 1, 1, 4, false);
    }

    if (!m_fallbackEnvironmentMap) {
        m_fallbackEnvironmentMap = std::shared_ptr<Image>(
            new Image(
                m_context,
                1,
                1,
                1,
                VK_SAMPLE_COUNT_1_BIT,
                VK_FORMAT_R8G8B8A8_SRGB,
                VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                6,
                VK_IMAGE_VIEW_TYPE_CUBE
            )
        );

        if (m_fallbackEnvironmentMap) {
            m_fallbackEnvironmentMap->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

            VkCommandBuffer commandBuffer = m_context.beginSingleTimeCommands();
            VkClearColorValue clear{};
            clear.float32[0] = 0.0f;
            clear.float32[1] = 0.0f;
            clear.float32[2] = 0.0f;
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
                &range
            );
            m_context.endSingleTimeCommands(commandBuffer);

            m_fallbackEnvironmentMap->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
    }

    if (!m_environmentMap && m_fallbackEnvironmentMap) {
        m_environmentMap = m_fallbackEnvironmentMap;
    }

    if (!m_irradianceMap) {
        m_irradianceMap = m_environmentMap;
    }
    if (!m_prefilteredMap) {
        m_prefilteredMap = m_environmentMap;
    }

    uint32_t samplerMipLevels = 1;
    if (m_prefilteredMap) samplerMipLevels = std::max(samplerMipLevels, m_prefilteredMap->getMipLevels());
    if (m_irradianceMap) samplerMipLevels = std::max(samplerMipLevels, m_irradianceMap->getMipLevels());
    if (m_environmentMap) samplerMipLevels = std::max(samplerMipLevels, m_environmentMap->getMipLevels());
    // Environment sampler reads cubemaps (irradiance / prefiltered / raw env).
    // Cubemap addressing must be CLAMP_TO_EDGE so filtering across face boundaries
    // stays seamless; REPEAT caused visible face-edge artifacts on reflections.
    m_envSampler = std::make_shared<Sampler>(m_context, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
                                             VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 16.0f, samplerMipLevels);

    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT * 2; i++) {
        VkDescriptorBufferInfo uboInfo{};
        uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
        uboInfo.offset = 0;
        uboInfo.range = sizeof(UniformBufferObject);

        VkDescriptorBufferInfo lightsInfo{};
        lightsInfo.buffer = m_lightsBuffers[i]->getBuffer();
        lightsInfo.offset = 0;
        lightsInfo.range = sizeof(LightsUBO);

        VkDescriptorImageInfo irradianceInfo{};
        irradianceInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        irradianceInfo.imageView = m_irradianceMap->getImageView();
        irradianceInfo.sampler = m_envSampler->getSampler();

        VkDescriptorImageInfo prefilteredInfo{};
        prefilteredInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        prefilteredInfo.imageView = m_prefilteredMap->getImageView();
        prefilteredInfo.sampler = m_envSampler->getSampler();

        VkDescriptorImageInfo brdfInfo{};
        brdfInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        brdfInfo.imageView = m_brdfLUT->getImageView();
        brdfInfo.sampler = m_envSampler->getSampler();

        VkDescriptorImageInfo envInfo{};
        envInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        envInfo.imageView = (m_environmentMap ? m_environmentMap->getImageView()
            : (m_fallbackEnvironmentMap ? m_fallbackEnvironmentMap->getImageView() : VK_NULL_HANDLE));
        envInfo.sampler = m_envSampler->getSampler();

        DescriptorWriter(*m_globalDescriptorSetLayout, *m_descriptorPool)
            .writeBuffer(0, &uboInfo)
            .writeBuffer(1, &lightsInfo)
            .writeImage(2, &irradianceInfo)
            .writeImage(3, &prefilteredInfo)
            .writeImage(4, &brdfInfo)
            .writeImage(5, &envInfo)
            .build(m_globalDescriptorSets[i]);
    }

    if (!m_glassDescriptorSetLayout) return;

    m_glassSceneColorInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    m_glassSceneColorInfo.imageView = m_materialSystem->getDefaultWhiteTexture()->getImageView();
    m_glassSceneColorInfo.sampler = m_materialSystem->getDefaultSampler()->getSampler();

    m_glassSceneDepthInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    m_glassSceneDepthInfo.imageView = m_materialSystem->getDefaultWhiteTexture()->getImageView();
    m_glassSceneDepthInfo.sampler = m_materialSystem->getDefaultSampler()->getSampler();

    m_mirrorReflectionInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    m_mirrorReflectionInfo.imageView = m_materialSystem->getDefaultBlackTexture()->getImageView();
    m_mirrorReflectionInfo.sampler = m_materialSystem->getDefaultSampler()->getSampler();

    m_glassDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT * 2, VK_NULL_HANDLE);
    m_glassDescriptorCache.resize(MAX_FRAMES_IN_FLIGHT * 2);
    updateAllGlassDescriptorSets();
}

void PBRRenderer::setGlassSceneColor(VkImageView imageView, VkSampler sampler, VkImageLayout layout) {
    if (!m_glassDescriptorSetLayout) return;
    if (imageView == VK_NULL_HANDLE || sampler == VK_NULL_HANDLE) return;
    if (m_glassSceneColorInfo.imageView == imageView &&
        m_glassSceneColorInfo.sampler == sampler &&
        m_glassSceneColorInfo.imageLayout == layout) {
        return;
    }

    m_glassSceneColorInfo.imageLayout = layout;
    m_glassSceneColorInfo.imageView = imageView;
    m_glassSceneColorInfo.sampler = sampler;

    updateAllGlassDescriptorSets();
}

void PBRRenderer::setGlassSceneDepth(VkImageView imageView, VkSampler sampler, VkImageLayout layout) {
    if (!m_glassDescriptorSetLayout) return;
    if (imageView == VK_NULL_HANDLE || sampler == VK_NULL_HANDLE) return;
    if (m_glassSceneDepthInfo.imageView == imageView &&
        m_glassSceneDepthInfo.sampler == sampler &&
        m_glassSceneDepthInfo.imageLayout == layout) {
        return;
    }

    m_glassSceneDepthInfo.imageLayout = layout;
    m_glassSceneDepthInfo.imageView = imageView;
    m_glassSceneDepthInfo.sampler = sampler;

    updateAllGlassDescriptorSets();
}

void PBRRenderer::resetGlassSceneResources() {
    if (!m_glassDescriptorSetLayout || !m_materialSystem) return;
    if (!m_materialSystem->getDefaultWhiteTexture() || !m_materialSystem->getDefaultSampler()) return;

    m_glassSceneColorInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    m_glassSceneColorInfo.imageView = m_materialSystem->getDefaultWhiteTexture()->getImageView();
    m_glassSceneColorInfo.sampler = m_materialSystem->getDefaultSampler()->getSampler();

    m_glassSceneDepthInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    m_glassSceneDepthInfo.imageView = m_materialSystem->getDefaultWhiteTexture()->getImageView();
    m_glassSceneDepthInfo.sampler = m_materialSystem->getDefaultSampler()->getSampler();

    updateAllGlassDescriptorSets();
}

void PBRRenderer::setMirrorReflection(VkImageView imageView, VkSampler sampler, VkImageLayout layout,
                                     const glm::mat4& mirrorViewProj, bool enabled) {
    m_mirrorViewProj = mirrorViewProj;
    m_mirrorReflectionEnabled = enabled && imageView != VK_NULL_HANDLE && sampler != VK_NULL_HANDLE;
    if (!m_glassDescriptorSetLayout) return;

    if (!m_mirrorReflectionEnabled) {
        auto fallbackTexture = m_materialSystem->getDefaultBlackTexture();
        auto fallbackSampler = m_materialSystem->getDefaultSampler();
        imageView = fallbackTexture ? fallbackTexture->getImageView() : VK_NULL_HANDLE;
        sampler = fallbackSampler ? fallbackSampler->getSampler() : VK_NULL_HANDLE;
        layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    if (imageView == VK_NULL_HANDLE || sampler == VK_NULL_HANDLE) return;

    m_mirrorReflectionInfo.imageLayout = layout;
    m_mirrorReflectionInfo.imageView = imageView;
    m_mirrorReflectionInfo.sampler = sampler;
}

void PBRRenderer::setMirrorClipPlane(const glm::vec4& plane, bool enabled) {
    m_mirrorClipPlane = plane;
    m_mirrorClipPlaneEnabled = enabled;
}

void PBRRenderer::updateGlobalDescriptorSet(uint32_t frameIndex) {
    // Single IBL toggle drives the shader's branch selection.
    m_ubo.enableIBL = m_enableIBL ? 1.0f : 0.0f;
    m_ubo.mirrorViewProj = m_mirrorViewProj;
    m_ubo.mirrorParams = glm::vec4(m_mirrorReflectionEnabled ? 1.0f : 0.0f,
                                   m_mirrorClipPlaneEnabled ? 1.0f : 0.0f,
                                   0.0f,
                                   0.0f);
    m_ubo.mirrorClipPlane = m_mirrorClipPlane;

    // Map, copy, and unmap the uniform buffers
    m_uniformBuffers[frameIndex]->map();
    m_uniformBuffers[frameIndex]->copyTo(&m_ubo, sizeof(m_ubo));
    m_uniformBuffers[frameIndex]->unmap();
    
    m_lightsBuffers[frameIndex]->map();
    m_lightsBuffers[frameIndex]->copyTo(&m_lightsUBO, sizeof(m_lightsUBO));
    m_lightsBuffers[frameIndex]->unmap();
}

void PBRRenderer::updateGlassDescriptorSet(uint32_t descriptorIndex) {
    if (!m_glassDescriptorSetLayout || !m_descriptorPool) return;
    if (descriptorIndex >= m_glassDescriptorSets.size()) return;
    if (m_glassDescriptorCache.size() < m_glassDescriptorSets.size()) {
        m_glassDescriptorCache.resize(m_glassDescriptorSets.size());
    }
    if (m_glassSceneColorInfo.imageView == VK_NULL_HANDLE || m_glassSceneColorInfo.sampler == VK_NULL_HANDLE) return;
    if (m_glassSceneDepthInfo.imageView == VK_NULL_HANDLE || m_glassSceneDepthInfo.sampler == VK_NULL_HANDLE) return;
    if (m_mirrorReflectionInfo.imageView == VK_NULL_HANDLE || m_mirrorReflectionInfo.sampler == VK_NULL_HANDLE) return;

    GlassDescriptorCache& cache = m_glassDescriptorCache[descriptorIndex];
    if (m_glassDescriptorSets[descriptorIndex] != VK_NULL_HANDLE &&
        cache.valid &&
        sameDescriptorImageInfo(cache.sceneColor, m_glassSceneColorInfo) &&
        sameDescriptorImageInfo(cache.sceneDepth, m_glassSceneDepthInfo) &&
        sameDescriptorImageInfo(cache.mirrorReflection, m_mirrorReflectionInfo)) {
        return;
    }

    if (m_glassDescriptorSets[descriptorIndex] == VK_NULL_HANDLE) {
        DescriptorWriter(*m_glassDescriptorSetLayout, *m_descriptorPool)
            .writeImage(0, &m_glassSceneColorInfo)
            .writeImage(1, &m_glassSceneDepthInfo)
            .writeImage(2, &m_mirrorReflectionInfo)
            .build(m_glassDescriptorSets[descriptorIndex]);
        cache.sceneColor = m_glassSceneColorInfo;
        cache.sceneDepth = m_glassSceneDepthInfo;
        cache.mirrorReflection = m_mirrorReflectionInfo;
        cache.valid = true;
        return;
    }

    DescriptorWriter(*m_glassDescriptorSetLayout, *m_descriptorPool)
        .writeImage(0, &m_glassSceneColorInfo)
        .writeImage(1, &m_glassSceneDepthInfo)
        .writeImage(2, &m_mirrorReflectionInfo)
        .overwrite(m_glassDescriptorSets[descriptorIndex]);
    cache.sceneColor = m_glassSceneColorInfo;
    cache.sceneDepth = m_glassSceneDepthInfo;
    cache.mirrorReflection = m_mirrorReflectionInfo;
    cache.valid = true;
}

void PBRRenderer::updateAllGlassDescriptorSets() {
    if (m_glassDescriptorSets.empty()) {
        m_glassDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT * 2, VK_NULL_HANDLE);
    }
    if (m_glassDescriptorCache.size() < m_glassDescriptorSets.size()) {
        m_glassDescriptorCache.resize(m_glassDescriptorSets.size());
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_glassDescriptorSets.size()); i++) {
        updateGlassDescriptorSet(i);
    }
}

void PBRRenderer::beginFrame(VkCommandBuffer commandBuffer, uint32_t frameIndex) {
    m_currentFrame = frameIndex % MAX_FRAMES_IN_FLIGHT;
    m_activeDescriptorIndex = m_currentFrame * 2;
    m_activeGpuDrivenFrameToken = 0;
}

void PBRRenderer::endFrame(VkCommandBuffer commandBuffer) {
}

void PBRRenderer::setRenderPassSlot(uint32_t slot) {
    m_activeDescriptorIndex = m_currentFrame * 2 + std::min(slot, 1u);
    updateGlassDescriptorSet(m_activeDescriptorIndex);
}

void PBRRenderer::renderModel(VkCommandBuffer commandBuffer, Model& model, const Camera& camera) {
    // Update UBO
    m_ubo.view = camera.getView();
    m_ubo.proj = camera.getProjection();
    m_ubo.model = model.getTransform();
    m_ubo.normalMatrix = glm::transpose(glm::inverse(m_ubo.model));
    m_ubo.cameraPos = camera.getPosition();

    updateGlobalDescriptorSet(m_activeDescriptorIndex);
    const glm::mat4 viewProjection = m_ubo.proj * m_ubo.view;
    const NaniteLikeViewParams naniteView{
        camera.getPosition(),
        std::abs(m_ubo.proj[1][1]) * static_cast<float>(std::max(m_extent.height, 1u)) * 0.5f
    };

    auto& materials = model.getMaterials();
    for (auto& mat : materials) {
        (void)m_materialSystem->getOrCreateDescriptorSet(mat);
    }

    // Bind global descriptor set
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, 1,
                           &m_globalDescriptorSets[m_activeDescriptorIndex], 0, nullptr);

    if (m_activeDescriptorIndex < m_glassDescriptorSets.size() && m_glassDescriptorSets[m_activeDescriptorIndex] != VK_NULL_HANDLE) {
        VkDescriptorSet glassDescriptorSet = m_glassDescriptorSets[m_activeDescriptorIndex];
        vkCmdBindDescriptorSets(
            commandBuffer,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            m_pipelineLayout,
            2,
            1,
            &glassDescriptorSet,
            0,
            nullptr
        );
    }

    m_pipeline->bind(commandBuffer);
    model.draw(commandBuffer, m_pipelineLayout, [&](const Node& node, const Primitive& primitive) -> bool {
        if (primitive.materialIndex >= 0 && primitive.materialIndex < static_cast<int>(materials.size())) {
            auto& mat = materials[primitive.materialIndex];
            if (mat.materialModel == MaterialModel::Glass || classifyMaterialSemantic(mat) == MaterialSemantic::Mirror) return false;
            if (mat.alphaMode == AlphaMode::Blend) return false;
            
            if (mat.doubleSided) {
                m_pipelineDoubleSided->bind(commandBuffer);
            } else {
                m_pipeline->bind(commandBuffer);
            }

            VkDescriptorSet matDescSet = m_materialSystem->getOrCreateDescriptorSet(mat);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 1, 1,
                                   &matDescSet, 0, nullptr);
            return true;
        }
        return true;
    }, &viewProjection, &naniteView, true, m_activeGpuDrivenFrameToken);

    // Draw transparent objects
    m_pipelineAlphaBlend->bind(commandBuffer);
    model.draw(commandBuffer, m_pipelineLayout, [&](const Node& node, const Primitive& primitive) -> bool {
        if (primitive.materialIndex >= 0 && primitive.materialIndex < static_cast<int>(materials.size())) {
            auto& mat = materials[primitive.materialIndex];
            if (mat.materialModel == MaterialModel::Glass || classifyMaterialSemantic(mat) == MaterialSemantic::Mirror) return false;
            if (mat.alphaMode != AlphaMode::Blend) return false;

            VkDescriptorSet matDescSet = m_materialSystem->getOrCreateDescriptorSet(mat);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 1, 1,
                                   &matDescSet, 0, nullptr);
            return true;
        }
        return true;
    }, &viewProjection, &naniteView, false, m_activeGpuDrivenFrameToken);
}

void PBRRenderer::renderGlassModel(VkCommandBuffer commandBuffer, Model& model, const Camera& camera) {
    if (!m_pipelineGlass || !m_pipelineGlassDoubleSided) return;
    if (m_activeDescriptorIndex >= m_glassDescriptorSets.size()) return;
    if (m_glassDescriptorSets[m_activeDescriptorIndex] == VK_NULL_HANDLE) return;

    m_ubo.view = camera.getView();
    m_ubo.proj = camera.getProjection();
    m_ubo.model = model.getTransform();
    m_ubo.normalMatrix = glm::transpose(glm::inverse(m_ubo.model));
    m_ubo.cameraPos = camera.getPosition();

    updateGlobalDescriptorSet(m_activeDescriptorIndex);
    const glm::mat4 viewProjection = m_ubo.proj * m_ubo.view;
    const NaniteLikeViewParams naniteView{
        camera.getPosition(),
        std::abs(m_ubo.proj[1][1]) * static_cast<float>(std::max(m_extent.height, 1u)) * 0.5f
    };

    auto& materials = model.getMaterials();
    for (auto& mat : materials) {
        (void)m_materialSystem->getOrCreateDescriptorSet(mat);
    }

    vkCmdBindDescriptorSets(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        m_pipelineLayout,
        0,
        1,
        &m_globalDescriptorSets[m_activeDescriptorIndex],
        0,
        nullptr
    );

    VkDescriptorSet glassDescriptorSet = m_glassDescriptorSets[m_activeDescriptorIndex];
    vkCmdBindDescriptorSets(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        m_pipelineLayout,
        2,
        1,
        &glassDescriptorSet,
        0,
        nullptr
    );

    m_pipelineGlass->bind(commandBuffer);
    model.draw(commandBuffer, m_pipelineLayout, [&](const Node& node, const Primitive& primitive) -> bool {
        if (primitive.materialIndex >= 0 && primitive.materialIndex < static_cast<int>(materials.size())) {
            auto& mat = materials[primitive.materialIndex];
            if (mat.materialModel != MaterialModel::Glass && classifyMaterialSemantic(mat) != MaterialSemantic::Mirror) return false;

            if (mat.doubleSided) {
                m_pipelineGlassDoubleSided->bind(commandBuffer);
            } else {
                m_pipelineGlass->bind(commandBuffer);
            }

            VkDescriptorSet matDescSet = m_materialSystem->getOrCreateDescriptorSet(mat);
            vkCmdBindDescriptorSets(
                commandBuffer,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                m_pipelineLayout,
                1,
                1,
                &matDescSet,
                0,
                nullptr
            );
            return true;
        }
        return false;
    }, &viewProjection, &naniteView, false, m_activeGpuDrivenFrameToken);
}

void PBRRenderer::renderGlassScene(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, const Camera& camera) {
    std::vector<Model*> sortedModels;
    sortedModels.reserve(models.size());
    for (auto* model : models) {
        if (model) {
            sortedModels.push_back(model);
        }
    }

    const glm::vec3 cameraPos = camera.getPosition();
    std::sort(sortedModels.begin(), sortedModels.end(), [&](const Model* a, const Model* b) {
        const glm::vec3 pa = glm::vec3(a->getTransform()[3]);
        const glm::vec3 pb = glm::vec3(b->getTransform()[3]);
        return glm::length2(pa - cameraPos) > glm::length2(pb - cameraPos);
    });

    for (auto* model : sortedModels) {
        renderGlassModel(commandBuffer, *model, camera);
    }
}

void PBRRenderer::prepareGpuDrivenNanite(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, const Camera& camera) {
    if (!m_gpuDrivenNanitePipeline || m_gpuDrivenNanitePipelineLayout == VK_NULL_HANDLE || !m_gpuDrivenNaniteDescriptorSetLayout) {
        return;
    }

    m_ubo.view = camera.getView();
    m_ubo.proj = camera.getProjection();

    const glm::mat4 viewProjection = m_ubo.proj * m_ubo.view;
    const NaniteLikeViewParams naniteView{
        camera.getPosition(),
        std::abs(m_ubo.proj[1][1]) * static_cast<float>(std::max(m_extent.height, 1u)) * 0.5f
    };
    m_activeGpuDrivenFrameToken = ++m_gpuDrivenFrameSerial;

    m_gpuDrivenNanitePipeline->bind(commandBuffer);
    for (auto* model : models) {
        if (model) {
            model->prepareGpuDrivenNanite(
                *m_gpuDrivenNaniteDescriptorSetLayout,
                *m_descriptorPool,
                commandBuffer,
                m_gpuDrivenNanitePipelineLayout,
                viewProjection,
                naniteView,
                m_activeGpuDrivenFrameToken
            );
        }
    }
}

void PBRRenderer::renderScene(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, const Camera& camera) {
    for (auto* model : models) {
        if (model) {
            renderModel(commandBuffer, *model, camera);
        }
    }

    renderLightGizmos(commandBuffer, camera);
    renderAxisGizmo(commandBuffer, camera);
    renderTransformGizmo(commandBuffer, camera);
}

void PBRRenderer::renderAxisGizmo(VkCommandBuffer commandBuffer, const Camera& camera) {
    if (!m_showAxisGizmo) return;
    if (!m_axisGizmoPipeline || !m_axisGizmoPipelineLayout) return;
    if (m_axisGizmoLength <= 0.0f) return;

    const float majorStep = (m_axisMajorTickStep > 0.0f) ? m_axisMajorTickStep : 1.0f;
    const float minorStep = (m_axisMinorTickStep > 0.0f) ? m_axisMinorTickStep : (majorStep * 0.1f);

    const int majorCount = static_cast<int>(m_axisGizmoLength / majorStep);
    const int minorDiv = std::max(static_cast<int>(majorStep / minorStep + 0.5f), 1);
    int ticksPerSide = majorCount * minorDiv;
    ticksPerSide = std::clamp(ticksPerSide, 0, 2000);

    const uint32_t vertexCount = 6u + static_cast<uint32_t>(ticksPerSide) * 12u;

    struct AxisPC {
        float axisLength;
        float majorStep;
        float minorStep;
        float majorTickSize;
        float minorTickSize;
        float alphaMajor;
        float alphaMinor;
        float pad;
    } pc;

    pc.axisLength = m_axisGizmoLength;
    pc.majorStep = majorStep;
    pc.minorStep = minorStep;

    const float maxTickSize = m_axisGizmoLength * 0.05f;
    const float majorTickSize = std::clamp(majorStep * 0.10f, 0.0025f, maxTickSize);
    const float minorTickSize = majorTickSize * 0.60f;

    pc.majorTickSize = majorTickSize;
    pc.minorTickSize = minorTickSize;
    pc.alphaMajor = 0.85f;
    pc.alphaMinor = 0.30f;
    pc.pad = 0.0f;

    m_ubo.model = glm::mat4(1.0f);
    m_ubo.view = camera.getView();
    m_ubo.proj = camera.getProjection();
    m_ubo.normalMatrix = glm::mat4(1.0f);
    m_ubo.cameraPos = camera.getPosition();
    updateGlobalDescriptorSet(m_activeDescriptorIndex);

    m_axisGizmoPipeline->bind(commandBuffer);
    vkCmdBindDescriptorSets(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        m_axisGizmoPipelineLayout,
        0,
        1,
        &m_globalDescriptorSets[m_activeDescriptorIndex],
        0,
        nullptr
    );

    vkCmdPushConstants(
        commandBuffer,
        m_axisGizmoPipelineLayout,
        VK_SHADER_STAGE_VERTEX_BIT,
        0,
        sizeof(pc),
        &pc
    );

    vkCmdDraw(commandBuffer, vertexCount, 1, 0, 0);
}

void PBRRenderer::renderLightGizmos(VkCommandBuffer commandBuffer, const Camera& camera) {
    if (!m_showLightGizmo) return;
    if (!m_lightGizmoPipeline || !m_lightGizmoPipelineLayout) return;

    uint32_t lightCount = static_cast<uint32_t>(m_lightsUBO.numLights);
    if (lightCount == 0) return;
    if (lightCount > 8) lightCount = 8;

    m_ubo.model = glm::mat4(1.0f);
    m_ubo.view = camera.getView();
    m_ubo.proj = camera.getProjection();
    m_ubo.normalMatrix = glm::mat4(1.0f);
    m_ubo.cameraPos = camera.getPosition();
    updateGlobalDescriptorSet(m_activeDescriptorIndex);

    m_lightGizmoPipeline->bind(commandBuffer);
    vkCmdBindDescriptorSets(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        m_lightGizmoPipelineLayout,
        0,
        1,
        &m_globalDescriptorSets[m_activeDescriptorIndex],
        0,
        nullptr
    );

    vkCmdDraw(commandBuffer, lightCount, 1, 0, 0);
}

void PBRRenderer::renderTransformGizmo(VkCommandBuffer commandBuffer, const Camera& camera) {
    if (!m_showTransformGizmo) return;
    if (!m_transformGizmoPipeline || !m_transformGizmoPipelineLayout) return;
    if (m_transformGizmoMode <= 0) return;
    if (m_transformGizmoScale <= 0.0f) return;

    m_ubo.model = glm::mat4(1.0f);
    m_ubo.view = camera.getView();
    m_ubo.proj = camera.getProjection();
    m_ubo.normalMatrix = glm::mat4(1.0f);
    m_ubo.cameraPos = camera.getPosition();
    updateGlobalDescriptorSet(m_activeDescriptorIndex);

    TransformGizmoPushConstants pc{};
    pc.originAndScale = glm::vec4(m_transformGizmoOrigin, m_transformGizmoScale);
    pc.params = glm::ivec4(m_transformGizmoMode, m_transformGizmoLockedAxis, 96, 0);

    m_transformGizmoPipeline->bind(commandBuffer);
    vkCmdBindDescriptorSets(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        m_transformGizmoPipelineLayout,
        0,
        1,
        &m_globalDescriptorSets[m_activeDescriptorIndex],
        0,
        nullptr
    );

    vkCmdPushConstants(
        commandBuffer,
        m_transformGizmoPipelineLayout,
        VK_SHADER_STAGE_VERTEX_BIT,
        0,
        sizeof(pc),
        &pc
    );

    uint32_t vertexCount = 0u;
    if (m_transformGizmoMode == 1) {
        vertexCount = 30u;
    } else if (m_transformGizmoMode == 2) {
        vertexCount = 96u * 2u * 3u;
    } else if (m_transformGizmoMode == 3) {
        vertexCount = 24u;
    }
    if (vertexCount == 0u) return;

    vkCmdDraw(commandBuffer, vertexCount, 1, 0, 0);
}

void PBRRenderer::updateLights(const LightsUBO& lights) {
    m_lightsUBO = lights;
}

void PBRRenderer::setAxisGizmo(bool enabled, float length) {
    m_showAxisGizmo = enabled;
    m_axisGizmoLength = length;
}

void PBRRenderer::setAxisGizmo(bool enabled, float length, float majorTickStep, float minorTickStep) {
    m_showAxisGizmo = enabled;
    m_axisGizmoLength = length;
    m_axisMajorTickStep = majorTickStep;
    m_axisMinorTickStep = minorTickStep;
}

void PBRRenderer::setTransformGizmo(bool enabled, const glm::vec3& origin, float scale, int mode, int lockedAxis) {
    m_showTransformGizmo = enabled;
    m_transformGizmoOrigin = origin;
    m_transformGizmoScale = std::max(scale, 0.001f);
    m_transformGizmoMode = mode;
    m_transformGizmoLockedAxis = lockedAxis;
}

void PBRRenderer::clearMaterialCache() {
    m_materialSystem->clearMaterials();
}

void PBRRenderer::setEnvironmentCubemap(std::shared_ptr<Image> envMap, const std::string& sourceId) {
    m_context.waitIdle();

    if (envMap) {
        m_environmentMap = std::move(envMap);
    } else if (m_fallbackEnvironmentMap) {
        m_environmentMap = m_fallbackEnvironmentMap;
    }

    // Lazily create the IBL generator the first time we have a real environment.
    // The generator constructor precomputes (or loads from disk cache) the shared BRDF LUT once.
    if (!m_iblGenerator) {
        try {
            m_iblGenerator = std::make_unique<IBLGenerator>(m_context);
        } catch (const std::exception&) {
            m_iblGenerator.reset();
        }
    }

    // Regenerate diffuse irradiance and specular prefilter from the new environment.
    // Skip the compute path for the tiny 1x1 fallback cubemap (saves pipeline setup
    // and avoids sampling a source with only 1 pixel per face).
    bool generated = false;
    if (m_iblGenerator && m_environmentMap && m_environmentMap != m_fallbackEnvironmentMap) {
        auto r = m_iblGenerator->generate(m_environmentMap, sourceId);
        if (r.diffuseIrradiance && r.specularPrefiltered && r.brdfLUT) {
            m_irradianceMap = r.diffuseIrradiance;
            m_prefilteredMap = r.specularPrefiltered;
            m_brdfLUT = r.brdfLUT;
            generated = true;
        }
    }

    if (!generated) {
        // Fallback: bind the environment directly so shaders still produce something sensible.
        m_irradianceMap = m_environmentMap;
        m_prefilteredMap = m_environmentMap;
        // Keep the existing (placeholder) BRDF LUT if the generator isn't available.
    }

    m_envSampler.reset();
    createDescriptorSets();
}

void PBRRenderer::setEnvironmentMap(std::shared_ptr<Image> envMap, std::shared_ptr<Image> irradianceMap,
                                     std::shared_ptr<Image> prefilteredMap, std::shared_ptr<Image> brdfLUT) {
    m_context.waitIdle();

    m_environmentMap = envMap;
    m_irradianceMap = irradianceMap;
    m_prefilteredMap = prefilteredMap;
    m_brdfLUT = brdfLUT;

    m_envSampler.reset();

    createDescriptorSets();
}

void PBRRenderer::recreatePipeline(VkRenderPass sceneRenderPass, VkRenderPass compositeRenderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples) {
    m_extent = extent;
    m_msaaSamples = msaaSamples;
    createPipeline(sceneRenderPass);
    createGlassPipeline(compositeRenderPass);
    createLightGizmoPipeline(sceneRenderPass);
    createAxisGizmoPipeline(sceneRenderPass);
    createTransformGizmoPipeline(sceneRenderPass);
}

} // namespace vkgltf
