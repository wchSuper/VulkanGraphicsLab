#include "Renderer/FluidParticleRenderer.h"

namespace vkgltf {

FluidParticleRenderer::FluidParticleRenderer(VulkanContext& context, VkRenderPass renderPass, VkExtent2D extent,
                                           VkSampleCountFlagBits msaaSamples)
    : m_context(context), m_renderPass(renderPass), m_extent(extent), m_msaaSamples(msaaSamples) {
    createDescriptorPool();
    createDescriptorSetLayout();
    createPipelineLayout();
    createUniformBuffers();
    createDescriptorSets();
}

FluidParticleRenderer::~FluidParticleRenderer() {
    m_pipeline.reset();
    m_pipelineGhost.reset();

    if (m_pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_pipelineLayout, nullptr);
        m_pipelineLayout = VK_NULL_HANDLE;
    }

    m_descriptorSetLayout.reset();
    m_descriptorPool.reset();
}

void FluidParticleRenderer::recreatePipeline(VkRenderPass renderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples) {
    m_renderPass = renderPass;
    m_extent = extent;
    m_msaaSamples = msaaSamples;

    if ((m_pipeline || m_pipelineGhost) && m_particleStride != 0) {
        createPipeline(renderPass);
    }
}

void FluidParticleRenderer::setRenderStyle(RenderStyle style) {
    if (m_renderStyle == style) return;
    m_renderStyle = style;
    m_pipeline.reset();
    m_pipelineGhost.reset();
    if (m_particleStride != 0) {
        createPipeline(m_renderPass);
    }
}

void FluidParticleRenderer::setSphereAmbient(float ambient) {
    m_sphereAmbient = std::clamp(ambient, 0.0f, 4.0f);
}

void FluidParticleRenderer::setSphereSpecular(float power, float intensity) {
    m_sphereSpecPower = std::clamp(power, 1.0f, 256.0f);
    m_sphereSpecIntensity = std::clamp(intensity, 0.0f, 8.0f);
}

void FluidParticleRenderer::render(VkCommandBuffer commandBuffer,
                                 const Camera& camera,
                                 uint32_t frameIndex,
                                 VkBuffer particleBuffer,
                                 uint32_t particleCount,
                                 uint32_t firstParticle,
                                 uint32_t particleStride,
                                 float pointScale,
                                 const glm::vec4& color,
                                 float speedThreshold,
                                 float speedSoftness,
                                 float stretchScale,
                                 float particleRadius,
                                 const LightsUBO* lightsUbo,
                                 bool ghostBlend) {
    if (particleBuffer == VK_NULL_HANDLE || particleCount == 0) return;
    if (particleStride == 0) return;

    if (!m_pipeline || !m_pipelineGhost || m_particleStride != particleStride) {
        m_particleStride = particleStride;
        createPipeline(m_renderPass);
    }

    if (!m_pipeline || m_pipelineLayout == VK_NULL_HANDLE) return;

    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    updateUniformBuffer(idx, camera, pointScale, color, speedThreshold, speedSoftness, stretchScale, particleRadius, lightsUbo);

    if (ghostBlend && m_pipelineGhost) {
        m_pipelineGhost->bind(commandBuffer);
    } else {
        m_pipeline->bind(commandBuffer);
    }

    VkDescriptorSet set = m_descriptorSets[idx];
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, 1, &set, 0, nullptr);

    VkDeviceSize offsets[] = {0};
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, &particleBuffer, offsets);

    vkCmdDraw(commandBuffer, particleCount, 1, firstParticle, 0);
}

void FluidParticleRenderer::createDescriptorPool() {
    m_descriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(MAX_FRAMES_IN_FLIGHT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAX_FRAMES_IN_FLIGHT)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();
}

void FluidParticleRenderer::createDescriptorSetLayout() {
    m_descriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();
}

void FluidParticleRenderer::createPipelineLayout() {
    std::vector<VkDescriptorSetLayout> setLayouts = {
        m_descriptorSetLayout->getDescriptorSetLayout(),
    };

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    pipelineLayoutInfo.pSetLayouts = setLayouts.data();

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));
}

void FluidParticleRenderer::createPipeline(VkRenderPass renderPass) {
    PipelineConfigInfo pipelineConfig{};
    Pipeline::defaultPipelineConfigInfo(pipelineConfig);

    pipelineConfig.multisampleInfo.rasterizationSamples = m_msaaSamples;
    pipelineConfig.renderPass = renderPass;
    pipelineConfig.pipelineLayout = m_pipelineLayout;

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

    VkVertexInputAttributeDescription attribVel{};
    attribVel.binding = 0;
    attribVel.location = 1;
    attribVel.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attribVel.offset = sizeof(glm::vec4);
    pipelineConfig.attributeDescriptions.push_back(attribVel);

    pipelineConfig.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    pipelineConfig.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;

    std::string vertPath = "shaders/fluid/particle.vert.spv";
    std::string fragPath = "shaders/fluid/particle.frag.spv";

    if (m_renderStyle == RenderStyle::SphereImpostor) {
        pipelineConfig.depthStencilInfo.depthTestEnable = VK_TRUE;
        pipelineConfig.depthStencilInfo.depthWriteEnable = VK_TRUE;

        pipelineConfig.colorBlendAttachment.blendEnable = VK_FALSE;

        vertPath = "shaders/fluid/particle_sphere.vert.spv";
        fragPath = "shaders/fluid/particle_sphere.frag.spv";
    } else {
        pipelineConfig.depthStencilInfo.depthTestEnable = VK_TRUE;
        pipelineConfig.depthStencilInfo.depthWriteEnable = VK_FALSE;

        pipelineConfig.colorBlendAttachment.blendEnable = VK_TRUE;
        pipelineConfig.colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        pipelineConfig.colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        pipelineConfig.colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
        pipelineConfig.colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        pipelineConfig.colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        pipelineConfig.colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
    }

    m_pipeline = std::make_unique<Pipeline>(m_context, vertPath, fragPath, pipelineConfig);

    PipelineConfigInfo ghostConfig = pipelineConfig;
    if (m_renderStyle == RenderStyle::SoftSprite) {
        ghostConfig.colorBlendAttachment.blendEnable = VK_TRUE;
        ghostConfig.colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        ghostConfig.colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        ghostConfig.colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
        ghostConfig.colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        ghostConfig.colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        ghostConfig.colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    m_pipelineGhost = std::make_unique<Pipeline>(m_context, vertPath, fragPath, ghostConfig);
}

void FluidParticleRenderer::createUniformBuffers() {
    m_uniformBuffers.resize(MAX_FRAMES_IN_FLIGHT);
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        m_uniformBuffers[i] = Buffer::createUniformBuffer(m_context, sizeof(ParticleUBO));
    }
}

void FluidParticleRenderer::createDescriptorSets() {
    m_descriptorSets.resize(MAX_FRAMES_IN_FLIGHT);

    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        VkDescriptorBufferInfo uboInfo{};
        uboInfo.buffer = m_uniformBuffers[i]->getBuffer();
        uboInfo.offset = 0;
        uboInfo.range = sizeof(ParticleUBO);

        DescriptorWriter(*m_descriptorSetLayout, *m_descriptorPool)
            .writeBuffer(0, &uboInfo)
            .build(m_descriptorSets[i]);
    }
}

void FluidParticleRenderer::updateUniformBuffer(uint32_t frameIndex,
                                               const Camera& camera,
                                               float pointScale,
                                               const glm::vec4& color,
                                               float speedThreshold,
                                               float speedSoftness,
                                               float stretchScale,
                                               float particleRadius,
                                               const LightsUBO* lightsUbo) {
    ParticleUBO ubo{};
    ubo.view = camera.getView();
    ubo.proj = camera.getProjection();
    ubo.viewProj = ubo.proj * ubo.view;
    ubo.color = color;
    ubo.pointScale = pointScale;
    ubo.speedThreshold = speedThreshold;
    ubo.speedSoftness = speedSoftness;
    ubo.stretchScale = stretchScale;

    ubo.particleRadius = particleRadius;
    ubo.specPower = m_sphereSpecPower;
    ubo.specIntensity = m_sphereSpecIntensity;

    // Basic directional light for sphere impostor mode.
    // Match PBR shader convention: use -direction as light vector.
    glm::vec3 Lview(0.0f, -1.0f, 0.0f);
    glm::vec3 lightColor(1.0f);
    float lightIntensity = 1.0f;
    float ambient = m_sphereAmbient;

    if (lightsUbo && lightsUbo->numLights > 0) {
        // Prefer first directional light if available.
        int chosen = 0;
        for (int i = 0; i < lightsUbo->numLights; i++) {
            if (lightsUbo->lights[i].type == 0) {
                chosen = i;
                break;
            }
        }

        const auto& l = lightsUbo->lights[chosen];
        glm::vec3 dirWorld = glm::normalize(glm::vec3(l.direction));
        glm::vec3 Lworld = -dirWorld;
        glm::vec3 Lv = glm::vec3(ubo.view * glm::vec4(Lworld, 0.0f));
        if (glm::dot(Lv, Lv) > 1e-8f) {
            Lview = glm::normalize(Lv);
        }

        lightColor = glm::vec3(l.color);
        lightIntensity = l.intensity;
    }

    ubo.lightDirIntensity = glm::vec4(Lview, lightIntensity);
    ubo.lightColorAmbient = glm::vec4(lightColor, ambient);

    m_uniformBuffers[frameIndex]->map();
    m_uniformBuffers[frameIndex]->copyTo(&ubo, sizeof(ubo));
    m_uniformBuffers[frameIndex]->unmap();
}

} // namespace vkgltf
