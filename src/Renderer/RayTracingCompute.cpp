#include "Renderer/RayTracingCompute.h"

#include "Core/Pipeline.h"

namespace vkgltf {

namespace {

VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule));
    return shaderModule;
}

}

RayTracingCompute::RayTracingCompute(VulkanContext& context, uint32_t width, uint32_t height, VkRenderPass renderPass,
                                     VkSampleCountFlagBits msaaSamples)
    : m_context(context), m_width(width), m_height(height), m_msaaSamples(msaaSamples), m_fullscreenRenderPass(renderPass) {
    m_cameraBuffer = Buffer::createUniformBuffer(m_context, sizeof(RTCameraUBO));
    m_sceneBuffer = Buffer::createUniformBuffer(m_context, sizeof(RTSceneUBO));
    m_cameraBuffer->map();
    m_sceneBuffer->map();

    m_sceneData.maxBounces = 2;
    m_sceneData.samplesPerPixel = 1;
    m_sceneData.sunDirection = glm::normalize(glm::vec3(-0.5f, -1.0f, -0.25f));
    m_sceneData.sunIntensity = 1.5f;
    m_sceneData.skyColorZenith = glm::vec3(0.45f, 0.65f, 0.95f);
    m_sceneData.skyColorHorizon = glm::vec3(0.95f, 0.95f, 1.0f);

    setupDefaultScene();
    createStorageImage();
    createDescriptorSets();
    createComputePipeline();
    createFullscreenPipeline(renderPass);
    updateDescriptorSets();
}

RayTracingCompute::~RayTracingCompute() {
    if (m_computePipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(m_context.getDevice(), m_computePipeline, nullptr);
    }
    if (m_computePipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_computePipelineLayout, nullptr);
    }
    if (m_fullscreenPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(m_context.getDevice(), m_fullscreenPipeline, nullptr);
    }
    if (m_fullscreenPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_fullscreenPipelineLayout, nullptr);
    }
    if (m_computeDescriptorSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_context.getDevice(), m_computeDescriptorSetLayout, nullptr);
    }
    if (m_fullscreenDescriptorSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_context.getDevice(), m_fullscreenDescriptorSetLayout, nullptr);
    }
    if (m_descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_context.getDevice(), m_descriptorPool, nullptr);
    }
    if (m_sampler != VK_NULL_HANDLE) {
        vkDestroySampler(m_context.getDevice(), m_sampler, nullptr);
    }
}

void RayTracingCompute::resize(uint32_t width, uint32_t height, VkRenderPass renderPass, VkSampleCountFlagBits msaaSamples) {
    const bool sizeChanged = (width != m_width) || (height != m_height);
    const bool passChanged = (renderPass != m_fullscreenRenderPass);
    const bool msaaChanged = (msaaSamples != m_msaaSamples);

    if (!sizeChanged && !passChanged && !msaaChanged) {
        return;
    }

    vkDeviceWaitIdle(m_context.getDevice());

    if (sizeChanged) {
        m_width = width;
        m_height = height;
        m_storageImage.reset();
        createStorageImage();
        updateDescriptorSets();
    }

    if (passChanged || msaaChanged) {
        m_fullscreenRenderPass = renderPass;
        m_msaaSamples = msaaSamples;

        if (m_fullscreenPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_context.getDevice(), m_fullscreenPipeline, nullptr);
            m_fullscreenPipeline = VK_NULL_HANDLE;
        }
        if (m_fullscreenPipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(m_context.getDevice(), m_fullscreenPipelineLayout, nullptr);
            m_fullscreenPipelineLayout = VK_NULL_HANDLE;
        }

        createFullscreenPipeline(renderPass);
        updateDescriptorSets();
    }
}

void RayTracingCompute::render(VkCommandBuffer commandBuffer, const Camera& camera) {
    if (m_computePipeline == VK_NULL_HANDLE || m_computePipelineLayout == VK_NULL_HANDLE ||
        m_computeDescriptorSet == VK_NULL_HANDLE || !m_storageImage) {
        return;
    }

    RTCameraUBO cameraData{};
    cameraData.viewInverse = camera.getInverseView();
    cameraData.projInverse = glm::inverse(camera.getProjection());
    cameraData.cameraPos = camera.getPosition();
    cameraData.time = static_cast<float>(glfwGetTime());
    m_cameraBuffer->copyTo(&cameraData, sizeof(cameraData));

    m_sceneData.maxBounces = std::max(1, m_sceneData.maxBounces);
    m_sceneData.samplesPerPixel = std::max(1, m_sceneData.samplesPerPixel);
    m_sceneBuffer->copyTo(&m_sceneData, sizeof(m_sceneData));

    VkImageMemoryBarrier preDispatchBarrier{};
    preDispatchBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    preDispatchBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    preDispatchBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    preDispatchBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    preDispatchBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    preDispatchBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    preDispatchBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    preDispatchBarrier.image = m_storageImage->getImage();
    preDispatchBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    preDispatchBarrier.subresourceRange.baseMipLevel = 0;
    preDispatchBarrier.subresourceRange.levelCount = 1;
    preDispatchBarrier.subresourceRange.baseArrayLayer = 0;
    preDispatchBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &preDispatchBarrier);

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_computePipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_computePipelineLayout, 0, 1, &m_computeDescriptorSet, 0, nullptr);

    const uint32_t groupCountX = (m_width + 15u) / 16u;
    const uint32_t groupCountY = (m_height + 15u) / 16u;
    vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);

    VkImageMemoryBarrier postDispatchBarrier{};
    postDispatchBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    postDispatchBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    postDispatchBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    postDispatchBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    postDispatchBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    postDispatchBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    postDispatchBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    postDispatchBarrier.image = m_storageImage->getImage();
    postDispatchBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    postDispatchBarrier.subresourceRange.baseMipLevel = 0;
    postDispatchBarrier.subresourceRange.levelCount = 1;
    postDispatchBarrier.subresourceRange.baseArrayLayer = 0;
    postDispatchBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &postDispatchBarrier);
}

void RayTracingCompute::renderToScreen(VkCommandBuffer commandBuffer) {
    if (m_fullscreenPipeline == VK_NULL_HANDLE || m_fullscreenPipelineLayout == VK_NULL_HANDLE ||
        m_fullscreenDescriptorSet == VK_NULL_HANDLE) {
        return;
    }

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_fullscreenPipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_fullscreenPipelineLayout, 0, 1, &m_fullscreenDescriptorSet, 0, nullptr);
    vkCmdDraw(commandBuffer, 3, 1, 0, 0);
}

void RayTracingCompute::clearScene() {
    m_sceneData = {};
    m_sceneData.maxBounces = 2;
    m_sceneData.samplesPerPixel = 1;
    m_sceneData.sunDirection = glm::normalize(glm::vec3(-0.5f, -1.0f, -0.25f));
    m_sceneData.sunIntensity = 1.5f;
    m_sceneData.skyColorZenith = glm::vec3(0.45f, 0.65f, 0.95f);
    m_sceneData.skyColorHorizon = glm::vec3(0.95f, 0.95f, 1.0f);
}

void RayTracingCompute::addSphere(const glm::vec3& center, float radius, const glm::vec3& albedo,
                                  float metallic, float roughness, const glm::vec3& emission) {
    if (m_sceneData.numSpheres >= static_cast<int>(std::size(m_sceneData.spheres))) {
        return;
    }

    RTSphere& sphere = m_sceneData.spheres[m_sceneData.numSpheres++];
    sphere.center = center;
    sphere.radius = radius;
    sphere.albedo = albedo;
    sphere.metallic = metallic;
    sphere.emission = emission;
    sphere.roughness = roughness;
}

void RayTracingCompute::addPlane(const glm::vec3& normal, float distance, const glm::vec3& albedo, float metallic) {
    if (m_sceneData.numPlanes >= static_cast<int>(std::size(m_sceneData.planes))) {
        return;
    }

    RTPlane& plane = m_sceneData.planes[m_sceneData.numPlanes++];
    plane.normal = glm::normalize(normal);
    plane.distance = distance;
    plane.albedo = albedo;
    plane.metallic = metallic;
}

void RayTracingCompute::setupDefaultScene() {
    const int maxBounces = std::max(1, m_sceneData.maxBounces);
    const int samplesPerPixel = std::max(1, m_sceneData.samplesPerPixel);
    const glm::vec3 sunDirection = m_sceneData.sunDirection;
    const float sunIntensity = m_sceneData.sunIntensity;
    const glm::vec3 skyColorZenith = m_sceneData.skyColorZenith;
    const glm::vec3 skyColorHorizon = m_sceneData.skyColorHorizon;

    clearScene();

    m_sceneData.maxBounces = maxBounces;
    m_sceneData.samplesPerPixel = samplesPerPixel;
    m_sceneData.sunDirection = sunDirection;
    m_sceneData.sunIntensity = sunIntensity;
    m_sceneData.skyColorZenith = skyColorZenith;
    m_sceneData.skyColorHorizon = skyColorHorizon;

    addPlane(glm::vec3(0.0f, 1.0f, 0.0f), 1.0f, glm::vec3(0.75f), 0.0f);
    addSphere(glm::vec3(-1.2f, -0.15f, 0.0f), 0.85f, glm::vec3(0.9f, 0.2f, 0.15f), 0.0f, 0.75f);
    addSphere(glm::vec3(1.1f, 0.0f, -0.35f), 1.0f, glm::vec3(0.92f, 0.92f, 0.92f), 1.0f, 0.08f);
    addSphere(glm::vec3(0.0f, 4.5f, -1.0f), 0.75f, glm::vec3(1.0f), 0.0f, 0.0f, glm::vec3(5.0f, 4.7f, 4.2f));
}

void RayTracingCompute::createStorageImage() {
    m_storageImage = Image::createStorageImage(m_context, m_width, m_height, VK_FORMAT_R8G8B8A8_UNORM);
    m_storageImageView = m_storageImage ? m_storageImage->getImageView() : VK_NULL_HANDLE;

    if (m_sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_NEAREST;
        samplerInfo.minFilter = VK_FILTER_NEAREST;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.anisotropyEnable = VK_FALSE;
        samplerInfo.maxAnisotropy = 1.0f;
        samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        samplerInfo.unnormalizedCoordinates = VK_FALSE;
        samplerInfo.compareEnable = VK_FALSE;
        samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        samplerInfo.minLod = 0.0f;
        samplerInfo.maxLod = 0.0f;
        samplerInfo.mipLodBias = 0.0f;
        VK_CHECK(vkCreateSampler(m_context.getDevice(), &samplerInfo, nullptr, &m_sampler));
    }
}

void RayTracingCompute::createDescriptorSets() {
    std::array<VkDescriptorPoolSize, 3> poolSizes{};
    poolSizes[0] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    poolSizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2};
    poolSizes[2] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = 2;
    VK_CHECK(vkCreateDescriptorPool(m_context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

    std::array<VkDescriptorSetLayoutBinding, 3> computeBindings{};
    computeBindings[0].binding = 0;
    computeBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    computeBindings[0].descriptorCount = 1;
    computeBindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    computeBindings[1].binding = 1;
    computeBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    computeBindings[1].descriptorCount = 1;
    computeBindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    computeBindings[2].binding = 2;
    computeBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    computeBindings[2].descriptorCount = 1;
    computeBindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo computeLayoutInfo{};
    computeLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    computeLayoutInfo.bindingCount = static_cast<uint32_t>(computeBindings.size());
    computeLayoutInfo.pBindings = computeBindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(m_context.getDevice(), &computeLayoutInfo, nullptr, &m_computeDescriptorSetLayout));

    VkDescriptorSetAllocateInfo computeAllocInfo{};
    computeAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    computeAllocInfo.descriptorPool = m_descriptorPool;
    computeAllocInfo.descriptorSetCount = 1;
    computeAllocInfo.pSetLayouts = &m_computeDescriptorSetLayout;
    VK_CHECK(vkAllocateDescriptorSets(m_context.getDevice(), &computeAllocInfo, &m_computeDescriptorSet));

    VkDescriptorSetLayoutBinding fullscreenBinding{};
    fullscreenBinding.binding = 0;
    fullscreenBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    fullscreenBinding.descriptorCount = 1;
    fullscreenBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo fullscreenLayoutInfo{};
    fullscreenLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    fullscreenLayoutInfo.bindingCount = 1;
    fullscreenLayoutInfo.pBindings = &fullscreenBinding;
    VK_CHECK(vkCreateDescriptorSetLayout(m_context.getDevice(), &fullscreenLayoutInfo, nullptr, &m_fullscreenDescriptorSetLayout));

    VkDescriptorSetAllocateInfo fullscreenAllocInfo{};
    fullscreenAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    fullscreenAllocInfo.descriptorPool = m_descriptorPool;
    fullscreenAllocInfo.descriptorSetCount = 1;
    fullscreenAllocInfo.pSetLayouts = &m_fullscreenDescriptorSetLayout;
    VK_CHECK(vkAllocateDescriptorSets(m_context.getDevice(), &fullscreenAllocInfo, &m_fullscreenDescriptorSet));
}

void RayTracingCompute::createComputePipeline() {
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &m_computeDescriptorSetLayout;
    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &layoutInfo, nullptr, &m_computePipelineLayout));

    const std::vector<char> compShaderCode = Pipeline::readFile("shaders/raytracing/raytracing.comp.spv");
    VkShaderModule compShaderModule = createShaderModule(m_context.getDevice(), compShaderCode);

    VkPipelineShaderStageCreateInfo shaderStage{};
    shaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shaderStage.module = compShaderModule;
    shaderStage.pName = "main";

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = shaderStage;
    pipelineInfo.layout = m_computePipelineLayout;
    VK_CHECK(vkCreateComputePipelines(m_context.getDevice(), VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_computePipeline));

    vkDestroyShaderModule(m_context.getDevice(), compShaderModule, nullptr);
}

void RayTracingCompute::createFullscreenPipeline(VkRenderPass renderPass) {
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &m_fullscreenDescriptorSetLayout;
    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &layoutInfo, nullptr, &m_fullscreenPipelineLayout));

    PipelineConfigInfo configInfo{};
    Pipeline::defaultPipelineConfigInfo(configInfo);
    configInfo.multisampleInfo.rasterizationSamples = m_msaaSamples;
    configInfo.renderPass = renderPass;
    configInfo.pipelineLayout = m_fullscreenPipelineLayout;
    configInfo.bindingDescriptions.clear();
    configInfo.attributeDescriptions.clear();
    configInfo.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    configInfo.depthStencilInfo.depthTestEnable = VK_FALSE;
    configInfo.depthStencilInfo.depthWriteEnable = VK_FALSE;

    const std::vector<char> vertShaderCode = Pipeline::readFile("shaders/postprocess/fullscreen.vert.spv");
    const std::vector<char> fragShaderCode = Pipeline::readFile("shaders/postprocess/fullscreen.frag.spv");
    VkShaderModule vertShaderModule = createShaderModule(m_context.getDevice(), vertShaderCode);
    VkShaderModule fragShaderModule = createShaderModule(m_context.getDevice(), fragShaderCode);

    VkPipelineShaderStageCreateInfo shaderStages[2]{};
    shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shaderStages[0].module = vertShaderModule;
    shaderStages[0].pName = "main";

    shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shaderStages[1].module = fragShaderModule;
    shaderStages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
    vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineColorBlendStateCreateInfo colorBlendInfo = configInfo.colorBlendInfo;
    if (!configInfo.colorBlendAttachments.empty()) {
        colorBlendInfo.attachmentCount = static_cast<uint32_t>(configInfo.colorBlendAttachments.size());
        colorBlendInfo.pAttachments = configInfo.colorBlendAttachments.data();
    } else if (configInfo.colorBlendAttachment.colorWriteMask != 0) {
        colorBlendInfo.attachmentCount = 1;
        colorBlendInfo.pAttachments = &configInfo.colorBlendAttachment;
    } else {
        colorBlendInfo.attachmentCount = 0;
        colorBlendInfo.pAttachments = nullptr;
    }

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInputInfo;
    pipelineInfo.pInputAssemblyState = &configInfo.inputAssemblyInfo;
    pipelineInfo.pViewportState = &configInfo.viewportInfo;
    pipelineInfo.pRasterizationState = &configInfo.rasterizationInfo;
    pipelineInfo.pMultisampleState = &configInfo.multisampleInfo;
    pipelineInfo.pColorBlendState = &colorBlendInfo;
    pipelineInfo.pDepthStencilState = &configInfo.depthStencilInfo;
    pipelineInfo.pDynamicState = &configInfo.dynamicStateInfo;
    pipelineInfo.layout = configInfo.pipelineLayout;
    pipelineInfo.renderPass = configInfo.renderPass;
    pipelineInfo.subpass = configInfo.subpass;

    VK_CHECK(vkCreateGraphicsPipelines(m_context.getDevice(), VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_fullscreenPipeline));

    vkDestroyShaderModule(m_context.getDevice(), fragShaderModule, nullptr);
    vkDestroyShaderModule(m_context.getDevice(), vertShaderModule, nullptr);
}

void RayTracingCompute::updateDescriptorSets() {
    if (!m_storageImage || m_computeDescriptorSet == VK_NULL_HANDLE || m_fullscreenDescriptorSet == VK_NULL_HANDLE) {
        return;
    }

    VkDescriptorImageInfo storageImageInfo{};
    storageImageInfo.imageView = m_storageImage->getImageView();
    storageImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkDescriptorBufferInfo cameraBufferInfo{};
    cameraBufferInfo.buffer = m_cameraBuffer->getBuffer();
    cameraBufferInfo.offset = 0;
    cameraBufferInfo.range = sizeof(RTCameraUBO);

    VkDescriptorBufferInfo sceneBufferInfo{};
    sceneBufferInfo.buffer = m_sceneBuffer->getBuffer();
    sceneBufferInfo.offset = 0;
    sceneBufferInfo.range = sizeof(RTSceneUBO);

    std::array<VkWriteDescriptorSet, 3> computeWrites{};
    computeWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    computeWrites[0].dstSet = m_computeDescriptorSet;
    computeWrites[0].dstBinding = 0;
    computeWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    computeWrites[0].descriptorCount = 1;
    computeWrites[0].pImageInfo = &storageImageInfo;

    computeWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    computeWrites[1].dstSet = m_computeDescriptorSet;
    computeWrites[1].dstBinding = 1;
    computeWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    computeWrites[1].descriptorCount = 1;
    computeWrites[1].pBufferInfo = &cameraBufferInfo;

    computeWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    computeWrites[2].dstSet = m_computeDescriptorSet;
    computeWrites[2].dstBinding = 2;
    computeWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    computeWrites[2].descriptorCount = 1;
    computeWrites[2].pBufferInfo = &sceneBufferInfo;

    VkDescriptorImageInfo fullscreenImageInfo{};
    fullscreenImageInfo.sampler = m_sampler;
    fullscreenImageInfo.imageView = m_storageImage->getImageView();
    fullscreenImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkWriteDescriptorSet fullscreenWrite{};
    fullscreenWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    fullscreenWrite.dstSet = m_fullscreenDescriptorSet;
    fullscreenWrite.dstBinding = 0;
    fullscreenWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    fullscreenWrite.descriptorCount = 1;
    fullscreenWrite.pImageInfo = &fullscreenImageInfo;

    vkUpdateDescriptorSets(m_context.getDevice(), static_cast<uint32_t>(computeWrites.size()), computeWrites.data(), 0, nullptr);
    vkUpdateDescriptorSets(m_context.getDevice(), 1, &fullscreenWrite, 0, nullptr);
}

} // namespace vkgltf
