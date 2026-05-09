#include "Renderer/RayTracing.h"
#include "Core/Pipeline.h"

namespace vkgltf {

RayTracingRenderer::RayTracingRenderer(VulkanContext& context, uint32_t width, uint32_t height, VkRenderPass renderPass,
                                       VkSampleCountFlagBits msaaSamples)
    : m_context(context), m_width(width), m_height(height), m_msaaSamples(msaaSamples), m_fullscreenRenderPass(renderPass) {
    
    if (!m_context.isRayTracingSupported()) {
        std::cout << "Ray tracing is not supported on this device." << std::endl;
        return;
    }

    // Load extension functions
    vkGetAccelerationStructureBuildSizesKHR = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        vkGetDeviceProcAddr(m_context.getDevice(), "vkGetAccelerationStructureBuildSizesKHR"));
    vkCreateAccelerationStructureKHR = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
        vkGetDeviceProcAddr(m_context.getDevice(), "vkCreateAccelerationStructureKHR"));
    vkDestroyAccelerationStructureKHR = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
        vkGetDeviceProcAddr(m_context.getDevice(), "vkDestroyAccelerationStructureKHR"));
    vkCmdBuildAccelerationStructuresKHR = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
        vkGetDeviceProcAddr(m_context.getDevice(), "vkCmdBuildAccelerationStructuresKHR"));
    vkGetAccelerationStructureDeviceAddressKHR = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
        vkGetDeviceProcAddr(m_context.getDevice(), "vkGetAccelerationStructureDeviceAddressKHR"));
    vkCreateRayTracingPipelinesKHR = reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(
        vkGetDeviceProcAddr(m_context.getDevice(), "vkCreateRayTracingPipelinesKHR"));
    vkGetRayTracingShaderGroupHandlesKHR = reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(
        vkGetDeviceProcAddr(m_context.getDevice(), "vkGetRayTracingShaderGroupHandlesKHR"));
    vkCmdTraceRaysKHR = reinterpret_cast<PFN_vkCmdTraceRaysKHR>(
        vkGetDeviceProcAddr(m_context.getDevice(), "vkCmdTraceRaysKHR"));

    createStorageImage();
    createDescriptorSets();
    createRayTracingPipeline();
    createShaderBindingTable();
    createFullscreenPipeline(renderPass);
    updateDescriptorSets();
    updateFullscreenDescriptorSet();
}

RayTracingRenderer::~RayTracingRenderer() {
    if (!m_context.isRayTracingSupported()) return;

    if (m_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(m_context.getDevice(), m_pipeline, nullptr);
    }
    if (m_pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_pipelineLayout, nullptr);
    }
    if (m_fullscreenPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_fullscreenPipelineLayout, nullptr);
    }

    for (auto& blas : m_bottomLevelAS) {
        if (blas.handle != VK_NULL_HANDLE) {
            vkDestroyAccelerationStructureKHR(m_context.getDevice(), blas.handle, nullptr);
        }
    }

    if (m_topLevelAS.handle != VK_NULL_HANDLE) {
        vkDestroyAccelerationStructureKHR(m_context.getDevice(), m_topLevelAS.handle, nullptr);
    }
}

void RayTracingRenderer::createStorageImage() {
    m_storageImage = Image::createStorageImage(m_context, m_width, m_height, VK_FORMAT_R32G32B32A32_SFLOAT);
    if (!m_outputSamplerResource) {
        m_outputSamplerResource = std::make_shared<Sampler>(
            m_context,
            VK_FILTER_NEAREST,
            VK_FILTER_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            1.0f,
            1u);
    }
}

void RayTracingRenderer::createDescriptorSets() {
    m_descriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(2)
        .addPoolSize(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1)
        .build();

    m_descriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR)
        .addBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR)
        .build();

    m_descriptorPool->allocateDescriptor(m_descriptorSetLayout->getDescriptorSetLayout(), m_descriptorSet);

    m_fullscreenDescriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(1)
        .addPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1)
        .build();

    m_fullscreenDescriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();

    m_fullscreenDescriptorPool->allocateDescriptor(m_fullscreenDescriptorSetLayout->getDescriptorSetLayout(), m_fullscreenDescriptorSet);
}

void RayTracingRenderer::createRayTracingPipeline() {
    VkPushConstantRange pushConstant{};
    pushConstant.stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR;
    pushConstant.offset = 0;
    pushConstant.size = sizeof(RayTracingPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    VkDescriptorSetLayout setLayout = m_descriptorSetLayout->getDescriptorSetLayout();
    layoutInfo.pSetLayouts = &setLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushConstant;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &layoutInfo, nullptr, &m_pipelineLayout));

    auto raygenCode = Pipeline::readFile("shaders/raytracing/raytrace.rgen.spv");
    auto missCode = Pipeline::readFile("shaders/raytracing/raytrace.rmiss.spv");
    auto chitCode = Pipeline::readFile("shaders/raytracing/raytrace.rchit.spv");

    auto createShaderModule = [&](const std::vector<char>& code) -> VkShaderModule {
        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = code.size();
        createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

        VkShaderModule module;
        VK_CHECK(vkCreateShaderModule(m_context.getDevice(), &createInfo, nullptr, &module));
        return module;
    };

    VkShaderModule raygenModule = createShaderModule(raygenCode);
    VkShaderModule missModule = createShaderModule(missCode);
    VkShaderModule chitModule = createShaderModule(chitCode);

    std::vector<VkPipelineShaderStageCreateInfo> shaderStages(3);

    shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[0].stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    shaderStages[0].module = raygenModule;
    shaderStages[0].pName = "main";

    shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[1].stage = VK_SHADER_STAGE_MISS_BIT_KHR;
    shaderStages[1].module = missModule;
    shaderStages[1].pName = "main";

    shaderStages[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[2].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
    shaderStages[2].module = chitModule;
    shaderStages[2].pName = "main";

    std::vector<VkRayTracingShaderGroupCreateInfoKHR> shaderGroups(3);

    shaderGroups[0].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
    shaderGroups[0].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    shaderGroups[0].generalShader = 0;
    shaderGroups[0].closestHitShader = VK_SHADER_UNUSED_KHR;
    shaderGroups[0].anyHitShader = VK_SHADER_UNUSED_KHR;
    shaderGroups[0].intersectionShader = VK_SHADER_UNUSED_KHR;

    shaderGroups[1].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
    shaderGroups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    shaderGroups[1].generalShader = 1;
    shaderGroups[1].closestHitShader = VK_SHADER_UNUSED_KHR;
    shaderGroups[1].anyHitShader = VK_SHADER_UNUSED_KHR;
    shaderGroups[1].intersectionShader = VK_SHADER_UNUSED_KHR;

    shaderGroups[2].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
    shaderGroups[2].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
    shaderGroups[2].generalShader = VK_SHADER_UNUSED_KHR;
    shaderGroups[2].closestHitShader = 2;
    shaderGroups[2].anyHitShader = VK_SHADER_UNUSED_KHR;
    shaderGroups[2].intersectionShader = VK_SHADER_UNUSED_KHR;

    VkRayTracingPipelineCreateInfoKHR pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
    pipelineInfo.stageCount = static_cast<uint32_t>(shaderStages.size());
    pipelineInfo.pStages = shaderStages.data();
    pipelineInfo.groupCount = static_cast<uint32_t>(shaderGroups.size());
    pipelineInfo.pGroups = shaderGroups.data();
    pipelineInfo.maxPipelineRayRecursionDepth = 2;
    pipelineInfo.layout = m_pipelineLayout;

    VK_CHECK(vkCreateRayTracingPipelinesKHR(m_context.getDevice(), VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_pipeline));

    vkDestroyShaderModule(m_context.getDevice(), raygenModule, nullptr);
    vkDestroyShaderModule(m_context.getDevice(), missModule, nullptr);
    vkDestroyShaderModule(m_context.getDevice(), chitModule, nullptr);
}

void RayTracingRenderer::createShaderBindingTable() {
    const auto& rtProperties = m_context.getRayTracingProperties();
    const uint32_t handleSize = rtProperties.shaderGroupHandleSize;
    const uint32_t handleAlignment = rtProperties.shaderGroupHandleAlignment;
    const uint32_t handleSizeAligned = alignedSize(handleSize, handleAlignment);

    const uint32_t groupCount = 3;
    const uint32_t sbtSize = groupCount * handleSizeAligned;

    std::vector<uint8_t> shaderHandleStorage(sbtSize);
    VK_CHECK(vkGetRayTracingShaderGroupHandlesKHR(m_context.getDevice(), m_pipeline, 0, groupCount, sbtSize, shaderHandleStorage.data()));

    VkBufferUsageFlags sbtUsage = VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkMemoryPropertyFlags sbtMemProps = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    m_raygenShaderBindingTable = std::make_unique<Buffer>(m_context, handleSizeAligned, sbtUsage, sbtMemProps);
    m_missShaderBindingTable = std::make_unique<Buffer>(m_context, handleSizeAligned, sbtUsage, sbtMemProps);
    m_hitShaderBindingTable = std::make_unique<Buffer>(m_context, handleSizeAligned, sbtUsage, sbtMemProps);

    m_raygenShaderBindingTable->map();
    m_raygenShaderBindingTable->copyTo(shaderHandleStorage.data(), handleSizeAligned);
    m_raygenShaderBindingTable->unmap();

    m_missShaderBindingTable->map();
    m_missShaderBindingTable->copyTo(shaderHandleStorage.data() + handleSizeAligned, handleSizeAligned);
    m_missShaderBindingTable->unmap();

    m_hitShaderBindingTable->map();
    m_hitShaderBindingTable->copyTo(shaderHandleStorage.data() + handleSizeAligned * 2, handleSizeAligned);
    m_hitShaderBindingTable->unmap();

    m_raygenRegion.deviceAddress = m_raygenShaderBindingTable->getDeviceAddress();
    m_raygenRegion.stride = handleSizeAligned;
    m_raygenRegion.size = handleSizeAligned;

    m_missRegion.deviceAddress = m_missShaderBindingTable->getDeviceAddress();
    m_missRegion.stride = handleSizeAligned;
    m_missRegion.size = handleSizeAligned;

    m_hitRegion.deviceAddress = m_hitShaderBindingTable->getDeviceAddress();
    m_hitRegion.stride = handleSizeAligned;
    m_hitRegion.size = handleSizeAligned;

    m_callableRegion = {};
}

void RayTracingRenderer::createFullscreenPipeline(VkRenderPass renderPass) {
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    VkDescriptorSetLayout setLayout = m_fullscreenDescriptorSetLayout->getDescriptorSetLayout();
    layoutInfo.pSetLayouts = &setLayout;

    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &layoutInfo, nullptr, &m_fullscreenPipelineLayout));

    PipelineConfigInfo cfg{};
    Pipeline::defaultPipelineConfigInfo(cfg);
    cfg.multisampleInfo.rasterizationSamples = m_msaaSamples;
    cfg.renderPass = renderPass;
    cfg.pipelineLayout = m_fullscreenPipelineLayout;
    cfg.bindingDescriptions.clear();
    cfg.attributeDescriptions.clear();
    cfg.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    cfg.depthStencilInfo.depthTestEnable = VK_FALSE;
    cfg.depthStencilInfo.depthWriteEnable = VK_FALSE;

    m_fullscreenPipeline = std::make_unique<Pipeline>(
        m_context,
        "shaders/postprocess/fullscreen.vert.spv",
        "shaders/postprocess/fullscreen.frag.spv",
        cfg);
}

void RayTracingRenderer::updateDescriptorSets() {
    if (m_descriptorSet == VK_NULL_HANDLE || m_topLevelAS.handle == VK_NULL_HANDLE || !m_storageImage || !m_sceneInstanceBuffer) {
        return;
    }

    VkWriteDescriptorSetAccelerationStructureKHR asWrite{};
    asWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    asWrite.accelerationStructureCount = 1;
    asWrite.pAccelerationStructures = &m_topLevelAS.handle;

    VkDescriptorImageInfo imageInfo{};
    imageInfo.imageView = m_storageImage->getImageView();
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkDescriptorBufferInfo sceneInstanceInfo{};
    sceneInstanceInfo.buffer = m_sceneInstanceBuffer->getBuffer();
    sceneInstanceInfo.offset = 0;
    sceneInstanceInfo.range = VK_WHOLE_SIZE;

    std::array<VkWriteDescriptorSet, 3> writes{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = m_descriptorSet;
    writes[0].dstBinding = 0;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    writes[0].descriptorCount = 1;
    writes[0].pNext = &asWrite;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = m_descriptorSet;
    writes[1].dstBinding = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].descriptorCount = 1;
    writes[1].pImageInfo = &imageInfo;

    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = m_descriptorSet;
    writes[2].dstBinding = 2;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].descriptorCount = 1;
    writes[2].pBufferInfo = &sceneInstanceInfo;

    vkUpdateDescriptorSets(m_context.getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void RayTracingRenderer::updateFullscreenDescriptorSet() {
    if (m_fullscreenDescriptorSet == VK_NULL_HANDLE || !m_storageImage || !m_outputSamplerResource) {
        return;
    }

    VkDescriptorImageInfo imageInfo{};
    imageInfo.sampler = m_outputSamplerResource->getSampler();
    imageInfo.imageView = m_storageImage->getImageView();
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = m_fullscreenDescriptorSet;
    write.dstBinding = 0;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.descriptorCount = 1;
    write.pImageInfo = &imageInfo;

    vkUpdateDescriptorSets(m_context.getDevice(), 1, &write, 0, nullptr);
}

VkDeviceAddress RayTracingRenderer::getBufferDeviceAddress(VkBuffer buffer) {
    VkBufferDeviceAddressInfo addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    addressInfo.buffer = buffer;
    return vkGetBufferDeviceAddress(m_context.getDevice(), &addressInfo);
}

uint32_t RayTracingRenderer::alignedSize(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

AccelerationStructure RayTracingRenderer::createBottomLevelAS(const Mesh& mesh, const glm::mat4& transform) {
    (void)transform;
    AccelerationStructure blas{};

    VkDeviceAddress vertexAddress = mesh.getVertexBuffer()->getDeviceAddress();
    VkDeviceAddress indexAddress = mesh.getIndexBuffer()->getDeviceAddress();

    VkAccelerationStructureGeometryTrianglesDataKHR triangles{};
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexData.deviceAddress = vertexAddress;
    triangles.vertexStride = sizeof(Vertex);
    triangles.maxVertex = mesh.getVertexCount();
    triangles.indexType = VK_INDEX_TYPE_UINT32;
    triangles.indexData.deviceAddress = indexAddress;

    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geometry.geometry.triangles = triangles;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geometry;

    uint32_t primitiveCount = mesh.getIndexCount() / 3;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(m_context.getDevice(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                             &buildInfo, &primitiveCount, &sizeInfo);

    blas.buffer = std::make_unique<Buffer>(m_context, sizeInfo.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = blas.buffer->getBuffer();
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

    VK_CHECK(vkCreateAccelerationStructureKHR(m_context.getDevice(), &createInfo, nullptr, &blas.handle));

    auto scratchBuffer = std::make_unique<Buffer>(m_context, sizeInfo.buildScratchSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    buildInfo.dstAccelerationStructure = blas.handle;
    buildInfo.scratchData.deviceAddress = scratchBuffer->getDeviceAddress();

    VkAccelerationStructureBuildRangeInfoKHR buildRange{};
    buildRange.primitiveCount = primitiveCount;
    buildRange.primitiveOffset = 0;
    buildRange.firstVertex = 0;
    buildRange.transformOffset = 0;

    const VkAccelerationStructureBuildRangeInfoKHR* pBuildRange = &buildRange;

    VkCommandBuffer cmd = m_context.beginSingleTimeCommands();
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pBuildRange);
    m_context.endSingleTimeCommands(cmd);

    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addressInfo.accelerationStructure = blas.handle;
    blas.deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(m_context.getDevice(), &addressInfo);

    return blas;
}

void RayTracingRenderer::createTopLevelAS(const std::vector<VkAccelerationStructureInstanceKHR>& instances) {
    auto instanceBuffer = Buffer::createStorageBuffer(m_context, 
        sizeof(VkAccelerationStructureInstanceKHR) * instances.size(),
        instances.data(),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);

    VkAccelerationStructureGeometryInstancesDataKHR instancesData{};
    instancesData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    instancesData.data.deviceAddress = instanceBuffer->getDeviceAddress();

    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances = instancesData;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geometry;

    uint32_t instanceCount = static_cast<uint32_t>(instances.size());

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(m_context.getDevice(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                             &buildInfo, &instanceCount, &sizeInfo);

    m_topLevelAS.buffer = std::make_unique<Buffer>(m_context, sizeInfo.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = m_topLevelAS.buffer->getBuffer();
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

    VK_CHECK(vkCreateAccelerationStructureKHR(m_context.getDevice(), &createInfo, nullptr, &m_topLevelAS.handle));

    auto scratchBuffer = std::make_unique<Buffer>(m_context, sizeInfo.buildScratchSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    buildInfo.dstAccelerationStructure = m_topLevelAS.handle;
    buildInfo.scratchData.deviceAddress = scratchBuffer->getDeviceAddress();

    VkAccelerationStructureBuildRangeInfoKHR buildRange{};
    buildRange.primitiveCount = instanceCount;

    const VkAccelerationStructureBuildRangeInfoKHR* pBuildRange = &buildRange;

    VkCommandBuffer cmd = m_context.beginSingleTimeCommands();
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pBuildRange);
    m_context.endSingleTimeCommands(cmd);
}

void RayTracingRenderer::buildAccelerationStructures(const std::vector<Model*>& models) {
    if (!m_context.isRayTracingSupported()) return;

    for (auto& blas : m_bottomLevelAS) {
        if (blas.handle != VK_NULL_HANDLE) {
            vkDestroyAccelerationStructureKHR(m_context.getDevice(), blas.handle, nullptr);
        }
    }
    m_bottomLevelAS.clear();

    if (m_topLevelAS.handle != VK_NULL_HANDLE) {
        vkDestroyAccelerationStructureKHR(m_context.getDevice(), m_topLevelAS.handle, nullptr);
        m_topLevelAS.handle = VK_NULL_HANDLE;
    }
    m_sceneInstanceBuffer.reset();
    m_sceneInstanceCount = 0;

    std::vector<VkAccelerationStructureInstanceKHR> instances;
    std::vector<RayTracingSceneInstanceGpu> sceneInstances;

    for (const auto* model : models) {
        if (!model) continue;

        for (size_t i = 0; i < model->getMeshes().size(); i++) {
            const auto& mesh = model->getMeshes()[i];
            if (!mesh || mesh->getPrimitives().empty()) {
                continue;
            }

            glm::mat4 transform = model->getTransform();
            const auto& materials = model->getMaterials();

            int32_t materialIndex = 0;
            if (!mesh->getPrimitives().empty()) {
                materialIndex = mesh->getPrimitives()[0].materialIndex;
            }

            const PBRMaterial* material = nullptr;
            if (materialIndex >= 0 && static_cast<size_t>(materialIndex) < materials.size()) {
                material = &materials[static_cast<size_t>(materialIndex)];
            }

            AccelerationStructure blas = createBottomLevelAS(*mesh, transform);
            m_bottomLevelAS.push_back(std::move(blas));

            RayTracingSceneInstanceGpu sceneInstance{};
            sceneInstance.vertexAddress = mesh->getVertexBuffer()->getDeviceAddress();
            sceneInstance.indexAddress = mesh->getIndexBuffer()->getDeviceAddress();
            if (material) {
                sceneInstance.baseColorRoughness = glm::vec4(glm::vec3(material->baseColorFactor), material->roughnessFactor);
                sceneInstance.emissionMetallic = glm::vec4(material->emissiveFactor, material->metallicFactor);
                if (material->materialModel == MaterialModel::Glass) {
                    sceneInstance.glassParams = glm::vec4(
                        material->ior,
                        material->transmissionFactor,
                        material->thickness,
                        material->refractionStrength);
                    sceneInstance.attenuationColorDistance = glm::vec4(
                        material->attenuationColor,
                        material->attenuationDistance);
                }
            }
            sceneInstances.push_back(sceneInstance);

            VkAccelerationStructureInstanceKHR instance{};
            glm::mat4 transposed = glm::transpose(transform);
            memcpy(&instance.transform, &transposed, sizeof(VkTransformMatrixKHR));
            instance.instanceCustomIndex = static_cast<uint32_t>(sceneInstances.size() - 1);
            instance.mask = 0xFF;
            instance.instanceShaderBindingTableRecordOffset = 0;
            instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            instance.accelerationStructureReference = m_bottomLevelAS.back().deviceAddress;

            instances.push_back(instance);
        }
    }

    if (!sceneInstances.empty()) {
        m_sceneInstanceBuffer = Buffer::createStorageBuffer(
            m_context,
            sizeof(RayTracingSceneInstanceGpu) * sceneInstances.size(),
            sceneInstances.data());
        m_sceneInstanceCount = static_cast<uint32_t>(sceneInstances.size());
    }

    if (!instances.empty()) {
        createTopLevelAS(instances);
        updateDescriptorSets();
    }

    m_frameCount = 0;
    m_hasLastCamera = false;
}

void RayTracingRenderer::render(VkCommandBuffer commandBuffer, const Camera& camera, uint32_t imageIndex) {
    (void)imageIndex;
    if (!m_context.isRayTracingSupported() || m_topLevelAS.handle == VK_NULL_HANDLE) return;

    VkImageMemoryBarrier preTraceBarrier{};
    preTraceBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    preTraceBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    preTraceBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    preTraceBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    preTraceBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    preTraceBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    preTraceBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    preTraceBarrier.image = m_storageImage->getImage();
    preTraceBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    preTraceBarrier.subresourceRange.baseMipLevel = 0;
    preTraceBarrier.subresourceRange.levelCount = 1;
    preTraceBarrier.subresourceRange.baseArrayLayer = 0;
    preTraceBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &preTraceBarrier);

    const glm::mat4 viewInverse = camera.getInverseView();
    const glm::mat4 projInverse = glm::inverse(camera.getProjection());
    if (!m_hasLastCamera || std::memcmp(&viewInverse, &m_lastViewInverse, sizeof(glm::mat4)) != 0 ||
        std::memcmp(&projInverse, &m_lastProjInverse, sizeof(glm::mat4)) != 0) {
        m_frameCount = 0;
        m_lastViewInverse = viewInverse;
        m_lastProjInverse = projInverse;
        m_hasLastCamera = true;
    }

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pipelineLayout, 0, 1, &m_descriptorSet, 0, nullptr);

    RayTracingPushConstants pushConstants{};
    pushConstants.viewInverse = viewInverse;
    pushConstants.projInverse = projInverse;
    pushConstants.lightPosition = m_lightPosition;
    pushConstants.lightColor = m_lightColor;
    pushConstants.frameCount = m_frameCount++;
    pushConstants.maxBounces = m_maxBounces;
    pushConstants.samplesPerPixel = m_samplesPerPixel;

    vkCmdPushConstants(commandBuffer, m_pipelineLayout, 
        VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR,
        0, sizeof(RayTracingPushConstants), &pushConstants);

    vkCmdTraceRaysKHR(commandBuffer, &m_raygenRegion, &m_missRegion, &m_hitRegion, &m_callableRegion, m_width, m_height, 1);

    VkImageMemoryBarrier postTraceBarrier{};
    postTraceBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    postTraceBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    postTraceBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    postTraceBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    postTraceBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    postTraceBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    postTraceBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    postTraceBarrier.image = m_storageImage->getImage();
    postTraceBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    postTraceBarrier.subresourceRange.baseMipLevel = 0;
    postTraceBarrier.subresourceRange.levelCount = 1;
    postTraceBarrier.subresourceRange.baseArrayLayer = 0;
    postTraceBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &postTraceBarrier);
}

void RayTracingRenderer::renderToScreen(VkCommandBuffer commandBuffer) {
    if (!m_fullscreenPipeline || m_fullscreenPipelineLayout == VK_NULL_HANDLE || m_fullscreenDescriptorSet == VK_NULL_HANDLE) {
        return;
    }

    m_fullscreenPipeline->bind(commandBuffer);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_fullscreenPipelineLayout, 0, 1, &m_fullscreenDescriptorSet, 0, nullptr);
    vkCmdDraw(commandBuffer, 3, 1, 0, 0);
}

void RayTracingRenderer::resize(uint32_t width, uint32_t height, VkRenderPass renderPass, VkSampleCountFlagBits msaaSamples) {
    const bool sizeChanged = (width != m_width) || (height != m_height);
    const bool passChanged = (renderPass != m_fullscreenRenderPass);
    const bool msaaChanged = (msaaSamples != m_msaaSamples);

    if (!sizeChanged && !passChanged && !msaaChanged) return;

    vkDeviceWaitIdle(m_context.getDevice());

    if (sizeChanged) {
        m_width = width;
        m_height = height;
        m_storageImage.reset();
        createStorageImage();
        updateDescriptorSets();
        updateFullscreenDescriptorSet();
    }

    if (passChanged || msaaChanged) {
        m_fullscreenRenderPass = renderPass;
        m_msaaSamples = msaaSamples;
        m_fullscreenPipeline.reset();
        if (m_fullscreenPipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(m_context.getDevice(), m_fullscreenPipelineLayout, nullptr);
            m_fullscreenPipelineLayout = VK_NULL_HANDLE;
        }
        createFullscreenPipeline(renderPass);
    }

    m_frameCount = 0;
    m_hasLastCamera = false;
}

} // namespace vkgltf
