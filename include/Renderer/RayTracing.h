#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"
#include "Core/Buffer.h"
#include "Core/Image.h"
#include "Core/Descriptors.h"
#include "Renderer/Model.h"
#include "Renderer/Camera.h"

namespace vkgltf {

class Pipeline;

struct AccelerationStructure {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    std::unique_ptr<Buffer> buffer;
    VkDeviceAddress deviceAddress = 0;
};

struct RayTracingSceneInstanceGpu {
    alignas(8) VkDeviceAddress vertexAddress = 0;
    alignas(8) VkDeviceAddress indexAddress = 0;
    alignas(16) glm::vec4 baseColorRoughness{1.0f};
    alignas(16) glm::vec4 emissionMetallic{0.0f};
    alignas(16) glm::vec4 glassParams{0.0f};
    alignas(16) glm::vec4 attenuationColorDistance{1.0f};
};

struct RayTracingPushConstants {
    glm::mat4 viewInverse;
    glm::mat4 projInverse;
    glm::vec4 lightPosition;
    glm::vec4 lightColor;
    uint32_t frameCount;
    uint32_t maxBounces;
    uint32_t samplesPerPixel;
    uint32_t padding;
};

class RayTracingRenderer {
public:
    RayTracingRenderer(VulkanContext& context, uint32_t width, uint32_t height, VkRenderPass renderPass,
                       VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT);
    ~RayTracingRenderer();

    RayTracingRenderer(const RayTracingRenderer&) = delete;
    RayTracingRenderer& operator=(const RayTracingRenderer&) = delete;

    void buildAccelerationStructures(const std::vector<Model*>& models);
    void render(VkCommandBuffer commandBuffer, const Camera& camera, uint32_t imageIndex);
    void renderToScreen(VkCommandBuffer commandBuffer);
    void resize(uint32_t width, uint32_t height, VkRenderPass renderPass,
                VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT);

    VkImageView getOutputImageView() const { return m_storageImage->getImageView(); }
    VkImage getOutputImage() const { return m_storageImage->getImage(); }

    void setMaxBounces(uint32_t bounces) { m_maxBounces = bounces; }
    void setSamplesPerPixel(uint32_t samples) { m_samplesPerPixel = std::max(1u, samples); }
    void setLightPosition(const glm::vec3& pos) { m_lightPosition = glm::vec4(pos, 1.0f); }
    void setLightColor(const glm::vec3& color) { m_lightColor = glm::vec4(color, 1.0f); }

    bool isSupported() const { return m_context.isRayTracingSupported(); }

private:
    void createStorageImage();
    void createDescriptorSets();
    void createRayTracingPipeline();
    void createShaderBindingTable();
    void createFullscreenPipeline(VkRenderPass renderPass);
    void updateDescriptorSets();
    void updateFullscreenDescriptorSet();

    AccelerationStructure createBottomLevelAS(const Mesh& mesh, const glm::mat4& transform);
    void createTopLevelAS(const std::vector<VkAccelerationStructureInstanceKHR>& instances);
    
    VkDeviceAddress getBufferDeviceAddress(VkBuffer buffer);
    uint32_t alignedSize(uint32_t value, uint32_t alignment);

    VulkanContext& m_context;
    uint32_t m_width;
    uint32_t m_height;
    VkSampleCountFlagBits m_msaaSamples = VK_SAMPLE_COUNT_1_BIT;
    VkRenderPass m_fullscreenRenderPass = VK_NULL_HANDLE;

    std::unique_ptr<Image> m_storageImage;
    std::shared_ptr<Sampler> m_outputSamplerResource;

    std::vector<AccelerationStructure> m_bottomLevelAS;
    AccelerationStructure m_topLevelAS;
    std::unique_ptr<Buffer> m_sceneInstanceBuffer;
    uint32_t m_sceneInstanceCount = 0;

    std::unique_ptr<DescriptorPool> m_descriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_descriptorSetLayout;
    VkDescriptorSet m_descriptorSet = VK_NULL_HANDLE;

    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_pipeline = VK_NULL_HANDLE;

    std::unique_ptr<Buffer> m_raygenShaderBindingTable;
    std::unique_ptr<Buffer> m_missShaderBindingTable;
    std::unique_ptr<Buffer> m_hitShaderBindingTable;

    VkStridedDeviceAddressRegionKHR m_raygenRegion{};
    VkStridedDeviceAddressRegionKHR m_missRegion{};
    VkStridedDeviceAddressRegionKHR m_hitRegion{};
    VkStridedDeviceAddressRegionKHR m_callableRegion{};

    std::unique_ptr<DescriptorPool> m_fullscreenDescriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_fullscreenDescriptorSetLayout;
    VkDescriptorSet m_fullscreenDescriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout m_fullscreenPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_fullscreenPipeline;

    uint32_t m_frameCount = 0;
    uint32_t m_maxBounces = 2;
    uint32_t m_samplesPerPixel = 1;
    glm::vec4 m_lightPosition{0.0f, 5.0f, 5.0f, 1.0f};
    glm::vec4 m_lightColor{1.0f, 1.0f, 1.0f, 1.0f};
    glm::mat4 m_lastViewInverse{1.0f};
    glm::mat4 m_lastProjInverse{1.0f};
    bool m_hasLastCamera = false;

    // Function pointers for ray tracing extensions
    PFN_vkGetAccelerationStructureBuildSizesKHR vkGetAccelerationStructureBuildSizesKHR = nullptr;
    PFN_vkCreateAccelerationStructureKHR vkCreateAccelerationStructureKHR = nullptr;
    PFN_vkDestroyAccelerationStructureKHR vkDestroyAccelerationStructureKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR vkCmdBuildAccelerationStructuresKHR = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR vkGetAccelerationStructureDeviceAddressKHR = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR vkCreateRayTracingPipelinesKHR = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR vkGetRayTracingShaderGroupHandlesKHR = nullptr;
    PFN_vkCmdTraceRaysKHR vkCmdTraceRaysKHR = nullptr;
};

} // namespace vkgltf
