#pragma once

#include "Core/Common.h"
#include "Core/Buffer.h"
#include "Core/Descriptors.h"
#include "Core/Image.h"
#include "Core/Pipeline.h"
#include "Core/VulkanContext.h"
#include "Renderer/Camera.h"

namespace vkgltf {

class MarchingCubesFluidRenderer {
public:
    MarchingCubesFluidRenderer(VulkanContext& context, VkRenderPass renderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples);
    ~MarchingCubesFluidRenderer();

    MarchingCubesFluidRenderer(const MarchingCubesFluidRenderer&) = delete;
    MarchingCubesFluidRenderer& operator=(const MarchingCubesFluidRenderer&) = delete;

    void setGridResolution(uint32_t gridRes);
    uint32_t getGridResolution() const { return m_gridRes; }
    uint32_t getWeightScale() const { return m_weightScale; }
    uint32_t readMaxDensity(uint32_t frameIndex);

    VkBuffer getDensityBuffer() const;

    void recreatePipeline(VkRenderPass renderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples);
    void setSceneColor(VkImageView sceneColorView, VkSampler sceneColorSampler, VkImageLayout sceneColorLayout);
    void setSceneDepth(VkImageView sceneDepthView, VkSampler sceneDepthSampler, VkImageLayout sceneDepthLayout);
    void resetSceneResources();
    void setEnvironmentCubemap(std::shared_ptr<Image> envMap);
    void setPanoramaTexture(std::shared_ptr<Image> panorama);

    void recordDensity(
        VkCommandBuffer commandBuffer,
        uint32_t frameIndex,
        VkBuffer particleBuffer,
        uint32_t particleCount,
        uint32_t particleStrideBytes,
        const glm::vec3& boundsMin,
        const glm::vec3& boundsMax,
        float particleRadius);

    void renderSoftRaytrace(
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
        uint32_t quality);

private:
    void createDescriptorPool();
    void createDescriptorSetLayout();
    void createPipelineLayout();
    void createPipeline();
    void createOrResizeDensityBuffer();
    void updateDescriptorSet(uint32_t frameIndex, VkDescriptorSet set, VkBuffer particleBuffer);

    void createMaxDescriptorPool();
    void createMaxDescriptorSetLayout();
    void createMaxPipelineLayout();
    void createMaxPipeline();
    void createOrResizeMaxBuffers(bool forceDescriptorUpdate = false);
    void updateMaxDescriptorSets();

    void createBlurDescriptorPool();
    void createBlurDescriptorSetLayout();
    void createBlurPipelineLayout();
    void createBlurPipeline();
    void updateBlurDescriptorSets();

    void createSoftDescriptorPool();
    void createSoftDescriptorSetLayout();
    void createSoftPipelineLayout();
    void createSoftPipeline(VkRenderPass renderPass);
    void createSoftUniformBuffers();
    void createSoftDescriptorSets();
    void updateSoftDescriptorSets();

    VulkanContext& m_context;

    VkRenderPass m_renderPass = VK_NULL_HANDLE;
    VkExtent2D m_extent{};
    VkSampleCountFlagBits m_msaaSamples = VK_SAMPLE_COUNT_1_BIT;

    uint32_t m_gridRes = 64;
    uint32_t m_weightScale = 65536;

    std::unique_ptr<Buffer> m_densityBuffer;
    std::unique_ptr<Buffer> m_densityBlurBuffer;

    std::unique_ptr<DescriptorPool> m_maxDescriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_maxDescriptorSetLayout;
    VkPipelineLayout m_maxPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<ComputePipeline> m_pipelineMax;
    std::vector<VkDescriptorSet> m_maxDescriptorSets;
    std::vector<std::unique_ptr<Buffer>> m_maxDensityBuffers;

    std::unique_ptr<DescriptorPool> m_blurDescriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_blurDescriptorSetLayout;
    VkPipelineLayout m_blurPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<ComputePipeline> m_pipelineBlur;
    std::vector<VkDescriptorSet> m_blurDescriptorSetsAB;
    std::vector<VkDescriptorSet> m_blurDescriptorSetsBA;

    struct MCSoftRtUBO {
        alignas(16) glm::mat4 viewInverse;
        alignas(16) glm::mat4 projInverse;
        alignas(16) glm::vec4 cameraPos;
        alignas(16) glm::vec4 color;
        alignas(16) glm::vec4 boundsMin;
        alignas(16) glm::vec4 boundsMax;
        alignas(16) glm::uvec4 paramsU;
        alignas(16) glm::vec4 paramsF;
        alignas(16) glm::vec4 mainLightDirAndIntensity;
        alignas(16) glm::vec4 mainLightColor;
    };
    std::unique_ptr<DescriptorPool> m_softDescriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_softDescriptorSetLayout;
    VkPipelineLayout m_softPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_softPipeline;
    std::vector<std::unique_ptr<Buffer>> m_softUniformBuffers;
    std::vector<VkDescriptorSet> m_softDescriptorSets;
    struct DensityDescriptorState {
        VkBuffer particleBuffer = VK_NULL_HANDLE;
        VkBuffer densityBuffer = VK_NULL_HANDLE;
    };
    std::vector<DensityDescriptorState> m_densityDescriptorStates;
    std::unique_ptr<Image> m_fallbackSceneColorImage;
    std::unique_ptr<Image> m_fallbackSceneDepthImage;
    std::unique_ptr<Sampler> m_sceneColorSamplerResource;
    std::unique_ptr<Sampler> m_sceneDepthSamplerResource;
    std::shared_ptr<Image> m_environmentMap;
    std::shared_ptr<Image> m_fallbackEnvironmentMap;
    std::shared_ptr<Sampler> m_envSamplerResource;
    VkImageView m_sceneColorView = VK_NULL_HANDLE;
    VkSampler m_sceneColorSampler = VK_NULL_HANDLE;
    VkImageLayout m_sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageView m_sceneDepthView = VK_NULL_HANDLE;
    VkSampler m_sceneDepthSampler = VK_NULL_HANDLE;
    VkImageLayout m_sceneDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageView m_environmentView = VK_NULL_HANDLE;
    VkSampler m_environmentSampler = VK_NULL_HANDLE;
    VkImageLayout m_environmentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    std::shared_ptr<Image> m_panoramaImage;
    std::shared_ptr<Sampler> m_panoramaSamplerResource;
    VkImageView m_panoramaView = VK_NULL_HANDLE;
    VkSampler m_panoramaSampler = VK_NULL_HANDLE;
    VkImageLayout m_panoramaLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    bool m_hasPanorama = false;

    std::unique_ptr<DescriptorPool> m_descriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_setLayout;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<ComputePipeline> m_pipeline;
    std::vector<VkDescriptorSet> m_descriptorSets;
};

} // namespace vkgltf
