#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"
#include "Core/Pipeline.h"
#include "Core/Descriptors.h"
#include "Core/Buffer.h"
#include "Core/Image.h"
#include "Renderer/Camera.h"

namespace vkgltf {

class SkyboxRenderer {
public:
    SkyboxRenderer(VulkanContext& context, VkRenderPass renderPass, VkExtent2D extent,
                   VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT);
    ~SkyboxRenderer();

    SkyboxRenderer(const SkyboxRenderer&) = delete;
    SkyboxRenderer& operator=(const SkyboxRenderer&) = delete;

    void recreatePipeline(VkRenderPass renderPass, VkExtent2D extent,
                          VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT);

    void setCubemap(std::shared_ptr<Image> cubemap);
    void setPanorama(std::shared_ptr<Image> panorama);
    void setFlipVertical(bool flipVertical);
    void render(VkCommandBuffer commandBuffer, const Camera& camera, uint32_t frameIndex);

    bool hasSkybox() const { return m_visibleImage != nullptr; }

private:
    enum class VisibleSkyboxMode {
        None,
        Cubemap,
        Panorama,
    };

    struct SkyboxUBO {
        alignas(16) glm::mat4 invProj;
        alignas(16) glm::mat4 invView;
        alignas(16) glm::mat4 invSkyboxProj;
        alignas(4) float flipVertical;
        alignas(4) float pad0[3];
    };

    void createDescriptorPool();
    void createDescriptorSetLayout();
    void createPipelineLayout();
    void createPipelines(VkRenderPass renderPass);
    void createUniformBuffers();
    void createOrUpdateDescriptorSets();
    void updateUniformBuffer(uint32_t frameIndex, const Camera& camera);

    VulkanContext& m_context;
    VkExtent2D m_extent{};
    VkSampleCountFlagBits m_msaaSamples = VK_SAMPLE_COUNT_1_BIT;

    std::unique_ptr<DescriptorPool> m_descriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_descriptorSetLayout;

    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_cubemapPipeline;
    std::unique_ptr<Pipeline> m_panoramaPipeline;

    std::vector<std::unique_ptr<Buffer>> m_uniformBuffers;
    std::vector<VkDescriptorSet> m_descriptorSets;

    std::shared_ptr<Image> m_visibleImage;
    std::shared_ptr<Sampler> m_sampler;
    VisibleSkyboxMode m_visibleMode = VisibleSkyboxMode::None;

    bool m_flipVertical = false;
    float m_panoramaHorizontalFovDegrees = 110.0f;
};

} // namespace vkgltf
