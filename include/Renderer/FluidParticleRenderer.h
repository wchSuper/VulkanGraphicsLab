#pragma once

#include "Core/Common.h"
#include "Core/Buffer.h"
#include "Core/Descriptors.h"
#include "Core/Pipeline.h"
#include "Core/VulkanContext.h"
#include "Renderer/Camera.h"

namespace vkgltf {

class FluidParticleRenderer {
public:
    enum class RenderStyle {
        SoftSprite = 0,
        SphereImpostor = 1,
    };

    FluidParticleRenderer(VulkanContext& context, VkRenderPass renderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples);
    ~FluidParticleRenderer();

    FluidParticleRenderer(const FluidParticleRenderer&) = delete;
    FluidParticleRenderer& operator=(const FluidParticleRenderer&) = delete;

    void recreatePipeline(VkRenderPass renderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples);

    void setRenderStyle(RenderStyle style);

    void setSphereAmbient(float ambient);
    float getSphereAmbient() const { return m_sphereAmbient; }

    void setSphereSpecular(float power, float intensity);
    float getSphereSpecPower() const { return m_sphereSpecPower; }
    float getSphereSpecIntensity() const { return m_sphereSpecIntensity; }

    void render(VkCommandBuffer commandBuffer,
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
                bool ghostBlend = false);

private:
    struct ParticleUBO {
        alignas(16) glm::mat4 viewProj;
        alignas(16) glm::vec4 color;
        alignas(4) float pointScale;
        alignas(4) float speedThreshold;
        alignas(4) float speedSoftness;
        alignas(4) float stretchScale;

        alignas(16) glm::mat4 view;
        alignas(16) glm::mat4 proj;
        alignas(16) glm::vec4 lightDirIntensity;
        alignas(16) glm::vec4 lightColorAmbient;
        alignas(4) float particleRadius;
        alignas(4) float specPower;
        alignas(4) float specIntensity;
        alignas(4) float pad0;
    };

    void createDescriptorPool();
    void createDescriptorSetLayout();
    void createPipelineLayout();
    void createPipeline(VkRenderPass renderPass);
    void createUniformBuffers();
    void createDescriptorSets();

    void updateUniformBuffer(uint32_t frameIndex,
                             const Camera& camera,
                             float pointScale,
                             const glm::vec4& color,
                             float speedThreshold,
                             float speedSoftness,
                             float stretchScale,
                             float particleRadius,
                             const LightsUBO* lightsUbo);

    VulkanContext& m_context;
    VkRenderPass m_renderPass = VK_NULL_HANDLE;
    VkExtent2D m_extent{};
    VkSampleCountFlagBits m_msaaSamples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t m_particleStride = 0;

    RenderStyle m_renderStyle = RenderStyle::SoftSprite;

    std::unique_ptr<DescriptorPool> m_descriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_descriptorSetLayout;

    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_pipeline;
    std::unique_ptr<Pipeline> m_pipelineGhost;

    float m_sphereAmbient = 0.10f;
    float m_sphereSpecPower = 48.0f;
    float m_sphereSpecIntensity = 0.35f;

    std::vector<std::unique_ptr<Buffer>> m_uniformBuffers;
    std::vector<VkDescriptorSet> m_descriptorSets;
};

} // namespace vkgltf
