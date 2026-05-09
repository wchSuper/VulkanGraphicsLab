#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"
#include "Core/SwapChain.h"
#include "Core/Pipeline.h"
#include "Core/Descriptors.h"
#include "Core/Buffer.h"
#include "Renderer/Camera.h"
#include "Renderer/Model.h"
#include "Renderer/Material.h"

namespace vkgltf {

class PBRRenderer {
public:
    PBRRenderer(VulkanContext& context, VkRenderPass sceneRenderPass, VkRenderPass compositeRenderPass, VkExtent2D extent,
                VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT);
    ~PBRRenderer();

    PBRRenderer(const PBRRenderer&) = delete;
    PBRRenderer& operator=(const PBRRenderer&) = delete;

    void beginFrame(VkCommandBuffer commandBuffer, uint32_t frameIndex);
    void endFrame(VkCommandBuffer commandBuffer);
    void setRenderPassSlot(uint32_t slot);

    void renderModel(VkCommandBuffer commandBuffer, Model& model, const Camera& camera);
    void renderScene(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, const Camera& camera);
    void prepareGpuDrivenNanite(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, const Camera& camera);

    void renderGlassModel(VkCommandBuffer commandBuffer, Model& model, const Camera& camera);
    void renderGlassScene(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, const Camera& camera);

    void setGlassSceneColor(VkImageView imageView, VkSampler sampler, VkImageLayout layout);
    void setGlassSceneDepth(VkImageView imageView, VkSampler sampler, VkImageLayout layout);
    void resetGlassSceneResources();
    void setMirrorReflection(VkImageView imageView, VkSampler sampler, VkImageLayout layout,
                             const glm::mat4& mirrorViewProj, bool enabled);
    void setMirrorClipPlane(const glm::vec4& plane, bool enabled);

    void updateLights(const LightsUBO& lights);
    // Single IBL toggle: on uses only the loaded environment lighting for
    // opaque PBR shading (ignoring analytical lights), off falls back to
    // direct lights + scene ambient color.
    void setEnableIBL(bool enableIBL) { m_enableIBL = enableIBL; }
    bool getEnableIBL() const { return m_enableIBL; }
    void setLightGizmo(bool enabled) { m_showLightGizmo = enabled; }
    void setAxisGizmo(bool enabled, float length);
    void setAxisGizmo(bool enabled, float length, float majorTickStep, float minorTickStep);
    void setTransformGizmo(bool enabled, const glm::vec3& origin, float scale, int mode, int lockedAxis);
    void clearMaterialCache();
    // sourceId, when non-empty, is used to key the per-environment IBL disk cache
    // (e.g. the panorama file path). Pass empty string to skip caching.
    void setEnvironmentCubemap(std::shared_ptr<Image> envMap, const std::string& sourceId = {});
    void setEnvironmentMap(std::shared_ptr<Image> envMap, std::shared_ptr<Image> irradianceMap, 
                           std::shared_ptr<Image> prefilteredMap, std::shared_ptr<Image> brdfLUT);

    void recreatePipeline(VkRenderPass sceneRenderPass, VkRenderPass compositeRenderPass, VkExtent2D extent,
                          VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT);
    MaterialSystem& getMaterialSystem() { return *m_materialSystem; }

private:
    void createDescriptorPool();
    void createDescriptorSetLayouts();
    void createPipelineLayout();
    void createGpuDrivenNanitePipeline();
    void createPipeline(VkRenderPass renderPass);
    void createGlassPipeline(VkRenderPass renderPass);
    void createLightGizmoPipeline(VkRenderPass renderPass);
    void createAxisGizmoPipeline(VkRenderPass renderPass);
    void createTransformGizmoPipeline(VkRenderPass renderPass);
    void createUniformBuffers();
    void createDescriptorSets();
    void updateGlobalDescriptorSet(uint32_t frameIndex);
    void updateGlassDescriptorSet(uint32_t descriptorIndex);
    void updateAllGlassDescriptorSets();

    void renderLightGizmos(VkCommandBuffer commandBuffer, const Camera& camera);
    void renderAxisGizmo(VkCommandBuffer commandBuffer, const Camera& camera);
    void renderTransformGizmo(VkCommandBuffer commandBuffer, const Camera& camera);

    VulkanContext& m_context;
    VkExtent2D m_extent;
    VkSampleCountFlagBits m_msaaSamples = VK_SAMPLE_COUNT_1_BIT;

    std::unique_ptr<DescriptorPool> m_descriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_globalDescriptorSetLayout;
    std::unique_ptr<MaterialSystem> m_materialSystem;
    std::unique_ptr<DescriptorSetLayout> m_gpuDrivenNaniteDescriptorSetLayout;

    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_gpuDrivenNanitePipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_pipeline;
    std::unique_ptr<ComputePipeline> m_gpuDrivenNanitePipeline;
    std::unique_ptr<Pipeline> m_pipelineDoubleSided;
    std::unique_ptr<Pipeline> m_pipelineAlphaBlend;

    std::unique_ptr<DescriptorSetLayout> m_glassDescriptorSetLayout;
    std::vector<VkDescriptorSet> m_glassDescriptorSets;
    struct GlassDescriptorCache {
        VkDescriptorImageInfo sceneColor{};
        VkDescriptorImageInfo sceneDepth{};
        VkDescriptorImageInfo mirrorReflection{};
        bool valid = false;
    };
    std::vector<GlassDescriptorCache> m_glassDescriptorCache;
    VkDescriptorImageInfo m_glassSceneColorInfo{};
    VkDescriptorImageInfo m_glassSceneDepthInfo{};
    VkDescriptorImageInfo m_mirrorReflectionInfo{};
    glm::mat4 m_mirrorViewProj{1.0f};
    glm::vec4 m_mirrorClipPlane{0.0f};
    bool m_mirrorReflectionEnabled = false;
    bool m_mirrorClipPlaneEnabled = false;
    std::unique_ptr<Pipeline> m_pipelineGlass;
    std::unique_ptr<Pipeline> m_pipelineGlassDoubleSided;

    VkPipelineLayout m_lightGizmoPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_lightGizmoPipeline;
    bool m_showLightGizmo = false;

    VkPipelineLayout m_axisGizmoPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_axisGizmoPipeline;

    struct TransformGizmoPushConstants {
        glm::vec4 originAndScale{0.0f};
        glm::ivec4 params{0};
    };
    VkPipelineLayout m_transformGizmoPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_transformGizmoPipeline;

    std::vector<std::unique_ptr<Buffer>> m_uniformBuffers;
    std::vector<std::unique_ptr<Buffer>> m_lightsBuffers;
    std::vector<VkDescriptorSet> m_globalDescriptorSets;

    std::shared_ptr<Image> m_environmentMap;
    std::shared_ptr<Image> m_fallbackEnvironmentMap;
    std::shared_ptr<Image> m_irradianceMap;
    std::shared_ptr<Image> m_prefilteredMap;
    std::shared_ptr<Image> m_brdfLUT;
    std::shared_ptr<Sampler> m_envSampler;

    uint32_t m_currentFrame = 0;
    uint32_t m_activeDescriptorIndex = 0;
    uint64_t m_gpuDrivenFrameSerial = 0;
    uint64_t m_activeGpuDrivenFrameToken = 0;
    UniformBufferObject m_ubo{};
    LightsUBO m_lightsUBO{};

    bool m_showAxisGizmo = false;
    float m_axisGizmoLength = 1.0f;
    float m_axisMajorTickStep = 1.0f;
    float m_axisMinorTickStep = 0.1f;

    bool m_showTransformGizmo = false;
    glm::vec3 m_transformGizmoOrigin{0.0f};
    float m_transformGizmoScale = 1.0f;
    int m_transformGizmoMode = 0;
    int m_transformGizmoLockedAxis = -1;

    bool m_enableIBL = true;

    // UE-style split-sum IBL generator (BRDF LUT cached, irradiance + prefiltered
    // regenerated whenever the environment cubemap changes). Lazily created the
    // first time setEnvironmentCubemap() is called with a non-null map.
    std::unique_ptr<class IBLGenerator> m_iblGenerator;
};

} // namespace vkgltf
