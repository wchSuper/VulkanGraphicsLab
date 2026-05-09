#pragma once

#include "Core/Common.h"
#include "Core/Buffer.h"
#include "Core/Descriptors.h"
#include "Core/Image.h"
#include "Core/Pipeline.h"
#include "Core/VulkanContext.h"
#include "Renderer/Camera.h"

namespace vkgltf {

class ScreenSpaceFluidRenderer {
public:
    ScreenSpaceFluidRenderer(
        VulkanContext& context,
        VkRenderPass swapchainRenderPass,
        VkExtent2D extent,
        VkSampleCountFlagBits msaaSamples);

    ScreenSpaceFluidRenderer(
        VulkanContext& context,
        VkRenderPass swapchainRenderPass,
        VkExtent2D extent,
        VkSampleCountFlagBits msaaSamples,
        VkImageView sceneColorView,
        VkSampler sceneColorSampler);
    ~ScreenSpaceFluidRenderer();

    ScreenSpaceFluidRenderer(const ScreenSpaceFluidRenderer&) = delete;
    ScreenSpaceFluidRenderer& operator=(const ScreenSpaceFluidRenderer&) = delete;

    void recreate(VkRenderPass swapchainRenderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples);

    void setSceneColor(
        VkImageView sceneColorView,
        VkSampler sceneColorSampler,
        VkImageLayout sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    void setSceneDepth(
        VkImageView sceneDepthView,
        VkSampler sceneDepthSampler,
        VkImageLayout sceneDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    void setSceneShadowResources(
        VkBuffer sceneShadowUboBuffer,
        VkDeviceSize sceneShadowUboRange,
        VkBuffer shadowObjectBuffer,
        VkBuffer shadowValueBuffer,
        VkImageView shadowMapView,
        VkSampler shadowMapSampler,
        VkImageLayout shadowMapLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);

    void setCausticsTexture(
        VkImageView causticsView,
        VkSampler causticsSampler,
        VkImageLayout causticsLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    void setCausticsTextures(
        const std::vector<VkImageView>& causticsViews,
        VkSampler causticsSampler,
        VkImageLayout causticsLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    void setCausticsPhotonBuffers(
        const std::vector<VkBuffer>& photonBuffers,
        VkExtent2D photonExtent);

    VkImageView getGeneratedCausticsView(uint32_t frameIndex) const;
    VkSampler getGeneratedCausticsSampler() const;
    VkImageLayout getGeneratedCausticsLayout() const;
    VkBuffer getGeneratedCausticsPhotonBuffer(uint32_t frameIndex) const;
    VkExtent2D getGeneratedCausticsPhotonExtent() const;

    void setSkyboxCubemap(std::shared_ptr<Image> cubemap);

    void renderOffscreenAndFilter(
        VkCommandBuffer commandBuffer,
        const Camera& camera,
        uint32_t frameIndex,
        VkBuffer particleBuffer,
        uint32_t particleCount,
        uint32_t particleStride,
        float pointScale,
        float particleRadius,
        VkBuffer anisotropyBuffer = VK_NULL_HANDLE,
        uint32_t anisotropyStride = 0,
        const LightsUBO* lights = nullptr);

    void renderCausticsFromPhotons(
        VkCommandBuffer commandBuffer,
        const Camera& camera,
        uint32_t frameIndex);

    void composite(
        VkCommandBuffer commandBuffer,
        uint32_t frameIndex,
        const LightsUBO& lights);

    void compositeClear(
        VkCommandBuffer commandBuffer,
        uint32_t frameIndex,
        const LightsUBO& lights);

    float getThicknessScale() const;
    void setThicknessScale(float thicknessScale);

    uint32_t getFilterRadius() const;
    void setFilterRadius(uint32_t filterRadius);

    float getDepthSigma() const;
    void setDepthSigma(float depthSigma);

    uint32_t getResolutionDivisor() const;
    void setResolutionDivisor(uint32_t divisor);

    bool isThicknessFilterEnabled() const;
    void setThicknessFilterEnabled(bool enabled);

    bool isAdaptiveROIEnabled() const;
    void setAdaptiveROIEnabled(bool enabled);

    bool isSurfaceFoamEnabled() const;
    void setSurfaceFoamEnabled(bool enabled);

    float getSurfaceFoamIntensity() const;
    void setSurfaceFoamIntensity(float v);

    float getSurfaceFoamGradLow() const;
    void setSurfaceFoamGradLow(float v);

    float getSurfaceFoamGradHigh() const;
    void setSurfaceFoamGradHigh(float v);

    float getSurfaceFoamNoiseAmount() const;
    void setSurfaceFoamNoiseAmount(float v);

    float getSurfaceFoamNoiseScale() const;
    void setSurfaceFoamNoiseScale(float v);

    enum class SsfrShadingMode : uint32_t {
        Classic = 0u,
        Pbf = 1u,
        GlassWater = 2u
    };

    SsfrShadingMode getSsfrShadingMode() const;
    void setSsfrShadingMode(SsfrShadingMode mode);

    bool isPbfShadingEnabled() const;
    void setPbfShadingEnabled(bool enabled);

    glm::vec3 getPbfFluidColor() const;
    void setPbfFluidColor(const glm::vec3& color);

    float getPbfRefractionIor() const;
    void setPbfRefractionIor(float ior);

    float getPbfRefractScale() const;
    void setPbfRefractScale(float scale);

    float getPbfAttenScale() const;
    void setPbfAttenScale(float scale);

    float getPbfReflectWeight() const;
    void setPbfReflectWeight(float weight);

    bool isCausticsEnabled() const;
    void setCausticsEnabled(bool enabled);

    float getPbfCausticsIntensity() const;
    void setPbfCausticsIntensity(float intensity);

    float getPbfCausticsPhotonRadius() const;
    void setPbfCausticsPhotonRadius(float radius);

    glm::vec3 getPbfDispersionIor() const;
    void setPbfDispersionIor(const glm::vec3& ior);

    bool isRaymarchRefractionEnabled() const;
    void setRaymarchRefractionEnabled(bool enabled);

    bool isRaymarchReflectionEnabled() const;
    void setRaymarchReflectionEnabled(bool enabled);

    uint32_t getRaymarchSteps() const;
    void setRaymarchSteps(uint32_t steps);

    uint32_t getRaymarchRefineSteps() const;
    void setRaymarchRefineSteps(uint32_t steps);

    float getRaymarchMaxDistance() const;
    void setRaymarchMaxDistance(float dist);

    float getRaymarchDepthBias() const;
    void setRaymarchDepthBias(float bias);

    float getRaymarchStartOffset() const;
    void setRaymarchStartOffset(float offset);

    uint32_t getSsfrDebugView() const;
    void setSsfrDebugView(uint32_t view);

    struct RoiDebugInfo {
        uint32_t valid = 0;
        uint32_t ranRoi = 0;
        int32_t x = 0;
        int32_t y = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        float coverage = 0.0f;
        uint32_t fullDispatchW = 0;
        uint32_t fullDispatchH = 0;
        uint32_t dispatchW = 0;
        uint32_t dispatchH = 0;
    };

    RoiDebugInfo getRoiDebugInfo(uint32_t frameIndex) const;

private:
    struct SSFRUBO {
        alignas(16) glm::mat4 view;
        alignas(16) glm::mat4 proj;
        alignas(16) glm::mat4 invProj;
        alignas(16) glm::mat4 invView;
        alignas(4) float pointScale;
        alignas(4) float particleRadius;
        alignas(4) float thicknessScale;
        alignas(4) uint32_t filterRadius;
        alignas(4) float depthSigma;
        alignas(8) glm::vec2 invScreenSize;
        alignas(8) glm::vec2 pad0;
        alignas(16) glm::vec4 foamParams0;
        alignas(16) glm::vec4 foamParams1;
        alignas(16) glm::vec4 pbfParams0;
        alignas(16) glm::vec4 pbfColorAtten;
        alignas(16) glm::uvec4 ssfrRaymarchU0;
        alignas(16) glm::vec4 ssfrRaymarchF0;
        alignas(16) glm::vec4 pbfCaustics0;
        alignas(16) glm::vec4 pbfCausticsIor;
    };

    struct RoiBufferGpu {
        alignas(4) uint32_t minX;
        alignas(4) uint32_t minY;
        alignas(4) uint32_t maxX;
        alignas(4) uint32_t maxY;
        alignas(4) uint32_t valid;
        alignas(4) uint32_t pad0;
    };

    struct SdfShadowObjectGpu {
        alignas(16) glm::mat4 worldToLocal;
        alignas(16) glm::vec4 gridMin;
        alignas(16) glm::vec4 gridMax;
        alignas(16) glm::vec4 cellSize;
        alignas(16) glm::uvec4 resolutionAndBase;
        alignas(16) glm::vec4 shadowParams;
    };

    struct SceneShadowUbo {
        alignas(16) glm::mat4 invView;
        alignas(16) glm::mat4 invProj;
        alignas(16) glm::mat4 lightViewProj;
        alignas(16) glm::vec4 cameraPosAndStrength;
        alignas(16) glm::vec4 lightDirAndMaxDistance;
        alignas(16) glm::vec4 shadowParams0;
        alignas(16) glm::uvec4 shadowParams1;
        alignas(16) glm::vec4 shadowMapParams0;
        alignas(16) glm::vec4 shadowMapParams1;
        alignas(16) glm::uvec4 shadowMapParams2;
    };

    void createDescriptorPool();
    void createDescriptorSetLayouts();
    void createPipelineLayouts();
    void createRenderPasses();
    void createPipelines();
    void createParticlePipelines();
    void createUniformBuffers();
    void createImages();
    void createFramebuffers();
    void createDescriptorSets();

    void destroyFramebuffers();
    void destroyRenderPasses();
    void destroyPipelineLayouts();

    void rasterizeAndPostprocessCaustics(
        VkCommandBuffer commandBuffer,
        const Camera& camera,
        uint32_t frameIndex,
        VkExtent2D photonExtent);

    void updateUbo(uint32_t frameIndex, const Camera& camera, float pointScale, float particleRadius);

    VulkanContext& m_context;

    VkExtent2D m_extent{};
    VkExtent2D m_ssfrExtent{};
    VkSampleCountFlagBits m_msaaSamples = VK_SAMPLE_COUNT_1_BIT;

    VkRenderPass m_swapchainRenderPass = VK_NULL_HANDLE;
    VkRenderPass m_depthThicknessRenderPass = VK_NULL_HANDLE;
    VkRenderPass m_depthRenderPass = VK_NULL_HANDLE;
    VkRenderPass m_thicknessRenderPass = VK_NULL_HANDLE;
    VkRenderPass m_causticsRenderPass = VK_NULL_HANDLE;

    std::unique_ptr<Image> m_fallbackSceneColorImage;
    std::unique_ptr<Image> m_fallbackSceneDepthImage;
    std::unique_ptr<Image> m_fallbackCausticsImage;
    std::shared_ptr<Image> m_fallbackSkyboxCubemap;
    std::unique_ptr<Sampler> m_sampler;
    std::unique_ptr<Sampler> m_depthSampler;

    std::shared_ptr<Image> m_skyboxCubemap;

    VkImageView m_sceneColorView = VK_NULL_HANDLE;
    VkSampler m_sceneColorSampler = VK_NULL_HANDLE;
    VkImageLayout m_sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkImageView m_sceneDepthView = VK_NULL_HANDLE;
    VkSampler m_sceneDepthSampler = VK_NULL_HANDLE;
    VkImageLayout m_sceneDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkImageView m_shadowMapView = VK_NULL_HANDLE;
    VkSampler m_shadowMapSampler = VK_NULL_HANDLE;
    VkImageLayout m_shadowMapLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    std::unique_ptr<Buffer> m_fallbackSceneShadowUbo;
    std::unique_ptr<Buffer> m_fallbackSdfShadowObjectBuffer;
    std::unique_ptr<Buffer> m_fallbackSdfShadowValueBuffer;
    VkBuffer m_sceneShadowUboBuffer = VK_NULL_HANDLE;
    VkDeviceSize m_sceneShadowUboRange = sizeof(SceneShadowUbo);
    VkBuffer m_sdfShadowObjectBuffer = VK_NULL_HANDLE;
    VkBuffer m_sdfShadowValueBuffer = VK_NULL_HANDLE;

    VkImageView m_causticsView = VK_NULL_HANDLE;
    VkSampler m_causticsSampler = VK_NULL_HANDLE;
    VkImageLayout m_causticsLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    std::vector<VkImageView> m_externalCausticsViews;
    bool m_useExternalCausticsTexture = false;
    std::vector<VkBuffer> m_externalCausticsPhotonBuffers;
    bool m_useExternalCausticsPhotonBuffers = false;
    VkExtent2D m_externalCausticsPhotonExtent{};

    std::unique_ptr<DescriptorPool> m_descriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_particleSetLayout;
    std::unique_ptr<DescriptorSetLayout> m_filterSetLayout;
    std::unique_ptr<DescriptorSetLayout> m_thicknessFilterSetLayout;
    std::unique_ptr<DescriptorSetLayout> m_compositeSetLayout;
    std::unique_ptr<DescriptorSetLayout> m_roiSetLayout;
    std::unique_ptr<DescriptorSetLayout> m_causticsMaskSetLayout;
    std::unique_ptr<DescriptorSetLayout> m_causticsPhotonsSetLayout;
    std::unique_ptr<DescriptorSetLayout> m_causticsPointsSetLayout;
    // PBF-style caustics post-process (discard + separable blur).
    std::unique_ptr<DescriptorSetLayout> m_causticsDiscardSetLayout;
    std::unique_ptr<DescriptorSetLayout> m_causticsBlurSetLayout;

    VkPipelineLayout m_particlePipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_filterPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_thicknessFilterPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_compositePipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_roiPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_causticsMaskPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_causticsPhotonsPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_causticsPointsPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_causticsDiscardPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_causticsBlurPipelineLayout = VK_NULL_HANDLE;

    std::unique_ptr<Pipeline> m_depthThicknessPipeline;
    std::unique_ptr<Pipeline> m_depthThicknessPipelineAniso;
    std::unique_ptr<Pipeline> m_depthPipeline;
    std::unique_ptr<Pipeline> m_thicknessPipeline;
    std::unique_ptr<ComputePipeline> m_filterPipelineX;
    std::unique_ptr<ComputePipeline> m_filterPipelineY;
    std::unique_ptr<ComputePipeline> m_thicknessFilterPipelineX;
    std::unique_ptr<ComputePipeline> m_thicknessFilterPipelineY;
    std::unique_ptr<ComputePipeline> m_roiPipeline;
    std::unique_ptr<ComputePipeline> m_causticsMaskPipeline;
    std::unique_ptr<ComputePipeline> m_causticsPhotonsPipeline;
    std::unique_ptr<Pipeline> m_causticsPointsPipeline;
    std::unique_ptr<ComputePipeline> m_causticsDiscardPipeline;
    std::unique_ptr<ComputePipeline> m_causticsBlurPipeline;
    std::unique_ptr<Pipeline> m_compositePipeline;
    std::unique_ptr<Pipeline> m_compositeClearPipeline;

    std::vector<std::unique_ptr<Buffer>> m_uniformBuffers;
    std::vector<std::unique_ptr<Buffer>> m_lightsBuffers;

    std::vector<std::unique_ptr<Image>> m_depthImages;
    std::vector<std::unique_ptr<Image>> m_thicknessImages;
    std::vector<std::unique_ptr<Image>> m_filteredTmpImages;
    std::vector<std::unique_ptr<Image>> m_filteredDepthImages;
    std::vector<std::unique_ptr<Image>> m_filteredThicknessTmpImages;
    std::vector<std::unique_ptr<Image>> m_filteredThicknessImages;
    std::vector<std::unique_ptr<Image>> m_causticsMaskImages;
    std::vector<std::unique_ptr<Image>> m_causticsImages;
    // Ping-pong target for the separable Gaussian blur of the caustics
    // accumulation buffer.  Same size/format as m_causticsImages.
    std::vector<std::unique_ptr<Image>> m_causticsBlurImages;

    std::vector<std::unique_ptr<Buffer>> m_roiBuffers;
    std::vector<std::unique_ptr<Buffer>> m_roiReadbackBuffers;

    std::vector<VkFramebuffer> m_depthFramebuffers;
    std::vector<VkFramebuffer> m_thicknessFramebuffers;
    std::vector<VkFramebuffer> m_depthThicknessFramebuffers;
    std::vector<VkFramebuffer> m_causticsFramebuffers;

    std::vector<VkDescriptorSet> m_particleDescriptorSets;
    std::vector<VkDescriptorSet> m_filterXDescriptorSets;
    std::vector<VkDescriptorSet> m_filterYDescriptorSets;
    std::vector<VkDescriptorSet> m_thicknessFilterXDescriptorSets;
    std::vector<VkDescriptorSet> m_thicknessFilterYDescriptorSets;
    std::vector<VkDescriptorSet> m_causticsMaskDescriptorSets;
    std::vector<VkDescriptorSet> m_causticsPhotonsDescriptorSets;
    std::vector<VkDescriptorSet> m_causticsPointsDescriptorSets;
    std::vector<VkDescriptorSet> m_causticsDiscardDescriptorSets;
    std::vector<VkDescriptorSet> m_causticsBlurXDescriptorSets;  // m_causticsImages -> m_causticsBlurImages
    std::vector<VkDescriptorSet> m_causticsBlurYDescriptorSets;  // m_causticsBlurImages -> m_causticsImages
    std::vector<VkDescriptorSet> m_compositeDescriptorSets;
    std::vector<VkDescriptorSet> m_roiDescriptorSets;

    std::vector<std::unique_ptr<Buffer>> m_causticsPhotonBuffers;

    std::vector<VkRect2D> m_roiSsfrRects;
    std::vector<VkRect2D> m_roiSwapRects;
    std::vector<uint32_t> m_roiValid;
    std::vector<RoiDebugInfo> m_roiDebug;

    uint32_t m_particleStride = 0;
    uint32_t m_anisotropyStride = 0;

    float m_thicknessScale = 80.0f;
    uint32_t m_filterRadius = 3;
    float m_depthSigma = 0.006f;

    bool m_enableThicknessFilter = true;
    uint32_t m_resolutionDivisor = 1;

    bool m_enableAdaptiveROI = false;

    bool m_surfaceFoamEnabled = false;
    float m_surfaceFoamIntensity = 0.75f;
    float m_surfaceFoamGradLow = 0.10f;
    float m_surfaceFoamGradHigh = 0.35f;
    float m_surfaceFoamNoiseAmount = 0.35f;
    float m_surfaceFoamNoiseScale = 1.0f;

    bool m_pbfShadingEnabled = false;
    bool m_glassWaterShadingEnabled = false;
    glm::vec3 m_pbfFluidColor = glm::vec3(0.65f, 0.92f, 0.98f);
    float m_pbfRefractionIor = 1.333f;
    float m_pbfRefractScale = 0.030f;
    float m_pbfAttenScale = 0.040f;
    float m_pbfReflectWeight = 0.90f;
    bool m_causticsEnabled = false;
    float m_pbfCausticsIntensity = 4.0f;
    float m_pbfCausticsPhotonRadius = 36.0f;
    // PBF post-process parameters.  PBF's reference uses minPhotons=9
    // with an actual particle-based water surface whose per-particle
    // variation naturally makes most pixels fall below 9 photons and
    // only focal regions climb above.  Our SSFR-reconstructed surface
    // is smoother, so earlier tuning raised minPhotons to 16 to kill
    // the uniform baseline.  That, combined with the 3-iter post-blur,
    // turned out to be too aggressive for thin / settled-pool scenes:
    // after 3 Gaussian-7 blurs a focal region's per-pixel alpha is
    // spread across ~21x21 pixels, so even a real 32-photon focal
    // cluster collapses to <16 photons/pixel and gets discarded.  The
    // net result is that edge meniscus focal regions barely survive
    // and the interior shows nothing at all (user-reported "white
    // mush").  Restore PBF's default of 9, matching the reference
    // exactly -- the excess uniform density we were trying to kill is
    // now suppressed upstream by filterRadius=0 on the light-space
    // pass (see Application::syncLightSpaceCausticsSettings).
    //
    // blurCount=3 matches PBF's blurCount default and is needed to
    // fuse the regular photon-grid dot pattern into continuous curves
    // (1 iteration leaves a visible honeycomb of partially-merged splats).
    int m_causticsMinPhotons = 9;
    int m_causticsBlurIterations = 3;
    glm::vec3 m_pbfDispersionIor = glm::vec3(1.10f, 1.14f, 1.18f);

    bool m_useGeneratedCausticsMask = true;

    bool m_raymarchRefractionEnabled = false;
    bool m_raymarchReflectionEnabled = false;
    uint32_t m_raymarchSteps = 48;
    uint32_t m_raymarchRefineSteps = 2;
    float m_raymarchMaxDistance = 10.0f;
    float m_raymarchDepthBias = 0.02f;
    float m_raymarchStartOffset = 0.02f;

    uint32_t m_ssfrDebugView = 0u;
};

} // namespace vkgltf
