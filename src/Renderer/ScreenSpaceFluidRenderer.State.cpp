#include "Renderer/ScreenSpaceFluidRenderer.h"

namespace vkgltf {

bool ScreenSpaceFluidRenderer::isSurfaceFoamEnabled() const {
    return m_surfaceFoamEnabled;
}

void ScreenSpaceFluidRenderer::setSurfaceFoamEnabled(bool enabled) {
    m_surfaceFoamEnabled = enabled;
}

float ScreenSpaceFluidRenderer::getSurfaceFoamIntensity() const {
    return m_surfaceFoamIntensity;
}

void ScreenSpaceFluidRenderer::setSurfaceFoamIntensity(float v) {
    m_surfaceFoamIntensity = v;
}

float ScreenSpaceFluidRenderer::getSurfaceFoamGradLow() const {
    return m_surfaceFoamGradLow;
}

void ScreenSpaceFluidRenderer::setSurfaceFoamGradLow(float v) {
    m_surfaceFoamGradLow = v;
}

float ScreenSpaceFluidRenderer::getSurfaceFoamGradHigh() const {
    return m_surfaceFoamGradHigh;
}

void ScreenSpaceFluidRenderer::setSurfaceFoamGradHigh(float v) {
    m_surfaceFoamGradHigh = v;
}

float ScreenSpaceFluidRenderer::getSurfaceFoamNoiseAmount() const {
    return m_surfaceFoamNoiseAmount;
}

void ScreenSpaceFluidRenderer::setSurfaceFoamNoiseAmount(float v) {
    m_surfaceFoamNoiseAmount = v;
}

float ScreenSpaceFluidRenderer::getSurfaceFoamNoiseScale() const {
    return m_surfaceFoamNoiseScale;
}

void ScreenSpaceFluidRenderer::setSurfaceFoamNoiseScale(float v) {
    m_surfaceFoamNoiseScale = v;
}

ScreenSpaceFluidRenderer::SsfrShadingMode ScreenSpaceFluidRenderer::getSsfrShadingMode() const {
    if (m_glassWaterShadingEnabled) return SsfrShadingMode::GlassWater;
    if (m_pbfShadingEnabled) return SsfrShadingMode::Pbf;
    return SsfrShadingMode::Classic;
}

void ScreenSpaceFluidRenderer::setSsfrShadingMode(SsfrShadingMode mode) {
    const bool prevThicknessActive = (m_enableThicknessFilter || m_glassWaterShadingEnabled);

    m_pbfShadingEnabled = (mode == SsfrShadingMode::Pbf);
    m_glassWaterShadingEnabled = (mode == SsfrShadingMode::GlassWater);

    const bool newThicknessActive = (m_enableThicknessFilter || m_glassWaterShadingEnabled);
    if (prevThicknessActive != newThicknessActive) {
        vkDeviceWaitIdle(m_context.getDevice());
        createDescriptorSets();
    }
}

bool ScreenSpaceFluidRenderer::isPbfShadingEnabled() const {
    return getSsfrShadingMode() == SsfrShadingMode::Pbf;
}

void ScreenSpaceFluidRenderer::setPbfShadingEnabled(bool enabled) {
    if (enabled) {
        setSsfrShadingMode(SsfrShadingMode::Pbf);
        return;
    }

    if (getSsfrShadingMode() == SsfrShadingMode::Pbf) {
        setSsfrShadingMode(SsfrShadingMode::Classic);
    }
}

glm::vec3 ScreenSpaceFluidRenderer::getPbfFluidColor() const {
    return m_pbfFluidColor;
}

void ScreenSpaceFluidRenderer::setPbfFluidColor(const glm::vec3& color) {
    m_pbfFluidColor = glm::max(color, glm::vec3(0.0f));
}

float ScreenSpaceFluidRenderer::getPbfRefractionIor() const {
    return m_pbfRefractionIor;
}

void ScreenSpaceFluidRenderer::setPbfRefractionIor(float ior) {
    m_pbfRefractionIor = std::max(1.0f, ior);
}

float ScreenSpaceFluidRenderer::getPbfRefractScale() const {
    return m_pbfRefractScale;
}

void ScreenSpaceFluidRenderer::setPbfRefractScale(float scale) {
    m_pbfRefractScale = std::max(0.0f, scale);
}

float ScreenSpaceFluidRenderer::getPbfAttenScale() const {
    return m_pbfAttenScale;
}

void ScreenSpaceFluidRenderer::setPbfAttenScale(float scale) {
    m_pbfAttenScale = std::max(0.0f, scale);
}

float ScreenSpaceFluidRenderer::getPbfReflectWeight() const {
    return m_pbfReflectWeight;
}

void ScreenSpaceFluidRenderer::setPbfReflectWeight(float weight) {
    m_pbfReflectWeight = std::clamp(weight, 0.0f, 1.0f);
}

bool ScreenSpaceFluidRenderer::isCausticsEnabled() const {
    return m_causticsEnabled;
}

void ScreenSpaceFluidRenderer::setCausticsEnabled(bool enabled) {
    m_causticsEnabled = enabled;
}

float ScreenSpaceFluidRenderer::getPbfCausticsIntensity() const {
    return m_pbfCausticsIntensity;
}

void ScreenSpaceFluidRenderer::setPbfCausticsIntensity(float intensity) {
    m_pbfCausticsIntensity = std::max(0.0f, intensity);
}

float ScreenSpaceFluidRenderer::getPbfCausticsPhotonRadius() const {
    return m_pbfCausticsPhotonRadius;
}

void ScreenSpaceFluidRenderer::setPbfCausticsPhotonRadius(float radius) {
    m_pbfCausticsPhotonRadius = std::max(0.0f, radius);
}

glm::vec3 ScreenSpaceFluidRenderer::getPbfDispersionIor() const {
    return m_pbfDispersionIor;
}

void ScreenSpaceFluidRenderer::setPbfDispersionIor(const glm::vec3& ior) {
    m_pbfDispersionIor = glm::max(ior, glm::vec3(1.0f));
}

bool ScreenSpaceFluidRenderer::isRaymarchRefractionEnabled() const {
    return m_raymarchRefractionEnabled;
}

void ScreenSpaceFluidRenderer::setRaymarchRefractionEnabled(bool enabled) {
    m_raymarchRefractionEnabled = enabled;
}

bool ScreenSpaceFluidRenderer::isRaymarchReflectionEnabled() const {
    return m_raymarchReflectionEnabled;
}

void ScreenSpaceFluidRenderer::setRaymarchReflectionEnabled(bool enabled) {
    m_raymarchReflectionEnabled = enabled;
}

uint32_t ScreenSpaceFluidRenderer::getRaymarchSteps() const {
    return m_raymarchSteps;
}

void ScreenSpaceFluidRenderer::setRaymarchSteps(uint32_t steps) {
    m_raymarchSteps = std::clamp<uint32_t>(steps, 4u, 256u);
}

uint32_t ScreenSpaceFluidRenderer::getRaymarchRefineSteps() const {
    return m_raymarchRefineSteps;
}

void ScreenSpaceFluidRenderer::setRaymarchRefineSteps(uint32_t steps) {
    m_raymarchRefineSteps = std::clamp<uint32_t>(steps, 0u, 8u);
}

float ScreenSpaceFluidRenderer::getRaymarchMaxDistance() const {
    return m_raymarchMaxDistance;
}

void ScreenSpaceFluidRenderer::setRaymarchMaxDistance(float dist) {
    m_raymarchMaxDistance = std::max(0.01f, dist);
}

float ScreenSpaceFluidRenderer::getRaymarchDepthBias() const {
    return m_raymarchDepthBias;
}

void ScreenSpaceFluidRenderer::setRaymarchDepthBias(float bias) {
    m_raymarchDepthBias = std::max(0.0f, bias);
}

float ScreenSpaceFluidRenderer::getRaymarchStartOffset() const {
    return m_raymarchStartOffset;
}

void ScreenSpaceFluidRenderer::setRaymarchStartOffset(float offset) {
    m_raymarchStartOffset = std::max(0.0f, offset);
}

ScreenSpaceFluidRenderer::ScreenSpaceFluidRenderer(VulkanContext& context, VkRenderPass swapchainRenderPass, VkExtent2D extent,
                                                   VkSampleCountFlagBits msaaSamples)
    : ScreenSpaceFluidRenderer(context, swapchainRenderPass, extent, msaaSamples, VK_NULL_HANDLE, VK_NULL_HANDLE) {}

ScreenSpaceFluidRenderer::ScreenSpaceFluidRenderer(
    VulkanContext& context,
    VkRenderPass swapchainRenderPass,
    VkExtent2D extent,
    VkSampleCountFlagBits msaaSamples,
    VkImageView sceneColorView,
    VkSampler sceneColorSampler)
    : m_context(context), m_extent(extent), m_ssfrExtent(extent), m_msaaSamples(msaaSamples), m_swapchainRenderPass(swapchainRenderPass) {
    m_sampler = std::make_unique<Sampler>(m_context, VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f, 1);
    m_depthSampler = std::make_unique<Sampler>(m_context, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f, 1);

    {
        unsigned char blackPixel[] = {0, 0, 0, 255};
        m_fallbackSceneColorImage = Image::createTextureImageFromMemory(m_context, blackPixel, 1, 1, 4, false);
        m_sceneColorView = m_fallbackSceneColorImage->getImageView();
        m_sceneColorSampler = m_sampler->getSampler();
        m_sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    if (sceneColorView != VK_NULL_HANDLE && sceneColorSampler != VK_NULL_HANDLE) {
        m_sceneColorView = sceneColorView;
        m_sceneColorSampler = sceneColorSampler;
        m_sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    {
        unsigned char blackPixel[] = {0, 0, 0, 255};
        m_fallbackCausticsImage = Image::createTextureImageFromMemory(m_context, blackPixel, 1, 1, 4, false);
        m_causticsView = m_fallbackCausticsImage->getImageView();
        m_causticsSampler = m_sampler->getSampler();
        m_causticsLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    {
        const VkFormat depthFormat = m_context.findDepthFormat();

        m_fallbackSceneDepthImage = std::make_unique<Image>(
            m_context,
            1,
            1,
            1,
            VK_SAMPLE_COUNT_1_BIT,
            depthFormat,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT
        );

        if (m_fallbackSceneDepthImage) {
            m_fallbackSceneDepthImage->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

            VkCommandBuffer commandBuffer = m_context.beginSingleTimeCommands();
            VkClearDepthStencilValue clearValue{};
            clearValue.depth = 1.0f;
            clearValue.stencil = 0;

            VkImageSubresourceRange range{};
            range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            range.baseMipLevel = 0;
            range.levelCount = 1;
            range.baseArrayLayer = 0;
            range.layerCount = 1;

            vkCmdClearDepthStencilImage(
                commandBuffer,
                m_fallbackSceneDepthImage->getImage(),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                &clearValue,
                1,
                &range
            );

            m_context.endSingleTimeCommands(commandBuffer);

            m_fallbackSceneDepthImage->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        m_sceneDepthView = m_fallbackSceneDepthImage ? m_fallbackSceneDepthImage->getImageView() : VK_NULL_HANDLE;
        m_sceneDepthSampler = m_depthSampler ? m_depthSampler->getSampler() : (m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE);
        m_sceneDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        m_shadowMapView = m_sceneDepthView;
        m_shadowMapSampler = m_sceneDepthSampler;
        m_shadowMapLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    {
        SceneShadowUbo shadowUbo{};
        m_fallbackSceneShadowUbo = Buffer::createUniformBuffer(m_context, sizeof(SceneShadowUbo));
        m_fallbackSceneShadowUbo->map();
        m_fallbackSceneShadowUbo->copyTo(&shadowUbo, sizeof(SceneShadowUbo));

        SdfShadowObjectGpu dummyObject{};
        dummyObject.worldToLocal = glm::mat4(1.0f);
        dummyObject.gridMin = glm::vec4(-1.0f);
        dummyObject.gridMax = glm::vec4(1.0f);
        dummyObject.cellSize = glm::vec4(1.0f);
        dummyObject.resolutionAndBase = glm::uvec4(1u, 1u, 1u, 0u);
        const float dummyValue = 1e6f;

        m_fallbackSdfShadowObjectBuffer = Buffer::createStorageBuffer(m_context, sizeof(SdfShadowObjectGpu), &dummyObject);
        m_fallbackSdfShadowValueBuffer = Buffer::createStorageBuffer(m_context, sizeof(float), &dummyValue);

        m_sceneShadowUboBuffer = m_fallbackSceneShadowUbo->getBuffer();
        m_sceneShadowUboRange = sizeof(SceneShadowUbo);
        m_sdfShadowObjectBuffer = m_fallbackSdfShadowObjectBuffer->getBuffer();
        m_sdfShadowValueBuffer = m_fallbackSdfShadowValueBuffer->getBuffer();
    }

    {
        m_fallbackSkyboxCubemap = std::make_shared<Image>(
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
        );

        if (m_fallbackSkyboxCubemap) {
            m_fallbackSkyboxCubemap->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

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
                m_fallbackSkyboxCubemap->getImage(),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                &clear,
                1,
                &range
            );
            m_context.endSingleTimeCommands(commandBuffer);

            m_fallbackSkyboxCubemap->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        if (m_fallbackSkyboxCubemap) {
            m_skyboxCubemap = m_fallbackSkyboxCubemap;
        }
    }

    createDescriptorPool();
    createDescriptorSetLayouts();
    createPipelineLayouts();
    createRenderPasses();
    createUniformBuffers();
    createImages();
    createFramebuffers();
    createPipelines();
    createDescriptorSets();
}

ScreenSpaceFluidRenderer::~ScreenSpaceFluidRenderer() {
    m_causticsPointsPipeline.reset();
    m_causticsPhotonsPipeline.reset();
    m_causticsMaskPipeline.reset();
    m_roiPipeline.reset();
    m_compositeClearPipeline.reset();
    m_compositePipeline.reset();
    m_thicknessFilterPipelineY.reset();
    m_thicknessFilterPipelineX.reset();
    m_filterPipelineY.reset();
    m_filterPipelineX.reset();
    m_depthThicknessPipelineAniso.reset();
    m_depthThicknessPipeline.reset();
    m_thicknessPipeline.reset();
    m_depthPipeline.reset();

    destroyFramebuffers();
    destroyRenderPasses();

    destroyPipelineLayouts();

    m_compositeSetLayout.reset();
    m_causticsMaskSetLayout.reset();
    m_causticsPhotonsSetLayout.reset();
    m_causticsPointsSetLayout.reset();
    m_thicknessFilterSetLayout.reset();
    m_filterSetLayout.reset();
    m_particleSetLayout.reset();
    m_roiSetLayout.reset();
    m_descriptorPool.reset();

    m_causticsFramebuffers.clear();
    m_causticsImages.clear();
    m_causticsPhotonBuffers.clear();
    m_causticsMaskImages.clear();
    m_filteredThicknessImages.clear();
    m_filteredThicknessTmpImages.clear();
    m_filteredDepthImages.clear();
    m_filteredTmpImages.clear();
    m_thicknessImages.clear();
    m_depthImages.clear();

    m_uniformBuffers.clear();
    m_lightsBuffers.clear();
    m_roiBuffers.clear();
    m_roiReadbackBuffers.clear();
    m_roiDescriptorSets.clear();
    m_roiSsfrRects.clear();
    m_roiSwapRects.clear();
    m_roiValid.clear();
    m_fallbackSceneColorImage.reset();
    m_fallbackSceneDepthImage.reset();
    m_fallbackCausticsImage.reset();
    m_fallbackSkyboxCubemap.reset();
    m_depthSampler.reset();
    m_sampler.reset();
    m_skyboxCubemap.reset();
}

void ScreenSpaceFluidRenderer::recreate(VkRenderPass swapchainRenderPass, VkExtent2D extent, VkSampleCountFlagBits msaaSamples) {
    const bool sizeChanged = (extent.width != m_extent.width) || (extent.height != m_extent.height);
    const bool passChanged = (swapchainRenderPass != m_swapchainRenderPass);
    const bool msaaChanged = (msaaSamples != m_msaaSamples);

    if (!sizeChanged && !passChanged && !msaaChanged) return;

    vkDeviceWaitIdle(m_context.getDevice());

    m_swapchainRenderPass = swapchainRenderPass;
    m_extent = extent;
    m_msaaSamples = msaaSamples;
    m_ssfrExtent = {
        std::max(1u, (m_extent.width + m_resolutionDivisor - 1) / m_resolutionDivisor),
        std::max(1u, (m_extent.height + m_resolutionDivisor - 1) / m_resolutionDivisor)
    };

    if (sizeChanged) {
        destroyFramebuffers();
        m_causticsFramebuffers.clear();
        m_causticsImages.clear();
        m_causticsPhotonBuffers.clear();
        m_causticsMaskImages.clear();
        m_filteredThicknessImages.clear();
        m_filteredThicknessTmpImages.clear();
        m_filteredDepthImages.clear();
        m_filteredTmpImages.clear();
        m_thicknessImages.clear();
        m_depthImages.clear();
        createImages();
        createFramebuffers();
        createDescriptorSets();

        for (size_t i = 0; i < m_roiValid.size(); i++) {
            m_roiValid[i] = 0;
            if (i < m_roiSsfrRects.size()) {
                m_roiSsfrRects[i].offset = {0, 0};
                m_roiSsfrRects[i].extent = m_ssfrExtent;
            }
            if (i < m_roiSwapRects.size()) {
                m_roiSwapRects[i].offset = {0, 0};
                m_roiSwapRects[i].extent = m_extent;
            }
            if (i < m_roiDebug.size()) {
                m_roiDebug[i] = RoiDebugInfo{};
            }
        }
    }

    if (passChanged || msaaChanged) {
        m_compositeClearPipeline.reset();
        m_compositePipeline.reset();
        createPipelines();
    }
}

void ScreenSpaceFluidRenderer::setSceneColor(VkImageView sceneColorView, VkSampler sceneColorSampler, VkImageLayout sceneColorLayout) {
    if (sceneColorView != VK_NULL_HANDLE && sceneColorSampler != VK_NULL_HANDLE) {
        m_sceneColorView = sceneColorView;
        m_sceneColorSampler = sceneColorSampler;
        m_sceneColorLayout = sceneColorLayout;
    } else if (m_fallbackSceneColorImage) {
        m_sceneColorView = m_fallbackSceneColorImage->getImageView();
        m_sceneColorSampler = m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE;
        m_sceneColorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    vkDeviceWaitIdle(m_context.getDevice());
    createDescriptorSets();
}

void ScreenSpaceFluidRenderer::setSkyboxCubemap(std::shared_ptr<Image> cubemap) {
    if (cubemap) {
        m_skyboxCubemap = std::move(cubemap);
    } else if (m_fallbackSkyboxCubemap) {
        m_skyboxCubemap = m_fallbackSkyboxCubemap;
    }

    vkDeviceWaitIdle(m_context.getDevice());
    createDescriptorSets();
}

void ScreenSpaceFluidRenderer::setSceneDepth(VkImageView sceneDepthView, VkSampler sceneDepthSampler, VkImageLayout sceneDepthLayout) {
    if (sceneDepthView != VK_NULL_HANDLE && sceneDepthSampler != VK_NULL_HANDLE) {
        m_sceneDepthView = sceneDepthView;
        m_sceneDepthSampler = sceneDepthSampler;
        m_sceneDepthLayout = sceneDepthLayout;
    } else if (m_fallbackSceneDepthImage) {
        m_sceneDepthView = m_fallbackSceneDepthImage->getImageView();
        m_sceneDepthSampler = m_depthSampler ? m_depthSampler->getSampler() : (m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE);
        m_sceneDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    vkDeviceWaitIdle(m_context.getDevice());
    createDescriptorSets();
}

void ScreenSpaceFluidRenderer::setSceneShadowResources(
    VkBuffer sceneShadowUboBuffer,
    VkDeviceSize sceneShadowUboRange,
    VkBuffer shadowObjectBuffer,
    VkBuffer shadowValueBuffer,
    VkImageView shadowMapView,
    VkSampler shadowMapSampler,
    VkImageLayout shadowMapLayout) {
    m_sceneShadowUboBuffer = sceneShadowUboBuffer != VK_NULL_HANDLE
        ? sceneShadowUboBuffer
        : (m_fallbackSceneShadowUbo ? m_fallbackSceneShadowUbo->getBuffer() : VK_NULL_HANDLE);
    m_sceneShadowUboRange = (sceneShadowUboBuffer != VK_NULL_HANDLE && sceneShadowUboRange > 0)
        ? sceneShadowUboRange
        : sizeof(SceneShadowUbo);
    m_sdfShadowObjectBuffer = shadowObjectBuffer != VK_NULL_HANDLE
        ? shadowObjectBuffer
        : (m_fallbackSdfShadowObjectBuffer ? m_fallbackSdfShadowObjectBuffer->getBuffer() : VK_NULL_HANDLE);
    m_sdfShadowValueBuffer = shadowValueBuffer != VK_NULL_HANDLE
        ? shadowValueBuffer
        : (m_fallbackSdfShadowValueBuffer ? m_fallbackSdfShadowValueBuffer->getBuffer() : VK_NULL_HANDLE);
    m_shadowMapView = shadowMapView != VK_NULL_HANDLE
        ? shadowMapView
        : (m_fallbackSceneDepthImage ? m_fallbackSceneDepthImage->getImageView() : VK_NULL_HANDLE);
    m_shadowMapSampler = shadowMapSampler != VK_NULL_HANDLE
        ? shadowMapSampler
        : (m_depthSampler ? m_depthSampler->getSampler() : (m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE));
    m_shadowMapLayout = shadowMapView != VK_NULL_HANDLE ? shadowMapLayout : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    vkDeviceWaitIdle(m_context.getDevice());
    createDescriptorSets();
}

void ScreenSpaceFluidRenderer::setCausticsTexture(VkImageView causticsView, VkSampler causticsSampler, VkImageLayout causticsLayout) {
    if (causticsView != VK_NULL_HANDLE && causticsSampler != VK_NULL_HANDLE) {
        m_causticsView = causticsView;
        m_causticsSampler = causticsSampler;
        m_causticsLayout = causticsLayout;
        m_externalCausticsViews.assign(MAX_FRAMES_IN_FLIGHT, causticsView);
        m_useExternalCausticsTexture = true;
    } else if (m_fallbackCausticsImage) {
        m_causticsView = m_fallbackCausticsImage->getImageView();
        m_causticsSampler = m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE;
        m_causticsLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        m_externalCausticsViews.clear();
        m_useExternalCausticsTexture = false;
    }

    vkDeviceWaitIdle(m_context.getDevice());
    createDescriptorSets();
}

void ScreenSpaceFluidRenderer::setCausticsTextures(
    const std::vector<VkImageView>& causticsViews,
    VkSampler causticsSampler,
    VkImageLayout causticsLayout) {
    m_externalCausticsViews = causticsViews;
    m_causticsSampler = causticsSampler;
    m_causticsLayout = causticsLayout;
    m_useExternalCausticsTexture = (causticsSampler != VK_NULL_HANDLE && !m_externalCausticsViews.empty());

    if (!m_useExternalCausticsTexture && m_fallbackCausticsImage) {
        m_causticsView = m_fallbackCausticsImage->getImageView();
        m_causticsSampler = m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE;
        m_causticsLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    } else if (!m_externalCausticsViews.empty()) {
        m_causticsView = m_externalCausticsViews[0];
    }

    vkDeviceWaitIdle(m_context.getDevice());
    createDescriptorSets();
}

void ScreenSpaceFluidRenderer::setCausticsPhotonBuffers(
    const std::vector<VkBuffer>& photonBuffers,
    VkExtent2D photonExtent) {
    m_externalCausticsPhotonBuffers = photonBuffers;
    m_externalCausticsPhotonExtent = photonExtent;
    m_useExternalCausticsPhotonBuffers = !m_externalCausticsPhotonBuffers.empty();

    vkDeviceWaitIdle(m_context.getDevice());
    createDescriptorSets();
}

VkImageView ScreenSpaceFluidRenderer::getGeneratedCausticsView(uint32_t frameIndex) const {
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (idx < m_causticsImages.size() && m_causticsImages[idx]) {
        return m_causticsImages[idx]->getImageView();
    }
    return VK_NULL_HANDLE;
}

VkSampler ScreenSpaceFluidRenderer::getGeneratedCausticsSampler() const {
    return m_sampler ? m_sampler->getSampler() : VK_NULL_HANDLE;
}

VkImageLayout ScreenSpaceFluidRenderer::getGeneratedCausticsLayout() const {
    return VK_IMAGE_LAYOUT_GENERAL;
}

VkBuffer ScreenSpaceFluidRenderer::getGeneratedCausticsPhotonBuffer(uint32_t frameIndex) const {
    const uint32_t idx = frameIndex % MAX_FRAMES_IN_FLIGHT;
    if (idx < m_causticsPhotonBuffers.size() && m_causticsPhotonBuffers[idx]) {
        return m_causticsPhotonBuffers[idx]->getBuffer();
    }
    return VK_NULL_HANDLE;
}

VkExtent2D ScreenSpaceFluidRenderer::getGeneratedCausticsPhotonExtent() const {
    return m_ssfrExtent;
}

} // namespace vkgltf
