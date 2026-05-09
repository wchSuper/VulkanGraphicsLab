#include "App/Application.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <thread>

namespace vkgltf {

void Application::applyImGuiTheme() {
    const int preset = std::clamp(m_imguiThemePreset, 0, 5);
    if (preset == 1) {
        ImGui::StyleColorsLight();
    } else if (preset == 2) {
        ImGui::StyleColorsClassic();
    } else {
        ImGui::StyleColorsDark();
    }

    ImGuiStyle& style = ImGui::GetStyle();
    const bool compact = m_imguiCompactMode;
    style.WindowRounding = 10.0f;
    style.ChildRounding = 10.0f;
    style.FrameRounding = 8.0f;
    style.PopupRounding = 10.0f;
    style.ScrollbarRounding = 10.0f;
    style.GrabRounding = 8.0f;
    style.TabRounding = 8.0f;
    style.WindowPadding = compact ? ImVec2(10.0f, 8.0f) : ImVec2(12.0f, 10.0f);
    style.FramePadding = compact ? ImVec2(9.0f, 5.0f) : ImVec2(10.0f, 6.0f);
    style.ItemSpacing = compact ? ImVec2(9.0f, 6.0f) : ImVec2(10.0f, 8.0f);
    style.ItemInnerSpacing = compact ? ImVec2(7.0f, 5.0f) : ImVec2(8.0f, 6.0f);
    style.ScrollbarSize = compact ? 12.0f : 14.0f;
    style.GrabMinSize = compact ? 10.0f : 12.0f;
    style.WindowBorderSize = 1.0f;
    style.FrameBorderSize = 1.0f;
    style.PopupBorderSize = 1.0f;
    style.DisabledAlpha = 0.55f;
    style.WindowTitleAlign = ImVec2(0.0f, 0.5f);

    m_imguiBaseStyle = std::make_unique<ImGuiStyle>(style);
    applyImGuiDpiScale(m_imguiDpiScale, false);
}

void Application::applyPendingImGuiDpiScale() {
    if (!m_pendingImGuiDpiApply) {
        return;
    }

    const float scale = std::clamp(m_pendingImGuiDpiScale, 0.5f, 3.0f);
    m_imguiDpiScale = scale;

    if (!m_imguiBaseStyle) {
        m_imguiBaseStyle = std::make_unique<ImGuiStyle>(ImGui::GetStyle());
    }

    ImGuiStyle& style = ImGui::GetStyle();
    style = *m_imguiBaseStyle;
    style.ScaleAllSizes(scale);

    ImGuiIO& io = ImGui::GetIO();
    io.FontGlobalScale = 1.0f;
    io.Fonts->Clear();
    io.Fonts->TexDesiredWidth = 2048;

    ImFontConfig cfg{};
    cfg.SizePixels = std::max(8.0f, m_imguiBaseFontSize * scale);
    cfg.OversampleH = 8;
    cfg.OversampleV = 4;
    cfg.PixelSnapH = false;

    std::filesystem::path fontPath;
    const std::array<std::filesystem::path, 4> fontCandidates{
        std::filesystem::path("3rdparty/imgui/misc/fonts/Roboto-Medium.ttf"),
        std::filesystem::path("3rdparty/imgui/misc/fonts/Karla-Regular.ttf"),
        std::filesystem::path("3rdparty/imgui/misc/fonts/DroidSans.ttf"),
        std::filesystem::path("3rdparty/imgui/misc/fonts/Cousine-Regular.ttf")
    };
    for (const auto& candidate : fontCandidates) {
        std::error_code ec;
        std::filesystem::path cur = std::filesystem::current_path(ec);
        for (int i = 0; !ec && i < 10; ++i) {
            const std::filesystem::path p = cur / candidate;
            if (std::filesystem::exists(p, ec)) {
                fontPath = p;
                break;
            }
            ec.clear();
            if (!cur.has_parent_path()) {
                break;
            }
            const std::filesystem::path parent = cur.parent_path();
            if (parent == cur) {
                break;
            }
            cur = parent;
        }
        if (!fontPath.empty()) {
            break;
        }
    }

    ImFont* font = nullptr;
    if (!fontPath.empty()) {
        font = io.Fonts->AddFontFromFileTTF(fontPath.string().c_str(), cfg.SizePixels, &cfg);
    }
    if (!font) {
        font = io.Fonts->AddFontDefault(&cfg);
    }
    io.FontDefault = font;

    m_pendingImGuiFontRebuild = true;
    m_pendingImGuiDpiApply = false;
}

void Application::applyImGuiDpiScale(float scale, bool rebuildFonts) {
    scale = std::clamp(scale, 0.5f, 3.0f);
    m_imguiDpiScale = scale;

    if (rebuildFonts) {
        m_pendingImGuiDpiScale = scale;
        m_pendingImGuiDpiApply = true;
        return;
    }

    if (!m_imguiBaseStyle) {
        m_imguiBaseStyle = std::make_unique<ImGuiStyle>(ImGui::GetStyle());
    }

    ImGuiStyle& style = ImGui::GetStyle();
    style = *m_imguiBaseStyle;
    style.ScaleAllSizes(scale);

    ImGuiIO& io = ImGui::GetIO();
    io.FontGlobalScale = 1.0f;
}

void Application::updateImGuiDpiScale() {
    if (!m_autoUiDpiScale || !m_window) {
        return;
    }

    float xscale = 1.0f;
    float yscale = 1.0f;
    glfwGetWindowContentScale(m_window->getHandle(), &xscale, &yscale);
    const float contentScale = std::max(0.5f, 0.5f * (xscale + yscale));
    const VkExtent2D extent = m_window->getExtent();
    const float widthScale = extent.width > 0 ? static_cast<float>(extent.width) / 1920.0f : 1.0f;
    const float heightScale = extent.height > 0 ? static_cast<float>(extent.height) / 1080.0f : 1.0f;
    const float resolutionScale = std::clamp(std::max(widthScale, heightScale), 1.0f, 3.0f);
    const float scale = std::clamp(std::max(contentScale, resolutionScale), 0.5f, 3.0f);

    if (std::abs(scale - m_imguiDpiScale) < 0.01f) {
        return;
    }

    applyImGuiDpiScale(scale, true);
}

Application::Application(uint32_t width, uint32_t height, const std::string& title) {
    m_windowTitle = title;
    m_window = std::make_unique<Window>(width, height, title);
    loadUserSettings();
    initVulkan();
    initImGui();
    setupCallbacks();

    if (m_skyboxUseDefault) {
        try {
            applyDefaultSkyboxPreset(false);
            m_pendingStartupDefaultSkyboxLoad = true;
            m_pendingStartupDefaultSkyboxDelayFrames = 8u;
            m_pendingStartupDefaultSkyboxQueued = false;
        } catch (const std::exception& e) {
            m_skyboxError = e.what();
            m_skyboxUseDefault = false;
        }
    } else if (!queueManualSkyboxLoad()) {
        m_skyboxError.clear();
        try {
            applyDefaultSkyboxPreset(false);
            m_pendingStartupDefaultSkyboxLoad = true;
            m_pendingStartupDefaultSkyboxDelayFrames = 8u;
            m_pendingStartupDefaultSkyboxQueued = false;
            m_skyboxUseDefault = true;
        } catch (const std::exception& e) {
            m_skyboxError = e.what();
        }
    }

    m_camera.setPerspectiveProjection(glm::radians(45.0f), m_window->getAspectRatio(), 0.1f, 1000.0f);
    m_cameraController.setDistance(5.0f);
    m_cameraController.update(m_camera);
    updateAutoPerformanceSettings();
}

Application::~Application() {
    if (m_asyncImportFuture.valid()) {
        try {
            m_asyncImportFuture.get();
        } catch (...) {
        }
    }

    if (m_context) {
        m_context->waitIdle();
    }

    if (m_context && m_sdfGpuJob.commandBuffer != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(m_context->getDevice(), m_context->getCommandPool(), 1, &m_sdfGpuJob.commandBuffer);
        m_sdfGpuJob.commandBuffer = VK_NULL_HANDLE;
    }
    if (m_context && m_sdfGpuJob.fence != VK_NULL_HANDLE) {
        vkDestroyFence(m_context->getDevice(), m_sdfGpuJob.fence, nullptr);
        m_sdfGpuJob.fence = VK_NULL_HANDLE;
    }
    if (m_context && m_sdfGpuJob.pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context->getDevice(), m_sdfGpuJob.pipelineLayout, nullptr);
        m_sdfGpuJob.pipelineLayout = VK_NULL_HANDLE;
    }
    m_sdfGpuJob.pipeline.reset();
    m_sdfGpuJob.descriptorPool.reset();
    m_sdfGpuJob.setLayout.reset();
    m_sdfGpuJob.paramsUbo.reset();
    m_sdfGpuJob.triBuffer.reset();
    m_sdfGpuJob.countsBuffer.reset();
    m_sdfGpuJob.countsReadback.reset();

    destroySdfBoundsResources();
    destroyPresentResources();
    destroyOffscreenResources();
    destroyShadowMapResources();
    destroyGpuProfilerResources();

    m_simulationPipeline.reset();
    m_screenSpaceFluidRenderer.reset();
    m_lightSpaceCausticsRenderer.reset();
    m_fluidParticleRenderer.reset();
    m_internalFluidParticleRenderer.reset();
    m_foamParticleRenderer.reset();
    m_marchingCubesFluidRenderer.reset();
    m_rayTracingRenderer.reset();
    m_rayTracingCompute.reset();
    m_skyboxRenderer.reset();
    m_pbrRenderer.reset();
    m_scene.reset();

    if (m_imguiFontsUploaded) {
        ImGui_ImplVulkan_DestroyFontsTexture();
        m_imguiFontsUploaded = false;
    }
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    if (m_context && m_imguiPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_context->getDevice(), m_imguiPool, nullptr);
        m_imguiPool = VK_NULL_HANDLE;
    }

    m_swapChain.reset();

    if (m_context) {
        for (size_t i = 0; i < m_imageAvailableSemaphores.size(); i++) {
            if (m_imageAvailableSemaphores[i] != VK_NULL_HANDLE) {
                vkDestroySemaphore(m_context->getDevice(), m_imageAvailableSemaphores[i], nullptr);
            }
        }
        for (size_t i = 0; i < m_inFlightFences.size(); i++) {
            if (m_inFlightFences[i] != VK_NULL_HANDLE) {
                vkDestroyFence(m_context->getDevice(), m_inFlightFences[i], nullptr);
            }
        }
        for (VkSemaphore semaphore : m_renderFinishedSemaphores) {
            if (semaphore != VK_NULL_HANDLE) {
                vkDestroySemaphore(m_context->getDevice(), semaphore, nullptr);
            }
        }
    }
}

void Application::initVulkan() {
    m_context = std::make_unique<VulkanContext>(*m_window, true, true);
    const VkSampleCountFlagBits msaaSamples = m_msaaEnabled ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
    m_swapChain = std::make_shared<SwapChain>(*m_context, m_window->getExtent(), msaaSamples, m_preferImmediatePresentMode);

    createOffscreenResources();

    const VkSampleCountFlagBits offscreenSamples = m_swapChain->getMsaaSamples();
    const VkSampleCountFlagBits compositeSamples = VK_SAMPLE_COUNT_1_BIT;

    m_scene = std::make_unique<Scene>(*m_context);
    m_pbrRenderer = std::make_unique<PBRRenderer>(*m_context, m_offscreenSceneRenderPass, m_offscreenCompositeRenderPass, m_swapChain->getExtent(), offscreenSamples);
    m_skyboxRenderer = std::make_unique<SkyboxRenderer>(*m_context, m_offscreenSceneRenderPass, m_swapChain->getExtent(), offscreenSamples);
    if (m_skyboxRenderer) {
        m_skyboxRenderer->setFlipVertical(m_skyboxFlipVertical);
    }

    if (m_context->isRayTracingSupported()) {
        m_rayTracingRenderer = std::make_unique<RayTracingRenderer>(*m_context, m_swapChain->getExtent().width, m_swapChain->getExtent().height, m_swapChain->getRenderPass(), m_swapChain->getMsaaSamples());
        if (m_rayTracingRenderer) {
            m_rayTracingRenderer->setMaxBounces(static_cast<uint32_t>(m_rtMaxBounces));
            m_rayTracingRenderer->setSamplesPerPixel(static_cast<uint32_t>(m_rtSamplesPerPixel));
        }
    } else {
        m_rayTracingCompute = std::make_unique<RayTracingCompute>(*m_context, m_swapChain->getExtent().width, m_swapChain->getExtent().height, m_swapChain->getRenderPass(), m_swapChain->getMsaaSamples());
        if (m_rayTracingCompute) {
            m_rayTracingCompute->setMaxBounces(m_rtMaxBounces);
            m_rayTracingCompute->setSamplesPerPixel(m_rtSamplesPerPixel);
        }
    }

    m_screenSpaceFluidRenderer = std::make_unique<ScreenSpaceFluidRenderer>(*m_context, m_offscreenCompositeRenderPass, m_swapChain->getExtent(), compositeSamples);
    const VkExtent2D swapExtent = m_swapChain ? m_swapChain->getExtent() : VkExtent2D{1u, 1u};
    const VkExtent2D lightSpaceExtent{std::max(1u, swapExtent.width), std::max(1u, swapExtent.height)};
    m_lightSpaceCausticsRenderer = std::make_unique<ScreenSpaceFluidRenderer>(*m_context, m_offscreenCompositeRenderPass, lightSpaceExtent, compositeSamples);
    m_marchingCubesFluidRenderer = std::make_unique<MarchingCubesFluidRenderer>(*m_context, m_offscreenCompositeRenderPass, m_swapChain->getExtent(), compositeSamples);
    m_marchingCubesFluidRenderer->setGridResolution(m_mcGridResolution);
    m_fluidParticleRenderer = std::make_unique<FluidParticleRenderer>(*m_context, m_offscreenCompositeRenderPass, m_swapChain->getExtent(), compositeSamples);
    m_internalFluidParticleRenderer = std::make_unique<FluidParticleRenderer>(*m_context, m_offscreenSceneRenderPass, m_swapChain->getExtent(), offscreenSamples);
    m_foamParticleRenderer = std::make_unique<FluidParticleRenderer>(*m_context, m_offscreenCompositeRenderPass, m_swapChain->getExtent(), compositeSamples);

    if (m_fluidParticleRenderer) {
        m_fluidParticleRenderer->setRenderStyle(FluidParticleRenderer::RenderStyle::SphereImpostor);
    }
    if (m_internalFluidParticleRenderer) {
        m_internalFluidParticleRenderer->setRenderStyle(FluidParticleRenderer::RenderStyle::SphereImpostor);
    }
    if (m_foamParticleRenderer) {
        m_foamParticleRenderer->setRenderStyle(FluidParticleRenderer::RenderStyle::SoftSprite);
    }

    if (m_screenSpaceFluidRenderer && m_offscreenSceneColor && m_offscreenSampler) {
        m_screenSpaceFluidRenderer->setSceneColor(m_offscreenSceneColor->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (m_marchingCubesFluidRenderer && m_offscreenSceneColor && m_offscreenSampler) {
        m_marchingCubesFluidRenderer->setSceneColor(m_offscreenSceneColor->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (m_screenSpaceFluidRenderer && m_offscreenSceneDepthCopy && m_offscreenSampler) {
        m_screenSpaceFluidRenderer->setSceneDepth(m_offscreenSceneDepthCopy->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (m_marchingCubesFluidRenderer && m_offscreenSceneDepthCopy && m_offscreenSampler) {
        m_marchingCubesFluidRenderer->setSceneDepth(m_offscreenSceneDepthCopy->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    syncLightSpaceCausticsResources();
    syncLightSpaceCausticsSettings();

    if (m_pbrRenderer && m_offscreenSceneColor && m_offscreenSampler) {
        m_pbrRenderer->setGlassSceneColor(m_offscreenSceneColor->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (m_pbrRenderer && m_offscreenSceneDepthCopy && m_offscreenSampler) {
        m_pbrRenderer->setGlassSceneDepth(m_offscreenSceneDepthCopy->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    createPresentResources();
    if (m_screenSpaceFluidRenderer) {
        m_screenSpaceFluidRenderer->setSceneShadowResources(
            m_sceneShadowUbo ? m_sceneShadowUbo->getBuffer() : VK_NULL_HANDLE,
            sizeof(SceneShadowUbo),
            m_sdfShadowObjectBuffer ? m_sdfShadowObjectBuffer->getBuffer() : VK_NULL_HANDLE,
            m_sdfShadowValueBuffer ? m_sdfShadowValueBuffer->getBuffer() : VK_NULL_HANDLE,
            m_shadowMapImage ? m_shadowMapImage->getImageView() : VK_NULL_HANDLE,
            m_shadowMapSampler ? m_shadowMapSampler->getSampler() : VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
    }
    createSdfBoundsResources();
    m_simulationPipeline = std::make_unique<SimulationPipeline>(*m_context);
    createCommandBuffers();
    createSyncObjects();
    createGpuProfilerResources();
}

void Application::initImGui() {
    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000}
    };

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = 1000;
    poolInfo.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes));
    poolInfo.pPoolSizes = poolSizes;
    VK_CHECK(vkCreateDescriptorPool(m_context->getDevice(), &poolInfo, nullptr, &m_imguiPool));

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigWindowsResizeFromEdges = true;

    applyImGuiTheme();
    updateImGuiDpiScale();
    applyPendingImGuiDpiScale();
    m_pendingImGuiFontRebuild = false;

    ImGui_ImplGlfw_InitForVulkan(m_window->getHandle(), true);

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = m_context->getInstance();
    initInfo.PhysicalDevice = m_context->getPhysicalDevice();
    initInfo.Device = m_context->getDevice();
    initInfo.QueueFamily = m_context->getQueueFamilyIndices().graphicsFamily.value();
    initInfo.Queue = m_context->getGraphicsQueue();
    initInfo.PipelineCache = VK_NULL_HANDLE;
    initInfo.DescriptorPool = m_imguiPool;
    initInfo.Subpass = 0;
    initInfo.MinImageCount = 2;
    initInfo.ImageCount = static_cast<uint32_t>(m_swapChain->getImageCount());
    initInfo.MSAASamples = m_swapChain->getMsaaSamples();
    initInfo.RenderPass = m_swapChain->getRenderPass();
    ImGui_ImplVulkan_Init(&initInfo);
    ImGui_ImplVulkan_CreateFontsTexture();
    m_imguiFontsUploaded = true;
}

void Application::createCommandBuffers() {
    m_commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = m_context->getCommandPool();
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = static_cast<uint32_t>(m_commandBuffers.size());

    VK_CHECK(vkAllocateCommandBuffers(m_context->getDevice(), &allocInfo, m_commandBuffers.data()));
}

void Application::createSyncObjects() {
    m_imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
    m_inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);
    m_renderFinishedSemaphores.resize(m_swapChain->getImageCount());
    m_imagesInFlight.assign(m_swapChain->getImageCount(), VK_NULL_HANDLE);

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        VK_CHECK(vkCreateSemaphore(m_context->getDevice(), &semaphoreInfo, nullptr, &m_imageAvailableSemaphores[i]));
        VK_CHECK(vkCreateFence(m_context->getDevice(), &fenceInfo, nullptr, &m_inFlightFences[i]));
    }
    for (size_t i = 0; i < m_renderFinishedSemaphores.size(); i++) {
        VK_CHECK(vkCreateSemaphore(m_context->getDevice(), &semaphoreInfo, nullptr, &m_renderFinishedSemaphores[i]));
    }
}

void Application::destroySdfBoundsResources() {
    if (!m_context) {
        return;
    }

    VkDevice device = m_context->getDevice();
    m_sdfBoundsPipeline.reset();
    if (m_sdfBoundsPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, m_sdfBoundsPipelineLayout, nullptr);
        m_sdfBoundsPipelineLayout = VK_NULL_HANDLE;
    }
}

void Application::createSdfBoundsResources() {
    destroySdfBoundsResources();
    if (!m_context || !m_swapChain) {
        return;
    }
    if (m_offscreenSceneRenderPass == VK_NULL_HANDLE) {
        return;
    }

    VkDevice device = m_context->getDevice();

    struct PC {
        glm::mat4 mvp;
        glm::vec4 bmin;
        glm::vec4 bmax;
        glm::vec4 color;
    };

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    push.offset = 0;
    push.size = static_cast<uint32_t>(sizeof(PC));

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 0;
    layoutInfo.pSetLayouts = nullptr;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &push;

    VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_sdfBoundsPipelineLayout));

    PipelineConfigInfo cfg{};
    Pipeline::defaultPipelineConfigInfo(cfg);
    cfg.multisampleInfo.rasterizationSamples = m_swapChain->getMsaaSamples();
    cfg.renderPass = m_offscreenSceneRenderPass;
    cfg.pipelineLayout = m_sdfBoundsPipelineLayout;
    cfg.bindingDescriptions.clear();
    cfg.attributeDescriptions.clear();
    cfg.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    cfg.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    cfg.depthStencilInfo.depthTestEnable = VK_FALSE;
    cfg.depthStencilInfo.depthWriteEnable = VK_FALSE;
    Pipeline::enableAlphaBlending(cfg);

    m_sdfBoundsPipeline = std::make_unique<Pipeline>(
        *m_context,
        "shaders/debug/sdf_bounds.vert.spv",
        "shaders/debug/sdf_bounds.frag.spv",
        cfg
    );
}

void Application::recreateSwapChain() {
    auto extent = m_window->getExtent();
    while (extent.width == 0 || extent.height == 0) {
        extent = m_window->getExtent();
        glfwWaitEvents();
    }

    m_context->waitIdle();
    destroySdfBoundsResources();

    const VkSampleCountFlagBits msaaSamples = m_msaaEnabled ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
    auto oldSwapChain = m_swapChain;
    m_swapChain = std::make_shared<SwapChain>(*m_context, extent, oldSwapChain, msaaSamples, m_preferImmediatePresentMode);

    createOffscreenResources();

    createPresentResources();

    const VkSampleCountFlagBits offscreenSamples = m_swapChain->getMsaaSamples();
    const VkSampleCountFlagBits compositeSamples = VK_SAMPLE_COUNT_1_BIT;

    if (m_pbrRenderer) {
        m_pbrRenderer->recreatePipeline(m_offscreenSceneRenderPass, m_offscreenCompositeRenderPass, extent, offscreenSamples);
    }
    if (m_rayTracingRenderer) {
        m_rayTracingRenderer->resize(extent.width, extent.height, m_swapChain->getRenderPass(), m_swapChain->getMsaaSamples());
    }
    if (m_rayTracingCompute) {
        m_rayTracingCompute->resize(extent.width, extent.height, m_swapChain->getRenderPass(), m_swapChain->getMsaaSamples());
    }
    if (m_screenSpaceFluidRenderer) {
        m_screenSpaceFluidRenderer->recreate(m_offscreenCompositeRenderPass, extent, compositeSamples);
    }
    if (m_lightSpaceCausticsRenderer) {
        const VkExtent2D lightSpaceExtent{std::max(1u, extent.width), std::max(1u, extent.height)};
        m_lightSpaceCausticsRenderer->recreate(m_offscreenCompositeRenderPass, lightSpaceExtent, compositeSamples);
        syncLightSpaceCausticsSettings();
        syncLightSpaceCausticsResources();
    }
    if (m_fluidParticleRenderer) {
        m_fluidParticleRenderer->recreatePipeline(m_offscreenCompositeRenderPass, extent, compositeSamples);
    }
    if (m_internalFluidParticleRenderer) {
        m_internalFluidParticleRenderer->recreatePipeline(m_offscreenSceneRenderPass, extent, offscreenSamples);
    }
    if (m_foamParticleRenderer) {
        m_foamParticleRenderer->recreatePipeline(m_offscreenCompositeRenderPass, extent, compositeSamples);
    }
    if (m_marchingCubesFluidRenderer) {
        m_marchingCubesFluidRenderer->recreatePipeline(m_offscreenCompositeRenderPass, extent, compositeSamples);
    }
    if (m_skyboxRenderer) {
        m_skyboxRenderer->recreatePipeline(m_offscreenSceneRenderPass, extent, offscreenSamples);
    }

    if (m_screenSpaceFluidRenderer && m_offscreenSceneColor && m_offscreenSampler) {
        m_screenSpaceFluidRenderer->setSceneColor(m_offscreenSceneColor->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (m_marchingCubesFluidRenderer && m_offscreenSceneColor && m_offscreenSampler) {
        m_marchingCubesFluidRenderer->setSceneColor(m_offscreenSceneColor->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (m_screenSpaceFluidRenderer && m_offscreenSceneDepthCopy && m_offscreenSampler) {
        m_screenSpaceFluidRenderer->setSceneDepth(m_offscreenSceneDepthCopy->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (m_marchingCubesFluidRenderer && m_offscreenSceneDepthCopy && m_offscreenSampler) {
        m_marchingCubesFluidRenderer->setSceneDepth(m_offscreenSceneDepthCopy->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    syncLightSpaceCausticsResources();
    syncLightSpaceCausticsSettings();

    if (m_screenSpaceFluidRenderer) {
        m_screenSpaceFluidRenderer->setSceneShadowResources(
            m_sceneShadowUbo ? m_sceneShadowUbo->getBuffer() : VK_NULL_HANDLE,
            sizeof(SceneShadowUbo),
            m_sdfShadowObjectBuffer ? m_sdfShadowObjectBuffer->getBuffer() : VK_NULL_HANDLE,
            m_sdfShadowValueBuffer ? m_sdfShadowValueBuffer->getBuffer() : VK_NULL_HANDLE,
            m_shadowMapImage ? m_shadowMapImage->getImageView() : VK_NULL_HANDLE,
            m_shadowMapSampler ? m_shadowMapSampler->getSampler() : VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
    }

    if (m_pbrRenderer && m_offscreenSceneColor && m_offscreenSampler) {
        m_pbrRenderer->setGlassSceneColor(m_offscreenSceneColor->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (m_pbrRenderer && m_offscreenSceneDepthCopy && m_offscreenSampler) {
        m_pbrRenderer->setGlassSceneDepth(m_offscreenSceneDepthCopy->getImageView(), m_offscreenSampler->getSampler(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    updatePresentDescriptorSets();

    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = m_context->getInstance();
    initInfo.PhysicalDevice = m_context->getPhysicalDevice();
    initInfo.Device = m_context->getDevice();
    initInfo.QueueFamily = m_context->getQueueFamilyIndices().graphicsFamily.value();
    initInfo.Queue = m_context->getGraphicsQueue();
    initInfo.PipelineCache = VK_NULL_HANDLE;
    initInfo.DescriptorPool = m_imguiPool;
    initInfo.Subpass = 0;
    initInfo.MinImageCount = 2;
    initInfo.ImageCount = static_cast<uint32_t>(m_swapChain->getImageCount());
    initInfo.MSAASamples = m_swapChain->getMsaaSamples();
    initInfo.RenderPass = m_swapChain->getRenderPass();
    ImGui_ImplVulkan_Init(&initInfo);
    ImGui_ImplVulkan_CreateFontsTexture();
    m_imguiFontsUploaded = true;

    for (VkSemaphore semaphore : m_renderFinishedSemaphores) {
        if (semaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(m_context->getDevice(), semaphore, nullptr);
        }
    }
    m_renderFinishedSemaphores.clear();
    m_renderFinishedSemaphores.resize(m_swapChain->getImageCount());

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    for (size_t i = 0; i < m_renderFinishedSemaphores.size(); i++) {
        VK_CHECK(vkCreateSemaphore(m_context->getDevice(), &semaphoreInfo, nullptr, &m_renderFinishedSemaphores[i]));
    }

    m_imagesInFlight.assign(m_swapChain->getImageCount(), VK_NULL_HANDLE);
    m_camera.setPerspectiveProjection(glm::radians(45.0f), m_swapChain->getAspectRatio(), 0.1f, 1000.0f);
    createSdfBoundsResources();
}

void Application::run() {
    const bool startShouldClose = m_window ? m_window->shouldClose() : true;
    std::cout << "[Application::run] start handle=" << (m_window ? m_window->getHandle() : nullptr)
              << " shouldClose=" << (startShouldClose ? 1 : 0) << std::endl;

    if (m_window && startShouldClose) {
        const char* desc = nullptr;
        const int err = glfwGetError(&desc);
        if (err != GLFW_NO_ERROR) {
            std::cout << "[Application::run] glfwGetError=" << err << (desc ? ": " : "") << (desc ? desc : "") << std::endl;
        }
        glfwSetWindowShouldClose(m_window->getHandle(), GLFW_FALSE);
    }

    while (!m_window->shouldClose()) {
        m_window->pollEvents();

        processPendingAsyncImport();

        const float currentTime = static_cast<float>(glfwGetTime());
        m_deltaTime = currentTime - m_lastFrameTime;
        m_lastFrameTime = currentTime;

        updateCamera(m_deltaTime);
        updateModelPhysics(m_deltaTime);
        updateSelectedModelTransform(m_deltaTime);
        if (m_simulationPipeline) {
            m_simulationPipeline->update(m_deltaTime);
        }
        if (m_scene) {
            m_scene->update(m_deltaTime);
        }

        drawFrame();
    }

    std::cout << "[Application::run] leaving main loop." << std::endl;
    m_context->waitIdle();
}

void Application::loadScene1Preset() {
    const std::filesystem::path configPath = std::filesystem::path("assets") / "scene1" / "scene1.json";
    if (!std::filesystem::exists(configPath)) {
        std::cerr << "Scene 1 config not found: assets/scene1/scene1.json" << std::endl;
        return;
    }

    loadScenePreset(configPath.string());
}

} // namespace vkgltf
