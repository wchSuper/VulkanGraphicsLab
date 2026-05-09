#pragma once

#include "Core/Common.h"
#include "Core/Window.h"
#include "Core/VulkanContext.h"
#include "Core/SwapChain.h"
#include "Core/Descriptors.h"
#include "Renderer/Camera.h"
#include "Renderer/Scene.h"
#include "Renderer/PBRRenderer.h"
#include "Renderer/SkyboxRenderer.h"
#include "Renderer/RayTracing.h"
#include "Renderer/RayTracingCompute.h"
#include "Renderer/ScreenSpaceFluidRenderer.h"
#include "Renderer/FluidParticleRenderer.h"
#include "Renderer/MarchingCubesFluidRenderer.h"
#include "Renderer/SdfGenerator.h"
#include "Renderer/Voxelizer.h"
#include "Simulation/SimulationPipeline.h"

#include "Core/Pipeline.h"

#include <atomic>
#include <future>
#include <functional>
#include <optional>

struct ImGuiStyle;

namespace vkgltf {

 class Model;
 class Buffer;

enum class RenderMode {
    PBR,
    RayTracing
};

enum class FluidRenderMode {
    PointSprites,
    SSFR,
    SSFR_Clear,
    MarchingCubesSoftRT,
};

class Application {
public:
    Application(uint32_t width = 1920, uint32_t height = 1080, const std::string& title = "VulkanGraphicsLab");
    ~Application();

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    void run();
    void loadModel(const std::string& filepath);
    void loadScene1RockPreview();
    void loadScenePreset(const std::string& filepath);
    void loadScene1Preset();
    void loadScene2Preset();

private:
    Model* addLoadedModelToScene(std::unique_ptr<Model> model);
    void initVulkan();
    void initImGui();
    void mainLoop();
    void cleanup();

    void updateImGuiDpiScale();
    void applyImGuiDpiScale(float scale, bool rebuildFonts);
    void applyPendingImGuiDpiScale();
    void applyImGuiTheme();
    void updateAutoPerformanceSettings();
    static uint32_t chooseSsfrResolutionDivisor(VkExtent2D extent);
    void setRenderMode(RenderMode mode);
    void resetSceneToDefaultState();
    void queueModelLoad(const std::string& filepath);
    void queueScenePresetLoad(const std::string& filepath);
    void queueScene2PresetLoad();
    void processPendingScenePresetLoad();
    bool processPendingAsyncImport();
    void setupDefaultCornellBoxScene();
    void rebuildRayTracingScene();
    void clearModelRuntimeCaches(bool resetNaniteSettings);

    void loadUserSettings();
    void saveUserSettings();
    void applyDefaultSkyboxPreset(bool queueLoad);
    void cancelPendingStartupDefaultSkyboxWork();
    // Queue a load of the currently-configured manual skybox (either panorama or
    // 6 faces depending on m_skyboxManualIsPanorama). Returns false if the
    // configuration is incomplete (missing path / missing face). On success the
    // caller should set m_skyboxUseDefault = false and saveUserSettings().
    bool queueManualSkyboxLoad();

    float getModelMassSetting(const std::string& modelName, float fallback) const;
    void setModelMassSetting(const std::string& modelName, float mass, bool save);

    void createOffscreenResources();
    void destroyOffscreenResources();
    void renderMirrorReflectionPass(VkCommandBuffer commandBuffer, VkViewport viewport, VkRect2D scissor);
    void createPresentResources();
    void destroyPresentResources();

    void createSdfBoundsResources();
    void destroySdfBoundsResources();
    void updatePresentDescriptorSets();
    void rebuildSdfShadowBuffers();
    void updateSdfShadowState(const LightsUBO& lights);
    void updateSceneShadowState(const LightsUBO& lights);
    void syncLightSpaceCausticsResources();
    void syncLightSpaceCausticsSettings();
    void createShadowMapResources(VkFormat depthFormat);
    void destroyShadowMapResources();
    void recreateShadowMapPipeline();

    void createCommandBuffers();
    void createSyncObjects();
    void recreateSwapChain();

    void drawFrame();
    void recordCommandBuffer(VkCommandBuffer commandBuffer, uint32_t imageIndex);
    void renderImGui();
    enum class GpuProfileMarker : uint32_t {
        FrameStart = 0,
        AfterSimulation,
        AfterFluidPrepass,
        AfterShadowDepth,
        AfterLightCaustics,
        AfterMirrorReflection,
        AfterNanitePrepare,
        AfterMainScene,
        AfterDepthCopy,
        AfterCompositeSceneCopy,
        AfterCompositeFluid,
        AfterCompositeParticles,
        AfterCompositeGlass,
        AfterComposite,
        AfterPresentUi,
        Count
    };
    enum class CpuProfileMarker : uint32_t {
        FrameStart = 0,
        AfterScenePreset,
        AfterFrameUpdate,
        AfterFenceWait,
        AfterGpuReadback,
        AfterAcquire,
        AfterImageFenceWait,
        AfterPendingResourceUpdates,
        AfterCommandRecord,
        AfterQueueSubmit,
        AfterQueuePresent,
        AfterStartupWork,
        Count
    };
    enum class RecordCpuProfileMarker : uint32_t {
        FrameStart = 0,
        AfterSimulation,
        AfterFluidPrepass,
        AfterShadowDepth,
        AfterLightCaustics,
        AfterMirrorReflection,
        AfterNanitePrepare,
        AfterMainScene,
        AfterDepthCopy,
        AfterComposite,
        AfterPresentUi,
        AfterEndCommandBuffer,
        Count
    };
    void createGpuProfilerResources();
    void destroyGpuProfilerResources();
    void readGpuProfilerFrame(uint32_t frameIndex);
    void beginGpuProfilerFrame(VkCommandBuffer commandBuffer);
    void writeGpuProfilerMarker(VkCommandBuffer commandBuffer, GpuProfileMarker marker);
    void updateCamera(float deltaTime);
    void updateSelectedModelTransform(float deltaTime);
    void updateModelPhysics(float deltaTime);

    enum class ModelTransformMode;
    void beginModalTransform(ModelTransformMode mode);
    void confirmModalTransform();
    void cancelModalTransform();
    void toggleModalAxis(int axis);

    void setupCallbacks();
    void onKey(int key, int action, int mods);
    void onMouseButton(int button, int action, int mods);
    void onCursorPos(double xpos, double ypos);
    void onScroll(double xoffset, double yoffset);

    std::unique_ptr<Window> m_window;
    std::unique_ptr<VulkanContext> m_context;
    std::shared_ptr<SwapChain> m_swapChain;
    std::unique_ptr<Scene> m_scene;
    std::unique_ptr<PBRRenderer> m_pbrRenderer;
    std::unique_ptr<SkyboxRenderer> m_skyboxRenderer;
    std::unique_ptr<RayTracingRenderer> m_rayTracingRenderer;
    std::unique_ptr<RayTracingCompute> m_rayTracingCompute;
    std::unique_ptr<ScreenSpaceFluidRenderer> m_screenSpaceFluidRenderer;
    std::unique_ptr<ScreenSpaceFluidRenderer> m_lightSpaceCausticsRenderer;
    std::unique_ptr<FluidParticleRenderer> m_fluidParticleRenderer;
    std::unique_ptr<FluidParticleRenderer> m_internalFluidParticleRenderer;
    std::unique_ptr<FluidParticleRenderer> m_foamParticleRenderer;
    std::unique_ptr<MarchingCubesFluidRenderer> m_marchingCubesFluidRenderer;
    std::unique_ptr<SimulationPipeline> m_simulationPipeline;

    struct VoxelParticleGpu {
        glm::vec4 pos;
        glm::vec4 vel;
    };

    struct PendingVoxelize {
        bool pending = false;
        Model* model = nullptr;
        glm::ivec3 resolution{32, 32, 32};
        bool useCellSize = false;
        float voxelCellSize = 0.0f;
    } m_pendingVoxelize;

    struct SdfEntry {
        Model* model = nullptr;
        SdfVolume volume;
        std::vector<glm::vec3> surfaceSamples;
        glm::ivec3 surfaceSamplesResolution{0};
        size_t surfaceSamplesValueCount = 0;
        struct ShadowSettings {
            bool enabled = true;
            float strength = 1.0f;
            float softness = 8.0f;
            float normalBias = 0.015f;
        } shadow;
    };

    struct SdfShadowObjectGpu {
        glm::mat4 worldToLocal{1.0f};
        glm::vec4 gridMin{0.0f};
        glm::vec4 gridMax{0.0f};
        glm::vec4 cellSize{0.0f};
        glm::uvec4 resolutionAndBase{0u};
        glm::vec4 shadowParams{0.0f};
    };

    struct SdfShadowUbo {
        glm::mat4 invView{1.0f};
        glm::mat4 invProj{1.0f};
        glm::vec4 cameraPosAndStrength{0.0f};
        glm::vec4 lightDirAndMaxDistance{0.0f};
        glm::vec4 shadowParams0{0.0f};
        glm::uvec4 shadowParams1{0u};
    };

    enum class SceneShadowMode : uint32_t {
        None = 0,
        Sdf = 1,
        Pcf = 2,
        Pcss = 3,
    };

    struct SceneShadowUbo {
        glm::mat4 invView{1.0f};
        glm::mat4 invProj{1.0f};
        glm::mat4 lightViewProj{1.0f};
        glm::vec4 cameraPosAndStrength{0.0f};
        glm::vec4 lightDirAndMaxDistance{0.0f};
        glm::vec4 shadowParams0{0.0f};
        glm::uvec4 shadowParams1{0u};
        glm::vec4 shadowMapParams0{0.0f};
        glm::vec4 shadowMapParams1{0.0f};
        glm::uvec4 shadowMapParams2{0u};
    };

    struct ShadowMapPassUbo {
        glm::mat4 lightViewProj{1.0f};
        glm::mat4 lightView{1.0f};
        glm::mat4 lightProj{1.0f};
        glm::vec4 fluidParticleShadowParams{0.0f};
    };

    struct TriangleColliderEntry {
        Model* model = nullptr;
        std::vector<VoxelTriangle> triangles;
    };

    struct PendingSdfBuild {
        bool pending = false;
        bool allModels = false;
        Model* model = nullptr;
        SdfGenerationParams params;
    } m_pendingSdfBuild;

    struct SdfBuildOutput {
        Model* model = nullptr;
        std::string modelName;
        SdfVolume volume;
    };

    struct SdfBuildJobResult {
        uint64_t generation = 0;
        std::vector<SdfBuildOutput> outputs;
        std::string error;
    };

    enum class SdfBuildBackend {
        CPU,
        GPU
    };

    struct SdfGpuJob {
        bool active = false;
        uint64_t generation = 0;

        SdfGenerationParams params;

        struct Input {
            Model* model = nullptr;
            std::string modelName;
            std::vector<VoxelTriangle> tris;
            SdfGenerationParams params;
        };

        std::vector<Input> inputs;
        size_t currentInput = 0;

        std::vector<SdfBuildOutput> outputs;
        std::string error;

        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool submitted = false;

        enum class Stage {
            Dispatch,
            Copy
        } stage = Stage::Dispatch;

        uint64_t voxelCount = 0;
        uint64_t baseVoxel = 0;
        uint32_t chunkCount = 0;
        bool didClearCounts = false;

        glm::vec3 meshBmin{0.0f};
        glm::vec3 meshBmax{0.0f};
        glm::vec3 gridMin{0.0f};
        glm::vec3 gridMax{0.0f};
        glm::vec3 cellSize{0.0f};
        glm::ivec3 res{0};
        int pad = 0;

        std::unique_ptr<DescriptorSetLayout> setLayout;
        std::unique_ptr<DescriptorPool> descriptorPool;
        VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        std::unique_ptr<ComputePipeline> pipeline;

        std::unique_ptr<Buffer> paramsUbo;
        std::unique_ptr<Buffer> triBuffer;
        std::unique_ptr<Buffer> countsBuffer;
        std::unique_ptr<Buffer> countsReadback;
    };

    uint64_t m_sdfBuildGeneration = 0;
    std::optional<uint64_t> m_sdfBuildRunningGeneration;
    std::future<SdfBuildJobResult> m_sdfBuildFuture;

    std::atomic<uint64_t> m_sdfBuildProgressDone{0};
    uint64_t m_sdfBuildProgressTotal = 0;

    SdfBuildBackend m_sdfBuildBackend = SdfBuildBackend::CPU;
    SdfGpuJob m_sdfGpuJob;
    uint64_t m_sdfGpuProgressDone = 0;
    uint64_t m_sdfGpuProgressTotal = 0;
    std::string m_sdfGpuStatus;

    std::vector<SdfEntry> m_sdfEntries;
    std::vector<Model*> m_sdfColliderModels;
    std::string m_sdfError;
    std::string m_sdfStatus;
    bool m_showSdfBounds = false;
    glm::vec4 m_sdfBoundsColor{0.25f, 0.95f, 0.25f, 0.85f};
    SdfGenerationParams m_sdfParams;
    bool m_sdfSoftShadowEnabled = false;
    float m_sdfSoftShadowStrength = 0.55f;
    float m_sdfSoftShadowSoftness = 8.0f;
    float m_sdfSoftShadowMaxDistance = 20.0f;
    float m_sdfSoftShadowNormalBias = 0.015f;
    uint32_t m_sdfSoftShadowMaxSteps = 32u;
    bool m_sdfShadowBuffersDirty = true;
    uint32_t m_sdfShadowObjectCount = 0u;
    SceneShadowMode m_sceneShadowMode = SceneShadowMode::Sdf;
    float m_sceneShadowStrength = 0.55f;
    uint32_t m_shadowMapResolution = 2048u;
    float m_shadowMapDepthBias = 0.0015f;
    float m_shadowMapNormalBiasScale = 0.02f;
    float m_shadowMapPcfRadius = 1.5f;
    float m_shadowMapLightSize = 0.075f;
    float m_shadowMapPcssBlockerRadius = 2.0f;
    float m_shadowMapPcssMaxFilterRadius = 12.0f;
    uint32_t m_shadowMapPcfSamples = 16u;
    uint32_t m_shadowMapPcssBlockerSamples = 16u;
    uint32_t m_shadowMapPcssFilterSamples = 24u;

    std::unique_ptr<Buffer> m_sdfShadowUbo;
    std::unique_ptr<Buffer> m_sdfShadowObjectBuffer;
    std::unique_ptr<Buffer> m_sdfShadowValueBuffer;
    std::unique_ptr<Buffer> m_sceneShadowUbo;
    std::unique_ptr<Buffer> m_shadowMapPassUbo;

    VkPipelineLayout m_sdfBoundsPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_sdfBoundsPipeline;

    std::vector<TriangleColliderEntry> m_triangleColliderEntries;
    std::vector<Model*> m_triangleColliderModels;
    std::string m_triangleColliderError;

    VoxelizationResult m_voxelResult;
    bool m_voxelHasData = false;
    std::string m_voxelError;

    std::unique_ptr<Buffer> m_voxelParticleBuffer;
    uint32_t m_voxelParticleCount = 0;
    uint32_t m_voxelParticleStride = 0;

    bool m_showVoxelParticles = false;
    bool m_voxelAsFluidParticles = false;
    bool m_pendingVoxelClear = false;
    bool m_pendingVoxelInject = false;
    glm::ivec3 m_voxelResolution{32, 32, 32};
    glm::vec4 m_voxelColor{1.0f, 0.65f, 0.15f, 0.85f};
    float m_voxelRadiusScale = 0.5f;
    bool m_voxelAutoRadiusScale = false;
    float m_voxelTargetRadius = 0.008f;
    uint32_t m_lastInjectedVoxelCount = 0;

    VkRenderPass m_offscreenSceneRenderPass = VK_NULL_HANDLE;
    VkRenderPass m_offscreenCompositeRenderPass = VK_NULL_HANDLE;
    VkRenderPass m_shadowMapRenderPass = VK_NULL_HANDLE;
    VkFramebuffer m_offscreenSceneFramebuffer = VK_NULL_HANDLE;
    VkFramebuffer m_offscreenCompositeFramebuffer = VK_NULL_HANDLE;
    VkFramebuffer m_mirrorReflectionFramebuffer = VK_NULL_HANDLE;
    VkFramebuffer m_shadowMapFramebuffer = VK_NULL_HANDLE;
    VkFramebuffer m_causticsSceneDepthFramebuffer = VK_NULL_HANDLE;

    std::unique_ptr<Image> m_offscreenSceneColorMsaa;
    std::unique_ptr<Image> m_offscreenSceneColor;
    std::unique_ptr<Image> m_offscreenFinalColor;
    std::unique_ptr<Image> m_offscreenDepthMsaa;
    std::unique_ptr<Image> m_offscreenDepth;
    std::unique_ptr<Image> m_offscreenSceneDepthCopy;
    std::unique_ptr<Image> m_mirrorReflectionColorMsaa;
    std::unique_ptr<Image> m_mirrorReflectionDepthMsaa;
    std::unique_ptr<Image> m_mirrorReflectionColor;
    std::unique_ptr<Image> m_mirrorReflectionDepth;
    std::unique_ptr<Image> m_shadowMapImage;
    std::unique_ptr<Image> m_causticsSceneDepthImage;
    std::unique_ptr<Sampler> m_offscreenSampler;
    std::unique_ptr<Sampler> m_shadowMapSampler;

    bool m_offscreenSceneDepthCopyInitialized = false;
    glm::mat4 m_mirrorReflectionViewProj{1.0f};
    bool m_mirrorReflectionValid = false;
    bool m_mirrorReflectionsEnabled = false;

    std::unique_ptr<DescriptorPool> m_presentDescriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_presentSetLayout;
    std::unique_ptr<DescriptorPool> m_shadowMapDescriptorPool;
    std::unique_ptr<DescriptorSetLayout> m_shadowMapSetLayout;
    VkPipelineLayout m_presentPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_shadowMapPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_sceneCopyPipeline;
    std::unique_ptr<Pipeline> m_presentPipeline;
    std::unique_ptr<Pipeline> m_shadowMapPipeline;
    std::unique_ptr<Pipeline> m_causticsSceneDepthPipeline;
    std::unique_ptr<Pipeline> m_fluidShadowMapPipeline;
    VkDescriptorSet m_shadowMapDescriptorSet = VK_NULL_HANDLE;
    VkDescriptorSet m_sceneCopyDescriptorSet = VK_NULL_HANDLE;
    VkDescriptorSet m_presentDescriptorSet = VK_NULL_HANDLE;
    VkDescriptorSet m_presentSceneDescriptorSet = VK_NULL_HANDLE;

    std::vector<VkCommandBuffer> m_commandBuffers;
    std::vector<VkSemaphore> m_imageAvailableSemaphores;
    std::vector<VkSemaphore> m_renderFinishedSemaphores;
    std::vector<VkFence> m_inFlightFences;
    std::vector<VkFence> m_imagesInFlight;

    Camera m_camera;
    OrbitCameraController m_cameraController;
    Camera m_causticsLightCamera;
    bool m_hasCausticsLightCamera = false;

    uint32_t m_currentFrame = 0;
    bool m_framebufferResized = false;
    RenderMode m_renderMode = RenderMode::PBR;
    bool m_autoRayTracingCornellBoxActive = false;
    bool m_showImGui = true;
    bool m_msaaEnabled = true;
    bool m_preferImmediatePresentMode = false;
    bool m_pendingSwapchainRecreate = false;
    float m_lastFrameTime = 0.0f;
    float m_deltaTime = 0.0f;

    VkQueryPool m_gpuProfilerQueryPool = VK_NULL_HANDLE;
    bool m_gpuProfilerSupported = false;
    bool m_gpuProfilerEnabled = true;
    bool m_gpuProfilerHasValidData = false;
    float m_gpuTimestampPeriodNs = 1.0f;
    std::array<bool, MAX_FRAMES_IN_FLIGHT> m_gpuProfilerFramePending{};
    std::array<float, static_cast<size_t>(GpuProfileMarker::Count) - 1u> m_gpuProfileIntervalMs{};
    float m_gpuProfileTotalMs = 0.0f;
    bool m_cpuProfilerHasValidData = false;
    std::array<float, static_cast<size_t>(CpuProfileMarker::Count) - 1u> m_cpuProfileIntervalMs{};
    float m_cpuProfileTotalMs = 0.0f;
    bool m_recordCpuProfilerHasValidData = false;
    std::array<float, static_cast<size_t>(RecordCpuProfileMarker::Count) - 1u> m_recordCpuProfileIntervalMs{};
    float m_recordCpuProfileTotalMs = 0.0f;

    bool m_autoRayTracingQuality = true;
    int m_rtMaxBounces = 2;
    int m_rtSamplesPerPixel = 1;

    FluidRenderMode m_fluidRenderMode = FluidRenderMode::MarchingCubesSoftRT;

    uint32_t m_mcGridResolution = 128;
    float m_mcIsoValue = 0.6f;
    bool m_mcAutoIso = true;
    float m_mcAutoIsoFactor = 0.55f;
    float m_mcAutoIsoSmoothing = 0.2f;
    float m_mcAutoIsoValue = 0.55f;
    float m_mcLastMaxDensity = 0.0f;
    uint32_t m_mcCompositeQuality = 1;

    bool m_overrideFluidRenderRadius = false;
    float m_fluidRenderRadius = 0.008f;
    uint32_t m_fluidShadowParticleStride = static_cast<uint32_t>(sizeof(glm::vec4) * 4u);

    glm::vec4 m_pointSpriteFluidColor{3.0f / 255.0f, 23.0f / 255.0f, 45.0f / 255.0f, 1.0f};

    bool m_ssfrDrawFoamParticles = false;

    float m_ssfrSpraySpeedThreshold = 1.2f;
    float m_ssfrSpraySpeedSoftness = 0.6f;
    float m_ssfrSprayStretchScale = 0.06f;
    float m_ssfrSprayIntensity = 1.0f;

    bool m_pendingSsfrResolutionDivisorUpdate = false;
    uint32_t m_pendingSsfrResolutionDivisor = 1;
    bool m_pendingSsfrThicknessFilterUpdate = false;
    bool m_pendingSsfrThicknessFilterEnabled = true;

    bool m_autoSsfrResolutionDivisor = true;

    // Mouse state
    bool m_mousePressed = false;
    double m_lastMouseX = 0.0;
    double m_lastMouseY = 0.0;

    // UE-style right-mouse fly-cam: RMB down tracks drag; on release we
    // either open the context menu (tap) or finish the look (drag).
    bool m_rmbCameraActive = false;
    bool m_rmbDidDrag = false;
    double m_rmbPressX = 0.0;
    double m_rmbPressY = 0.0;

    // "Move mode" is now an explicit override for users who want WASD
    // to fly even while a model is selected. The normal, default-off
    // behaviour relies on selection state: no model selected -> WASD
    // flies freely; model selected -> G/R/S open modal transform,
    // WASD needs Alt or RMB to fly (so S does not collide with the
    // scale-modal trigger). The multiplier pair tunes fly speeds and
    // is persisted alongside the toggle in user_settings.ini.
    bool m_moveMode = false;
    float m_cameraMoveSpeedMul = 1.0f;
    float m_cameraLookSpeedMul = 1.0f;

    bool m_openSceneContextMenu = false;
    double m_sceneContextMenuX = 0.0;
    double m_sceneContextMenuY = 0.0;
    bool m_showMainPanel = true;
    bool m_showModelStatePanel = true;
    bool m_showInspectorPanel = true;
    bool m_showModelPhysicsPanel = false;
    float m_mainPanelWidth = 420.0f;
    float m_inspectorWidth = 360.0f;
    float m_modelStateHeight = 220.0f;

    struct PendingModelOp {
        bool pending = false;
        bool clear = false;
        int index = -1;
    } m_pendingModelOp;

    struct PendingMaterialGeometryDelete {
        bool pending = false;
        Model* model = nullptr;
        int materialIndex = -1;
    } m_pendingMaterialGeometryDelete;

    enum class SurfaceGeometryOpType {
        None,
        Subdivide,
        Merge,
    };

    struct PendingSurfaceGeometryOp {
        bool pending = false;
        Model* model = nullptr;
        SurfaceGeometryOpType type = SurfaceGeometryOpType::None;
        uint32_t subdivideIterations = 1;
        float mergeTolerance = 0.00001f;
    } m_pendingSurfaceGeometryOp;

    int m_surfaceSubdivideIterations = 1;
    float m_surfaceMergeTolerance = 0.00001f;
    std::string m_surfaceGeometryStatus;

    // ImGui state
    VkDescriptorPool m_imguiPool = VK_NULL_HANDLE;
    bool m_autoUiDpiScale = true;
    float m_imguiDpiScale = 1.0f;
    float m_imguiBaseFontSize = 16.0f;
    float m_pendingImGuiDpiScale = 1.0f;
    bool m_pendingImGuiDpiApply = false;
    bool m_pendingImGuiThemeApply = false;
    bool m_pendingImGuiFontRebuild = false;
    bool m_imguiFontsUploaded = false;
    std::unique_ptr<ImGuiStyle> m_imguiBaseStyle;
    int m_imguiThemePreset = 0;
    glm::vec4 m_imguiAccentColor{0.35f, 0.65f, 1.0f, 1.0f};
    bool m_imguiCompactMode = false;

    float m_clothPinGridZoom = 2.0f;
    bool m_clothPinDragActive = false;
    bool m_clothPinDragValue = true;
    int m_clothPinDragStartRow = -1;
    int m_clothPinDragStartCol = -1;
    int m_clothPinDragEndRow = -1;
    int m_clothPinDragEndCol = -1;

    // Skybox state
    bool m_skyboxEnabled = true;
    bool m_skyboxFlipVertical = false;
    bool m_skyboxUseDefault = true;
    uint32_t m_skyboxEquirectFaceSize = 0u;
    std::array<std::array<char, 512>, 6> m_skyboxFacePaths{};
    std::array<int, 6> m_skyboxFaceRotations{};
    // Manual-import state: panorama (equirectangular HDR/PNG) vs 6-face cubemap.
    // Persisted to user_settings.ini so the user's choice survives restarts.
    bool m_skyboxManualIsPanorama = true;
    std::array<char, 512> m_skyboxPanoramaPath{};
    std::string m_skyboxError;

    struct PendingSkyboxLoad {
        std::array<std::string, 6> faces;
        std::array<int, 6> rotations;
        std::string panoramaPath;
        uint32_t equirectFaceSize = 0u;
        bool isEquirectangular = false;
        bool pending = false;
    } m_pendingSkyboxLoad;

    bool m_pendingStartupDefaultSkyboxLoad = false;
    uint32_t m_pendingStartupDefaultSkyboxDelayFrames = 0u;
    bool m_pendingStartupDefaultSkyboxQueued = false;

    struct PrimitiveState {
        PrimitiveType type = PrimitiveType::Cube;
        PrimitiveParams params{};
    };
    std::unordered_map<Model*, PrimitiveState> m_primitiveStates;

    struct PendingPrimitiveRebuild {
        Model* model = nullptr;
        PrimitiveType type = PrimitiveType::Cube;
        PrimitiveParams params{};
        bool pending = false;
    } m_pendingPrimitiveRebuild;

    struct PendingFluidParams {
        bool pending = false;
        bool resetEmitter = false;
        FluidParams params{};
    } m_pendingFluidParams;

    // File browser state
    char m_modelPathInput[512] = "";
    std::vector<std::string> m_recentFiles;
    std::vector<std::string> m_recentDirectories;
    std::string m_currentDirectory;
    std::vector<std::string> m_directoryEntries;
    std::string m_fileBrowserError;
    bool m_showFileBrowser = false;
    bool m_pendingScenePresetLoad = false;
    std::string m_pendingScenePresetPath;

    enum class AsyncImportType {
        None,
        Model,
        ScenePreset
    };

    struct PendingAsyncImport {
        bool pending = false;
        AsyncImportType type = AsyncImportType::None;
        std::string path;
    } m_pendingAsyncImport;
    std::future<std::unique_ptr<Model>> m_asyncImportFuture;
    std::string m_asyncImportStatus;
    std::string m_asyncImportError;
    std::string m_windowTitle;

    enum class FileBrowserMode {
        Model,
        Texture,
        Skybox,
        ScenePreset
    };

    FileBrowserMode m_fileBrowserMode = FileBrowserMode::Model;
    std::string m_fileBrowserSelected;
    char m_fileBrowserSearch[128] = "";
    std::function<void(const std::string&)> m_fileBrowserOnSelect;
    
    void refreshDirectoryEntries();
    void renderFileBrowser();
    void openFileBrowser(FileBrowserMode mode, std::function<void(const std::string&)> onSelect);

    struct ModelTransformState {
        glm::vec3 translation{0.0f};
        glm::vec3 rotationDeg{0.0f};
        float scale = 1.0f;
    };

    // Minimal rigid-body state for model-vs-world / model-vs-fluid physics.
    //
    // Collision always runs through the SDF-exact path against the shared
    // global bounds (auto-synced with the fluid bounds). Physical
    // constants -- gravity, damping, restitution, friction -- are fixed
    // and live in Application.cpp; exposing them as per-body knobs only
    // invited confusion.
    struct ModelPhysicsBody {
        bool enabled = false;
        bool kinematic = false;
        bool initialized = false;

        glm::vec3 velocity{0.0f};
        glm::vec3 angularVelocity{0.0f};
        glm::vec3 position{0.0f};
        glm::quat orientation{1.0f, 0.0f, 0.0f, 0.0f};

        glm::vec3 comLocal{0.0f};
        glm::vec3 localHalfExtents{0.5f};
        float mass = 100.0f;

        // EMA-smoothed coupling impulses (per-frame dv in m/s). Kept here
        // so that the low-pass state survives across frames without a
        // parallel book-keeping map. Not persisted to scene files.
        glm::vec3 couplingLinSmoothed{0.0f};
        glm::vec3 couplingAngSmoothed{0.0f};
    };

    void applyModelMassDefaults(Model* model, ModelPhysicsBody& body);

    enum class ModelTransformMode {
        None,
        Translate,
        Rotate,
        Scale
    };

    Model* m_selectedModel = nullptr;
    int m_selectedModelIndex = -1;
    int m_selectedMaterialIndex = 0;
    int m_selectedLightIndex = -1;
    std::unordered_map<Model*, ModelTransformState> m_modelTransforms;
    bool m_modelPhysicsSystemEnabled = false;
    bool m_modelPhysicsBoundsAutoSync = true;
    glm::vec3 m_modelPhysicsGlobalBoundsMin{-3.0f, -3.0f, -3.0f};
    glm::vec3 m_modelPhysicsGlobalBoundsMax{3.0f, 3.0f, 3.0f};
    bool m_modelPhysicsEnableModelCollisions = false;
    std::unordered_map<Model*, ModelPhysicsBody> m_modelPhysicsBodies;
    std::unordered_map<std::string, float> m_modelMassByName;
    float m_modelTranslateSpeed = 2.0f;
    float m_modelRotateSpeedDeg = 90.0f;
    float m_modelScaleSpeed = 1.0f;

    bool m_modelTransformActive = false;
    ModelTransformMode m_modelTransformMode = ModelTransformMode::None;

    bool m_modalTransformActive = false;
    ModelTransformMode m_modalTransformMode = ModelTransformMode::None;
    int m_modalTransformAxis = -1;
    Model* m_modalTransformModel = nullptr;
    ModelTransformState m_modalTransformStart{};
    double m_modalTransformStartMouseX = 0.0;
    double m_modalTransformStartMouseY = 0.0;

    struct ImportedTexture {
        std::string name;
        std::string path;
        VkFormat format = VK_FORMAT_R8G8B8A8_SRGB;
        std::shared_ptr<Image> image;
    };

    std::vector<ImportedTexture> m_importedTextures;
    char m_texturePathInput[512] = "";
    int m_textureImportType = 0;

    int m_overrideBaseColorTex = -1;
    int m_overrideNormalTex = -1;
    int m_overrideMetallicRoughnessTex = -1;
    int m_overrideOcclusionTex = -1;
    int m_overrideEmissiveTex = -1;

    struct PendingTextureOverride {
        Model* model = nullptr;
        int baseColorTex = -1;
        int normalTex = -1;
        int metallicRoughnessTex = -1;
        int occlusionTex = -1;
        int emissiveTex = -1;
        bool pending = false;
    } m_pendingTextureOverride;

    struct PendingMaterialUpdate {
        Model* model = nullptr;
        int materialIndex = -1;
        bool pending = false;
    } m_pendingMaterialUpdate;
};

} // namespace vkgltf
