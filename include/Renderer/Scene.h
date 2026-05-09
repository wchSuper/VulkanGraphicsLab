#pragma once

#include "Core/Common.h"
#include "Renderer/Model.h"
#include "Renderer/Camera.h"

namespace vkgltf {

struct Light {
    enum class Type { Directional = 0, Point = 1, Spot = 2 };

    Type type = Type::Point;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, -1.0f, 0.0f};
    glm::vec3 color{1.0f};
    float intensity = 1.0f;
    float range = 10.0f;
    float innerConeAngle = glm::radians(30.0f);
    float outerConeAngle = glm::radians(45.0f);
    bool enabled = true;
};

struct NaniteLikeSceneStats {
    uint32_t modelCount = 0;
    uint32_t meshCount = 0;
    uint32_t attemptedMeshCount = 0;
    uint32_t lodMeshCount = 0;
    uint32_t notEligibleMeshCount = 0;
    uint32_t rejectedEmptyCount = 0;
    uint32_t rejectedTooSmallCount = 0;
    uint32_t rejectedNoReductionCount = 0;
    std::string lastBuildMessage;
    uint64_t originalIndexCount = 0;
    uint64_t lowestLodIndexCount = 0;
    uint32_t runtimeRenderedMeshCount = 0;
    uint32_t runtimeRenderedLodMeshCount = 0;
    uint32_t runtimeMaxSelectedLodLevel = 0;
    uint32_t runtimeCandidateClusterCount = 0;
    uint32_t runtimeSubmittedClusterCount = 0;
    uint32_t runtimeCulledClusterCount = 0;
    uint32_t runtimeIndirectBatchCount = 0;
    uint32_t runtimeGpuDrivenBatchCount = 0;
    uint32_t runtimeIndirectCommandSlotCount = 0;
    uint64_t runtimeOriginalIndexCount = 0;
    uint64_t runtimeSelectedIndexCount = 0;
};

class Scene {
public:
    Scene(VulkanContext& context);
    ~Scene() = default;

    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    Model* loadModel(const std::string& filepath);

    Model* addModel(std::unique_ptr<Model> model);
    void removeModel(size_t index);
    void clearModels();

    void addLight(const Light& light);
    void removeLight(size_t index);
    void clearLights();

    void update(float deltaTime);
    void setNaniteLikeEnabled(bool enabled);
    void forceRebuildNaniteLikeLods();
    void setNaniteLikeProgressiveBuildEnabled(bool enabled) { m_naniteLikeProgressiveBuildEnabled = enabled; }
    void setNaniteLikePixelErrorBudget(float budget);
    void setNaniteLikeLodDistanceFloorScale(float scale);
    void setNaniteLikeForcedLodLevel(int32_t lodLevel);
    bool isNaniteLikeEnabled() const { return m_naniteLikeEnabled; }
    bool isNaniteLikeProgressiveBuildEnabled() const { return m_naniteLikeProgressiveBuildEnabled; }
    float getNaniteLikePixelErrorBudget() const { return m_naniteLikePixelErrorBudget; }
    float getNaniteLikeLodDistanceFloorScale() const { return m_naniteLikeLodDistanceFloorScale; }
    int32_t getNaniteLikeForcedLodLevel() const { return m_naniteLikeForcedLodLevel; }
    NaniteLikeSceneStats getNaniteLikeStats() const;

    const std::vector<std::unique_ptr<Model>>& getModels() const { return m_models; }
    const std::vector<Model*>& getModelPointers() const;
    const std::vector<Light>& getLights() const { return m_lights; }
    std::vector<Light>& getLights() { return m_lights; }

    LightsUBO getLightsUBO() const;
    BoundingBox getSceneBoundingBox() const;

    void setAmbientLight(const glm::vec3& color) { m_ambientLight = color; }
    glm::vec3 getAmbientLight() const { return m_ambientLight; }

private:
    VulkanContext& m_context;
    std::vector<std::unique_ptr<Model>> m_models;
    mutable std::vector<Model*> m_modelPointerCache;
    mutable bool m_modelPointerCacheDirty = true;
    std::vector<Light> m_lights;
    glm::vec3 m_ambientLight{1.0f};
    bool m_naniteLikeEnabled = true;
    bool m_naniteLikeProgressiveBuildEnabled = true;
    float m_naniteLikePixelErrorBudget = 1.0f;
    float m_naniteLikeLodDistanceFloorScale = 0.25f;
    int32_t m_naniteLikeForcedLodLevel = -1;
};

} // namespace vkgltf
