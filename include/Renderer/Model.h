#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"
#include "Renderer/Mesh.h"
#include "Renderer/Material.h"

namespace vkgltf {

// default primitive geometry types
enum class PrimitiveType {
    Cube,
    Sphere,
    Ellipsoid,
    Plane,
    Cloth,
    Cylinder,
    Cone,
    RandomConvex,
};

struct NaniteLikeDrawStats {
    uint32_t renderedMeshCount = 0;
    uint32_t renderedLodMeshCount = 0;
    uint32_t maxSelectedLodLevel = 0;
    uint32_t candidateClusterCount = 0;
    uint32_t submittedClusterCount = 0;
    uint32_t culledClusterCount = 0;
    uint32_t indirectBatchCount = 0;
    uint32_t gpuDrivenBatchCount = 0;
    uint32_t indirectCommandSlotCount = 0;
    uint64_t originalIndexCount = 0;
    uint64_t selectedIndexCount = 0;
};

struct NaniteLikeViewParams {
    glm::vec3 cameraPosition{0.0f};
    float projectionScalePixels = 1.0f;
};

struct PrimitiveParams {
    glm::vec3 size{1.0f};
    float radius = 1.0f;
    glm::vec3 radii{1.0f};
    int slices = 32;
    int stacks = 16;
    float height = 2.0f;
    int vertexCount = 32;
    uint32_t seed = 1;
    float jitter = 0.25f;
};


// scene node
struct Node {
    std::string name;
    glm::mat4 localTransform{1.0f};
    glm::mat4 worldTransform{1.0f};
    int32_t meshIndex = -1;
    int32_t parent = -1;
    std::vector<int32_t> children;

    glm::vec3 translation{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};

    void updateLocalTransform();
};

class Model {
public:
    Model(VulkanContext& context);
    ~Model() = default;

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) = default;
    Model& operator=(Model&&) = default;

    static std::unique_ptr<Model> loadFromFile(VulkanContext& context, const std::string& filepath);
    static std::unique_ptr<Model> loadGLTF(VulkanContext& context, const std::string& filepath);
    static std::unique_ptr<Model> loadOBJ(VulkanContext& context, const std::string& filepath);

    static std::unique_ptr<Model> createPrimitive(VulkanContext& context, PrimitiveType type, const PrimitiveParams& params);
    void rebuildPrimitive(PrimitiveType type, const PrimitiveParams& params);
    bool removePrimitivesByMaterialIndex(int32_t materialIndex);
    bool subdivideSurface(uint32_t iterations);
    bool mergeSurfaceVertices(float positionTolerance);

    void updateTransforms();
    bool buildNextNaniteLikeLodMesh();
    void forceRebuildNaniteLikeLods();
    void setNaniteLikeEnabled(bool enabled) { m_naniteLikeEnabled = enabled; }
    bool isNaniteLikeEnabled() const { return m_naniteLikeEnabled; }
    void setNaniteLikePixelErrorBudget(float budget) { m_naniteLikePixelErrorBudget = std::max(0.05f, budget); }
    float getNaniteLikePixelErrorBudget() const { return m_naniteLikePixelErrorBudget; }
    void setNaniteLikeLodDistanceFloorScale(float scale) { m_naniteLikeLodDistanceFloorScale = std::clamp(scale, 0.0f, 1.0f); }
    float getNaniteLikeLodDistanceFloorScale() const { return m_naniteLikeLodDistanceFloorScale; }
    void setNaniteLikeForcedLodLevel(int32_t lodLevel) { m_naniteLikeForcedLodLevel = std::clamp(lodLevel, -1, 8); }
    int32_t getNaniteLikeForcedLodLevel() const { return m_naniteLikeForcedLodLevel; }
    const NaniteLikeDrawStats& getNaniteLikeDrawStats() const { return m_naniteLikeDrawStats; }
    void draw(VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout, 
              const std::function<bool(const Node&, const Primitive&)>& bindMaterial = nullptr,
              const glm::mat4* viewProjection = nullptr,
              const NaniteLikeViewParams* naniteView = nullptr,
              bool resetNaniteStats = true,
              uint64_t gpuDrivenFrameToken = 0);
    void prepareGpuDrivenNanite(DescriptorSetLayout& setLayout, DescriptorPool& descriptorPool,
                                VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout,
                                const glm::mat4& viewProjection, const NaniteLikeViewParams& naniteView,
                                uint64_t gpuDrivenFrameToken);

    const std::vector<std::unique_ptr<Mesh>>& getMeshes() const { return m_meshes; }
    const std::vector<PBRMaterial>& getMaterials() const { return m_materials; }
    std::vector<PBRMaterial>& getMaterials() { return m_materials; }
    std::vector<uint32_t> getMaterialPrimitiveUseCounts() const;
    const std::vector<Node>& getNodes() const { return m_nodes; }
    const std::vector<int32_t>& getRootNodes() const { return m_rootNodes; }
    const BoundingBox& getBoundingBox() const { return m_boundingBox; }
    const std::string& getName() const { return m_name; }

    void setTransform(const glm::mat4& transform) { m_transform = transform; updateTransforms(); }
    const glm::mat4& getTransform() const { return m_transform; }

private:
    void calculateBoundingBox();
    void drawNode(VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout, 
                  int32_t nodeIndex, const std::function<bool(const Node&, const Primitive&)>& bindMaterial,
                  const glm::mat4* viewProjection,
                  const NaniteLikeViewParams* naniteView,
                  uint64_t gpuDrivenFrameToken);
    void prepareGpuDrivenNaniteNode(DescriptorSetLayout& setLayout, DescriptorPool& descriptorPool,
                                    VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout,
                                    int32_t nodeIndex, const glm::mat4& viewProjection,
                                    const NaniteLikeViewParams& naniteView,
                                    uint64_t gpuDrivenFrameToken);

    VulkanContext& m_context;
    std::string m_name;
    std::string m_directory;

    std::vector<std::unique_ptr<Mesh>> m_meshes;
    std::vector<PBRMaterial> m_materials;
    std::vector<Node> m_nodes;
    std::vector<int32_t> m_rootNodes;
    std::vector<std::shared_ptr<Image>> m_textures;

    BoundingBox m_boundingBox;
    glm::mat4 m_transform{1.0f};
    bool m_naniteLikeEnabled = true;
    float m_naniteLikePixelErrorBudget = 1.0f;
    float m_naniteLikeLodDistanceFloorScale = 0.25f;
    int32_t m_naniteLikeForcedLodLevel = -1;
    NaniteLikeDrawStats m_naniteLikeDrawStats;
};

} // namespace vkgltf
