#pragma once

#include "Core/Common.h"
#include "Core/Buffer.h"
#include "Renderer/Material.h"

namespace vkgltf {

class DescriptorPool;
class DescriptorSetLayout;

struct BoundingBox {
    glm::vec3 min{std::numeric_limits<float>::max()};
    glm::vec3 max{std::numeric_limits<float>::lowest()};

    glm::vec3 getCenter() const { return (min + max) * 0.5f; }
    glm::vec3 getExtent() const { return max - min; }
    float getRadius() const { return glm::length(getExtent()) * 0.5f; }

    void extend(const glm::vec3& point) {
        min = glm::min(min, point);
        max = glm::max(max, point);
    }

    void extend(const BoundingBox& other) {
        min = glm::min(min, other.min);
        max = glm::max(max, other.max);
    }
};

struct Primitive {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
    int32_t materialIndex = -1;
    BoundingBox boundingBox;

    bool hasIndices() const { return indexCount > 0; }
};

struct NaniteLikeClusterNode {
    BoundingBox boundingBox;
    uint32_t lodLevel = 0;
    uint32_t primitiveIndex = 0;
    int32_t materialIndex = -1;
    uint32_t parentIndex = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> children;
    float lodError = 0.0f;
};

struct MeshIndirectDrawBatch {
    int32_t materialIndex = -1;
    uint32_t commandCount = 0;
    uint32_t primitiveCount = 0;
    uint32_t indexCount = 0;
    std::unique_ptr<Buffer> sourceBuffer;
    std::unique_ptr<Buffer> commandBuffer;
    std::unique_ptr<Buffer> gpuCommandBuffer;
    std::unique_ptr<Buffer> gpuCountBuffer;
    VkDescriptorSet gpuDescriptorSet = VK_NULL_HANDLE;
    mutable uint64_t gpuPreparedFrameToken = 0;
};

struct GpuDrivenNanitePushConstants {
    glm::mat4 viewProjection{1.0f};
    glm::mat4 worldTransform{1.0f};
    uint32_t commandCount = 0;
    uint32_t padding0 = 0;
    uint32_t padding1 = 0;
    uint32_t padding2 = 0;
};

struct MeshLodLevel {
    std::unique_ptr<Buffer> vertexBuffer;
    std::unique_ptr<Buffer> indexBuffer;
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    std::vector<Primitive> primitives;
    std::vector<MeshIndirectDrawBatch> indirectDrawBatches;
    float ratio = 1.0f;
    float lodError = 0.0f;
    uint32_t firstClusterNode = 0;
    uint32_t clusterNodeCount = 0;
};

class Mesh {
public:
    Mesh(VulkanContext& context, const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices, bool vertexStorage = false);
    ~Mesh() = default;

    Mesh(const Mesh&) = delete;
    Mesh& operator=(const Mesh&) = delete;
    Mesh(Mesh&&) = default;
    Mesh& operator=(Mesh&&) = default;

    void bind(VkCommandBuffer commandBuffer);
    void bindLod(VkCommandBuffer commandBuffer, uint32_t lodLevel);
    void draw(VkCommandBuffer commandBuffer);
    void drawPrimitive(VkCommandBuffer commandBuffer, const Primitive& primitive);
    void drawIndirectBatch(VkCommandBuffer commandBuffer, const MeshIndirectDrawBatch& batch, uint64_t gpuDrivenFrameToken);
    bool prepareGpuDrivenNaniteResources(DescriptorSetLayout& setLayout, DescriptorPool& descriptorPool, uint32_t lodLevel);
    void dispatchGpuDrivenNanite(VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout, uint32_t lodLevel,
                                 const glm::mat4& worldTransform, const glm::mat4& viewProjection, uint64_t gpuDrivenFrameToken);

    void buildNaniteLikeLods();
    void forceRebuildNaniteLikeLods();
    void rebuildGeometry(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices, const std::vector<Primitive>& primitives);
    uint32_t getNaniteLikeLodCount() const { return static_cast<uint32_t>(m_lods.size()) + 1u; }
    bool hasNaniteLikeLods() const { return !m_lods.empty(); }
    bool isNaniteLikeLodBuildAttempted() const { return m_naniteLikeLodBuildAttempted; }
    bool isNaniteLikeLodBuildNotEligible() const { return m_naniteLikeLodBuildNotEligible; }
    uint32_t getNaniteLikeRejectedEmptyCount() const { return m_naniteLikeRejectedEmpty; }
    uint32_t getNaniteLikeRejectedTooSmallCount() const { return m_naniteLikeRejectedTooSmall; }
    uint32_t getNaniteLikeRejectedNoReductionCount() const { return m_naniteLikeRejectedNoReduction; }
    const std::string& getNaniteLikeBuildMessage() const { return m_naniteLikeBuildMessage; }
    const std::vector<Primitive>& getPrimitivesForLod(uint32_t lodLevel) const;
    const std::vector<MeshIndirectDrawBatch>& getIndirectDrawBatchesForLod(uint32_t lodLevel) const;
    uint32_t chooseNaniteLikeLod(float distanceToBounds, float projectionScalePixels, float pixelErrorBudget, float worldErrorScale = 1.0f) const;
    float getNaniteLikeLodError(uint32_t lodLevel) const;
    const std::vector<NaniteLikeClusterNode>& getNaniteLikeClusterNodes() const { return m_naniteLikeClusterNodes; }
    const std::vector<uint32_t>& getNaniteLikeRootClusterNodes() const { return m_naniteLikeRootClusterNodes; }

    const std::vector<Primitive>& getPrimitives() const { return m_primitives; }
    std::vector<Primitive>& getPrimitives() { return m_primitives; }
    void addPrimitive(const Primitive& primitive);

    Buffer* getVertexBuffer() const { return m_vertexBuffer.get(); }
    Buffer* getIndexBuffer() const { return m_indexBuffer.get(); }
    uint32_t getVertexCount() const { return m_vertexCount; }
    uint32_t getIndexCount() const { return m_indexCount; }
    uint32_t getIndexCountForLod(uint32_t lodLevel) const;
    uint32_t getLowestNaniteLikeLodIndexCount() const;
    const BoundingBox& getBoundingBox() const { return m_boundingBox; }

    const std::vector<Vertex>& getVertices() const { return m_vertices; }
    const std::vector<uint32_t>& getIndices() const { return m_indices; }

private:
    void createVertexBuffer(const std::vector<Vertex>& vertices, bool vertexStorage);
    void createIndexBuffer(const std::vector<uint32_t>& indices);
    void calculateBoundingBox(const std::vector<Vertex>& vertices);
    std::vector<MeshIndirectDrawBatch> createIndirectDrawBatches(const std::vector<Primitive>& primitives);

    VulkanContext& m_context;
    std::unique_ptr<Buffer> m_vertexBuffer;
    std::unique_ptr<Buffer> m_indexBuffer;
    uint32_t m_vertexCount = 0;
    uint32_t m_indexCount = 0;
    std::vector<Primitive> m_primitives;
    std::vector<MeshLodLevel> m_lods;
    std::vector<MeshIndirectDrawBatch> m_indirectDrawBatches;
    std::vector<NaniteLikeClusterNode> m_naniteLikeClusterNodes;
    std::vector<uint32_t> m_naniteLikeRootClusterNodes;
    bool m_naniteLikeLodBuildAttempted = false;
    bool m_naniteLikeLodBuildNotEligible = false;
    bool m_vertexStorage = false;
    uint32_t m_naniteLikeRejectedEmpty = 0;
    uint32_t m_naniteLikeRejectedTooSmall = 0;
    uint32_t m_naniteLikeRejectedNoReduction = 0;
    std::string m_naniteLikeBuildMessage;
    BoundingBox m_boundingBox;

    std::vector<Vertex> m_vertices;
    std::vector<uint32_t> m_indices;
};

} // namespace vkgltf
