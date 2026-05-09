#pragma once

#include "Renderer/Mesh.h"

namespace vkgltf {

struct NaniteLikeBuildSettings {
    bool enabled = true;
    uint32_t minIndexCount = 12000u;
    uint32_t maxLevels = 4u;
    uint32_t clusterTriangleCount = 128u;
    float minReductionRatio = 0.25f;
};

struct NaniteLikeLodData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<Primitive> primitives;
    float ratio = 1.0f;
    float lodError = 0.0f;
};

struct NaniteLikeBuildResult {
    std::vector<NaniteLikeLodData> lods;
    bool notEligible = false;
    uint32_t rejectedEmpty = 0;
    uint32_t rejectedTooSmall = 0;
    uint32_t rejectedNoReduction = 0;
    uint32_t inputVertexCount = 0;
    uint32_t inputIndexCount = 0;
    uint32_t inputPrimitiveCount = 0;
    std::string message;
};

class NaniteLikeBuilder {
public:
    static std::vector<NaniteLikeLodData> build(
        const std::vector<Vertex>& vertices,
        const std::vector<uint32_t>& indices,
        const std::vector<Primitive>& primitives,
        const NaniteLikeBuildSettings& settings = {}
    );

    static NaniteLikeBuildResult buildDetailed(
        const std::vector<Vertex>& vertices,
        const std::vector<uint32_t>& indices,
        const std::vector<Primitive>& primitives,
        const NaniteLikeBuildSettings& settings = {}
    );

    static uint32_t chooseLod(float screenCoverage, uint32_t lodCount);
    static float estimateScreenCoverage(const BoundingBox& bounds, const glm::mat4& transform, const glm::mat4& viewProjection);
};

}
