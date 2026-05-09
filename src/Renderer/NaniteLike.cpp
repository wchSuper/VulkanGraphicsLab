#include "Renderer/NaniteLike.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <glm/gtx/norm.hpp>

namespace vkgltf {
namespace {

struct QuantizedKey {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;

    bool operator==(const QuantizedKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct QuantizedKeyHash {
    size_t operator()(const QuantizedKey& key) const {
        size_t h = static_cast<size_t>(static_cast<uint32_t>(key.x) * 73856093u);
        h ^= static_cast<size_t>(static_cast<uint32_t>(key.y) * 19349663u) << 1u;
        h ^= static_cast<size_t>(static_cast<uint32_t>(key.z) * 83492791u) << 2u;
        return h;
    }
};

struct AccumVertex {
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f};
    glm::vec2 texCoord{0.0f};
    glm::vec4 tangent{0.0f};
    glm::vec4 color{0.0f};
    uint32_t count = 0u;
};

struct ClusterGroupEntry {
    uint32_t clusterIndex = 0u;
    int32_t materialIndex = -1;
    uint32_t spatialKey = 0u;
};

static QuantizedKey quantizePosition(const glm::vec3& p, const glm::vec3& origin, float cellSize) {
    const float inv = 1.0f / std::max(cellSize, 1e-8f);
    return QuantizedKey{
        static_cast<int32_t>(std::floor((p.x - origin.x) * inv)),
        static_cast<int32_t>(std::floor((p.y - origin.y) * inv)),
        static_cast<int32_t>(std::floor((p.z - origin.z) * inv))
    };
}

static bool triangleHasArea(const Vertex& a, const Vertex& b, const Vertex& c) {
    const glm::vec3 ab = b.position - a.position;
    const glm::vec3 ac = c.position - a.position;
    return glm::length2(glm::cross(ab, ac)) > 1e-16f;
}

static float triangleMaxEdgeLength(const Vertex& a, const Vertex& b, const Vertex& c) {
    const float ab = glm::length(a.position - b.position);
    const float bc = glm::length(b.position - c.position);
    const float ca = glm::length(c.position - a.position);
    return std::max(std::max(ab, bc), ca);
}

struct DroppedTriangleErrorStats {
    float maxEdge = 0.0f;
    double sumEdge2 = 0.0;
    uint32_t count = 0u;

    void add(float edge) {
        maxEdge = std::max(maxEdge, edge);
        sumEdge2 += static_cast<double>(edge) * static_cast<double>(edge);
        count++;
    }

    float estimate(float ratio) const {
        if (count == 0u) {
            return 0.0f;
        }
        const float missingFraction = std::clamp(1.0f - ratio, 0.0f, 1.0f);
        const float rmsEdge = static_cast<float>(std::sqrt(sumEdge2 / static_cast<double>(count)));
        return std::max(rmsEdge * std::sqrt(missingFraction) * 0.35f, maxEdge * missingFraction * 0.08f);
    }
};

static bool shouldKeepTriangle(uint32_t triangleOrdinal, float ratio) {
    const float safeRatio = std::clamp(ratio, 0.01f, 1.0f);
    return std::floor(static_cast<float>(triangleOrdinal + 1u) * safeRatio) >
           std::floor(static_cast<float>(triangleOrdinal) * safeRatio);
}

static Vertex finalizeAccum(const AccumVertex& acc) {
    Vertex v{};
    const float inv = acc.count > 0u ? (1.0f / static_cast<float>(acc.count)) : 1.0f;
    v.position = acc.position * inv;
    v.normal = glm::length2(acc.normal) > 1e-12f ? glm::normalize(acc.normal) : glm::vec3(0.0f, 1.0f, 0.0f);
    v.texCoord = acc.texCoord * inv;
    const glm::vec3 tangent3 = glm::vec3(acc.tangent) * inv;
    v.tangent = glm::length2(tangent3) > 1e-12f ? glm::vec4(glm::normalize(tangent3), acc.tangent.w >= 0.0f ? 1.0f : -1.0f) : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    v.color = acc.color * inv;
    return v;
}

static uint32_t expandMortonBits(uint32_t x) {
    x &= 1023u;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x << 8u)) & 0x0300F00Fu;
    x = (x | (x << 4u)) & 0x030C30C3u;
    x = (x | (x << 2u)) & 0x09249249u;
    return x;
}

static uint32_t mortonKey(const glm::vec3& p, const BoundingBox& bounds, const glm::vec3& extent) {
    const glm::vec3 n = glm::clamp((p - bounds.min) / glm::max(extent, glm::vec3(1e-6f)), glm::vec3(0.0f), glm::vec3(1.0f));
    const uint32_t x = static_cast<uint32_t>(std::clamp(n.x * 1023.0f, 0.0f, 1023.0f));
    const uint32_t y = static_cast<uint32_t>(std::clamp(n.y * 1023.0f, 0.0f, 1023.0f));
    const uint32_t z = static_cast<uint32_t>(std::clamp(n.z * 1023.0f, 0.0f, 1023.0f));
    return expandMortonBits(x) | (expandMortonBits(y) << 1u) | (expandMortonBits(z) << 2u);
}

static void flushClusterPrimitive(
    NaniteLikeLodData& lod,
    uint32_t clusterFirstIndex,
    uint32_t clusterIndexCount,
    int32_t materialIndex,
    const BoundingBox& clusterBounds
) {
    if (clusterIndexCount == 0u) {
        return;
    }

    Primitive cluster{};
    cluster.firstIndex = clusterFirstIndex;
    cluster.indexCount = clusterIndexCount;
    cluster.firstVertex = 0u;
    cluster.vertexCount = static_cast<uint32_t>(lod.vertices.size());
    cluster.materialIndex = materialIndex;
    cluster.boundingBox = clusterBounds;
    lod.primitives.push_back(cluster);
}

static NaniteLikeLodData buildQuantizedLod(
    const std::vector<Vertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<Primitive>& primitives,
    float ratio,
    uint32_t clusterTriangleCount
) {
    NaniteLikeLodData lod{};
    lod.ratio = ratio;
    if (vertices.empty() || indices.empty() || primitives.empty()) {
        return lod;
    }

    BoundingBox bounds{};
    for (const Vertex& v : vertices) {
        bounds.extend(v.position);
    }

    const glm::vec3 extent = glm::max(bounds.getExtent(), glm::vec3(1e-6f));
    const float maxExtent = std::max(std::max(extent.x, extent.y), extent.z);
    const float safeRatio = std::clamp(ratio, 0.01f, 1.0f);
    const float cellSize = std::max(maxExtent * 0.001f, maxExtent * std::sqrt(1.0f / safeRatio) * 0.004f);
    lod.lodError = std::max(cellSize * 0.8660254f, maxExtent * (1.0f - safeRatio) * 0.002f);

    std::unordered_map<QuantizedKey, uint32_t, QuantizedKeyHash> keyToVertex;
    std::vector<AccumVertex> accum;
    std::vector<uint32_t> remap(vertices.size(), 0u);
    keyToVertex.reserve(vertices.size());
    accum.reserve(vertices.size());

    for (uint32_t i = 0u; i < static_cast<uint32_t>(vertices.size()); ++i) {
        const Vertex& v = vertices[i];
        const QuantizedKey key = quantizePosition(v.position, bounds.min, cellSize);
        auto it = keyToVertex.find(key);
        uint32_t dst = 0u;
        if (it == keyToVertex.end()) {
            dst = static_cast<uint32_t>(accum.size());
            keyToVertex.emplace(key, dst);
            accum.push_back(AccumVertex{});
        } else {
            dst = it->second;
        }

        remap[i] = dst;
        AccumVertex& a = accum[dst];
        a.position += v.position;
        a.normal += v.normal;
        a.texCoord += v.texCoord;
        a.tangent += v.tangent;
        a.color += v.color;
        a.count++;
    }

    lod.vertices.resize(accum.size());
    for (size_t i = 0; i < accum.size(); ++i) {
        lod.vertices[i] = finalizeAccum(accum[i]);
    }

    lod.indices.reserve(indices.size());
    lod.primitives.reserve(primitives.size());
    const uint32_t clusterIndexLimit = std::max(1u, clusterTriangleCount) * 3u;
    DroppedTriangleErrorStats droppedTriangleError;

    for (const Primitive& primitive : primitives) {
        if (!primitive.hasIndices()) {
            continue;
        }

        uint32_t clusterFirstIndex = static_cast<uint32_t>(lod.indices.size());
        uint32_t clusterIndexCount = 0u;
        BoundingBox clusterBounds{};

        const uint32_t end = primitive.firstIndex + primitive.indexCount;
        uint32_t triangleOrdinal = 0u;
        for (uint32_t k = primitive.firstIndex; k + 2u < end && k + 2u < static_cast<uint32_t>(indices.size()); k += 3u) {
            const uint32_t currentTriangleOrdinal = triangleOrdinal++;
            const uint32_t srcIa = primitive.firstVertex + indices[k + 0u];
            const uint32_t srcIb = primitive.firstVertex + indices[k + 1u];
            const uint32_t srcIc = primitive.firstVertex + indices[k + 2u];
            if (srcIa >= vertices.size() || srcIb >= vertices.size() || srcIc >= vertices.size()) {
                continue;
            }
            if (!shouldKeepTriangle(currentTriangleOrdinal, safeRatio)) {
                droppedTriangleError.add(triangleMaxEdgeLength(vertices[srcIa], vertices[srcIb], vertices[srcIc]));
                continue;
            }

            const uint32_t ia = srcIa;
            const uint32_t ib = srcIb;
            const uint32_t ic = srcIc;
            if (ia >= remap.size() || ib >= remap.size() || ic >= remap.size()) {
                continue;
            }

            const uint32_t a = remap[ia];
            const uint32_t b = remap[ib];
            const uint32_t c = remap[ic];
            if (a == b || b == c || a == c) {
                continue;
            }
            if (!triangleHasArea(lod.vertices[a], lod.vertices[b], lod.vertices[c])) {
                continue;
            }

            lod.indices.push_back(a);
            lod.indices.push_back(b);
            lod.indices.push_back(c);
            clusterBounds.extend(lod.vertices[a].position);
            clusterBounds.extend(lod.vertices[b].position);
            clusterBounds.extend(lod.vertices[c].position);
            clusterIndexCount += 3u;

            if (clusterIndexCount >= clusterIndexLimit) {
                flushClusterPrimitive(lod, clusterFirstIndex, clusterIndexCount, primitive.materialIndex, clusterBounds);
                clusterFirstIndex = static_cast<uint32_t>(lod.indices.size());
                clusterIndexCount = 0u;
                clusterBounds = {};
            }
        }

        flushClusterPrimitive(lod, clusterFirstIndex, clusterIndexCount, primitive.materialIndex, clusterBounds);
    }

    lod.lodError = std::max(lod.lodError, droppedTriangleError.estimate(safeRatio));
    return lod;
}

static NaniteLikeLodData buildSampledTriangleLod(
    const std::vector<Vertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<Primitive>& primitives,
    float ratio,
    uint32_t clusterTriangleCount
) {
    NaniteLikeLodData lod{};
    lod.ratio = ratio;
    if (vertices.empty() || indices.empty() || primitives.empty()) {
        return lod;
    }

    BoundingBox bounds{};
    for (const Vertex& v : vertices) {
        bounds.extend(v.position);
    }

    const glm::vec3 extent = glm::max(bounds.getExtent(), glm::vec3(1e-6f));
    const float maxExtent = std::max(std::max(extent.x, extent.y), extent.z);
    const float safeRatio = std::clamp(ratio, 0.01f, 1.0f);
    lod.lodError = std::max(maxExtent * (1.0f - safeRatio) * 0.01f, maxExtent * 0.001f);
    lod.vertices = vertices;
    lod.indices.reserve(static_cast<size_t>(static_cast<float>(indices.size()) * safeRatio) + 3u);
    lod.primitives.reserve(primitives.size());

    const uint32_t clusterIndexLimit = std::max(1u, clusterTriangleCount) * 3u;
    DroppedTriangleErrorStats droppedTriangleError;
    for (const Primitive& primitive : primitives) {
        if (!primitive.hasIndices()) {
            continue;
        }

        uint32_t clusterFirstIndex = static_cast<uint32_t>(lod.indices.size());
        uint32_t clusterIndexCount = 0u;
        BoundingBox clusterBounds{};

        const uint32_t end = primitive.firstIndex + primitive.indexCount;
        uint32_t triangleOrdinal = 0u;
        for (uint32_t k = primitive.firstIndex; k + 2u < end && k + 2u < static_cast<uint32_t>(indices.size()); k += 3u) {
            const uint32_t currentTriangleOrdinal = triangleOrdinal++;
            const uint32_t ia = primitive.firstVertex + indices[k + 0u];
            const uint32_t ib = primitive.firstVertex + indices[k + 1u];
            const uint32_t ic = primitive.firstVertex + indices[k + 2u];
            if (ia >= vertices.size() || ib >= vertices.size() || ic >= vertices.size()) {
                continue;
            }
            if (!shouldKeepTriangle(currentTriangleOrdinal, safeRatio)) {
                droppedTriangleError.add(triangleMaxEdgeLength(vertices[ia], vertices[ib], vertices[ic]));
                continue;
            }
            if (ia == ib || ib == ic || ia == ic) {
                continue;
            }
            if (!triangleHasArea(vertices[ia], vertices[ib], vertices[ic])) {
                continue;
            }

            lod.indices.push_back(ia);
            lod.indices.push_back(ib);
            lod.indices.push_back(ic);
            clusterBounds.extend(vertices[ia].position);
            clusterBounds.extend(vertices[ib].position);
            clusterBounds.extend(vertices[ic].position);
            clusterIndexCount += 3u;

            if (clusterIndexCount >= clusterIndexLimit) {
                flushClusterPrimitive(lod, clusterFirstIndex, clusterIndexCount, primitive.materialIndex, clusterBounds);
                clusterFirstIndex = static_cast<uint32_t>(lod.indices.size());
                clusterIndexCount = 0u;
                clusterBounds = {};
            }
        }

        flushClusterPrimitive(lod, clusterFirstIndex, clusterIndexCount, primitive.materialIndex, clusterBounds);
    }

    lod.lodError = std::max(lod.lodError, droppedTriangleError.estimate(safeRatio));
    return lod;
}

static NaniteLikeLodData buildClusterGroupLod(
    const std::vector<Vertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<Primitive>& clusters,
    float ratio,
    uint32_t clusterTriangleCount,
    uint32_t groupClusterCount
) {
    NaniteLikeLodData lod{};
    lod.ratio = ratio;
    if (vertices.empty() || indices.empty() || clusters.empty()) {
        return lod;
    }

    BoundingBox bounds{};
    for (const Vertex& v : vertices) {
        bounds.extend(v.position);
    }

    const glm::vec3 extent = glm::max(bounds.getExtent(), glm::vec3(1e-6f));
    const float maxExtent = std::max(std::max(extent.x, extent.y), extent.z);
    const float safeRatio = std::clamp(ratio, 0.01f, 1.0f);
    lod.lodError = std::max(maxExtent * (1.0f - safeRatio) * 0.01f, maxExtent * 0.001f);
    lod.vertices = vertices;
    lod.indices.reserve(static_cast<size_t>(static_cast<float>(indices.size()) * safeRatio) + 3u);
    lod.primitives.reserve(clusters.size());

    const uint32_t safeGroupClusterCount = std::max(1u, groupClusterCount);
    const uint32_t clusterIndexLimit = std::max(1u, clusterTriangleCount) * 3u;
    DroppedTriangleErrorStats droppedTriangleError;
    std::vector<ClusterGroupEntry> sortedClusters;
    sortedClusters.reserve(clusters.size());
    for (uint32_t i = 0u; i < static_cast<uint32_t>(clusters.size()); ++i) {
        const Primitive& cluster = clusters[i];
        sortedClusters.push_back(ClusterGroupEntry{
            i,
            cluster.materialIndex,
            mortonKey(cluster.boundingBox.getCenter(), bounds, extent)
        });
    }
    std::sort(sortedClusters.begin(), sortedClusters.end(), [](const ClusterGroupEntry& a, const ClusterGroupEntry& b) {
        if (a.materialIndex != b.materialIndex) {
            return a.materialIndex < b.materialIndex;
        }
        return a.spatialKey < b.spatialKey;
    });

    for (uint32_t groupFirst = 0u; groupFirst < static_cast<uint32_t>(sortedClusters.size());) {
        uint32_t groupEnd = std::min(groupFirst + safeGroupClusterCount, static_cast<uint32_t>(sortedClusters.size()));
        while (groupEnd > groupFirst + 1u && sortedClusters[groupEnd - 1u].materialIndex != sortedClusters[groupFirst].materialIndex) {
            --groupEnd;
        }
        uint32_t clusterFirstIndex = static_cast<uint32_t>(lod.indices.size());
        uint32_t clusterIndexCount = 0u;
        BoundingBox clusterBounds{};
        uint32_t triangleOrdinal = 0u;

        for (uint32_t groupIndex = groupFirst; groupIndex < groupEnd; ++groupIndex) {
            const Primitive& primitive = clusters[sortedClusters[groupIndex].clusterIndex];
            if (!primitive.hasIndices()) {
                continue;
            }

            const uint32_t end = primitive.firstIndex + primitive.indexCount;
            for (uint32_t k = primitive.firstIndex; k + 2u < end && k + 2u < static_cast<uint32_t>(indices.size()); k += 3u) {
                const uint32_t currentTriangleOrdinal = triangleOrdinal++;
                const uint32_t ia = primitive.firstVertex + indices[k + 0u];
                const uint32_t ib = primitive.firstVertex + indices[k + 1u];
                const uint32_t ic = primitive.firstVertex + indices[k + 2u];
                if (ia >= vertices.size() || ib >= vertices.size() || ic >= vertices.size()) {
                    continue;
                }
                if (!shouldKeepTriangle(currentTriangleOrdinal, safeRatio)) {
                    droppedTriangleError.add(triangleMaxEdgeLength(vertices[ia], vertices[ib], vertices[ic]));
                    continue;
                }
                if (ia == ib || ib == ic || ia == ic) {
                    continue;
                }
                if (!triangleHasArea(vertices[ia], vertices[ib], vertices[ic])) {
                    continue;
                }

                lod.indices.push_back(ia);
                lod.indices.push_back(ib);
                lod.indices.push_back(ic);
                clusterBounds.extend(vertices[ia].position);
                clusterBounds.extend(vertices[ib].position);
                clusterBounds.extend(vertices[ic].position);
                clusterIndexCount += 3u;

                if (clusterIndexCount >= clusterIndexLimit) {
                    flushClusterPrimitive(lod, clusterFirstIndex, clusterIndexCount, primitive.materialIndex, clusterBounds);
                    clusterFirstIndex = static_cast<uint32_t>(lod.indices.size());
                    clusterIndexCount = 0u;
                    clusterBounds = {};
                }
            }
        }

        flushClusterPrimitive(lod, clusterFirstIndex, clusterIndexCount, sortedClusters[groupFirst].materialIndex, clusterBounds);
        groupFirst = groupEnd;
    }

    lod.lodError = std::max(lod.lodError, droppedTriangleError.estimate(safeRatio));
    return lod;
}

}

NaniteLikeBuildResult NaniteLikeBuilder::buildDetailed(
    const std::vector<Vertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<Primitive>& primitives,
    const NaniteLikeBuildSettings& settings
) {
    NaniteLikeBuildResult result{};
    result.inputVertexCount = static_cast<uint32_t>(vertices.size());
    result.inputIndexCount = static_cast<uint32_t>(indices.size());
    result.inputPrimitiveCount = static_cast<uint32_t>(primitives.size());
    if (!settings.enabled || vertices.empty() || indices.size() < settings.minIndexCount || primitives.empty()) {
        result.notEligible = true;
        result.message = "not eligible";
        return result;
    }

    const uint32_t maxLevels = std::clamp(settings.maxLevels, 1u, 8u);
    float ratio = 0.85f;
    float previousLodError = 0.0f;
    uint32_t previousIndexCount = static_cast<uint32_t>(indices.size());
    std::vector<Vertex> sourceVertices = vertices;
    std::vector<uint32_t> sourceIndices = indices;
    std::vector<Primitive> sourcePrimitives = primitives;

    while (result.lods.size() + 1u < maxLevels && ratio >= settings.minReductionRatio) {
        NaniteLikeLodData lod{};
        if (result.lods.empty()) {
            lod = buildQuantizedLod(sourceVertices, sourceIndices, sourcePrimitives, ratio, settings.clusterTriangleCount);
            if (lod.indices.empty() || lod.primitives.empty() ||
                lod.indices.size() >= static_cast<size_t>(previousIndexCount * 99u / 100u)) {
                lod = buildSampledTriangleLod(sourceVertices, sourceIndices, sourcePrimitives, ratio, settings.clusterTriangleCount);
            }
        } else {
            lod = buildClusterGroupLod(sourceVertices, sourceIndices, sourcePrimitives, ratio, settings.clusterTriangleCount, 4u);
        }
        if (lod.indices.empty() || lod.primitives.empty() ||
            lod.indices.size() >= static_cast<size_t>(previousIndexCount * 99u / 100u)) {
            lod = buildSampledTriangleLod(sourceVertices, sourceIndices, sourcePrimitives, ratio, settings.clusterTriangleCount);
        }
        if (lod.indices.empty() || lod.primitives.empty()) {
            result.rejectedEmpty++;
            ratio *= 0.75f;
            continue;
        }
        if (lod.indices.size() < static_cast<size_t>(indices.size() / 5u)) {
            result.rejectedTooSmall++;
            ratio *= 0.75f;
            continue;
        }
        if (lod.indices.size() >= static_cast<size_t>(previousIndexCount * 99u / 100u)) {
            result.rejectedNoReduction++;
            ratio *= 0.75f;
            continue;
        }

        lod.lodError = std::max(lod.lodError, previousLodError * 1.15f);
        previousLodError = lod.lodError;
        previousIndexCount = static_cast<uint32_t>(lod.indices.size());
        sourceVertices = lod.vertices;
        sourceIndices = lod.indices;
        sourcePrimitives = lod.primitives;
        result.lods.push_back(std::move(lod));
        ratio *= 0.75f;
    }

    if (result.lods.empty()) {
        result.message = "no valid LOD generated";
        std::cout << "Nanite-like LOD skipped: indices=" << indices.size()
                  << " vertices=" << vertices.size()
                  << " primitives=" << primitives.size()
                  << " rejectedEmpty=" << result.rejectedEmpty
                  << " rejectedTooSmall=" << result.rejectedTooSmall
                  << " rejectedNoReduction=" << result.rejectedNoReduction
                  << std::endl;
    } else {
        result.message = "built " + std::to_string(result.lods.size()) + " hierarchical cluster-group LOD levels";
    }

    return result;
}

std::vector<NaniteLikeLodData> NaniteLikeBuilder::build(
    const std::vector<Vertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<Primitive>& primitives,
    const NaniteLikeBuildSettings& settings
) {
    return buildDetailed(vertices, indices, primitives, settings).lods;
}

uint32_t NaniteLikeBuilder::chooseLod(float screenCoverage, uint32_t lodCount) {
    if (lodCount <= 1u) {
        return 0u;
    }

    const float c = std::clamp(screenCoverage, 0.0f, 1.0f);
    if (c > 0.04f) return 0u;
    if (c > 0.012f) return std::min(1u, lodCount - 1u);
    if (c > 0.003f) return std::min(2u, lodCount - 1u);
    if (c > 0.001f) return std::min(3u, lodCount - 1u);
    return lodCount - 1u;
}

float NaniteLikeBuilder::estimateScreenCoverage(const BoundingBox& bounds, const glm::mat4& transform, const glm::mat4& viewProjection) {
    if (bounds.min.x > bounds.max.x || bounds.min.y > bounds.max.y || bounds.min.z > bounds.max.z) {
        return 1.0f;
    }

    const glm::vec3 corners[8] = {
        {bounds.min.x, bounds.min.y, bounds.min.z},
        {bounds.max.x, bounds.min.y, bounds.min.z},
        {bounds.min.x, bounds.max.y, bounds.min.z},
        {bounds.max.x, bounds.max.y, bounds.min.z},
        {bounds.min.x, bounds.min.y, bounds.max.z},
        {bounds.max.x, bounds.min.y, bounds.max.z},
        {bounds.min.x, bounds.max.y, bounds.max.z},
        {bounds.max.x, bounds.max.y, bounds.max.z},
    };

    glm::vec2 minNdc(std::numeric_limits<float>::max());
    glm::vec2 maxNdc(std::numeric_limits<float>::lowest());
    bool anyValid = false;
    const glm::mat4 mvp = viewProjection * transform;

    for (const glm::vec3& p : corners) {
        const glm::vec4 c = mvp * glm::vec4(p, 1.0f);
        if (c.w <= 1e-6f) {
            continue;
        }
        const glm::vec2 ndc = glm::vec2(c.x, c.y) / c.w;
        minNdc = glm::min(minNdc, ndc);
        maxNdc = glm::max(maxNdc, ndc);
        anyValid = true;
    }

    if (!anyValid) {
        return 1.0f;
    }

    minNdc = glm::clamp(minNdc, glm::vec2(-1.0f), glm::vec2(1.0f));
    maxNdc = glm::clamp(maxNdc, glm::vec2(-1.0f), glm::vec2(1.0f));
    const glm::vec2 extent = glm::max(maxNdc - minNdc, glm::vec2(0.0f));
    const float areaCoverage = (extent.x * extent.y) * 0.25f;
    const float linearCoverage = std::max(extent.x, extent.y) * 0.5f;
    return std::clamp(std::max(areaCoverage, linearCoverage), 0.0f, 1.0f);
}

}
