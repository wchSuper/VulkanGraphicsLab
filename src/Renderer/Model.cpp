#include "Renderer/Model.h"
#include "Renderer/NaniteLike.h"

#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_INCLUDE_STB_IMAGE
#define TINYGLTF_NO_STB_IMAGE_WRITE
#include <stb_image.h>
#include <tiny_gltf.h>

#include <cmath>
#include <algorithm>
#include <numbers>
#include <random>
#include <array>
#include <unordered_set>

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

namespace vkgltf {

static bool isBoundingBoxValid(const BoundingBox& bounds) {
    return bounds.min.x <= bounds.max.x && bounds.min.y <= bounds.max.y && bounds.min.z <= bounds.max.z;
}

static bool intersectsFrustum(const BoundingBox& bounds, const glm::mat4& transform, const glm::mat4& viewProjection) {
    if (!isBoundingBoxValid(bounds)) {
        return true;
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

    glm::vec4 clipCorners[8];
    const glm::mat4 mvp = viewProjection * transform;
    for (int i = 0; i < 8; i++) {
        clipCorners[i] = mvp * glm::vec4(corners[i], 1.0f);
    }

    bool outsideLeft = true;
    bool outsideRight = true;
    bool outsideBottom = true;
    bool outsideTop = true;
    bool outsideNear = true;
    bool outsideFar = true;
    for (const glm::vec4& c : clipCorners) {
        outsideLeft = outsideLeft && (c.x < -c.w);
        outsideRight = outsideRight && (c.x > c.w);
        outsideBottom = outsideBottom && (c.y < -c.w);
        outsideTop = outsideTop && (c.y > c.w);
        outsideNear = outsideNear && (c.z < 0.0f);
        outsideFar = outsideFar && (c.z > c.w);
    }

    return !(outsideLeft || outsideRight || outsideBottom || outsideTop || outsideNear || outsideFar);
}

static BoundingBox transformBoundingBox(const BoundingBox& bounds, const glm::mat4& transform) {
    BoundingBox transformed;
    if (!isBoundingBoxValid(bounds)) {
        return transformed;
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

    for (const glm::vec3& corner : corners) {
        transformed.extend(glm::vec3(transform * glm::vec4(corner, 1.0f)));
    }

    return transformed;
}

static float maxTransformScale(const glm::mat4& transform) {
    const float sx = glm::length(glm::vec3(transform[0]));
    const float sy = glm::length(glm::vec3(transform[1]));
    const float sz = glm::length(glm::vec3(transform[2]));
    return std::max(std::max(sx, sy), sz);
}

static float naniteLikeLodDistance(const BoundingBox& worldBounds, const glm::vec3& cameraPosition, float distanceFloorScale) {
    const float centerDistance = glm::length(worldBounds.getCenter() - cameraPosition);
    const float radius = std::max(worldBounds.getRadius(), 1e-4f);
    const float surfaceDistance = std::max(centerDistance - radius, 0.0f);
    return std::max(surfaceDistance, radius * std::clamp(distanceFloorScale, 0.0f, 1.0f));
}

static uint32_t chooseNaniteLikeLodForMesh(
    const Mesh& mesh,
    const BoundingBox& worldBounds,
    const glm::vec3& cameraPosition,
    float projectionScalePixels,
    float pixelErrorBudget,
    float worldErrorScale,
    float distanceFloorScale,
    int32_t forcedLodLevel
) {
    if (forcedLodLevel >= 0) {
        const uint32_t maxLodLevel = mesh.getNaniteLikeLodCount() - 1u;
        return std::min(static_cast<uint32_t>(forcedLodLevel), maxLodLevel);
    }

    const float distanceToBounds = naniteLikeLodDistance(worldBounds, cameraPosition, distanceFloorScale);
    return mesh.chooseNaniteLikeLod(distanceToBounds, projectionScalePixels, pixelErrorBudget, worldErrorScale);
}

static glm::vec4 pickTangent(const glm::vec3& n) {
    const glm::vec3 up = (std::abs(n.y) < 0.999f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
    glm::vec3 t = glm::normalize(glm::cross(up, n));
    return glm::vec4(t, 1.0f);
}

static Vertex lerpVertex(const Vertex& a, const Vertex& b, float t) {
    Vertex v{};
    v.position = glm::mix(a.position, b.position, t);
    glm::vec3 n = glm::mix(a.normal, b.normal, t);
    v.normal = (glm::dot(n, n) > 1e-12f) ? glm::normalize(n) : glm::vec3(0.0f, 1.0f, 0.0f);
    v.texCoord = glm::mix(a.texCoord, b.texCoord, t);
    glm::vec3 tan = glm::mix(glm::vec3(a.tangent), glm::vec3(b.tangent), t);
    tan = (glm::dot(tan, tan) > 1e-12f) ? glm::normalize(tan) : glm::vec3(pickTangent(v.normal));
    v.tangent = glm::vec4(tan, (a.tangent.w + b.tangent.w) < 0.0f ? -1.0f : 1.0f);
    v.color = glm::mix(a.color, b.color, t);
    return v;
}

static BoundingBox boundsFromIndexRange(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices, uint32_t firstIndex, uint32_t indexCount) {
    BoundingBox bounds{};
    bool valid = false;
    for (uint32_t k = 0; k < indexCount; ++k) {
        const uint32_t idx = indices[static_cast<size_t>(firstIndex) + k];
        if (idx >= vertices.size()) {
            continue;
        }
        bounds.extend(vertices[idx].position);
        valid = true;
    }
    if (!valid) {
        bounds.min = glm::vec3(0.0f);
        bounds.max = glm::vec3(0.0f);
    }
    return bounds;
}

static uint64_t edgeKey(uint32_t a, uint32_t b) {
    const uint32_t lo = std::min(a, b);
    const uint32_t hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

struct WeldPositionKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    bool operator==(const WeldPositionKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct WeldPositionKeyHash {
    size_t operator()(const WeldPositionKey& key) const {
        size_t h = std::hash<int64_t>()(key.x);
        h ^= std::hash<int64_t>()(key.y) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(key.z) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }
};

static WeldPositionKey makeWeldPositionKey(const glm::vec3& p, float invTolerance) {
    return {
        static_cast<int64_t>(std::llround(static_cast<double>(p.x * invTolerance))),
        static_cast<int64_t>(std::llround(static_cast<double>(p.y * invTolerance))),
        static_cast<int64_t>(std::llround(static_cast<double>(p.z * invTolerance)))
    };
}

static WeldPositionKey makeWeldCellKey(const glm::vec3& p, float invTolerance) {
    return {
        static_cast<int64_t>(std::floor(static_cast<double>(p.x * invTolerance))),
        static_cast<int64_t>(std::floor(static_cast<double>(p.y * invTolerance))),
        static_cast<int64_t>(std::floor(static_cast<double>(p.z * invTolerance)))
    };
}

struct WeldCluster {
    glm::vec3 positionSum{0.0f};
    glm::vec2 texCoordSum{0.0f};
    glm::vec4 colorSum{0.0f};
    glm::vec3 normalSum{0.0f};
    glm::vec3 tangentSum{0.0f};
    float tangentSignSum = 0.0f;
    uint32_t count = 0;
    uint32_t outputIndex = 0;
};

struct CatmullClarkFace {
    std::vector<uint32_t> vertices;
    uint32_t primitiveIndex = 0;
};

struct CatmullClarkEdge {
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t canonicalA = 0;
    uint32_t canonicalB = 0;
    std::vector<uint32_t> faces;
    uint32_t pointIndex = 0;
    bool crease = false;
};

struct SourceTriangleFace {
    uint32_t v[3] = {0, 0, 0};
    uint32_t primitiveIndex = 0;
    glm::vec3 normal{0.0f};
    bool consumed = false;
};

struct OutputNormalGroup {
    glm::vec3 normalSum{0.0f};
    uint32_t outputIndex = 0;
};

static Vertex averageVertices(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices) {
    Vertex out{};
    if (indices.empty()) {
        out.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        out.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        out.color = glm::vec4(1.0f);
        return out;
    }

    glm::vec3 normal(0.0f);
    glm::vec3 tangent(0.0f);
    float tangentSign = 0.0f;
    for (uint32_t idx : indices) {
        const Vertex& v = vertices[idx];
        out.position += v.position;
        normal += v.normal;
        out.texCoord += v.texCoord;
        tangent += glm::vec3(v.tangent);
        tangentSign += v.tangent.w;
        out.color += v.color;
    }

    const float inv = 1.0f / static_cast<float>(indices.size());
    out.position *= inv;
    out.normal = glm::dot(normal, normal) > 1e-12f ? glm::normalize(normal) : glm::vec3(0.0f, 1.0f, 0.0f);
    out.texCoord *= inv;
    tangent *= inv;
    out.tangent = glm::vec4(glm::dot(tangent, tangent) > 1e-12f ? glm::normalize(tangent) : glm::vec3(pickTangent(out.normal)), tangentSign < 0.0f ? -1.0f : 1.0f);
    out.color *= inv;
    return out;
}

static Vertex catmullClarkBlendVertex(const Vertex& base, const glm::vec3& position, const glm::vec2& texCoord, const glm::vec4& color) {
    Vertex out = base;
    out.position = position;
    out.texCoord = texCoord;
    out.color = color;
    return out;
}

static glm::vec3 catmullClarkFaceNormal(const std::vector<Vertex>& vertices, const CatmullClarkFace& face) {
    if (face.vertices.size() < 3) {
        return glm::vec3(0.0f, 1.0f, 0.0f);
    }

    glm::vec3 center(0.0f);
    uint32_t count = 0;
    for (uint32_t index : face.vertices) {
        if (index >= vertices.size()) {
            continue;
        }
        center += vertices[index].position;
        count++;
    }
    if (count == 0) {
        return glm::vec3(0.0f, 1.0f, 0.0f);
    }
    center /= static_cast<float>(count);

    glm::vec3 normal(0.0f);
    for (size_t i = 0; i < face.vertices.size(); ++i) {
        const uint32_t ia = face.vertices[i];
        const uint32_t ib = face.vertices[(i + 1) % face.vertices.size()];
        if (ia >= vertices.size() || ib >= vertices.size()) {
            continue;
        }
        normal += glm::cross(vertices[ia].position - center, vertices[ib].position - center);
    }
    if (glm::dot(normal, normal) > 1e-20f) {
        return glm::normalize(normal);
    }

    glm::vec3 fallback(0.0f);
    for (uint32_t index : face.vertices) {
        if (index < vertices.size()) {
            fallback += vertices[index].normal;
        }
    }
    return glm::dot(fallback, fallback) > 1e-12f ? glm::normalize(fallback) : glm::vec3(0.0f, 1.0f, 0.0f);
}

static void rebuildSurfaceNormalsAndTangents(std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices) {
    std::vector<glm::vec3> normals(vertices.size(), glm::vec3(0.0f));
    for (uint32_t k = 0; k + 2 < indices.size(); k += 3) {
        const uint32_t i0 = indices[k + 0];
        const uint32_t i1 = indices[k + 1];
        const uint32_t i2 = indices[k + 2];
        if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) {
            continue;
        }
        const glm::vec3 e1 = vertices[i1].position - vertices[i0].position;
        const glm::vec3 e2 = vertices[i2].position - vertices[i0].position;
        const glm::vec3 n = glm::cross(e1, e2);
        if (glm::dot(n, n) <= 1e-20f) {
            continue;
        }
        normals[i0] += n;
        normals[i1] += n;
        normals[i2] += n;
    }

    for (size_t i = 0; i < vertices.size(); ++i) {
        vertices[i].normal = glm::dot(normals[i], normals[i]) > 1e-12f ? glm::normalize(normals[i]) : vertices[i].normal;
        if (glm::dot(vertices[i].normal, vertices[i].normal) <= 1e-12f) {
            vertices[i].normal = glm::vec3(0.0f, 1.0f, 0.0f);
        }
        vertices[i].tangent = pickTangent(vertices[i].normal);
    }
}

static void rebuildSurfaceNormalsAndTangentsWithSharpSplits(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices, std::vector<Primitive>& primitives) {
    if (vertices.empty() || indices.empty()) {
        return;
    }

    const float normalGroupDotThreshold = 0.75f;
    std::vector<std::vector<OutputNormalGroup>> normalGroups(vertices.size());
    std::vector<Vertex> outputVertices;
    outputVertices.reserve(vertices.size());

    auto outputIndexForCorner = [&](uint32_t sourceIndex, const glm::vec3& faceNormal, const glm::vec3& weightedNormal) -> uint32_t {
        std::vector<OutputNormalGroup>& groups = normalGroups[sourceIndex];
        for (OutputNormalGroup& group : groups) {
            if (glm::dot(glm::normalize(group.normalSum), faceNormal) >= normalGroupDotThreshold) {
                group.normalSum += weightedNormal;
                return group.outputIndex;
            }
        }

        OutputNormalGroup group{};
        group.normalSum = weightedNormal;
        group.outputIndex = static_cast<uint32_t>(outputVertices.size());
        outputVertices.push_back(vertices[sourceIndex]);
        groups.push_back(group);
        return group.outputIndex;
    };

    for (uint32_t k = 0; k + 2 < static_cast<uint32_t>(indices.size()); k += 3) {
        const uint32_t i0 = indices[k + 0];
        const uint32_t i1 = indices[k + 1];
        const uint32_t i2 = indices[k + 2];
        if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) {
            continue;
        }

        const glm::vec3 e1 = vertices[i1].position - vertices[i0].position;
        const glm::vec3 e2 = vertices[i2].position - vertices[i0].position;
        const glm::vec3 weightedNormal = glm::cross(e1, e2);
        if (glm::dot(weightedNormal, weightedNormal) <= 1e-20f) {
            continue;
        }

        const glm::vec3 faceNormal = glm::normalize(weightedNormal);
        indices[k + 0] = outputIndexForCorner(i0, faceNormal, weightedNormal);
        indices[k + 1] = outputIndexForCorner(i1, faceNormal, weightedNormal);
        indices[k + 2] = outputIndexForCorner(i2, faceNormal, weightedNormal);
    }

    for (const std::vector<OutputNormalGroup>& groups : normalGroups) {
        for (const OutputNormalGroup& group : groups) {
            if (group.outputIndex >= outputVertices.size()) {
                continue;
            }
            outputVertices[group.outputIndex].normal = glm::dot(group.normalSum, group.normalSum) > 1e-12f ? glm::normalize(group.normalSum) : outputVertices[group.outputIndex].normal;
            if (glm::dot(outputVertices[group.outputIndex].normal, outputVertices[group.outputIndex].normal) <= 1e-12f) {
                outputVertices[group.outputIndex].normal = glm::vec3(0.0f, 1.0f, 0.0f);
            }
            outputVertices[group.outputIndex].tangent = pickTangent(outputVertices[group.outputIndex].normal);
        }
    }

    vertices = std::move(outputVertices);
    for (Primitive& primitive : primitives) {
        primitive.vertexCount = static_cast<uint32_t>(vertices.size());
        primitive.boundingBox = boundsFromIndexRange(vertices, indices, primitive.firstIndex, primitive.indexCount);
    }
}

static void appendQuad(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices,
                       const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2, const glm::vec3& p3,
                       const glm::vec3& normal) {
    const uint32_t base = static_cast<uint32_t>(vertices.size());

    Vertex v0{};
    v0.position = p0;
    v0.normal = normal;
    v0.texCoord = glm::vec2(0.0f, 0.0f);
    v0.tangent = pickTangent(normal);
    v0.color = glm::vec4(1.0f);

    Vertex v1 = v0;
    v1.position = p1;
    v1.texCoord = glm::vec2(1.0f, 0.0f);

    Vertex v2 = v0;
    v2.position = p2;
    v2.texCoord = glm::vec2(1.0f, 1.0f);

    Vertex v3 = v0;
    v3.position = p3;
    v3.texCoord = glm::vec2(0.0f, 1.0f);

    vertices.push_back(v0);
    vertices.push_back(v1);
    vertices.push_back(v2);
    vertices.push_back(v3);

    indices.push_back(base + 0);
    indices.push_back(base + 1);
    indices.push_back(base + 2);
    indices.push_back(base + 2);
    indices.push_back(base + 3);
    indices.push_back(base + 0);
}

static void buildCube(const PrimitiveParams& params, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const glm::vec3 half = params.size * 0.5f;
    const float x = half.x;
    const float y = half.y;
    const float z = half.z;

    vertices.clear();
    indices.clear();
    vertices.reserve(24);
    indices.reserve(36);

    appendQuad(vertices, indices,
               glm::vec3(-x, -y,  z), glm::vec3( x, -y,  z), glm::vec3( x,  y,  z), glm::vec3(-x,  y,  z),
               glm::vec3(0.0f, 0.0f, 1.0f));

    appendQuad(vertices, indices,
               glm::vec3( x, -y, -z), glm::vec3(-x, -y, -z), glm::vec3(-x,  y, -z), glm::vec3( x,  y, -z),
               glm::vec3(0.0f, 0.0f, -1.0f));

    appendQuad(vertices, indices,
               glm::vec3( x, -y,  z), glm::vec3( x, -y, -z), glm::vec3( x,  y, -z), glm::vec3( x,  y,  z),
               glm::vec3(1.0f, 0.0f, 0.0f));

    appendQuad(vertices, indices,
               glm::vec3(-x, -y, -z), glm::vec3(-x, -y,  z), glm::vec3(-x,  y,  z), glm::vec3(-x,  y, -z),
               glm::vec3(-1.0f, 0.0f, 0.0f));

    appendQuad(vertices, indices,
               glm::vec3(-x,  y,  z), glm::vec3( x,  y,  z), glm::vec3( x,  y, -z), glm::vec3(-x,  y, -z),
               glm::vec3(0.0f, 1.0f, 0.0f));

    appendQuad(vertices, indices,
               glm::vec3(-x, -y, -z), glm::vec3( x, -y, -z), glm::vec3( x, -y,  z), glm::vec3(-x, -y,  z),
               glm::vec3(0.0f, -1.0f, 0.0f));
}

static void buildPlane(const PrimitiveParams& params, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const float w = params.size.x;
    const float d = params.size.z;
    const float hx = w * 0.5f;
    const float hz = d * 0.5f;

    vertices.clear();
    indices.clear();

    Vertex v0{};
    v0.position = glm::vec3(-hx, 0.0f, -hz);
    v0.normal = glm::vec3(0.0f, 1.0f, 0.0f);
    v0.texCoord = glm::vec2(0.0f, 0.0f);
    v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    v0.color = glm::vec4(1.0f);

    Vertex v1 = v0;
    v1.position = glm::vec3(hx, 0.0f, -hz);
    v1.texCoord = glm::vec2(1.0f, 0.0f);

    Vertex v2 = v0;
    v2.position = glm::vec3(hx, 0.0f, hz);
    v2.texCoord = glm::vec2(1.0f, 1.0f);

    Vertex v3 = v0;
    v3.position = glm::vec3(-hx, 0.0f, hz);
    v3.texCoord = glm::vec2(0.0f, 1.0f);

    vertices = {v0, v1, v2, v3};
    indices = {0, 2, 1, 2, 0, 3};
}

static void buildCloth(const PrimitiveParams& params, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const int cols = std::max(2, params.slices);
    const int rows = std::max(2, params.stacks);

    const float w = params.size.x;
    const float d = params.size.z;
    const float hx = w * 0.5f;
    const float hz = d * 0.5f;

    vertices.clear();
    indices.clear();

    vertices.reserve(static_cast<size_t>(cols) * static_cast<size_t>(rows));
    indices.reserve(static_cast<size_t>(cols - 1) * static_cast<size_t>(rows - 1) * 6ull);

    for (int y = 0; y < rows; y++) {
        const float v = (rows == 1) ? 0.0f : static_cast<float>(y) / static_cast<float>(rows - 1);
        const float z = glm::mix(-hz, hz, v);
        for (int x = 0; x < cols; x++) {
            const float u = (cols == 1) ? 0.0f : static_cast<float>(x) / static_cast<float>(cols - 1);
            const float px = glm::mix(-hx, hx, u);

            Vertex vert{};
            vert.position = glm::vec3(px, 0.0f, z);
            vert.normal = glm::vec3(0.0f, 1.0f, 0.0f);
            vert.texCoord = glm::vec2(u, v);
            vert.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            vert.color = glm::vec4(1.0f);
            vertices.push_back(vert);
        }
    }

    for (int y = 0; y < rows - 1; y++) {
        for (int x = 0; x < cols - 1; x++) {
            const uint32_t i0 = static_cast<uint32_t>(y * cols + x);
            const uint32_t i1 = i0 + 1;
            const uint32_t i2 = static_cast<uint32_t>((y + 1) * cols + x);
            const uint32_t i3 = i2 + 1;

            indices.push_back(i0);
            indices.push_back(i2);
            indices.push_back(i1);

            indices.push_back(i1);
            indices.push_back(i2);
            indices.push_back(i3);
        }
    }
}

static void buildCylinder(const PrimitiveParams& params, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const int slices = std::max(3, params.slices);
    const int stacks = std::max(1, params.stacks);
    const float r = std::max(0.0001f, params.radius);
    const float h = std::max(0.0001f, params.height);

    const float y0 = -h * 0.5f;
    const float y1 = h * 0.5f;
    const int ringVerts = slices + 1;

    vertices.clear();
    indices.clear();

    for (int i = 0; i <= stacks; i++) {
        const float t = static_cast<float>(i) / static_cast<float>(stacks);
        const float y = y0 + (y1 - y0) * t;

        for (int j = 0; j <= slices; j++) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float a = u * glm::two_pi<float>();
            const float x = glm::cos(a);
            const float z = glm::sin(a);

            const glm::vec3 n = glm::normalize(glm::vec3(x, 0.0f, z));

            Vertex v{};
            v.position = glm::vec3(r * x, y, r * z);
            v.normal = n;
            v.texCoord = glm::vec2(u, 1.0f - t);
            v.tangent = pickTangent(n);
            v.color = glm::vec4(1.0f);
            vertices.push_back(v);
        }
    }

    for (int i = 0; i < stacks; i++) {
        for (int j = 0; j < slices; j++) {
            const uint32_t i0 = static_cast<uint32_t>(i * ringVerts + j);
            const uint32_t i1 = i0 + 1;
            const uint32_t i2 = static_cast<uint32_t>((i + 1) * ringVerts + j);
            const uint32_t i3 = i2 + 1;

            indices.push_back(i0);
            indices.push_back(i2);
            indices.push_back(i1);

            indices.push_back(i1);
            indices.push_back(i2);
            indices.push_back(i3);
        }
    }

    const uint32_t topCenter = static_cast<uint32_t>(vertices.size());
    {
        Vertex c{};
        c.position = glm::vec3(0.0f, y1, 0.0f);
        c.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        c.texCoord = glm::vec2(0.5f);
        c.tangent = pickTangent(c.normal);
        c.color = glm::vec4(1.0f);
        vertices.push_back(c);

        const uint32_t rimStart = static_cast<uint32_t>(vertices.size());
        for (int j = 0; j <= slices; j++) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float a = u * glm::two_pi<float>();
            const float x = glm::cos(a);
            const float z = glm::sin(a);

            Vertex v{};
            v.position = glm::vec3(r * x, y1, r * z);
            v.normal = glm::vec3(0.0f, 1.0f, 0.0f);
            v.texCoord = glm::vec2(0.5f + x * 0.5f, 0.5f - z * 0.5f);
            v.tangent = pickTangent(v.normal);
            v.color = glm::vec4(1.0f);
            vertices.push_back(v);
        }

        for (int j = 0; j < slices; j++) {
            indices.push_back(topCenter);
            indices.push_back(rimStart + static_cast<uint32_t>(j + 1));
            indices.push_back(rimStart + static_cast<uint32_t>(j));
        }
    }

    const uint32_t bottomCenter = static_cast<uint32_t>(vertices.size());
    {
        Vertex c{};
        c.position = glm::vec3(0.0f, y0, 0.0f);
        c.normal = glm::vec3(0.0f, -1.0f, 0.0f);
        c.texCoord = glm::vec2(0.5f);
        c.tangent = pickTangent(c.normal);
        c.color = glm::vec4(1.0f);
        vertices.push_back(c);

        const uint32_t rimStart = static_cast<uint32_t>(vertices.size());
        for (int j = 0; j <= slices; j++) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float a = u * glm::two_pi<float>();
            const float x = glm::cos(a);
            const float z = glm::sin(a);

            Vertex v{};
            v.position = glm::vec3(r * x, y0, r * z);
            v.normal = glm::vec3(0.0f, -1.0f, 0.0f);
            v.texCoord = glm::vec2(0.5f + x * 0.5f, 0.5f + z * 0.5f);
            v.tangent = pickTangent(v.normal);
            v.color = glm::vec4(1.0f);
            vertices.push_back(v);
        }

        for (int j = 0; j < slices; j++) {
            indices.push_back(bottomCenter);
            indices.push_back(rimStart + static_cast<uint32_t>(j));
            indices.push_back(rimStart + static_cast<uint32_t>(j + 1));
        }
    }
}

static void buildCone(const PrimitiveParams& params, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const int slices = std::max(3, params.slices);
    const int stacks = std::max(1, params.stacks);
    const float r = std::max(0.0001f, params.radius);
    const float h = std::max(0.0001f, params.height);

    const float y0 = -h * 0.5f;
    const float y1 = h * 0.5f;
    const int ringVerts = slices + 1;
    const float k = r / h;

    vertices.clear();
    indices.clear();

    for (int i = 0; i < stacks; i++) {
        const float t = static_cast<float>(i) / static_cast<float>(stacks);
        const float y = y0 + (y1 - y0) * t;
        const float rr = r * (1.0f - t);

        for (int j = 0; j <= slices; j++) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float a = u * glm::two_pi<float>();
            const float x = glm::cos(a);
            const float z = glm::sin(a);

            const glm::vec3 n = glm::normalize(glm::vec3(x, k, z));

            Vertex v{};
            v.position = glm::vec3(rr * x, y, rr * z);
            v.normal = n;
            v.texCoord = glm::vec2(u, 1.0f - t);
            v.tangent = pickTangent(n);
            v.color = glm::vec4(1.0f);
            vertices.push_back(v);
        }
    }

    const uint32_t tipIndex = static_cast<uint32_t>(vertices.size());
    {
        Vertex tip{};
        tip.position = glm::vec3(0.0f, y1, 0.0f);
        tip.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        tip.texCoord = glm::vec2(0.5f, 0.0f);
        tip.tangent = pickTangent(tip.normal);
        tip.color = glm::vec4(1.0f);
        vertices.push_back(tip);
    }

    if (stacks > 1) {
        for (int i = 0; i < stacks - 1; i++) {
            for (int j = 0; j < slices; j++) {
                const uint32_t i0 = static_cast<uint32_t>(i * ringVerts + j);
                const uint32_t i1 = i0 + 1;
                const uint32_t i2 = static_cast<uint32_t>((i + 1) * ringVerts + j);
                const uint32_t i3 = i2 + 1;

                indices.push_back(i0);
                indices.push_back(i2);
                indices.push_back(i1);

                indices.push_back(i1);
                indices.push_back(i2);
                indices.push_back(i3);
            }
        }
    }

    {
        const uint32_t baseStart = static_cast<uint32_t>((stacks - 1) * ringVerts);
        for (int j = 0; j < slices; j++) {
            indices.push_back(baseStart + static_cast<uint32_t>(j));
            indices.push_back(tipIndex);
            indices.push_back(baseStart + static_cast<uint32_t>(j + 1));
        }
    }

    const uint32_t bottomCenter = static_cast<uint32_t>(vertices.size());
    {
        Vertex c{};
        c.position = glm::vec3(0.0f, y0, 0.0f);
        c.normal = glm::vec3(0.0f, -1.0f, 0.0f);
        c.texCoord = glm::vec2(0.5f);
        c.tangent = pickTangent(c.normal);
        c.color = glm::vec4(1.0f);
        vertices.push_back(c);

        const uint32_t rimStart = static_cast<uint32_t>(vertices.size());
        for (int j = 0; j <= slices; j++) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float a = u * glm::two_pi<float>();
            const float x = glm::cos(a);
            const float z = glm::sin(a);

            Vertex v{};
            v.position = glm::vec3(r * x, y0, r * z);
            v.normal = glm::vec3(0.0f, -1.0f, 0.0f);
            v.texCoord = glm::vec2(0.5f + x * 0.5f, 0.5f + z * 0.5f);
            v.tangent = pickTangent(v.normal);
            v.color = glm::vec4(1.0f);
            vertices.push_back(v);
        }

        for (int j = 0; j < slices; j++) {
            indices.push_back(bottomCenter);
            indices.push_back(rimStart + static_cast<uint32_t>(j));
            indices.push_back(rimStart + static_cast<uint32_t>(j + 1));
        }
    }
}

static void buildRandomConvex(const PrimitiveParams& params, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const int n = std::clamp(params.vertexCount, 4, 48);
    const float jitter = std::clamp(params.jitter, 0.0f, 1.0f);

    std::mt19937 rng(params.seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);

    std::vector<glm::vec3> pts;
    pts.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; i++) {
        glm::vec3 v(gauss(rng), gauss(rng), gauss(rng));
        float len2 = glm::dot(v, v);
        if (len2 < 1e-8f) {
            v = glm::vec3(1.0f, 0.0f, 0.0f);
            len2 = 1.0f;
        }
        v *= glm::inversesqrt(len2);

        const float s = std::max(0.05f, 1.0f + jitter * uni(rng));
        pts.push_back(v * s);
    }

    glm::vec3 centroid(0.0f);
    for (const auto& p : pts) centroid += p;
    centroid /= static_cast<float>(pts.size());

    auto faceKey = [](uint32_t a, uint32_t b, uint32_t c) -> uint64_t {
        uint32_t x = a, y = b, z = c;
        if (x > y) std::swap(x, y);
        if (y > z) std::swap(y, z);
        if (x > y) std::swap(x, y);
        return static_cast<uint64_t>(x) | (static_cast<uint64_t>(y) << 21ull) | (static_cast<uint64_t>(z) << 42ull);
    };

    std::unordered_set<uint64_t> unique;
    std::vector<std::array<uint32_t, 3>> faces;
    faces.reserve(512);

    constexpr float eps = 1e-5f;
    for (uint32_t i = 0; i < static_cast<uint32_t>(pts.size()); i++) {
        for (uint32_t j = i + 1; j < static_cast<uint32_t>(pts.size()); j++) {
            for (uint32_t k = j + 1; k < static_cast<uint32_t>(pts.size()); k++) {
                const glm::vec3 p0 = pts[i];
                const glm::vec3 p1 = pts[j];
                const glm::vec3 p2 = pts[k];
                glm::vec3 nrm = glm::cross(p1 - p0, p2 - p0);
                const float n2 = glm::dot(nrm, nrm);
                if (n2 < 1e-8f) continue;

                bool hasPos = false;
                bool hasNeg = false;
                for (uint32_t m = 0; m < static_cast<uint32_t>(pts.size()); m++) {
                    if (m == i || m == j || m == k) continue;
                    const float s = glm::dot(nrm, pts[m] - p0);
                    if (s > eps) hasPos = true;
                    else if (s < -eps) hasNeg = true;
                    if (hasPos && hasNeg) break;
                }
                if (hasPos && hasNeg) continue;

                uint32_t a = i;
                uint32_t b = j;
                uint32_t c = k;
                if (glm::dot(nrm, centroid - p0) > 0.0f) {
                    std::swap(b, c);
                }

                const uint64_t key = faceKey(a, b, c);
                if (unique.insert(key).second) {
                    faces.push_back({a, b, c});
                }
            }
        }
    }

    if (faces.size() < 4) {
        buildCube(params, vertices, indices);
        return;
    }

    vertices.clear();
    indices.clear();
    vertices.reserve(pts.size());
    indices.reserve(faces.size() * 3);

    for (size_t i = 0; i < pts.size(); i++) {
        Vertex v{};
        v.position = pts[i];
        v.normal = glm::vec3(0.0f);

        const glm::vec3 d = glm::normalize(pts[i] - centroid);
        const float u = 0.5f + std::atan2(d.z, d.x) / (glm::two_pi<float>());
        const float vcoord = 0.5f - std::asin(glm::clamp(d.y, -1.0f, 1.0f)) / std::numbers::pi_v<float>;
        v.texCoord = glm::vec2(u, vcoord);

        v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        v.color = glm::vec4(1.0f);
        vertices.push_back(v);
    }

    for (const auto& f : faces) {
        indices.push_back(f[0]);
        indices.push_back(f[1]);
        indices.push_back(f[2]);

        const glm::vec3 p0 = pts[f[0]];
        const glm::vec3 p1 = pts[f[1]];
        const glm::vec3 p2 = pts[f[2]];
        const glm::vec3 fn = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        vertices[f[0]].normal += fn;
        vertices[f[1]].normal += fn;
        vertices[f[2]].normal += fn;
    }

    for (auto& v : vertices) {
        const float l2 = glm::dot(v.normal, v.normal);
        if (l2 < 1e-8f) {
            v.normal = glm::normalize(v.position - centroid);
        } else {
            v.normal *= glm::inversesqrt(l2);
        }
        v.tangent = pickTangent(v.normal);
    }
}

static void buildSphereCommon(int slices, int stacks,
                              const std::function<void(float theta, float phi, glm::vec3& pos, glm::vec3& normal, glm::vec4& tangent)>& eval,
                              std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    slices = std::max(3, slices);
    stacks = std::max(2, stacks);

    vertices.clear();
    indices.clear();

    const int vertCols = slices + 1;
    const int vertRows = stacks + 1;
    vertices.reserve(static_cast<size_t>(vertCols) * vertRows);

    const float pi = std::numbers::pi_v<float>;

    for (int i = 0; i <= stacks; i++) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float theta = v * pi;
        for (int j = 0; j <= slices; j++) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float phi = u * (2.0f * pi);

            glm::vec3 pos;
            glm::vec3 n;
            glm::vec4 t;
            eval(theta, phi, pos, n, t);

            Vertex vert{};
            vert.position = pos;
            vert.normal = n;
            vert.texCoord = glm::vec2(u, 1.0f - v);
            vert.tangent = t;
            vert.color = glm::vec4(1.0f);
            vertices.push_back(vert);
        }
    }

    indices.reserve(static_cast<size_t>(slices) * stacks * 6);
    for (int i = 0; i < stacks; i++) {
        for (int j = 0; j < slices; j++) {
            const uint32_t i0 = static_cast<uint32_t>(i * vertCols + j);
            const uint32_t i1 = static_cast<uint32_t>((i + 1) * vertCols + j);
            const uint32_t i2 = static_cast<uint32_t>((i + 1) * vertCols + (j + 1));
            const uint32_t i3 = static_cast<uint32_t>(i * vertCols + (j + 1));

            indices.push_back(i0);
            indices.push_back(i2);
            indices.push_back(i1);
            indices.push_back(i0);
            indices.push_back(i3);
            indices.push_back(i2);
        }
    }
}

static void buildSphere(const PrimitiveParams& params, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const float r = std::max(0.0001f, params.radius);
    buildSphereCommon(
        params.slices,
        params.stacks,
        [&](float theta, float phi, glm::vec3& pos, glm::vec3& normal, glm::vec4& tangent) {
            const float st = std::sin(theta);
            const float ct = std::cos(theta);
            const float sp = std::sin(phi);
            const float cp = std::cos(phi);

            glm::vec3 unit(st * cp, ct, st * sp);
            pos = unit * r;
            normal = glm::normalize(unit);

            glm::vec3 dt(-st * sp, 0.0f, st * cp);
            if (glm::dot(dt, dt) < 1e-8f) dt = glm::vec3(1.0f, 0.0f, 0.0f);
            tangent = glm::vec4(glm::normalize(dt), 1.0f);
        },
        vertices,
        indices
    );
}

static void buildEllipsoid(const PrimitiveParams& params, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const glm::vec3 radii = glm::max(params.radii, glm::vec3(0.0001f));
    buildSphereCommon(
        params.slices,
        params.stacks,
        [&](float theta, float phi, glm::vec3& pos, glm::vec3& normal, glm::vec4& tangent) {
            const float st = std::sin(theta);
            const float ct = std::cos(theta);
            const float sp = std::sin(phi);
            const float cp = std::cos(phi);

            pos = glm::vec3(
                radii.x * st * cp,
                radii.y * ct,
                radii.z * st * sp
            );

            glm::vec3 n(
                pos.x / (radii.x * radii.x),
                pos.y / (radii.y * radii.y),
                pos.z / (radii.z * radii.z)
            );
            normal = glm::normalize(n);

            glm::vec3 dt(
                -radii.x * st * sp,
                0.0f,
                radii.z * st * cp
            );
            if (glm::dot(dt, dt) < 1e-8f) dt = glm::vec3(1.0f, 0.0f, 0.0f);
            tangent = glm::vec4(glm::normalize(dt), 1.0f);
        },
        vertices,
        indices
    );
}

void Node::updateLocalTransform() {
    glm::mat4 T = glm::translate(glm::mat4(1.0f), translation);
    glm::mat4 R = glm::toMat4(rotation);
    glm::mat4 S = glm::scale(glm::mat4(1.0f), scale);
    localTransform = T * R * S;
}

Model::Model(VulkanContext& context) : m_context(context) {}

std::unique_ptr<Model> Model::loadFromFile(VulkanContext& context, const std::string& filepath) {
    std::string extension = filepath.substr(filepath.find_last_of('.') + 1);
    std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);

    if (extension == "gltf" || extension == "glb") {
        return loadGLTF(context, filepath);
    } else if (extension == "obj") {
        return loadOBJ(context, filepath);
    }

    throw std::runtime_error("Unsupported model format: " + extension);
}

std::unique_ptr<Model> Model::loadGLTF(VulkanContext& context, const std::string& filepath) {
    auto model = std::make_unique<Model>(context);
    model->m_directory = filepath.substr(0, filepath.find_last_of('/'));
    if (model->m_directory == filepath) {
        model->m_directory = filepath.substr(0, filepath.find_last_of('\\'));
    }

    tinygltf::Model gltfModel;
    tinygltf::TinyGLTF loader;
    std::string err, warn;

    std::string extension = filepath.substr(filepath.find_last_of('.') + 1);
    bool ret = false;
    std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
    if (extension == "glb") {
        ret = loader.LoadBinaryFromFile(&gltfModel, &err, &warn, filepath);
    } else {
        ret = loader.LoadASCIIFromFile(&gltfModel, &err, &warn, filepath);
    }

    if (!warn.empty()) {
        std::cout << "GLTF Warning: " << warn << std::endl;
    }
    if (!err.empty()) {
        std::cerr << "GLTF Error: " << err << std::endl;
    }
    if (!ret) {
        throw std::runtime_error("Failed to load GLTF: " + filepath);
    }

    model->m_name = gltfModel.scenes.empty() ? "Unnamed" : 
                    (gltfModel.scenes[0].name.empty() ? "Scene" : gltfModel.scenes[0].name);

    std::vector<std::shared_ptr<Image>> imageTexturesSrgb;
    std::vector<std::shared_ptr<Image>> imageTexturesLinear;
    imageTexturesSrgb.resize(gltfModel.images.size());
    imageTexturesLinear.resize(gltfModel.images.size());

    auto loadImageTexture = [&](int imageIndex, bool srgb) -> std::shared_ptr<Image> {
        if (imageIndex < 0 || imageIndex >= static_cast<int>(gltfModel.images.size())) {
            return nullptr;
        }

        std::shared_ptr<Image>& cache = srgb ? imageTexturesSrgb[imageIndex] : imageTexturesLinear[imageIndex];
        if (cache) {
            return cache;
        }

        const VkFormat format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        const auto& image = gltfModel.images[imageIndex];

        if (!image.image.empty() && image.width > 0 && image.height > 0) {
            const size_t pixelCount = static_cast<size_t>(image.width) * static_cast<size_t>(image.height);
            size_t srcStride = static_cast<size_t>(std::clamp(image.component, 1, 4));
            if (pixelCount > 0) {
                const size_t inferredStride = image.image.size() / pixelCount;
                if (inferredStride >= 1 && inferredStride <= 4 && inferredStride * pixelCount == image.image.size()) {
                    srcStride = inferredStride;
                }
            }
            const int srcComp = static_cast<int>(srcStride);
            if (image.image.size() >= pixelCount * srcStride) {
                std::vector<unsigned char> rgba;
                rgba.resize(pixelCount * 4u);

                for (size_t p = 0; p < pixelCount; p++) {
                    const size_t src = p * srcStride;
                    const unsigned char r = image.image[src + 0];
                    const unsigned char g = image.image[src + (srcComp > 1 ? 1 : 0)];
                    const unsigned char b = image.image[src + (srcComp > 2 ? 2 : 0)];
                    const unsigned char a = (srcComp > 3) ? image.image[src + 3] : static_cast<unsigned char>(255);

                    const size_t dst = p * 4u;
                    rgba[dst + 0] = r;
                    rgba[dst + 1] = g;
                    rgba[dst + 2] = b;
                    rgba[dst + 3] = a;
                }

                cache = Image::createTextureImageFromMemoryWithFormat(context, rgba.data(),
                                                                      static_cast<uint32_t>(image.width),
                                                                      static_cast<uint32_t>(image.height),
                                                                      4u, format);
            }
        } else if (!image.uri.empty()) {
            std::string texturePath = model->m_directory + "/" + image.uri;
            cache = Image::createTextureImageWithFormat(context, texturePath, format);
        } else if (image.bufferView >= 0) {
            const auto& bufferView = gltfModel.bufferViews[image.bufferView];
            const auto& buffer = gltfModel.buffers[bufferView.buffer];
            const unsigned char* data = buffer.data.data() + bufferView.byteOffset;

            int width, height, channels;
            unsigned char* pixels = stbi_load_from_memory(data, static_cast<int>(bufferView.byteLength),
                                                          &width, &height, &channels, STBI_rgb_alpha);
            if (pixels) {
                cache = Image::createTextureImageFromMemoryWithFormat(context, pixels, width, height, 4, format);
                stbi_image_free(pixels);
            } else {
                const size_t len = static_cast<size_t>(std::max<int64_t>(0, bufferView.byteLength));
                const bool isKtx2 = (len >= 12u &&
                                    data[0] == 0xAB && data[1] == 0x4B && data[2] == 0x54 && data[3] == 0x58 &&
                                    data[4] == 0x20 && data[5] == 0x32 && data[6] == 0x30 && data[7] == 0xBB &&
                                    data[8] == 0x0D && data[9] == 0x0A && data[10] == 0x1A && data[11] == 0x0A);
                const bool isRiffWebp = (len >= 12u &&
                                        data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' &&
                                        data[8] == 'W' && data[9] == 'E' && data[10] == 'B' && data[11] == 'P');
                std::cerr << "GLTF texture decode failed (bufferView). imageIndex=" << imageIndex
                          << " mimeType='" << image.mimeType << "'";
                if (isKtx2) {
                    std::cerr << " (KTX2 detected; not supported)";
                } else if (isRiffWebp) {
                    std::cerr << " (WEBP detected; not supported)";
                }
                std::cerr << std::endl;
            }
        }

        if (!cache) {
            std::cerr << "GLTF texture missing. imageIndex=" << imageIndex
                      << " uri='" << image.uri << "'"
                      << " mimeType='" << image.mimeType << "'"
                      << " bufferView=" << image.bufferView
                      << " size=" << image.width << "x" << image.height
                      << " comp=" << image.component
                      << " srgb=" << (srgb ? 1 : 0)
                      << std::endl;
        }

        return cache;
    };

    auto getTexture = [&](int index, bool srgb) -> std::shared_ptr<Image> {
        if (index >= 0 && index < static_cast<int>(gltfModel.textures.size())) {
            const auto& tex = gltfModel.textures[index];
            int imageIndex = tex.source;

            if (imageIndex < 0) {
                auto getExtSource = [&](const char* extName) -> int {
                    auto it = tex.extensions.find(extName);
                    if (it == tex.extensions.end()) return -1;
                    const tinygltf::Value& ext = it->second;
                    if (!ext.IsObject()) return -1;
                    if (!ext.Has("source")) return -1;
                    const tinygltf::Value& src = ext.Get("source");
                    if (!src.IsInt()) return -1;
                    return src.Get<int>();
                };

                imageIndex = getExtSource("EXT_texture_webp");
                if (imageIndex < 0) {
                    imageIndex = getExtSource("KHR_texture_basisu");
                }
            }

            return loadImageTexture(imageIndex, srgb);
        }
        return nullptr;
    };

    // Load materials
    for (const auto& mat : gltfModel.materials) {
        PBRMaterial material;
        material.name = mat.name.empty() ? ("Material " + std::to_string(model->m_materials.size())) : mat.name;
        material.baseColorFactor = glm::vec4(
            mat.pbrMetallicRoughness.baseColorFactor[0],
            mat.pbrMetallicRoughness.baseColorFactor[1],
            mat.pbrMetallicRoughness.baseColorFactor[2],
            mat.pbrMetallicRoughness.baseColorFactor[3]
        );
        material.metallicFactor = static_cast<float>(mat.pbrMetallicRoughness.metallicFactor);
        material.roughnessFactor = static_cast<float>(mat.pbrMetallicRoughness.roughnessFactor);
        material.emissiveFactor = glm::vec3(mat.emissiveFactor[0], mat.emissiveFactor[1], mat.emissiveFactor[2]);

        if (mat.alphaMode == "MASK") {
            material.alphaMode = AlphaMode::Mask;
            material.alphaCutoff = static_cast<float>(mat.alphaCutoff);
        } else if (mat.alphaMode == "BLEND") {
            material.alphaMode = AlphaMode::Blend;
        }
        material.doubleSided = mat.doubleSided;

        material.baseColorTexture = getTexture(mat.pbrMetallicRoughness.baseColorTexture.index, true);
        material.metallicRoughnessTexture = getTexture(mat.pbrMetallicRoughness.metallicRoughnessTexture.index, false);
        material.normalTexture = getTexture(mat.normalTexture.index, false);
        material.occlusionTexture = getTexture(mat.occlusionTexture.index, false);
        material.emissiveTexture = getTexture(mat.emissiveTexture.index, true);

        if (mat.normalTexture.index >= 0) {
            material.normalScale = static_cast<float>(mat.normalTexture.scale);
        }
        if (mat.occlusionTexture.index >= 0) {
            material.occlusionStrength = static_cast<float>(mat.occlusionTexture.strength);
        }

        model->m_materials.push_back(material);
    }

    // If no materials, add a default one
    if (model->m_materials.empty()) {
        PBRMaterial defaultMat;
        model->m_materials.push_back(defaultMat);
    }

    // Load meshes
    std::vector<int32_t> gltfMeshRemap(gltfModel.meshes.size(), -1);
    for (size_t meshIdx = 0; meshIdx < gltfModel.meshes.size(); meshIdx++) {
        const auto& mesh = gltfModel.meshes[meshIdx];
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;

        struct AccessorView {
            const unsigned char* data = nullptr;
            int stride = 0;
            int componentType = 0;
            int type = 0;
            bool normalized = false;
        };

        auto getAccessorView = [&](int accessorIndex, AccessorView& out) -> bool {
            if (accessorIndex < 0) return false;
            if (accessorIndex >= static_cast<int>(gltfModel.accessors.size())) return false;

            const auto& accessor = gltfModel.accessors[accessorIndex];
            if (accessor.bufferView < 0) return false;
            if (accessor.bufferView >= static_cast<int>(gltfModel.bufferViews.size())) return false;

            const auto& bufferView = gltfModel.bufferViews[accessor.bufferView];
            if (bufferView.buffer < 0) return false;
            if (bufferView.buffer >= static_cast<int>(gltfModel.buffers.size())) return false;

            const auto& buffer = gltfModel.buffers[bufferView.buffer];
            const size_t offset = static_cast<size_t>(bufferView.byteOffset + accessor.byteOffset);
            if (offset >= buffer.data.size()) return false;

            const int stride = accessor.ByteStride(bufferView);
            if (stride < 0) return false;

            out.data = buffer.data.data() + offset;
            out.stride = stride;
            out.componentType = accessor.componentType;
            out.type = accessor.type;
            out.normalized = accessor.normalized;
            return true;
        };

        auto readComponentFloat = [&](const AccessorView& view, size_t vertexIndex, size_t componentIndex) -> float {
            const unsigned char* p = view.data + static_cast<size_t>(view.stride) * vertexIndex;

            auto normUnsigned = [&](uint32_t v, uint32_t maxV) -> float {
                if (!view.normalized) return static_cast<float>(v);
                return maxV ? (static_cast<float>(v) / static_cast<float>(maxV)) : 0.0f;
            };

            auto normSigned = [&](int32_t v, int32_t maxV) -> float {
                if (!view.normalized) return static_cast<float>(v);
                if (maxV == 0) return 0.0f;
                float f = static_cast<float>(v) / static_cast<float>(maxV);
                return std::clamp(f, -1.0f, 1.0f);
            };

            switch (view.componentType) {
                case TINYGLTF_COMPONENT_TYPE_FLOAT: {
                    const float* fp = reinterpret_cast<const float*>(p);
                    return fp[componentIndex];
                }
                case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
                    const uint8_t* up = reinterpret_cast<const uint8_t*>(p);
                    return normUnsigned(up[componentIndex], 255u);
                }
                case TINYGLTF_COMPONENT_TYPE_BYTE: {
                    const int8_t* sp = reinterpret_cast<const int8_t*>(p);
                    return normSigned(sp[componentIndex], 127);
                }
                case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
                    const uint16_t* up = reinterpret_cast<const uint16_t*>(p);
                    return normUnsigned(up[componentIndex], 65535u);
                }
                case TINYGLTF_COMPONENT_TYPE_SHORT: {
                    const int16_t* sp = reinterpret_cast<const int16_t*>(p);
                    return normSigned(sp[componentIndex], 32767);
                }
                default:
                    return 0.0f;
            }
        };

        auto readVec2 = [&](const AccessorView* view, size_t i, const glm::vec2& def) -> glm::vec2 {
            if (!view) return def;
            if (view->type != TINYGLTF_TYPE_VEC2) return def;
            return glm::vec2(readComponentFloat(*view, i, 0), readComponentFloat(*view, i, 1));
        };

        auto readVec3 = [&](const AccessorView* view, size_t i, const glm::vec3& def) -> glm::vec3 {
            if (!view) return def;
            if (view->type != TINYGLTF_TYPE_VEC3) return def;
            return glm::vec3(readComponentFloat(*view, i, 0), readComponentFloat(*view, i, 1), readComponentFloat(*view, i, 2));
        };

        auto readVec4 = [&](const AccessorView* view, size_t i, const glm::vec4& def) -> glm::vec4 {
            if (!view) return def;
            if (view->type != TINYGLTF_TYPE_VEC4) return def;
            return glm::vec4(readComponentFloat(*view, i, 0), readComponentFloat(*view, i, 1), readComponentFloat(*view, i, 2), readComponentFloat(*view, i, 3));
        };

        std::vector<Primitive> primitives;

        for (const auto& primitive : mesh.primitives) {
            Primitive prim;
            prim.firstVertex = static_cast<uint32_t>(vertices.size());
            prim.firstIndex = static_cast<uint32_t>(indices.size());
            prim.materialIndex = primitive.material >= 0 ? primitive.material : 0;

            AccessorView positionView{};
            AccessorView normalView{};
            AccessorView texCoordView{};
            AccessorView tangentView{};
            AccessorView colorView{};
            const AccessorView* positionData = nullptr;
            const AccessorView* normalData = nullptr;
            const AccessorView* texCoordData = nullptr;
            const AccessorView* tangentData = nullptr;
            const AccessorView* colorData = nullptr;
            size_t vertexCount = 0;

            if (primitive.attributes.count("POSITION")) {
                int accessorIndex = primitive.attributes.at("POSITION");
                if (getAccessorView(accessorIndex, positionView)) {
                    positionData = &positionView;
                    vertexCount = gltfModel.accessors[accessorIndex].count;
                }
            }
            if (primitive.attributes.count("NORMAL")) {
                if (getAccessorView(primitive.attributes.at("NORMAL"), normalView)) {
                    normalData = &normalView;
                }
            }
            if (primitive.attributes.count("TEXCOORD_0")) {
                if (getAccessorView(primitive.attributes.at("TEXCOORD_0"), texCoordView)) {
                    texCoordData = &texCoordView;
                }
            }
            if (primitive.attributes.count("TANGENT")) {
                if (getAccessorView(primitive.attributes.at("TANGENT"), tangentView)) {
                    tangentData = &tangentView;
                }
            }
            if (primitive.attributes.count("COLOR_0")) {
                if (getAccessorView(primitive.attributes.at("COLOR_0"), colorView)) {
                    colorData = &colorView;
                }
            }

            if (!positionData || vertexCount == 0) {
                continue;
            }

            for (size_t i = 0; i < vertexCount; i++) {
                Vertex vertex{};

                vertex.position = readVec3(positionData, i, glm::vec3(0.0f));
                vertex.normal = readVec3(normalData, i, glm::vec3(0.0f, 1.0f, 0.0f));
                vertex.texCoord = readVec2(texCoordData, i, glm::vec2(0.0f));
                vertex.tangent = readVec4(tangentData, i, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f));

                glm::vec4 c = readVec4(colorData, i, glm::vec4(1.0f));
                if (colorData && colorData->type == TINYGLTF_TYPE_VEC3) {
                    const glm::vec3 c3 = readVec3(colorData, i, glm::vec3(1.0f));
                    c = glm::vec4(c3, 1.0f);
                }
                vertex.color = c;

                prim.boundingBox.extend(vertex.position);
                vertices.push_back(vertex);
            }
            prim.vertexCount = static_cast<uint32_t>(vertexCount);

            // Indices
            if (primitive.indices >= 0) {
                const auto& accessor = gltfModel.accessors[primitive.indices];
                const auto& bufferView = gltfModel.bufferViews[accessor.bufferView];
                const auto& buffer = gltfModel.buffers[bufferView.buffer];
                const void* dataPtr = buffer.data.data() + bufferView.byteOffset + accessor.byteOffset;

                prim.indexCount = static_cast<uint32_t>(accessor.count);

                switch (accessor.componentType) {
                    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: {
                        const uint32_t* data = static_cast<const uint32_t*>(dataPtr);
                        for (size_t i = 0; i < accessor.count; i++) {
                            indices.push_back(data[i]);
                        }
                        break;
                    }
                    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
                        const uint16_t* data = static_cast<const uint16_t*>(dataPtr);
                        for (size_t i = 0; i < accessor.count; i++) {
                            indices.push_back(static_cast<uint32_t>(data[i]));
                        }
                        break;
                    }
                    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
                        const uint8_t* data = static_cast<const uint8_t*>(dataPtr);
                        for (size_t i = 0; i < accessor.count; i++) {
                            indices.push_back(static_cast<uint32_t>(data[i]));
                        }
                        break;
                    }
                }
            }

            // Generate tangents if missing (needed for tangent-space normal maps)
            if (!tangentData && texCoordData) {
                const uint32_t vStart = prim.firstVertex;
                const uint32_t vCount = prim.vertexCount;
                if (vCount >= 3 && (vStart + vCount) <= static_cast<uint32_t>(vertices.size())) {
                    std::vector<glm::vec3> tan1(vCount, glm::vec3(0.0f));
                    std::vector<glm::vec3> tan2(vCount, glm::vec3(0.0f));

                    auto addTriangle = [&](uint32_t ia, uint32_t ib, uint32_t ic) {
                        if (ia >= vCount || ib >= vCount || ic >= vCount) return;
                        const Vertex& v0 = vertices[vStart + ia];
                        const Vertex& v1 = vertices[vStart + ib];
                        const Vertex& v2 = vertices[vStart + ic];

                        const glm::vec3 e1 = v1.position - v0.position;
                        const glm::vec3 e2 = v2.position - v0.position;
                        const glm::vec2 dUV1 = v1.texCoord - v0.texCoord;
                        const glm::vec2 dUV2 = v2.texCoord - v0.texCoord;

                        const float det = dUV1.x * dUV2.y - dUV1.y * dUV2.x;
                        if (std::abs(det) < 1e-8f) return;

                        const float r = 1.0f / det;
                        const glm::vec3 sdir = (e1 * dUV2.y - e2 * dUV1.y) * r;
                        const glm::vec3 tdir = (e2 * dUV1.x - e1 * dUV2.x) * r;

                        tan1[ia] += sdir;
                        tan1[ib] += sdir;
                        tan1[ic] += sdir;

                        tan2[ia] += tdir;
                        tan2[ib] += tdir;
                        tan2[ic] += tdir;
                    };

                    if (prim.hasIndices() && prim.indexCount >= 3) {
                        for (uint32_t k = 0; k + 2 < prim.indexCount; k += 3) {
                            const uint32_t i0 = indices[prim.firstIndex + k + 0];
                            const uint32_t i1 = indices[prim.firstIndex + k + 1];
                            const uint32_t i2 = indices[prim.firstIndex + k + 2];
                            addTriangle(i0, i1, i2);
                        }
                    } else {
                        for (uint32_t k = 0; k + 2 < vCount; k += 3) {
                            addTriangle(k + 0, k + 1, k + 2);
                        }
                    }

                    for (uint32_t i = 0; i < vCount; i++) {
                        Vertex& v = vertices[vStart + i];
                        const glm::vec3 n = glm::normalize(v.normal);
                        glm::vec3 t = tan1[i];
                        if (glm::length2(t) < 1e-12f) {
                            v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                            continue;
                        }
                        t = glm::normalize(t - n * glm::dot(n, t));
                        const float w = (glm::dot(glm::cross(n, t), tan2[i]) < 0.0f) ? -1.0f : 1.0f;
                        v.tangent = glm::vec4(t, w);
                    }
                }
            }

            primitives.push_back(prim);
        }

        if (!vertices.empty()) {
            auto created = std::make_unique<Mesh>(context, vertices, indices);
            for (const auto& p : primitives) {
                created->addPrimitive(p);
            }
            gltfMeshRemap[meshIdx] = static_cast<int32_t>(model->m_meshes.size());
            model->m_meshes.push_back(std::move(created));
        }
    }

    // Load nodes
    std::function<void(int, int)> loadNode = [&](int nodeIndex, int parentIndex) {
        const auto& gltfNode = gltfModel.nodes[nodeIndex];
        
        Node node;
        node.name = gltfNode.name;
        node.parent = parentIndex;
        node.meshIndex = -1;
        if (gltfNode.mesh >= 0 && gltfNode.mesh < static_cast<int>(gltfMeshRemap.size())) {
            node.meshIndex = gltfMeshRemap[static_cast<size_t>(gltfNode.mesh)];
        }

        if (gltfNode.matrix.size() == 16) {
            node.localTransform = glm::make_mat4(gltfNode.matrix.data());
        } else {
            if (gltfNode.translation.size() == 3) {
                node.translation = glm::vec3(gltfNode.translation[0], gltfNode.translation[1], gltfNode.translation[2]);
            }
            if (gltfNode.rotation.size() == 4) {
                node.rotation = glm::quat(static_cast<float>(gltfNode.rotation[3]), 
                                          static_cast<float>(gltfNode.rotation[0]),
                                          static_cast<float>(gltfNode.rotation[1]),
                                          static_cast<float>(gltfNode.rotation[2]));
            }
            if (gltfNode.scale.size() == 3) {
                node.scale = glm::vec3(gltfNode.scale[0], gltfNode.scale[1], gltfNode.scale[2]);
            }
            node.updateLocalTransform();
        }

        int currentIndex = static_cast<int>(model->m_nodes.size());
        model->m_nodes.push_back(node);

        if (parentIndex >= 0) {
            model->m_nodes[parentIndex].children.push_back(currentIndex);
        }

        for (int childIndex : gltfNode.children) {
            loadNode(childIndex, currentIndex);
        }
    };

    // Process scenes
    int defaultScene = gltfModel.defaultScene >= 0 ? gltfModel.defaultScene : 0;
    if (!gltfModel.scenes.empty()) {
        for (int nodeIndex : gltfModel.scenes[defaultScene].nodes) {
            model->m_rootNodes.push_back(static_cast<int>(model->m_nodes.size()));
            loadNode(nodeIndex, -1);
        }
    }

    model->updateTransforms();
    model->calculateBoundingBox();

    std::cout << "Loaded GLTF model: " << filepath << std::endl;
    std::cout << "  Meshes: " << model->m_meshes.size() << std::endl;
    std::cout << "  Materials: " << model->m_materials.size() << std::endl;
    std::cout << "  Nodes: " << model->m_nodes.size() << std::endl;

    return model;
}

std::unique_ptr<Model> Model::createPrimitive(VulkanContext& context, PrimitiveType type, const PrimitiveParams& params) {
    auto model = std::make_unique<Model>(context);
    switch (type) {
        case PrimitiveType::Cube: model->m_name = "Cube"; break;
        case PrimitiveType::Sphere: model->m_name = "Sphere"; break;
        case PrimitiveType::Ellipsoid: model->m_name = "Ellipsoid"; break;
        case PrimitiveType::Plane: model->m_name = "Plane"; break;
        case PrimitiveType::Cloth: model->m_name = "Cloth"; break;
        case PrimitiveType::Cylinder: model->m_name = "Cylinder"; break;
        case PrimitiveType::Cone: model->m_name = "Cone"; break;
        case PrimitiveType::RandomConvex: model->m_name = "RandomConvex"; break;
    }
    model->rebuildPrimitive(type, params);
    return model;
}

void Model::rebuildPrimitive(PrimitiveType type, const PrimitiveParams& params) {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;

    switch (type) {
        case PrimitiveType::Cube: buildCube(params, vertices, indices); break;
        case PrimitiveType::Sphere: buildSphere(params, vertices, indices); break;
        case PrimitiveType::Ellipsoid: buildEllipsoid(params, vertices, indices); break;
        case PrimitiveType::Plane: buildPlane(params, vertices, indices); break;
        case PrimitiveType::Cloth: buildCloth(params, vertices, indices); break;
        case PrimitiveType::Cylinder: buildCylinder(params, vertices, indices); break;
        case PrimitiveType::Cone: buildCone(params, vertices, indices); break;
        case PrimitiveType::RandomConvex: buildRandomConvex(params, vertices, indices); break;
    }

    if (m_materials.empty()) {
        m_materials.push_back(PBRMaterial{});
    }

    if (!m_materials.empty()) {
        m_materials[0].doubleSided = (type == PrimitiveType::Plane || type == PrimitiveType::Cloth);
    }

    m_meshes.clear();
    m_nodes.clear();
    m_rootNodes.clear();

    const bool vertexStorage = (type == PrimitiveType::Cloth);
    auto mesh = std::make_unique<Mesh>(m_context, vertices, indices, vertexStorage);
    Primitive prim;
    prim.firstIndex = 0;
    prim.indexCount = static_cast<uint32_t>(indices.size());
    prim.firstVertex = 0;
    prim.vertexCount = static_cast<uint32_t>(vertices.size());
    prim.materialIndex = 0;
    for (const auto& v : vertices) {
        prim.boundingBox.extend(v.position);
    }
    mesh->addPrimitive(prim);
    m_meshes.push_back(std::move(mesh));

    Node node;
    node.name = m_name;
    node.meshIndex = 0;
    node.localTransform = glm::mat4(1.0f);
    node.worldTransform = glm::mat4(1.0f);

    m_rootNodes.push_back(static_cast<int32_t>(m_nodes.size()));
    m_nodes.push_back(node);

    updateTransforms();
    calculateBoundingBox();
}

std::unique_ptr<Model> Model::loadOBJ(VulkanContext& context, const std::string& filepath) {
    auto model = std::make_unique<Model>(context);
    model->m_directory = filepath.substr(0, filepath.find_last_of('/'));
    if (model->m_directory == filepath) {
        model->m_directory = filepath.substr(0, filepath.find_last_of('\\'));
    }

    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn, err;

    std::string mtlDir = model->m_directory + "/";
    
    if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, filepath.c_str(), mtlDir.c_str())) {
        throw std::runtime_error("tinyobjloader error: " + warn + err);
    }

    if (!warn.empty()) {
        std::cout << "OBJ Warning: " << warn << std::endl;
    }

    model->m_name = filepath.substr(filepath.find_last_of("/\\") + 1);

    // Load materials
    for (const auto& mat : materials) {
        PBRMaterial material;
        material.name = mat.name.empty() ? ("Material " + std::to_string(model->m_materials.size())) : mat.name;
        material.baseColorFactor = glm::vec4(mat.diffuse[0], mat.diffuse[1], mat.diffuse[2], 1.0f);
        material.metallicFactor = mat.metallic;
        material.roughnessFactor = mat.roughness > 0 ? mat.roughness : (1.0f - mat.shininess / 1000.0f);
        material.emissiveFactor = glm::vec3(mat.emission[0], mat.emission[1], mat.emission[2]);
        if (classifyMaterialSemantic(material) == MaterialSemantic::Metal) {
            material.metallicFactor = std::max(material.metallicFactor, 0.95f);
            material.roughnessFactor = std::min(material.roughnessFactor, 0.12f);
            material.baseColorFactor = glm::max(material.baseColorFactor, glm::vec4(0.72f, 0.74f, 0.76f, 1.0f));
        }

        // Load textures
        if (!mat.diffuse_texname.empty()) {
            std::string texPath = model->m_directory + "/" + mat.diffuse_texname;
            try {
                material.baseColorTexture = Image::createTextureImageWithFormat(context, texPath, VK_FORMAT_R8G8B8A8_SRGB);
            } catch (...) {
                std::cerr << "Failed to load diffuse texture: " << texPath << std::endl;
            }
        }

        if (!mat.normal_texname.empty()) {
            std::string texPath = model->m_directory + "/" + mat.normal_texname;
            try {
                material.normalTexture = Image::createTextureImageWithFormat(context, texPath, VK_FORMAT_R8G8B8A8_UNORM);
            } catch (...) {
                std::cerr << "Failed to load normal texture: " << texPath << std::endl;
            }
        }

        if (!mat.metallic_texname.empty()) {
            std::string texPath = model->m_directory + "/" + mat.metallic_texname;
            try {
                material.metallicRoughnessTexture = Image::createTextureImageWithFormat(context, texPath, VK_FORMAT_R8G8B8A8_UNORM);
            } catch (...) {
                std::cerr << "Failed to load metallic texture: " << texPath << std::endl;
            }
        }

        model->m_materials.push_back(material);
    }

    if (model->m_materials.empty()) {
        model->m_materials.push_back(PBRMaterial{});
    }

    // Process shapes (each shape becomes a mesh)
    for (const auto& shape : shapes) {
        struct MaterialGroup {
            int materialIndex = 0;
            std::vector<Vertex> vertices;
            std::vector<uint32_t> indices;
            std::unordered_map<size_t, uint32_t> uniqueVertices;
        };

        std::vector<MaterialGroup> groups;
        std::unordered_map<int, size_t> materialToGroup;

        const auto addIndexToGroup = [&](MaterialGroup& group, const tinyobj::index_t& index) {
            Vertex vertex{};

            vertex.position = {
                attrib.vertices[3 * index.vertex_index + 0],
                attrib.vertices[3 * index.vertex_index + 1],
                attrib.vertices[3 * index.vertex_index + 2]
            };

            if (index.normal_index >= 0) {
                vertex.normal = {
                    attrib.normals[3 * index.normal_index + 0],
                    attrib.normals[3 * index.normal_index + 1],
                    attrib.normals[3 * index.normal_index + 2]
                };
            } else {
                vertex.normal = glm::vec3(0.0f, 1.0f, 0.0f);
            }

            if (index.texcoord_index >= 0) {
                vertex.texCoord = {
                    attrib.texcoords[2 * index.texcoord_index + 0],
                    1.0f - attrib.texcoords[2 * index.texcoord_index + 1]
                };
            }

            vertex.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            vertex.color = glm::vec4(1.0f);

            // Use vertex hash for deduplication
            size_t hash = std::hash<glm::vec3>()(vertex.position) ^
                         (std::hash<glm::vec3>()(vertex.normal) << 1) ^
                         (std::hash<glm::vec2>()(vertex.texCoord) << 2);

            if (group.uniqueVertices.count(hash) == 0) {
                group.uniqueVertices[hash] = static_cast<uint32_t>(group.vertices.size());
                group.vertices.push_back(vertex);
            }

            group.indices.push_back(group.uniqueVertices[hash]);
        };

        size_t indexOffset = 0;
        for (size_t faceIndex = 0; faceIndex < shape.mesh.num_face_vertices.size(); faceIndex++) {
            const int faceVertexCount = static_cast<int>(shape.mesh.num_face_vertices[faceIndex]);
            int materialIndex = 0;
            if (faceIndex < shape.mesh.material_ids.size() && shape.mesh.material_ids[faceIndex] >= 0) {
                materialIndex = shape.mesh.material_ids[faceIndex];
            }
            if (materialIndex >= static_cast<int>(model->m_materials.size())) {
                materialIndex = 0;
            }

            auto groupIt = materialToGroup.find(materialIndex);
            if (groupIt == materialToGroup.end()) {
                MaterialGroup group;
                group.materialIndex = materialIndex;
                groups.push_back(std::move(group));
                groupIt = materialToGroup.emplace(materialIndex, groups.size() - 1).first;
            }
            MaterialGroup& group = groups[groupIt->second];

            if (faceVertexCount >= 3) {
                for (int tri = 1; tri + 1 < faceVertexCount; tri++) {
                    addIndexToGroup(group, shape.mesh.indices[indexOffset]);
                    addIndexToGroup(group, shape.mesh.indices[indexOffset + static_cast<size_t>(tri)]);
                    addIndexToGroup(group, shape.mesh.indices[indexOffset + static_cast<size_t>(tri + 1)]);
                }
            }

            indexOffset += static_cast<size_t>(faceVertexCount);
        }

        for (auto& group : groups) {
            if (group.indices.empty() || group.vertices.empty()) {
                continue;
            }

            // Calculate tangents
            for (size_t i = 0; i + 2 < group.indices.size(); i += 3) {
                Vertex& v0 = group.vertices[group.indices[i]];
                Vertex& v1 = group.vertices[group.indices[i + 1]];
                Vertex& v2 = group.vertices[group.indices[i + 2]];

                glm::vec3 edge1 = v1.position - v0.position;
                glm::vec3 edge2 = v2.position - v0.position;
                glm::vec2 deltaUV1 = v1.texCoord - v0.texCoord;
                glm::vec2 deltaUV2 = v2.texCoord - v0.texCoord;

                float f = 1.0f / (deltaUV1.x * deltaUV2.y - deltaUV2.x * deltaUV1.y + 0.0001f);
                glm::vec3 tangent;
                tangent.x = f * (deltaUV2.y * edge1.x - deltaUV1.y * edge2.x);
                tangent.y = f * (deltaUV2.y * edge1.y - deltaUV1.y * edge2.y);
                tangent.z = f * (deltaUV2.y * edge1.z - deltaUV1.y * edge2.z);
                tangent = glm::normalize(tangent);

                v0.tangent = glm::vec4(tangent, 1.0f);
                v1.tangent = glm::vec4(tangent, 1.0f);
                v2.tangent = glm::vec4(tangent, 1.0f);
            }

            auto mesh = std::make_unique<Mesh>(context, group.vertices, group.indices);

            Primitive prim;
            prim.indexCount = static_cast<uint32_t>(group.indices.size());
            prim.vertexCount = static_cast<uint32_t>(group.vertices.size());
            prim.materialIndex = group.materialIndex;
            prim.boundingBox = mesh->getBoundingBox();
            mesh->addPrimitive(prim);
            // Create node for this mesh
            Node node;
            node.name = shape.name;
            node.meshIndex = static_cast<int>(model->m_meshes.size());
            node.localTransform = glm::mat4(1.0f);
            node.worldTransform = glm::mat4(1.0f);

            model->m_meshes.push_back(std::move(mesh));
            model->m_rootNodes.push_back(static_cast<int>(model->m_nodes.size()));
            model->m_nodes.push_back(node);
        }
    }

    model->updateTransforms();
    model->calculateBoundingBox();

    std::cout << "Loaded OBJ model: " << filepath << std::endl;
    std::cout << "  Meshes: " << model->m_meshes.size() << std::endl;
    std::cout << "  Materials: " << model->m_materials.size() << std::endl;

    return model;
}

void Model::updateTransforms() {
    std::function<void(int, const glm::mat4&)> updateNode = [&](int nodeIndex, const glm::mat4& parentTransform) {
        Node& node = m_nodes[nodeIndex];
        node.worldTransform = parentTransform * node.localTransform;

        for (int childIndex : node.children) {
            updateNode(childIndex, node.worldTransform);
        }
    };

    for (int rootIndex : m_rootNodes) {
        updateNode(rootIndex, m_transform);
    }
}

void Model::calculateBoundingBox() {
    m_boundingBox = BoundingBox{};
    bool hasGeometry = false;
    for (const auto& mesh : m_meshes) {
        if (!mesh || mesh->getPrimitives().empty()) {
            continue;
        }
        m_boundingBox.extend(mesh->getBoundingBox());
        hasGeometry = true;
    }
    if (!hasGeometry) {
        m_boundingBox.min = glm::vec3(0.0f);
        m_boundingBox.max = glm::vec3(0.0f);
    }
}

bool Model::removePrimitivesByMaterialIndex(int32_t materialIndex) {
    bool removed = false;
    for (auto& mesh : m_meshes) {
        if (!mesh) {
            continue;
        }

        auto& primitives = mesh->getPrimitives();
        const auto oldSize = primitives.size();
        primitives.erase(
            std::remove_if(
                primitives.begin(),
                primitives.end(),
                [materialIndex](const Primitive& primitive) {
                    return primitive.materialIndex == materialIndex;
                }),
            primitives.end());
        removed = removed || primitives.size() != oldSize;
    }

    if (removed) {
        updateTransforms();
        calculateBoundingBox();
    }

    return removed;
}

bool Model::subdivideSurface(uint32_t iterations) {
    iterations = std::clamp(iterations, 1u, 3u);
    bool changed = false;

    for (auto& mesh : m_meshes) {
        if (!mesh || mesh->getVertices().empty()) {
            continue;
        }

        std::vector<Vertex> vertices = mesh->getVertices();
        const std::vector<uint32_t>& sourceIndices = mesh->getIndices();
        std::vector<Primitive> primitives = mesh->getPrimitives();
        if (primitives.empty()) {
            continue;
        }

        glm::vec3 sourceMinPos(std::numeric_limits<float>::max());
        glm::vec3 sourceMaxPos(std::numeric_limits<float>::lowest());
        for (const Vertex& v : vertices) {
            sourceMinPos = glm::min(sourceMinPos, v.position);
            sourceMaxPos = glm::max(sourceMaxPos, v.position);
        }
        const float sourceTopologyTolerance = std::max(1e-6f, glm::length(sourceMaxPos - sourceMinPos) * 1e-5f);
        const float sourceTopologyTolerance2 = sourceTopologyTolerance * sourceTopologyTolerance;
        const float invSourceTopologyTolerance = 1.0f / sourceTopologyTolerance;
        std::vector<uint32_t> sourceCanonicalVertex(vertices.size(), std::numeric_limits<uint32_t>::max());
        std::vector<uint32_t> sourceCanonicalRepresentative;
        std::vector<glm::vec3> sourceCanonicalPositionSum;
        std::vector<uint32_t> sourceCanonicalCount;
        std::unordered_map<WeldPositionKey, std::vector<uint32_t>, WeldPositionKeyHash> sourceTopologyCells;

        for (uint32_t vertexIndex = 0; vertexIndex < static_cast<uint32_t>(vertices.size()); ++vertexIndex) {
            const glm::vec3& position = vertices[vertexIndex].position;
            const WeldPositionKey cell = makeWeldCellKey(position, invSourceTopologyTolerance);
            uint32_t bestCanonical = std::numeric_limits<uint32_t>::max();
            float bestDistance2 = sourceTopologyTolerance2;

            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const WeldPositionKey neighborCell{cell.x + dx, cell.y + dy, cell.z + dz};
                        auto it = sourceTopologyCells.find(neighborCell);
                        if (it == sourceTopologyCells.end()) {
                            continue;
                        }
                        for (uint32_t candidate : it->second) {
                            const glm::vec3 center = sourceCanonicalPositionSum[candidate] / static_cast<float>(sourceCanonicalCount[candidate]);
                            const float distance2 = glm::dot(position - center, position - center);
                            if (distance2 <= bestDistance2) {
                                bestDistance2 = distance2;
                                bestCanonical = candidate;
                            }
                        }
                    }
                }
            }

            if (bestCanonical == std::numeric_limits<uint32_t>::max()) {
                bestCanonical = static_cast<uint32_t>(sourceCanonicalRepresentative.size());
                sourceCanonicalRepresentative.push_back(vertexIndex);
                sourceCanonicalPositionSum.push_back(position);
                sourceCanonicalCount.push_back(1);
                sourceTopologyCells[cell].push_back(bestCanonical);
            } else {
                sourceCanonicalPositionSum[bestCanonical] += position;
                sourceCanonicalCount[bestCanonical]++;
            }

            sourceCanonicalVertex[vertexIndex] = bestCanonical;
        }

        std::vector<SourceTriangleFace> sourceTriangles;
        std::vector<std::vector<uint32_t>> trianglesByCanonical(sourceCanonicalRepresentative.size());
        for (uint32_t primitiveIndex = 0; primitiveIndex < static_cast<uint32_t>(primitives.size()); ++primitiveIndex) {
            const Primitive& primitive = primitives[primitiveIndex];
            const uint32_t sourceCount = primitive.hasIndices() ? primitive.indexCount : primitive.vertexCount;
            for (uint32_t k = 0; k + 2 < sourceCount; k += 3) {
                SourceTriangleFace triangle{};
                triangle.primitiveIndex = primitiveIndex;
                if (primitive.hasIndices()) {
                    triangle.v[0] = primitive.firstVertex + sourceIndices[static_cast<size_t>(primitive.firstIndex) + k + 0];
                    triangle.v[1] = primitive.firstVertex + sourceIndices[static_cast<size_t>(primitive.firstIndex) + k + 1];
                    triangle.v[2] = primitive.firstVertex + sourceIndices[static_cast<size_t>(primitive.firstIndex) + k + 2];
                } else {
                    triangle.v[0] = primitive.firstVertex + k + 0;
                    triangle.v[1] = primitive.firstVertex + k + 1;
                    triangle.v[2] = primitive.firstVertex + k + 2;
                }
                if (triangle.v[0] < vertices.size() && triangle.v[1] < vertices.size() && triangle.v[2] < vertices.size()) {
                    const glm::vec3 e1 = vertices[triangle.v[1]].position - vertices[triangle.v[0]].position;
                    const glm::vec3 e2 = vertices[triangle.v[2]].position - vertices[triangle.v[0]].position;
                    const glm::vec3 n = glm::cross(e1, e2);
                    if (glm::dot(n, n) <= 1e-20f) {
                        continue;
                    }
                    triangle.normal = glm::normalize(n);
                    const uint32_t triangleIndex = static_cast<uint32_t>(sourceTriangles.size());
                    sourceTriangles.push_back(triangle);
                    for (uint32_t i = 0; i < 3; ++i) {
                        const uint32_t canonical = sourceCanonicalVertex[triangle.v[i]];
                        if (canonical < trianglesByCanonical.size()) {
                            trianglesByCanonical[canonical].push_back(triangleIndex);
                        }
                    }
                }
            }
        }

        std::vector<CatmullClarkFace> faces;
        const float planeTolerance = sourceTopologyTolerance * 8.0f;
        for (uint32_t centerCanonical = 0; centerCanonical < static_cast<uint32_t>(trianglesByCanonical.size()); ++centerCanonical) {
            const std::vector<uint32_t>& incident = trianglesByCanonical[centerCanonical];
            if (incident.size() < 4) {
                continue;
            }

            for (uint32_t seedTriangleIndex : incident) {
                SourceTriangleFace& seed = sourceTriangles[seedTriangleIndex];
                if (seed.consumed) {
                    continue;
                }

                const float seedPlane = glm::dot(seed.normal, vertices[seed.v[0]].position);
                std::vector<uint32_t> fanTriangles;
                for (uint32_t triangleIndex : incident) {
                    SourceTriangleFace& candidate = sourceTriangles[triangleIndex];
                    if (candidate.consumed || candidate.primitiveIndex != seed.primitiveIndex) {
                        continue;
                    }
                    const float candidatePlane = glm::dot(seed.normal, vertices[candidate.v[0]].position);
                    if (glm::dot(seed.normal, candidate.normal) > 0.995f && std::abs(candidatePlane - seedPlane) <= planeTolerance) {
                        fanTriangles.push_back(triangleIndex);
                    }
                }

                if (fanTriangles.size() < 4) {
                    continue;
                }

                std::vector<uint32_t> rimCanonicalVertices;
                std::vector<uint32_t> rimActualVertices;
                for (uint32_t triangleIndex : fanTriangles) {
                    const SourceTriangleFace& triangle = sourceTriangles[triangleIndex];
                    for (uint32_t i = 0; i < 3; ++i) {
                        const uint32_t canonical = sourceCanonicalVertex[triangle.v[i]];
                        if (canonical == centerCanonical) {
                            continue;
                        }
                        auto it = std::find(rimCanonicalVertices.begin(), rimCanonicalVertices.end(), canonical);
                        if (it == rimCanonicalVertices.end()) {
                            rimCanonicalVertices.push_back(canonical);
                            rimActualVertices.push_back(triangle.v[i]);
                        }
                    }
                }

                if (rimActualVertices.size() != fanTriangles.size()) {
                    continue;
                }

                const glm::vec3 center = sourceCanonicalPositionSum[centerCanonical] / static_cast<float>(sourceCanonicalCount[centerCanonical]);
                const glm::vec3 tangent = glm::vec3(pickTangent(seed.normal));
                const glm::vec3 bitangent = glm::normalize(glm::cross(seed.normal, tangent));
                std::vector<std::pair<float, uint32_t>> sortedRim;
                sortedRim.reserve(rimActualVertices.size());
                for (uint32_t vertexIndex : rimActualVertices) {
                    const glm::vec3 d = vertices[vertexIndex].position - center;
                    sortedRim.emplace_back(std::atan2(glm::dot(d, bitangent), glm::dot(d, tangent)), vertexIndex);
                }
                std::sort(sortedRim.begin(), sortedRim.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

                CatmullClarkFace face{};
                face.primitiveIndex = seed.primitiveIndex;
                face.vertices.reserve(sortedRim.size());
                for (const auto& entry : sortedRim) {
                    face.vertices.push_back(entry.second);
                }

                glm::vec3 polygonNormal(0.0f);
                for (size_t i = 0; i < face.vertices.size(); ++i) {
                    const glm::vec3 a = vertices[face.vertices[i]].position - center;
                    const glm::vec3 b = vertices[face.vertices[(i + 1) % face.vertices.size()]].position - center;
                    polygonNormal += glm::cross(a, b);
                }
                if (glm::dot(polygonNormal, seed.normal) < 0.0f) {
                    std::reverse(face.vertices.begin(), face.vertices.end());
                }

                for (uint32_t triangleIndex : fanTriangles) {
                    sourceTriangles[triangleIndex].consumed = true;
                }
                faces.push_back(std::move(face));
            }
        }

        std::unordered_map<uint64_t, std::vector<uint32_t>> sourceEdgeTriangles;
        for (uint32_t triangleIndex = 0; triangleIndex < static_cast<uint32_t>(sourceTriangles.size()); ++triangleIndex) {
            const SourceTriangleFace& triangle = sourceTriangles[triangleIndex];
            if (triangle.consumed) {
                continue;
            }
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t a = sourceCanonicalVertex[triangle.v[i]];
                const uint32_t b = sourceCanonicalVertex[triangle.v[(i + 1) % 3]];
                if (a != b) {
                    sourceEdgeTriangles[edgeKey(a, b)].push_back(triangleIndex);
                }
            }
        }

        for (uint32_t triangleIndex = 0; triangleIndex < static_cast<uint32_t>(sourceTriangles.size()); ++triangleIndex) {
            SourceTriangleFace& triangle = sourceTriangles[triangleIndex];
            if (triangle.consumed) {
                continue;
            }

            uint32_t bestNeighbor = std::numeric_limits<uint32_t>::max();
            uint32_t bestEdge = 0;
            float bestEdgeLength2 = 0.0f;
            for (uint32_t edge = 0; edge < 3; ++edge) {
                const uint32_t a = sourceCanonicalVertex[triangle.v[edge]];
                const uint32_t b = sourceCanonicalVertex[triangle.v[(edge + 1) % 3]];
                auto it = sourceEdgeTriangles.find(edgeKey(a, b));
                if (it == sourceEdgeTriangles.end()) {
                    continue;
                }
                for (uint32_t neighborIndex : it->second) {
                    if (neighborIndex == triangleIndex || sourceTriangles[neighborIndex].consumed) {
                        continue;
                    }
                    const SourceTriangleFace& neighbor = sourceTriangles[neighborIndex];
                    if (neighbor.primitiveIndex != triangle.primitiveIndex || glm::dot(neighbor.normal, triangle.normal) <= 0.995f) {
                        continue;
                    }
                    const glm::vec3 pa = sourceCanonicalPositionSum[a] / static_cast<float>(sourceCanonicalCount[a]);
                    const glm::vec3 pb = sourceCanonicalPositionSum[b] / static_cast<float>(sourceCanonicalCount[b]);
                    const float edgeLength2 = glm::dot(pa - pb, pa - pb);
                    if (edgeLength2 > bestEdgeLength2) {
                        bestEdgeLength2 = edgeLength2;
                        bestNeighbor = neighborIndex;
                        bestEdge = edge;
                    }
                }
            }

            if (bestNeighbor != std::numeric_limits<uint32_t>::max()) {
                SourceTriangleFace& neighbor = sourceTriangles[bestNeighbor];
                const uint32_t a = triangle.v[bestEdge];
                const uint32_t b = triangle.v[(bestEdge + 1) % 3];
                const uint32_t canonicalA = sourceCanonicalVertex[a];
                const uint32_t canonicalB = sourceCanonicalVertex[b];
                uint32_t uniqueTriangle = triangle.v[(bestEdge + 2) % 3];
                uint32_t uniqueNeighbor = neighbor.v[0];
                for (uint32_t i = 0; i < 3; ++i) {
                    const uint32_t canonical = sourceCanonicalVertex[neighbor.v[i]];
                    if (canonical != canonicalA && canonical != canonicalB) {
                        uniqueNeighbor = neighbor.v[i];
                        break;
                    }
                }

                CatmullClarkFace face{};
                face.primitiveIndex = triangle.primitiveIndex;
                face.vertices = {uniqueTriangle, a, uniqueNeighbor, b};
                glm::vec3 polygonNormal(0.0f);
                for (size_t i = 0; i < face.vertices.size(); ++i) {
                    const glm::vec3 p0 = vertices[face.vertices[i]].position;
                    const glm::vec3 p1 = vertices[face.vertices[(i + 1) % face.vertices.size()]].position;
                    polygonNormal += glm::cross(p0, p1);
                }
                if (glm::dot(polygonNormal, triangle.normal) < 0.0f) {
                    std::reverse(face.vertices.begin(), face.vertices.end());
                }
                triangle.consumed = true;
                neighbor.consumed = true;
                faces.push_back(std::move(face));
            }
        }

        for (const SourceTriangleFace& triangle : sourceTriangles) {
            if (triangle.consumed) {
                continue;
            }
            CatmullClarkFace face{};
            face.primitiveIndex = triangle.primitiveIndex;
            face.vertices = {triangle.v[0], triangle.v[1], triangle.v[2]};
            faces.push_back(std::move(face));
        }

        if (faces.empty()) {
            continue;
        }

        for (uint32_t iter = 0; iter < iterations; ++iter) {
            std::vector<Vertex> nextVertices = vertices;
            std::vector<uint32_t> facePointIndices(faces.size(), 0u);
            glm::vec3 minPos(std::numeric_limits<float>::max());
            glm::vec3 maxPos(std::numeric_limits<float>::lowest());
            for (const Vertex& v : vertices) {
                minPos = glm::min(minPos, v.position);
                maxPos = glm::max(maxPos, v.position);
            }
            const float topologyTolerance = std::max(1e-6f, glm::length(maxPos - minPos) * 1e-5f);
            const float topologyTolerance2 = topologyTolerance * topologyTolerance;
            const float invTopologyTolerance = 1.0f / topologyTolerance;
            std::vector<uint32_t> canonicalVertex(vertices.size(), std::numeric_limits<uint32_t>::max());
            std::vector<uint32_t> canonicalRepresentative;
            std::vector<glm::vec3> canonicalPositionSum;
            std::vector<uint32_t> canonicalCount;
            std::unordered_map<WeldPositionKey, std::vector<uint32_t>, WeldPositionKeyHash> topologyCells;

            for (uint32_t vertexIndex = 0; vertexIndex < static_cast<uint32_t>(vertices.size()); ++vertexIndex) {
                const glm::vec3& position = vertices[vertexIndex].position;
                const WeldPositionKey cell = makeWeldCellKey(position, invTopologyTolerance);
                uint32_t bestCanonical = std::numeric_limits<uint32_t>::max();
                float bestDistance2 = topologyTolerance2;

                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const WeldPositionKey neighborCell{cell.x + dx, cell.y + dy, cell.z + dz};
                            auto it = topologyCells.find(neighborCell);
                            if (it == topologyCells.end()) {
                                continue;
                            }
                            for (uint32_t candidate : it->second) {
                                const glm::vec3 center = canonicalPositionSum[candidate] / static_cast<float>(canonicalCount[candidate]);
                                const float distance2 = glm::dot(position - center, position - center);
                                if (distance2 <= bestDistance2) {
                                    bestDistance2 = distance2;
                                    bestCanonical = candidate;
                                }
                            }
                        }
                    }
                }

                if (bestCanonical == std::numeric_limits<uint32_t>::max()) {
                    bestCanonical = static_cast<uint32_t>(canonicalRepresentative.size());
                    canonicalRepresentative.push_back(vertexIndex);
                    canonicalPositionSum.push_back(position);
                    canonicalCount.push_back(1);
                    topologyCells[cell].push_back(bestCanonical);
                } else {
                    canonicalPositionSum[bestCanonical] += position;
                    canonicalCount[bestCanonical]++;
                }

                canonicalVertex[vertexIndex] = bestCanonical;
            }

            std::vector<std::vector<uint32_t>> vertexFaces(canonicalRepresentative.size());
            std::vector<std::vector<uint64_t>> vertexEdges(canonicalRepresentative.size());
            std::unordered_map<uint64_t, CatmullClarkEdge> edges;
            std::vector<glm::vec3> faceNormals(faces.size(), glm::vec3(0.0f, 1.0f, 0.0f));
            for (uint32_t faceIndex = 0; faceIndex < static_cast<uint32_t>(faces.size()); ++faceIndex) {
                faceNormals[faceIndex] = catmullClarkFaceNormal(vertices, faces[faceIndex]);
            }

            for (uint32_t faceIndex = 0; faceIndex < static_cast<uint32_t>(faces.size()); ++faceIndex) {
                const CatmullClarkFace& face = faces[faceIndex];
                facePointIndices[faceIndex] = static_cast<uint32_t>(nextVertices.size());
                nextVertices.push_back(averageVertices(vertices, face.vertices));

                const size_t n = face.vertices.size();
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t a = face.vertices[i];
                    const uint32_t b = face.vertices[(i + 1) % n];
                    if (a >= vertices.size() || b >= vertices.size()) {
                        continue;
                    }

                    const uint32_t canonicalA = canonicalVertex[a];
                    const uint32_t canonicalB = canonicalVertex[b];
                    if (canonicalA == canonicalB || canonicalA >= canonicalRepresentative.size() || canonicalB >= canonicalRepresentative.size()) {
                        continue;
                    }

                    vertexFaces[canonicalA].push_back(faceIndex);
                    const uint64_t key = edgeKey(canonicalA, canonicalB);
                    CatmullClarkEdge& edge = edges[key];
                    edge.canonicalA = std::min(canonicalA, canonicalB);
                    edge.canonicalB = std::max(canonicalA, canonicalB);
                    edge.a = canonicalRepresentative[edge.canonicalA];
                    edge.b = canonicalRepresentative[edge.canonicalB];
                    edge.faces.push_back(faceIndex);
                    vertexEdges[canonicalA].push_back(key);
                    vertexEdges[canonicalB].push_back(key);
                }
            }

            const float creaseNormalDotThreshold = 0.7f;
            for (auto& entry : edges) {
                CatmullClarkEdge& edge = entry.second;
                if (edge.faces.size() <= 1) {
                    edge.crease = true;
                    continue;
                }
                for (size_t i = 0; i < edge.faces.size() && !edge.crease; ++i) {
                    for (size_t j = i + 1; j < edge.faces.size(); ++j) {
                        const uint32_t a = edge.faces[i];
                        const uint32_t b = edge.faces[j];
                        if (a < faceNormals.size() && b < faceNormals.size() && glm::dot(faceNormals[a], faceNormals[b]) < creaseNormalDotThreshold) {
                            edge.crease = true;
                            break;
                        }
                    }
                }
            }

            for (auto& entry : edges) {
                CatmullClarkEdge& edge = entry.second;
                edge.pointIndex = static_cast<uint32_t>(nextVertices.size());
                if (edge.crease || edge.faces.size() == 1) {
                    nextVertices.push_back(lerpVertex(vertices[edge.a], vertices[edge.b], 0.5f));
                } else {
                    std::vector<uint32_t> edgeAverageIndices = {edge.a, edge.b};
                    for (uint32_t faceIndex : edge.faces) {
                        edgeAverageIndices.push_back(facePointIndices[faceIndex]);
                    }
                    nextVertices.push_back(averageVertices(nextVertices, edgeAverageIndices));
                }
            }

            for (uint32_t vertexIndex = 0; vertexIndex < static_cast<uint32_t>(vertices.size()); ++vertexIndex) {
                const Vertex& original = vertices[vertexIndex];
                const uint32_t canonicalIndex = canonicalVertex[vertexIndex];
                if (canonicalIndex >= canonicalRepresentative.size()) {
                    continue;
                }

                std::vector<uint32_t> uniqueFaceIndices = vertexFaces[canonicalIndex];
                std::sort(uniqueFaceIndices.begin(), uniqueFaceIndices.end());
                uniqueFaceIndices.erase(std::unique(uniqueFaceIndices.begin(), uniqueFaceIndices.end()), uniqueFaceIndices.end());

                std::vector<uint64_t> uniqueEdgeKeys = vertexEdges[canonicalIndex];
                std::sort(uniqueEdgeKeys.begin(), uniqueEdgeKeys.end());
                uniqueEdgeKeys.erase(std::unique(uniqueEdgeKeys.begin(), uniqueEdgeKeys.end()), uniqueEdgeKeys.end());

                std::vector<uint32_t> creaseNeighbors;
                for (uint64_t key : uniqueEdgeKeys) {
                    auto eit = edges.find(key);
                    if (eit == edges.end()) {
                        continue;
                    }
                    const CatmullClarkEdge& edge = eit->second;
                    if (edge.crease || edge.faces.size() == 1) {
                        creaseNeighbors.push_back(edge.canonicalA == canonicalIndex ? edge.b : edge.a);
                    }
                }

                glm::vec3 newPosition = original.position;
                glm::vec2 newTexCoord = original.texCoord;
                glm::vec4 newColor = original.color;

                if (creaseNeighbors.size() == 2) {
                    glm::vec3 neighborPosition(0.0f);
                    glm::vec2 neighborTexCoord(0.0f);
                    glm::vec4 neighborColor(0.0f);
                    for (uint32_t neighbor : creaseNeighbors) {
                        neighborPosition += vertices[neighbor].position;
                        neighborTexCoord += vertices[neighbor].texCoord;
                        neighborColor += vertices[neighbor].color;
                    }
                    const float inv = 1.0f / static_cast<float>(creaseNeighbors.size());
                    neighborPosition *= inv;
                    neighborTexCoord *= inv;
                    neighborColor *= inv;
                    newPosition = original.position * 0.75f + neighborPosition * 0.25f;
                    newTexCoord = original.texCoord * 0.75f + neighborTexCoord * 0.25f;
                    newColor = original.color * 0.75f + neighborColor * 0.25f;
                } else if (creaseNeighbors.size() > 2) {
                    newPosition = original.position;
                    newTexCoord = original.texCoord;
                    newColor = original.color;
                } else if (!uniqueFaceIndices.empty()) {
                    glm::vec3 facePosition(0.0f);
                    glm::vec2 faceTexCoord(0.0f);
                    glm::vec4 faceColor(0.0f);
                    for (uint32_t faceIndex : uniqueFaceIndices) {
                        const Vertex& fp = nextVertices[facePointIndices[faceIndex]];
                        facePosition += fp.position;
                        faceTexCoord += fp.texCoord;
                        faceColor += fp.color;
                    }
                    const float n = static_cast<float>(uniqueFaceIndices.size());
                    facePosition /= n;
                    faceTexCoord /= n;
                    faceColor /= n;

                    glm::vec3 edgeMidPosition(0.0f);
                    glm::vec2 edgeMidTexCoord(0.0f);
                    glm::vec4 edgeMidColor(0.0f);
                    uint32_t edgeCount = 0;
                    for (uint64_t key : uniqueEdgeKeys) {
                        auto eit = edges.find(key);
                        if (eit == edges.end()) {
                            continue;
                        }
                        const CatmullClarkEdge& edge = eit->second;
                        const Vertex& a = vertices[edge.a];
                        const Vertex& b = vertices[edge.b];
                        edgeMidPosition += (a.position + b.position) * 0.5f;
                        edgeMidTexCoord += (a.texCoord + b.texCoord) * 0.5f;
                        edgeMidColor += (a.color + b.color) * 0.5f;
                        edgeCount++;
                    }
                    if (edgeCount > 0) {
                        const float invEdge = 1.0f / static_cast<float>(edgeCount);
                        edgeMidPosition *= invEdge;
                        edgeMidTexCoord *= invEdge;
                        edgeMidColor *= invEdge;
                        newPosition = (facePosition + 2.0f * edgeMidPosition + (n - 3.0f) * original.position) / n;
                        newTexCoord = (faceTexCoord + 2.0f * edgeMidTexCoord + (n - 3.0f) * original.texCoord) / n;
                        newColor = (faceColor + 2.0f * edgeMidColor + (n - 3.0f) * original.color) / n;
                    }
                }

                nextVertices[vertexIndex] = catmullClarkBlendVertex(original, newPosition, newTexCoord, newColor);
            }

            std::vector<glm::vec3> canonicalUpdatedPositionSum(canonicalRepresentative.size(), glm::vec3(0.0f));
            std::vector<uint32_t> canonicalUpdatedCount(canonicalRepresentative.size(), 0u);
            for (uint32_t vertexIndex = 0; vertexIndex < static_cast<uint32_t>(vertices.size()); ++vertexIndex) {
                const uint32_t canonicalIndex = canonicalVertex[vertexIndex];
                if (canonicalIndex >= canonicalRepresentative.size()) {
                    continue;
                }
                canonicalUpdatedPositionSum[canonicalIndex] += nextVertices[vertexIndex].position;
                canonicalUpdatedCount[canonicalIndex]++;
            }
            for (uint32_t vertexIndex = 0; vertexIndex < static_cast<uint32_t>(vertices.size()); ++vertexIndex) {
                const uint32_t canonicalIndex = canonicalVertex[vertexIndex];
                if (canonicalIndex >= canonicalRepresentative.size() || canonicalUpdatedCount[canonicalIndex] == 0) {
                    continue;
                }
                nextVertices[vertexIndex].position = canonicalUpdatedPositionSum[canonicalIndex] / static_cast<float>(canonicalUpdatedCount[canonicalIndex]);
            }

            std::vector<CatmullClarkFace> nextFaces;
            nextFaces.reserve(faces.size() * 4u);
            for (uint32_t faceIndex = 0; faceIndex < static_cast<uint32_t>(faces.size()); ++faceIndex) {
                const CatmullClarkFace& face = faces[faceIndex];
                const size_t n = face.vertices.size();
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t current = face.vertices[i];
                    const uint32_t prev = face.vertices[(i + n - 1) % n];
                    const uint32_t next = face.vertices[(i + 1) % n];

                    if (prev >= canonicalVertex.size() || current >= canonicalVertex.size() || next >= canonicalVertex.size()) {
                        continue;
                    }

                    auto prevEdge = edges.find(edgeKey(canonicalVertex[prev], canonicalVertex[current]));
                    auto nextEdge = edges.find(edgeKey(canonicalVertex[current], canonicalVertex[next]));
                    if (prevEdge == edges.end() || nextEdge == edges.end()) {
                        continue;
                    }

                    CatmullClarkFace outFace{};
                    outFace.primitiveIndex = face.primitiveIndex;
                    outFace.vertices = {
                        current,
                        nextEdge->second.pointIndex,
                        facePointIndices[faceIndex],
                        prevEdge->second.pointIndex
                    };
                    nextFaces.push_back(std::move(outFace));
                }
            }

            vertices = std::move(nextVertices);
            faces = std::move(nextFaces);
        }

        std::vector<uint32_t> newIndices;
        std::vector<Primitive> newPrimitives;
        newPrimitives.reserve(primitives.size());
        for (uint32_t primitiveIndex = 0; primitiveIndex < static_cast<uint32_t>(primitives.size()); ++primitiveIndex) {
            Primitive out = primitives[primitiveIndex];
            out.firstVertex = 0;
            out.firstIndex = static_cast<uint32_t>(newIndices.size());
            out.indexCount = 0;

            for (const CatmullClarkFace& face : faces) {
                if (face.primitiveIndex != primitiveIndex || face.vertices.size() < 3) {
                    continue;
                }
                for (uint32_t k = 1; k + 1 < face.vertices.size(); ++k) {
                    const uint32_t i0 = face.vertices[0];
                    const uint32_t i1 = face.vertices[k];
                    const uint32_t i2 = face.vertices[k + 1];
                    if (i0 == i1 || i1 == i2 || i2 == i0) {
                        continue;
                    }
                    newIndices.push_back(i0);
                    newIndices.push_back(i1);
                    newIndices.push_back(i2);
                    out.indexCount += 3u;
                }
            }

            out.vertexCount = static_cast<uint32_t>(vertices.size());
            out.boundingBox = boundsFromIndexRange(vertices, newIndices, out.firstIndex, out.indexCount);
            newPrimitives.push_back(out);
        }

        if (!newIndices.empty()) {
            rebuildSurfaceNormalsAndTangentsWithSharpSplits(vertices, newIndices, newPrimitives);
            mesh->rebuildGeometry(vertices, newIndices, newPrimitives);
            changed = true;
        }
    }

    if (changed) {
        updateTransforms();
        calculateBoundingBox();
    }

    return changed;
}

bool Model::mergeSurfaceVertices(float positionTolerance) {
    positionTolerance = std::max(positionTolerance, 1e-8f);
    const float invTolerance = 1.0f / positionTolerance;
    const float tolerance2 = positionTolerance * positionTolerance;
    bool changed = false;

    for (auto& mesh : m_meshes) {
        if (!mesh || mesh->getVertices().empty()) {
            continue;
        }

        const std::vector<Vertex>& oldVertices = mesh->getVertices();
        const std::vector<uint32_t>& oldIndices = mesh->getIndices();
        const std::vector<Primitive>& oldPrimitives = mesh->getPrimitives();
        if (oldPrimitives.empty()) {
            continue;
        }

        std::vector<WeldCluster> clusters;
        std::vector<Vertex> newVertices;
        std::vector<uint32_t> newIndices;
        std::vector<Primitive> newPrimitives;
        std::unordered_map<WeldPositionKey, std::vector<uint32_t>, WeldPositionKeyHash> spatialCells;
        std::vector<uint32_t> vertexRemap(oldVertices.size(), std::numeric_limits<uint32_t>::max());

        auto absoluteIndex = [&](const Primitive& primitive, uint32_t local) -> uint32_t {
            if (primitive.hasIndices()) {
                return primitive.firstVertex + oldIndices[static_cast<size_t>(primitive.firstIndex) + local];
            }
            return primitive.firstVertex + local;
        };

        auto weldedIndex = [&](uint32_t sourceIndex) -> uint32_t {
            uint32_t& cached = vertexRemap[sourceIndex];
            if (cached != std::numeric_limits<uint32_t>::max()) {
                return cached;
            }

            const Vertex& source = oldVertices[sourceIndex];
            const WeldPositionKey cell = makeWeldCellKey(source.position, invTolerance);
            uint32_t bestCluster = std::numeric_limits<uint32_t>::max();
            float bestDistance2 = tolerance2;

            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const WeldPositionKey neighborCell{cell.x + dx, cell.y + dy, cell.z + dz};
                        auto it = spatialCells.find(neighborCell);
                        if (it == spatialCells.end()) {
                            continue;
                        }
                        for (uint32_t clusterIndex : it->second) {
                            const WeldCluster& cluster = clusters[clusterIndex];
                            if (cluster.count == 0) {
                                continue;
                            }
                            const glm::vec3 center = cluster.positionSum / static_cast<float>(cluster.count);
                            const float distance2 = glm::dot(source.position - center, source.position - center);
                            if (distance2 <= bestDistance2) {
                                bestDistance2 = distance2;
                                bestCluster = clusterIndex;
                            }
                        }
                    }
                }
            }

            if (bestCluster == std::numeric_limits<uint32_t>::max()) {
                bestCluster = static_cast<uint32_t>(clusters.size());
                WeldCluster cluster{};
                cluster.outputIndex = bestCluster;
                clusters.push_back(cluster);
                spatialCells[cell].push_back(bestCluster);
            }

            WeldCluster& cluster = clusters[bestCluster];
            cluster.positionSum += source.position;
            cluster.texCoordSum += source.texCoord;
            cluster.colorSum += source.color;
            cluster.normalSum += source.normal;
            cluster.tangentSum += glm::vec3(source.tangent);
            cluster.tangentSignSum += source.tangent.w;
            cluster.count++;
            cached = cluster.outputIndex;
            return cached;
        };

        for (const Primitive& primitive : oldPrimitives) {
            const uint32_t sourceCount = primitive.hasIndices() ? primitive.indexCount : primitive.vertexCount;
            Primitive out = primitive;
            out.firstVertex = 0;
            out.firstIndex = static_cast<uint32_t>(newIndices.size());
            out.indexCount = 0;
            out.vertexCount = 0;

            for (uint32_t k = 0; k + 2 < sourceCount; k += 3) {
                const uint32_t s0 = absoluteIndex(primitive, k + 0);
                const uint32_t s1 = absoluteIndex(primitive, k + 1);
                const uint32_t s2 = absoluteIndex(primitive, k + 2);
                if (s0 >= oldVertices.size() || s1 >= oldVertices.size() || s2 >= oldVertices.size()) {
                    continue;
                }

                const uint32_t i0 = weldedIndex(s0);
                const uint32_t i1 = weldedIndex(s1);
                const uint32_t i2 = weldedIndex(s2);
                if (i0 == i1 || i1 == i2 || i2 == i0) {
                    continue;
                }

                newIndices.push_back(i0);
                newIndices.push_back(i1);
                newIndices.push_back(i2);
                out.indexCount += 3u;
            }

            out.vertexCount = static_cast<uint32_t>(newVertices.size());
            out.boundingBox = boundsFromIndexRange(newVertices, newIndices, out.firstIndex, out.indexCount);
            newPrimitives.push_back(out);
        }

        newVertices.resize(clusters.size());
        for (const WeldCluster& cluster : clusters) {
            if (cluster.count == 0 || cluster.outputIndex >= newVertices.size()) {
                continue;
            }
            const float invCount = 1.0f / static_cast<float>(cluster.count);
            Vertex v{};
            v.position = cluster.positionSum * invCount;
            v.texCoord = cluster.texCoordSum * invCount;
            v.color = cluster.colorSum * invCount;
            v.normal = glm::dot(cluster.normalSum, cluster.normalSum) > 1e-12f ? glm::normalize(cluster.normalSum) : glm::vec3(0.0f, 1.0f, 0.0f);
            const glm::vec3 tangent = cluster.tangentSum * invCount;
            v.tangent = glm::vec4(glm::dot(tangent, tangent) > 1e-12f ? glm::normalize(tangent) : glm::vec3(pickTangent(v.normal)), cluster.tangentSignSum < 0.0f ? -1.0f : 1.0f);
            newVertices[cluster.outputIndex] = v;
        }

        if (!newVertices.empty() && !newIndices.empty() &&
            (newVertices.size() != oldVertices.size() || newIndices.size() != oldIndices.size())) {
            rebuildSurfaceNormalsAndTangents(newVertices, newIndices);
            for (Primitive& primitive : newPrimitives) {
                primitive.vertexCount = static_cast<uint32_t>(newVertices.size());
                primitive.boundingBox = boundsFromIndexRange(newVertices, newIndices, primitive.firstIndex, primitive.indexCount);
            }
            mesh->rebuildGeometry(newVertices, newIndices, newPrimitives);
            changed = true;
        }
    }

    if (changed) {
        updateTransforms();
        calculateBoundingBox();
    }

    return changed;
}

bool Model::buildNextNaniteLikeLodMesh() {
    for (auto& mesh : m_meshes) {
        if (!mesh) {
            continue;
        }
        if (mesh->isNaniteLikeLodBuildAttempted()) {
            continue;
        }

        mesh->buildNaniteLikeLods();
        return true;
    }

    return false;
}

void Model::forceRebuildNaniteLikeLods() {
    for (auto& mesh : m_meshes) {
        if (mesh) {
            mesh->forceRebuildNaniteLikeLods();
        }
    }
}

std::vector<uint32_t> Model::getMaterialPrimitiveUseCounts() const {
    std::vector<uint32_t> counts(m_materials.size(), 0u);
    for (const auto& mesh : m_meshes) {
        if (!mesh) {
            continue;
        }

        for (const Primitive& primitive : mesh->getPrimitives()) {
            if (primitive.materialIndex >= 0 && static_cast<size_t>(primitive.materialIndex) < counts.size()) {
                counts[static_cast<size_t>(primitive.materialIndex)]++;
            }
        }
    }
    return counts;
}

void Model::draw(VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout,
                 const std::function<bool(const Node&, const Primitive&)>& bindMaterial,
                 const glm::mat4* viewProjection,
                 const NaniteLikeViewParams* naniteView,
                 bool resetNaniteStats,
                 uint64_t gpuDrivenFrameToken) {
    if (resetNaniteStats) {
        m_naniteLikeDrawStats = {};
    }
    for (int rootIndex : m_rootNodes) {
        drawNode(commandBuffer, pipelineLayout, rootIndex, bindMaterial, viewProjection, naniteView, gpuDrivenFrameToken);
    }
}

void Model::prepareGpuDrivenNanite(DescriptorSetLayout& setLayout, DescriptorPool& descriptorPool,
                                   VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout,
                                   const glm::mat4& viewProjection, const NaniteLikeViewParams& naniteView,
                                   uint64_t gpuDrivenFrameToken) {
    if (!m_naniteLikeEnabled) {
        return;
    }

    for (int rootIndex : m_rootNodes) {
        prepareGpuDrivenNaniteNode(setLayout, descriptorPool, commandBuffer, pipelineLayout, rootIndex, viewProjection, naniteView, gpuDrivenFrameToken);
    }
}

void Model::prepareGpuDrivenNaniteNode(DescriptorSetLayout& setLayout, DescriptorPool& descriptorPool,
                                       VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout,
                                       int32_t nodeIndex, const glm::mat4& viewProjection,
                                       const NaniteLikeViewParams& naniteView,
                                       uint64_t gpuDrivenFrameToken) {
    const Node& node = m_nodes[nodeIndex];

    if (node.meshIndex >= 0 && node.meshIndex < static_cast<int>(m_meshes.size())) {
        auto& mesh = m_meshes[node.meshIndex];
        if (intersectsFrustum(mesh->getBoundingBox(), node.worldTransform, viewProjection)) {
            uint32_t lodLevel = 0u;
            if (mesh->hasNaniteLikeLods()) {
                const BoundingBox worldBounds = transformBoundingBox(mesh->getBoundingBox(), node.worldTransform);
                lodLevel = chooseNaniteLikeLodForMesh(
                    *mesh,
                    worldBounds,
                    naniteView.cameraPosition,
                    naniteView.projectionScalePixels,
                    m_naniteLikePixelErrorBudget,
                    maxTransformScale(node.worldTransform),
                    m_naniteLikeLodDistanceFloorScale,
                    m_naniteLikeForcedLodLevel
                );
            }

            if (mesh->prepareGpuDrivenNaniteResources(setLayout, descriptorPool, lodLevel)) {
                mesh->dispatchGpuDrivenNanite(commandBuffer, pipelineLayout, lodLevel, node.worldTransform, viewProjection, gpuDrivenFrameToken);
            }
        }
    }

    for (int childIndex : node.children) {
        prepareGpuDrivenNaniteNode(setLayout, descriptorPool, commandBuffer, pipelineLayout, childIndex, viewProjection, naniteView, gpuDrivenFrameToken);
    }
}

void Model::drawNode(VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout, int32_t nodeIndex,
                     const std::function<bool(const Node&, const Primitive&)>& bindMaterial,
                     const glm::mat4* viewProjection,
                     const NaniteLikeViewParams* naniteView,
                     uint64_t gpuDrivenFrameToken) {
    const Node& node = m_nodes[nodeIndex];

    if (node.meshIndex >= 0 && node.meshIndex < static_cast<int>(m_meshes.size())) {
        auto& mesh = m_meshes[node.meshIndex];
        if (viewProjection && !intersectsFrustum(mesh->getBoundingBox(), node.worldTransform, *viewProjection)) {
            for (int childIndex : node.children) {
                drawNode(commandBuffer, pipelineLayout, childIndex, bindMaterial, viewProjection, naniteView, gpuDrivenFrameToken);
            }
            return;
        }

        uint32_t lodLevel = 0u;
        if (m_naniteLikeEnabled && naniteView && mesh->hasNaniteLikeLods()) {
            const BoundingBox worldBounds = transformBoundingBox(mesh->getBoundingBox(), node.worldTransform);
            lodLevel = chooseNaniteLikeLodForMesh(
                *mesh,
                worldBounds,
                naniteView->cameraPosition,
                naniteView->projectionScalePixels,
                m_naniteLikePixelErrorBudget,
                maxTransformScale(node.worldTransform),
                m_naniteLikeLodDistanceFloorScale,
                m_naniteLikeForcedLodLevel
            );
        }

        m_naniteLikeDrawStats.renderedMeshCount++;
        if (lodLevel > 0u) {
            m_naniteLikeDrawStats.renderedLodMeshCount++;
            if (lodLevel > m_naniteLikeDrawStats.maxSelectedLodLevel) {
                m_naniteLikeDrawStats.maxSelectedLodLevel = lodLevel;
            }
        }

        mesh->bindLod(commandBuffer, lodLevel);

        vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, 
                          sizeof(glm::mat4), &node.worldTransform);

        const std::vector<MeshIndirectDrawBatch>& indirectBatches = mesh->getIndirectDrawBatchesForLod(lodLevel);
        const bool useIndirectBatches = m_naniteLikeEnabled && !indirectBatches.empty();

        if (useIndirectBatches) {
            uint64_t submittedIndexCount = 0;
            uint32_t submittedDrawCount = 0u;
            uint32_t candidatePrimitiveCount = 0u;

            for (const MeshIndirectDrawBatch& batch : indirectBatches) {
                candidatePrimitiveCount += batch.primitiveCount;
            }
            m_naniteLikeDrawStats.candidateClusterCount += candidatePrimitiveCount;
            m_naniteLikeDrawStats.indirectBatchCount += static_cast<uint32_t>(indirectBatches.size());

            for (const MeshIndirectDrawBatch& batch : indirectBatches) {
                Primitive materialPrimitive{};
                materialPrimitive.materialIndex = batch.materialIndex;
                materialPrimitive.indexCount = batch.indexCount;
                materialPrimitive.vertexCount = mesh->getVertexCount();
                materialPrimitive.boundingBox = mesh->getBoundingBox();

                bool shouldDraw = true;
                if (bindMaterial) {
                    shouldDraw = bindMaterial(node, materialPrimitive);
                }
                if (shouldDraw) {
                    submittedDrawCount++;
                    submittedIndexCount += batch.indexCount;
                    m_naniteLikeDrawStats.indirectCommandSlotCount += batch.commandCount;
                    if (gpuDrivenFrameToken != 0 && batch.gpuPreparedFrameToken == gpuDrivenFrameToken) {
                        m_naniteLikeDrawStats.gpuDrivenBatchCount++;
                    }
                    mesh->drawIndirectBatch(commandBuffer, batch, gpuDrivenFrameToken);
                }
            }

            if (submittedIndexCount > 0u) {
                m_naniteLikeDrawStats.submittedClusterCount += submittedDrawCount;
                m_naniteLikeDrawStats.originalIndexCount += mesh->getIndexCount();
                m_naniteLikeDrawStats.selectedIndexCount += submittedIndexCount;
            }
        } else {
            const std::vector<Primitive>& lodPrimitives = mesh->getPrimitivesForLod(lodLevel);
            m_naniteLikeDrawStats.candidateClusterCount += static_cast<uint32_t>(lodPrimitives.size());
            uint64_t submittedIndexCount = 0;

            for (const auto& primitive : lodPrimitives) {
                if (viewProjection && !intersectsFrustum(primitive.boundingBox, node.worldTransform, *viewProjection)) {
                    m_naniteLikeDrawStats.culledClusterCount++;
                    continue;
                }

                bool shouldDraw = true;
                if (bindMaterial) {
                    shouldDraw = bindMaterial(node, primitive);
                }
                if (shouldDraw) {
                    m_naniteLikeDrawStats.submittedClusterCount++;
                    submittedIndexCount += primitive.indexCount;
                    mesh->drawPrimitive(commandBuffer, primitive);
                }
            }

            if (submittedIndexCount > 0u) {
                m_naniteLikeDrawStats.originalIndexCount += lodLevel == 0u ? submittedIndexCount : mesh->getIndexCount();
                m_naniteLikeDrawStats.selectedIndexCount += submittedIndexCount;
            }
        }
    }

    for (int childIndex : node.children) {
        drawNode(commandBuffer, pipelineLayout, childIndex, bindMaterial, viewProjection, naniteView, gpuDrivenFrameToken);
    }
}

} // namespace vkgltf
