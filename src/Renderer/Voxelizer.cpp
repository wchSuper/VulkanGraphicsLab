#include "Renderer/Voxelizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>

namespace vkgltf {
namespace {

struct Tri {
    glm::vec3 a;
    glm::vec3 b;
    glm::vec3 c;
};

static inline float dot3(const glm::vec3& a, const glm::vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline glm::vec3 cross3(const glm::vec3& a, const glm::vec3& b) {
    return glm::vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

static inline void findMinMax(float x0, float x1, float x2, float& mn, float& mx) {
    mn = mx = x0;
    if (x1 < mn) mn = x1;
    if (x1 > mx) mx = x1;
    if (x2 < mn) mn = x2;
    if (x2 > mx) mx = x2;
}

static inline bool planeBoxOverlap(const glm::vec3& normal, float d, const glm::vec3& halfBox) {
    glm::vec3 vmin, vmax;
    for (int dim = 0; dim < 3; ++dim) {
        const float n = normal[dim];
        if (n > 0.0f) {
            vmin[dim] = -halfBox[dim];
            vmax[dim] = halfBox[dim];
        } else {
            vmin[dim] = halfBox[dim];
            vmax[dim] = -halfBox[dim];
        }
    }

    if (dot3(normal, vmin) + d > 0.0f) return false;
    if (dot3(normal, vmax) + d >= 0.0f) return true;
    return false;
}

static inline bool axisTest(float p0, float p1, float rad, float& mn, float& mx) {
    if (p0 < p1) {
        mn = p0;
        mx = p1;
    } else {
        mn = p1;
        mx = p0;
    }
    return !(mn > rad || mx < -rad);
}

static bool triBoxOverlap(const glm::vec3& boxCenter, const glm::vec3& halfBox, const Tri& tri) {
    // Akenine-Moller triangle-box overlap
    glm::vec3 v0 = tri.a - boxCenter;
    glm::vec3 v1 = tri.b - boxCenter;
    glm::vec3 v2 = tri.c - boxCenter;

    glm::vec3 e0 = v1 - v0;
    glm::vec3 e1 = v2 - v1;
    glm::vec3 e2 = v0 - v2;

    float mn, mx;

    // 9 axis tests cross(edge, axis)
    {
        const float fex = std::abs(e0.x);
        const float fey = std::abs(e0.y);
        const float fez = std::abs(e0.z);

        // axis L = e0 x X
        if (!axisTest(e0.z * v0.y - e0.y * v0.z, e0.z * v2.y - e0.y * v2.z, fez * halfBox.y + fey * halfBox.z, mn, mx)) return false;
        // axis L = e0 x Y
        if (!axisTest(-e0.z * v0.x + e0.x * v0.z, -e0.z * v2.x + e0.x * v2.z, fez * halfBox.x + fex * halfBox.z, mn, mx)) return false;
        // axis L = e0 x Z
        if (!axisTest(e0.y * v1.x - e0.x * v1.y, e0.y * v2.x - e0.x * v2.y, fey * halfBox.x + fex * halfBox.y, mn, mx)) return false;
    }

    {
        const float fex = std::abs(e1.x);
        const float fey = std::abs(e1.y);
        const float fez = std::abs(e1.z);

        // axis L = e1 x X
        if (!axisTest(e1.z * v0.y - e1.y * v0.z, e1.z * v2.y - e1.y * v2.z, fez * halfBox.y + fey * halfBox.z, mn, mx)) return false;
        // axis L = e1 x Y
        if (!axisTest(-e1.z * v0.x + e1.x * v0.z, -e1.z * v2.x + e1.x * v2.z, fez * halfBox.x + fex * halfBox.z, mn, mx)) return false;
        // axis L = e1 x Z
        if (!axisTest(e1.y * v0.x - e1.x * v0.y, e1.y * v1.x - e1.x * v1.y, fey * halfBox.x + fex * halfBox.y, mn, mx)) return false;
    }

    {
        const float fex = std::abs(e2.x);
        const float fey = std::abs(e2.y);
        const float fez = std::abs(e2.z);

        // axis L = e2 x X
        if (!axisTest(e2.z * v0.y - e2.y * v0.z, e2.z * v1.y - e2.y * v1.z, fez * halfBox.y + fey * halfBox.z, mn, mx)) return false;
        // axis L = e2 x Y
        if (!axisTest(-e2.z * v0.x + e2.x * v0.z, -e2.z * v1.x + e2.x * v1.z, fez * halfBox.x + fex * halfBox.z, mn, mx)) return false;
        // axis L = e2 x Z
        if (!axisTest(e2.y * v1.x - e2.x * v1.y, e2.y * v2.x - e2.x * v2.y, fey * halfBox.x + fex * halfBox.y, mn, mx)) return false;
    }

    // test overlap in X, Y, Z
    findMinMax(v0.x, v1.x, v2.x, mn, mx);
    if (mn > halfBox.x || mx < -halfBox.x) return false;

    findMinMax(v0.y, v1.y, v2.y, mn, mx);
    if (mn > halfBox.y || mx < -halfBox.y) return false;

    findMinMax(v0.z, v1.z, v2.z, mn, mx);
    if (mn > halfBox.z || mx < -halfBox.z) return false;

    // test if the box intersects the plane of the triangle
    const glm::vec3 normal = cross3(e0, v2 - v0);
    const float d = -dot3(normal, v0);

    if (!planeBoxOverlap(normal, d, halfBox)) return false;

    return true;
}

static inline size_t flattenIndex(int x, int y, int z, const glm::ivec3& res) {
    return static_cast<size_t>((z * res.y + y) * res.x + x);
}

} // namespace

VoxelizationResult voxelizeSolid(const std::vector<VoxelTriangle>& trianglesIn, const glm::ivec3& resolution) {
    VoxelizationResult result;
    result.resolution = resolution;

    if (resolution.x <= 0 || resolution.y <= 0 || resolution.z <= 0) {
        throw std::runtime_error("voxelizeSolid: resolution must be positive");
    }

    if (trianglesIn.empty()) {
        return result;
    }

    glm::vec3 bmin(std::numeric_limits<float>::max());
    glm::vec3 bmax(std::numeric_limits<float>::lowest());
    std::vector<Tri> tris;
    tris.reserve(trianglesIn.size());

    for (const auto& t : trianglesIn) {
        Tri tri{t.a, t.b, t.c};
        tris.push_back(tri);
        bmin = glm::min(bmin, tri.a);
        bmin = glm::min(bmin, tri.b);
        bmin = glm::min(bmin, tri.c);
        bmax = glm::max(bmax, tri.a);
        bmax = glm::max(bmax, tri.b);
        bmax = glm::max(bmax, tri.c);
    }

    // Avoid degenerate bounds
    glm::vec3 extent = bmax - bmin;
    extent = glm::max(extent, glm::vec3(1e-6f));

    const glm::vec3 voxelSize = extent / glm::vec3(resolution);
    const float precision = 0.10f * std::min({voxelSize.x, voxelSize.y, voxelSize.z});
    const glm::vec3 half = voxelSize * 0.5f + glm::vec3(precision);

    result.boundsMin = bmin;
    result.boundsMax = bmax;
    result.voxelSize = voxelSize;

    const size_t total = static_cast<size_t>(resolution.x) * static_cast<size_t>(resolution.y) * static_cast<size_t>(resolution.z);

    // surface occupancy
    std::vector<uint8_t> occ(total, 0);

    auto toVoxelCoord = [&](float p, int axis) {
        const float rel = (p - bmin[axis]) / voxelSize[axis];
        return static_cast<int>(std::floor(rel));
    };

    for (const Tri& tri : tris) {
        glm::vec3 tmin = glm::min(tri.a, glm::min(tri.b, tri.c));
        glm::vec3 tmax = glm::max(tri.a, glm::max(tri.b, tri.c));

        glm::ivec3 vmin(
            std::clamp(toVoxelCoord(tmin.x, 0), 0, resolution.x - 1),
            std::clamp(toVoxelCoord(tmin.y, 1), 0, resolution.y - 1),
            std::clamp(toVoxelCoord(tmin.z, 2), 0, resolution.z - 1)
        );
        glm::ivec3 vmax(
            std::clamp(toVoxelCoord(tmax.x, 0), 0, resolution.x - 1),
            std::clamp(toVoxelCoord(tmax.y, 1), 0, resolution.y - 1),
            std::clamp(toVoxelCoord(tmax.z, 2), 0, resolution.z - 1)
        );

        // Expand a bit to be safe
        vmin = glm::max(vmin - glm::ivec3(1), glm::ivec3(0));
        vmax = glm::min(vmax + glm::ivec3(1), resolution - glm::ivec3(1));

        for (int z = vmin.z; z <= vmax.z; ++z) {
            for (int y = vmin.y; y <= vmax.y; ++y) {
                for (int x = vmin.x; x <= vmax.x; ++x) {
                    const glm::vec3 center = bmin + (glm::vec3(x + 0.5f, y + 0.5f, z + 0.5f) * voxelSize);
                    if (triBoxOverlap(center, half, tri)) {
                        occ[flattenIndex(x, y, z, resolution)] = 1;
                    }
                }
            }
        }
    }

    // Flood fill outside on empty voxels (non-surface)
    std::vector<uint8_t> outside(total, 0);
    std::queue<glm::ivec3> q;

    auto tryPush = [&](int x, int y, int z) {
        if (x < 0 || y < 0 || z < 0 || x >= resolution.x || y >= resolution.y || z >= resolution.z) return;
        const size_t idx = flattenIndex(x, y, z, resolution);
        if (occ[idx]) return;
        if (outside[idx]) return;
        outside[idx] = 1;
        q.push(glm::ivec3(x, y, z));
    };

    // boundary seeds
    for (int x = 0; x < resolution.x; ++x) {
        for (int y = 0; y < resolution.y; ++y) {
            tryPush(x, y, 0);
            tryPush(x, y, resolution.z - 1);
        }
    }
    for (int x = 0; x < resolution.x; ++x) {
        for (int z = 0; z < resolution.z; ++z) {
            tryPush(x, 0, z);
            tryPush(x, resolution.y - 1, z);
        }
    }
    for (int y = 0; y < resolution.y; ++y) {
        for (int z = 0; z < resolution.z; ++z) {
            tryPush(0, y, z);
            tryPush(resolution.x - 1, y, z);
        }
    }

    const std::array<glm::ivec3, 6> nbr = {
        glm::ivec3(1, 0, 0), glm::ivec3(-1, 0, 0),
        glm::ivec3(0, 1, 0), glm::ivec3(0, -1, 0),
        glm::ivec3(0, 0, 1), glm::ivec3(0, 0, -1)
    };

    while (!q.empty()) {
        glm::ivec3 p = q.front();
        q.pop();
        for (const auto& d : nbr) {
            const glm::ivec3 n = p + d;
            tryPush(n.x, n.y, n.z);
        }
    }

    result.centers.reserve(total / 4);

    for (int z = 0; z < resolution.z; ++z) {
        for (int y = 0; y < resolution.y; ++y) {
            for (int x = 0; x < resolution.x; ++x) {
                const size_t idx = flattenIndex(x, y, z, resolution);
                const bool solid = occ[idx] || (!outside[idx]);
                if (!solid) continue;
                const glm::vec3 center = bmin + (glm::vec3(x + 0.5f, y + 0.5f, z + 0.5f) * voxelSize);
                result.centers.push_back(center);
            }
        }
    }

    return result;
}

VoxelizationResult voxelizeSolid(const std::vector<VoxelTriangle>& trianglesIn, float voxelCellSize) {
    VoxelizationResult result;

    if (voxelCellSize <= 0.0f) {
        throw std::runtime_error("voxelizeSolid: voxelCellSize must be positive");
    }

    if (trianglesIn.empty()) {
        return result;
    }

    glm::vec3 bmin(std::numeric_limits<float>::max());
    glm::vec3 bmax(std::numeric_limits<float>::lowest());
    std::vector<Tri> tris;
    tris.reserve(trianglesIn.size());

    for (const auto& t : trianglesIn) {
        Tri tri{t.a, t.b, t.c};
        tris.push_back(tri);
        bmin = glm::min(bmin, tri.a);
        bmin = glm::min(bmin, tri.b);
        bmin = glm::min(bmin, tri.c);
        bmax = glm::max(bmax, tri.a);
        bmax = glm::max(bmax, tri.b);
        bmax = glm::max(bmax, tri.c);
    }

    // Avoid degenerate bounds
    glm::vec3 extent = bmax - bmin;
    extent = glm::max(extent, glm::vec3(1e-6f));

    glm::ivec3 resolution(
        std::max(1, static_cast<int>(std::ceil(extent.x / voxelCellSize))),
        std::max(1, static_cast<int>(std::ceil(extent.y / voxelCellSize))),
        std::max(1, static_cast<int>(std::ceil(extent.z / voxelCellSize)))
    );

    const int maxRes = 1024;
    if (resolution.x > maxRes || resolution.y > maxRes || resolution.z > maxRes) {
        throw std::runtime_error("voxelizeSolid: computed resolution exceeds limit; increase voxelCellSize");
    }

    const glm::vec3 voxelSize(voxelCellSize);
    const float precision = 0.10f * voxelCellSize;
    const glm::vec3 half = voxelSize * 0.5f + glm::vec3(precision);

    result.boundsMin = bmin;
    result.boundsMax = bmin + (glm::vec3(resolution) * voxelSize);
    result.resolution = resolution;
    result.voxelSize = voxelSize;

    const size_t total = static_cast<size_t>(resolution.x) * static_cast<size_t>(resolution.y) * static_cast<size_t>(resolution.z);

    std::vector<uint8_t> occ(total, 0);

    auto toVoxelCoord = [&](float p, int axis) {
        const float rel = (p - bmin[axis]) / voxelSize[axis];
        return static_cast<int>(std::floor(rel));
    };

    for (const Tri& tri : tris) {
        glm::vec3 tmin = glm::min(tri.a, glm::min(tri.b, tri.c));
        glm::vec3 tmax = glm::max(tri.a, glm::max(tri.b, tri.c));

        glm::ivec3 vmin(
            std::clamp(toVoxelCoord(tmin.x, 0), 0, resolution.x - 1),
            std::clamp(toVoxelCoord(tmin.y, 1), 0, resolution.y - 1),
            std::clamp(toVoxelCoord(tmin.z, 2), 0, resolution.z - 1)
        );
        glm::ivec3 vmax(
            std::clamp(toVoxelCoord(tmax.x, 0), 0, resolution.x - 1),
            std::clamp(toVoxelCoord(tmax.y, 1), 0, resolution.y - 1),
            std::clamp(toVoxelCoord(tmax.z, 2), 0, resolution.z - 1)
        );

        vmin = glm::max(vmin - glm::ivec3(1), glm::ivec3(0));
        vmax = glm::min(vmax + glm::ivec3(1), resolution - glm::ivec3(1));

        for (int z = vmin.z; z <= vmax.z; ++z) {
            for (int y = vmin.y; y <= vmax.y; ++y) {
                for (int x = vmin.x; x <= vmax.x; ++x) {
                    const glm::vec3 center = bmin + (glm::vec3(x + 0.5f, y + 0.5f, z + 0.5f) * voxelSize);
                    if (triBoxOverlap(center, half, tri)) {
                        occ[flattenIndex(x, y, z, resolution)] = 1;
                    }
                }
            }
        }
    }

    std::vector<uint8_t> outside(total, 0);
    std::queue<glm::ivec3> q;

    auto tryPush = [&](int x, int y, int z) {
        if (x < 0 || y < 0 || z < 0 || x >= resolution.x || y >= resolution.y || z >= resolution.z) return;
        const size_t idx = flattenIndex(x, y, z, resolution);
        if (occ[idx]) return;
        if (outside[idx]) return;
        outside[idx] = 1;
        q.push(glm::ivec3(x, y, z));
    };

    for (int x = 0; x < resolution.x; ++x) {
        for (int y = 0; y < resolution.y; ++y) {
            tryPush(x, y, 0);
            tryPush(x, y, resolution.z - 1);
        }
    }
    for (int x = 0; x < resolution.x; ++x) {
        for (int z = 0; z < resolution.z; ++z) {
            tryPush(x, 0, z);
            tryPush(x, resolution.y - 1, z);
        }
    }
    for (int y = 0; y < resolution.y; ++y) {
        for (int z = 0; z < resolution.z; ++z) {
            tryPush(0, y, z);
            tryPush(resolution.x - 1, y, z);
        }
    }

    const std::array<glm::ivec3, 6> nbr = {
        glm::ivec3(1, 0, 0), glm::ivec3(-1, 0, 0),
        glm::ivec3(0, 1, 0), glm::ivec3(0, -1, 0),
        glm::ivec3(0, 0, 1), glm::ivec3(0, 0, -1)
    };

    while (!q.empty()) {
        glm::ivec3 p = q.front();
        q.pop();
        for (const auto& d : nbr) {
            const glm::ivec3 n = p + d;
            tryPush(n.x, n.y, n.z);
        }
    }

    result.centers.reserve(total / 4);

    for (int z = 0; z < resolution.z; ++z) {
        for (int y = 0; y < resolution.y; ++y) {
            for (int x = 0; x < resolution.x; ++x) {
                const size_t idx = flattenIndex(x, y, z, resolution);
                const bool solid = occ[idx] || (!outside[idx]);
                if (!solid) continue;
                const glm::vec3 center = bmin + (glm::vec3(x + 0.5f, y + 0.5f, z + 0.5f) * voxelSize);
                result.centers.push_back(center);
            }
        }
    }

    return result;
}

} // namespace vkgltf
