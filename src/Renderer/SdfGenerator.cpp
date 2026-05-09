#include "Renderer/SdfGenerator.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>

namespace vkgltf {
namespace {

static inline float dot3(const glm::vec3& a, const glm::vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline float clampf(float v, float a, float b) {
    return std::max(a, std::min(v, b));
}

static inline glm::vec3 closestPointOnTriangle(const glm::vec3& p, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    // Ericson: Real-Time Collision Detection
    const glm::vec3 ab = b - a;
    const glm::vec3 ac = c - a;
    const glm::vec3 ap = p - a;

    const float d1 = dot3(ab, ap);
    const float d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const glm::vec3 bp = p - b;
    const float d3 = dot3(ab, bp);
    const float d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        return a + v * ab;
    }

    const glm::vec3 cp = p - c;
    const float d5 = dot3(ab, cp);
    const float d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        return a + w * ac;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + w * (c - b);
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    return a + ab * v + ac * w;
}

static inline float sqr(float x) {
    return x * x;
}

static inline float distanceSqPointTriangle(const glm::vec3& p, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    const glm::vec3 q = closestPointOnTriangle(p, a, b, c);
    const glm::vec3 d = p - q;
    return dot3(d, d);
}

static inline bool rayIntersectsTriangle(const glm::vec3& orig, const glm::vec3& dir,
                                        const glm::vec3& a, const glm::vec3& b, const glm::vec3& c,
                                        float& outT) {
    // Moller-Trumbore
    const float eps = 1e-8f;
    const glm::vec3 ab = b - a;
    const glm::vec3 ac = c - a;
    const glm::vec3 pvec = glm::cross(dir, ac);
    const float det = dot3(ab, pvec);
    if (std::abs(det) < eps) return false;
    const float invDet = 1.0f / det;

    const glm::vec3 tvec = orig - a;
    const float u = dot3(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return false;

    const glm::vec3 qvec = glm::cross(tvec, ab);
    const float v = dot3(dir, qvec) * invDet;
    if (v < 0.0f || (u + v) > 1.0f) return false;

    const float t = dot3(ac, qvec) * invDet;
    if (t <= eps) return false;

    outT = t;
    return true;
}

[[maybe_unused]] static inline bool pointInsideMeshRaycast(const glm::vec3& p, const std::vector<VoxelTriangle>& tris,
                                         const glm::vec3& meshBmin, const glm::vec3& meshBmax) {
    // Cast ray along +X from outside mesh bounds.
    const glm::vec3 dir(1.0f, 0.0f, 0.0f);
    const float margin = std::max(1e-4f, 1e-4f * (meshBmax.x - meshBmin.x));
    glm::vec3 origin = p;
    origin.x = meshBmin.x - margin;

    int hits = 0;
    for (const auto& t : tris) {
        float th;
        if (rayIntersectsTriangle(origin, dir, t.a, t.b, t.c, th)) {
            // th is distance along +X; compare against p.x to ensure intersection is in front of p
            const float xHit = origin.x + th;
            if (xHit > p.x) {
                hits++;
            }
        }
    }

    return (hits & 1) == 1;
}

static inline size_t flattenIndex(int x, int y, int z, const glm::ivec3& res) {
    return static_cast<size_t>((z * res.y + y) * res.x + x);
}

} // namespace

SdfVolume generateSdfVolume(const std::vector<VoxelTriangle>& triangles, const SdfGenerationParams& params, std::atomic<uint64_t>* progressDone) {
    SdfVolume out;
    out.signedDistance = params.signedDistance;

    const glm::ivec3 coreRes(
        std::max(1, params.resolution.x),
        std::max(1, params.resolution.y),
        std::max(1, params.resolution.z)
    );
    const int pad = std::max(0, params.paddingVoxels);
    const glm::ivec3 res = coreRes + glm::ivec3(pad * 2);

    if (triangles.empty()) {
        out.resolution = res;
        out.cellSize = glm::vec3(0.0f);
        out.paddingVoxels = pad;
        return out;
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    glm::vec3 bmin(std::numeric_limits<float>::max());
    glm::vec3 bmax(std::numeric_limits<float>::lowest());
    for (const auto& t : triangles) {
        bmin = glm::min(bmin, t.a);
        bmin = glm::min(bmin, t.b);
        bmin = glm::min(bmin, t.c);
        bmax = glm::max(bmax, t.a);
        bmax = glm::max(bmax, t.b);
        bmax = glm::max(bmax, t.c);
    }

    const glm::vec3 meshBmin = bmin;
    const glm::vec3 meshBmax = bmax;

    glm::vec3 coreBmin = meshBmin;
    glm::vec3 coreBmax = meshBmax;
    if (params.clipBoundsEnabled) {
        const glm::vec3 clipMin = glm::min(params.clipBoundsMin, params.clipBoundsMax);
        const glm::vec3 clipMax = glm::max(params.clipBoundsMin, params.clipBoundsMax);
        coreBmin = glm::max(coreBmin, clipMin);
        coreBmax = glm::min(coreBmax, clipMax);
    }

    if (coreBmin.x >= coreBmax.x || coreBmin.y >= coreBmax.y || coreBmin.z >= coreBmax.z) {
        out.meshBoundsMin = meshBmin;
        out.meshBoundsMax = meshBmax;
        out.gridBoundsMin = coreBmin;
        out.gridBoundsMax = coreBmax;
        out.resolution = glm::ivec3(0);
        out.cellSize = glm::vec3(0.0f);
        out.paddingVoxels = pad;
        return out;
    }

    glm::vec3 extent = coreBmax - coreBmin;
    extent = glm::max(extent, glm::vec3(1e-6f));

    const glm::vec3 cellSize = extent / glm::vec3(coreRes);
    const glm::vec3 gridMin = coreBmin - (glm::vec3(static_cast<float>(pad)) * cellSize);
    const glm::vec3 gridMax = gridMin + (glm::vec3(res) * cellSize);

    const size_t total = static_cast<size_t>(res.x) * static_cast<size_t>(res.y) * static_cast<size_t>(res.z);
    out.values.resize(total);

    std::vector<std::vector<uint32_t>> triangleBuckets(total);
    auto toGridCoord = [&](float p, int axis) {
        const float rel = (p - gridMin[axis]) / cellSize[axis];
        return static_cast<int>(std::floor(rel));
    };
    for (uint32_t triIndex = 0; triIndex < static_cast<uint32_t>(triangles.size()); ++triIndex) {
        const auto& tri = triangles[triIndex];
        const glm::vec3 tmin = glm::min(tri.a, glm::min(tri.b, tri.c));
        const glm::vec3 tmax = glm::max(tri.a, glm::max(tri.b, tri.c));

        glm::ivec3 vmin(
            toGridCoord(tmin.x, 0),
            toGridCoord(tmin.y, 1),
            toGridCoord(tmin.z, 2)
        );
        glm::ivec3 vmax(
            toGridCoord(tmax.x, 0),
            toGridCoord(tmax.y, 1),
            toGridCoord(tmax.z, 2)
        );

        if (vmax.x < 0 || vmax.y < 0 || vmax.z < 0 || vmin.x >= res.x || vmin.y >= res.y || vmin.z >= res.z) {
            continue;
        }

        vmin = glm::max(vmin - glm::ivec3(1), glm::ivec3(0));
        vmax = glm::min(vmax + glm::ivec3(1), res - glm::ivec3(1));

        for (int z = vmin.z; z <= vmax.z; ++z) {
            for (int y = vmin.y; y <= vmax.y; ++y) {
                for (int x = vmin.x; x <= vmax.x; ++x) {
                    triangleBuckets[flattenIndex(x, y, z, res)].push_back(triIndex);
                }
            }
        }
    }

    const float minCellSize = std::max(1e-6f, std::min(cellSize.x, std::min(cellSize.y, cellSize.z)));
    const int maxSearchRadius = std::max(res.x, std::max(res.y, res.z));

    const glm::vec3 dir(1.0f, 0.0f, 0.0f);
    const float margin = std::max(1e-4f, 1e-4f * (meshBmax.x - meshBmin.x));

    const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t threadCount = std::max(1u, std::min<uint32_t>(hw, static_cast<uint32_t>(res.z)));
    std::vector<float> localMin(threadCount, std::numeric_limits<float>::max());
    std::vector<float> localMax(threadCount, std::numeric_limits<float>::lowest());
    std::atomic<int> nextZ{0};

    auto worker = [&](uint32_t tid) {
        float minVt = std::numeric_limits<float>::max();
        float maxVt = std::numeric_limits<float>::lowest();
        std::vector<uint32_t> visited(triangles.size(), 0u);
        uint32_t visitStamp = 1u;

        while (true) {
            const int z = nextZ.fetch_add(1, std::memory_order_relaxed);
            if (z >= res.z) break;

            for (int y = 0; y < res.y; ++y) {
                for (int x = 0; x < res.x; ++x) {
                    const glm::vec3 p = gridMin + (glm::vec3(x + 0.5f, y + 0.5f, z + 0.5f) * cellSize);

                    if (++visitStamp == 0u) {
                        std::fill(visited.begin(), visited.end(), 0u);
                        visitStamp = 1u;
                    }

                    float bestSq = std::numeric_limits<float>::max();
                    auto testTriangle = [&](uint32_t triIndex) {
                        if (triIndex >= triangles.size()) return;
                        if (visited[triIndex] == visitStamp) return;
                        visited[triIndex] = visitStamp;
                        const auto& tri = triangles[triIndex];
                        const float d2 = distanceSqPointTriangle(p, tri.a, tri.b, tri.c);
                        if (d2 < bestSq) bestSq = d2;
                    };

                    int dynamicMaxRadius = maxSearchRadius;
                    for (int radius = 0; radius <= dynamicMaxRadius; ++radius) {
                        const int xmin = std::max(0, x - radius);
                        const int xmax = std::min(res.x - 1, x + radius);
                        const int ymin = std::max(0, y - radius);
                        const int ymax = std::min(res.y - 1, y + radius);
                        const int zmin = std::max(0, z - radius);
                        const int zmax = std::min(res.z - 1, z + radius);

                        for (int zz = zmin; zz <= zmax; ++zz) {
                            for (int yy = ymin; yy <= ymax; ++yy) {
                                for (int xx = xmin; xx <= xmax; ++xx) {
                                    const int shell = std::max(std::abs(xx - x), std::max(std::abs(yy - y), std::abs(zz - z)));
                                    if (shell != radius) continue;
                                    const auto& bucket = triangleBuckets[flattenIndex(xx, yy, zz, res)];
                                    for (uint32_t triIndex : bucket) {
                                        testTriangle(triIndex);
                                    }
                                }
                            }
                        }

                        if (bestSq < std::numeric_limits<float>::max()) {
                            const int neededRadius = std::min(
                                maxSearchRadius,
                                std::max(radius, static_cast<int>(std::ceil(std::sqrt(std::max(0.0f, bestSq)) / minCellSize)) + 2)
                            );
                            dynamicMaxRadius = std::min(dynamicMaxRadius, neededRadius);
                            if (radius >= dynamicMaxRadius) {
                                break;
                            }
                        }
                    }

                    if (bestSq == std::numeric_limits<float>::max()) {
                        for (uint32_t triIndex = 0; triIndex < static_cast<uint32_t>(triangles.size()); ++triIndex) {
                            testTriangle(triIndex);
                        }
                    }

                    int hits = 0;
                    if (params.signedDistance) {
                        glm::vec3 origin = p;
                        origin.x = meshBmin.x - margin;

                        for (const auto& tri : triangles) {
                            float th;
                            if (rayIntersectsTriangle(origin, dir, tri.a, tri.b, tri.c, th)) {
                                const float xHit = origin.x + th;
                                if (xHit > p.x) {
                                    hits++;
                                }
                            }
                        }
                    }

                    float dist = std::sqrt(std::max(0.0f, bestSq));
                    if (params.signedDistance && (hits & 1) == 1) dist = -dist;

                    const size_t idx = flattenIndex(x, y, z, res);
                    out.values[idx] = dist;
                    minVt = std::min(minVt, dist);
                    maxVt = std::max(maxVt, dist);
                }

                if (progressDone) {
                    progressDone->fetch_add(static_cast<uint64_t>(res.x), std::memory_order_relaxed);
                }
            }
        }

        localMin[tid] = minVt;
        localMax[tid] = maxVt;
    };

    std::vector<std::thread> threads;
    threads.reserve(threadCount);
    for (uint32_t t = 0; t < threadCount; ++t) {
        threads.emplace_back(worker, t);
    }
    for (auto& th : threads) {
        th.join();
    }

    float minV = std::numeric_limits<float>::max();
    float maxV = std::numeric_limits<float>::lowest();
    for (uint32_t t = 0; t < threadCount; ++t) {
        minV = std::min(minV, localMin[t]);
        maxV = std::max(maxV, localMax[t]);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    out.meshBoundsMin = bmin;
    out.meshBoundsMax = bmax;
    out.gridBoundsMin = gridMin;
    out.gridBoundsMax = gridMax;
    out.resolution = res;
    out.cellSize = cellSize;
    out.paddingVoxels = pad;
    out.minValue = (minV == std::numeric_limits<float>::max()) ? 0.0f : minV;
    out.maxValue = (maxV == std::numeric_limits<float>::lowest()) ? 0.0f : maxV;
    out.buildTimeMs = ms;

    return out;
}

SdfVolume generateSdfVolumeFromVoxelCounts(
    const std::vector<uint32_t>& counts,
    const glm::vec3& meshBoundsMin,
    const glm::vec3& meshBoundsMax,
    const SdfGenerationParams& params
) {
    SdfVolume out;
    out.signedDistance = params.signedDistance;

    const glm::ivec3 coreRes(
        std::max(1, params.resolution.x),
        std::max(1, params.resolution.y),
        std::max(1, params.resolution.z)
    );
    const int pad = std::max(0, params.paddingVoxels);
    const glm::ivec3 res = coreRes + glm::ivec3(pad * 2);

    const glm::vec3 meshBmin = meshBoundsMin;
    const glm::vec3 meshBmax = meshBoundsMax;

    glm::vec3 coreBmin = meshBmin;
    glm::vec3 coreBmax = meshBmax;
    if (params.clipBoundsEnabled) {
        const glm::vec3 clipMin = glm::min(params.clipBoundsMin, params.clipBoundsMax);
        const glm::vec3 clipMax = glm::max(params.clipBoundsMin, params.clipBoundsMax);
        coreBmin = glm::max(coreBmin, clipMin);
        coreBmax = glm::min(coreBmax, clipMax);
    }

    if (coreBmin.x >= coreBmax.x || coreBmin.y >= coreBmax.y || coreBmin.z >= coreBmax.z) {
        out.meshBoundsMin = meshBmin;
        out.meshBoundsMax = meshBmax;
        out.gridBoundsMin = coreBmin;
        out.gridBoundsMax = coreBmax;
        out.resolution = glm::ivec3(0);
        out.cellSize = glm::vec3(0.0f);
        out.paddingVoxels = pad;
        out.minValue = 0.0f;
        out.maxValue = 0.0f;
        out.buildTimeMs = 0.0;
        return out;
    }

    glm::vec3 extent = coreBmax - coreBmin;
    extent = glm::max(extent, glm::vec3(1e-6f));

    const glm::vec3 cellSize = extent / glm::vec3(coreRes);
    const glm::vec3 gridMin = coreBmin - (glm::vec3(static_cast<float>(pad)) * cellSize);
    const glm::vec3 gridMax = gridMin + (glm::vec3(res) * cellSize);

    const size_t total = static_cast<size_t>(res.x) * static_cast<size_t>(res.y) * static_cast<size_t>(res.z);
    out.values.assign(total, std::numeric_limits<float>::max());

    if (counts.size() != total) {
        throw std::runtime_error("generateSdfVolumeFromVoxelCounts: counts size mismatch");
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    auto clampi = [](int v, int a, int b) { return std::max(a, std::min(v, b)); };

    auto sample = [&](int x, int y, int z) -> uint32_t {
        x = clampi(x, 0, res.x - 1);
        y = clampi(y, 0, res.y - 1);
        z = clampi(z, 0, res.z - 1);
        return counts[flattenIndex(x, y, z, res)];
    };

    using Item = std::pair<float, uint32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;

    for (int z = 0; z < res.z; ++z) {
        for (int y = 0; y < res.y; ++y) {
            for (int x = 0; x < res.x; ++x) {
                const bool center = (sample(x, y, z) > 0u);
                float minStep = std::numeric_limits<float>::max();

                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            const bool nb = (sample(x + dx, y + dy, z + dz) > 0u);
                            if (nb != center) {
                                const glm::vec3 step(
                                    float(dx) * cellSize.x,
                                    float(dy) * cellSize.y,
                                    float(dz) * cellSize.z
                                );
                                minStep = std::min(minStep, glm::length(step));
                            }
                        }
                    }
                }

                if (minStep < std::numeric_limits<float>::max()) {
                    const float init = 0.5f * minStep;
                    const uint32_t idx = static_cast<uint32_t>(flattenIndex(x, y, z, res));
                    out.values[idx] = init;
                    pq.push({init, idx});
                }
            }
        }
    }

    if (pq.empty()) {
        out.values.assign(total, 0.0f);
        out.meshBoundsMin = meshBmin;
        out.meshBoundsMax = meshBmax;
        out.gridBoundsMin = gridMin;
        out.gridBoundsMax = gridMax;
        out.resolution = res;
        out.cellSize = cellSize;
        out.paddingVoxels = pad;
        out.minValue = 0.0f;
        out.maxValue = 0.0f;
        out.buildTimeMs = 0.0;
        return out;
    }

    const glm::ivec3 nbr[26] = {
        {-1,-1,-1},{0,-1,-1},{1,-1,-1},
        {-1, 0,-1},{0, 0,-1},{1, 0,-1},
        {-1, 1,-1},{0, 1,-1},{1, 1,-1},
        {-1,-1, 0},{0,-1, 0},{1,-1, 0},
        {-1, 0, 0},          {1, 0, 0},
        {-1, 1, 0},{0, 1, 0},{1, 1, 0},
        {-1,-1, 1},{0,-1, 1},{1,-1, 1},
        {-1, 0, 1},{0, 0, 1},{1, 0, 1},
        {-1, 1, 1},{0, 1, 1},{1, 1, 1},
    };

    while (!pq.empty()) {
        auto [dist, idx] = pq.top();
        pq.pop();
        if (dist > out.values[idx]) continue;

        const int x = static_cast<int>(idx % static_cast<uint32_t>(res.x));
        const int y = static_cast<int>((idx / static_cast<uint32_t>(res.x)) % static_cast<uint32_t>(res.y));
        const int z = static_cast<int>(idx / static_cast<uint32_t>(res.x * res.y));

        for (const glm::ivec3& d : nbr) {
            const int nx = x + d.x;
            const int ny = y + d.y;
            const int nz = z + d.z;
            if (nx < 0 || ny < 0 || nz < 0 || nx >= res.x || ny >= res.y || nz >= res.z) continue;
            const uint32_t nidx = static_cast<uint32_t>(flattenIndex(nx, ny, nz, res));

            const glm::vec3 step(
                float(d.x) * cellSize.x,
                float(d.y) * cellSize.y,
                float(d.z) * cellSize.z
            );
            const float newDist = dist + glm::length(step);
            if (newDist < out.values[nidx]) {
                out.values[nidx] = newDist;
                pq.push({newDist, nidx});
            }
        }
    }

    float minV = std::numeric_limits<float>::max();
    float maxV = std::numeric_limits<float>::lowest();
    for (size_t i = 0; i < total; ++i) {
        float v = out.values[i];
        if (params.signedDistance && counts[i] > 0u) {
            v = -v;
            out.values[i] = v;
        }
        minV = std::min(minV, v);
        maxV = std::max(maxV, v);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    out.meshBoundsMin = meshBmin;
    out.meshBoundsMax = meshBmax;
    out.gridBoundsMin = gridMin;
    out.gridBoundsMax = gridMax;
    out.resolution = res;
    out.cellSize = cellSize;
    out.paddingVoxels = pad;
    out.minValue = (minV == std::numeric_limits<float>::max()) ? 0.0f : minV;
    out.maxValue = (maxV == std::numeric_limits<float>::lowest()) ? 0.0f : maxV;
    out.buildTimeMs = ms;

    return out;
}

} // namespace vkgltf
