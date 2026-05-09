#include "Simulation/FluidSimulation.h"

#include "Core/Pipeline.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
#include <vector>

namespace vkgltf {

static size_t fluidSolverIndex(FluidSolverType type) {
    const int v = static_cast<int>(type);
    if (v < 0) return 0u;
    if (v > 5) return 0u;
    return static_cast<size_t>(v);
}

constexpr float PI = 3.14159265358979323846f;
constexpr float GRID_CELL_SIZE = 0.032f;
constexpr float GRID_BOUNDARY_MIN = -0.1f;
constexpr float PBF_SPACE_SIZE = 2.4f;

bool nearlyEqualVec3(const glm::vec3& a, const glm::vec3& b, float eps) {
    const glm::vec3 d = glm::abs(a - b);
    return d.x <= eps && d.y <= eps && d.z <= eps;
}

uint64_t hashFloatBits(uint64_t h, float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    h ^= static_cast<uint64_t>(bits);
    h *= 1099511628211ull;
    return h;
}

uint64_t hashMat4(uint64_t h, const glm::mat4& m) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            h = hashFloatBits(h, m[c][r]);
        }
    }
    return h;
}

struct PBFParticleGpu {
    alignas(16) glm::vec4 Location;
    alignas(16) glm::vec4 Velocity;
    alignas(16) glm::vec4 DeltaLocation;
    alignas(16) glm::vec4 TmpVelocity;
};

struct PBFSolverUBO {
    float dt;
    float accumulated_t;
    float restDensity;
    float sphRadius;

    float coffPoly6;
    float coffSpiky;
    float coffGradSpiky;

    float scorrK;
    float scorrN;
    float scorrQ;

    uint32_t maxNgbrs;
    float spaceSize;
    uint32_t gridCount;
    uint32_t numFluidParticles;
    uint32_t numParticles;
    uint32_t maxParticles;

    alignas(16) glm::vec3 gravity;
    float pad0;

    alignas(16) glm::vec4 emitterParams;

    alignas(16) glm::uvec4 emitterSpawn;

    alignas(16) glm::vec4 emitterPos;
    alignas(16) glm::vec4 emitterDir;

    alignas(16) glm::uvec4 foamSpawn;
    alignas(16) glm::vec4 foamParams0;
    alignas(16) glm::vec4 foamParams1;

    uint32_t enableSurfaceTension;
    float surfaceTensionCoefficient;
    float surfaceTensionThreshold;
    float padSurfaceTension0;

    uint32_t enableAnisotropicKernel;
    float anisotropicBaseRadiusScale;
    float anisotropicMaxRatio;
    float anisotropicMinScale;

    float anisotropicMaxScale;
    float anisotropicNeighborThreshold;
    float padAnisotropic0;
    float padAnisotropic1;

    uint32_t numSdfColliders;
    uint32_t padSdf0;
    uint32_t padSdf1;
    uint32_t padSdf2;

    alignas(16) glm::uvec4 sdfCouplingFlags;
    alignas(16) glm::vec4 sdfCouplingParams;

    alignas(16) glm::uvec4 triangleColliderFlags;
    alignas(16) glm::vec4 triangleColliderParams;

    alignas(16) glm::uvec4 triangleCouplingFlags;
    alignas(16) glm::vec4 triangleCouplingParams;
};

struct alignas(16) SdfCouplingAccumCpu {
    int32_t linX;
    int32_t linY;
    int32_t linZ;
    int32_t pad0;
    int32_t angX;
    int32_t angY;
    int32_t angZ;
    int32_t pad1;
    int32_t count;
    int32_t pad2;
    int32_t pad3;
    int32_t pad4;
};

struct alignas(16) TriangleCouplingAccumCpu {
    int32_t linX;
    int32_t linY;
    int32_t linZ;
    int32_t pad0;
    int32_t angX;
    int32_t angY;
    int32_t angZ;
    int32_t pad1;
    int32_t count;
    int32_t pad2;
    int32_t pad3;
    int32_t pad4;
};

struct WCSPHParamsUBO {
    alignas(16) glm::vec4 wcsphParams;
};

struct FlipSolverUBO {
    float dt;
    float particleRadius;
    uint32_t numParticles;
    uint32_t pad0;
    alignas(16) glm::vec3 gravity;
    float pad1;
};

struct alignas(16) FlipGridUBO {
    alignas(16) glm::vec4 gridMin;
    alignas(16) glm::vec4 cellSize;
    alignas(16) glm::uvec4 resolution;
};

struct alignas(16) SdfColliderGpu {
    alignas(16) glm::mat4 worldToLocal;
    alignas(16) glm::mat4 localToWorld;
    alignas(16) glm::vec4 worldMin;
    alignas(16) glm::vec4 worldMax;
    alignas(16) glm::vec4 gridMin;
    alignas(16) glm::vec4 cellSize;
    alignas(16) glm::uvec4 resolution;
    alignas(16) glm::uvec4 misc;
};

struct alignas(16) TriangleColliderGpu {
    alignas(16) glm::vec4 worldMin;
    alignas(16) glm::vec4 worldMax;
    alignas(16) glm::uvec4 misc;
};

struct alignas(16) TriangleGpu {
    alignas(16) glm::vec4 a;
    alignas(16) glm::vec4 b;
    alignas(16) glm::vec4 c;
};

struct PBFBoxInfoUBO {
    alignas(8) glm::vec2 boxClampX;
    alignas(8) glm::vec2 boxClampY;
    alignas(8) glm::vec2 boxClampZ;

    alignas(8) glm::vec2 clampX_still;
    alignas(8) glm::vec2 clampY_still;
    alignas(8) glm::vec2 clampZ_still;

    alignas(16) glm::vec4 innerBoundsCenterRadius;
    alignas(16) glm::uvec4 innerBoundsParams;
};

struct FluidGpuBuffers {
    std::unique_ptr<Buffer> positions;
    std::unique_ptr<Buffer> velocities;
};

class PBFFluidSolver final : public IFluidSolver {
public:
    const char* name() const override { return "PBF"; }

    uint32_t injectParticles(const glm::vec4* positions, uint32_t count, const glm::vec3& initialVelocity) override {
        if (!m_initialized || !m_context) return 0u;
        if (!positions || count == 0u) return 0u;
        if (!m_particleBuffers[0] || !m_particleBuffers[1]) return 0u;

        const float pr = std::max(1e-6f, m_params.particleRadius);
        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 minPos = bmin + glm::vec3(pr);
        const glm::vec3 maxPos = bmax - glm::vec3(pr);

        const uint32_t maxActiveParticles = static_cast<uint32_t>(
            std::clamp(m_params.maxParticles, 1, m_maxParticles)
        );
        const uint32_t maxFluidAllowed = (maxActiveParticles > m_numGhostParticles)
                                           ? (maxActiveParticles - m_numGhostParticles)
                                           : 1u;
        if (m_numFluidParticles >= maxFluidAllowed) return 0u;

        const uint32_t available = maxFluidAllowed - static_cast<uint32_t>(m_numFluidParticles);
        const uint32_t injectCount = std::min(count, available);
        if (injectCount == 0u) return 0u;

        const uint32_t baseIndex = static_cast<uint32_t>(m_numFluidParticles);

        std::vector<PBFParticleGpu> gpu;
        gpu.resize(static_cast<size_t>(injectCount));
        for (uint32_t i = 0; i < injectCount; i++) {
            const glm::vec3 p = glm::clamp(glm::vec3(positions[i]), minPos, maxPos);
            gpu[i].Location = glm::vec4(p, 0.0f);
            gpu[i].Velocity = glm::vec4(initialVelocity, 0.0f);
            gpu[i].DeltaLocation = glm::vec4(0.0f);
            gpu[i].TmpVelocity = glm::vec4(0.0f);
        }

        const VkDeviceSize bytes = static_cast<VkDeviceSize>(injectCount) * sizeof(PBFParticleGpu);
        const VkDeviceSize dstOffset = static_cast<VkDeviceSize>(baseIndex) * sizeof(PBFParticleGpu);

        m_context->waitIdle();

        auto staging = Buffer::createStagingBuffer(*m_context, bytes, gpu.data());

        VkCommandBuffer commandBuffer = m_context->beginSingleTimeCommands();

        VkBufferMemoryBarrier preCopy[2]{};
        for (int bi = 0; bi < 2; ++bi) {
            preCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            preCopy[bi].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            preCopy[bi].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            preCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            preCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            preCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
            preCopy[bi].offset = 0;
            preCopy[bi].size = VK_WHOLE_SIZE;
        }
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            nullptr,
            2,
            preCopy,
            0,
            nullptr
        );

        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = dstOffset;
        region.size = bytes;
        vkCmdCopyBuffer(commandBuffer, staging->getBuffer(), m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer(), 1, &region);
        vkCmdCopyBuffer(commandBuffer, staging->getBuffer(), m_particleBuffers[static_cast<size_t>(1 - m_readIdx)]->getBuffer(), 1, &region);

        VkBufferMemoryBarrier postCopy[2]{};
        for (int bi = 0; bi < 2; ++bi) {
            postCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            postCopy[bi].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            postCopy[bi].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            postCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
            postCopy[bi].offset = 0;
            postCopy[bi].size = VK_WHOLE_SIZE;
        }
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            nullptr,
            2,
            postCopy,
            0,
            nullptr
        );

        m_context->endSingleTimeCommands(commandBuffer);

        m_numFluidParticles += injectCount;
        m_numParticles = m_numFluidParticles + m_numGhostParticles;
        return injectCount;
    }

    void updateBoxUbo() {
        if (!m_boxUboBuffer) return;
        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);

        glm::vec3 innerCenter = glm::clamp(m_params.innerBoundsCenter, bmin, bmax);
        uint32_t innerType = static_cast<uint32_t>(std::clamp(m_params.innerBoundsType, 0, 2));
        uint32_t innerAxis = static_cast<uint32_t>(std::clamp(m_params.innerCylinderAxis, 0, 2));

        float innerRadius = std::max(0.0f, m_params.innerBoundsRadius);
        if (innerType == 0u) {
            innerRadius = 0.0f;
        }

        PBFBoxInfoUBO box{};
        box.boxClampX = glm::vec2(bmin.x, bmax.x);
        box.boxClampY = glm::vec2(bmin.y, bmax.y);
        box.boxClampZ = glm::vec2(bmin.z, bmax.z);
        box.clampX_still = box.boxClampX;
        box.clampY_still = box.boxClampY;
        box.clampZ_still = box.boxClampZ;

        if (innerType == 0u) {
            box.innerBoundsCenterRadius = glm::vec4(0.0f);
            box.innerBoundsParams = glm::uvec4(0u);
        } else {
            box.innerBoundsCenterRadius = glm::vec4(innerCenter, innerRadius);
            box.innerBoundsParams = glm::uvec4(innerType, innerAxis, 0u, 0u);
        }
        m_boxUboBuffer->copyTo(&box, sizeof(box));
    }

    void setSdfColliders(const std::vector<SdfColliderInput>& colliders) override {
        if (!m_context) return;

        std::vector<const SdfVolume*> volumes;
        volumes.reserve(colliders.size());

        std::vector<uint32_t> offsets;
        offsets.reserve(colliders.size());

        uint32_t totalFloats = 0u;
        uint64_t valuesSignature = 1469598103934665603ull;
        for (const auto& c : colliders) {
            if (!c.volume) continue;
            if (c.volume->values.empty()) continue;
            volumes.push_back(c.volume);
            offsets.push_back(totalFloats);
            const uint32_t add = static_cast<uint32_t>(std::min<size_t>(c.volume->values.size(), static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
            totalFloats += add;

            const SdfVolume& v = *c.volume;
            valuesSignature ^= reinterpret_cast<uintptr_t>(c.volume);
            valuesSignature *= 1099511628211ull;
            valuesSignature ^= v.revision;
            valuesSignature *= 1099511628211ull;
            valuesSignature ^= static_cast<uint64_t>(v.values.size());
            valuesSignature *= 1099511628211ull;
            valuesSignature ^= v.signedDistance ? 1ull : 0ull;
            valuesSignature *= 1099511628211ull;
        }

        const bool needValuesRebuild = (volumes != m_sdfBoundVolumes) || (totalFloats != m_sdfValuesFloatCount) || (valuesSignature != m_sdfValuesSignature);
        uint64_t colliderSignature = 1469598103934665603ull;
        colliderSignature ^= static_cast<uint64_t>(volumes.size());
        colliderSignature *= 1099511628211ull;
        colliderSignature ^= static_cast<uint64_t>(totalFloats);
        colliderSignature *= 1099511628211ull;
        for (const auto& c : colliders) {
            if (!c.volume) continue;
            if (c.volume->values.empty()) continue;
            colliderSignature ^= reinterpret_cast<uintptr_t>(c.volume);
            colliderSignature *= 1099511628211ull;
            colliderSignature = hashMat4(colliderSignature, c.worldToLocal);
            colliderSignature = hashMat4(colliderSignature, c.localToWorld);
        }

        if (!needValuesRebuild && m_sdfColliderSignature == colliderSignature && m_sdfColliderBuffer && m_sdfValuesBuffer && m_sdfCouplingBuffer) {
            m_numSdfColliders = static_cast<uint32_t>(volumes.size());
            return;
        }

        if (!m_sdfColliderBuffer || !m_sdfValuesBuffer) {
            m_context->waitIdle();
            m_sdfColliderBuffer = std::make_unique<Buffer>(
                *m_context,
                std::max<VkDeviceSize>(sizeof(SdfColliderGpu), sizeof(SdfColliderGpu) * std::max<size_t>(1, volumes.size())),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_sdfColliderBuffer->map();

            m_sdfValuesBuffer = std::make_unique<Buffer>(
                *m_context,
                std::max<VkDeviceSize>(sizeof(float), sizeof(float) * std::max<uint32_t>(1u, totalFloats)),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_sdfValuesBuffer->map();

            updateDescriptorSets();
        }

        if (needValuesRebuild) {
            const VkDeviceSize neededBytes = std::max<VkDeviceSize>(sizeof(float), static_cast<VkDeviceSize>(totalFloats) * sizeof(float));
            if (!m_sdfValuesBuffer || m_sdfValuesBuffer->getSize() < neededBytes) {
                m_context->waitIdle();
                m_sdfValuesBuffer = std::make_unique<Buffer>(
                    *m_context,
                    neededBytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                );
                m_sdfValuesBuffer->map();
                updateDescriptorSets();
            }

            float* dst = reinterpret_cast<float*>(m_sdfValuesBuffer->getMappedMemory());
            if (dst && totalFloats > 0u) {
                uint32_t base = 0u;
                for (const SdfVolume* v : volumes) {
                    const uint32_t count = static_cast<uint32_t>(v->values.size());
                    memcpy(dst + base, v->values.data(), static_cast<size_t>(count) * sizeof(float));
                    base += count;
                }
                m_sdfValuesBuffer->flush(static_cast<VkDeviceSize>(totalFloats) * sizeof(float));
            }

            m_sdfBoundVolumes = volumes;
            m_sdfValuesFloatCount = totalFloats;
            m_sdfValuesSignature = valuesSignature;
        }

        const VkDeviceSize neededColliderBytes = std::max<VkDeviceSize>(sizeof(SdfColliderGpu), static_cast<VkDeviceSize>(volumes.size()) * sizeof(SdfColliderGpu));
        if (!m_sdfColliderBuffer || m_sdfColliderBuffer->getSize() < neededColliderBytes) {
            m_context->waitIdle();
            m_sdfColliderBuffer = std::make_unique<Buffer>(
                *m_context,
                neededColliderBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_sdfColliderBuffer->map();
            updateDescriptorSets();
        }

        m_numSdfColliders = static_cast<uint32_t>(volumes.size());
        if (m_numSdfColliders == 0u) {
            return;
        }

        SdfColliderGpu* gpu = reinterpret_cast<SdfColliderGpu*>(m_sdfColliderBuffer->getMappedMemory());
        if (!gpu) return;

        uint32_t activeIndex = 0u;
        for (size_t i = 0; i < colliders.size(); ++i) {
            const auto& in = colliders[i];
            if (!in.volume) continue;
            if (in.volume->values.empty()) continue;

            const SdfVolume& v = *in.volume;

            const glm::vec3 localMin = v.gridBoundsMin;
            const glm::vec3 localMax = v.gridBoundsMax;
            const glm::vec3 corners[8] = {
                {localMin.x, localMin.y, localMin.z},
                {localMax.x, localMin.y, localMin.z},
                {localMin.x, localMax.y, localMin.z},
                {localMax.x, localMax.y, localMin.z},
                {localMin.x, localMin.y, localMax.z},
                {localMax.x, localMin.y, localMax.z},
                {localMin.x, localMax.y, localMax.z},
                {localMax.x, localMax.y, localMax.z},
            };

            glm::vec3 wmin(std::numeric_limits<float>::max());
            glm::vec3 wmax(std::numeric_limits<float>::lowest());
            for (const glm::vec3& c : corners) {
                const glm::vec4 p = in.localToWorld * glm::vec4(c, 1.0f);
                wmin = glm::min(wmin, glm::vec3(p));
                wmax = glm::max(wmax, glm::vec3(p));
            }

            SdfColliderGpu out{};
            out.worldToLocal = in.worldToLocal;
            out.localToWorld = in.localToWorld;
            out.worldMin = glm::vec4(wmin, 1.0f);
            out.worldMax = glm::vec4(wmax, 1.0f);
            out.gridMin = glm::vec4(v.gridBoundsMin, 1.0f);
            out.cellSize = glm::vec4(v.cellSize, 1.0f);
            out.resolution = glm::uvec4(
                static_cast<uint32_t>(std::max(1, v.resolution.x)),
                static_cast<uint32_t>(std::max(1, v.resolution.y)),
                static_cast<uint32_t>(std::max(1, v.resolution.z)),
                0u
            );

            const uint32_t base = offsets[activeIndex];
            out.misc = glm::uvec4(base, v.signedDistance ? 1u : 0u, 0u, 0u);

            gpu[activeIndex] = out;
            activeIndex++;
        }

        m_sdfColliderBuffer->flush(static_cast<VkDeviceSize>(activeIndex) * sizeof(SdfColliderGpu));
        m_numSdfColliders = activeIndex;
        m_sdfColliderSignature = colliderSignature;

        {
            const uint32_t desired = std::max(1u, m_numSdfColliders);
            const VkDeviceSize neededBytes = static_cast<VkDeviceSize>(desired) * sizeof(SdfCouplingAccumCpu);
            if (!m_sdfCouplingBuffer || m_sdfCouplingBuffer->getSize() < neededBytes) {
                m_context->waitIdle();
                m_sdfCouplingBuffer = std::make_unique<Buffer>(
                    *m_context,
                    neededBytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                );
                m_sdfCouplingBuffer->map();
                updateDescriptorSets();
            }

            if (m_sdfCouplingBuffer && m_sdfCouplingBuffer->getMappedMemory()) {
                memset(m_sdfCouplingBuffer->getMappedMemory(), 0, static_cast<size_t>(neededBytes));
                m_sdfCouplingBuffer->flush(neededBytes);
            }
        }
    }

    void setTriangleColliders(const std::vector<TriangleColliderInput>& colliders) override {
        if (!m_context) return;

        uint64_t totalTris = 0u;
        for (const auto& c : colliders) {
            if (!c.triangles || c.triangleCount == 0u) continue;
            totalTris += static_cast<uint64_t>(c.triangleCount);
        }

        const VkDeviceSize triBytes = std::max<VkDeviceSize>(sizeof(TriangleGpu), static_cast<VkDeviceSize>(totalTris) * sizeof(TriangleGpu));
        if (!m_triangleBuffer || m_triangleBuffer->getSize() < triBytes) {
            m_context->waitIdle();
            m_triangleBuffer = std::make_unique<Buffer>(
                *m_context,
                triBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_triangleBuffer->map();
            updateDescriptorSets();
        }

        const VkDeviceSize colliderBytes = std::max<VkDeviceSize>(sizeof(TriangleColliderGpu), static_cast<VkDeviceSize>(colliders.size()) * sizeof(TriangleColliderGpu));
        if (!m_triangleColliderBuffer || m_triangleColliderBuffer->getSize() < colliderBytes) {
            m_context->waitIdle();
            m_triangleColliderBuffer = std::make_unique<Buffer>(
                *m_context,
                colliderBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_triangleColliderBuffer->map();
            updateDescriptorSets();
        }

        TriangleGpu* triGpu = reinterpret_cast<TriangleGpu*>(m_triangleBuffer->getMappedMemory());
        TriangleColliderGpu* colGpu = reinterpret_cast<TriangleColliderGpu*>(m_triangleColliderBuffer->getMappedMemory());
        if (!triGpu || !colGpu) return;

        uint32_t activeCol = 0u;
        uint32_t triBase = 0u;
        for (const auto& in : colliders) {
            if (!in.triangles || in.triangleCount == 0u) continue;

            glm::vec3 wmin(std::numeric_limits<float>::max());
            glm::vec3 wmax(std::numeric_limits<float>::lowest());

            for (uint32_t i = 0u; i < in.triangleCount; ++i) {
                const VoxelTriangle& t = in.triangles[i];
                const glm::vec3 aW = glm::vec3(in.localToWorld * glm::vec4(t.a, 1.0f));
                const glm::vec3 bW = glm::vec3(in.localToWorld * glm::vec4(t.b, 1.0f));
                const glm::vec3 cW = glm::vec3(in.localToWorld * glm::vec4(t.c, 1.0f));

                wmin = glm::min(wmin, glm::min(aW, glm::min(bW, cW)));
                wmax = glm::max(wmax, glm::max(aW, glm::max(bW, cW)));

                TriangleGpu out{};
                out.a = glm::vec4(aW, 1.0f);
                out.b = glm::vec4(bW, 1.0f);
                out.c = glm::vec4(cW, 1.0f);
                triGpu[triBase + i] = out;
            }

            TriangleColliderGpu c{};
            c.worldMin = glm::vec4(wmin, 1.0f);
            c.worldMax = glm::vec4(wmax, 1.0f);
            c.misc = glm::uvec4(triBase, in.triangleCount, 0u, 0u);
            colGpu[activeCol] = c;

            triBase += in.triangleCount;
            activeCol++;
        }

        m_numTriangleColliders = activeCol;

        const VkDeviceSize neededCouplingBytes = static_cast<VkDeviceSize>(std::max(1u, m_numTriangleColliders)) * sizeof(TriangleCouplingAccumCpu);
        if (!m_triangleCouplingBuffer || m_triangleCouplingBuffer->getSize() < neededCouplingBytes) {
            m_context->waitIdle();
            m_triangleCouplingBuffer = std::make_unique<Buffer>(
                *m_context,
                neededCouplingBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_triangleCouplingBuffer->map();
            updateDescriptorSets();
        }
        if (m_triangleCouplingBuffer && m_triangleCouplingBuffer->getMappedMemory()) {
            memset(m_triangleCouplingBuffer->getMappedMemory(), 0, static_cast<size_t>(neededCouplingBytes));
            m_triangleCouplingBuffer->flush(neededCouplingBytes);
        }

        if (triBase > 0u) {
            m_triangleBuffer->flush(static_cast<VkDeviceSize>(triBase) * sizeof(TriangleGpu));
        }
        if (activeCol > 0u) {
            m_triangleColliderBuffer->flush(static_cast<VkDeviceSize>(activeCol) * sizeof(TriangleColliderGpu));
        }
    }

    uint32_t consumeSdfCouplingImpulses(std::vector<glm::vec3>& outLinear, std::vector<glm::vec3>& outAngular) override {
        if (!m_context) return 0u;
        if (!m_sdfCouplingBuffer) return 0u;
        if (!m_sdfCouplingBuffer->getMappedMemory()) return 0u;

        const uint32_t n = m_numSdfColliders;
        if (n == 0u) return 0u;

        const VkDeviceSize bytes = static_cast<VkDeviceSize>(std::max(1u, n)) * sizeof(SdfCouplingAccumCpu);
        m_sdfCouplingBuffer->invalidate(bytes);

        const auto* src = reinterpret_cast<const SdfCouplingAccumCpu*>(m_sdfCouplingBuffer->getMappedMemory());
        if (!src) return 0u;

        outLinear.assign(n, glm::vec3(0.0f));
        outAngular.assign(n, glm::vec3(0.0f));

        // Normalise by sqrt(contactCount) so a wide support face does not
        // explode the accumulated dv. The sqrt cap at 64 matches the
        // triangle-coupling path and keeps very dense contact clusters
        // from blowing past maxSolidDv in a single frame.
        constexpr float invScale = 1.0f / 1000.0f;
        for (uint32_t i = 0; i < n; i++) {
            const int32_t c = std::max(1, src[i].count);
            const float denom = std::sqrt(static_cast<float>(std::min(64, c)));
            const float invCount = (denom > 1e-6f) ? (1.0f / denom) : 1.0f;
            outLinear[i] = glm::vec3(src[i].linX, src[i].linY, src[i].linZ) * (invScale * invCount);
            outAngular[i] = glm::vec3(src[i].angX, src[i].angY, src[i].angZ) * (invScale * invCount);
        }

        memset(m_sdfCouplingBuffer->getMappedMemory(), 0, static_cast<size_t>(bytes));
        m_sdfCouplingBuffer->flush(bytes);
        return n;
    }

    uint32_t consumeTriangleCouplingImpulses(std::vector<glm::vec3>& outLinear, std::vector<glm::vec3>& outAngular) override {
        if (!m_context) return 0u;
        if (!m_triangleCouplingBuffer) return 0u;
        if (!m_triangleCouplingBuffer->getMappedMemory()) return 0u;

        const uint32_t n = m_numTriangleColliders;
        if (n == 0u) return 0u;

        const VkDeviceSize bytes = static_cast<VkDeviceSize>(std::max(1u, n)) * sizeof(TriangleCouplingAccumCpu);
        m_triangleCouplingBuffer->invalidate(bytes);

        const auto* src = reinterpret_cast<const TriangleCouplingAccumCpu*>(m_triangleCouplingBuffer->getMappedMemory());
        if (!src) return 0u;

        outLinear.assign(n, glm::vec3(0.0f));
        outAngular.assign(n, glm::vec3(0.0f));

        constexpr float invScale = 1.0f / 1000.0f;
        for (uint32_t i = 0; i < n; i++) {
            const int32_t c = std::max(1, src[i].count);
            const float denom = std::sqrt(static_cast<float>(std::min(64, c)));
            const float invCount = (denom > 1e-6f) ? (1.0f / denom) : 1.0f;
            outLinear[i] = glm::vec3(src[i].linX, src[i].linY, src[i].linZ) * (invScale * invCount);
            outAngular[i] = glm::vec3(src[i].angX, src[i].angY, src[i].angZ) * (invScale * invCount);
        }

        memset(m_triangleCouplingBuffer->getMappedMemory(), 0, static_cast<size_t>(bytes));
        m_triangleCouplingBuffer->flush(bytes);
        return n;
    }

    void init(VulkanContext& context) override {
        if (m_initialized) return;

        m_context = &context;

        VkDescriptorPoolSize poolSizes[2]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSizes[0].descriptorCount = 8;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[1].descriptorCount = 104;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = 4;
        VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

        std::array<VkDescriptorSetLayoutBinding, 20> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        for (uint32_t i = 4; i < static_cast<uint32_t>(bindings.size()); i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(context.getDevice(), &layoutInfo, nullptr, &m_descriptorSetLayout));

        VkPushConstantRange pushConstantRange{};
        pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushConstantRange.offset = 0;
        pushConstantRange.size = sizeof(int32_t);

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &m_descriptorSetLayout;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
        VK_CHECK(vkCreatePipelineLayout(context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = m_descriptorPool;
        allocInfo.descriptorSetCount = static_cast<uint32_t>(m_descriptorSets.size());
        std::array<VkDescriptorSetLayout, 2> layouts{m_descriptorSetLayout, m_descriptorSetLayout};
        allocInfo.pSetLayouts = layouts.data();
        VK_CHECK(vkAllocateDescriptorSets(context.getDevice(), &allocInfo, m_descriptorSets.data()));

        m_solverUboBuffer = Buffer::createUniformBuffer(context, sizeof(PBFSolverUBO));
        m_solverUboBuffer->map();
        m_boxUboBuffer = Buffer::createUniformBuffer(context, sizeof(PBFBoxInfoUBO));
        m_boxUboBuffer->map();

        m_maxParticles = std::max(1, m_params.maxParticles);

        {
            const float pr = std::max(1e-6f, m_params.particleRadius);
            const float diam = 2.0f * pr;
            std::vector<PBFParticleGpu> initParticles;
            initParticles.resize(static_cast<size_t>(m_maxParticles));

            for (auto& p : initParticles) {
                p.Location = glm::vec4(0.0f, -1e9f, 0.0f, 0.0f);
                p.Velocity = glm::vec4(0.0f);
                p.DeltaLocation = glm::vec4(0.0f);
                p.TmpVelocity = glm::vec4(0.0f);
            }

            const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
            const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
            const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(1e-6f));
            const glm::vec3 margin = glm::max(glm::vec3(3.0f * diam), 0.08f * extent);
            const glm::vec3 start = bmin + margin;
            const glm::vec3 end = glm::max(bmax - margin, start + glm::vec3(diam));

            uint32_t count = 0;
            for (float y = start.y; y <= end.y && count < static_cast<uint32_t>(m_maxParticles); y += diam) {
                for (float z = start.z; z <= end.z && count < static_cast<uint32_t>(m_maxParticles); z += diam) {
                    for (float x = start.x; x <= end.x && count < static_cast<uint32_t>(m_maxParticles); x += diam) {
                        if (m_params.pbfInitialSpawnEnabled && !m_params.pbfInitialSlowFill) {
                            initParticles[count].Location = glm::vec4(x, y, z, 0.0f);
                            initParticles[count].Velocity = glm::vec4(0.0f);
                            initParticles[count].DeltaLocation = glm::vec4(0.0f);
                            initParticles[count].TmpVelocity = glm::vec4(0.0f);
                        }
                        count++;
                    }
                }
            }

            const uint32_t cap = static_cast<uint32_t>(std::max(1, m_maxParticles));
            const uint32_t reserve = std::max(1u, cap / 2u);
            m_initialTargetFluidParticles = m_params.pbfInitialSpawnEnabled ? std::max(1u, std::min(count, reserve)) : 0u;
            m_numFluidParticles = (m_params.pbfInitialSpawnEnabled && !m_params.pbfInitialSlowFill) ? m_initialTargetFluidParticles : 0u;
            m_initialFillCarry = 0.0f;
            m_numGhostParticles = 0u;
            m_numParticles = m_numFluidParticles;

            const VkDeviceSize particleBytes = sizeof(PBFParticleGpu) * static_cast<VkDeviceSize>(m_maxParticles);
            m_particleBuffers[0] = Buffer::createVertexBuffer(context, particleBytes, initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            m_particleBuffers[1] = Buffer::createVertexBuffer(context, particleBytes, initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }

        {
            m_foamMaxParticles = 16384u;

            struct FoamParticleGpu {
                alignas(16) glm::vec4 Location;
                alignas(16) glm::vec4 Velocity;
            };

            std::vector<FoamParticleGpu> initFoam;
            initFoam.resize(static_cast<size_t>(m_foamMaxParticles));
            for (auto& p : initFoam) {
                p.Location = glm::vec4(0.0f, -1e9f, 0.0f, 0.0f);
                p.Velocity = glm::vec4(0.0f);
            }

            const VkDeviceSize foamBytes = sizeof(FoamParticleGpu) * static_cast<VkDeviceSize>(m_foamMaxParticles);
            m_foamBuffers[0] = Buffer::createVertexBuffer(context, foamBytes, initFoam.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            m_foamBuffers[1] = Buffer::createVertexBuffer(context, foamBytes, initFoam.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

            struct FoamArgsGpu {
                uint32_t vertexCount;
                uint32_t instanceCount;
                uint32_t firstVertex;
                uint32_t firstInstance;
                uint32_t aliveCount;
                uint32_t maxCount;
            };

            FoamArgsGpu args{};
            args.vertexCount = 0u;
            args.instanceCount = 1u;
            args.firstVertex = 0u;
            args.firstInstance = 0u;
            args.aliveCount = 0u;
            args.maxCount = m_foamMaxParticles;
            m_foamArgs = Buffer::createStorageBuffer(context, sizeof(FoamArgsGpu), &args);
        }

        {
            const float spaceSize = PBF_SPACE_SIZE;
            m_spaceSize = spaceSize;
            const uint32_t gridCount1D = static_cast<uint32_t>(static_cast<int>(spaceSize / GRID_CELL_SIZE) + 8);
            m_gridCount = gridCount1D * gridCount1D * gridCount1D;

            const VkDeviceSize cellBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(m_gridCount);
            const VkDeviceSize particleUIntBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(m_maxParticles);

            m_cellOffset = Buffer::createStorageBuffer(context, cellBytes);
            m_neighborCount = Buffer::createStorageBuffer(context, cellBytes);
            m_neighborCpyCount = Buffer::createStorageBuffer(context, cellBytes);

            m_cellInfo = Buffer::createStorageBuffer(context, particleUIntBytes);
            m_particleInCell = Buffer::createStorageBuffer(context, particleUIntBytes);
            m_sortedParticleIndices = Buffer::createStorageBuffer(context, particleUIntBytes);
        }

        {
            const VkDeviceSize aniBytes = static_cast<VkDeviceSize>(m_maxParticles) * sizeof(glm::vec4) * 3u;
            VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            m_anisotropyBuffers[0] = std::make_unique<Buffer>(context, aniBytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            m_anisotropyBuffers[1] = std::make_unique<Buffer>(context, aniBytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }

        {
            updateBoxUbo();
        }

        {
            m_sdfColliderBuffer = std::make_unique<Buffer>(
                context,
                sizeof(SdfColliderGpu),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_sdfColliderBuffer->map();

            m_sdfValuesBuffer = std::make_unique<Buffer>(
                context,
                sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_sdfValuesBuffer->map();

            m_sdfCouplingBuffer = std::make_unique<Buffer>(
                context,
                sizeof(SdfCouplingAccumCpu),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_sdfCouplingBuffer->map();
            if (m_sdfCouplingBuffer->getMappedMemory()) {
                memset(m_sdfCouplingBuffer->getMappedMemory(), 0, sizeof(SdfCouplingAccumCpu));
                m_sdfCouplingBuffer->flush(sizeof(SdfCouplingAccumCpu));
            }
        }

        {
            m_triangleColliderBuffer = std::make_unique<Buffer>(
                context,
                sizeof(TriangleColliderGpu),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_triangleColliderBuffer->map();

            m_triangleBuffer = std::make_unique<Buffer>(
                context,
                sizeof(TriangleGpu),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_triangleBuffer->map();
        }

        {
            m_triangleCouplingBuffer = std::make_unique<Buffer>(
                context,
                sizeof(TriangleCouplingAccumCpu),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_triangleCouplingBuffer->map();
            if (m_triangleCouplingBuffer->getMappedMemory()) {
                memset(m_triangleCouplingBuffer->getMappedMemory(), 0, sizeof(TriangleCouplingAccumCpu));
                m_triangleCouplingBuffer->flush(sizeof(TriangleCouplingAccumCpu));
            }
        }

        updateDescriptorSets();

        m_pipelineEuler = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_euler.comp.spv", m_pipelineLayout);
        m_pipelineInject = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_inject.comp.spv", m_pipelineLayout);
        m_pipelineResetGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_resetgrid.comp.spv", m_pipelineLayout);
        m_pipelinePartition = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_partition.comp.spv", m_pipelineLayout);
        m_pipelineMergeSort1 = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesort1.comp.spv", m_pipelineLayout);
        m_pipelineMergeSort2 = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesort2.comp.spv", m_pipelineLayout);
        m_pipelineMergeSortAll = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesortall.comp.spv", m_pipelineLayout);
        m_pipelineIndexMapped = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_indexmapped.comp.spv", m_pipelineLayout);
        m_pipelineLambda = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_lambda.comp.spv", m_pipelineLayout);
        m_pipelineDeltaPosition = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_deltaposition.comp.spv", m_pipelineLayout);
        m_pipelinePositionUpdate = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_positionupd.comp.spv", m_pipelineLayout);
        m_pipelineVelocityUpdate = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_velocityupd.comp.spv", m_pipelineLayout);
        m_pipelineVelocityCache = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_velocitycache.comp.spv", m_pipelineLayout);
        m_pipelineViscosityCorr = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_viscositycorr.comp.spv", m_pipelineLayout);

        m_pipelineSurfaceTension = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_surfacetension.comp.spv", m_pipelineLayout);

        m_pipelineFoamUpdate = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_foam_update.comp.spv", m_pipelineLayout);

        m_pipelineAnisotropic = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_anisotropic.comp.spv", m_pipelineLayout);

        m_initialized = true;
    }

    ~PBFFluidSolver() override {
        if (!m_context) return;
        m_context->waitIdle();

        m_pipelineFoamUpdate.reset();
        m_pipelineViscosityCorr.reset();
        m_pipelineVelocityCache.reset();
        m_pipelineVelocityUpdate.reset();
        m_pipelinePositionUpdate.reset();
        m_pipelineDeltaPosition.reset();
        m_pipelineLambda.reset();
        m_pipelineIndexMapped.reset();
        m_pipelineMergeSortAll.reset();
        m_pipelineMergeSort2.reset();
        m_pipelineMergeSort1.reset();
        m_pipelinePartition.reset();
        m_pipelineResetGrid.reset();
        m_pipelineInject.reset();
        m_pipelineEuler.reset();

        m_pipelineSurfaceTension.reset();

        m_pipelineAnisotropic.reset();

        m_sortedParticleIndices.reset();
        m_cellInfo.reset();
        m_particleInCell.reset();
        m_neighborCpyCount.reset();
        m_neighborCount.reset();
        m_cellOffset.reset();
        m_particleBuffers = {};
        m_anisotropyBuffers = {};

        m_foamArgs.reset();
        m_foamBuffers = {};
        m_boxUboBuffer.reset();
        m_solverUboBuffer.reset();
        m_ghostUploadBuffer.reset();
        m_emitterUploadBuffer.reset();
        m_retiredUploadBuffers.clear();

        m_sdfValuesBuffer.reset();
        m_sdfColliderBuffer.reset();
        m_sdfCouplingBuffer.reset();
        m_sdfBoundVolumes.clear();
        m_sdfValuesFloatCount = 0u;
        m_sdfValuesSignature = 0ull;
        m_numSdfColliders = 0u;
        m_sdfColliderSignature = 0ull;

        m_triangleBuffer.reset();
        m_triangleColliderBuffer.reset();
        m_triangleCouplingBuffer.reset();
        m_numTriangleColliders = 0u;

        VkDevice device = m_context->getDevice();
        if (m_pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
            m_pipelineLayout = VK_NULL_HANDLE;
        }
        if (m_descriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, m_descriptorSetLayout, nullptr);
            m_descriptorSetLayout = VK_NULL_HANDLE;
        }
        if (m_descriptorPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
            m_descriptorPool = VK_NULL_HANDLE;
        }
    }

    void reset() override {
        m_time = 0.0f;
    }

    void resetEmitter() override {
        m_emitterCarry = 0.0f;
        m_injectSeed = 1;
        m_emitterRingWrite = 0u;
        m_emitterRingActive = 0u;
    }

    void step(float dt) override {
        m_time += dt;
    }

    void record(VkCommandBuffer commandBuffer, float dt) override {
        if (!m_initialized || !m_context) return;

        dt = std::min(dt, 1.0f / 30.0f);

        updateBoxUbo();

        const uint32_t maxActiveParticles = static_cast<uint32_t>(
            std::clamp(m_params.maxParticles, 1, m_maxParticles)
        );

        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
        if (!m_hasPrevBounds) {
            m_prevBoundsMin = bmin;
            m_prevBoundsMax = bmax;
            m_hasPrevBounds = true;
        }
        const glm::vec3 dMin = glm::abs(bmin - m_prevBoundsMin);
        const glm::vec3 dMax = glm::abs(bmax - m_prevBoundsMax);
        const float boundsDelta = std::max(std::max(dMin.x, dMin.y), dMin.z) + std::max(std::max(dMax.x, dMax.y), dMax.z);
        if (boundsDelta > 1e-6f) {
            m_boundsBoostTime = 0.25f;
        } else {
            m_boundsBoostTime = std::max(0.0f, m_boundsBoostTime - std::max(0.0f, dt));
        }
        m_prevBoundsMin = bmin;
        m_prevBoundsMax = bmax;

        const glm::vec3 boundsSize = glm::max(bmax - bmin, glm::vec3(1e-6f));
        const float volume = std::max(1e-9f, boundsSize.x * boundsSize.y * boundsSize.z);
        if (m_referenceBoundsVolume <= 0.0f) {
            m_referenceBoundsVolume = volume;
        }
        m_referenceBoundsVolume = std::max(m_referenceBoundsVolume, volume);
        const float volumeRatio = std::clamp(m_referenceBoundsVolume / volume, 1.0f, 64.0f);
        const bool boundsBoostActive = (m_boundsBoostTime > 0.0f) && (volumeRatio > 1.0001f);

        const float pr = std::max(1e-6f, m_params.particleRadius);
        const float diam = 2.0f * pr;
        uint32_t desiredGhostLayers = m_params.enableGhostParticles ? static_cast<uint32_t>(std::clamp(m_params.ghostLayers, 1, 64)) : 0u;
        uint32_t maxGhostAllowed = (maxActiveParticles > 1u) ? (maxActiveParticles - 1u) : 0u;
        if (desiredGhostLayers == 0u || maxGhostAllowed == 0u) {
            m_numGhostParticles = 0u;
            m_cachedGhostParticles.clear();
            m_cachedGhostValid = false;
            m_cachedGhostLayers = 0u;
            m_cachedGhostMaxAllowed = 0u;
            m_cachedGhostParticleRadius = 0.0f;
        } else {
            const bool needsRebuild =
                !m_cachedGhostValid ||
                m_cachedGhostLayers != desiredGhostLayers ||
                maxGhostAllowed > m_cachedGhostMaxAllowed ||
                !nearlyEqualVec3(m_cachedGhostBoundsMin, bmin, 1e-6f) ||
                !nearlyEqualVec3(m_cachedGhostBoundsMax, bmax, 1e-6f) ||
                std::abs(m_cachedGhostParticleRadius - pr) > 1e-9f;

            if (needsRebuild) {
                rebuildGhostParticles(bmin, bmax, pr, desiredGhostLayers, maxGhostAllowed);
                m_cachedGhostValid = true;
                m_cachedGhostLayers = desiredGhostLayers;
                m_cachedGhostMaxAllowed = maxGhostAllowed;
                m_cachedGhostBoundsMin = bmin;
                m_cachedGhostBoundsMax = bmax;
                m_cachedGhostParticleRadius = pr;
            } else if (m_cachedGhostParticles.size() > static_cast<size_t>(maxGhostAllowed)) {
                m_cachedGhostParticles.resize(static_cast<size_t>(maxGhostAllowed));
                m_cachedGhostMaxAllowed = maxGhostAllowed;
            }

            m_numGhostParticles = static_cast<uint32_t>(m_cachedGhostParticles.size());
        }

        const uint32_t maxFluidParticles = (maxActiveParticles > m_numGhostParticles)
                                              ? (maxActiveParticles - m_numGhostParticles)
                                              : 1u;
        if (m_numFluidParticles > maxFluidParticles) {
            m_numFluidParticles = maxFluidParticles;
        }

        const uint32_t initialTarget = std::min(m_initialTargetFluidParticles, maxFluidParticles);
        const bool initialSlowFillActive = m_params.pbfInitialSpawnEnabled && m_params.pbfInitialSlowFill && (m_numFluidParticles < initialTarget);

        bool emitEnabled = false;
        bool fountainMode = false;
        float fountainConeDeg = 0.0f;
        float emitRate = 0.0f;
        float emitSpeed = 0.0f;
        float emitRadius = pr;
        glm::vec3 emitterPos{0.0f};
        glm::vec3 emitterDir{0.0f};
        glm::vec3 emitDirN{1.0f, 0.0f, 0.0f};
        glm::vec3 emitT{0.0f};
        glm::vec3 emitB{0.0f};

        uint32_t baseIndex = static_cast<uint32_t>(m_numFluidParticles);
        uint32_t spawnCount = 0;
        uint32_t spawnLayers = 0;
        uint32_t cpuWaterColumnMaxPerLayer = 1u;
        bool useCpuWaterColumnInject = false;
        std::vector<PBFParticleGpu> cpuInjectedParticles;
        uint32_t cpuCopyCount0 = 0u;
        uint32_t cpuCopyDstIndex0 = 0u;
        uint32_t cpuCopyCount1 = 0u;
        uint32_t cpuCopyDstIndex1 = 0u;
        uint32_t cpuCopySrcOffset1 = 0u;

        if (initialSlowFillActive) {
            fountainMode = true;
            fountainConeDeg = m_params.pbfInitialEmitterConeAngleDeg;

            emitEnabled = true;
            emitRate = m_params.pbfInitialFillRate;
            emitSpeed = m_params.pbfInitialEmitterSpeed;
            emitRadius = std::max(pr, m_params.pbfInitialEmitterRadius);
            emitterPos = m_params.pbfInitialEmitterCenter;
            emitterDir = glm::vec3(0.0f, 1.0f, 0.0f);

            const uint32_t available = initialTarget - m_numFluidParticles;
            if (available > 0u && emitRate > 0.0f && emitSpeed > 0.0f && emitRadius > 0.0f) {
                m_initialFillCarry += emitRate * std::max(0.0f, dt);
                const uint32_t desired = static_cast<uint32_t>(m_initialFillCarry);
                spawnCount = std::min(desired, available);
                spawnLayers = (spawnCount > 0u) ? 1u : 0u;
                m_initialFillCarry = std::max(0.0f, m_initialFillCarry - static_cast<float>(spawnCount));
                m_numFluidParticles += spawnCount;
            } else {
                m_initialFillCarry = 0.0f;
            }

            m_emitterCarry = 0.0f;
        } else {
            m_initialFillCarry = 0.0f;

            const bool waterColumn = m_params.emitterWaterColumn;
            const uint32_t emitterBaseCount = std::min(initialTarget, maxFluidParticles);
            const uint32_t emitterRingCapacity = (maxFluidParticles > emitterBaseCount)
                                                   ? (maxFluidParticles - emitterBaseCount)
                                                   : 0u;
            if (emitterRingCapacity > 0u) {
                m_emitterRingWrite %= emitterRingCapacity;
                m_emitterRingActive = std::min(m_emitterRingActive, emitterRingCapacity);
            } else {
                m_emitterRingWrite = 0u;
                m_emitterRingActive = 0u;
            }
            m_numFluidParticles = std::max(m_numFluidParticles, emitterBaseCount + m_emitterRingActive);
            emitEnabled = waterColumn;
            emitRate = m_params.emitterWaterRate;
            emitSpeed = m_params.emitterWaterSpeed;
            emitRadius = std::max(pr, m_params.emitterWaterRadius);
            emitterPos = glm::vec3(0.0f);
            emitterDir = glm::vec3(0.0f);

            if (waterColumn) {
                const int side = std::clamp(m_params.emitterWaterSide, 0, 1);
                emitterDir = (side == 0) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(-1.0f, 0.0f, 0.0f);

                float nozzleR = std::max(0.0f, emitRadius - pr);

                const float innerYMin = bmin.y + pr;
                const float innerYMax = bmax.y - pr;
                const float innerZMin = bmin.z + pr;
                const float innerZMax = bmax.z - pr;
                const float yClampMin = std::min(innerYMin, innerYMax);
                const float yClampMax = std::max(innerYMin, innerYMax);
                const float zClampMin = std::min(innerZMin, innerZMax);
                const float zClampMax = std::max(innerZMin, innerZMax);
                float y = std::clamp(m_params.emitterWaterCenterY, yClampMin, yClampMax);
                float z = std::clamp(m_params.emitterWaterCenterZ, zClampMin, zClampMax);

                const float maxNozzleY = std::max(0.0f, std::min(y - innerYMin, innerYMax - y));
                const float maxNozzleZ = std::max(0.0f, std::min(z - innerZMin, innerZMax - z));
                const float maxNozzle = std::min(maxNozzleY, maxNozzleZ);
                nozzleR = std::min(nozzleR, maxNozzle);
                emitRadius = nozzleR + pr;

                const float xBase = (side == 0) ? (bmin.x + pr) : (bmax.x - pr);
                const glm::vec3 emitterBasePos = glm::vec3(xBase, y, z);
                // The emitter origin must sit essentially AT the wall. The
                // shader already offsets each spawn layer by
                // (layer + 0.5) * PACKING * diam along emitterDir, so layer 0
                // lands ~0.5*PACKING*diam inside the wall which is enough to
                // stay clear of the wall clamp. A larger inset (the previous
                // 12*diam ~= 0.24m) pushed the nozzle deep into any existing
                // water, and the jet then punched through the fluid and
                // sprayed upward instead of traveling across the box.
                const float emitterInset = pr;
                emitterPos = emitterBasePos + emitterDir * emitterInset;

                emitDirN = emitterDir;
                const float emitDirLen = glm::length(emitDirN);
                if (emitDirLen > 1e-8f) {
                    emitDirN /= emitDirLen;
                } else {
                    emitDirN = glm::vec3(1.0f, 0.0f, 0.0f);
                }
                if (std::abs(emitDirN.y) < 0.99f) {
                    emitT = glm::normalize(glm::cross(emitDirN, glm::vec3(0.0f, 1.0f, 0.0f)));
                } else {
                    emitT = glm::normalize(glm::cross(emitDirN, glm::vec3(1.0f, 0.0f, 0.0f)));
                }
                emitB = glm::cross(emitDirN, emitT);
                emitterPos = emitterBasePos + emitDirN * emitterInset;
            }

            if (emitEnabled && emitRate > 0.0f && emitSpeed > 0.0f && emitRadius > 0.0f) {
                const uint32_t available = (emitterRingCapacity > m_emitterRingActive)
                                               ? (emitterRingCapacity - m_emitterRingActive)
                                               : 0u;
                if (available > 0u) {
                    const float nozzleR = std::max(0.0f, emitRadius - pr);

                    // Hex-packed disk capacity must match pbf_inject.comp's
                    // ringMax / diskCount computation. The shader fills
                    // positions center-outward, so keeping spawnCount <=
                    // diskCount * spawnLayers guarantees unique positions.
                    //
                    // PACKING = 1.05 makes the stretched-hex spawn layout
                    // have volume-per-particle ~= diam^3, matching the
                    // solver's restDensity = 1/diam^3. Must stay in sync
                    // with pbf_inject.comp's PACKING constant.
                    constexpr float PACKING = 1.05f;
                    const float inPlaneSpacing = std::max(1e-6f, diam * PACKING);
                    const float effectiveNozzleR = std::max(0.0f, nozzleR - 0.5f * inPlaneSpacing);
                    const uint32_t ringMax = static_cast<uint32_t>(std::max(0.0f, std::floor(effectiveNozzleR / inPlaneSpacing)));
                    uint32_t diskCapacity = 1u + 3u * ringMax * (ringMax + 1u);
                    diskCapacity = std::max(1u, diskCapacity);

                    // Axial layer count matches the distance a particle
                    // travels in one frame, so consecutive frames neither
                    // leave gaps nor overlap (which would trigger PBF
                    // density corrections that scatter the jet).
                    constexpr uint32_t MAX_LAYERS = 32u;
                    const float axialSpacing = std::max(1e-6f, PACKING * diam);
                    const float travelLayersF = (std::max(0.0f, emitSpeed) * std::max(0.0f, dt)) / std::max(axialSpacing, 1e-6f);
                    const uint32_t layersByTravel = static_cast<uint32_t>(
                        std::ceil(travelLayersF)
                    );
                    const uint32_t staggerPhaseStride = std::max(1u, static_cast<uint32_t>(std::lround(travelLayersF)));
                    const uint32_t baseLayers = std::clamp(
                        std::max(1u, layersByTravel),
                        1u,
                        MAX_LAYERS
                    );

                    float rateScale = 1.0f;
                    constexpr float REF_RADIUS = 0.08f;
                    const float refNozzleR = std::max(0.0f, REF_RADIUS - pr);
                    if (refNozzleR > 1e-6f && nozzleR > refNozzleR) {
                        rateScale = (nozzleR * nozzleR) / (refNozzleR * refNozzleR);
                    }
                    rateScale = std::min(rateScale, 16.0f);

                    m_emitterCarry += (emitRate * rateScale) * std::max(0.0f, dt);
                    const uint32_t desired = static_cast<uint32_t>(m_emitterCarry);

                    spawnCount = std::min(desired, available);

                    if (spawnCount > 0u) {
                        spawnLayers = std::clamp(
                            std::max(baseLayers, (spawnCount + diskCapacity - 1u) / diskCapacity),
                            1u,
                            MAX_LAYERS
                        );
                        spawnCount = std::min(spawnCount, std::min(available, diskCapacity * spawnLayers));
                        cpuWaterColumnMaxPerLayer = std::max(1u, (spawnCount + spawnLayers - 1u) / spawnLayers);

                        const glm::vec3 minPos = bmin + glm::vec3(pr);
                        const glm::vec3 maxPos = bmax - glm::vec3(pr);
                        const float restDensityInit = 1.0f / std::max(1e-6f, diam * diam * diam);
                        const uint32_t dispatchIndex = static_cast<uint32_t>(m_injectSeed) >> 1u;
                        auto hexSpiralPoint = [&](uint32_t idx) {
                            if (idx == 0u) return glm::vec2(0.0f, 0.0f);

                            const float fi = static_cast<float>(idx);
                            uint32_t r = static_cast<uint32_t>(std::ceil((std::sqrt(std::max(0.0f, 12.0f * fi + 9.0f)) - 3.0f) / 6.0f));
                            r = std::max(1u, r);

                            const uint32_t startIdx = 3u * (r - 1u) * r + 1u;
                            uint32_t t = idx - startIdx;

                            glm::ivec2 axial(static_cast<int>(r), 0);
                            const glm::ivec2 dirs[6] = {
                                glm::ivec2(-1, 1),
                                glm::ivec2(-1, 0),
                                glm::ivec2(0, -1),
                                glm::ivec2(1, -1),
                                glm::ivec2(1, 0),
                                glm::ivec2(0, 1)
                            };

                            for (int s = 0; s < 6 && t > 0u; ++s) {
                                const uint32_t step = std::min(t, r);
                                axial += dirs[s] * static_cast<int>(step);
                                t -= step;
                            }

                            return glm::vec2(
                                static_cast<float>(axial.x) + 0.5f * static_cast<float>(axial.y),
                                0.8660254f * static_cast<float>(axial.y)
                            ) * inPlaneSpacing;
                        };

                        cpuInjectedParticles.resize(static_cast<size_t>(spawnCount));
                        for (uint32_t i = 0u; i < spawnCount; ++i) {
                            const uint32_t layer = i / cpuWaterColumnMaxPerLayer;
                            const uint32_t k = i - layer * cpuWaterColumnMaxPerLayer;
                            const uint32_t globalLayer = layer + dispatchIndex * staggerPhaseStride;
                            const uint32_t diskIdx = (diskCapacity > 1u)
                                ? std::min(k, diskCapacity - 1u)
                                : 0u;
                            glm::vec2 q = hexSpiralPoint(std::min(diskIdx, diskCapacity - 1u));
                            if ((globalLayer & 1u) == 1u) {
                                q += glm::vec2(0.5f * inPlaneSpacing, 0.28867513459f * inPlaneSpacing);
                            }

                            const float qLen = glm::length(q);
                            if (qLen > effectiveNozzleR && qLen > 1e-12f) {
                                q *= (effectiveNozzleR / qLen);
                            }

                            const float axialOffset = std::max(0.0f, (static_cast<float>(layer) + 0.5f) * axialSpacing);
                            glm::vec3 p = emitterPos + emitDirN * axialOffset + emitT * q.x + emitB * q.y;
                            p = glm::clamp(p, minPos, maxPos);

                            cpuInjectedParticles[i].Location = glm::vec4(p, 0.0f);
                            cpuInjectedParticles[i].Velocity = glm::vec4(emitDirN * emitSpeed, 0.0f);
                            cpuInjectedParticles[i].DeltaLocation = glm::vec4(0.0f);
                            cpuInjectedParticles[i].TmpVelocity = glm::vec4(0.0f, 0.0f, 0.0f, 2.0f);
                        }
                        const uint32_t ringWrite = m_emitterRingWrite;
                        baseIndex = emitterBaseCount + ringWrite;
                        cpuCopyDstIndex0 = baseIndex;
                        cpuCopyCount0 = spawnCount;
                        cpuCopyDstIndex1 = 0u;
                        cpuCopyCount1 = 0u;
                        cpuCopySrcOffset1 = 0u;
                        if (ringWrite + spawnCount > emitterRingCapacity) {
                            cpuCopyCount0 = emitterRingCapacity - ringWrite;
                            cpuCopyDstIndex1 = emitterBaseCount;
                            cpuCopyCount1 = spawnCount - cpuCopyCount0;
                            cpuCopySrcOffset1 = cpuCopyCount0;
                        }
                        m_emitterRingWrite = (ringWrite + spawnCount) % emitterRingCapacity;
                        m_emitterRingActive = std::min(emitterRingCapacity, m_emitterRingActive + spawnCount);
                        useCpuWaterColumnInject = true;
                    }

                    m_emitterCarry = std::max(0.0f, m_emitterCarry - static_cast<float>(spawnCount));
                    m_numFluidParticles = emitterBaseCount + m_emitterRingActive;
                } else {
                    m_emitterCarry = 0.0f;
                }
            }
        }

        uint32_t ghostBaseIndex = m_numFluidParticles;
        m_numParticles = m_numFluidParticles + m_numGhostParticles;

        if (m_numParticles == 0u && spawnCount == 0u && cpuInjectedParticles.empty()) {
            m_numFluidParticles = 0u;
            m_numGhostParticles = 0u;
            m_emitterCarry = 0.0f;
            return;
        }

        if (m_numGhostParticles > 0u) {
            const float restDensity = 1.0f / std::max(1e-6f, diam * diam * diam);
            for (auto& p : m_cachedGhostParticles) {
                p.Location.w = 0.0f;
                p.Velocity = glm::vec4(0.0f, 0.0f, 0.0f, restDensity);
                p.DeltaLocation = glm::vec4(0.0f);
                p.TmpVelocity = glm::vec4(0.0f);
            }
            ensureGhostUploadBuffer(static_cast<VkDeviceSize>(m_numGhostParticles) * sizeof(PBFParticleGpu));
            m_ghostUploadBuffer->copyTo(m_cachedGhostParticles.data(), static_cast<VkDeviceSize>(m_numGhostParticles) * sizeof(PBFParticleGpu));
            m_ghostUploadBuffer->flush(static_cast<VkDeviceSize>(m_numGhostParticles) * sizeof(PBFParticleGpu));

            VkBufferMemoryBarrier preCopy[2]{};
            for (int bi = 0; bi < 2; ++bi) {
                preCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                preCopy[bi].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                preCopy[bi].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                preCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
                preCopy[bi].offset = 0;
                preCopy[bi].size = VK_WHOLE_SIZE;
            }
            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                nullptr,
                2,
                preCopy,
                0,
                nullptr
            );

            VkBufferCopy region{};
            region.srcOffset = 0;
            region.dstOffset = static_cast<VkDeviceSize>(ghostBaseIndex) * sizeof(PBFParticleGpu);
            region.size = static_cast<VkDeviceSize>(m_numGhostParticles) * sizeof(PBFParticleGpu);
            vkCmdCopyBuffer(commandBuffer, m_ghostUploadBuffer->getBuffer(), m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer(), 1, &region);
            vkCmdCopyBuffer(commandBuffer, m_ghostUploadBuffer->getBuffer(), m_particleBuffers[static_cast<size_t>(1 - m_readIdx)]->getBuffer(), 1, &region);

            VkBufferMemoryBarrier postCopy[2]{};
            for (int bi = 0; bi < 2; ++bi) {
                postCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                postCopy[bi].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                postCopy[bi].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                postCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                postCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                postCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
                postCopy[bi].offset = 0;
                postCopy[bi].size = VK_WHOLE_SIZE;
            }
            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                nullptr,
                2,
                postCopy,
                0,
                nullptr
            );
        }

        if (!cpuInjectedParticles.empty()) {
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(cpuInjectedParticles.size()) * sizeof(PBFParticleGpu);
            ensureEmitterUploadBuffer(bytes);
            m_emitterUploadBuffer->copyTo(cpuInjectedParticles.data(), bytes);
            m_emitterUploadBuffer->flush(bytes);

            VkBufferMemoryBarrier preCopy[2]{};
            for (int bi = 0; bi < 2; ++bi) {
                preCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                preCopy[bi].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                preCopy[bi].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                preCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
                preCopy[bi].offset = 0;
                preCopy[bi].size = VK_WHOLE_SIZE;
            }
            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                nullptr,
                2,
                preCopy,
                0,
                nullptr
            );

            std::array<VkBufferCopy, 2> regions{};
            uint32_t regionCount = 0u;
            if (cpuCopyCount0 > 0u) {
                regions[regionCount].srcOffset = 0;
                regions[regionCount].dstOffset = static_cast<VkDeviceSize>(cpuCopyDstIndex0) * sizeof(PBFParticleGpu);
                regions[regionCount].size = static_cast<VkDeviceSize>(cpuCopyCount0) * sizeof(PBFParticleGpu);
                ++regionCount;
            }
            if (cpuCopyCount1 > 0u) {
                regions[regionCount].srcOffset = static_cast<VkDeviceSize>(cpuCopySrcOffset1) * sizeof(PBFParticleGpu);
                regions[regionCount].dstOffset = static_cast<VkDeviceSize>(cpuCopyDstIndex1) * sizeof(PBFParticleGpu);
                regions[regionCount].size = static_cast<VkDeviceSize>(cpuCopyCount1) * sizeof(PBFParticleGpu);
                ++regionCount;
            }
            if (regionCount > 0u) {
                vkCmdCopyBuffer(commandBuffer, m_emitterUploadBuffer->getBuffer(), m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer(), regionCount, regions.data());
                vkCmdCopyBuffer(commandBuffer, m_emitterUploadBuffer->getBuffer(), m_particleBuffers[static_cast<size_t>(1 - m_readIdx)]->getBuffer(), regionCount, regions.data());
            }

            VkBufferMemoryBarrier postCopy[2]{};
            for (int bi = 0; bi < 2; ++bi) {
                postCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                postCopy[bi].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                postCopy[bi].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                postCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                postCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                postCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
                postCopy[bi].offset = 0;
                postCopy[bi].size = VK_WHOLE_SIZE;
            }
            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                nullptr,
                2,
                postCopy,
                0,
                nullptr
            );
        }

        const uint32_t wgFluidParticles = std::max(1u, (static_cast<uint32_t>(m_numFluidParticles) + 255u) / 256u);
        const uint32_t wgParticles = std::max(1u, (static_cast<uint32_t>(m_numParticles) + 255u) / 256u);
        const uint32_t gpuSpawnCount = useCpuWaterColumnInject ? 0u : spawnCount;
        const uint32_t wgSpawn = (gpuSpawnCount + 255u) / 256u;
        const uint32_t wgCells = std::max(1u, (static_cast<uint32_t>(m_gridCount) + 255u) / 256u);

        const int baseIters = std::max(1, m_params.solverIterations);
        int iters = baseIters;

        PBFSolverUBO ubo{};
        ubo.dt = dt;
        ubo.accumulated_t = m_time;

        ubo.sphRadius = 4.0f * pr;
        ubo.coffPoly6 = 315.0f / (64.0f * PI * std::pow(ubo.sphRadius, 3.0f));
        ubo.restDensity = 1.0f / std::max(1e-6f, diam * diam * diam);
        ubo.coffGradSpiky = -45.0f / (PI * std::pow(ubo.sphRadius, 4.0f));
        ubo.coffSpiky = 15.0f / (PI * std::pow(ubo.sphRadius, 3.0f));

        ubo.scorrK = 0.0001f;
        ubo.scorrN = 4.0f;
        ubo.scorrQ = 0.1f;

        uint32_t maxNgbrs = static_cast<uint32_t>(std::max(1, m_params.maxNeighbors));
        uint32_t maxNgbrsCap = static_cast<uint32_t>(std::max(1, m_params.maxNeighborsMax));
        maxNgbrs = std::min(maxNgbrs, maxNgbrsCap);
        if (m_params.autoMaxNeighbors) {
            const float ref = 65536.0f;
            const float factor = std::max(1.0f, std::sqrt(std::max(1.0f, static_cast<float>(m_numParticles)) / ref));
            const uint32_t scaled = static_cast<uint32_t>(std::max(1.0f, static_cast<float>(maxNgbrs) * factor));
            maxNgbrs = std::min(scaled, maxNgbrsCap);
        }

        if (boundsBoostActive) {
            const float neighborScale = volumeRatio;
            const uint32_t scaled = static_cast<uint32_t>(std::ceil(std::max(1.0f, static_cast<float>(maxNgbrs) * neighborScale)));
            const uint32_t boosted = std::clamp(scaled, 256u, 4096u);
            maxNgbrsCap = std::max(maxNgbrsCap, boosted);
            maxNgbrs = std::min(std::max(maxNgbrs, boosted), maxNgbrsCap);
        }

        ubo.maxNgbrs = maxNgbrs;
        ubo.spaceSize = PBF_SPACE_SIZE;
        ubo.gridCount = m_gridCount;
        ubo.numFluidParticles = static_cast<uint32_t>(m_numFluidParticles);
        ubo.numParticles = static_cast<uint32_t>(m_numParticles);
        ubo.maxParticles = maxFluidParticles;
        ubo.gravity = m_params.gravity;
        ubo.pad0 = 0.0f;

        ubo.emitterParams = glm::vec4(
            emitSpeed,
            emitRadius,
            emitRate,
            emitEnabled ? 1.0f : 0.0f
        );

        ubo.emitterSpawn = glm::uvec4(baseIndex, gpuSpawnCount, static_cast<uint32_t>(m_injectSeed++), spawnLayers);

        ubo.emitterPos = glm::vec4(emitterPos, fountainMode ? 1.0f : 0.0f);
        ubo.emitterDir = glm::vec4(emitterDir, fountainMode ? fountainConeDeg : 0.0f);

        ubo.foamSpawn = glm::uvec4(m_foamMaxParticles, 0u, static_cast<uint32_t>(m_injectSeed++), m_params.enableFoam ? 1u : 0u);
        ubo.foamParams0 = glm::vec4(
            m_params.foamImpactThreshold,
            m_params.foamDrag,
            m_params.foamBuoyancy,
            m_params.foamLifetime
        );
        ubo.foamParams1 = glm::vec4(
            m_params.foamSpeedLimit,
            m_params.foamNormalBoost,
            0.0f,
            0.0f
        );

        ubo.enableSurfaceTension = m_params.enableSurfaceTension ? 1u : 0u;
        ubo.surfaceTensionCoefficient = m_params.surfaceTensionCoefficient;
        ubo.surfaceTensionThreshold = m_params.surfaceTensionThreshold;
        ubo.padSurfaceTension0 = 0.0f;

        ubo.enableAnisotropicKernel = m_params.enableAnisotropicKernel ? 1u : 0u;
        ubo.anisotropicBaseRadiusScale = m_params.anisotropicBaseRadiusScale;
        ubo.anisotropicMaxRatio = m_params.anisotropicMaxRatio;
        ubo.anisotropicMinScale = m_params.anisotropicMinScale;
        ubo.anisotropicMaxScale = m_params.anisotropicMaxScale;
        ubo.anisotropicNeighborThreshold = m_params.anisotropicNeighborThreshold;
        ubo.padAnisotropic0 = 0.0f;
        ubo.padAnisotropic1 = 0.0f;

        ubo.numSdfColliders = m_numSdfColliders;
        ubo.padSdf0 = 0u;
        ubo.padSdf1 = 0u;
        ubo.padSdf2 = 0u;

        ubo.sdfCouplingFlags = glm::uvec4(
            m_params.pbfSdfTwoWayCoupling ? 1u : 0u,
            m_params.pbfSdfKeepSolidsInBounds ? 1u : 0u,
            0u,
            0u
        );
        ubo.sdfCouplingParams = glm::vec4(
            m_params.pbfSdfCouplingStrength,
            m_params.pbfSdfCouplingAngularStrength,
            m_params.pbfSdfCouplingMaxParticleDeltaV,
            1.0f / static_cast<float>(iters)
        );

        const float triThickness = (std::isfinite(m_params.pbfTriangleColliderThickness) ? std::max(0.0f, m_params.pbfTriangleColliderThickness) : 0.0f);
        ubo.triangleColliderFlags = glm::uvec4(
            m_params.pbfEnableTriangleColliders ? 1u : 0u,
            m_numTriangleColliders,
            0u,
            0u
        );
        ubo.triangleColliderParams = glm::vec4(triThickness, 0.0f, 0.0f, 0.0f);

        ubo.triangleCouplingFlags = glm::uvec4(
            m_params.pbfTriangleTwoWayCoupling ? 1u : 0u,
            m_numTriangleColliders,
            0u,
            0u
        );
        ubo.triangleCouplingParams = glm::vec4(
            m_params.pbfTriangleCouplingStrength,
            m_params.pbfTriangleCouplingAngularStrength,
            m_params.pbfTriangleCouplingMaxParticleDeltaV,
            1.0f
        );

        memcpy(m_solverUboBuffer->getMappedMemory(), &ubo, sizeof(PBFSolverUBO));
        m_solverUboBuffer->flush(sizeof(PBFSolverUBO));

        VkMemoryBarrier memoryBarrier{};
        memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);

        if (gpuSpawnCount > 0u) {
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelineInject->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgSpawn, 1, 1);
        }

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineEuler->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineResetGrid->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgCells, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelinePartition->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

        uint32_t tmpCellCount = static_cast<uint32_t>(m_gridCount) / 2u;
        int32_t layerNum = 2;
        while (tmpCellCount > 256u) {
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int32_t), &layerNum);
            m_pipelineMergeSort1->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, (tmpCellCount + 255u) / 256u, 1, 1);
            tmpCellCount /= 2u;
            layerNum *= 2;
        }

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int32_t), &layerNum);
        m_pipelineMergeSort2->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, 1, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineMergeSortAll->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgCells, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineIndexMapped->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

        for (int iter = 0; iter < iters; ++iter) {
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelineLambda->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelineDeltaPosition->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelinePositionUpdate->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);
        }

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineVelocityUpdate->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineVelocityCache->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineViscosityCorr->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineSurfaceTension->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

        if (m_params.enableFoam && m_foamMaxParticles > 0u) {
            const uint32_t wgFoam = (m_foamMaxParticles + 255u) / 256u;
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelineFoamUpdate->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgFoam, 1, 1);
        }

        if (m_params.enableAnisotropicKernel && m_pipelineAnisotropic) {
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelineAnisotropic->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);
        }

        m_readIdx = 1 - m_readIdx;
    }

    void setParams(const FluidParams& params) override {
        const bool prevInitialSpawnEnabled = m_params.pbfInitialSpawnEnabled;
        const bool prevInitialSlowFill = m_params.pbfInitialSlowFill;
        const uint32_t prevInitialSpawnVersion = m_params.pbfInitialSpawnVersion;

        m_params = params;
        m_params.enableFoam = false;
        if (m_initialized) {
            updateBoxUbo();

            const bool initialSlowFill = m_params.pbfInitialSlowFill;
            const uint32_t initialSpawnVersion = m_params.pbfInitialSpawnVersion;
            const bool needRestartInitial = (m_params.pbfInitialSpawnEnabled != prevInitialSpawnEnabled) || (initialSlowFill != prevInitialSlowFill) || (initialSpawnVersion != prevInitialSpawnVersion);
            if (needRestartInitial) {
                resetEmitter();
                m_initialFillCarry = 0.0f;
                m_referenceBoundsVolume = -1.0f;
                m_hasPrevBounds = false;
                m_boundsBoostTime = 0.0f;

                m_cachedGhostParticles.clear();
                m_cachedGhostValid = false;
                m_cachedGhostLayers = 0u;
                m_cachedGhostMaxAllowed = 0u;
                m_cachedGhostParticleRadius = 0.0f;
                m_numGhostParticles = 0u;

                rebuildInitialParticles();
            }
        }
    }

    const FluidParams& getParams() const override {
        return m_params;
    }

    VkBuffer getRenderParticleBuffer() const override {
        if (m_particleBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer();
        }
        return VK_NULL_HANDLE;
    }

    VkBuffer getRenderAnisotropyBuffer() const override {
        if (m_anisotropyBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_anisotropyBuffers[static_cast<size_t>(m_readIdx)]->getBuffer();
        }
        return VK_NULL_HANDLE;
    }

    uint32_t getRenderParticleCount() const override {
        return m_numParticles;
    }

    uint32_t getRenderParticleStride() const override {
        return static_cast<uint32_t>(sizeof(PBFParticleGpu));
    }

    uint32_t getRenderAnisotropyStride() const override {
        return static_cast<uint32_t>(sizeof(glm::vec4) * 3u);
    }

    VkDeviceSize getRenderParticleBufferSize() const override {
        if (m_particleBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getSize();
        }
        return 0;
    }

    VkDeviceSize getRenderAnisotropyBufferSize() const override {
        if (m_anisotropyBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_anisotropyBuffers[static_cast<size_t>(m_readIdx)]->getSize();
        }
        return 0;
    }

    uint32_t getGhostParticleCount() const override { return m_numGhostParticles; }

    VkBuffer getRenderFoamParticleBuffer() const override {
        if (m_foamBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_foamBuffers[static_cast<size_t>(m_readIdx)]->getBuffer();
        }
        return VK_NULL_HANDLE;
    }

    uint32_t getRenderFoamParticleCount() const override {
        return m_params.enableFoam ? m_foamMaxParticles : 0u;
    }

    uint32_t getRenderFoamParticleStride() const override {
        return static_cast<uint32_t>(sizeof(glm::vec4) * 2u);
    }

    VkDeviceSize getRenderFoamParticleBufferSize() const override {
        if (m_foamBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_foamBuffers[static_cast<size_t>(m_readIdx)]->getSize();
        }
        return 0;
    }

private:
    void rebuildInitialParticles() {
        if (!m_initialized || !m_context) return;
        if (!m_particleBuffers[0] || !m_particleBuffers[1]) return;

        const float pr = std::max(1e-6f, m_params.particleRadius);
        const float diam = 2.0f * pr;

        std::vector<PBFParticleGpu> initParticles;
        initParticles.resize(static_cast<size_t>(std::max(1, m_maxParticles)));

        for (auto& p : initParticles) {
            p.Location = glm::vec4(0.0f, -1e9f, 0.0f, 0.0f);
            p.Velocity = glm::vec4(0.0f);
            p.DeltaLocation = glm::vec4(0.0f);
            p.TmpVelocity = glm::vec4(0.0f);
        }

        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(1e-6f));
        const glm::vec3 margin = glm::max(glm::vec3(3.0f * diam), 0.08f * extent);
        const glm::vec3 start = bmin + margin;
        const glm::vec3 end = glm::max(bmax - margin, start + glm::vec3(diam));

        uint32_t count = 0;
        const uint32_t maxCount = static_cast<uint32_t>(std::max(1, m_maxParticles));
        for (float y = start.y; y <= end.y && count < maxCount; y += diam) {
            for (float z = start.z; z <= end.z && count < maxCount; z += diam) {
                for (float x = start.x; x <= end.x && count < maxCount; x += diam) {
                    if (m_params.pbfInitialSpawnEnabled && !m_params.pbfInitialSlowFill) {
                        initParticles[count].Location = glm::vec4(x, y, z, 0.0f);
                        initParticles[count].Velocity = glm::vec4(0.0f);
                        initParticles[count].DeltaLocation = glm::vec4(0.0f);
                        initParticles[count].TmpVelocity = glm::vec4(0.0f);
                    }
                    count++;
                }
            }
        }

        const uint32_t cap = static_cast<uint32_t>(std::max(1, m_maxParticles));
        const uint32_t reserve = std::max(1u, cap / 2u);
        m_initialTargetFluidParticles = m_params.pbfInitialSpawnEnabled ? std::max(1u, std::min(count, reserve)) : 0u;
        m_numFluidParticles = (m_params.pbfInitialSpawnEnabled && !m_params.pbfInitialSlowFill) ? m_initialTargetFluidParticles : 0u;
        m_initialFillCarry = 0.0f;
        m_numParticles = m_numFluidParticles;

        const VkDeviceSize bytes = static_cast<VkDeviceSize>(std::max(1, m_maxParticles)) * sizeof(PBFParticleGpu);

        m_context->waitIdle();

        auto staging = Buffer::createStagingBuffer(*m_context, bytes, initParticles.data());
        VkCommandBuffer commandBuffer = m_context->beginSingleTimeCommands();

        VkBufferMemoryBarrier preCopy[2]{};
        for (int bi = 0; bi < 2; ++bi) {
            preCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            preCopy[bi].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            preCopy[bi].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            preCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            preCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            preCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
            preCopy[bi].offset = 0;
            preCopy[bi].size = VK_WHOLE_SIZE;
        }
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            nullptr,
            2,
            preCopy,
            0,
            nullptr
        );

        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = 0;
        region.size = bytes;
        vkCmdCopyBuffer(commandBuffer, staging->getBuffer(), m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer(), 1, &region);
        vkCmdCopyBuffer(commandBuffer, staging->getBuffer(), m_particleBuffers[static_cast<size_t>(1 - m_readIdx)]->getBuffer(), 1, &region);

        VkBufferMemoryBarrier postCopy[2]{};
        for (int bi = 0; bi < 2; ++bi) {
            postCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            postCopy[bi].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            postCopy[bi].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            postCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
            postCopy[bi].offset = 0;
            postCopy[bi].size = VK_WHOLE_SIZE;
        }
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            nullptr,
            2,
            postCopy,
            0,
            nullptr
        );

        m_context->endSingleTimeCommands(commandBuffer);
    }

    void updateDescriptorSets() {
        if (!m_context) return;
        m_context->waitIdle();
        if (!m_solverUboBuffer || !m_boxUboBuffer) return;
        if (!m_cellInfo || !m_neighborCount || !m_neighborCpyCount || !m_particleInCell || !m_cellOffset || !m_sortedParticleIndices) return;
        if (!m_particleBuffers[0] || !m_particleBuffers[1]) return;
        if (!m_anisotropyBuffers[0] || !m_anisotropyBuffers[1]) return;
        if (!m_foamBuffers[0] || !m_foamBuffers[1] || !m_foamArgs) return;
        if (!m_sdfColliderBuffer || !m_sdfValuesBuffer || !m_sdfCouplingBuffer) return;
        if (!m_triangleColliderBuffer || !m_triangleBuffer) return;
        if (!m_triangleCouplingBuffer) return;

        VkDescriptorBufferInfo solverInfo{};
        solverInfo.buffer = m_solverUboBuffer->getBuffer();
        solverInfo.offset = 0;
        solverInfo.range = sizeof(PBFSolverUBO);

        VkDescriptorBufferInfo boxInfo{};
        boxInfo.buffer = m_boxUboBuffer->getBuffer();
        boxInfo.offset = 0;
        boxInfo.range = sizeof(PBFBoxInfoUBO);

        VkDescriptorBufferInfo cellInfo{};
        cellInfo.buffer = m_cellInfo->getBuffer();
        cellInfo.offset = 0;
        cellInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo ngbrCntInfo{};
        ngbrCntInfo.buffer = m_neighborCount->getBuffer();
        ngbrCntInfo.offset = 0;
        ngbrCntInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo ngbrCpyInfo{};
        ngbrCpyInfo.buffer = m_neighborCpyCount->getBuffer();
        ngbrCpyInfo.offset = 0;
        ngbrCpyInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo particleInCellInfo{};
        particleInCellInfo.buffer = m_particleInCell->getBuffer();
        particleInCellInfo.offset = 0;
        particleInCellInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo cellOffsetInfo{};
        cellOffsetInfo.buffer = m_cellOffset->getBuffer();
        cellOffsetInfo.offset = 0;
        cellOffsetInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo sortedInfo{};
        sortedInfo.buffer = m_sortedParticleIndices->getBuffer();
        sortedInfo.offset = 0;
        sortedInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo foamArgsInfo{};
        foamArgsInfo.buffer = m_foamArgs->getBuffer();
        foamArgsInfo.offset = 0;
        foamArgsInfo.range = VK_WHOLE_SIZE;

        for (int readIdx = 0; readIdx < 2; readIdx++) {
            VkDescriptorBufferInfo particleIn{};
            particleIn.buffer = m_particleBuffers[static_cast<size_t>(readIdx)]->getBuffer();
            particleIn.offset = 0;
            particleIn.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo particleOut{};
            particleOut.buffer = m_particleBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
            particleOut.offset = 0;
            particleOut.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo foamIn{};
            foamIn.buffer = m_foamBuffers[static_cast<size_t>(readIdx)]->getBuffer();
            foamIn.offset = 0;
            foamIn.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo foamOut{};
            foamOut.buffer = m_foamBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
            foamOut.offset = 0;
            foamOut.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo anisotropyOut{};
            anisotropyOut.buffer = m_anisotropyBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
            anisotropyOut.offset = 0;
            anisotropyOut.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo sdfColliderInfo{};
            sdfColliderInfo.buffer = m_sdfColliderBuffer->getBuffer();
            sdfColliderInfo.offset = 0;
            sdfColliderInfo.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo sdfValuesInfo{};
            sdfValuesInfo.buffer = m_sdfValuesBuffer->getBuffer();
            sdfValuesInfo.offset = 0;
            sdfValuesInfo.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo sdfCouplingInfo{};
            sdfCouplingInfo.buffer = m_sdfCouplingBuffer->getBuffer();
            sdfCouplingInfo.offset = 0;
            sdfCouplingInfo.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo triangleColliderInfo{};
            triangleColliderInfo.buffer = m_triangleColliderBuffer->getBuffer();
            triangleColliderInfo.offset = 0;
            triangleColliderInfo.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo triangleInfo{};
            triangleInfo.buffer = m_triangleBuffer->getBuffer();
            triangleInfo.offset = 0;
            triangleInfo.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo triangleCouplingInfo{};
            triangleCouplingInfo.buffer = m_triangleCouplingBuffer->getBuffer();
            triangleCouplingInfo.offset = 0;
            triangleCouplingInfo.range = VK_WHOLE_SIZE;

            std::array<VkWriteDescriptorSet, 20> writes{};

            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[0].dstBinding = 0;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[0].descriptorCount = 1;
            writes[0].pBufferInfo = &solverInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[1].dstBinding = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[1].descriptorCount = 1;
            writes[1].pBufferInfo = &particleIn;

            writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[2].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[2].dstBinding = 2;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[2].descriptorCount = 1;
            writes[2].pBufferInfo = &particleOut;

            writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[3].dstBinding = 3;
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[3].descriptorCount = 1;
            writes[3].pBufferInfo = &boxInfo;

            writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[4].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[4].dstBinding = 4;
            writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[4].descriptorCount = 1;
            writes[4].pBufferInfo = &cellInfo;

            writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[5].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[5].dstBinding = 5;
            writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[5].descriptorCount = 1;
            writes[5].pBufferInfo = &ngbrCntInfo;

            writes[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[6].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[6].dstBinding = 6;
            writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[6].descriptorCount = 1;
            writes[6].pBufferInfo = &ngbrCpyInfo;

            writes[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[7].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[7].dstBinding = 7;
            writes[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[7].descriptorCount = 1;
            writes[7].pBufferInfo = &particleInCellInfo;

            writes[8].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[8].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[8].dstBinding = 8;
            writes[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[8].descriptorCount = 1;
            writes[8].pBufferInfo = &cellOffsetInfo;

            writes[9].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[9].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[9].dstBinding = 9;
            writes[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[9].descriptorCount = 1;
            writes[9].pBufferInfo = &sortedInfo;

            writes[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[10].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[10].dstBinding = 10;
            writes[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[10].descriptorCount = 1;
            writes[10].pBufferInfo = &foamIn;

            writes[11].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[11].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[11].dstBinding = 11;
            writes[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[11].descriptorCount = 1;
            writes[11].pBufferInfo = &foamOut;

            writes[12].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[12].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[12].dstBinding = 12;
            writes[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[12].descriptorCount = 1;
            writes[12].pBufferInfo = &foamArgsInfo;

            writes[13].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[13].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[13].dstBinding = 13;
            writes[13].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[13].descriptorCount = 1;
            writes[13].pBufferInfo = &anisotropyOut;

            writes[14].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[14].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[14].dstBinding = 14;
            writes[14].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[14].descriptorCount = 1;
            writes[14].pBufferInfo = &sdfColliderInfo;

            writes[15].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[15].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[15].dstBinding = 15;
            writes[15].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[15].descriptorCount = 1;
            writes[15].pBufferInfo = &sdfValuesInfo;

            writes[16].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[16].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[16].dstBinding = 16;
            writes[16].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[16].descriptorCount = 1;
            writes[16].pBufferInfo = &sdfCouplingInfo;

            writes[17].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[17].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[17].dstBinding = 17;
            writes[17].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[17].descriptorCount = 1;
            writes[17].pBufferInfo = &triangleColliderInfo;

            writes[18].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[18].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[18].dstBinding = 18;
            writes[18].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[18].descriptorCount = 1;
            writes[18].pBufferInfo = &triangleInfo;

            writes[19].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[19].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[19].dstBinding = 19;
            writes[19].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[19].descriptorCount = 1;
            writes[19].pBufferInfo = &triangleCouplingInfo;

            vkUpdateDescriptorSets(m_context->getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    void ensureEmitterUploadBuffer(VkDeviceSize bytes) {
        if (!m_context) return;
        if (bytes == 0) return;
        if (m_emitterUploadBuffer && m_emitterUploadBuffer->getSize() >= bytes) return;

        if (m_emitterUploadBuffer) {
            m_retiredUploadBuffers.push_back(std::move(m_emitterUploadBuffer));
        }
        m_emitterUploadBuffer = std::make_unique<Buffer>(
            *m_context,
            bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        );
        m_emitterUploadBuffer->map();
    }

    void ensureGhostUploadBuffer(VkDeviceSize bytes) {
        if (!m_context) return;
        if (bytes == 0) return;
        if (m_ghostUploadBuffer && m_ghostUploadBuffer->getSize() >= bytes) return;

        if (m_ghostUploadBuffer) {
            m_retiredUploadBuffers.push_back(std::move(m_ghostUploadBuffer));
        }
        m_ghostUploadBuffer = std::make_unique<Buffer>(
            *m_context,
            bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        );
        m_ghostUploadBuffer->map();
    }

    void rebuildGhostParticles(const glm::vec3& bmin, const glm::vec3& bmax, float pr, uint32_t layers, uint32_t maxCount) {
        m_cachedGhostParticles.clear();
        if (layers == 0u || maxCount == 0u) return;

        const float diam = 2.0f * std::max(1e-6f, pr);
        const glm::vec3 bbMin = glm::min(bmin, bmax);
        const glm::vec3 bbMax = glm::max(bmin, bmax);

        for (uint32_t l = 0u; l < layers; ++l) {
            const float off = (static_cast<float>(l) + 1.0f) * diam;
            const float x0 = bbMin.x - off;
            const float x1 = bbMax.x + off;
            const float y0 = bbMin.y - off;
            const float y1 = bbMax.y + off;
            const float z0 = bbMin.z - off;
            const float z1 = bbMax.z + off;

            for (float y = y0; y <= y1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); y += diam) {
                for (float z = z0; z <= z1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); z += diam) {
                    PBFParticleGpu p{};
                    p.Location = glm::vec4(x0, y, z, 0.0f);
                    m_cachedGhostParticles.push_back(p);
                    if (m_cachedGhostParticles.size() >= static_cast<size_t>(maxCount)) break;
                    p.Location = glm::vec4(x1, y, z, 0.0f);
                    m_cachedGhostParticles.push_back(p);
                }
            }

            for (float x = x0; x <= x1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); x += diam) {
                for (float z = z0; z <= z1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); z += diam) {
                    PBFParticleGpu p{};
                    p.Location = glm::vec4(x, y0, z, 0.0f);
                    m_cachedGhostParticles.push_back(p);
                    if (m_cachedGhostParticles.size() >= static_cast<size_t>(maxCount)) break;
                    p.Location = glm::vec4(x, y1, z, 0.0f);
                    m_cachedGhostParticles.push_back(p);
                }
            }

            for (float x = x0; x <= x1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); x += diam) {
                for (float y = y0; y <= y1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); y += diam) {
                    PBFParticleGpu p{};
                    p.Location = glm::vec4(x, y, z0, 0.0f);
                    m_cachedGhostParticles.push_back(p);
                    if (m_cachedGhostParticles.size() >= static_cast<size_t>(maxCount)) break;
                    p.Location = glm::vec4(x, y, z1, 0.0f);
                    m_cachedGhostParticles.push_back(p);
                }
            }

            if (m_cachedGhostParticles.size() >= static_cast<size_t>(maxCount)) break;
        }
    }

    FluidParams m_params{};

    bool m_initialized = false;
    float m_time = 0.0f;
    VulkanContext* m_context = nullptr;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};
    int m_readIdx = 0;

    std::unique_ptr<Buffer> m_solverUboBuffer;
    std::unique_ptr<Buffer> m_boxUboBuffer;

    std::array<std::unique_ptr<Buffer>, 2> m_particleBuffers;
    std::array<std::unique_ptr<Buffer>, 2> m_anisotropyBuffers;
    std::array<std::unique_ptr<Buffer>, 2> m_foamBuffers;
    std::unique_ptr<Buffer> m_foamArgs;
    uint32_t m_foamMaxParticles = 0;
    std::unique_ptr<Buffer> m_cellInfo;
    std::unique_ptr<Buffer> m_neighborCount;
    std::unique_ptr<Buffer> m_neighborCpyCount;
    std::unique_ptr<Buffer> m_particleInCell;
    std::unique_ptr<Buffer> m_cellOffset;
    std::unique_ptr<Buffer> m_sortedParticleIndices;

    std::unique_ptr<Buffer> m_ghostUploadBuffer;
    std::unique_ptr<Buffer> m_emitterUploadBuffer;
    std::vector<std::unique_ptr<Buffer>> m_retiredUploadBuffers;
    std::vector<PBFParticleGpu> m_cachedGhostParticles;
    bool m_cachedGhostValid = false;
    uint32_t m_cachedGhostLayers = 0u;
    uint32_t m_cachedGhostMaxAllowed = 0u;
    glm::vec3 m_cachedGhostBoundsMin{0.0f};
    glm::vec3 m_cachedGhostBoundsMax{0.0f};
    float m_cachedGhostParticleRadius = 0.0f;

    bool m_hasPrevBounds = false;
    glm::vec3 m_prevBoundsMin{0.0f};
    glm::vec3 m_prevBoundsMax{0.0f};
    float m_boundsBoostTime = 0.0f;
    float m_referenceBoundsVolume = 0.0f;

    int m_maxParticles = 1;
    uint32_t m_numFluidParticles = 1;
    uint32_t m_initialTargetFluidParticles = 1;
    uint32_t m_numGhostParticles = 0;
    uint32_t m_numParticles = 1;
    uint32_t m_gridCount = 1;

    int32_t m_injectSeed = 1;
    float m_emitterCarry = 0.0f;
    float m_initialFillCarry = 0.0f;
    uint32_t m_emitterRingWrite = 0u;
    uint32_t m_emitterRingActive = 0u;

    float m_spaceSize = 0.0f;

    std::unique_ptr<ComputePipeline> m_pipelineEuler;
    std::unique_ptr<ComputePipeline> m_pipelineInject;
    std::unique_ptr<ComputePipeline> m_pipelineResetGrid;
    std::unique_ptr<ComputePipeline> m_pipelinePartition;
    std::unique_ptr<ComputePipeline> m_pipelineMergeSort1;
    std::unique_ptr<ComputePipeline> m_pipelineMergeSort2;
    std::unique_ptr<ComputePipeline> m_pipelineMergeSortAll;
    std::unique_ptr<ComputePipeline> m_pipelineIndexMapped;
    std::unique_ptr<ComputePipeline> m_pipelineLambda;
    std::unique_ptr<ComputePipeline> m_pipelineDeltaPosition;
    std::unique_ptr<ComputePipeline> m_pipelinePositionUpdate;
    std::unique_ptr<ComputePipeline> m_pipelineVelocityUpdate;
    std::unique_ptr<ComputePipeline> m_pipelineVelocityCache;
    std::unique_ptr<ComputePipeline> m_pipelineViscosityCorr;
    std::unique_ptr<ComputePipeline> m_pipelineSurfaceTension;
    std::unique_ptr<ComputePipeline> m_pipelineFoamUpdate;
    std::unique_ptr<ComputePipeline> m_pipelineAnisotropic;

    std::unique_ptr<Buffer> m_sdfColliderBuffer;
    std::unique_ptr<Buffer> m_sdfValuesBuffer;
    std::unique_ptr<Buffer> m_sdfCouplingBuffer;
    std::vector<const SdfVolume*> m_sdfBoundVolumes;
    uint32_t m_sdfValuesFloatCount = 0u;
    uint64_t m_sdfValuesSignature = 0ull;
    uint32_t m_numSdfColliders = 0u;
    uint64_t m_sdfColliderSignature = 0ull;

    std::unique_ptr<Buffer> m_triangleColliderBuffer;
    std::unique_ptr<Buffer> m_triangleBuffer;
    std::unique_ptr<Buffer> m_triangleCouplingBuffer;
    uint32_t m_numTriangleColliders = 0u;
};

 class SPHFluidSolver final : public IFluidSolver {
 public:
     const char* name() const override { return "SPH"; }

     void init(VulkanContext& context) override { m_impl.init(context); }
     void reset() override { m_impl.reset(); }
     void resetEmitter() override { m_impl.resetEmitter(); }
     void step(float dt) override { m_impl.step(dt); }
     void record(VkCommandBuffer commandBuffer, float dt) override { m_impl.record(commandBuffer, dt); }
     void setSdfColliders(const std::vector<SdfColliderInput>& colliders) override { m_impl.setSdfColliders(colliders); }

     void setParams(const FluidParams& params) override { m_impl.setParams(params); }
     const FluidParams& getParams() const override { return m_impl.getParams(); }

     VkBuffer getRenderParticleBuffer() const override { return m_impl.getRenderParticleBuffer(); }
     uint32_t getRenderParticleCount() const override { return m_impl.getRenderParticleCount(); }
     uint32_t getRenderParticleStride() const override { return m_impl.getRenderParticleStride(); }
     VkDeviceSize getRenderParticleBufferSize() const override { return m_impl.getRenderParticleBufferSize(); }
     uint32_t getGhostParticleCount() const override { return m_impl.getGhostParticleCount(); }

     VkBuffer getRenderFoamParticleBuffer() const override { return m_impl.getRenderFoamParticleBuffer(); }
     uint32_t getRenderFoamParticleCount() const override { return m_impl.getRenderFoamParticleCount(); }
     uint32_t getRenderFoamParticleStride() const override { return m_impl.getRenderFoamParticleStride(); }
     VkDeviceSize getRenderFoamParticleBufferSize() const override { return m_impl.getRenderFoamParticleBufferSize(); }

 private:
     PBFFluidSolver m_impl;
 };

class FlipGpuFluidSolver final : public IFluidSolver {
public:
    const char* name() const override { return "FLIP"; }

    struct FlipDiagnosticsGpu {
        int32_t minY;
        int32_t maxY;
        uint32_t maxVel;
        uint32_t maxDiv;
        uint32_t maxP;
        uint32_t particleCount;
        uint32_t pad0;
        uint32_t pad1;
    };

    void init(VulkanContext& context) override {
        if (m_initialized) return;

        m_context = &context;

        VkDescriptorPoolSize poolSizes[2]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSizes[0].descriptorCount = 16;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[1].descriptorCount = 32;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = 2;
        VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

        std::array<VkDescriptorSetLayoutBinding, 13> bindings{};

        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[4].binding = 4;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        for (uint32_t i = 5; i <= 11; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        bindings[12].binding = 12;
        bindings[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[12].descriptorCount = 1;
        bindings[12].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(context.getDevice(), &layoutInfo, nullptr, &m_descriptorSetLayout));

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.offset = 0;
        pushRange.size = sizeof(uint32_t);

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &m_descriptorSetLayout;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pushRange;
        VK_CHECK(vkCreatePipelineLayout(context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = m_descriptorPool;
        allocInfo.descriptorSetCount = static_cast<uint32_t>(m_descriptorSets.size());
        std::array<VkDescriptorSetLayout, 2> layouts{m_descriptorSetLayout, m_descriptorSetLayout};
        allocInfo.pSetLayouts = layouts.data();
        VK_CHECK(vkAllocateDescriptorSets(context.getDevice(), &allocInfo, m_descriptorSets.data()));

        m_solverUboBuffer = Buffer::createUniformBuffer(context, sizeof(FlipSolverUBO));
        m_solverUboBuffer->map();
        m_boxUboBuffer = Buffer::createUniformBuffer(context, sizeof(PBFBoxInfoUBO));
        m_boxUboBuffer->map();

        m_gridUboBuffer = Buffer::createUniformBuffer(context, sizeof(FlipGridUBO));
        m_gridUboBuffer->map();

        m_maxParticles = std::max(1, m_params.maxParticles);
        buildInitialParticles();

        const VkDeviceSize particleBytes = sizeof(PBFParticleGpu) * static_cast<VkDeviceSize>(m_maxParticles);
        m_particleBuffers[0] = Buffer::createVertexBuffer(context, particleBytes, m_initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        m_particleBuffers[1] = Buffer::createVertexBuffer(context, particleBytes, m_initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

        createGridBuffers();
        createDiagnosticsBuffers();

        updateBoxUbo();
        updateGridUbo();
        updateSolverUbo(1.0f / 60.0f);
        updateDescriptorSets();

        m_pipelineAdvect = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_advect.comp.spv", m_pipelineLayout);

        m_pipelineClearGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_clear_grid.comp.spv", m_pipelineLayout);
        m_pipelineP2G = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_p2g.comp.spv", m_pipelineLayout);
        m_pipelineNormalize = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_normalize.comp.spv", m_pipelineLayout);
        m_pipelineExtrapolate = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_extrapolate.comp.spv", m_pipelineLayout);
        m_pipelineStorePrev = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_store_prev.comp.spv", m_pipelineLayout);
        m_pipelineApplyForces = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_apply_forces.comp.spv", m_pipelineLayout);
        m_pipelineEnforceBoundaries = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_enforce_boundaries.comp.spv", m_pipelineLayout);
        m_pipelineDivergence = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_divergence.comp.spv", m_pipelineLayout);
        m_pipelineJacobi = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_jacobi.comp.spv", m_pipelineLayout);
        m_pipelineSubtractGrad = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_subtract_grad.comp.spv", m_pipelineLayout);
        m_pipelineG2P = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_g2p_pic.comp.spv", m_pipelineLayout);

        m_pipelineDebugReset = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_debug_reset.comp.spv", m_pipelineLayout);
        m_pipelineDebugGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_debug_grid.comp.spv", m_pipelineLayout);
        m_pipelineDebugParticles = std::make_unique<ComputePipeline>(context, "shaders/fluid/flip_debug_particles.comp.spv", m_pipelineLayout);

        m_initialized = true;
    }

    ~FlipGpuFluidSolver() override {
        if (!m_context) return;
        m_context->waitIdle();

        m_pipelineDebugParticles.reset();
        m_pipelineDebugGrid.reset();
        m_pipelineDebugReset.reset();

        m_pipelineG2P.reset();
        m_pipelineSubtractGrad.reset();
        m_pipelineJacobi.reset();
        m_pipelineDivergence.reset();
        m_pipelineEnforceBoundaries.reset();
        m_pipelineApplyForces.reset();
        m_pipelineStorePrev.reset();
        m_pipelineExtrapolate.reset();
        m_pipelineNormalize.reset();
        m_pipelineP2G.reset();
        m_pipelineClearGrid.reset();
        m_pipelineAdvect.reset();

        m_diagReadback.reset();
        m_diagBuffer.reset();

        m_pressure1Buffer.reset();
        m_pressure0Buffer.reset();
        m_divergenceBuffer.reset();
        m_gridVelBuffer.reset();
        m_gridVelPrevBuffer.reset();
        m_gridVelExtrapBuffer.reset();
        m_gridAccumBuffer.reset();
        m_gridUboBuffer.reset();

        m_particleBuffers = {};
        m_boxUboBuffer.reset();
        m_solverUboBuffer.reset();

        VkDevice device = m_context->getDevice();
        if (m_pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
            m_pipelineLayout = VK_NULL_HANDLE;
        }
        if (m_descriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, m_descriptorSetLayout, nullptr);
            m_descriptorSetLayout = VK_NULL_HANDLE;
        }
        if (m_descriptorPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
            m_descriptorPool = VK_NULL_HANDLE;
        }
    }

    void reset() override {
        m_time = 0.0f;
        m_readIdx = 0;
        if (!m_initialized || !m_context) return;
        buildInitialParticles();
        uploadInitialParticles();
    }

    void step(float dt) override {
        m_time += dt;
    }

    void record(VkCommandBuffer commandBuffer, float dt) override {
        if (!m_initialized || !m_context) return;
        if (!m_pipelineAdvect) return;
        if (!m_pipelineClearGrid || !m_pipelineP2G || !m_pipelineNormalize || !m_pipelineExtrapolate || !m_pipelineStorePrev || !m_pipelineApplyForces || !m_pipelineEnforceBoundaries || !m_pipelineDivergence || !m_pipelineJacobi || !m_pipelineSubtractGrad || !m_pipelineG2P) return;
        if (!m_particleBuffers[0] || !m_particleBuffers[1]) return;
        if (!m_pipelineDebugReset || !m_pipelineDebugGrid || !m_pipelineDebugParticles) return;
        if (!m_diagBuffer || !m_diagReadback) return;

        dt = std::min(dt, 1.0f / 60.0f);

        {
            glm::ivec3 desired = m_params.flipGridResolution;
            desired = glm::max(desired, glm::ivec3(1));
            desired = glm::clamp(desired, glm::ivec3(16), glm::ivec3(256));
            const glm::uvec3 desiredU = glm::uvec3(desired);
            if (desiredU != m_gridResolution) {
                m_context->waitIdle();
                createGridBuffers();
                updateGridUbo();
                updateDescriptorSets();
            }
        }

        updateBoxUbo();
        updateGridUbo();
        updateSolverUbo(dt);

        VkMemoryBarrier memoryBarrier{};
        memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        const uint32_t wgParticles = (m_numParticles + 255u) / 256u;
        const uint32_t gridN = m_gridResolution.x * m_gridResolution.y * m_gridResolution.z;
        const uint32_t wgGrid = (gridN + 255u) / 256u;

        VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);

        m_pipelineDebugReset->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, 1, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineClearGrid->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineP2G->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineNormalize->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        const int extrapolateIters = 4;
        uint32_t pingpong = 0u;
        for (int it = 0; it < extrapolateIters; ++it) {
            pingpong = static_cast<uint32_t>(it & 1);
            vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &pingpong);
            m_pipelineExtrapolate->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        }

        m_pipelineEnforceBoundaries->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineStorePrev->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineApplyForces->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineEnforceBoundaries->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        for (int it = 0; it < extrapolateIters; ++it) {
            pingpong = static_cast<uint32_t>(it & 1);
            vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &pingpong);
            m_pipelineExtrapolate->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        }

        m_pipelineEnforceBoundaries->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineDivergence->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        const int iterations = std::max(1, m_params.solverIterations) * 2;
        for (int it = 0; it < iterations; ++it) {
            pingpong = static_cast<uint32_t>(it & 1);
            vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &pingpong);
            m_pipelineJacobi->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        }

        const uint32_t finalRead = (iterations & 1) ? 1u : 0u;
        vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &finalRead);
        m_pipelineSubtractGrad->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineEnforceBoundaries->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        for (int it = 0; it < extrapolateIters; ++it) {
            pingpong = static_cast<uint32_t>(it & 1);
            vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &pingpong);
            m_pipelineExtrapolate->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        }

        m_pipelineEnforceBoundaries->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineG2P->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_readIdx = 1 - m_readIdx;

        VkDescriptorSet setAdvect = m_descriptorSets[static_cast<size_t>(m_readIdx)];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &setAdvect, 0, nullptr);
        m_pipelineAdvect->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineDivergence->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &finalRead);
        m_pipelineDebugGrid->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgGrid, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        m_pipelineDebugParticles->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

        VkBufferMemoryBarrier diagBarrier{};
        diagBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        diagBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        diagBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        diagBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        diagBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        diagBarrier.buffer = m_diagBuffer->getBuffer();
        diagBarrier.offset = 0;
        diagBarrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,
                             0,
                             nullptr,
                             1,
                             &diagBarrier,
                             0,
                             nullptr);

        VkBufferCopy diagCopy{};
        diagCopy.srcOffset = 0;
        diagCopy.dstOffset = 0;
        diagCopy.size = sizeof(FlipDiagnosticsGpu);
        vkCmdCopyBuffer(commandBuffer, m_diagBuffer->getBuffer(), m_diagReadback->getBuffer(), 1, &diagCopy);

        m_readIdx = 1 - m_readIdx;
    }

    void setParams(const FluidParams& params) override {
        m_params = params;
        m_params.flipGridResolution = glm::max(m_params.flipGridResolution, glm::ivec3(1));
        m_params.flipGridResolution = glm::clamp(m_params.flipGridResolution, glm::ivec3(16), glm::ivec3(256));

        {
            glm::ivec3 r = m_params.flipGridResolution;
            const uint64_t N = static_cast<uint64_t>(r.x) * static_cast<uint64_t>(r.y) * static_cast<uint64_t>(r.z);
            constexpr uint64_t kMaxWorkGroupsX = 65535ull;
            constexpr uint64_t kLocalSizeX = 256ull;
            constexpr uint64_t kMaxCells1DDispatch = kMaxWorkGroupsX * kLocalSizeX;
            if (N > kMaxCells1DDispatch) {
                const double scale = std::cbrt(static_cast<double>(kMaxCells1DDispatch) / std::max(1.0, static_cast<double>(N)));
                r.x = std::max(16, std::min(256, static_cast<int>(std::floor(static_cast<double>(r.x) * scale))));
                r.y = std::max(16, std::min(256, static_cast<int>(std::floor(static_cast<double>(r.y) * scale))));
                r.z = std::max(16, std::min(256, static_cast<int>(std::floor(static_cast<double>(r.z) * scale))));
                m_params.flipGridResolution = r;
            }
        }
    }

    const FluidParams& getParams() const override { return m_params; }

    VkBuffer getRenderParticleBuffer() const override {
        if (!m_particleBuffers[static_cast<size_t>(m_readIdx)]) return VK_NULL_HANDLE;
        return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer();
    }

    uint32_t getRenderParticleCount() const override { return m_numParticles; }
    uint32_t getRenderParticleStride() const override { return static_cast<uint32_t>(sizeof(PBFParticleGpu)); }

    VkDeviceSize getRenderParticleBufferSize() const override {
        if (m_particleBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getSize();
        }
        return 0;
    }

private:
    void createGridBuffers() {
        if (!m_context) return;
        glm::ivec3 r = m_params.flipGridResolution;
        r = glm::max(r, glm::ivec3(1));
        r = glm::clamp(r, glm::ivec3(16), glm::ivec3(256));
        m_gridResolution = glm::uvec3(r);
        const uint64_t N64 = static_cast<uint64_t>(m_gridResolution.x) * static_cast<uint64_t>(m_gridResolution.y) * static_cast<uint64_t>(m_gridResolution.z);
        const uint32_t N = static_cast<uint32_t>(std::min<uint64_t>(N64, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));

        const VkDeviceSize accumBytes = static_cast<VkDeviceSize>(N) * sizeof(glm::ivec4);
        const VkDeviceSize velBytes = static_cast<VkDeviceSize>(N) * sizeof(glm::vec4);
        const VkDeviceSize scalarBytes = static_cast<VkDeviceSize>(N) * sizeof(float);

        m_gridAccumBuffer = Buffer::createStorageBuffer(*m_context, accumBytes);
        m_gridVelBuffer = Buffer::createStorageBuffer(*m_context, velBytes);
        m_divergenceBuffer = Buffer::createStorageBuffer(*m_context, scalarBytes);
        m_pressure0Buffer = Buffer::createStorageBuffer(*m_context, scalarBytes);
        m_pressure1Buffer = Buffer::createStorageBuffer(*m_context, scalarBytes);
        m_gridVelPrevBuffer = Buffer::createStorageBuffer(*m_context, velBytes);
        m_gridVelExtrapBuffer = Buffer::createStorageBuffer(*m_context, velBytes);
    }

    void createDiagnosticsBuffers() {
        if (!m_context) return;
        const VkDeviceSize bytes = sizeof(FlipDiagnosticsGpu);
        m_diagBuffer = std::make_unique<Buffer>(
            *m_context,
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        );
        m_diagReadback = std::make_unique<Buffer>(
            *m_context,
            bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        );
        m_diagReadback->map();
    }

    void updateGridUbo() {
        if (!m_gridUboBuffer) return;
        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(1e-6f));
        const glm::vec3 cell = extent / glm::vec3(m_gridResolution);

        FlipGridUBO ubo{};
        ubo.gridMin = glm::vec4(bmin, 0.0f);
        ubo.cellSize = glm::vec4(cell, 0.0f);
        ubo.resolution = glm::uvec4(m_gridResolution, 0u);
        m_gridUboBuffer->copyTo(&ubo, sizeof(ubo));
    }

    void updateBoxUbo() {
        if (!m_boxUboBuffer) return;
        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);

        glm::vec3 innerCenter = glm::clamp(m_params.innerBoundsCenter, bmin, bmax);
        uint32_t innerType = static_cast<uint32_t>(std::clamp(m_params.innerBoundsType, 0, 2));
        uint32_t innerAxis = static_cast<uint32_t>(std::clamp(m_params.innerCylinderAxis, 0, 2));

        float innerRadius = std::max(0.0f, m_params.innerBoundsRadius);
        if (innerType == 0u) {
            innerRadius = 0.0f;
        }

        PBFBoxInfoUBO box{};
        box.boxClampX = glm::vec2(bmin.x, bmax.x);
        box.boxClampY = glm::vec2(bmin.y, bmax.y);
        box.boxClampZ = glm::vec2(bmin.z, bmax.z);
        box.clampX_still = box.boxClampX;
        box.clampY_still = box.boxClampY;
        box.clampZ_still = box.boxClampZ;

        if (innerType == 0u) {
            box.innerBoundsCenterRadius = glm::vec4(0.0f);
            box.innerBoundsParams = glm::uvec4(0u);
        } else {
            box.innerBoundsCenterRadius = glm::vec4(innerCenter, innerRadius);
            box.innerBoundsParams = glm::uvec4(innerType, innerAxis, 0u, 0u);
        }
        m_boxUboBuffer->copyTo(&box, sizeof(box));
    }

    void updateSolverUbo(float dt) {
        if (!m_solverUboBuffer) return;
        FlipSolverUBO ubo{};
        ubo.dt = dt;
        ubo.particleRadius = std::max(1e-6f, m_params.particleRadius);
        ubo.numParticles = m_numParticles;
        ubo.gravity = m_params.gravity;
        m_solverUboBuffer->copyTo(&ubo, sizeof(ubo));
    }

    void updateDescriptorSets() {
        if (!m_context) return;
        m_context->waitIdle();
        if (!m_solverUboBuffer || !m_boxUboBuffer || !m_gridUboBuffer) return;
        if (!m_particleBuffers[0] || !m_particleBuffers[1]) return;
        if (!m_gridAccumBuffer || !m_gridVelBuffer || !m_gridVelPrevBuffer || !m_gridVelExtrapBuffer || !m_divergenceBuffer || !m_pressure0Buffer || !m_pressure1Buffer) return;
        if (!m_diagBuffer) return;

        VkDescriptorBufferInfo solverInfo{};
        solverInfo.buffer = m_solverUboBuffer->getBuffer();
        solverInfo.offset = 0;
        solverInfo.range = sizeof(FlipSolverUBO);

        VkDescriptorBufferInfo boxInfo{};
        boxInfo.buffer = m_boxUboBuffer->getBuffer();
        boxInfo.offset = 0;
        boxInfo.range = sizeof(PBFBoxInfoUBO);

        VkDescriptorBufferInfo gridInfo{};
        gridInfo.buffer = m_gridUboBuffer->getBuffer();
        gridInfo.offset = 0;
        gridInfo.range = sizeof(FlipGridUBO);

        VkDescriptorBufferInfo accumInfo{};
        accumInfo.buffer = m_gridAccumBuffer->getBuffer();
        accumInfo.offset = 0;
        accumInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo velInfo{};
        velInfo.buffer = m_gridVelBuffer->getBuffer();
        velInfo.offset = 0;
        velInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo velPrevInfo{};
        velPrevInfo.buffer = m_gridVelPrevBuffer->getBuffer();
        velPrevInfo.offset = 0;
        velPrevInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo velExtrapInfo{};
        velExtrapInfo.buffer = m_gridVelExtrapBuffer->getBuffer();
        velExtrapInfo.offset = 0;
        velExtrapInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo divInfo{};
        divInfo.buffer = m_divergenceBuffer->getBuffer();
        divInfo.offset = 0;
        divInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo p0Info{};
        p0Info.buffer = m_pressure0Buffer->getBuffer();
        p0Info.offset = 0;
        p0Info.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo p1Info{};
        p1Info.buffer = m_pressure1Buffer->getBuffer();
        p1Info.offset = 0;
        p1Info.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo diagInfo{};
        diagInfo.buffer = m_diagBuffer->getBuffer();
        diagInfo.offset = 0;
        diagInfo.range = VK_WHOLE_SIZE;

        for (int readIdx = 0; readIdx < 2; readIdx++) {
            VkDescriptorBufferInfo particleIn{};
            particleIn.buffer = m_particleBuffers[static_cast<size_t>(readIdx)]->getBuffer();
            particleIn.offset = 0;
            particleIn.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo particleOut{};
            particleOut.buffer = m_particleBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
            particleOut.offset = 0;
            particleOut.range = VK_WHOLE_SIZE;

            std::array<VkWriteDescriptorSet, 13> writes{};

            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[0].dstBinding = 0;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[0].descriptorCount = 1;
            writes[0].pBufferInfo = &solverInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[1].dstBinding = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[1].descriptorCount = 1;
            writes[1].pBufferInfo = &particleIn;

            writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[2].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[2].dstBinding = 2;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[2].descriptorCount = 1;
            writes[2].pBufferInfo = &particleOut;

            writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[3].dstBinding = 3;
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[3].descriptorCount = 1;
            writes[3].pBufferInfo = &boxInfo;

            writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[4].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[4].dstBinding = 4;
            writes[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[4].descriptorCount = 1;
            writes[4].pBufferInfo = &gridInfo;

            writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[5].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[5].dstBinding = 5;
            writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[5].descriptorCount = 1;
            writes[5].pBufferInfo = &accumInfo;

            writes[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[6].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[6].dstBinding = 6;
            writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[6].descriptorCount = 1;
            writes[6].pBufferInfo = &velInfo;

            writes[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[7].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[7].dstBinding = 7;
            writes[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[7].descriptorCount = 1;
            writes[7].pBufferInfo = &divInfo;

            writes[8].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[8].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[8].dstBinding = 8;
            writes[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[8].descriptorCount = 1;
            writes[8].pBufferInfo = &p0Info;

            writes[9].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[9].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[9].dstBinding = 9;
            writes[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[9].descriptorCount = 1;
            writes[9].pBufferInfo = &p1Info;

            writes[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[10].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[10].dstBinding = 10;
            writes[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[10].descriptorCount = 1;
            writes[10].pBufferInfo = &velPrevInfo;

            writes[11].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[11].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[11].dstBinding = 11;
            writes[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[11].descriptorCount = 1;
            writes[11].pBufferInfo = &velExtrapInfo;

            writes[12].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[12].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[12].dstBinding = 12;
            writes[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[12].descriptorCount = 1;
            writes[12].pBufferInfo = &diagInfo;

            vkUpdateDescriptorSets(m_context->getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    void buildInitialParticles() {
        m_maxParticles = std::max(1, m_params.maxParticles);
        m_initParticles.clear();
        m_initParticles.resize(static_cast<size_t>(m_maxParticles));

        const float pr = std::max(1e-6f, m_params.particleRadius);
        const float diam = 2.0f * pr;

        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 margin = glm::vec3(2.0f * pr);
        const glm::vec3 safeMin = bmin + margin;
        const glm::vec3 safeMax = glm::max(bmax - margin, safeMin);

        const glm::vec3 safeExtent = glm::max(safeMax - safeMin, glm::vec3(1e-6f));
        const glm::vec3 fillMin = glm::clamp(safeMin + safeExtent * glm::vec3(0.05f, 0.05f, 0.05f), safeMin, safeMax);
        const glm::vec3 fillMax = glm::clamp(safeMin + safeExtent * glm::vec3(0.65f, 0.85f, 0.65f), fillMin, safeMax);

        const float xStep = diam;
        const float zStep = diam * 0.8660254037844386f;
        const float yStep = diam * 0.8164965809277260f;
        const float layerZShift = zStep / 3.0f;

        const uint32_t maxP = static_cast<uint32_t>(m_maxParticles);
        uint32_t count = 0;
        for (uint32_t layer = 0; count < maxP; ++layer) {
            const float y = fillMin.y + static_cast<float>(layer) * yStep;
            if (y > fillMax.y) break;

            const float zBase = fillMin.z + ((layer & 1u) ? layerZShift : 0.0f);
            for (uint32_t row = 0; count < maxP; ++row) {
                const float z = zBase + static_cast<float>(row) * zStep;
                if (z > fillMax.z) break;

                const float xBase = fillMin.x + ((row & 1u) ? (0.5f * diam) : 0.0f) + ((layer & 1u) ? (0.5f * diam) : 0.0f);
                for (uint32_t col = 0; count < maxP; ++col) {
                    const float x = xBase + static_cast<float>(col) * xStep;
                    if (x > fillMax.x) break;

                    const glm::vec3 p(x, y, z);
                    m_initParticles[count].Location = glm::vec4(p, 0.0f);
                    m_initParticles[count].Velocity = glm::vec4(0.0f);
                    m_initParticles[count].DeltaLocation = glm::vec4(0.0f);
                    m_initParticles[count].TmpVelocity = glm::vec4(0.0f);
                    count++;
                }
            }
        }

        m_numParticles = std::max(1u, std::min(count, maxP));
    }

    void uploadInitialParticles() {
        if (!m_context) return;
        if (!m_particleBuffers[0] || !m_particleBuffers[1]) return;
        if (m_initParticles.empty()) return;

        const VkDeviceSize bytes = static_cast<VkDeviceSize>(m_maxParticles) * sizeof(PBFParticleGpu);

        m_context->waitIdle();
        auto staging = Buffer::createStagingBuffer(*m_context, bytes, m_initParticles.data());
        VkCommandBuffer commandBuffer = m_context->beginSingleTimeCommands();

        VkBufferMemoryBarrier preCopy[2]{};
        for (int bi = 0; bi < 2; ++bi) {
            preCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            preCopy[bi].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            preCopy[bi].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            preCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            preCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            preCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
            preCopy[bi].offset = 0;
            preCopy[bi].size = VK_WHOLE_SIZE;
        }
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            nullptr,
            2,
            preCopy,
            0,
            nullptr
        );

        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = 0;
        region.size = bytes;
        vkCmdCopyBuffer(commandBuffer, staging->getBuffer(), m_particleBuffers[0]->getBuffer(), 1, &region);
        vkCmdCopyBuffer(commandBuffer, staging->getBuffer(), m_particleBuffers[1]->getBuffer(), 1, &region);

        VkBufferMemoryBarrier postCopy[2]{};
        for (int bi = 0; bi < 2; ++bi) {
            postCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            postCopy[bi].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            postCopy[bi].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            postCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            postCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
            postCopy[bi].offset = 0;
            postCopy[bi].size = VK_WHOLE_SIZE;
        }
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            nullptr,
            2,
            postCopy,
            0,
            nullptr
        );

        m_context->endSingleTimeCommands(commandBuffer);
    }

    FluidParams m_params{};

    bool m_initialized = false;
    float m_time = 0.0f;
    VulkanContext* m_context = nullptr;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};
    int m_readIdx = 0;

    std::unique_ptr<Buffer> m_solverUboBuffer;
    std::unique_ptr<Buffer> m_boxUboBuffer;
    std::unique_ptr<Buffer> m_gridUboBuffer;

    glm::uvec3 m_gridResolution{64u, 64u, 64u};
    std::unique_ptr<Buffer> m_gridAccumBuffer;
    std::unique_ptr<Buffer> m_gridVelBuffer;
    std::unique_ptr<Buffer> m_gridVelPrevBuffer;
    std::unique_ptr<Buffer> m_gridVelExtrapBuffer;
    std::unique_ptr<Buffer> m_divergenceBuffer;
    std::unique_ptr<Buffer> m_pressure0Buffer;
    std::unique_ptr<Buffer> m_pressure1Buffer;

    std::unique_ptr<Buffer> m_diagBuffer;
    std::unique_ptr<Buffer> m_diagReadback;

    std::array<std::unique_ptr<Buffer>, 2> m_particleBuffers;
    std::unique_ptr<ComputePipeline> m_pipelineAdvect;

    std::unique_ptr<ComputePipeline> m_pipelineClearGrid;
    std::unique_ptr<ComputePipeline> m_pipelineP2G;
    std::unique_ptr<ComputePipeline> m_pipelineNormalize;
    std::unique_ptr<ComputePipeline> m_pipelineExtrapolate;
    std::unique_ptr<ComputePipeline> m_pipelineStorePrev;
    std::unique_ptr<ComputePipeline> m_pipelineApplyForces;
    std::unique_ptr<ComputePipeline> m_pipelineEnforceBoundaries;
    std::unique_ptr<ComputePipeline> m_pipelineDivergence;
    std::unique_ptr<ComputePipeline> m_pipelineJacobi;
    std::unique_ptr<ComputePipeline> m_pipelineSubtractGrad;
    std::unique_ptr<ComputePipeline> m_pipelineG2P;

    std::unique_ptr<ComputePipeline> m_pipelineDebugReset;
    std::unique_ptr<ComputePipeline> m_pipelineDebugGrid;
    std::unique_ptr<ComputePipeline> m_pipelineDebugParticles;

    int m_maxParticles = 1;
    uint32_t m_numParticles = 1;
    std::vector<PBFParticleGpu> m_initParticles;
};

 class WCSPHFluidSolver final : public IFluidSolver {
 public:
     const char* name() const override { return "WCSPH"; }

     void init(VulkanContext& context) override;
     void reset() override { m_time = 0.0f; }
     void step(float dt) override { m_time += dt; }
     void record(VkCommandBuffer commandBuffer, float dt) override;
     void setParams(const FluidParams& params) override;
     const FluidParams& getParams() const override { return m_params; }
     void resetEmitter() override;

     VkBuffer getRenderParticleBuffer() const override;
     uint32_t getRenderParticleCount() const override { return m_numParticles; }
     uint32_t getRenderParticleStride() const override { return static_cast<uint32_t>(sizeof(PBFParticleGpu)); }
     VkDeviceSize getRenderParticleBufferSize() const override;
     uint32_t getGhostParticleCount() const override { return m_numGhostParticles; }

     ~WCSPHFluidSolver() override;

 private:
     void cleanup();
     void updateBoxUbo();
     void updateSpatialHashGrid();
     void updateDescriptorSets();

     void ensureGhostUploadBuffer(VkDeviceSize bytes) {
         if (!m_context) return;
         if (bytes == 0) return;
         if (m_ghostUploadBuffer && m_ghostUploadBuffer->getSize() >= bytes) return;

         m_ghostUploadBuffer = std::make_unique<Buffer>(
             *m_context,
             bytes,
             VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
         );
         m_ghostUploadBuffer->map();
     }

     void rebuildGhostParticles(const glm::vec3& bmin, const glm::vec3& bmax, float pr, uint32_t layers, uint32_t maxCount) {
         m_cachedGhostParticles.clear();
         if (layers == 0u || maxCount == 0u) return;

         const float diam = 2.0f * std::max(1e-6f, pr);
         const glm::vec3 bbMin = glm::min(bmin, bmax);
         const glm::vec3 bbMax = glm::max(bmin, bmax);

         for (uint32_t l = 0u; l < layers; ++l) {
             const float off = (static_cast<float>(l) + 1.0f) * diam;
             const float x0 = bbMin.x - off;
             const float x1 = bbMax.x + off;
             const float y0 = bbMin.y - off;
             const float y1 = bbMax.y + off;
             const float z0 = bbMin.z - off;
             const float z1 = bbMax.z + off;

             for (float y = y0; y <= y1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); y += diam) {
                 for (float z = z0; z <= z1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); z += diam) {
                     PBFParticleGpu p{};
                     p.Location = glm::vec4(x0, y, z, 0.0f);
                     m_cachedGhostParticles.push_back(p);
                     if (m_cachedGhostParticles.size() >= static_cast<size_t>(maxCount)) break;
                     p.Location = glm::vec4(x1, y, z, 0.0f);
                     m_cachedGhostParticles.push_back(p);
                 }
             }

             for (float x = x0; x <= x1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); x += diam) {
                 for (float z = z0; z <= z1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); z += diam) {
                     PBFParticleGpu p{};
                     p.Location = glm::vec4(x, y0, z, 0.0f);
                     m_cachedGhostParticles.push_back(p);
                     if (m_cachedGhostParticles.size() >= static_cast<size_t>(maxCount)) break;
                     p.Location = glm::vec4(x, y1, z, 0.0f);
                     m_cachedGhostParticles.push_back(p);
                 }
             }

             for (float x = x0; x <= x1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); x += diam) {
                 for (float y = y0; y <= y1 + 1e-6f && m_cachedGhostParticles.size() < static_cast<size_t>(maxCount); y += diam) {
                     PBFParticleGpu p{};
                     p.Location = glm::vec4(x, y, z0, 0.0f);
                     m_cachedGhostParticles.push_back(p);
                     if (m_cachedGhostParticles.size() >= static_cast<size_t>(maxCount)) break;
                     p.Location = glm::vec4(x, y, z1, 0.0f);
                     m_cachedGhostParticles.push_back(p);
                 }
             }

             if (m_cachedGhostParticles.size() >= static_cast<size_t>(maxCount)) break;
         }
     }

     FluidParams m_params{};

     bool m_initialized = false;
     float m_time = 0.0f;
     VulkanContext* m_context = nullptr;
     VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
     VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
     VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
     std::array<VkDescriptorSet, 2> m_descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};
     int m_readIdx = 0;

     std::unique_ptr<Buffer> m_solverUboBuffer;
     std::unique_ptr<Buffer> m_boxUboBuffer;
     std::unique_ptr<Buffer> m_wcsphParamsUboBuffer;

     std::array<std::unique_ptr<Buffer>, 2> m_particleBuffers;
     std::array<std::unique_ptr<Buffer>, 2> m_foamBuffers;
     std::unique_ptr<Buffer> m_foamArgs;
     uint32_t m_foamMaxParticles = 0;

     std::unique_ptr<Buffer> m_cellInfo;
     std::unique_ptr<Buffer> m_neighborCount;
     std::unique_ptr<Buffer> m_neighborCpyCount;
     std::unique_ptr<Buffer> m_particleInCell;
     std::unique_ptr<Buffer> m_cellOffset;
     std::unique_ptr<Buffer> m_sortedParticleIndices;

     std::unique_ptr<Buffer> m_wcsphPressure;
     std::unique_ptr<Buffer> m_wcsphExternalForce;

     std::unique_ptr<Buffer> m_ghostUploadBuffer;
     std::vector<PBFParticleGpu> m_cachedGhostParticles;
     bool m_cachedGhostValid = false;
     uint32_t m_cachedGhostLayers = 0u;
     uint32_t m_cachedGhostMaxAllowed = 0u;
     glm::vec3 m_cachedGhostBoundsMin{0.0f};
     glm::vec3 m_cachedGhostBoundsMax{0.0f};
     float m_cachedGhostParticleRadius = 0.0f;

     int m_maxParticles = 1;
     uint32_t m_numFluidParticles = 1;
     uint32_t m_numGhostParticles = 0;
     uint32_t m_numParticles = 1;
     uint32_t m_gridCount = 1;
     float m_spaceSize = 0.0f;

     int32_t m_injectSeed = 1;
     float m_emitterCarry = 0.0f;

     std::unique_ptr<ComputePipeline> m_pipelinePrepare;
     std::unique_ptr<ComputePipeline> m_pipelineDensityPressure;
     std::unique_ptr<ComputePipeline> m_pipelinePressureForce;
     std::unique_ptr<ComputePipeline> m_pipelineIntegrate;

     std::unique_ptr<ComputePipeline> m_pipelineResetGrid;
     std::unique_ptr<ComputePipeline> m_pipelinePartition;
     std::unique_ptr<ComputePipeline> m_pipelineMergeSort1;
     std::unique_ptr<ComputePipeline> m_pipelineMergeSort2;
     std::unique_ptr<ComputePipeline> m_pipelineMergeSortAll;
     std::unique_ptr<ComputePipeline> m_pipelineIndexMapped;
 };

 WCSPHFluidSolver::~WCSPHFluidSolver() {
     if (!m_context) return;
     m_context->waitIdle();
     cleanup();
 }

 void WCSPHFluidSolver::resetEmitter() {
     m_emitterCarry = 0.0f;
     m_injectSeed = 1;
 }

 void WCSPHFluidSolver::setParams(const FluidParams& params) {
     m_params = params;
     m_params.enableFoam = false;
     if (m_initialized) {
         updateBoxUbo();
         updateSpatialHashGrid();
     }
 }

 VkBuffer WCSPHFluidSolver::getRenderParticleBuffer() const {
     if (m_particleBuffers[static_cast<size_t>(m_readIdx)]) {
         return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer();
     }
     return VK_NULL_HANDLE;
 }

 VkDeviceSize WCSPHFluidSolver::getRenderParticleBufferSize() const {
     if (m_particleBuffers[static_cast<size_t>(m_readIdx)]) {
         return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getSize();
     }
     return 0;
 }

 void WCSPHFluidSolver::cleanup() {
     m_pipelineIndexMapped.reset();
     m_pipelineMergeSortAll.reset();
     m_pipelineMergeSort2.reset();
     m_pipelineMergeSort1.reset();
     m_pipelinePartition.reset();
     m_pipelineResetGrid.reset();

     m_pipelineIntegrate.reset();
     m_pipelinePressureForce.reset();
     m_pipelineDensityPressure.reset();
     m_pipelinePrepare.reset();

     m_wcsphExternalForce.reset();
     m_wcsphPressure.reset();

     m_ghostUploadBuffer.reset();
     m_cachedGhostParticles.clear();
     m_cachedGhostValid = false;
     m_cachedGhostLayers = 0u;
     m_cachedGhostMaxAllowed = 0u;
     m_cachedGhostParticleRadius = 0.0f;

     m_sortedParticleIndices.reset();
     m_cellInfo.reset();
     m_particleInCell.reset();
     m_neighborCpyCount.reset();
     m_neighborCount.reset();
     m_cellOffset.reset();

     m_particleBuffers = {};

     m_foamArgs.reset();
     m_foamBuffers = {};

     m_wcsphParamsUboBuffer.reset();
     m_boxUboBuffer.reset();
     m_solverUboBuffer.reset();

     if (m_context) {
         VkDevice device = m_context->getDevice();
         if (m_pipelineLayout != VK_NULL_HANDLE) {
             vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
             m_pipelineLayout = VK_NULL_HANDLE;
         }
         if (m_descriptorSetLayout != VK_NULL_HANDLE) {
             vkDestroyDescriptorSetLayout(device, m_descriptorSetLayout, nullptr);
             m_descriptorSetLayout = VK_NULL_HANDLE;
         }
         if (m_descriptorPool != VK_NULL_HANDLE) {
             vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
             m_descriptorPool = VK_NULL_HANDLE;
         }
     }

     m_descriptorSets = {VK_NULL_HANDLE, VK_NULL_HANDLE};
     m_readIdx = 0;
     m_initialized = false;
 }

 void WCSPHFluidSolver::updateBoxUbo() {
     if (!m_boxUboBuffer) return;
     const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
     const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);

     glm::vec3 innerCenter = glm::clamp(m_params.innerBoundsCenter, bmin, bmax);
     uint32_t innerType = static_cast<uint32_t>(std::clamp(m_params.innerBoundsType, 0, 2));
     uint32_t innerAxis = static_cast<uint32_t>(std::clamp(m_params.innerCylinderAxis, 0, 2));

     float innerRadius = std::max(0.0f, m_params.innerBoundsRadius);
     if (innerType == 0u) {
         innerRadius = 0.0f;
     }

     PBFBoxInfoUBO box{};
     box.boxClampX = glm::vec2(bmin.x, bmax.x);
     box.boxClampY = glm::vec2(bmin.y, bmax.y);
     box.boxClampZ = glm::vec2(bmin.z, bmax.z);
     box.clampX_still = box.boxClampX;
     box.clampY_still = box.boxClampY;
     box.clampZ_still = box.boxClampZ;

     if (innerType == 0u) {
         box.innerBoundsCenterRadius = glm::vec4(0.0f);
         box.innerBoundsParams = glm::uvec4(0u);
     } else {
         box.innerBoundsCenterRadius = glm::vec4(innerCenter, innerRadius);
         box.innerBoundsParams = glm::uvec4(innerType, innerAxis, 0u, 0u);
     }
     m_boxUboBuffer->copyTo(&box, sizeof(box));
     m_boxUboBuffer->flush(VK_WHOLE_SIZE);
 }

 void WCSPHFluidSolver::updateSpatialHashGrid() {
     if (!m_context) return;
     if (!m_solverUboBuffer || !m_boxUboBuffer) return;

     const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
     const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
     const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(1e-6f));
     const float maxExtent = std::max(extent.x, std::max(extent.y, extent.z));

     const float desiredSpaceSize = std::min(PBF_SPACE_SIZE, std::max(0.2f, maxExtent));
     const uint32_t gridCount1D = static_cast<uint32_t>(static_cast<int>(desiredSpaceSize / GRID_CELL_SIZE) + 8);
     const uint32_t desiredGridCount = gridCount1D * gridCount1D * gridCount1D;

     if (desiredGridCount == m_gridCount && std::abs(desiredSpaceSize - m_spaceSize) < 1e-6f &&
         m_cellOffset && m_neighborCount && m_neighborCpyCount && m_cellInfo && m_particleInCell && m_sortedParticleIndices) {
         return;
     }

     m_spaceSize = desiredSpaceSize;
     m_gridCount = std::max(1u, desiredGridCount);

     const VkDeviceSize cellBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(m_gridCount);
     const VkDeviceSize particleUIntBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(m_maxParticles);

     m_cellOffset = Buffer::createStorageBuffer(*m_context, cellBytes);
     m_neighborCount = Buffer::createStorageBuffer(*m_context, cellBytes);
     m_neighborCpyCount = Buffer::createStorageBuffer(*m_context, cellBytes);

     m_cellInfo = Buffer::createStorageBuffer(*m_context, particleUIntBytes);
     m_particleInCell = Buffer::createStorageBuffer(*m_context, particleUIntBytes);
     m_sortedParticleIndices = Buffer::createStorageBuffer(*m_context, particleUIntBytes);

     updateDescriptorSets();
 }

 void WCSPHFluidSolver::updateDescriptorSets() {
     if (!m_context) return;
     if (!m_solverUboBuffer || !m_boxUboBuffer || !m_wcsphParamsUboBuffer) return;
     if (!m_cellInfo || !m_neighborCount || !m_neighborCpyCount || !m_particleInCell || !m_cellOffset || !m_sortedParticleIndices) return;
     if (!m_particleBuffers[0] || !m_particleBuffers[1]) return;
     if (!m_foamBuffers[0] || !m_foamBuffers[1] || !m_foamArgs) return;
     if (!m_wcsphPressure || !m_wcsphExternalForce) return;

     VkDescriptorBufferInfo solverInfo{};
     solverInfo.buffer = m_solverUboBuffer->getBuffer();
     solverInfo.offset = 0;
     solverInfo.range = sizeof(PBFSolverUBO);

     VkDescriptorBufferInfo boxInfo{};
     boxInfo.buffer = m_boxUboBuffer->getBuffer();
     boxInfo.offset = 0;
     boxInfo.range = sizeof(PBFBoxInfoUBO);

     VkDescriptorBufferInfo wcsphParamsInfo{};
     wcsphParamsInfo.buffer = m_wcsphParamsUboBuffer->getBuffer();
     wcsphParamsInfo.offset = 0;
     wcsphParamsInfo.range = sizeof(WCSPHParamsUBO);

     VkDescriptorBufferInfo cellInfo{};
     cellInfo.buffer = m_cellInfo->getBuffer();
     cellInfo.offset = 0;
     cellInfo.range = VK_WHOLE_SIZE;

     VkDescriptorBufferInfo ngbrCntInfo{};
     ngbrCntInfo.buffer = m_neighborCount->getBuffer();
     ngbrCntInfo.offset = 0;
     ngbrCntInfo.range = VK_WHOLE_SIZE;

     VkDescriptorBufferInfo ngbrCpyInfo{};
     ngbrCpyInfo.buffer = m_neighborCpyCount->getBuffer();
     ngbrCpyInfo.offset = 0;
     ngbrCpyInfo.range = VK_WHOLE_SIZE;

     VkDescriptorBufferInfo particleInCellInfo{};
     particleInCellInfo.buffer = m_particleInCell->getBuffer();
     particleInCellInfo.offset = 0;
     particleInCellInfo.range = VK_WHOLE_SIZE;

     VkDescriptorBufferInfo cellOffsetInfo{};
     cellOffsetInfo.buffer = m_cellOffset->getBuffer();
     cellOffsetInfo.offset = 0;
     cellOffsetInfo.range = VK_WHOLE_SIZE;

     VkDescriptorBufferInfo sortedInfo{};
     sortedInfo.buffer = m_sortedParticleIndices->getBuffer();
     sortedInfo.offset = 0;
     sortedInfo.range = VK_WHOLE_SIZE;

     VkDescriptorBufferInfo foamArgsInfo{};
     foamArgsInfo.buffer = m_foamArgs->getBuffer();
     foamArgsInfo.offset = 0;
     foamArgsInfo.range = VK_WHOLE_SIZE;

     VkDescriptorBufferInfo pressureInfo{};
     pressureInfo.buffer = m_wcsphPressure->getBuffer();
     pressureInfo.offset = 0;
     pressureInfo.range = VK_WHOLE_SIZE;

     VkDescriptorBufferInfo externalInfo{};
     externalInfo.buffer = m_wcsphExternalForce->getBuffer();
     externalInfo.offset = 0;
     externalInfo.range = VK_WHOLE_SIZE;

     for (int readIdx = 0; readIdx < 2; readIdx++) {
         VkDescriptorBufferInfo particleIn{};
         particleIn.buffer = m_particleBuffers[static_cast<size_t>(readIdx)]->getBuffer();
         particleIn.offset = 0;
         particleIn.range = VK_WHOLE_SIZE;

         VkDescriptorBufferInfo particleOut{};
         particleOut.buffer = m_particleBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
         particleOut.offset = 0;
         particleOut.range = VK_WHOLE_SIZE;

         VkDescriptorBufferInfo foamIn{};
         foamIn.buffer = m_foamBuffers[static_cast<size_t>(readIdx)]->getBuffer();
         foamIn.offset = 0;
         foamIn.range = VK_WHOLE_SIZE;

         VkDescriptorBufferInfo foamOut{};
         foamOut.buffer = m_foamBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
         foamOut.offset = 0;
         foamOut.range = VK_WHOLE_SIZE;

         std::array<VkWriteDescriptorSet, 16> writes{};

         writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[0].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[0].dstBinding = 0;
         writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
         writes[0].descriptorCount = 1;
         writes[0].pBufferInfo = &solverInfo;

         writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[1].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[1].dstBinding = 1;
         writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[1].descriptorCount = 1;
         writes[1].pBufferInfo = &particleIn;

         writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[2].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[2].dstBinding = 2;
         writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[2].descriptorCount = 1;
         writes[2].pBufferInfo = &particleOut;

         writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[3].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[3].dstBinding = 3;
         writes[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
         writes[3].descriptorCount = 1;
         writes[3].pBufferInfo = &boxInfo;

         writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[4].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[4].dstBinding = 4;
         writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[4].descriptorCount = 1;
         writes[4].pBufferInfo = &cellInfo;

         writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[5].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[5].dstBinding = 5;
         writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[5].descriptorCount = 1;
         writes[5].pBufferInfo = &ngbrCntInfo;

         writes[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[6].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[6].dstBinding = 6;
         writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[6].descriptorCount = 1;
         writes[6].pBufferInfo = &ngbrCpyInfo;

         writes[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[7].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[7].dstBinding = 7;
         writes[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[7].descriptorCount = 1;
         writes[7].pBufferInfo = &particleInCellInfo;

         writes[8].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[8].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[8].dstBinding = 8;
         writes[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[8].descriptorCount = 1;
         writes[8].pBufferInfo = &cellOffsetInfo;

         writes[9].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[9].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[9].dstBinding = 9;
         writes[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[9].descriptorCount = 1;
         writes[9].pBufferInfo = &sortedInfo;

         writes[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[10].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[10].dstBinding = 10;
         writes[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[10].descriptorCount = 1;
         writes[10].pBufferInfo = &foamIn;

         writes[11].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[11].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[11].dstBinding = 11;
         writes[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[11].descriptorCount = 1;
         writes[11].pBufferInfo = &foamOut;

         writes[12].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[12].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[12].dstBinding = 12;
         writes[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[12].descriptorCount = 1;
         writes[12].pBufferInfo = &foamArgsInfo;

         writes[13].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[13].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[13].dstBinding = 16;
         writes[13].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[13].descriptorCount = 1;
         writes[13].pBufferInfo = &pressureInfo;

         writes[14].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[14].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[14].dstBinding = 18;
         writes[14].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         writes[14].descriptorCount = 1;
         writes[14].pBufferInfo = &externalInfo;

         writes[15].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         writes[15].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
         writes[15].dstBinding = 22;
         writes[15].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
         writes[15].descriptorCount = 1;
         writes[15].pBufferInfo = &wcsphParamsInfo;

         vkUpdateDescriptorSets(m_context->getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
     }
 }

 void WCSPHFluidSolver::init(VulkanContext& context) {
     if (m_initialized) return;

     m_context = &context;

     VkDescriptorPoolSize poolSizes[2]{};
     poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
     poolSizes[0].descriptorCount = 12;
     poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
     poolSizes[1].descriptorCount = 96;

     VkDescriptorPoolCreateInfo poolInfo{};
     poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
     poolInfo.poolSizeCount = 2;
     poolInfo.pPoolSizes = poolSizes;
     poolInfo.maxSets = 2;
     VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

     std::vector<VkDescriptorSetLayoutBinding> bindings;
     bindings.reserve(16);

     VkDescriptorSetLayoutBinding b0{};
     b0.binding = 0;
     b0.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
     b0.descriptorCount = 1;
     b0.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
     bindings.push_back(b0);

     for (uint32_t i = 1; i <= 2; ++i) {
         VkDescriptorSetLayoutBinding b{};
         b.binding = i;
         b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         b.descriptorCount = 1;
         b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
         bindings.push_back(b);
     }

     VkDescriptorSetLayoutBinding b3{};
     b3.binding = 3;
     b3.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
     b3.descriptorCount = 1;
     b3.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
     bindings.push_back(b3);

     for (uint32_t i = 4; i <= 12; ++i) {
         VkDescriptorSetLayoutBinding b{};
         b.binding = i;
         b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         b.descriptorCount = 1;
         b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
         bindings.push_back(b);
     }

     VkDescriptorSetLayoutBinding b16{};
     b16.binding = 16;
     b16.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
     b16.descriptorCount = 1;
     b16.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
     bindings.push_back(b16);

     VkDescriptorSetLayoutBinding b18{};
     b18.binding = 18;
     b18.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
     b18.descriptorCount = 1;
     b18.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
     bindings.push_back(b18);

     VkDescriptorSetLayoutBinding b22{};
     b22.binding = 22;
     b22.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
     b22.descriptorCount = 1;
     b22.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
     bindings.push_back(b22);

     VkDescriptorSetLayoutCreateInfo layoutInfo{};
     layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
     layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
     layoutInfo.pBindings = bindings.data();
     VK_CHECK(vkCreateDescriptorSetLayout(context.getDevice(), &layoutInfo, nullptr, &m_descriptorSetLayout));

     VkPushConstantRange pushConstantRange{};
     pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
     pushConstantRange.offset = 0;
     pushConstantRange.size = sizeof(int32_t);

     VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
     pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
     pipelineLayoutInfo.setLayoutCount = 1;
     pipelineLayoutInfo.pSetLayouts = &m_descriptorSetLayout;
     pipelineLayoutInfo.pushConstantRangeCount = 1;
     pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
     VK_CHECK(vkCreatePipelineLayout(context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));

     VkDescriptorSetAllocateInfo allocInfo{};
     allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
     allocInfo.descriptorPool = m_descriptorPool;
     allocInfo.descriptorSetCount = static_cast<uint32_t>(m_descriptorSets.size());
     std::array<VkDescriptorSetLayout, 2> layouts{m_descriptorSetLayout, m_descriptorSetLayout};
     allocInfo.pSetLayouts = layouts.data();
     VK_CHECK(vkAllocateDescriptorSets(context.getDevice(), &allocInfo, m_descriptorSets.data()));

     m_solverUboBuffer = Buffer::createUniformBuffer(context, sizeof(PBFSolverUBO));
     m_solverUboBuffer->map();
     m_boxUboBuffer = Buffer::createUniformBuffer(context, sizeof(PBFBoxInfoUBO));
     m_boxUboBuffer->map();
     m_wcsphParamsUboBuffer = Buffer::createUniformBuffer(context, sizeof(WCSPHParamsUBO));
     m_wcsphParamsUboBuffer->map();

     m_maxParticles = std::max(1, m_params.maxParticles);

     {
         const float pr = std::max(1e-6f, m_params.particleRadius);
         const float diam = 2.0f * pr;
         std::vector<PBFParticleGpu> initParticles;
         initParticles.resize(static_cast<size_t>(m_maxParticles));

         const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
         const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
         const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(1e-6f));
         const glm::vec3 margin = glm::max(glm::vec3(3.0f * diam), 0.08f * extent);
         const glm::vec3 start = bmin + margin;
         const glm::vec3 end = glm::max(bmax - margin, start + glm::vec3(diam));

         auto hash32 = [](uint32_t v) -> uint32_t {
             v ^= v >> 16;
             v *= 0x7feb352du;
             v ^= v >> 15;
             v *= 0x846ca68bu;
             v ^= v >> 16;
             return v;
         };
         auto rand01 = [&](uint32_t v) -> float {
             return static_cast<float>(hash32(v) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
         };
         const float jitter = 0.15f * pr;

         uint32_t count = 0;
         for (float x = start.x; x <= end.x && count < static_cast<uint32_t>(m_maxParticles); x += diam) {
             for (float z = start.z; z <= end.z && count < static_cast<uint32_t>(m_maxParticles); z += diam) {
                 for (float y = start.y; y <= end.y && count < static_cast<uint32_t>(m_maxParticles); y += diam) {
                     const uint32_t idx = count;
                     const float jx = (rand01(idx * 3u + 0u) - 0.5f) * 2.0f * jitter;
                     const float jy = (rand01(idx * 3u + 1u) - 0.5f) * 2.0f * (0.25f * jitter);
                     const float jz = (rand01(idx * 3u + 2u) - 0.5f) * 2.0f * jitter;
                     glm::vec3 p = glm::vec3(x, y, z) + glm::vec3(jx, jy, jz);
                     p = glm::clamp(p, start, end);
                     initParticles[count].Location = glm::vec4(p, 0.0f);
                     initParticles[count].Velocity = glm::vec4(0.0f);
                     initParticles[count].DeltaLocation = glm::vec4(0.0f);
                     initParticles[count].TmpVelocity = glm::vec4(0.0f);
                     count++;
                 }
             }
         }

         const uint32_t cap = static_cast<uint32_t>(std::max(1, m_maxParticles));
         const uint32_t initialTarget = std::max(1u, cap / 2u);
         m_numFluidParticles = std::max(1u, std::min(count, initialTarget));
         m_numGhostParticles = 0u;
         m_numParticles = m_numFluidParticles;

         m_cachedGhostParticles.clear();
         m_cachedGhostValid = false;
         m_cachedGhostLayers = 0u;
         m_cachedGhostMaxAllowed = 0u;
         m_cachedGhostParticleRadius = 0.0f;

         const VkDeviceSize particleBytes = sizeof(PBFParticleGpu) * static_cast<VkDeviceSize>(m_maxParticles);
         m_particleBuffers[0] = Buffer::createVertexBuffer(context, particleBytes, initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
         m_particleBuffers[1] = Buffer::createVertexBuffer(context, particleBytes, initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
     }

     {
         m_foamMaxParticles = 1u;

         struct FoamParticleGpu {
             alignas(16) glm::vec4 Location;
             alignas(16) glm::vec4 Velocity;
         };

         std::vector<FoamParticleGpu> initFoam;
         initFoam.resize(static_cast<size_t>(m_foamMaxParticles));
         for (auto& p : initFoam) {
             p.Location = glm::vec4(0.0f, -1e9f, 0.0f, 0.0f);
             p.Velocity = glm::vec4(0.0f);
         }

         const VkDeviceSize foamBytes = sizeof(FoamParticleGpu) * static_cast<VkDeviceSize>(m_foamMaxParticles);
         m_foamBuffers[0] = Buffer::createVertexBuffer(context, foamBytes, initFoam.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
         m_foamBuffers[1] = Buffer::createVertexBuffer(context, foamBytes, initFoam.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

         struct FoamArgsGpu {
             uint32_t vertexCount;
             uint32_t instanceCount;
             uint32_t firstVertex;
             uint32_t firstInstance;
             uint32_t aliveCount;
             uint32_t maxCount;
         };

         FoamArgsGpu args{};
         args.vertexCount = 0u;
         args.instanceCount = 1u;
         args.firstVertex = 0u;
         args.firstInstance = 0u;
         args.aliveCount = 0u;
         args.maxCount = m_foamMaxParticles;
         m_foamArgs = Buffer::createStorageBuffer(context, sizeof(FoamArgsGpu), &args);
     }

     {
         const VkDeviceSize vec4Bytes = sizeof(glm::vec4) * static_cast<VkDeviceSize>(m_maxParticles);
         const VkDeviceSize floatBytes = sizeof(float) * static_cast<VkDeviceSize>(m_maxParticles);

         m_wcsphPressure = Buffer::createStorageBuffer(context, floatBytes);
         m_wcsphExternalForce = Buffer::createStorageBuffer(context, vec4Bytes);
     }

     updateBoxUbo();
     updateSpatialHashGrid();
     updateDescriptorSets();

     m_pipelinePrepare = std::make_unique<ComputePipeline>(context, "shaders/fluid/sph_euler.comp.spv", m_pipelineLayout);
     m_pipelineDensityPressure = std::make_unique<ComputePipeline>(context, "shaders/fluid/sph_pressure.comp.spv", m_pipelineLayout);
     m_pipelinePressureForce = std::make_unique<ComputePipeline>(context, "shaders/fluid/sph_pressureforce.comp.spv", m_pipelineLayout);
     m_pipelineIntegrate = std::make_unique<ComputePipeline>(context, "shaders/fluid/sph_advect.comp.spv", m_pipelineLayout);

     m_pipelineResetGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_resetgrid.comp.spv", m_pipelineLayout);
     m_pipelinePartition = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_partition.comp.spv", m_pipelineLayout);
     m_pipelineMergeSort1 = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesort1.comp.spv", m_pipelineLayout);
     m_pipelineMergeSort2 = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesort2.comp.spv", m_pipelineLayout);
     m_pipelineMergeSortAll = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesortall.comp.spv", m_pipelineLayout);
     m_pipelineIndexMapped = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_indexmapped.comp.spv", m_pipelineLayout);

     m_initialized = true;
 }

 void WCSPHFluidSolver::record(VkCommandBuffer commandBuffer, float dt) {
     if (!m_initialized || !m_context) return;

     if (!m_pipelinePrepare || !m_pipelineResetGrid || !m_pipelinePartition || !m_pipelineMergeSort1 || !m_pipelineMergeSort2 || !m_pipelineMergeSortAll || !m_pipelineIndexMapped) return;
     if (!m_pipelineDensityPressure || !m_pipelinePressureForce || !m_pipelineIntegrate) return;

     dt = std::min(dt, 1.0f / 30.0f);
     updateBoxUbo();

     const float pr = std::max(1e-6f, m_params.particleRadius);
     const float diam = 2.0f * pr;

     const uint32_t maxActiveParticles = static_cast<uint32_t>(
         std::clamp(m_params.maxParticles, 1, m_maxParticles)
     );

     const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
     const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);

     uint32_t desiredGhostLayers = m_params.enableGhostParticles ? static_cast<uint32_t>(std::clamp(m_params.ghostLayers, 1, 64)) : 0u;
     uint32_t maxGhostAllowed = (maxActiveParticles > 1u) ? (maxActiveParticles - 1u) : 0u;
     if (desiredGhostLayers == 0u || maxGhostAllowed == 0u) {
         m_numGhostParticles = 0u;
         m_cachedGhostParticles.clear();
         m_cachedGhostValid = false;
         m_cachedGhostLayers = 0u;
         m_cachedGhostMaxAllowed = 0u;
         m_cachedGhostParticleRadius = 0.0f;
     } else {
         const bool needsRebuild =
             !m_cachedGhostValid ||
             m_cachedGhostLayers != desiredGhostLayers ||
             maxGhostAllowed > m_cachedGhostMaxAllowed ||
             !nearlyEqualVec3(m_cachedGhostBoundsMin, bmin, 1e-6f) ||
             !nearlyEqualVec3(m_cachedGhostBoundsMax, bmax, 1e-6f) ||
             std::abs(m_cachedGhostParticleRadius - pr) > 1e-9f;

         if (needsRebuild) {
             rebuildGhostParticles(bmin, bmax, pr, desiredGhostLayers, maxGhostAllowed);
             m_cachedGhostValid = true;
             m_cachedGhostLayers = desiredGhostLayers;
             m_cachedGhostMaxAllowed = maxGhostAllowed;
             m_cachedGhostBoundsMin = bmin;
             m_cachedGhostBoundsMax = bmax;
             m_cachedGhostParticleRadius = pr;
         } else if (m_cachedGhostParticles.size() > static_cast<size_t>(maxGhostAllowed)) {
             m_cachedGhostParticles.resize(static_cast<size_t>(maxGhostAllowed));
             m_cachedGhostMaxAllowed = maxGhostAllowed;
         }

         m_numGhostParticles = static_cast<uint32_t>(m_cachedGhostParticles.size());
     }

     const uint32_t maxFluidParticles = (maxActiveParticles > m_numGhostParticles)
                                           ? (maxActiveParticles - m_numGhostParticles)
                                           : 1u;
     if (m_numFluidParticles > maxFluidParticles) {
         m_numFluidParticles = maxFluidParticles;
     }

     const uint32_t ghostBaseIndex = static_cast<uint32_t>(m_numFluidParticles);
     m_numParticles = m_numFluidParticles + m_numGhostParticles;

     if (m_numGhostParticles > 0u) {
         const float restDensity = 1.0f / std::max(1e-6f, diam * diam * diam);
         for (auto& p : m_cachedGhostParticles) {
             p.Location.w = 0.0f;
             p.Velocity = glm::vec4(0.0f, 0.0f, 0.0f, restDensity);
             p.DeltaLocation = glm::vec4(0.0f);
             p.TmpVelocity = glm::vec4(0.0f);
         }

         ensureGhostUploadBuffer(static_cast<VkDeviceSize>(m_numGhostParticles) * sizeof(PBFParticleGpu));
         m_ghostUploadBuffer->copyTo(m_cachedGhostParticles.data(), static_cast<VkDeviceSize>(m_numGhostParticles) * sizeof(PBFParticleGpu));
         m_ghostUploadBuffer->flush(static_cast<VkDeviceSize>(m_numGhostParticles) * sizeof(PBFParticleGpu));

         VkBufferMemoryBarrier preCopy[2]{};
         for (int bi = 0; bi < 2; ++bi) {
             preCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
             preCopy[bi].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
             preCopy[bi].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
             preCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
             preCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
             preCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
             preCopy[bi].offset = 0;
             preCopy[bi].size = VK_WHOLE_SIZE;
         }
         vkCmdPipelineBarrier(
             commandBuffer,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT,
             0,
             0,
             nullptr,
             2,
             preCopy,
             0,
             nullptr
         );

         VkBufferCopy region{};
         region.srcOffset = 0;
         region.dstOffset = static_cast<VkDeviceSize>(ghostBaseIndex) * sizeof(PBFParticleGpu);
         region.size = static_cast<VkDeviceSize>(m_numGhostParticles) * sizeof(PBFParticleGpu);
         vkCmdCopyBuffer(commandBuffer, m_ghostUploadBuffer->getBuffer(), m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer(), 1, &region);
         vkCmdCopyBuffer(commandBuffer, m_ghostUploadBuffer->getBuffer(), m_particleBuffers[static_cast<size_t>(1 - m_readIdx)]->getBuffer(), 1, &region);

         VkBufferMemoryBarrier postCopy[2]{};
         for (int bi = 0; bi < 2; ++bi) {
             postCopy[bi].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
             postCopy[bi].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
             postCopy[bi].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
             postCopy[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
             postCopy[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
             postCopy[bi].buffer = m_particleBuffers[static_cast<size_t>(bi)]->getBuffer();
             postCopy[bi].offset = 0;
             postCopy[bi].size = VK_WHOLE_SIZE;
         }
         vkCmdPipelineBarrier(
             commandBuffer,
             VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             0,
             0,
             nullptr,
             2,
             postCopy,
             0,
             nullptr
         );
     }

     const uint32_t wgFluidParticles = (static_cast<uint32_t>(m_numFluidParticles) + 255u) / 256u;
     const uint32_t wgParticles = (static_cast<uint32_t>(m_numParticles) + 255u) / 256u;
     const uint32_t wgCells = (static_cast<uint32_t>(m_gridCount) + 255u) / 256u;

     PBFSolverUBO ubo{};
     ubo.dt = dt;
     ubo.accumulated_t = m_time;

     ubo.restDensity = 1.0f / std::max(1e-6f, diam * diam * diam);
     ubo.sphRadius = 4.0f * pr;
     ubo.coffPoly6 = 315.0f / (64.0f * PI * std::pow(ubo.sphRadius, 3.0f));
     ubo.coffGradSpiky = -45.0f / (PI * std::pow(ubo.sphRadius, 4.0f));
     ubo.coffSpiky = 15.0f / (PI * std::pow(ubo.sphRadius, 3.0f));

     ubo.scorrK = 0.0f;
     ubo.scorrN = 0.0f;
     ubo.scorrQ = 0.0f;

     uint32_t maxNgbrs = static_cast<uint32_t>(std::max(1, m_params.maxNeighbors));
     uint32_t maxNgbrsCap = static_cast<uint32_t>(std::max(1, m_params.maxNeighborsMax));
     maxNgbrs = std::min(maxNgbrs, maxNgbrsCap);
     if (m_params.autoMaxNeighbors) {
         const float ref = 65536.0f;
         const float factor = std::max(1.0f, std::sqrt(std::max(1.0f, static_cast<float>(m_numParticles)) / ref));
         const uint32_t scaled = static_cast<uint32_t>(std::max(1.0f, static_cast<float>(maxNgbrs) * factor));
         maxNgbrs = std::min(scaled, maxNgbrsCap);
     }

     ubo.maxNgbrs = maxNgbrs;
     ubo.spaceSize = m_spaceSize;
     ubo.gridCount = m_gridCount;
     ubo.numFluidParticles = static_cast<uint32_t>(m_numFluidParticles);
     ubo.numParticles = static_cast<uint32_t>(m_numParticles);
     ubo.maxParticles = static_cast<uint32_t>(m_maxParticles);

     ubo.gravity = m_params.gravity;
     ubo.pad0 = 0.0f;

     ubo.emitterParams = glm::vec4(0.0f);
     ubo.emitterSpawn = glm::uvec4(static_cast<uint32_t>(m_numFluidParticles), 0u, static_cast<uint32_t>(m_injectSeed++), 0u);
     ubo.emitterPos = glm::vec4(0.0f);
     ubo.emitterDir = glm::vec4(0.0f);

     ubo.foamSpawn = glm::uvec4(0u);
     ubo.foamParams0 = glm::vec4(0.0f);
     ubo.foamParams1 = glm::vec4(0.0f);

     ubo.enableSurfaceTension = 0u;
     ubo.surfaceTensionCoefficient = 0.0f;
     ubo.surfaceTensionThreshold = 0.0f;
     ubo.padSurfaceTension0 = 0.0f;

     ubo.enableAnisotropicKernel = 0u;
     ubo.anisotropicBaseRadiusScale = 0.0f;
     ubo.anisotropicMaxRatio = 0.0f;
     ubo.anisotropicMinScale = 0.0f;
     ubo.anisotropicMaxScale = 0.0f;
     ubo.anisotropicNeighborThreshold = 0.0f;
     ubo.padAnisotropic0 = 0.0f;
     ubo.padAnisotropic1 = 0.0f;

     ubo.numSdfColliders = 0u;
     ubo.padSdf0 = 0u;
     ubo.padSdf1 = 0u;
     ubo.padSdf2 = 0u;

     m_solverUboBuffer->copyTo(&ubo, sizeof(ubo));
     m_solverUboBuffer->flush(VK_WHOLE_SIZE);

     WCSPHParamsUBO wubo{};
     wubo.wcsphParams = glm::vec4(
         std::max(0.0f, m_params.wcsphStiffness),
         std::max(0.0f, m_params.wcsphNearStiffness),
         std::max(0.0f, m_params.viscosity),
         std::max(0.0f, m_params.wcsphMaxA)
     );
     m_wcsphParamsUboBuffer->copyTo(&wubo, sizeof(wubo));
     m_wcsphParamsUboBuffer->flush(VK_WHOLE_SIZE);

     VkMemoryBarrier memoryBarrier{};
     memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
     memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
     memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

     VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
     vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     m_pipelinePrepare->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     m_pipelineResetGrid->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, wgCells, 1, 1);

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     m_pipelinePartition->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

     uint32_t tmpCellCount = static_cast<uint32_t>(m_gridCount) / 2u;
     int32_t layerNum = 2;
     while (tmpCellCount > 256u) {
         vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
         vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int32_t), &layerNum);
         m_pipelineMergeSort1->bind(commandBuffer);
         vkCmdDispatch(commandBuffer, (tmpCellCount + 255u) / 256u, 1, 1);
         tmpCellCount /= 2u;
         layerNum *= 2;
     }

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int32_t), &layerNum);
     m_pipelineMergeSort2->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, 1, 1, 1);

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     m_pipelineMergeSortAll->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, wgCells, 1, 1);

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     m_pipelineIndexMapped->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     m_pipelineDensityPressure->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     m_pipelinePressureForce->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

     vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
     VkDescriptorSet setIntegrate = m_descriptorSets[static_cast<size_t>(m_readIdx)];
     vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &setIntegrate, 0, nullptr);
     m_pipelineIntegrate->bind(commandBuffer);
     vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);

     m_readIdx = 1 - m_readIdx;
 }

 class MPMFluidSolver final : public IFluidSolver {
 public:
    const char* name() const override { return "MPM"; }

     void init(VulkanContext& context) override { m_impl.init(context); }
     void reset() override { m_impl.reset(); }
     void resetEmitter() override { m_impl.resetEmitter(); }
     void step(float dt) override { m_impl.step(dt); }
     void record(VkCommandBuffer commandBuffer, float dt) override { m_impl.record(commandBuffer, dt); }
     void setSdfColliders(const std::vector<SdfColliderInput>& colliders) override { m_impl.setSdfColliders(colliders); }

     void setParams(const FluidParams& params) override { m_impl.setParams(params); }
     const FluidParams& getParams() const override { return m_impl.getParams(); }

     VkBuffer getRenderParticleBuffer() const override { return m_impl.getRenderParticleBuffer(); }
     uint32_t getRenderParticleCount() const override { return m_impl.getRenderParticleCount(); }
     uint32_t getRenderParticleStride() const override { return m_impl.getRenderParticleStride(); }
     VkDeviceSize getRenderParticleBufferSize() const override { return m_impl.getRenderParticleBufferSize(); }
     uint32_t getGhostParticleCount() const override { return m_impl.getGhostParticleCount(); }

     VkBuffer getRenderFoamParticleBuffer() const override { return m_impl.getRenderFoamParticleBuffer(); }
     uint32_t getRenderFoamParticleCount() const override { return m_impl.getRenderFoamParticleCount(); }
     uint32_t getRenderFoamParticleStride() const override { return m_impl.getRenderFoamParticleStride(); }
     VkDeviceSize getRenderFoamParticleBufferSize() const override { return m_impl.getRenderFoamParticleBufferSize(); }

 private:
     PBFFluidSolver m_impl;
 };

 class MpmGpuFluidSolver final : public IFluidSolver {
 public:
     const char* name() const override { return "MPM"; }

     struct alignas(16) MpmCellGpu {
         alignas(16) glm::vec4 vel_mass;
         alignas(16) glm::vec4 flip_pad;
         alignas(16) glm::vec4 force_pad;
     };

     struct alignas(16) MpmFsGpu {
         alignas(16) glm::vec4 fs1;
         alignas(16) glm::vec4 fs2;
         alignas(16) glm::vec4 fs3;
     };

     struct alignas(16) MpmExtraInfoGpu {
         alignas(16) glm::vec4 mass_volume0;
         alignas(16) glm::vec4 C1;
         alignas(16) glm::vec4 C2;
         alignas(16) glm::vec4 C3;
     };

     struct alignas(16) MpmSimParamsUBO {
        float deltaT;
        float particleCount;
        float elastic_lambda;
        float elastic_mu;
        float particle_volume_0;
        float flip_ratio;
        int32_t elastic_model;
        int32_t plastic_model;
        alignas(16) glm::ivec4 grid_resolution;
        alignas(16) glm::vec4 gravity;
        alignas(16) glm::vec4 world_min;
        alignas(16) glm::vec4 world_size;
    };

     void init(VulkanContext& context) override {
         if (m_initialized) return;
         m_context = &context;

         m_supported = context.isShaderAtomicFloatSupported();
         if (!m_supported) {
             m_initialized = true;
             return;
         }

         VkDescriptorPoolSize poolSizes[2]{};
         poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
         poolSizes[0].descriptorCount = 2;
         poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         poolSizes[1].descriptorCount = 14;

         VkDescriptorPoolCreateInfo poolInfo{};
         poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
         poolInfo.poolSizeCount = 2;
         poolInfo.pPoolSizes = poolSizes;
         poolInfo.maxSets = 2;
         VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

         std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
         for (uint32_t i = 0; i < 7; ++i) {
             bindings[i].binding = i;
             bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
             bindings[i].descriptorCount = 1;
             bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
         }
         bindings[7].binding = 7;
         bindings[7].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
         bindings[7].descriptorCount = 1;
         bindings[7].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

         VkDescriptorSetLayoutCreateInfo layoutInfo{};
         layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
         layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
         layoutInfo.pBindings = bindings.data();
         VK_CHECK(vkCreateDescriptorSetLayout(context.getDevice(), &layoutInfo, nullptr, &m_descriptorSetLayout));

         VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
         pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
         pipelineLayoutInfo.setLayoutCount = 1;
         pipelineLayoutInfo.pSetLayouts = &m_descriptorSetLayout;
         VK_CHECK(vkCreatePipelineLayout(context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));

         VkDescriptorSetAllocateInfo allocInfo{};
         allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
         allocInfo.descriptorPool = m_descriptorPool;
         allocInfo.descriptorSetCount = static_cast<uint32_t>(m_descriptorSets.size());
         std::array<VkDescriptorSetLayout, 2> layouts{m_descriptorSetLayout, m_descriptorSetLayout};
         allocInfo.pSetLayouts = layouts.data();
         VK_CHECK(vkAllocateDescriptorSets(context.getDevice(), &allocInfo, m_descriptorSets.data()));

         m_simParamsUbo = Buffer::createUniformBuffer(context, sizeof(MpmSimParamsUBO));
         m_simParamsUbo->map();

         buildInitialParticles();
         createBuffers(true);
         updateDescriptorSets();
         updateSimParamsUbo(1.0f / 60.0f);

         m_pipelineGridClear = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm_gridclear.comp.spv", m_pipelineLayout);
         m_pipelineP2G = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm_p2g.comp.spv", m_pipelineLayout);
         m_pipelineUpdateGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm_update_grid.comp.spv", m_pipelineLayout);
         m_pipelineEulerParticle = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm_euler_particle.comp.spv", m_pipelineLayout);
         m_pipelineEulerGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm_euler_grid.comp.spv", m_pipelineLayout);
         m_pipelineG2P = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm_g2p.comp.spv", m_pipelineLayout);

         m_initialized = true;
     }

     ~MpmGpuFluidSolver() override {
         if (!m_context) return;
         m_context->waitIdle();
         cleanup();
     }

     void reset() override {
         m_time = 0.0f;
         m_readIdx = 0;
         resetEmitter();
         if (!m_initialized || !m_context || !m_supported) return;
         m_context->waitIdle();
         buildInitialParticles();
         createBuffers(true);
         updateDescriptorSets();
         updateSimParamsUbo(m_lastFrameDt);
     }

     void resetEmitter() override {
         m_emitterCarry = 0.0f;
         m_injectSeed = 1u;
     }

     uint32_t injectParticles(const glm::vec4* positions, uint32_t count, const glm::vec3& initialVelocity) override {
         if (!m_initialized || !m_context || !m_supported) return 0u;
         if (!positions || count == 0u) return 0u;
         if (!m_particleBuffers[0] || !m_particleBuffers[1]) return 0u;
         if (!m_fsBuffers[0] || !m_fsBuffers[1]) return 0u;
         if (!m_extraBuffers[0] || !m_extraBuffers[1]) return 0u;

         const float pr = std::max(1e-6f, m_params.particleRadius);
         const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
         const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
         const glm::vec3 minPos = bmin + glm::vec3(pr);
         const glm::vec3 maxPos = bmax - glm::vec3(pr);

         const uint32_t maxActiveParticles = static_cast<uint32_t>(
             std::clamp(m_params.maxParticles, 1, m_maxParticles)
         );
         if (m_numParticles >= maxActiveParticles) return 0u;

         const uint32_t available = maxActiveParticles - m_numParticles;
         const uint32_t injectCount = std::min(count, available);
         if (injectCount == 0u) return 0u;

         const uint32_t baseIndex = m_numParticles;

         std::vector<PBFParticleGpu> gpu;
         std::vector<MpmFsGpu> gpuFs;
         std::vector<MpmExtraInfoGpu> gpuEx;
         gpu.resize(static_cast<size_t>(injectCount));
         gpuFs.resize(static_cast<size_t>(injectCount));
         gpuEx.resize(static_cast<size_t>(injectCount));

         for (uint32_t i = 0; i < injectCount; i++) {
             const glm::vec3 p = glm::clamp(glm::vec3(positions[i]), minPos, maxPos);
             gpu[i].Location = glm::vec4(p, 0.0f);
             gpu[i].Velocity = glm::vec4(initialVelocity, 0.0f);
             gpu[i].DeltaLocation = glm::vec4(0.0f);
             gpu[i].TmpVelocity = glm::vec4(0.0f);

             gpuFs[i].fs1 = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
             gpuFs[i].fs2 = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
             gpuFs[i].fs3 = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);

             gpuEx[i].mass_volume0 = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
             gpuEx[i].C1 = glm::vec4(0.0f);
             gpuEx[i].C2 = glm::vec4(0.0f);
             gpuEx[i].C3 = glm::vec4(0.0f);
         }

         const VkDeviceSize bytesP = static_cast<VkDeviceSize>(injectCount) * sizeof(PBFParticleGpu);
         const VkDeviceSize bytesFs = static_cast<VkDeviceSize>(injectCount) * sizeof(MpmFsGpu);
         const VkDeviceSize bytesEx = static_cast<VkDeviceSize>(injectCount) * sizeof(MpmExtraInfoGpu);

         const VkDeviceSize dstOffsetP = static_cast<VkDeviceSize>(baseIndex) * sizeof(PBFParticleGpu);
         const VkDeviceSize dstOffsetFs = static_cast<VkDeviceSize>(baseIndex) * sizeof(MpmFsGpu);
         const VkDeviceSize dstOffsetEx = static_cast<VkDeviceSize>(baseIndex) * sizeof(MpmExtraInfoGpu);

         m_context->waitIdle();

         ensureInjectUploadBuffers(bytesP, bytesFs, bytesEx);
         m_injectUploadParticles->copyTo(gpu.data(), bytesP);
         m_injectUploadParticles->flush(bytesP);
         m_injectUploadFs->copyTo(gpuFs.data(), bytesFs);
         m_injectUploadFs->flush(bytesFs);
         m_injectUploadExtra->copyTo(gpuEx.data(), bytesEx);
         m_injectUploadExtra->flush(bytesEx);

         VkCommandBuffer commandBuffer = m_context->beginSingleTimeCommands();
         recordInjectionCopies(commandBuffer, dstOffsetP, dstOffsetFs, dstOffsetEx, bytesP, bytesFs, bytesEx);
         m_context->endSingleTimeCommands(commandBuffer);

         m_numParticles += injectCount;
         updateSimParamsUbo(m_lastFrameDt);
         return injectCount;
     }

     void step(float dt) override {
         m_time += dt;
     }

     void record(VkCommandBuffer commandBuffer, float dt) override {
         if (!m_initialized || !m_context || !m_supported) return;
         if (!m_pipelineGridClear || !m_pipelineP2G || !m_pipelineUpdateGrid || !m_pipelineEulerParticle || !m_pipelineEulerGrid || !m_pipelineG2P) return;
         if (!m_simParamsUbo || !m_gridBuffer || !m_particleBuffers[0] || !m_particleBuffers[1] || !m_fsBuffers[0] || !m_fsBuffers[1] || !m_extraBuffers[0] || !m_extraBuffers[1]) return;

         dt = std::min(dt, 1.0f / 30.0f);
         m_lastFrameDt = dt;

         const int substeps = std::max(1, m_params.mpmSubsteps);
         const float stepDt = dt / static_cast<float>(substeps);

         {
             const uint32_t maxActiveParticles = static_cast<uint32_t>(
                 std::clamp(m_params.maxParticles, 1, m_maxParticles)
             );
            if (m_numParticles > maxActiveParticles) {
                m_numParticles = maxActiveParticles;
            }

             const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
             const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);

             const float pr = std::max(1e-6f, m_params.particleRadius);
             const float diam = 2.0f * pr;

             const bool waterColumn = m_params.emitterWaterColumn;
             const bool emitEnabled = waterColumn;
             float emitRate = m_params.emitterWaterRate;
             float emitSpeed = m_params.emitterWaterSpeed;
             float emitRadius = std::max(pr, m_params.emitterWaterRadius);
             glm::vec3 emitterPos{0.0f};
             glm::vec3 emitterDir{0.0f};

             if (waterColumn) {
                 const int side = std::clamp(m_params.emitterWaterSide, 0, 1);
                 emitterDir = (side == 0) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(-1.0f, 0.0f, 0.0f);

                 float nozzleR = std::max(0.0f, emitRadius - pr);

                 const float innerYMin = bmin.y + pr;
                 const float innerYMax = bmax.y - pr;
                 const float innerZMin = bmin.z + pr;
                 const float innerZMax = bmax.z - pr;
                 const float yClampMin = std::min(innerYMin, innerYMax);
                 const float yClampMax = std::max(innerYMin, innerYMax);
                 const float zClampMin = std::min(innerZMin, innerZMax);
                 const float zClampMax = std::max(innerZMin, innerZMax);
                 float y = std::clamp(m_params.emitterWaterCenterY, yClampMin, yClampMax);
                 float z = std::clamp(m_params.emitterWaterCenterZ, zClampMin, zClampMax);

                 const float maxNozzleY = std::max(0.0f, std::min(y - innerYMin, innerYMax - y));
                 const float maxNozzleZ = std::max(0.0f, std::min(z - innerZMin, innerZMax - z));
                 const float maxNozzle = std::min(maxNozzleY, maxNozzleZ);
                 nozzleR = std::min(nozzleR, maxNozzle);
                 emitRadius = nozzleR + pr;

                 const float xBase = (side == 0) ? (bmin.x + pr) : (bmax.x - pr);
                 emitterPos = glm::vec3(xBase, y, z);
             }

             uint32_t spawnCount = 0u;
             uint32_t maxPerLayer = 1u;
             uint32_t spawnLayers = 0u;

             glm::vec3 emitDirN = emitterDir;
             {
                 const float len = glm::length(emitDirN);
                 if (len < 1e-8f) {
                     emitDirN = glm::vec3(1.0f, 0.0f, 0.0f);
                 } else {
                     emitDirN /= len;
                 }
             }

             glm::vec3 emitT{0.0f};
             glm::vec3 emitB{0.0f};
             {
                 const glm::vec3 ref = (std::abs(emitDirN.y) < 0.99f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
                 emitT = glm::normalize(glm::cross(ref, emitDirN));
                 emitB = glm::normalize(glm::cross(emitDirN, emitT));
             }

             if (waterColumn) {
                 emitterPos += emitDirN * (emitRadius + pr);
             }

             if (emitEnabled && emitRate > 0.0f && m_numParticles < maxActiveParticles) {
                 const uint32_t available = maxActiveParticles - m_numParticles;
                 if (available > 0u) {
                     const float nozzleR = std::max(0.0f, emitRadius - pr);

                     constexpr float PACKING = 0.98f;
                     const float inPlaneSpacing = std::max(1e-6f, diam * PACKING);
                     const float rowStep = inPlaneSpacing * 0.8660254f;
                     const float axialSpacing = inPlaneSpacing;

                     std::vector<glm::vec2> diskPts;
                     if (nozzleR <= 1e-6f) {
                         diskPts.emplace_back(0.0f, 0.0f);
                     } else {
                         const float r2 = nozzleR * nozzleR;
                         const int maxJ = std::max(0, static_cast<int>(std::floor(nozzleR / std::max(rowStep, 1e-6f))));
                         diskPts.reserve(static_cast<size_t>((2 * maxJ + 1) * (2 * maxJ + 1)));
                         for (int j = -maxJ; j <= maxJ; ++j) {
                             const float yRow = static_cast<float>(j) * rowStep;
                             const float y2 = yRow * yRow;
                             if (y2 > r2) continue;

                             const float xOffset = (j & 1) ? (0.5f * inPlaneSpacing) : 0.0f;
                             const float maxX = std::sqrt(std::max(0.0f, r2 - y2));
                             const int maxI = std::max(0, static_cast<int>(std::floor((maxX - xOffset) / inPlaneSpacing)));
                             for (int i = -maxI; i <= maxI; ++i) {
                                 const float xCol = static_cast<float>(i) * inPlaneSpacing + xOffset;
                                 const float d2 = xCol * xCol + y2;
                                 if (d2 <= r2 + 1e-6f) {
                                     diskPts.emplace_back(xCol, yRow);
                                 }
                             }
                         }
                         if (diskPts.empty()) {
                             diskPts.emplace_back(0.0f, 0.0f);
                         }
                     }
                     const uint32_t diskCapacity = std::max(1u, static_cast<uint32_t>(diskPts.size()));

                     const uint32_t layersByTravel = static_cast<uint32_t>(
                         std::ceil((emitSpeed * std::max(0.0f, dt)) / std::max(axialSpacing, 1e-6f))
                     );
                     const uint32_t minAxialLayers = std::clamp(
                         std::max(3u, layersByTravel),
                         1u,
                         32u
                     );

                     float rateScale = 1.0f;
                     {
                         constexpr float REF_RADIUS = 0.08f;
                         const float refNozzleR = std::max(0.0f, REF_RADIUS - pr);
                         if (refNozzleR > 1e-6f && nozzleR > refNozzleR) {
                             rateScale = (nozzleR * nozzleR) / (refNozzleR * refNozzleR);
                         }
                     }
                     rateScale = std::min(rateScale, 16.0f);

                     m_emitterCarry += (emitRate * rateScale) * std::max(0.0f, dt);
                     const uint32_t desired = static_cast<uint32_t>(m_emitterCarry);

                    spawnCount = std::min(desired, available);

                     constexpr uint32_t MAX_LAYERS = 32u;
                     spawnLayers = std::clamp(
                         std::max(minAxialLayers, (spawnCount + diskCapacity - 1u) / diskCapacity),
                         1u,
                         MAX_LAYERS
                     );

                     spawnCount = std::min(spawnCount, std::min(available, diskCapacity * spawnLayers));
                     maxPerLayer = std::max(1u, (spawnCount + spawnLayers - 1u) / spawnLayers);

                     m_emitterCarry = std::max(0.0f, m_emitterCarry - static_cast<float>(spawnCount));
                 } else {
                     m_emitterCarry = 0.0f;
                 }
             }

             if (spawnCount > 0u) {
                 const uint32_t baseIndex = m_numParticles;
                 const glm::vec3 minPos = bmin + glm::vec3(pr);
                 const glm::vec3 maxPos = bmax - glm::vec3(pr);
                 const float nozzleR = std::max(0.0f, emitRadius - pr);

                 constexpr float PACKING = 0.98f;
                 const float inPlaneSpacing = std::max(1e-6f, diam * PACKING);
                 const float rowStep = inPlaneSpacing * 0.8660254f;
                 const float axialSpacing = inPlaneSpacing;

                 std::vector<glm::vec2> diskPts;
                 if (nozzleR <= 1e-6f) {
                     diskPts.emplace_back(0.0f, 0.0f);
                 } else {
                     const float r2 = nozzleR * nozzleR;
                     const int maxJ = std::max(0, static_cast<int>(std::floor(nozzleR / std::max(rowStep, 1e-6f))));
                     diskPts.reserve(static_cast<size_t>((2 * maxJ + 1) * (2 * maxJ + 1)));
                     for (int j = -maxJ; j <= maxJ; ++j) {
                         const float yRow = static_cast<float>(j) * rowStep;
                         const float y2 = yRow * yRow;
                         if (y2 > r2) continue;

                         const float xOffset = (j & 1) ? (0.5f * inPlaneSpacing) : 0.0f;
                         const float maxX = std::sqrt(std::max(0.0f, r2 - y2));
                         const int maxI = std::max(0, static_cast<int>(std::floor((maxX - xOffset) / inPlaneSpacing)));
                         for (int i = -maxI; i <= maxI; ++i) {
                             const float xCol = static_cast<float>(i) * inPlaneSpacing + xOffset;
                             const float d2 = xCol * xCol + y2;
                             if (d2 <= r2 + 1e-6f) {
                                 diskPts.emplace_back(xCol, yRow);
                             }
                         }
                     }
                     if (diskPts.empty()) {
                         diskPts.emplace_back(0.0f, 0.0f);
                     }
                 }

                 auto xorshift32 = [](uint32_t& s) {
                     s ^= (s << 13);
                     s ^= (s >> 17);
                     s ^= (s << 5);
                     return s;
                 };
                 auto rand01 = [&](uint32_t& s) {
                     const uint32_t r = xorshift32(s);
                     return static_cast<float>(r) * (1.0f / 4294967296.0f);
                 };

                 std::vector<PBFParticleGpu> gpu;
                 std::vector<MpmFsGpu> gpuFs;
                 std::vector<MpmExtraInfoGpu> gpuEx;
                 gpu.resize(static_cast<size_t>(spawnCount));
                 gpuFs.resize(static_cast<size_t>(spawnCount));
                 gpuEx.resize(static_cast<size_t>(spawnCount));

                 uint32_t seed = m_injectSeed;
                 for (uint32_t i = 0u; i < spawnCount; ++i) {
                     const uint32_t layer = (maxPerLayer > 0u) ? (i / maxPerLayer) : 0u;

                     const uint32_t inLayer = (maxPerLayer > 0u) ? (i - layer * maxPerLayer) : 0u;
                     const glm::vec2 q = (inLayer < diskPts.size()) ? diskPts[inLayer] : glm::vec2(0.0f, 0.0f);
                     glm::vec3 p = emitterPos + emitT * q.x + emitB * q.y + emitDirN * (static_cast<float>(layer) * axialSpacing);

                     const float jx = (rand01(seed) - 0.5f) * (0.15f * pr);
                     const float jy = (rand01(seed) - 0.5f) * (0.15f * pr);
                     const float ja = (rand01(seed) - 0.5f) * (0.25f * axialSpacing);
                     p += emitT * jx + emitB * jy + emitDirN * ja;
                     p = glm::clamp(p, minPos, maxPos);

                     gpu[i].Location = glm::vec4(p, 0.0f);
                     gpu[i].Velocity = glm::vec4(emitDirN * emitSpeed, 0.0f);
                     gpu[i].DeltaLocation = glm::vec4(0.0f);
                     gpu[i].TmpVelocity = glm::vec4(0.0f);

                     gpuFs[i].fs1 = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                     gpuFs[i].fs2 = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
                     gpuFs[i].fs3 = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);

                     gpuEx[i].mass_volume0 = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                     gpuEx[i].C1 = glm::vec4(0.0f);
                     gpuEx[i].C2 = glm::vec4(0.0f);
                     gpuEx[i].C3 = glm::vec4(0.0f);
                 }
                 m_injectSeed = seed;

                 const VkDeviceSize bytesP = static_cast<VkDeviceSize>(spawnCount) * sizeof(PBFParticleGpu);
                 const VkDeviceSize bytesFs = static_cast<VkDeviceSize>(spawnCount) * sizeof(MpmFsGpu);
                 const VkDeviceSize bytesEx = static_cast<VkDeviceSize>(spawnCount) * sizeof(MpmExtraInfoGpu);

                 const VkDeviceSize dstOffsetP = static_cast<VkDeviceSize>(baseIndex) * sizeof(PBFParticleGpu);
                 const VkDeviceSize dstOffsetFs = static_cast<VkDeviceSize>(baseIndex) * sizeof(MpmFsGpu);
                 const VkDeviceSize dstOffsetEx = static_cast<VkDeviceSize>(baseIndex) * sizeof(MpmExtraInfoGpu);

                 ensureInjectUploadBuffers(bytesP, bytesFs, bytesEx);
                 m_injectUploadParticles->copyTo(gpu.data(), bytesP);
                 m_injectUploadParticles->flush(bytesP);
                 m_injectUploadFs->copyTo(gpuFs.data(), bytesFs);
                 m_injectUploadFs->flush(bytesFs);
                 m_injectUploadExtra->copyTo(gpuEx.data(), bytesEx);
                 m_injectUploadExtra->flush(bytesEx);

                 recordInjectionCopies(commandBuffer, dstOffsetP, dstOffsetFs, dstOffsetEx, bytesP, bytesFs, bytesEx);

                 m_numParticles += spawnCount;
             }
         }

         VkMemoryBarrier memoryBarrier{};
         memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
         memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
         memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

         const uint32_t wgParticles = (m_numParticles + 255u) / 256u;
         const uint32_t wgCells = (m_gridCellCount + 255u) / 256u;

         for (int s = 0; s < substeps; ++s) {
             updateSimParamsUbo(stepDt);

             VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
             vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);

             m_pipelineGridClear->bind(commandBuffer);
             vkCmdDispatch(commandBuffer, wgCells, 1, 1);
             vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

             m_pipelineP2G->bind(commandBuffer);
             vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
             vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

             m_pipelineUpdateGrid->bind(commandBuffer);
             vkCmdDispatch(commandBuffer, wgCells, 1, 1);
             vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

             m_pipelineEulerParticle->bind(commandBuffer);
             vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
             vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

             m_pipelineEulerGrid->bind(commandBuffer);
             vkCmdDispatch(commandBuffer, wgCells, 1, 1);
             vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

             m_pipelineG2P->bind(commandBuffer);
             vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
             vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

             m_readIdx = 1 - m_readIdx;
         }
     }

     void setParams(const FluidParams& params) override {
        const FluidParams old = m_params;

        m_params = params;
        m_params.mpmSubsteps = std::max(1, m_params.mpmSubsteps);
        m_params.mpmGridResolution = glm::clamp(glm::max(m_params.mpmGridResolution, glm::ivec3(1)), glm::ivec3(16), glm::ivec3(255));
        m_params.mpmFlipRatio = std::clamp(m_params.mpmFlipRatio, 0.0f, 1.0f);
        m_params.mpmElasticLambda = std::max(0.0f, m_params.mpmElasticLambda);
        m_params.mpmElasticMu = std::max(0.0f, m_params.mpmElasticMu);
        m_params.mpmElasticModel = std::clamp(m_params.mpmElasticModel, 0, 2);
        m_params.mpmPlasticModel = std::clamp(m_params.mpmPlasticModel, 0, 2);
        m_params.mpmParticleVolume0 = std::max(0.0f, m_params.mpmParticleVolume0);

         const auto nearlyEqual = [](float a, float b, float eps) {
             return std::abs(a - b) <= eps;
         };

         bool needRebuildInitial = false;
        bool needRebuildGrid = false;
        if (old.maxParticles != m_params.maxParticles) {
            needRebuildInitial = true;
        }
        if (!nearlyEqual(old.particleRadius, m_params.particleRadius, 1e-6f)) {
            needRebuildInitial = true;
        }
        if (glm::any(glm::notEqual(old.mpmGridResolution, m_params.mpmGridResolution))) {
            needRebuildGrid = true;
        }

        if (needRebuildGrid) {
            const glm::ivec3 r = glm::max(m_params.mpmGridResolution, glm::ivec3(1));
            m_gridResolution = glm::uvec3(static_cast<uint32_t>(r.x), static_cast<uint32_t>(r.y), static_cast<uint32_t>(r.z));
            m_gridCellCount = m_gridResolution.x * m_gridResolution.y * m_gridResolution.z;
        }

        if (m_initialized && m_context && m_supported) {
            if (needRebuildInitial || needRebuildGrid) {
                m_context->waitIdle();
                if (needRebuildInitial) {
                    buildInitialParticles();
                }
                createBuffers(needRebuildInitial);
                if (needRebuildInitial || needRebuildGrid) {
                    updateDescriptorSets();
                }
            }
            if (m_simParamsUbo) {
                updateSimParamsUbo(m_lastFrameDt);
            }
        }
    }

     const FluidParams& getParams() const override { return m_params; }

     VkBuffer getRenderParticleBuffer() const override {
         if (!m_particleBuffers[static_cast<size_t>(m_readIdx)]) return VK_NULL_HANDLE;
         return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer();
     }

     uint32_t getRenderParticleCount() const override { return m_numParticles; }
     uint32_t getRenderParticleStride() const override { return static_cast<uint32_t>(sizeof(PBFParticleGpu)); }

     VkDeviceSize getRenderParticleBufferSize() const override {
         if (!m_particleBuffers[static_cast<size_t>(m_readIdx)]) return 0;
         return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getSize();
     }

 private:
    void updateGridFromParams() {
        const glm::ivec3 r = glm::clamp(glm::max(m_params.mpmGridResolution, glm::ivec3(1)), glm::ivec3(16), glm::ivec3(255));
        m_gridResolution = glm::uvec3(static_cast<uint32_t>(r.x), static_cast<uint32_t>(r.y), static_cast<uint32_t>(r.z));
        m_gridCellCount = m_gridResolution.x * m_gridResolution.y * m_gridResolution.z;
    }

     void ensureInjectUploadBuffers(VkDeviceSize particleBytes, VkDeviceSize fsBytes, VkDeviceSize extraBytes) {
         if (!m_context) return;
         if (particleBytes == 0 || fsBytes == 0 || extraBytes == 0) return;

         if (!m_injectUploadParticles || m_injectUploadParticles->getSize() < particleBytes) {
             m_injectUploadParticles = std::make_unique<Buffer>(
                 *m_context,
                 particleBytes,
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
             );
             m_injectUploadParticles->map();
         }
         if (!m_injectUploadFs || m_injectUploadFs->getSize() < fsBytes) {
             m_injectUploadFs = std::make_unique<Buffer>(
                 *m_context,
                 fsBytes,
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
             );
             m_injectUploadFs->map();
         }
         if (!m_injectUploadExtra || m_injectUploadExtra->getSize() < extraBytes) {
             m_injectUploadExtra = std::make_unique<Buffer>(
                 *m_context,
                 extraBytes,
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
             );
             m_injectUploadExtra->map();
         }
     }

     void recordInjectionCopies(VkCommandBuffer commandBuffer,
                                VkDeviceSize dstOffsetP,
                                VkDeviceSize dstOffsetFs,
                                VkDeviceSize dstOffsetEx,
                                VkDeviceSize bytesP,
                                VkDeviceSize bytesFs,
                                VkDeviceSize bytesEx) {
         if (!m_context) return;
         if (!m_injectUploadParticles || !m_injectUploadFs || !m_injectUploadExtra) return;

         VkBufferMemoryBarrier preCopy[6]{};
         auto initBarrier = [](VkBufferMemoryBarrier& b, VkBuffer buf, VkAccessFlags srcAccess, VkAccessFlags dstAccess) {
             b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
             b.srcAccessMask = srcAccess;
             b.dstAccessMask = dstAccess;
             b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
             b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
             b.buffer = buf;
             b.offset = 0;
             b.size = VK_WHOLE_SIZE;
         };

         for (int bi = 0; bi < 2; ++bi) {
             initBarrier(preCopy[bi * 3 + 0], m_particleBuffers[static_cast<size_t>(bi)]->getBuffer(), VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
             initBarrier(preCopy[bi * 3 + 1], m_fsBuffers[static_cast<size_t>(bi)]->getBuffer(), VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
             initBarrier(preCopy[bi * 3 + 2], m_extraBuffers[static_cast<size_t>(bi)]->getBuffer(), VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
         }

         vkCmdPipelineBarrier(
             commandBuffer,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT,
             0,
             0,
             nullptr,
             static_cast<uint32_t>(std::size(preCopy)),
             preCopy,
             0,
             nullptr
         );

         VkBufferCopy region{};
         region.srcOffset = 0;

         region.dstOffset = dstOffsetP;
         region.size = bytesP;
         vkCmdCopyBuffer(commandBuffer, m_injectUploadParticles->getBuffer(), m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer(), 1, &region);
         vkCmdCopyBuffer(commandBuffer, m_injectUploadParticles->getBuffer(), m_particleBuffers[static_cast<size_t>(1 - m_readIdx)]->getBuffer(), 1, &region);

         region.dstOffset = dstOffsetFs;
         region.size = bytesFs;
         vkCmdCopyBuffer(commandBuffer, m_injectUploadFs->getBuffer(), m_fsBuffers[static_cast<size_t>(m_readIdx)]->getBuffer(), 1, &region);
         vkCmdCopyBuffer(commandBuffer, m_injectUploadFs->getBuffer(), m_fsBuffers[static_cast<size_t>(1 - m_readIdx)]->getBuffer(), 1, &region);

         region.dstOffset = dstOffsetEx;
         region.size = bytesEx;
         vkCmdCopyBuffer(commandBuffer, m_injectUploadExtra->getBuffer(), m_extraBuffers[static_cast<size_t>(m_readIdx)]->getBuffer(), 1, &region);
         vkCmdCopyBuffer(commandBuffer, m_injectUploadExtra->getBuffer(), m_extraBuffers[static_cast<size_t>(1 - m_readIdx)]->getBuffer(), 1, &region);

         VkBufferMemoryBarrier postCopy[6]{};
         for (int bi = 0; bi < 2; ++bi) {
             initBarrier(postCopy[bi * 3 + 0], m_particleBuffers[static_cast<size_t>(bi)]->getBuffer(), VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
             initBarrier(postCopy[bi * 3 + 1], m_fsBuffers[static_cast<size_t>(bi)]->getBuffer(), VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
             initBarrier(postCopy[bi * 3 + 2], m_extraBuffers[static_cast<size_t>(bi)]->getBuffer(), VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
         }

         vkCmdPipelineBarrier(
             commandBuffer,
             VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             0,
             0,
             nullptr,
             static_cast<uint32_t>(std::size(postCopy)),
             postCopy,
             0,
             nullptr
         );
     }

     void cleanup() {
         m_pipelineG2P.reset();
         m_pipelineEulerGrid.reset();
         m_pipelineEulerParticle.reset();
         m_pipelineUpdateGrid.reset();
         m_pipelineP2G.reset();
         m_pipelineGridClear.reset();

         m_extraBuffers = {};
         m_fsBuffers = {};
         m_particleBuffers = {};
         m_gridBuffer.reset();
         m_simParamsUbo.reset();

         if (!m_context) return;
         VkDevice device = m_context->getDevice();
         if (m_pipelineLayout != VK_NULL_HANDLE) {
             vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
             m_pipelineLayout = VK_NULL_HANDLE;
         }
         if (m_descriptorSetLayout != VK_NULL_HANDLE) {
             vkDestroyDescriptorSetLayout(device, m_descriptorSetLayout, nullptr);
             m_descriptorSetLayout = VK_NULL_HANDLE;
         }
         if (m_descriptorPool != VK_NULL_HANDLE) {
             vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
             m_descriptorPool = VK_NULL_HANDLE;
         }
     }

     void buildInitialParticles() {
         m_maxParticles = std::max(1, m_params.maxParticles);
         m_initParticles.clear();
         m_initParticles.resize(static_cast<size_t>(m_maxParticles));

         const float pr = std::max(1e-6f, m_params.particleRadius);
         const float diam = 2.0f * pr;

         const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
         const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
         const glm::vec3 margin = glm::vec3(2.0f * pr);
         const glm::vec3 safeMin = bmin + margin;
         const glm::vec3 safeMax = glm::max(bmax - margin, safeMin);

         const glm::vec3 safeExtent = glm::max(safeMax - safeMin, glm::vec3(1e-6f));
         const glm::vec3 fillMin = glm::clamp(safeMin + safeExtent * glm::vec3(0.05f, 0.05f, 0.05f), safeMin, safeMax);
         const glm::vec3 fillMax = glm::clamp(safeMin + safeExtent * glm::vec3(0.65f, 0.85f, 0.65f), fillMin, safeMax);

         const float xStep = diam;
         const float zStep = diam * 0.8660254037844386f;
         const float yStep = diam * 0.8164965809277260f;
         const float layerZShift = zStep / 3.0f;

         const uint32_t maxP = static_cast<uint32_t>(m_maxParticles);
         uint32_t count = 0;
         for (uint32_t layer = 0; count < maxP; ++layer) {
             const float y = fillMin.y + static_cast<float>(layer) * yStep;
             if (y > fillMax.y) break;

             const float zBase = fillMin.z + ((layer & 1u) ? layerZShift : 0.0f);
             for (uint32_t row = 0; count < maxP; ++row) {
                 const float z = zBase + static_cast<float>(row) * zStep;
                 if (z > fillMax.z) break;

                 const float xBase = fillMin.x + ((row & 1u) ? (0.5f * diam) : 0.0f) + ((layer & 1u) ? (0.5f * diam) : 0.0f);
                 for (uint32_t col = 0; count < maxP; ++col) {
                     const float x = xBase + static_cast<float>(col) * xStep;
                     if (x > fillMax.x) break;

                     const glm::vec3 p(x, y, z);
                     m_initParticles[count].Location = glm::vec4(p, 0.0f);
                     m_initParticles[count].Velocity = glm::vec4(0.0f);
                     m_initParticles[count].DeltaLocation = glm::vec4(0.0f);
                     m_initParticles[count].TmpVelocity = glm::vec4(0.0f);
                     count++;
                 }
             }
         }

         m_numParticles = std::max(1u, std::min(count, static_cast<uint32_t>(std::max(1, m_maxParticles))));
     }

     void createBuffers(bool resetParticles) {
        if (!m_context) return;

        updateGridFromParams();

        const VkDeviceSize particleBytes = static_cast<VkDeviceSize>(m_maxParticles) * sizeof(PBFParticleGpu);
        const VkDeviceSize fsBytes = static_cast<VkDeviceSize>(m_maxParticles) * sizeof(MpmFsGpu);
        const VkDeviceSize extraBytes = static_cast<VkDeviceSize>(m_maxParticles) * sizeof(MpmExtraInfoGpu);

        {
            const VkDeviceSize cellBytes = static_cast<VkDeviceSize>(m_gridCellCount) * sizeof(MpmCellGpu);
            if (!m_gridBuffer || m_gridBuffer->getSize() != cellBytes) {
                m_gridBuffer = Buffer::createStorageBuffer(*m_context, cellBytes);
            }
        }

        if (resetParticles || !m_particleBuffers[0] || !m_particleBuffers[1] || m_particleBuffers[0]->getSize() != particleBytes || m_particleBuffers[1]->getSize() != particleBytes) {
            m_particleBuffers[0] = Buffer::createVertexBuffer(*m_context, particleBytes, m_initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            m_particleBuffers[1] = Buffer::createVertexBuffer(*m_context, particleBytes, m_initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }

         if (resetParticles || !m_fsBuffers[0] || !m_fsBuffers[1] || m_fsBuffers[0]->getSize() != fsBytes || m_fsBuffers[1]->getSize() != fsBytes) {
            std::vector<MpmFsGpu> Fs0(static_cast<size_t>(m_maxParticles));
            for (auto& f : Fs0) {
                f.fs1 = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                f.fs2 = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
                f.fs3 = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
            }
            m_fsBuffers[0] = Buffer::createStorageBuffer(*m_context, fsBytes, Fs0.data());
            m_fsBuffers[1] = Buffer::createStorageBuffer(*m_context, fsBytes, Fs0.data());
        }

         if (resetParticles || !m_extraBuffers[0] || !m_extraBuffers[1] || m_extraBuffers[0]->getSize() != extraBytes || m_extraBuffers[1]->getSize() != extraBytes) {
            std::vector<MpmExtraInfoGpu> ex0(static_cast<size_t>(m_maxParticles));
            for (auto& ex : ex0) {
                ex.mass_volume0 = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                ex.C1 = glm::vec4(0.0f);
                ex.C2 = glm::vec4(0.0f);
                ex.C3 = glm::vec4(0.0f);
            }
            m_extraBuffers[0] = Buffer::createStorageBuffer(*m_context, extraBytes, ex0.data());
            m_extraBuffers[1] = Buffer::createStorageBuffer(*m_context, extraBytes, ex0.data());
        }
    }

     void updateDescriptorSets() {
         if (!m_context) return;
         m_context->waitIdle();
         if (!m_simParamsUbo) return;
         if (!m_gridBuffer) return;
         if (!m_particleBuffers[0] || !m_particleBuffers[1]) return;
         if (!m_fsBuffers[0] || !m_fsBuffers[1]) return;
         if (!m_extraBuffers[0] || !m_extraBuffers[1]) return;

         VkDescriptorBufferInfo uboInfo{};
         uboInfo.buffer = m_simParamsUbo->getBuffer();
         uboInfo.offset = 0;
         uboInfo.range = sizeof(MpmSimParamsUBO);

         VkDescriptorBufferInfo gridInfo{};
         gridInfo.buffer = m_gridBuffer->getBuffer();
         gridInfo.offset = 0;
         gridInfo.range = VK_WHOLE_SIZE;

         for (int readIdx = 0; readIdx < 2; ++readIdx) {
             VkDescriptorBufferInfo particleIn{};
             particleIn.buffer = m_particleBuffers[static_cast<size_t>(readIdx)]->getBuffer();
             particleIn.offset = 0;
             particleIn.range = VK_WHOLE_SIZE;

             VkDescriptorBufferInfo particleOut{};
             particleOut.buffer = m_particleBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
             particleOut.offset = 0;
             particleOut.range = VK_WHOLE_SIZE;

             VkDescriptorBufferInfo FsIn{};
             FsIn.buffer = m_fsBuffers[static_cast<size_t>(readIdx)]->getBuffer();
             FsIn.offset = 0;
             FsIn.range = VK_WHOLE_SIZE;

             VkDescriptorBufferInfo FsOut{};
             FsOut.buffer = m_fsBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
             FsOut.offset = 0;
             FsOut.range = VK_WHOLE_SIZE;

             VkDescriptorBufferInfo exIn{};
             exIn.buffer = m_extraBuffers[static_cast<size_t>(readIdx)]->getBuffer();
             exIn.offset = 0;
             exIn.range = VK_WHOLE_SIZE;

             VkDescriptorBufferInfo exOut{};
             exOut.buffer = m_extraBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
             exOut.offset = 0;
             exOut.range = VK_WHOLE_SIZE;

             std::array<VkWriteDescriptorSet, 8> writes{};
             for (auto& w : writes) {
                 w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                 w.dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
                 w.descriptorCount = 1;
             }

             writes[0].dstBinding = 0;
             writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
             writes[0].pBufferInfo = &particleIn;

             writes[1].dstBinding = 1;
             writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
             writes[1].pBufferInfo = &particleOut;

             writes[2].dstBinding = 2;
             writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
             writes[2].pBufferInfo = &gridInfo;

             writes[3].dstBinding = 3;
             writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
             writes[3].pBufferInfo = &FsIn;

             writes[4].dstBinding = 4;
             writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
             writes[4].pBufferInfo = &FsOut;

             writes[5].dstBinding = 5;
             writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
             writes[5].pBufferInfo = &exIn;

             writes[6].dstBinding = 6;
             writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
             writes[6].pBufferInfo = &exOut;

             writes[7].dstBinding = 7;
             writes[7].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
             writes[7].pBufferInfo = &uboInfo;

             vkUpdateDescriptorSets(m_context->getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
         }
     }

     void updateSimParamsUbo(float frameDt) {
         if (!m_simParamsUbo) return;

         const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
         const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
         const glm::vec3 worldSize = glm::max(bmax - bmin, glm::vec3(1e-6f));

         float volume0 = m_params.mpmParticleVolume0;
         if (volume0 <= 0.0f) {
             const uint32_t maxRes = std::max(std::max(m_gridResolution.x, m_gridResolution.y), m_gridResolution.z);
             const float dx = 1.0f / static_cast<float>(std::max(1u, maxRes));
             const float t = 0.5f * dx;
             volume0 = t * t * t;
         }

         MpmSimParamsUBO ubo{};
         ubo.deltaT = frameDt;
         ubo.particleCount = static_cast<float>(m_numParticles);
         ubo.elastic_lambda = m_params.mpmElasticLambda;
         ubo.elastic_mu = m_params.mpmElasticMu;
         ubo.particle_volume_0 = volume0;
         ubo.flip_ratio = m_params.mpmFlipRatio;
         ubo.elastic_model = m_params.mpmElasticModel;
         ubo.plastic_model = m_params.mpmPlasticModel;
         ubo.grid_resolution = glm::ivec4(
             static_cast<int32_t>(std::max(1u, m_gridResolution.x)),
             static_cast<int32_t>(std::max(1u, m_gridResolution.y)),
             static_cast<int32_t>(std::max(1u, m_gridResolution.z)),
             0
         );
         ubo.gravity = glm::vec4(m_params.gravity, 0.0f);
         ubo.world_min = glm::vec4(bmin, 0.0f);
         ubo.world_size = glm::vec4(worldSize, 0.0f);
         m_simParamsUbo->copyTo(&ubo, sizeof(ubo));
     }

     FluidParams m_params{};
     bool m_initialized = false;
     bool m_supported = false;
     float m_time = 0.0f;
     float m_lastFrameDt = 1.0f / 60.0f;

     VulkanContext* m_context = nullptr;

     VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
     VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
     VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
     std::array<VkDescriptorSet, 2> m_descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};

     std::unique_ptr<Buffer> m_simParamsUbo;
     std::unique_ptr<Buffer> m_gridBuffer;
     std::array<std::unique_ptr<Buffer>, 2> m_particleBuffers;
     std::array<std::unique_ptr<Buffer>, 2> m_fsBuffers;
     std::array<std::unique_ptr<Buffer>, 2> m_extraBuffers;

     glm::uvec3 m_gridResolution{64u, 64u, 64u};
     uint32_t m_gridCellCount = 64u * 64u * 64u;

     int m_maxParticles = 1;
     uint32_t m_numParticles = 1;
     int m_readIdx = 0;

     std::vector<PBFParticleGpu> m_initParticles;

     std::unique_ptr<ComputePipeline> m_pipelineGridClear;
     std::unique_ptr<ComputePipeline> m_pipelineP2G;
     std::unique_ptr<ComputePipeline> m_pipelineUpdateGrid;
     std::unique_ptr<ComputePipeline> m_pipelineEulerParticle;
     std::unique_ptr<ComputePipeline> m_pipelineEulerGrid;
     std::unique_ptr<ComputePipeline> m_pipelineG2P;

     float m_emitterCarry = 0.0f;
     uint32_t m_injectSeed = 1u;

     std::unique_ptr<Buffer> m_injectUploadParticles;
     std::unique_ptr<Buffer> m_injectUploadFs;
     std::unique_ptr<Buffer> m_injectUploadExtra;
 };

class PCISPHFluidSolver final : public IFluidSolver {
public:
    const char* name() const override { return "PCISPH"; }

    void init(VulkanContext& context) override {
        if (m_initialized) return;

        m_context = &context;

        VkDescriptorPoolSize poolSizes[2]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSizes[0].descriptorCount = 8;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[1].descriptorCount = 104;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = 4;
        VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

        std::array<VkDescriptorSetLayoutBinding, 20> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        for (uint32_t i = 4; i < static_cast<uint32_t>(bindings.size()); i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(context.getDevice(), &layoutInfo, nullptr, &m_descriptorSetLayout));

        VkPushConstantRange pushConstantRange{};
        pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushConstantRange.offset = 0;
        pushConstantRange.size = sizeof(int32_t);

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &m_descriptorSetLayout;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
        VK_CHECK(vkCreatePipelineLayout(context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = m_descriptorPool;
        allocInfo.descriptorSetCount = static_cast<uint32_t>(m_descriptorSets.size());
        std::array<VkDescriptorSetLayout, 2> layouts{m_descriptorSetLayout, m_descriptorSetLayout};
        allocInfo.pSetLayouts = layouts.data();
        VK_CHECK(vkAllocateDescriptorSets(context.getDevice(), &allocInfo, m_descriptorSets.data()));

        m_solverUboBuffer = Buffer::createUniformBuffer(context, sizeof(PBFSolverUBO));
        m_solverUboBuffer->map();
        m_boxUboBuffer = Buffer::createUniformBuffer(context, sizeof(PBFBoxInfoUBO));
        m_boxUboBuffer->map();

        m_maxParticles = std::max(1, m_params.maxParticles);

        {
            const float pr = std::max(1e-6f, m_params.particleRadius);
            const float diam = 2.0f * pr;
            std::vector<PBFParticleGpu> initParticles;
            initParticles.resize(static_cast<size_t>(m_maxParticles));

            const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
            const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
            const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(1e-6f));
            const glm::vec3 margin = glm::max(glm::vec3(3.0f * diam), 0.08f * extent);
            const glm::vec3 start = bmin + margin;
            const glm::vec3 end = glm::max(bmax - margin, start + glm::vec3(diam));

            uint32_t count = 0;
            for (float x = start.x; x <= end.x && count < static_cast<uint32_t>(m_maxParticles); x += diam) {
                for (float z = start.z; z <= end.z && count < static_cast<uint32_t>(m_maxParticles); z += diam) {
                    for (float y = start.y; y <= end.y && count < static_cast<uint32_t>(m_maxParticles); y += diam) {
                        initParticles[count].Location = glm::vec4(x, y, z, 0.0f);
                        initParticles[count].Velocity = glm::vec4(0.0f);
                        initParticles[count].DeltaLocation = glm::vec4(0.0f);
                        initParticles[count].TmpVelocity = glm::vec4(0.0f);
                        count++;
                    }
                }
            }

            const uint32_t cap = static_cast<uint32_t>(std::max(1, m_maxParticles));
            const uint32_t reserve = std::max(1u, cap / 2u);
            m_numFluidParticles = std::max(1u, std::min(count, reserve));
            m_numGhostParticles = 0u;
            m_numParticles = m_numFluidParticles;

            const VkDeviceSize particleBytes = sizeof(PBFParticleGpu) * static_cast<VkDeviceSize>(m_maxParticles);
            m_particleBuffers[0] = Buffer::createVertexBuffer(context, particleBytes, initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            m_particleBuffers[1] = Buffer::createVertexBuffer(context, particleBytes, initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }

        {
            m_foamMaxParticles = 1u;

            struct FoamParticleGpu {
                alignas(16) glm::vec4 Location;
                alignas(16) glm::vec4 Velocity;
            };

            std::vector<FoamParticleGpu> initFoam;
            initFoam.resize(static_cast<size_t>(m_foamMaxParticles));
            for (auto& p : initFoam) {
                p.Location = glm::vec4(0.0f, -1e9f, 0.0f, 0.0f);
                p.Velocity = glm::vec4(0.0f);
            }

            const VkDeviceSize foamBytes = sizeof(FoamParticleGpu) * static_cast<VkDeviceSize>(m_foamMaxParticles);
            m_foamBuffers[0] = Buffer::createVertexBuffer(context, foamBytes, initFoam.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            m_foamBuffers[1] = Buffer::createVertexBuffer(context, foamBytes, initFoam.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

            struct FoamArgsGpu {
                uint32_t vertexCount;
                uint32_t instanceCount;
                uint32_t firstVertex;
                uint32_t firstInstance;
                uint32_t aliveCount;
                uint32_t maxCount;
            };

            FoamArgsGpu args{};
            args.vertexCount = 0u;
            args.instanceCount = 1u;
            args.firstVertex = 0u;
            args.firstInstance = 0u;
            args.aliveCount = 0u;
            args.maxCount = m_foamMaxParticles;
            m_foamArgs = Buffer::createStorageBuffer(context, sizeof(FoamArgsGpu), &args);
        }

        {
            const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
            const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
            const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(1e-6f));
            const float maxExtent = std::max(extent.x, std::max(extent.y, extent.z));

            m_spaceSize = std::min(PBF_SPACE_SIZE, std::max(0.2f, maxExtent));
            const uint32_t gridCount1D = static_cast<uint32_t>(static_cast<int>(m_spaceSize / GRID_CELL_SIZE) + 8);
            m_gridCount = gridCount1D * gridCount1D * gridCount1D;

            const VkDeviceSize cellBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(m_gridCount);
            const VkDeviceSize particleUIntBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(m_maxParticles);

            m_cellOffset = Buffer::createStorageBuffer(context, cellBytes);
            m_neighborCount = Buffer::createStorageBuffer(context, cellBytes);
            m_neighborCpyCount = Buffer::createStorageBuffer(context, cellBytes);

            m_cellInfo = Buffer::createStorageBuffer(context, particleUIntBytes);
            m_particleInCell = Buffer::createStorageBuffer(context, particleUIntBytes);
            m_sortedParticleIndices = Buffer::createStorageBuffer(context, particleUIntBytes);
        }

        {
            const VkDeviceSize vec4Bytes = sizeof(glm::vec4) * static_cast<VkDeviceSize>(m_maxParticles);
            const VkDeviceSize floatBytes = sizeof(float) * static_cast<VkDeviceSize>(m_maxParticles);

            m_pcisphPredictedPosition = Buffer::createStorageBuffer(context, vec4Bytes);
            m_pcisphPredictedVelocity = Buffer::createStorageBuffer(context, vec4Bytes);
            m_pcisphPressure = Buffer::createStorageBuffer(context, floatBytes);
            m_pcisphPressureAccel = Buffer::createStorageBuffer(context, vec4Bytes);
            m_pcisphDensityAdv = Buffer::createStorageBuffer(context, floatBytes);

            m_pcisphScalingFactor = std::make_unique<Buffer>(
                context,
                sizeof(float) * 2u,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_pcisphScalingFactor->map();
        }

        updateBoxUbo();
        updateScalingFactor();
        updateDescriptorSets();

        m_pipelinePrepare = std::make_unique<ComputePipeline>(context, "shaders/fluid/pcisph_prepare.comp.spv", m_pipelineLayout);
        m_pipelinePredict = std::make_unique<ComputePipeline>(context, "shaders/fluid/pcisph_predict.comp.spv", m_pipelineLayout);
        m_pipelineDensityAdv = std::make_unique<ComputePipeline>(context, "shaders/fluid/pcisph_density_adv.comp.spv", m_pipelineLayout);
        m_pipelinePressureUpdate = std::make_unique<ComputePipeline>(context, "shaders/fluid/pcisph_pressure_update.comp.spv", m_pipelineLayout);
        m_pipelinePressureAccel = std::make_unique<ComputePipeline>(context, "shaders/fluid/pcisph_pressure_accel.comp.spv", m_pipelineLayout);
        m_pipelineIntegrate = std::make_unique<ComputePipeline>(context, "shaders/fluid/pcisph_integrate.comp.spv", m_pipelineLayout);

        m_pipelineResetGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_resetgrid.comp.spv", m_pipelineLayout);
        m_pipelinePartition = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_partition.comp.spv", m_pipelineLayout);
        m_pipelineMergeSort1 = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesort1.comp.spv", m_pipelineLayout);
        m_pipelineMergeSort2 = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesort2.comp.spv", m_pipelineLayout);
        m_pipelineMergeSortAll = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_mergesortall.comp.spv", m_pipelineLayout);
        m_pipelineIndexMapped = std::make_unique<ComputePipeline>(context, "shaders/fluid/pbf_indexmapped.comp.spv", m_pipelineLayout);

        m_initialized = true;
    }

    ~PCISPHFluidSolver() override {
        if (!m_context) return;
        m_context->waitIdle();
        cleanup();
    }

    void reset() override {
        m_time = 0.0f;
    }

    void step(float dt) override {
        m_time += dt;
    }

    void record(VkCommandBuffer commandBuffer, float dt) override {
        if (!m_initialized || !m_context) return;

        if (!m_pipelinePrepare || !m_pipelineResetGrid || !m_pipelinePartition || !m_pipelineMergeSort1 || !m_pipelineMergeSort2 || !m_pipelineMergeSortAll || !m_pipelineIndexMapped) return;
        if (!m_pipelinePredict || !m_pipelineDensityAdv || !m_pipelinePressureUpdate || !m_pipelinePressureAccel || !m_pipelineIntegrate) return;

        dt = std::min(dt, 1.0f / 30.0f);
        updateBoxUbo();

        const float pr = std::max(1e-6f, m_params.particleRadius);

        const uint32_t wgFluidParticles = (static_cast<uint32_t>(m_numFluidParticles) + 255u) / 256u;
        const uint32_t wgParticles = (static_cast<uint32_t>(m_numParticles) + 255u) / 256u;
        const uint32_t wgCells = (static_cast<uint32_t>(m_gridCount) + 255u) / 256u;

        PBFSolverUBO ubo{};
        ubo.dt = dt;
        ubo.accumulated_t = m_time;

        ubo.restDensity = std::max(1e-6f, m_params.restDensity);
        ubo.sphRadius = 4.0f * pr;
        ubo.coffPoly6 = 315.0f / (64.0f * PI * std::pow(ubo.sphRadius, 3.0f));
        ubo.coffGradSpiky = -45.0f / (PI * std::pow(ubo.sphRadius, 4.0f));
        ubo.coffSpiky = 15.0f / (PI * std::pow(ubo.sphRadius, 3.0f));

        ubo.scorrK = 0.0f;
        ubo.scorrN = 0.0f;
        ubo.scorrQ = 0.0f;

        uint32_t maxNgbrs = static_cast<uint32_t>(std::max(1, m_params.maxNeighbors));
        uint32_t maxNgbrsCap = static_cast<uint32_t>(std::max(1, m_params.maxNeighborsMax));
        maxNgbrs = std::min(maxNgbrs, maxNgbrsCap);
        if (m_params.autoMaxNeighbors) {
            const float ref = 65536.0f;
            const float factor = std::max(1.0f, std::sqrt(std::max(1.0f, static_cast<float>(m_numParticles)) / ref));
            const uint32_t scaled = static_cast<uint32_t>(std::max(1.0f, static_cast<float>(maxNgbrs) * factor));
            maxNgbrs = std::min(scaled, maxNgbrsCap);
        }

        ubo.maxNgbrs = maxNgbrs;
        ubo.spaceSize = m_spaceSize;
        ubo.gridCount = m_gridCount;
        ubo.numFluidParticles = static_cast<uint32_t>(m_numFluidParticles);
        ubo.numParticles = static_cast<uint32_t>(m_numParticles);
        ubo.maxParticles = static_cast<uint32_t>(m_maxParticles);

        ubo.gravity = m_params.gravity;
        ubo.pad0 = 0.0f;

        ubo.emitterParams = glm::vec4(0.0f);
        ubo.emitterSpawn = glm::uvec4(static_cast<uint32_t>(m_numFluidParticles), 0u, static_cast<uint32_t>(m_injectSeed++), 0u);
        ubo.emitterPos = glm::vec4(0.0f);
        ubo.emitterDir = glm::vec4(0.0f);

        ubo.foamSpawn = glm::uvec4(m_foamMaxParticles, 0u, 0u, 0u);
        ubo.foamParams0 = glm::vec4(0.0f);
        ubo.foamParams1 = glm::vec4(0.0f);

        ubo.enableSurfaceTension = 0u;
        ubo.surfaceTensionCoefficient = 0.0f;
        ubo.surfaceTensionThreshold = 0.0f;
        ubo.padSurfaceTension0 = 0.0f;

        ubo.enableAnisotropicKernel = 0u;
        ubo.anisotropicBaseRadiusScale = m_params.anisotropicBaseRadiusScale;
        ubo.anisotropicMaxRatio = m_params.anisotropicMaxRatio;
        ubo.anisotropicMinScale = m_params.anisotropicMinScale;
        ubo.anisotropicMaxScale = m_params.anisotropicMaxScale;
        ubo.anisotropicNeighborThreshold = m_params.anisotropicNeighborThreshold;
        ubo.padAnisotropic0 = 0.0f;
        ubo.padAnisotropic1 = 0.0f;

        m_solverUboBuffer->copyTo(&ubo, sizeof(ubo));

        VkMemoryBarrier memoryBarrier{};
        memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelinePrepare->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineResetGrid->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgCells, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelinePartition->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

        uint32_t tmpCellCount = static_cast<uint32_t>(m_gridCount) / 2u;
        int32_t layerNum = 2;
        while (tmpCellCount > 256u) {
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int32_t), &layerNum);
            m_pipelineMergeSort1->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, (tmpCellCount + 255u) / 256u, 1, 1);
            tmpCellCount /= 2u;
            layerNum *= 2;
        }

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        vkCmdPushConstants(commandBuffer, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int32_t), &layerNum);
        m_pipelineMergeSort2->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, 1, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineMergeSortAll->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgCells, 1, 1);

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        m_pipelineIndexMapped->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

        const int iters = std::max(1, m_params.solverIterations);
        for (int iter = 0; iter < iters; ++iter) {
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelinePredict->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelineDensityAdv->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelinePressureUpdate->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgParticles, 1, 1);

            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
            m_pipelinePressureAccel->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
        }

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        VkDescriptorSet setIntegrate = m_descriptorSets[static_cast<size_t>(1 - m_readIdx)];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &setIntegrate, 0, nullptr);
        m_pipelineIntegrate->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, wgFluidParticles, 1, 1);
    }

    void setParams(const FluidParams& params) override {
        m_params = params;
        m_params.enableFoam = false;
        if (m_initialized) {
            updateBoxUbo();
            updateScalingFactor();
            updateSpatialHashGrid();
        }
    }

    const FluidParams& getParams() const override {
        return m_params;
    }

    void resetEmitter() override {
        m_emitterCarry = 0.0f;
        m_injectSeed = 1;
    }

    VkBuffer getRenderParticleBuffer() const override {
        if (m_particleBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getBuffer();
        }
        return VK_NULL_HANDLE;
    }

    uint32_t getRenderParticleCount() const override {
        return m_numParticles;
    }

    uint32_t getRenderParticleStride() const override {
        return static_cast<uint32_t>(sizeof(PBFParticleGpu));
    }

    VkDeviceSize getRenderParticleBufferSize() const override {
        if (m_particleBuffers[static_cast<size_t>(m_readIdx)]) {
            return m_particleBuffers[static_cast<size_t>(m_readIdx)]->getSize();
        }
        return 0;
    }

    uint32_t getGhostParticleCount() const override { return m_numGhostParticles; }

private:
    void updateSpatialHashGrid() {
        if (!m_context) return;
        if (!m_solverUboBuffer || !m_boxUboBuffer) return;

        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(1e-6f));
        const float maxExtent = std::max(extent.x, std::max(extent.y, extent.z));

        const float desiredSpaceSize = std::min(PBF_SPACE_SIZE, std::max(0.2f, maxExtent));
        const uint32_t gridCount1D = static_cast<uint32_t>(static_cast<int>(desiredSpaceSize / GRID_CELL_SIZE) + 8);
        const uint32_t desiredGridCount = gridCount1D * gridCount1D * gridCount1D;

        if (desiredGridCount == m_gridCount && std::abs(desiredSpaceSize - m_spaceSize) < 1e-6f &&
            m_cellOffset && m_neighborCount && m_neighborCpyCount && m_cellInfo && m_particleInCell && m_sortedParticleIndices) {
            return;
        }

        m_spaceSize = desiredSpaceSize;
        m_gridCount = std::max(1u, desiredGridCount);

        const VkDeviceSize cellBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(m_gridCount);
        const VkDeviceSize particleUIntBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(m_maxParticles);

        m_cellOffset = Buffer::createStorageBuffer(*m_context, cellBytes);
        m_neighborCount = Buffer::createStorageBuffer(*m_context, cellBytes);
        m_neighborCpyCount = Buffer::createStorageBuffer(*m_context, cellBytes);

        m_cellInfo = Buffer::createStorageBuffer(*m_context, particleUIntBytes);
        m_particleInCell = Buffer::createStorageBuffer(*m_context, particleUIntBytes);
        m_sortedParticleIndices = Buffer::createStorageBuffer(*m_context, particleUIntBytes);

        updateDescriptorSets();
    }

    void cleanup() {
        m_pipelineIndexMapped.reset();
        m_pipelineMergeSortAll.reset();
        m_pipelineMergeSort2.reset();
        m_pipelineMergeSort1.reset();
        m_pipelinePartition.reset();
        m_pipelineResetGrid.reset();

        m_pipelineIntegrate.reset();
        m_pipelinePressureAccel.reset();
        m_pipelinePressureUpdate.reset();
        m_pipelineDensityAdv.reset();
        m_pipelinePredict.reset();
        m_pipelinePrepare.reset();

        m_pcisphScalingFactor.reset();
        m_pcisphDensityAdv.reset();
        m_pcisphPressureAccel.reset();
        m_pcisphPressure.reset();
        m_pcisphPredictedVelocity.reset();
        m_pcisphPredictedPosition.reset();

        m_sortedParticleIndices.reset();
        m_cellInfo.reset();
        m_particleInCell.reset();
        m_neighborCpyCount.reset();
        m_neighborCount.reset();
        m_cellOffset.reset();
        m_particleBuffers = {};

        m_foamArgs.reset();
        m_foamBuffers = {};
        m_boxUboBuffer.reset();
        m_solverUboBuffer.reset();

        VkDevice device = m_context->getDevice();
        if (m_pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
            m_pipelineLayout = VK_NULL_HANDLE;
        }
        if (m_descriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, m_descriptorSetLayout, nullptr);
            m_descriptorSetLayout = VK_NULL_HANDLE;
        }
        if (m_descriptorPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
            m_descriptorPool = VK_NULL_HANDLE;
        }
    }

    void updateBoxUbo() {
        if (!m_boxUboBuffer) return;
        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);

        glm::vec3 innerCenter = glm::clamp(m_params.innerBoundsCenter, bmin, bmax);
        uint32_t innerType = static_cast<uint32_t>(std::clamp(m_params.innerBoundsType, 0, 2));
        uint32_t innerAxis = static_cast<uint32_t>(std::clamp(m_params.innerCylinderAxis, 0, 2));

        float innerRadius = std::max(0.0f, m_params.innerBoundsRadius);
        if (innerType == 0u) {
            innerRadius = 0.0f;
        }

        PBFBoxInfoUBO box{};
        box.boxClampX = glm::vec2(bmin.x, bmax.x);
        box.boxClampY = glm::vec2(bmin.y, bmax.y);
        box.boxClampZ = glm::vec2(bmin.z, bmax.z);
        box.clampX_still = box.boxClampX;
        box.clampY_still = box.boxClampY;
        box.clampZ_still = box.boxClampZ;

        if (innerType == 0u) {
            box.innerBoundsCenterRadius = glm::vec4(0.0f);
            box.innerBoundsParams = glm::uvec4(0u);
        } else {
            box.innerBoundsCenterRadius = glm::vec4(innerCenter, innerRadius);
            box.innerBoundsParams = glm::uvec4(innerType, innerAxis, 0u, 0u);
        }
        m_boxUboBuffer->copyTo(&box, sizeof(box));
    }

    void updateDescriptorSets() {
        if (!m_context) return;
        m_context->waitIdle();
        if (!m_solverUboBuffer || !m_boxUboBuffer) return;
        if (!m_cellInfo || !m_neighborCount || !m_neighborCpyCount || !m_particleInCell || !m_cellOffset || !m_sortedParticleIndices) return;
        if (!m_particleBuffers[0] || !m_particleBuffers[1]) return;
        if (!m_foamBuffers[0] || !m_foamBuffers[1] || !m_foamArgs) return;
        if (!m_pcisphPredictedPosition || !m_pcisphPredictedVelocity || !m_pcisphPressure || !m_pcisphPressureAccel || !m_pcisphDensityAdv || !m_pcisphScalingFactor) return;

        VkDescriptorBufferInfo solverInfo{};
        solverInfo.buffer = m_solverUboBuffer->getBuffer();
        solverInfo.offset = 0;
        solverInfo.range = sizeof(PBFSolverUBO);

        VkDescriptorBufferInfo boxInfo{};
        boxInfo.buffer = m_boxUboBuffer->getBuffer();
        boxInfo.offset = 0;
        boxInfo.range = sizeof(PBFBoxInfoUBO);

        VkDescriptorBufferInfo cellInfo{};
        cellInfo.buffer = m_cellInfo->getBuffer();
        cellInfo.offset = 0;
        cellInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo ngbrCntInfo{};
        ngbrCntInfo.buffer = m_neighborCount->getBuffer();
        ngbrCntInfo.offset = 0;
        ngbrCntInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo ngbrCpyInfo{};
        ngbrCpyInfo.buffer = m_neighborCpyCount->getBuffer();
        ngbrCpyInfo.offset = 0;
        ngbrCpyInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo particleInCellInfo{};
        particleInCellInfo.buffer = m_particleInCell->getBuffer();
        particleInCellInfo.offset = 0;
        particleInCellInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo cellOffsetInfo{};
        cellOffsetInfo.buffer = m_cellOffset->getBuffer();
        cellOffsetInfo.offset = 0;
        cellOffsetInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo sortedInfo{};
        sortedInfo.buffer = m_sortedParticleIndices->getBuffer();
        sortedInfo.offset = 0;
        sortedInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo foamArgsInfo{};
        foamArgsInfo.buffer = m_foamArgs->getBuffer();
        foamArgsInfo.offset = 0;
        foamArgsInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo predPosInfo{};
        predPosInfo.buffer = m_pcisphPredictedPosition->getBuffer();
        predPosInfo.offset = 0;
        predPosInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo predVelInfo{};
        predVelInfo.buffer = m_pcisphPredictedVelocity->getBuffer();
        predVelInfo.offset = 0;
        predVelInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo pressureInfo{};
        pressureInfo.buffer = m_pcisphPressure->getBuffer();
        pressureInfo.offset = 0;
        pressureInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo pressureAccelInfo{};
        pressureAccelInfo.buffer = m_pcisphPressureAccel->getBuffer();
        pressureAccelInfo.offset = 0;
        pressureAccelInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo densityAdvInfo{};
        densityAdvInfo.buffer = m_pcisphDensityAdv->getBuffer();
        densityAdvInfo.offset = 0;
        densityAdvInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo scalingInfo{};
        scalingInfo.buffer = m_pcisphScalingFactor->getBuffer();
        scalingInfo.offset = 0;
        scalingInfo.range = sizeof(float) * 2u;

        for (int readIdx = 0; readIdx < 2; readIdx++) {
            VkDescriptorBufferInfo particleIn{};
            particleIn.buffer = m_particleBuffers[static_cast<size_t>(readIdx)]->getBuffer();
            particleIn.offset = 0;
            particleIn.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo particleOut{};
            particleOut.buffer = m_particleBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
            particleOut.offset = 0;
            particleOut.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo foamIn{};
            foamIn.buffer = m_foamBuffers[static_cast<size_t>(readIdx)]->getBuffer();
            foamIn.offset = 0;
            foamIn.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo foamOut{};
            foamOut.buffer = m_foamBuffers[static_cast<size_t>(1 - readIdx)]->getBuffer();
            foamOut.offset = 0;
            foamOut.range = VK_WHOLE_SIZE;

            std::array<VkWriteDescriptorSet, 19> writes{};

            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[0].dstBinding = 0;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[0].descriptorCount = 1;
            writes[0].pBufferInfo = &solverInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[1].dstBinding = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[1].descriptorCount = 1;
            writes[1].pBufferInfo = &particleIn;

            writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[2].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[2].dstBinding = 2;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[2].descriptorCount = 1;
            writes[2].pBufferInfo = &particleOut;

            writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[3].dstBinding = 3;
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[3].descriptorCount = 1;
            writes[3].pBufferInfo = &boxInfo;

            writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[4].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[4].dstBinding = 4;
            writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[4].descriptorCount = 1;
            writes[4].pBufferInfo = &cellInfo;

            writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[5].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[5].dstBinding = 5;
            writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[5].descriptorCount = 1;
            writes[5].pBufferInfo = &ngbrCntInfo;

            writes[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[6].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[6].dstBinding = 6;
            writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[6].descriptorCount = 1;
            writes[6].pBufferInfo = &ngbrCpyInfo;

            writes[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[7].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[7].dstBinding = 7;
            writes[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[7].descriptorCount = 1;
            writes[7].pBufferInfo = &particleInCellInfo;

            writes[8].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[8].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[8].dstBinding = 8;
            writes[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[8].descriptorCount = 1;
            writes[8].pBufferInfo = &cellOffsetInfo;

            writes[9].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[9].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[9].dstBinding = 9;
            writes[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[9].descriptorCount = 1;
            writes[9].pBufferInfo = &sortedInfo;

            writes[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[10].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[10].dstBinding = 10;
            writes[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[10].descriptorCount = 1;
            writes[10].pBufferInfo = &foamIn;

            writes[11].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[11].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[11].dstBinding = 11;
            writes[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[11].descriptorCount = 1;
            writes[11].pBufferInfo = &foamOut;

            writes[12].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[12].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[12].dstBinding = 12;
            writes[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[12].descriptorCount = 1;
            writes[12].pBufferInfo = &foamArgsInfo;

            writes[13].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[13].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[13].dstBinding = 13;
            writes[13].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[13].descriptorCount = 1;
            writes[13].pBufferInfo = &predPosInfo;

            writes[14].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[14].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[14].dstBinding = 14;
            writes[14].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[14].descriptorCount = 1;
            writes[14].pBufferInfo = &predVelInfo;

            writes[15].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[15].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[15].dstBinding = 15;
            writes[15].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[15].descriptorCount = 1;
            writes[15].pBufferInfo = &pressureInfo;

            writes[16].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[16].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[16].dstBinding = 16;
            writes[16].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[16].descriptorCount = 1;
            writes[16].pBufferInfo = &pressureAccelInfo;

            writes[17].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[17].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[17].dstBinding = 17;
            writes[17].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[17].descriptorCount = 1;
            writes[17].pBufferInfo = &densityAdvInfo;

            writes[18].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[18].dstSet = m_descriptorSets[static_cast<size_t>(readIdx)];
            writes[18].dstBinding = 18;
            writes[18].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[18].descriptorCount = 1;
            writes[18].pBufferInfo = &scalingInfo;

            vkUpdateDescriptorSets(m_context->getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    void updateScalingFactor() {
        if (!m_context || !m_pcisphScalingFactor) return;

        const float pr = std::max(1e-6f, m_params.particleRadius);
        const float h = 4.0f * pr;
        const float diam = 2.0f * pr;
        const float hSq = h * h;

        const float volume = 0.8f * diam * diam * diam;

        const float coffGradCubic = 48.0f / (PI * std::pow(h, 3.0f));

        auto gradW = [&](const glm::vec3& r) {
            const float radiusSq = glm::dot(r, r);
            if (radiusSq >= hSq) return glm::vec3(0.0f);

            const float rl = std::sqrt(std::max(radiusSq, 0.0f));
            const float q = rl / h;
            if (rl <= 1.0e-9f || q > 1.0f) return glm::vec3(0.0f);

            const glm::vec3 gradq = r / (rl * h);
            if (q <= 0.5f) {
                return coffGradCubic * q * (3.0f * q - 2.0f) * gradq;
            }

            const float factor = 1.0f - q;
            return coffGradCubic * (-(factor * factor)) * gradq;
        };

        glm::vec3 sumGradW(0.0f);
        float sumGradW2 = 0.0f;

        for (float x = -h; x <= h + 1e-6f; x += diam) {
            for (float y = -h; y <= h + 1e-6f; y += diam) {
                for (float z = -h; z <= h + 1e-6f; z += diam) {
                    const glm::vec3 r(x, y, z);
                    if (glm::dot(r, r) >= hSq) continue;
                    const glm::vec3 g = gradW(r);
                    sumGradW += g;
                    sumGradW2 += glm::dot(g, g);
                }
            }
        }

        const float beta = 2.0f * volume * volume;
        const float denom = beta * (glm::dot(sumGradW, sumGradW) + sumGradW2);

        float factor = 0.0f;
        if (denom > 1e-12f) {
            factor = 1.0f / denom;
        }

        const float data[2] = {factor, volume};
        m_pcisphScalingFactor->copyTo(data, sizeof(data));
        m_pcisphScalingFactor->flush(VK_WHOLE_SIZE);
    }

    FluidParams m_params{};

    bool m_initialized = false;
    float m_time = 0.0f;
    VulkanContext* m_context = nullptr;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};
    int m_readIdx = 0;

    std::unique_ptr<Buffer> m_solverUboBuffer;
    std::unique_ptr<Buffer> m_boxUboBuffer;

    std::array<std::unique_ptr<Buffer>, 2> m_particleBuffers;
    std::array<std::unique_ptr<Buffer>, 2> m_foamBuffers;
    std::unique_ptr<Buffer> m_foamArgs;
    uint32_t m_foamMaxParticles = 0;
    std::unique_ptr<Buffer> m_cellInfo;
    std::unique_ptr<Buffer> m_neighborCount;
    std::unique_ptr<Buffer> m_neighborCpyCount;
    std::unique_ptr<Buffer> m_particleInCell;
    std::unique_ptr<Buffer> m_cellOffset;
    std::unique_ptr<Buffer> m_sortedParticleIndices;

    std::unique_ptr<Buffer> m_pcisphPredictedPosition;
    std::unique_ptr<Buffer> m_pcisphPredictedVelocity;
    std::unique_ptr<Buffer> m_pcisphPressure;
    std::unique_ptr<Buffer> m_pcisphPressureAccel;
    std::unique_ptr<Buffer> m_pcisphDensityAdv;
    std::unique_ptr<Buffer> m_pcisphScalingFactor;

    int m_maxParticles = 1;
    uint32_t m_numFluidParticles = 1;
    uint32_t m_numGhostParticles = 0;
    uint32_t m_numParticles = 1;
    uint32_t m_gridCount = 1;
    float m_spaceSize = 0.0f;

    int32_t m_injectSeed = 1;
    float m_emitterCarry = 0.0f;

    std::unique_ptr<ComputePipeline> m_pipelinePrepare;
    std::unique_ptr<ComputePipeline> m_pipelinePredict;
    std::unique_ptr<ComputePipeline> m_pipelineDensityAdv;
    std::unique_ptr<ComputePipeline> m_pipelinePressureUpdate;
    std::unique_ptr<ComputePipeline> m_pipelinePressureAccel;
    std::unique_ptr<ComputePipeline> m_pipelineIntegrate;

    std::unique_ptr<ComputePipeline> m_pipelineResetGrid;
    std::unique_ptr<ComputePipeline> m_pipelinePartition;
    std::unique_ptr<ComputePipeline> m_pipelineMergeSort1;
    std::unique_ptr<ComputePipeline> m_pipelineMergeSort2;
    std::unique_ptr<ComputePipeline> m_pipelineMergeSortAll;
    std::unique_ptr<ComputePipeline> m_pipelineIndexMapped;
};

class Mpm2GpuFluidSolver final : public IFluidSolver {
public:
    const char* name() const override { return "MPM2"; }

    struct Mpm2CellGpu {
        int32_t vx;
        int32_t vy;
        int32_t vz;
        int32_t mass;
    };

    struct alignas(16) Mpm2AffineGpu {
        alignas(16) glm::vec4 c0;
        alignas(16) glm::vec4 c1;
        alignas(16) glm::vec4 c2;
    };

    struct alignas(16) Mpm2SimParamsUBO {
        alignas(16) glm::vec4 real_box_size;
        alignas(16) glm::vec4 init_box_size;
        alignas(16) glm::vec4 world_min;
        alignas(16) glm::vec4 world_size;
        uint32_t cellCount;
        uint32_t particleCount;
        float gravity;
        float fixed_point_multiplier;
        float dt;
        float stiffness;
        float rest_density;
        float viscosity;
        float flip_ratio;
        float pad0;
        float pad1;
        float pad2;
    };

    void init(VulkanContext& context) override {
        if (m_initialized) return;

        m_context = &context;

        VkDescriptorPoolSize poolSizes[2]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSizes[0].descriptorCount = 4;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[1].descriptorCount = 16;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = 1;
        VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

        std::array<VkDescriptorSetLayoutBinding, 5> bindings{};

        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[4].binding = 8;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(context.getDevice(), &layoutInfo, nullptr, &m_descriptorSetLayout));

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &m_descriptorSetLayout;
        VK_CHECK(vkCreatePipelineLayout(context.getDevice(), &pipelineLayoutInfo, nullptr, &m_pipelineLayout));

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = m_descriptorPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &m_descriptorSetLayout;
        VK_CHECK(vkAllocateDescriptorSets(context.getDevice(), &allocInfo, &m_descriptorSet));

        m_simParamsUbo = Buffer::createUniformBuffer(context, sizeof(Mpm2SimParamsUBO));
        m_simParamsUbo->map();

        buildInitialParticles();
        createBuffers();
        uploadInitialState();
        updateSimParamsUbo(1.0f / 60.0f);
        updateDescriptorSet();

        m_pipelineClearGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm2_clear_grid.comp.spv", m_pipelineLayout);
        m_pipelineP2G1 = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm2_p2g_1.comp.spv", m_pipelineLayout);
        m_pipelineP2G2 = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm2_p2g_2.comp.spv", m_pipelineLayout);
        m_pipelineUpdateGrid = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm2_update_grid.comp.spv", m_pipelineLayout);
        m_pipelineG2P = std::make_unique<ComputePipeline>(context, "shaders/fluid/mpm2_g2p.comp.spv", m_pipelineLayout);

        m_initialized = true;
    }

    ~Mpm2GpuFluidSolver() override {
        if (!m_context) return;
        m_context->waitIdle();

        m_pipelineG2P.reset();
        m_pipelineUpdateGrid.reset();
        m_pipelineP2G2.reset();
        m_pipelineP2G1.reset();
        m_pipelineClearGrid.reset();

        m_prevCellBuffer.reset();
        m_affineBuffer.reset();
        m_particleBuffer.reset();
        m_cellBuffer.reset();

        m_simParamsUbo.reset();

        VkDevice device = m_context->getDevice();
        if (m_pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
            m_pipelineLayout = VK_NULL_HANDLE;
        }
        if (m_descriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, m_descriptorSetLayout, nullptr);
            m_descriptorSetLayout = VK_NULL_HANDLE;
        }
        if (m_descriptorPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
            m_descriptorPool = VK_NULL_HANDLE;
        }
    }

    void reset() override {
        m_time = 0.0f;
        resetEmitter();
        if (!m_initialized || !m_context) return;
        buildInitialParticles();
        uploadInitialState();
    }

    void resetEmitter() override {
        m_emitterCarry = 0.0f;
        m_injectSeed = 1u;
    }

    void step(float dt) override {
        m_time += dt;
    }

    void record(VkCommandBuffer commandBuffer, float dt) override {
        if (!m_initialized || !m_context) return;
        if (!m_pipelineClearGrid || !m_pipelineP2G1 || !m_pipelineP2G2 || !m_pipelineUpdateGrid || !m_pipelineG2P) return;
        if (!m_simParamsUbo || !m_cellBuffer || !m_particleBuffer || !m_affineBuffer || !m_prevCellBuffer) return;

        dt = std::min(dt, 1.0f / 60.0f);
        m_lastFrameDt = dt;

        {
            glm::ivec3 desired = m_params.flipGridResolution;
            desired = glm::max(desired, glm::ivec3(1));
            desired = glm::clamp(desired, glm::ivec3(16), glm::ivec3(256));
            const glm::uvec3 desiredU = glm::uvec3(desired);
            if (desiredU != m_gridResolution) {
                m_context->waitIdle();
                createBuffers();
                updateDescriptorSet();
            }
        }

        {
            const uint32_t maxActiveParticles = static_cast<uint32_t>(
                std::clamp(m_params.maxParticles, 1, m_maxParticles)
            );
            if (m_numParticles > maxActiveParticles) {
                m_numParticles = maxActiveParticles;
            }

            const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
            const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);

            const float pr = std::max(1e-6f, m_params.particleRadius);
            const float diam = 2.0f * pr;

            const bool waterColumn = m_params.emitterWaterColumn;
            const bool emitEnabled = waterColumn;
            float emitRate = m_params.emitterWaterRate;
            float emitSpeed = m_params.emitterWaterSpeed;
            float emitRadius = std::max(pr, m_params.emitterWaterRadius);
            glm::vec3 emitterPos{0.0f};
            glm::vec3 emitterDir{0.0f};

            if (waterColumn) {
                const int side = std::clamp(m_params.emitterWaterSide, 0, 1);
                emitterDir = (side == 0) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(-1.0f, 0.0f, 0.0f);

                float nozzleR = std::max(0.0f, emitRadius - pr);

                const float innerYMin = bmin.y + pr;
                const float innerYMax = bmax.y - pr;
                const float innerZMin = bmin.z + pr;
                const float innerZMax = bmax.z - pr;
                const float yClampMin = std::min(innerYMin, innerYMax);
                const float yClampMax = std::max(innerYMin, innerYMax);
                const float zClampMin = std::min(innerZMin, innerZMax);
                const float zClampMax = std::max(innerZMin, innerZMax);
                float y = std::clamp(m_params.emitterWaterCenterY, yClampMin, yClampMax);
                float z = std::clamp(m_params.emitterWaterCenterZ, zClampMin, zClampMax);

                const float maxNozzleY = std::max(0.0f, std::min(y - innerYMin, innerYMax - y));
                const float maxNozzleZ = std::max(0.0f, std::min(z - innerZMin, innerZMax - z));
                const float maxNozzle = std::min(maxNozzleY, maxNozzleZ);
                nozzleR = std::min(nozzleR, maxNozzle);
                emitRadius = nozzleR + pr;

                const float xBase = (side == 0) ? (bmin.x + pr) : (bmax.x - pr);
                emitterPos = glm::vec3(xBase, y, z);
            }

            uint32_t spawnCount = 0u;
            uint32_t maxPerLayer = 1u;
            uint32_t spawnLayers = 0u;

            glm::vec3 emitDirN = emitterDir;
            {
                const float len = glm::length(emitDirN);
                if (len < 1e-8f) {
                    emitDirN = glm::vec3(1.0f, 0.0f, 0.0f);
                } else {
                    emitDirN /= len;
                }
            }

            glm::vec3 emitT{0.0f};
            glm::vec3 emitB{0.0f};
            {
                const glm::vec3 ref = (std::abs(emitDirN.y) < 0.99f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
                emitT = glm::normalize(glm::cross(ref, emitDirN));
                emitB = glm::normalize(glm::cross(emitDirN, emitT));
            }

            if (waterColumn) {
                emitterPos += emitDirN * (emitRadius + pr);
            }

            if (emitEnabled && emitRate > 0.0f && m_numParticles < maxActiveParticles) {
                const uint32_t available = maxActiveParticles - m_numParticles;
                if (available > 0u) {
                    const float nozzleR = std::max(0.0f, emitRadius - pr);

                    constexpr float PACKING = 0.98f;
                    const float inPlaneSpacing = std::max(1e-6f, diam * PACKING);
                    const float rowStep = inPlaneSpacing * 0.8660254f;
                    const float axialSpacing = inPlaneSpacing;

                    std::vector<glm::vec2> diskPts;
                    if (nozzleR <= 1e-6f) {
                        diskPts.emplace_back(0.0f, 0.0f);
                    } else {
                        const float r2 = nozzleR * nozzleR;
                        const int maxJ = std::max(0, static_cast<int>(std::floor(nozzleR / std::max(rowStep, 1e-6f))));
                        diskPts.reserve(static_cast<size_t>((2 * maxJ + 1) * (2 * maxJ + 1)));
                        for (int j = -maxJ; j <= maxJ; ++j) {
                            const float yRow = static_cast<float>(j) * rowStep;
                            const float y2 = yRow * yRow;
                            if (y2 > r2) continue;

                            const float xOffset = (j & 1) ? (0.5f * inPlaneSpacing) : 0.0f;
                            const float maxX = std::sqrt(std::max(0.0f, r2 - y2));
                            const int maxI = std::max(0, static_cast<int>(std::floor((maxX - xOffset) / inPlaneSpacing)));
                            for (int i = -maxI; i <= maxI; ++i) {
                                const float xCol = static_cast<float>(i) * inPlaneSpacing + xOffset;
                                const float d2 = xCol * xCol + y2;
                                if (d2 <= r2 + 1e-6f) {
                                    diskPts.emplace_back(xCol, yRow);
                                }
                            }
                        }
                        if (diskPts.empty()) {
                            diskPts.emplace_back(0.0f, 0.0f);
                        }
                    }
                    const uint32_t diskCapacity = std::max(1u, static_cast<uint32_t>(diskPts.size()));

                    const uint32_t layersByTravel = static_cast<uint32_t>(
                        std::ceil((emitSpeed * std::max(0.0f, dt)) / std::max(axialSpacing, 1e-6f))
                    );
                    const uint32_t minAxialLayers = std::clamp(
                        std::max(3u, layersByTravel),
                        1u,
                        32u
                    );

                    float rateScale = 1.0f;
                    {
                        constexpr float REF_RADIUS = 0.08f;
                        const float refNozzleR = std::max(0.0f, REF_RADIUS - pr);
                        if (refNozzleR > 1e-6f && nozzleR > refNozzleR) {
                            rateScale = (nozzleR * nozzleR) / (refNozzleR * refNozzleR);
                        }
                    }
                    rateScale = std::min(rateScale, 16.0f);

                    m_emitterCarry += (emitRate * rateScale) * std::max(0.0f, dt);
                    const uint32_t desired = static_cast<uint32_t>(m_emitterCarry);

                    spawnCount = std::min(desired, available);

                    constexpr uint32_t MAX_LAYERS = 32u;
                    spawnLayers = std::clamp(
                        std::max(minAxialLayers, (spawnCount + diskCapacity - 1u) / diskCapacity),
                        1u,
                        MAX_LAYERS
                    );

                    spawnCount = std::min(spawnCount, std::min(available, diskCapacity * spawnLayers));
                    maxPerLayer = std::max(1u, (spawnCount + spawnLayers - 1u) / spawnLayers);

                    m_emitterCarry = std::max(0.0f, m_emitterCarry - static_cast<float>(spawnCount));
                } else {
                    m_emitterCarry = 0.0f;
                }
            }

            if (spawnCount > 0u) {
                const uint32_t baseIndex = m_numParticles;
                const glm::vec3 minPos = bmin + glm::vec3(pr);
                const glm::vec3 maxPos = bmax - glm::vec3(pr);
                const float nozzleR = std::max(0.0f, emitRadius - pr);

                constexpr float PACKING = 0.98f;
                const float inPlaneSpacing = std::max(1e-6f, diam * PACKING);
                const float rowStep = inPlaneSpacing * 0.8660254f;
                const float axialSpacing = inPlaneSpacing;

                std::vector<glm::vec2> diskPts;
                if (nozzleR <= 1e-6f) {
                    diskPts.emplace_back(0.0f, 0.0f);
                } else {
                    const float r2 = nozzleR * nozzleR;
                    const int maxJ = std::max(0, static_cast<int>(std::floor(nozzleR / std::max(rowStep, 1e-6f))));
                    diskPts.reserve(static_cast<size_t>((2 * maxJ + 1) * (2 * maxJ + 1)));
                    for (int j = -maxJ; j <= maxJ; ++j) {
                        const float yRow = static_cast<float>(j) * rowStep;
                        const float y2 = yRow * yRow;
                        if (y2 > r2) continue;

                        const float xOffset = (j & 1) ? (0.5f * inPlaneSpacing) : 0.0f;
                        const float maxX = std::sqrt(std::max(0.0f, r2 - y2));
                        const int maxI = std::max(0, static_cast<int>(std::floor((maxX - xOffset) / inPlaneSpacing)));
                        for (int i = -maxI; i <= maxI; ++i) {
                            const float xCol = static_cast<float>(i) * inPlaneSpacing + xOffset;
                            const float d2 = xCol * xCol + y2;
                            if (d2 <= r2 + 1e-6f) {
                                diskPts.emplace_back(xCol, yRow);
                            }
                        }
                    }
                    if (diskPts.empty()) {
                        diskPts.emplace_back(0.0f, 0.0f);
                    }
                }

                auto xorshift32 = [](uint32_t& s) {
                    s ^= (s << 13);
                    s ^= (s >> 17);
                    s ^= (s << 5);
                    return s;
                };
                auto rand01 = [&](uint32_t& s) {
                    const uint32_t r = xorshift32(s);
                    return static_cast<float>(r) * (1.0f / 4294967296.0f);
                };

                std::vector<PBFParticleGpu> gpu;
                gpu.resize(static_cast<size_t>(spawnCount));

                uint32_t seed = m_injectSeed;
                for (uint32_t i = 0u; i < spawnCount; ++i) {
                    const uint32_t layer = (maxPerLayer > 0u) ? (i / maxPerLayer) : 0u;

                    const uint32_t inLayer = (maxPerLayer > 0u) ? (i - layer * maxPerLayer) : 0u;
                    const glm::vec2 q = (inLayer < diskPts.size()) ? diskPts[inLayer] : glm::vec2(0.0f, 0.0f);
                    glm::vec3 p = emitterPos + emitT * q.x + emitB * q.y + emitDirN * (static_cast<float>(layer) * axialSpacing);

                    const float jx = (rand01(seed) - 0.5f) * (0.15f * pr);
                    const float jy = (rand01(seed) - 0.5f) * (0.15f * pr);
                    const float ja = (rand01(seed) - 0.5f) * (0.25f * axialSpacing);
                    p += emitT * jx + emitB * jy + emitDirN * ja;
                    p = glm::clamp(p, minPos, maxPos);

                    gpu[i].Location = glm::vec4(p, 0.0f);
                    gpu[i].Velocity = glm::vec4(emitDirN * emitSpeed, 0.0f);
                    gpu[i].DeltaLocation = glm::vec4(0.0f);
                    gpu[i].TmpVelocity = glm::vec4(0.0f);
                }
                m_injectSeed = seed;

                const VkDeviceSize bytesP = static_cast<VkDeviceSize>(spawnCount) * sizeof(PBFParticleGpu);
                const VkDeviceSize dstOffsetP = static_cast<VkDeviceSize>(baseIndex) * sizeof(PBFParticleGpu);

                ensureInjectUploadBuffer(bytesP);
                if (m_injectUploadParticles) {
                    m_injectUploadParticles->copyTo(gpu.data(), bytesP);
                    m_injectUploadParticles->flush(bytesP);

                    VkBufferMemoryBarrier preCopy{};
                    preCopy.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                    preCopy.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                    preCopy.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    preCopy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    preCopy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    preCopy.buffer = m_particleBuffer->getBuffer();
                    preCopy.offset = 0;
                    preCopy.size = VK_WHOLE_SIZE;
                    vkCmdPipelineBarrier(
                        commandBuffer,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0,
                        0,
                        nullptr,
                        1,
                        &preCopy,
                        0,
                        nullptr
                    );

                    VkBufferCopy region{};
                    region.srcOffset = 0;
                    region.dstOffset = dstOffsetP;
                    region.size = bytesP;
                    vkCmdCopyBuffer(commandBuffer, m_injectUploadParticles->getBuffer(), m_particleBuffer->getBuffer(), 1, &region);

                    VkBufferMemoryBarrier postCopy{};
                    postCopy.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                    postCopy.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    postCopy.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                    postCopy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    postCopy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    postCopy.buffer = m_particleBuffer->getBuffer();
                    postCopy.offset = 0;
                    postCopy.size = VK_WHOLE_SIZE;
                    vkCmdPipelineBarrier(
                        commandBuffer,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        0,
                        nullptr,
                        1,
                        &postCopy,
                        0,
                        nullptr
                    );

                    m_numParticles += spawnCount;
                }
            }
        }

        const int substeps = std::max(1, m_params.mpm2Substeps);
        const float stepDt = dt / static_cast<float>(substeps);

        VkDescriptorSet set = m_descriptorSet;
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);

        VkMemoryBarrier memoryBarrier{};
        memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memoryBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        const uint32_t wgParticles = (m_numParticles + 255u) / 256u;
        const uint32_t wgCells = (m_cellCount + 255u) / 256u;

        for (int s = 0; s < substeps; ++s) {
            updateSimParamsUbo(stepDt);

            m_pipelineClearGrid->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgCells, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

            m_pipelineP2G1->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

            m_pipelineP2G2->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

            m_pipelineUpdateGrid->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgCells, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);

            m_pipelineG2P->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, wgParticles, 1, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
        }
    }

    void setParams(const FluidParams& params) override {
        const FluidParams old = m_params;

        m_params = params;
        m_params.flipGridResolution = glm::max(m_params.flipGridResolution, glm::ivec3(1));
        m_params.flipGridResolution = glm::clamp(m_params.flipGridResolution, glm::ivec3(16), glm::ivec3(256));
        m_params.mpm2Substeps = std::max(1, m_params.mpm2Substeps);
        m_params.mpm2Stiffness = std::max(0.0f, m_params.mpm2Stiffness);
        m_params.mpm2RestDensity = std::max(1e-6f, m_params.mpm2RestDensity);
        m_params.mpm2Viscosity = std::max(0.0f, m_params.mpm2Viscosity);
        m_params.mpm2FlipRatio = std::clamp(m_params.mpm2FlipRatio, 0.0f, 1.0f);

        const auto nearlyEqual = [](float a, float b, float eps) {
            return std::abs(a - b) <= eps;
        };

        bool needRebuildInitial = false;
        if (old.maxParticles != m_params.maxParticles) {
            needRebuildInitial = true;
        }
        if (!nearlyEqual(old.particleRadius, m_params.particleRadius, 1e-6f)) {
            needRebuildInitial = true;
        }
        if (old.boundsMin != m_params.boundsMin || old.boundsMax != m_params.boundsMax) {
            needRebuildInitial = true;
        }

        if (m_initialized && m_context) {
            if (needRebuildInitial) {
                m_context->waitIdle();
                buildInitialParticles();

                const int desiredMax = std::max(1, m_params.maxParticles);
                const VkDeviceSize desiredParticleBytes = static_cast<VkDeviceSize>(desiredMax) * sizeof(PBFParticleGpu);
                const VkDeviceSize desiredAffineBytes = static_cast<VkDeviceSize>(desiredMax) * sizeof(Mpm2AffineGpu);

                const bool needResize = (!m_particleBuffer) || (!m_affineBuffer) ||
                                        (m_particleBuffer->getSize() != desiredParticleBytes) ||
                                        (m_affineBuffer->getSize() != desiredAffineBytes);
                if (needResize) {
                    createBuffers();
                    updateDescriptorSet();
                } else {
                    std::vector<Mpm2AffineGpu> zeros(static_cast<size_t>(desiredMax));
                    for (auto& a : zeros) {
                        a.c0 = glm::vec4(0.0f);
                        a.c1 = glm::vec4(0.0f);
                        a.c2 = glm::vec4(0.0f);
                    }
                    m_affineBuffer = Buffer::createStorageBuffer(*m_context, desiredAffineBytes, zeros.data());
                    updateDescriptorSet();
                }
                uploadInitialState();
            }

            if (m_simParamsUbo) {
                updateSimParamsUbo(m_lastFrameDt);
            }
        }
    }

    const FluidParams& getParams() const override { return m_params; }

    VkBuffer getRenderParticleBuffer() const override {
        if (!m_particleBuffer) return VK_NULL_HANDLE;
        return m_particleBuffer->getBuffer();
    }

    uint32_t getRenderParticleCount() const override { return m_numParticles; }
    uint32_t getRenderParticleStride() const override { return static_cast<uint32_t>(sizeof(PBFParticleGpu)); }

    VkDeviceSize getRenderParticleBufferSize() const override {
        if (m_particleBuffer) {
            return m_particleBuffer->getSize();
        }
        return 0;
    }

private:
    void ensureInjectUploadBuffer(VkDeviceSize particleBytes) {
        if (!m_context) return;
        if (particleBytes == 0) return;

        if (!m_injectUploadParticles || m_injectUploadParticles->getSize() < particleBytes) {
            m_injectUploadParticles = std::make_unique<Buffer>(
                *m_context,
                particleBytes,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            m_injectUploadParticles->map();
        }
    }

    void buildInitialParticles() {
        m_maxParticles = std::max(1, m_params.maxParticles);
        m_initParticles.clear();
        m_initParticles.resize(static_cast<size_t>(m_maxParticles));

        const float pr = std::max(1e-6f, m_params.particleRadius);
        const float diam = 2.0f * pr;

        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 margin = glm::vec3(2.0f * pr);
        const glm::vec3 safeMin = bmin + margin;
        const glm::vec3 safeMax = glm::max(bmax - margin, safeMin);

        const glm::vec3 safeExtent = glm::max(safeMax - safeMin, glm::vec3(1e-6f));
        const glm::vec3 fillMin = glm::clamp(safeMin + safeExtent * glm::vec3(0.05f, 0.05f, 0.05f), safeMin, safeMax);
        const glm::vec3 fillMax = glm::clamp(safeMin + safeExtent * glm::vec3(0.65f, 0.85f, 0.65f), fillMin, safeMax);

        const float xStep = diam;
        const float zStep = diam * 0.8660254037844386f;
        const float yStep = diam * 0.8164965809277260f;
        const float layerZShift = zStep / 3.0f;

        const uint32_t maxP = static_cast<uint32_t>(m_maxParticles);
        uint32_t count = 0;
        for (uint32_t layer = 0; count < maxP; ++layer) {
            const float y = fillMin.y + static_cast<float>(layer) * yStep;
            if (y > fillMax.y) break;

            const float zBase = fillMin.z + ((layer & 1u) ? layerZShift : 0.0f);
            for (uint32_t row = 0; count < maxP; ++row) {
                const float z = zBase + static_cast<float>(row) * zStep;
                if (z > fillMax.z) break;

                const float xBase = fillMin.x + ((row & 1u) ? (0.5f * diam) : 0.0f) + ((layer & 1u) ? (0.5f * diam) : 0.0f);
                for (uint32_t col = 0; count < maxP; ++col) {
                    const float x = xBase + static_cast<float>(col) * xStep;
                    if (x > fillMax.x) break;

                    const glm::vec3 p(x, y, z);
                    m_initParticles[count].Location = glm::vec4(p, 0.0f);
                    m_initParticles[count].Velocity = glm::vec4(0.0f);
                    m_initParticles[count].DeltaLocation = glm::vec4(0.0f);
                    m_initParticles[count].TmpVelocity = glm::vec4(0.0f);
                    count++;
                }
            }
        }

        m_numParticles = std::max(1u, std::min(count, static_cast<uint32_t>(std::max(1, m_maxParticles))));
    }

    void createBuffers() {
        if (!m_context) return;

        glm::ivec3 r = m_params.flipGridResolution;
        r = glm::max(r, glm::ivec3(1));
        r = glm::clamp(r, glm::ivec3(16), glm::ivec3(256));
        m_gridResolution = glm::uvec3(r);

        const uint64_t N64 = static_cast<uint64_t>(m_gridResolution.x) * static_cast<uint64_t>(m_gridResolution.y) * static_cast<uint64_t>(m_gridResolution.z);
        m_cellCount = static_cast<uint32_t>(std::min<uint64_t>(N64, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));

        const VkDeviceSize cellBytes = static_cast<VkDeviceSize>(m_cellCount) * sizeof(Mpm2CellGpu);
        const VkDeviceSize particleBytes = static_cast<VkDeviceSize>(m_maxParticles) * sizeof(PBFParticleGpu);
        const VkDeviceSize affineBytes = static_cast<VkDeviceSize>(m_maxParticles) * sizeof(Mpm2AffineGpu);

        m_cellBuffer = Buffer::createStorageBuffer(*m_context, cellBytes);
        m_prevCellBuffer = Buffer::createStorageBuffer(*m_context, cellBytes);

        {
            std::vector<Mpm2AffineGpu> zeros(static_cast<size_t>(m_maxParticles));
            for (auto& a : zeros) {
                a.c0 = glm::vec4(0.0f);
                a.c1 = glm::vec4(0.0f);
                a.c2 = glm::vec4(0.0f);
            }
            m_affineBuffer = Buffer::createStorageBuffer(*m_context, affineBytes, zeros.data());
        }

        if (!m_particleBuffer) {
            m_particleBuffer = Buffer::createVertexBuffer(*m_context, particleBytes, m_initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        } else {
            m_particleBuffer = Buffer::createVertexBuffer(*m_context, particleBytes, m_initParticles.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
    }

    void uploadInitialState() {
        if (!m_context) return;
        if (!m_particleBuffer || m_initParticles.empty()) return;

        const VkDeviceSize particleBytes = static_cast<VkDeviceSize>(m_maxParticles) * sizeof(PBFParticleGpu);

        m_context->waitIdle();
        auto staging = Buffer::createStagingBuffer(*m_context, particleBytes, m_initParticles.data());
        VkCommandBuffer commandBuffer = m_context->beginSingleTimeCommands();

        VkBufferMemoryBarrier preCopy{};
        preCopy.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        preCopy.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        preCopy.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        preCopy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preCopy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preCopy.buffer = m_particleBuffer->getBuffer();
        preCopy.offset = 0;
        preCopy.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            nullptr,
            1,
            &preCopy,
            0,
            nullptr
        );

        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = 0;
        region.size = particleBytes;
        vkCmdCopyBuffer(commandBuffer, staging->getBuffer(), m_particleBuffer->getBuffer(), 1, &region);

        VkBufferMemoryBarrier postCopy{};
        postCopy.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        postCopy.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        postCopy.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        postCopy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postCopy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postCopy.buffer = m_particleBuffer->getBuffer();
        postCopy.offset = 0;
        postCopy.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            nullptr,
            1,
            &postCopy,
            0,
            nullptr
        );

        m_context->endSingleTimeCommands(commandBuffer);
    }

    void updateSimParamsUbo(float frameDt) {
        if (!m_simParamsUbo) return;

        const glm::vec3 bmin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 bmax = glm::max(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 worldSize = glm::max(bmax - bmin, glm::vec3(1e-6f));
        const glm::vec3 realBox = glm::vec3(m_gridResolution);

        Mpm2SimParamsUBO ubo{};
        ubo.real_box_size = glm::vec4(realBox, 0.0f);
        ubo.init_box_size = glm::vec4(realBox, 0.0f);
        ubo.world_min = glm::vec4(bmin, 0.0f);
        ubo.world_size = glm::vec4(worldSize, 0.0f);
        ubo.cellCount = m_cellCount;
        ubo.particleCount = m_numParticles;
        ubo.gravity = m_params.gravity.y * (realBox.y / worldSize.y);
        ubo.fixed_point_multiplier = 1e6f;
        ubo.dt = frameDt;
        ubo.stiffness = m_params.mpm2Stiffness;
        ubo.rest_density = m_params.mpm2RestDensity;
        ubo.viscosity = m_params.mpm2Viscosity;
        ubo.flip_ratio = m_params.mpm2FlipRatio;

        m_simParamsUbo->copyTo(&ubo, sizeof(ubo));
    }

    void updateDescriptorSet() {
        if (!m_context) return;
        if (!m_simParamsUbo || !m_cellBuffer || !m_particleBuffer || !m_affineBuffer || !m_prevCellBuffer) return;

        VkDescriptorBufferInfo uboInfo{};
        uboInfo.buffer = m_simParamsUbo->getBuffer();
        uboInfo.offset = 0;
        uboInfo.range = sizeof(Mpm2SimParamsUBO);

        VkDescriptorBufferInfo cellInfo{};
        cellInfo.buffer = m_cellBuffer->getBuffer();
        cellInfo.offset = 0;
        cellInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo particleInfo{};
        particleInfo.buffer = m_particleBuffer->getBuffer();
        particleInfo.offset = 0;
        particleInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo affineInfo{};
        affineInfo.buffer = m_affineBuffer->getBuffer();
        affineInfo.offset = 0;
        affineInfo.range = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo prevInfo{};
        prevInfo.buffer = m_prevCellBuffer->getBuffer();
        prevInfo.offset = 0;
        prevInfo.range = VK_WHOLE_SIZE;

        std::array<VkWriteDescriptorSet, 5> writes{};

        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = m_descriptorSet;
        writes[0].dstBinding = 0;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].descriptorCount = 1;
        writes[0].pBufferInfo = &uboInfo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = m_descriptorSet;
        writes[1].dstBinding = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].descriptorCount = 1;
        writes[1].pBufferInfo = &cellInfo;

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = m_descriptorSet;
        writes[2].dstBinding = 2;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2].descriptorCount = 1;
        writes[2].pBufferInfo = &particleInfo;

        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3].dstSet = m_descriptorSet;
        writes[3].dstBinding = 3;
        writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[3].descriptorCount = 1;
        writes[3].pBufferInfo = &affineInfo;

        writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[4].dstSet = m_descriptorSet;
        writes[4].dstBinding = 8;
        writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[4].descriptorCount = 1;
        writes[4].pBufferInfo = &prevInfo;

        vkUpdateDescriptorSets(m_context->getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    FluidParams m_params{};

    bool m_initialized = false;
    float m_time = 0.0f;
    VulkanContext* m_context = nullptr;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_descriptorSet = VK_NULL_HANDLE;

    std::unique_ptr<Buffer> m_simParamsUbo;

    std::unique_ptr<Buffer> m_cellBuffer;
    std::unique_ptr<Buffer> m_prevCellBuffer;
    std::unique_ptr<Buffer> m_particleBuffer;
    std::unique_ptr<Buffer> m_affineBuffer;

    glm::uvec3 m_gridResolution{16, 16, 16};
    uint32_t m_cellCount = 1;

    float m_lastFrameDt = 1.0f / 60.0f;

    int m_maxParticles = 1;
    uint32_t m_numParticles = 1;
    std::vector<PBFParticleGpu> m_initParticles;

    float m_emitterCarry = 0.0f;
    uint32_t m_injectSeed = 1u;
    std::unique_ptr<Buffer> m_injectUploadParticles;

    std::unique_ptr<ComputePipeline> m_pipelineClearGrid;
    std::unique_ptr<ComputePipeline> m_pipelineP2G1;
    std::unique_ptr<ComputePipeline> m_pipelineP2G2;
    std::unique_ptr<ComputePipeline> m_pipelineUpdateGrid;
    std::unique_ptr<ComputePipeline> m_pipelineG2P;
};

std::unique_ptr<IFluidSolver> createFluidSolver(FluidSolverType type) {
    switch (type) {
        case FluidSolverType::PBF:
            return std::make_unique<PBFFluidSolver>();
        case FluidSolverType::SPH:
            return std::make_unique<WCSPHFluidSolver>();
        case FluidSolverType::MPM:
            return std::make_unique<MpmGpuFluidSolver>();
        case FluidSolverType::PCISPH:
            return std::make_unique<PCISPHFluidSolver>();
        case FluidSolverType::FLIP:
            return std::make_unique<FlipGpuFluidSolver>();
        case FluidSolverType::MPM2:
            return std::make_unique<Mpm2GpuFluidSolver>();
        default:
            return std::make_unique<PBFFluidSolver>();
    }
}

FluidSimulation::FluidSimulation(VulkanContext& context)
    : m_context(context) {}

FluidSimulation::~FluidSimulation() = default;

static FluidParams sanitizeFluidParamsForSolver(FluidSolverType type, const FluidParams& params) {
    FluidParams sanitized = params;
    {
        if (!std::isfinite(sanitized.pbfInitialFillRate) || sanitized.pbfInitialFillRate < 0.0f) {
            sanitized.pbfInitialFillRate = 0.0f;
        }
        if (!std::isfinite(sanitized.pbfInitialEmitterRadius) || sanitized.pbfInitialEmitterRadius < 0.0f) {
            sanitized.pbfInitialEmitterRadius = 0.0f;
        }
        if (!std::isfinite(sanitized.pbfInitialEmitterSpeed) || sanitized.pbfInitialEmitterSpeed < 0.0f) {
            sanitized.pbfInitialEmitterSpeed = 0.0f;
        }
        if (!std::isfinite(sanitized.pbfInitialEmitterConeAngleDeg) || sanitized.pbfInitialEmitterConeAngleDeg < 0.0f) {
            sanitized.pbfInitialEmitterConeAngleDeg = 0.0f;
        }
        sanitized.pbfInitialEmitterConeAngleDeg = std::clamp(sanitized.pbfInitialEmitterConeAngleDeg, 0.0f, 89.0f);
        if (!std::isfinite(sanitized.pbfInitialEmitterCenter.x) || !std::isfinite(sanitized.pbfInitialEmitterCenter.y) || !std::isfinite(sanitized.pbfInitialEmitterCenter.z)) {
            sanitized.pbfInitialEmitterCenter = glm::vec3(0.5f, 0.1f, 0.5f);
        }
        if (sanitized.pbfInitialSpawnVersion == 0u) {
            sanitized.pbfInitialSpawnVersion = 1u;
        }
    }
    {
        if (!std::isfinite(sanitized.pbfTriangleColliderThickness) || sanitized.pbfTriangleColliderThickness < 0.0f) {
            sanitized.pbfTriangleColliderThickness = 0.0f;
        }

        if (!std::isfinite(sanitized.pbfTriangleCouplingStrength) || sanitized.pbfTriangleCouplingStrength < 0.0f) {
            sanitized.pbfTriangleCouplingStrength = 0.0f;
        }
        if (!std::isfinite(sanitized.pbfTriangleCouplingAngularStrength) || sanitized.pbfTriangleCouplingAngularStrength < 0.0f) {
            sanitized.pbfTriangleCouplingAngularStrength = 0.0f;
        }
        if (!std::isfinite(sanitized.pbfTriangleCouplingMaxParticleDeltaV) || sanitized.pbfTriangleCouplingMaxParticleDeltaV < 0.0f) {
            sanitized.pbfTriangleCouplingMaxParticleDeltaV = 0.0f;
        }

        sanitized.pbfTriangleCouplingStrength = std::clamp(sanitized.pbfTriangleCouplingStrength, 0.0f, 1000.0f);
        sanitized.pbfTriangleCouplingAngularStrength = std::clamp(sanitized.pbfTriangleCouplingAngularStrength, 0.0f, 1000.0f);
        sanitized.pbfTriangleCouplingMaxParticleDeltaV = std::clamp(sanitized.pbfTriangleCouplingMaxParticleDeltaV, 0.0f, 1000.0f);
    }
    {
        glm::ivec3 r = sanitized.flipGridResolution;
        r = glm::max(r, glm::ivec3(1));
        r = glm::clamp(r, glm::ivec3(16), glm::ivec3(256));

        const uint64_t N = static_cast<uint64_t>(r.x) * static_cast<uint64_t>(r.y) * static_cast<uint64_t>(r.z);
        constexpr uint64_t kMaxWorkGroupsX = 65535ull;
        constexpr uint64_t kLocalSizeX = 256ull;
        constexpr uint64_t kMaxCells1DDispatch = kMaxWorkGroupsX * kLocalSizeX;
        if (N > kMaxCells1DDispatch) {
            const double scale = std::cbrt(static_cast<double>(kMaxCells1DDispatch) / std::max(1.0, static_cast<double>(N)));
            r.x = std::max(16, std::min(256, static_cast<int>(std::floor(static_cast<double>(r.x) * scale))));
            r.y = std::max(16, std::min(256, static_cast<int>(std::floor(static_cast<double>(r.y) * scale))));
            r.z = std::max(16, std::min(256, static_cast<int>(std::floor(static_cast<double>(r.z) * scale))));
        }

        sanitized.flipGridResolution = r;
    }
    if (type == FluidSolverType::MPM) {
        glm::ivec3 r = sanitized.mpmGridResolution;
        r = glm::max(r, glm::ivec3(1));
        r = glm::clamp(r, glm::ivec3(16), glm::ivec3(255));

        const uint64_t N = static_cast<uint64_t>(r.x) * static_cast<uint64_t>(r.y) * static_cast<uint64_t>(r.z);
        constexpr uint64_t kMaxWorkGroupsX = 65535ull;
        constexpr uint64_t kLocalSizeX = 256ull;
        constexpr uint64_t kMaxCells1DDispatch = kMaxWorkGroupsX * kLocalSizeX;
        if (N > kMaxCells1DDispatch) {
            const double scale = std::cbrt(static_cast<double>(kMaxCells1DDispatch) / std::max(1.0, static_cast<double>(N)));
            r.x = std::max(16, std::min(255, static_cast<int>(std::floor(static_cast<double>(r.x) * scale))));
            r.y = std::max(16, std::min(255, static_cast<int>(std::floor(static_cast<double>(r.y) * scale))));
            r.z = std::max(16, std::min(255, static_cast<int>(std::floor(static_cast<double>(r.z) * scale))));
        }

        sanitized.mpmGridResolution = r;
    }
    if (type == FluidSolverType::FLIP) {
        const float pr = std::max(1e-6f, sanitized.particleRadius);
        const float minExtentY = 16.0f * pr;

        const glm::vec3 bmin = glm::min(sanitized.boundsMin, sanitized.boundsMax);
        glm::vec3 bmax = glm::max(sanitized.boundsMin, sanitized.boundsMax);
        if ((bmax.y - bmin.y) < minExtentY) {
            bmax.y = bmin.y + minExtentY;
        }

        sanitized.boundsMin = bmin;
        sanitized.boundsMax = bmax;
    }
    return sanitized;
}

void FluidSimulation::ensureSolver() {
    if (m_solver) return;
    m_solver = createFluidSolver(m_solverType);

    const size_t idx = fluidSolverIndex(m_solverType);
    if (!m_savedParamsValid[idx]) {
        m_savedParams[idx] = getDefaultParamsForSolver(m_solverType);
        m_savedParamsValid[idx] = true;
    }
    m_savedParams[idx] = sanitizeFluidParamsForSolver(m_solverType, m_savedParams[idx]);
    m_solver->setParams(m_savedParams[idx]);
    m_solver->init(m_context);

    if (!m_sdfColliders.empty()) {
        m_solver->setSdfColliders(m_sdfColliders);
    }

    if (!m_triangleColliders.empty()) {
        m_solver->setTriangleColliders(m_triangleColliders);
    }
}

void FluidSimulation::setSolver(FluidSolverType type) {
    if (m_solverType == type && m_solver) return;

    if (m_solver) {
        const size_t oldIdx = fluidSolverIndex(m_solverType);
        m_savedParams[oldIdx] = m_solver->getParams();
        m_savedParamsValid[oldIdx] = true;
    }

    m_solverType = type;
    const size_t newIdx = fluidSolverIndex(m_solverType);
    if (!m_savedParamsValid[newIdx]) {
        m_savedParams[newIdx] = getDefaultParamsForSolver(m_solverType);
        m_savedParamsValid[newIdx] = true;
    }

    m_savedParams[newIdx] = sanitizeFluidParamsForSolver(m_solverType, m_savedParams[newIdx]);

    m_solver = createFluidSolver(m_solverType);
    m_solver->setParams(m_savedParams[newIdx]);
    m_solver->init(m_context);

    if (!m_sdfColliders.empty()) {
        m_solver->setSdfColliders(m_sdfColliders);
    }

    if (!m_triangleColliders.empty()) {
        m_solver->setTriangleColliders(m_triangleColliders);
    }
}

void FluidSimulation::setSdfColliders(const std::vector<SdfColliderInput>& colliders) {
    m_sdfColliders = colliders;
    ensureSolver();
    if (m_solver) {
        m_solver->setSdfColliders(m_sdfColliders);
    }
}

void FluidSimulation::setTriangleColliders(const std::vector<TriangleColliderInput>& colliders) {
    m_triangleColliders = colliders;
    ensureSolver();
    if (m_solver) {
        m_solver->setTriangleColliders(m_triangleColliders);
    }
}

uint32_t FluidSimulation::consumeSdfCouplingImpulses(std::vector<glm::vec3>& outLinear, std::vector<glm::vec3>& outAngular) {
    ensureSolver();
    if (!m_solver) return 0u;
    return m_solver->consumeSdfCouplingImpulses(outLinear, outAngular);
}

uint32_t FluidSimulation::consumeTriangleCouplingImpulses(std::vector<glm::vec3>& outLinear, std::vector<glm::vec3>& outAngular) {
    ensureSolver();
    if (!m_solver) return 0u;
    return m_solver->consumeTriangleCouplingImpulses(outLinear, outAngular);
}

FluidParams FluidSimulation::getDefaultParamsForSolver(FluidSolverType type) const {
    FluidParams p{};
    p.maxParticles = 65536;
    p.particleRadius = 0.008f;
    p.restDensity = 1000.0f;
    p.viscosity = 0.0f;
    p.solverIterations = 2;
    p.flipGridResolution = glm::ivec3(64, 64, 38);
    p.gravity = glm::vec3(0.0f, -9.81f, 0.0f);
    p.boundsMin = glm::vec3(0.0f, 0.0f, 0.0f);
    p.boundsMax = glm::vec3(1.0f, 1.0f, 0.60f);
    p.innerBoundsType = 0;
    p.innerCylinderAxis = 1;
    p.innerBoundsCenter = glm::vec3(0.5f, 0.5f, 0.30f);
    p.innerBoundsRadius = 0.5f;
    p.enableSurfaceTension = false;
    p.surfaceTensionCoefficient = 0.01f;
    p.surfaceTensionThreshold = 0.5f;
    p.autoMaxNeighbors = false;
    p.maxNeighbors = 80;
    p.maxNeighborsMax = 80;
    p.pbfInitialSpawnEnabled = true;
    p.pbfInitialSlowFill = false;
    p.pbfInitialFillRate = 4000.0f;
    p.pbfInitialEmitterRadius = 0.05f;
    p.pbfInitialEmitterSpeed = 2.0f;
    p.pbfInitialEmitterConeAngleDeg = 25.0f;
    p.pbfInitialEmitterCenter = glm::vec3(0.5f, 0.1f, 0.5f);
    p.pbfInitialSpawnVersion = 1u;
    p.emitterWaterColumn = false;
    p.emitterWaterSide = 0;
    p.emitterWaterRadius = 0.08f;
    p.emitterWaterRate = 4000.0f;
    // Defaults tuned for the default 1x1x0.6 box. Y=0.85 keeps the nozzle
    // well above any reasonable initial water level so the jet enters air,
    // not water (firing into water creates a violent splash-fountain as PBF
    // blows apart the combined overdense region). speed=5 m/s lets the jet
    // travel ~80cm horizontally before gravity drops it into the pool,
    // giving a clearly visible arcing water column across the box.
    p.emitterWaterSpeed = 5.0f;
    p.emitterWaterCenterY = 0.85f;
    p.emitterWaterCenterZ = 0.3f;
    p.enableFoam = false;
    p.foamImpactThreshold = 0.85f;
    p.foamDrag = 0.08f;
    p.foamBuoyancy = 1.10f;
    p.foamLifetime = 1.35f;
    p.foamSpeedLimit = 2.60f;
    p.foamNormalBoost = 1.85f;
    p.enableGhostParticles = false;
    p.showGhostParticles = false;
    p.ghostLayers = 1;

    switch (type) {
        case FluidSolverType::PBF:
            p.solverIterations = 2;
            p.maxNeighbors = 80;
            p.maxNeighborsMax = 80;
            p.enableFoam = false;
            break;
        case FluidSolverType::SPH:
            p.solverIterations = 1;
            {
                const float diam = 2.0f * std::max(1e-6f, p.particleRadius);
                p.restDensity = 1.0f / std::max(1e-6f, diam * diam * diam);
            }
            p.viscosity = 3.0f;
            p.wcsphStiffness = 50.0f;
            p.wcsphNearStiffness = 5.0f;
            p.wcsphMaxA = 3000.0f;
            p.maxNeighbors = 256;
            p.maxNeighborsMax = 256;
            break;
        case FluidSolverType::PCISPH:
            p.particleRadius = 0.0045f;
            p.solverIterations = 8;
            p.autoMaxNeighbors = false;
            p.maxNeighbors = 256;
            p.maxNeighborsMax = 256;
            break;
        case FluidSolverType::MPM:
            p.solverIterations = 1;
            p.enableGhostParticles = false;
            p.showGhostParticles = false;
            p.enableFoam = false;
            p.enableSurfaceTension = false;
            p.enableAnisotropicKernel = false;
            p.emitterWaterColumn = false;

            p.particleRadius = 0.0072f;

            p.mpmSubsteps = 8;
            p.mpmGridResolution = glm::ivec3(64, 64, 64);
            p.mpmFlipRatio = 0.995f;
            p.mpmElasticLambda = 20.0f;
            p.mpmElasticMu = 0.0f;
            p.mpmElasticModel = 1;
            p.mpmPlasticModel = 0;
            p.mpmParticleVolume0 = 0.0f;
            break;
        case FluidSolverType::FLIP:
            p.solverIterations = 20;
            p.restDensity = 1000.0f;
            p.maxNeighbors = 1;
            p.maxNeighborsMax = 1;
            p.enableGhostParticles = false;
            p.showGhostParticles = false;
            p.enableFoam = false;
            p.enableSurfaceTension = false;
            p.enableAnisotropicKernel = false;
            p.emitterWaterColumn = false;
            break;
        case FluidSolverType::MPM2:
            p.solverIterations = 1;
            p.enableGhostParticles = false;
            p.showGhostParticles = false;
            p.enableFoam = false;
            p.enableSurfaceTension = false;
            p.enableAnisotropicKernel = false;
            p.emitterWaterColumn = false;
            p.mpm2Substeps = 4;
            p.mpm2Stiffness = 1.8f;
            p.mpm2RestDensity = 0.4f;
            p.mpm2Viscosity = 0.01f;
            p.mpm2FlipRatio = 0.0f;
            break;
        default:
            break;
    }

    return p;
}

void FluidSimulation::resetParamsToSolverDefaults() {
    const FluidParams p = getDefaultParamsForSolver(m_solverType);
    setParams(p);
    const size_t idx = fluidSolverIndex(m_solverType);
    m_savedParams[idx] = getParams();
    m_savedParamsValid[idx] = true;
}

void FluidSimulation::setParams(const FluidParams& params) {
    FluidParams sanitized = sanitizeFluidParamsForSolver(m_solverType, params);

    if (!m_solver) {
        m_solver = createFluidSolver(m_solverType);
        m_solver->setParams(sanitized);
        m_solver->init(m_context);
        const size_t idx = fluidSolverIndex(m_solverType);
        m_savedParams[idx] = sanitized;
        m_savedParamsValid[idx] = true;
        return;
    }

    const uint32_t stride = m_solver->getRenderParticleStride();
    const VkDeviceSize bytes = m_solver->getRenderParticleBufferSize();
    const uint32_t capacity = (stride > 0u && bytes > 0u)
                                  ? static_cast<uint32_t>(bytes / static_cast<VkDeviceSize>(stride))
                                  : 0u;
    const uint32_t desired = static_cast<uint32_t>(std::max(1, sanitized.maxParticles));

    const bool canResizeInPlace = (m_solverType == FluidSolverType::MPM2) || (m_solverType == FluidSolverType::MPM);
    if (capacity > 0u && desired != capacity && !canResizeInPlace) {
        m_solver = createFluidSolver(m_solverType);
        m_solver->setParams(sanitized);
        m_solver->init(m_context);

        const size_t idx = fluidSolverIndex(m_solverType);
        m_savedParams[idx] = sanitized;
        m_savedParamsValid[idx] = true;
        return;
    }

    m_solver->setParams(sanitized);

    {
        const size_t idx = fluidSolverIndex(m_solverType);
        m_savedParams[idx] = sanitized;
        m_savedParamsValid[idx] = true;
    }
}

const FluidParams& FluidSimulation::getParams() const {
    static FluidParams fallback{};
    if (!m_solver) return fallback;
    return m_solver->getParams();
}

const char* FluidSimulation::getActiveSolverName() const {
    if (!m_solver) return "<none>";
    return m_solver->name();
}

void FluidSimulation::resetEmitter() {
    ensureSolver();
    if (m_solver) {
        m_solver->resetEmitter();
    }
}

uint32_t FluidSimulation::injectParticles(const glm::vec4* positions, uint32_t count, const glm::vec3& initialVelocity) {
    ensureSolver();
    if (!m_solver) return 0u;
    return m_solver->injectParticles(positions, count, initialVelocity);
}

void FluidSimulation::update(float dt, int substeps) {
    ensureSolver();
    const float stepDt = (substeps > 0) ? (dt / static_cast<float>(substeps)) : dt;
    for (int i = 0; i < substeps; i++) {
        m_solver->step(stepDt);
    }
}

void FluidSimulation::record(VkCommandBuffer commandBuffer, float dt, int substeps) {
    ensureSolver();
    const float stepDt = (substeps > 0) ? (dt / static_cast<float>(substeps)) : dt;
    for (int i = 0; i < substeps; i++) {
        m_solver->record(commandBuffer, stepDt);
    }
}

VkBuffer FluidSimulation::getRenderParticleBuffer() const {
    if (!m_solver) return VK_NULL_HANDLE;
    return m_solver->getRenderParticleBuffer();
}

uint32_t FluidSimulation::getRenderParticleCount() const {
    if (!m_solver) return 0;
    return m_solver->getRenderParticleCount();
}

uint32_t FluidSimulation::getRenderParticleStride() const {
    if (!m_solver) return 0;
    return m_solver->getRenderParticleStride();
}

VkDeviceSize FluidSimulation::getRenderParticleBufferSize() const {
    if (!m_solver) return 0;
    return m_solver->getRenderParticleBufferSize();
}

VkBuffer FluidSimulation::getRenderAnisotropyBuffer() const {
    if (!m_solver) return VK_NULL_HANDLE;
    return m_solver->getRenderAnisotropyBuffer();
}

uint32_t FluidSimulation::getRenderAnisotropyStride() const {
    if (!m_solver) return 0;
    return m_solver->getRenderAnisotropyStride();
}

VkDeviceSize FluidSimulation::getRenderAnisotropyBufferSize() const {
    if (!m_solver) return 0;
    return m_solver->getRenderAnisotropyBufferSize();
}

uint32_t FluidSimulation::getGhostParticleCount() const {
    if (!m_solver) return 0;
    return m_solver->getGhostParticleCount();
}

VkBuffer FluidSimulation::getRenderFoamParticleBuffer() const {
    if (!m_solver) return VK_NULL_HANDLE;
    return m_solver->getRenderFoamParticleBuffer();
}

uint32_t FluidSimulation::getRenderFoamParticleCount() const {
    if (!m_solver) return 0;
    return m_solver->getRenderFoamParticleCount();
}

uint32_t FluidSimulation::getRenderFoamParticleStride() const {
    if (!m_solver) return 0;
    return m_solver->getRenderFoamParticleStride();
}

VkDeviceSize FluidSimulation::getRenderFoamParticleBufferSize() const {
    if (!m_solver) return 0;
    return m_solver->getRenderFoamParticleBufferSize();
}

} // namespace vkgltf

