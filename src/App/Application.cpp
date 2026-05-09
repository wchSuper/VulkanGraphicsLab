#include "App/Application.h"
#include "Simulation/ClothSimulation.h"
#include "Simulation/FluidSimulation.h"
#include "Core/Buffer.h"
#include "Core/Descriptors.h"
#include "Renderer/Model.h"
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <system_error>
#include <iostream>
#include <chrono>
#include <thread>
#include <array>
#include <random>
#include <cctype>
#include <json.hpp>

#include <glm/gtc/type_ptr.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/quaternion.hpp>

#define STB_IMAGE_IMPLEMENTATION

namespace vkgltf {

    namespace {

        struct MirrorPlaneInfo {
            glm::vec3 center{0.0f};
            glm::vec3 normal{0.0f, 0.0f, 1.0f};
            BoundingBox bounds;
            bool valid = false;
        };

        struct ModelRenderComplexity {
            uint64_t vertexCount = 0;
            uint64_t indexCount = 0;
            uint64_t primitiveCount = 0;
            uint64_t triangleCount = 0;
        };

        static ModelRenderComplexity computeModelRenderComplexity(const Model& model) {
            ModelRenderComplexity stats;
            for (const auto& mesh : model.getMeshes()) {
                if (!mesh) {
                    continue;
                }
                stats.vertexCount += mesh->getVertices().size();
                stats.indexCount += mesh->getIndices().size();
                for (const Primitive& primitive : mesh->getPrimitives()) {
                    const uint64_t elementCount = static_cast<uint64_t>(primitive.hasIndices() ? primitive.indexCount : primitive.vertexCount);
                    stats.primitiveCount++;
                    stats.triangleCount += elementCount / 3u;
                }
            }
            return stats;
        }

        static bool sceneHasMirrorMaterials(const Scene& scene) {
            for (const auto& modelPtr : scene.getModels()) {
                if (!modelPtr) {
                    continue;
                }
                for (const PBRMaterial& material : modelPtr->getMaterials()) {
                    if (classifyMaterialSemantic(material) == MaterialSemantic::Mirror) {
                        return true;
                    }
                }
            }
            return false;
        }

        static bool sceneHasGlassOrTransparentMaterials(const Scene& scene) {
            for (const auto& modelPtr : scene.getModels()) {
                if (!modelPtr) {
                    continue;
                }
                for (const PBRMaterial& material : modelPtr->getMaterials()) {
                    if (material.alphaMode == AlphaMode::Blend ||
                        material.materialModel == MaterialModel::Glass ||
                        classifyMaterialSemantic(material) == MaterialSemantic::Mirror) {
                        return true;
                    }
                }
            }
            return false;
        }

        static glm::vec3 reflectPointAcrossPlane(const glm::vec3& p, const glm::vec3& planePoint, const glm::vec3& planeNormal) {
            return p - 2.0f * glm::dot(p - planePoint, planeNormal) * planeNormal;
        }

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

        static bool computeProjectedAabbScissor(const glm::vec3& boundsMin, const glm::vec3& boundsMax, const Camera& camera, VkExtent2D extent, VkRect2D& outScissor) {
            if (extent.width == 0 || extent.height == 0) {
                return false;
            }
            if (boundsMin.x > boundsMax.x || boundsMin.y > boundsMax.y || boundsMin.z > boundsMax.z) {
                return false;
            }

            const glm::vec3 corners[8] = {
                {boundsMin.x, boundsMin.y, boundsMin.z},
                {boundsMax.x, boundsMin.y, boundsMin.z},
                {boundsMin.x, boundsMax.y, boundsMin.z},
                {boundsMax.x, boundsMax.y, boundsMin.z},
                {boundsMin.x, boundsMin.y, boundsMax.z},
                {boundsMax.x, boundsMin.y, boundsMax.z},
                {boundsMin.x, boundsMax.y, boundsMax.z},
                {boundsMax.x, boundsMax.y, boundsMax.z},
            };

            const glm::mat4 viewProjection = camera.getProjection() * camera.getView();
            float minX = std::numeric_limits<float>::max();
            float minY = std::numeric_limits<float>::max();
            float maxX = -std::numeric_limits<float>::max();
            float maxY = -std::numeric_limits<float>::max();
            for (const glm::vec3& corner : corners) {
                const glm::vec4 clip = viewProjection * glm::vec4(corner, 1.0f);
                if (clip.w <= 1e-5f || clip.z < 0.0f || clip.z > clip.w) {
                    return false;
                }
                const float invW = 1.0f / clip.w;
                const float ndcX = clip.x * invW;
                const float ndcY = clip.y * invW;
                if (!std::isfinite(ndcX) || !std::isfinite(ndcY)) {
                    return false;
                }
                minX = std::min(minX, ndcX);
                minY = std::min(minY, ndcY);
                maxX = std::max(maxX, ndcX);
                maxY = std::max(maxY, ndcY);
            }

            const float width = static_cast<float>(extent.width);
            const float height = static_cast<float>(extent.height);
            const float x0f = std::clamp((minX * 0.5f + 0.5f) * width, 0.0f, width);
            const float x1f = std::clamp((maxX * 0.5f + 0.5f) * width, 0.0f, width);
            const float y0f = std::clamp((minY * 0.5f + 0.5f) * height, 0.0f, height);
            const float y1f = std::clamp((maxY * 0.5f + 0.5f) * height, 0.0f, height);

            const int32_t padding = 2;
            const int32_t maxWidth = static_cast<int32_t>(extent.width);
            const int32_t maxHeight = static_cast<int32_t>(extent.height);
            const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor(x0f)) - padding);
            const int32_t y0 = std::max(0, static_cast<int32_t>(std::floor(y0f)) - padding);
            const int32_t x1 = std::min(maxWidth, static_cast<int32_t>(std::ceil(x1f)) + padding);
            const int32_t y1 = std::min(maxHeight, static_cast<int32_t>(std::ceil(y1f)) + padding);
            if (x1 <= x0 || y1 <= y0) {
                return false;
            }

            outScissor.offset = {x0, y0};
            outScissor.extent = {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0)};
            return true;
        }

        static glm::vec3 dominantEigenVectorSymmetric(const glm::mat3& m) {
            glm::vec3 v{0.577350269f, 0.577350269f, 0.577350269f};
            for (int i = 0; i < 16; ++i) {
                glm::vec3 next = m * v;
                if (glm::dot(next, next) < 1e-10f) {
                    next = glm::vec3(0.31f, 0.67f, 0.67f);
                }
                v = glm::normalize(next);
            }
            return v;
        }

        static MirrorPlaneInfo estimateMirrorPlane(const Scene& scene) {
            MirrorPlaneInfo result;
            BoundingBox bounds;
            glm::vec3 normalSum{0.0f};
            glm::vec3 positionSum{0.0f};
            glm::mat3 secondMoment{0.0f};
            uint32_t pointCount = 0;
            bool found = false;

            for (const auto& modelPtr : scene.getModels()) {
                if (!modelPtr) continue;
                const Model& model = *modelPtr;
                const auto& materials = model.getMaterials();
                const auto& meshes = model.getMeshes();
                const auto& nodes = model.getNodes();

                for (const Node& node : nodes) {
                    if (node.meshIndex < 0 || node.meshIndex >= static_cast<int32_t>(meshes.size())) continue;
                    const Mesh* mesh = meshes[static_cast<size_t>(node.meshIndex)].get();
                    if (!mesh) continue;
                    const glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(node.worldTransform)));

                    for (const Primitive& primitive : mesh->getPrimitives()) {
                        if (primitive.materialIndex < 0 || primitive.materialIndex >= static_cast<int32_t>(materials.size())) continue;
                        if (classifyMaterialSemantic(materials[static_cast<size_t>(primitive.materialIndex)]) != MaterialSemantic::Mirror) continue;

                        const auto& vertices = mesh->getVertices();
                        const uint32_t first = primitive.firstVertex;
                        const uint32_t count = primitive.vertexCount;
                        if (first >= vertices.size()) continue;
                        const uint32_t end = std::min<uint32_t>(first + count, static_cast<uint32_t>(vertices.size()));
                        for (uint32_t i = first; i < end; ++i) {
                            const Vertex& v = vertices[i];
                            glm::vec3 p = glm::vec3(node.worldTransform * glm::vec4(v.position, 1.0f));
                            bounds.extend(p);
                            positionSum += p;
                            secondMoment += glm::outerProduct(p, p);
                            ++pointCount;
                            normalSum += glm::normalize(normalMatrix * v.normal);
                            found = true;
                        }
                    }
                }
            }

            if (!found) {
                return result;
            }

            result.bounds = bounds;
            result.center = bounds.getCenter();
            const glm::vec3 extent = bounds.getExtent();

            glm::vec3 thinAxis{1.0f, 0.0f, 0.0f};

            float minExtent = extent.x;
            if (extent.y < minExtent) {
                minExtent = extent.y;
                thinAxis = glm::vec3(0.0f, 1.0f, 0.0f);
            }
            if (extent.z < minExtent) {
                minExtent = extent.z;
                thinAxis = glm::vec3(0.0f, 0.0f, 1.0f);
            }
            const float maxExtent = std::max(extent.x, std::max(extent.y, extent.z));
            glm::vec3 planeNormal{0.0f};
            if (pointCount >= 3) {
                const glm::vec3 mean = positionSum / static_cast<float>(pointCount);
                const glm::mat3 covariance = secondMoment / static_cast<float>(pointCount) - glm::outerProduct(mean, mean);
                const glm::vec3 axis0 = dominantEigenVectorSymmetric(covariance);
                const float lambda0 = glm::dot(axis0, covariance * axis0);
                const glm::mat3 deflated = covariance - lambda0 * glm::outerProduct(axis0, axis0);
                const glm::vec3 axis1 = dominantEigenVectorSymmetric(deflated);
                const glm::vec3 pcaNormal = glm::normalize(glm::cross(axis0, axis1));
                if (glm::dot(pcaNormal, pcaNormal) > 1e-8f) {
                    planeNormal = pcaNormal;
                }
            }
            if (glm::dot(planeNormal, planeNormal) > 1e-8f) {
                result.normal = glm::normalize(planeNormal);
                if (glm::dot(normalSum, normalSum) > 1e-8f && glm::dot(result.normal, normalSum) < 0.0f) {
                    result.normal = -result.normal;
                }
            } else if (minExtent < maxExtent * 0.08f) {
                result.normal = thinAxis;
                if (glm::dot(normalSum, normalSum) > 1e-8f && glm::dot(result.normal, normalSum) < 0.0f) {
                    result.normal = -result.normal;
                }

            } else {
                if (glm::dot(normalSum, normalSum) < 1e-8f) {
                    return result;
                }
                result.normal = glm::normalize(normalSum);
            }

            result.valid = true;
            return result;
        }

        static std::filesystem::path findExistingPathUpwards(const std::filesystem::path& relativePath) {
            std::error_code ec;
            std::filesystem::path cur = std::filesystem::current_path(ec);
            if (ec) {
                return {};
            }

            for (int i = 0; i < 10; ++i) {
                const std::filesystem::path candidate = cur / relativePath;
                if (std::filesystem::exists(candidate, ec)) {
                    return candidate;
                }
                ec.clear();

                if (!cur.has_parent_path()) {
                    break;
                }

                const std::filesystem::path parent = cur.parent_path();
                if (parent == cur) {
                    break;
                }
                cur = parent;
            }

            return {};
        }

        static std::filesystem::path findPreferredFluidX3DSkybox() {
            // Prefer a local HDR environment first (float pixels give real IBL range);
            // fall back to the LDR FluidX3D PNG only when no HDR is available.
            // All candidates are resolved by walking upward from the current working
            // directory �� no absolute / machine-specific paths.
            const std::array<std::filesystem::path, 4> candidates = {
                // Local HDR assets (highest priority).
                findExistingPathUpwards(std::filesystem::path("assets") / "hdrs" / "table_mountain_1_puresky_4k.hdr"),
                findExistingPathUpwards(std::filesystem::path("..") / "assets" / "hdrs" / "table_mountain_1_puresky_4k.hdr"),
                // Legacy LDR fallbacks (sibling FluidX3D checkout next to this repo).
                findExistingPathUpwards(std::filesystem::path("../..") / "2D_Projects" / "FluidX3D" / "skybox" / "skybox8k.png"),
                findExistingPathUpwards(std::filesystem::path("..") / "FluidX3D" / "skybox" / "skybox8k.png")
            };

            std::error_code ec;
            for (const auto& candidate : candidates) {
                if (candidate.empty()) {
                    continue;
                }
                if (std::filesystem::exists(candidate, ec)) {
                    return candidate;
                }
                ec.clear();
            }

            return {};
        }

        static size_t sdfFlattenIndex(int x, int y, int z, const glm::ivec3& res) {
            const int rx = std::max(1, res.x);
            const int ry = std::max(1, res.y);
            const int rz = std::max(1, res.z);
            x = std::clamp(x, 0, rx - 1);
            y = std::clamp(y, 0, ry - 1);
            z = std::clamp(z, 0, rz - 1);
            return (static_cast<size_t>(z) * static_cast<size_t>(ry) + static_cast<size_t>(y)) * static_cast<size_t>(rx) + static_cast<size_t>(x);
        }

        static bool sdfVolumeValid(const SdfVolume& v) {
            if (v.values.empty()) return false;
            if (v.resolution.x <= 0 || v.resolution.y <= 0 || v.resolution.z <= 0) return false;
            const size_t expected = static_cast<size_t>(v.resolution.x) * static_cast<size_t>(v.resolution.y) * static_cast<size_t>(v.resolution.z);
            return expected > 0 && v.values.size() >= expected;
        }

        static float sdfSampleTrilinearCpu(const SdfVolume& v, const glm::vec3& pLocal) {
            if (!sdfVolumeValid(v)) return 1e6f;

            const glm::vec3 cs = glm::max(v.cellSize, glm::vec3(1e-6f));
            const glm::vec3 g = (pLocal - v.gridBoundsMin) / cs - glm::vec3(0.5f);

            const glm::vec3 base = glm::floor(g);
            const glm::vec3 f = glm::clamp(g - base, glm::vec3(0.0f), glm::vec3(1.0f));

            const glm::ivec3 res = v.resolution;
            const int x0i = static_cast<int>(base.x);
            const int y0i = static_cast<int>(base.y);
            const int z0i = static_cast<int>(base.z);

            const int x1i = x0i + 1;
            const int y1i = y0i + 1;
            const int z1i = z0i + 1;

            const float v000 = v.values[sdfFlattenIndex(x0i, y0i, z0i, res)];
            const float v100 = v.values[sdfFlattenIndex(x1i, y0i, z0i, res)];
            const float v010 = v.values[sdfFlattenIndex(x0i, y1i, z0i, res)];
            const float v110 = v.values[sdfFlattenIndex(x1i, y1i, z0i, res)];
            const float v001 = v.values[sdfFlattenIndex(x0i, y0i, z1i, res)];
            const float v101 = v.values[sdfFlattenIndex(x1i, y0i, z1i, res)];
            const float v011 = v.values[sdfFlattenIndex(x0i, y1i, z1i, res)];
            const float v111 = v.values[sdfFlattenIndex(x1i, y1i, z1i, res)];

            const float vx00 = std::lerp(v000, v100, f.x);
            const float vx10 = std::lerp(v010, v110, f.x);
            const float vx01 = std::lerp(v001, v101, f.x);
            const float vx11 = std::lerp(v011, v111, f.x);

            const float vxy0 = std::lerp(vx00, vx10, f.y);
            const float vxy1 = std::lerp(vx01, vx11, f.y);
            return std::lerp(vxy0, vxy1, f.z);
        }

        static glm::vec3 sdfSampleGradCpu(const SdfVolume& v, const glm::vec3& pLocal) {
            if (!sdfVolumeValid(v)) return glm::vec3(0.0f);
            const glm::vec3 cs = glm::max(v.cellSize, glm::vec3(1e-6f));

            const float dx = (sdfSampleTrilinearCpu(v, pLocal + glm::vec3(cs.x, 0.0f, 0.0f)) -
                              sdfSampleTrilinearCpu(v, pLocal - glm::vec3(cs.x, 0.0f, 0.0f))) / (2.0f * cs.x);
            const float dy = (sdfSampleTrilinearCpu(v, pLocal + glm::vec3(0.0f, cs.y, 0.0f)) -
                              sdfSampleTrilinearCpu(v, pLocal - glm::vec3(0.0f, cs.y, 0.0f))) / (2.0f * cs.y);
            const float dz = (sdfSampleTrilinearCpu(v, pLocal + glm::vec3(0.0f, 0.0f, cs.z)) -
                              sdfSampleTrilinearCpu(v, pLocal - glm::vec3(0.0f, 0.0f, cs.z))) / (2.0f * cs.z);
            return glm::vec3(dx, dy, dz);
        }

        struct FluidMeshBackendContext {
            VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
            uint32_t currentFrame = 0;

            VkBuffer fluidParticleVb = VK_NULL_HANDLE;
            uint32_t fluidParticleCount = 0;
            uint32_t fluidParticleStride = 0;
            VkDeviceSize fluidParticleVbSize = 0;

            FluidParams params{};
            float simRadius = 0.05f;

            uint32_t mcGridResolution = 128;
            float mcIsoValue = 0.6f;
            bool mcAutoIso = true;
            float mcAutoIsoFactor = 0.55f;
            float mcAutoIsoSmoothing = 0.2f;
            uint32_t mcCompositeQuality = 1;
            float* mcAutoIsoValue = nullptr;
            float* mcLastMaxDensity = nullptr;

            glm::vec4 fluidParticleColor{1.0f};
            glm::vec3 mainLightDirection{0.0f, 1.0f, 0.0f};
            glm::vec3 mainLightColor{0.0f};
            float mainLightIntensity = 0.0f;
            const Camera* camera = nullptr;
            VkExtent2D renderExtent{};
            VkRect2D fullScissor{};

            MarchingCubesFluidRenderer* marchingCubes = nullptr;
        };

        static void recordMarchingCubesSoftRtPrepass(const FluidMeshBackendContext& ctx) {
            if (!ctx.marchingCubes) return;
            if (ctx.commandBuffer == VK_NULL_HANDLE) return;
            if (ctx.fluidParticleVb == VK_NULL_HANDLE || ctx.fluidParticleCount == 0 || ctx.fluidParticleStride == 0) return;

            VkBufferMemoryBarrier particleBarrier{};
            particleBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            particleBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            particleBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            particleBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            particleBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            particleBarrier.buffer = ctx.fluidParticleVb;
            particleBarrier.offset = 0;
            particleBarrier.size = (ctx.fluidParticleVbSize > 0) ? ctx.fluidParticleVbSize : VK_WHOLE_SIZE;

            vkCmdPipelineBarrier(ctx.commandBuffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,
                                 0,
                                 nullptr,
                                 1,
                                 &particleBarrier,
                                 0,
                                 nullptr);

            ctx.marchingCubes->setGridResolution(ctx.mcGridResolution);
            ctx.marchingCubes->recordDensity(
                ctx.commandBuffer,
                ctx.currentFrame,
                ctx.fluidParticleVb,
                ctx.fluidParticleCount,
                ctx.fluidParticleStride,
                ctx.params.boundsMin,
                ctx.params.boundsMax,
                ctx.simRadius
            );

            if (ctx.mcAutoIso && ctx.mcAutoIsoValue && ctx.mcLastMaxDensity) {
                const uint32_t maxU = ctx.marchingCubes->readMaxDensity(ctx.currentFrame);
                const float ws = std::max(1.0f, float(ctx.marchingCubes->getWeightScale()));
                const float maxD = float(maxU) / ws;
                *ctx.mcLastMaxDensity = maxD;

                if (maxD > 0.0f) {
                    const float f = std::clamp(ctx.mcAutoIsoFactor, 0.0f, 1.0f);
                    const float target = f * maxD;
                    const float a = std::clamp(ctx.mcAutoIsoSmoothing, 0.0f, 1.0f);
                    *ctx.mcAutoIsoValue = *ctx.mcAutoIsoValue + (target - *ctx.mcAutoIsoValue) * a;
                }
            }

            VkBuffer densityBuffer = ctx.marchingCubes->getDensityBuffer();
            if (densityBuffer != VK_NULL_HANDLE) {
                VkBufferMemoryBarrier densityBarrier{};
                densityBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                densityBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                densityBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                densityBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                densityBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                densityBarrier.buffer = densityBuffer;
                densityBarrier.offset = 0;
                densityBarrier.size = VK_WHOLE_SIZE;

                vkCmdPipelineBarrier(ctx.commandBuffer,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                     0,
                                     0,
                                     nullptr,
                                     1,
                                     &densityBarrier,
                                     0,
                                     nullptr);
            }
        }

        static void renderMarchingCubesSoftRtInCompositePass(const FluidMeshBackendContext& ctx) {
            if (!ctx.marchingCubes) return;
            if (!ctx.camera) return;
            const float isoForRender = (ctx.mcAutoIso && ctx.mcAutoIsoValue) ? *ctx.mcAutoIsoValue : ctx.mcIsoValue;
            VkRect2D mcScissor{};
            const bool useMcScissor = computeProjectedAabbScissor(ctx.params.boundsMin, ctx.params.boundsMax, *ctx.camera, ctx.renderExtent, mcScissor);
            if (useMcScissor) {
                vkCmdSetScissor(ctx.commandBuffer, 0, 1, &mcScissor);
            }
            ctx.marchingCubes->renderSoftRaytrace(
                ctx.commandBuffer,
                *ctx.camera,
                ctx.currentFrame,
                ctx.params.boundsMin,
                ctx.params.boundsMax,
                isoForRender,
                ctx.fluidParticleColor,
                ctx.mainLightDirection,
                ctx.mainLightColor,
                ctx.mainLightIntensity,
                ctx.mcCompositeQuality);
            if (useMcScissor) {
                vkCmdSetScissor(ctx.commandBuffer, 0, 1, &ctx.fullScissor);
            }
        }

    } // namespace

    static std::string trimCopy(const std::string& s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
            a++;
        }
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
            b--;
        }
        return s.substr(a, b - a);
    }

    static void appendModelTrianglesWorld(const Model& model, std::vector<VoxelTriangle>& outTriangles) {
        const auto& nodes = model.getNodes();
        const auto& meshes = model.getMeshes();

        for (const Node& node : nodes) {
            if (node.meshIndex < 0 || node.meshIndex >= static_cast<int32_t>(meshes.size())) {
                continue;
            }

            const Mesh* mesh = meshes[static_cast<size_t>(node.meshIndex)].get();
            if (!mesh) continue;

            const auto& vertices = mesh->getVertices();
            const auto& indices = mesh->getIndices();

            const glm::mat4 M = node.worldTransform;

            auto xformPos = [&](uint32_t vtxIndex) -> glm::vec3 {
                if (vtxIndex >= vertices.size()) return glm::vec3(0.0f);
                const glm::vec3 p = vertices[vtxIndex].position;
                return glm::vec3(M * glm::vec4(p, 1.0f));
            };

            for (const Primitive& prim : mesh->getPrimitives()) {
                if (prim.vertexCount == 0) continue;

                if (prim.hasIndices() && !indices.empty()) {
                    const uint32_t start = prim.firstIndex;
                    const uint32_t end = prim.firstIndex + prim.indexCount;
                    if (start >= indices.size()) continue;

                    const uint32_t safeEnd = std::min<uint32_t>(end, static_cast<uint32_t>(indices.size()));
                    const uint32_t triCount = (safeEnd - start) / 3u;
                    outTriangles.reserve(outTriangles.size() + triCount);

                    for (uint32_t t = 0; t < triCount; t++) {
                        const uint32_t i0 = start + t * 3u + 0u;
                        const uint32_t i1 = start + t * 3u + 1u;
                        const uint32_t i2 = start + t * 3u + 2u;
                        const uint32_t v0 = prim.firstVertex + indices[i0];
                        const uint32_t v1 = prim.firstVertex + indices[i1];
                        const uint32_t v2 = prim.firstVertex + indices[i2];
                        outTriangles.push_back(VoxelTriangle{xformPos(v0), xformPos(v1), xformPos(v2)});
                    }
                } else {
                    const uint32_t start = prim.firstVertex;
                    const uint32_t end = prim.firstVertex + prim.vertexCount;
                    if (start >= vertices.size()) continue;

                    const uint32_t safeEnd = std::min<uint32_t>(end, static_cast<uint32_t>(vertices.size()));
                    const uint32_t triCount = (safeEnd - start) / 3u;
                    outTriangles.reserve(outTriangles.size() + triCount);

                    for (uint32_t t = 0; t < triCount; t++) {
                        const uint32_t v0 = start + t * 3u + 0u;
                        const uint32_t v1 = start + t * 3u + 1u;
                        const uint32_t v2 = start + t * 3u + 2u;
                        outTriangles.push_back(VoxelTriangle{xformPos(v0), xformPos(v1), xformPos(v2)});
                    }
                }
            }
        }
    }

    static void appendModelTrianglesModelSpace(const Model& model, std::vector<VoxelTriangle>& outTriangles) {
        const auto& nodes = model.getNodes();
        const auto& meshes = model.getMeshes();

        const glm::mat4 invModel = glm::inverse(model.getTransform());

        for (const Node& node : nodes) {
            if (node.meshIndex < 0 || node.meshIndex >= static_cast<int32_t>(meshes.size())) {
                continue;
            }

            const Mesh* mesh = meshes[static_cast<size_t>(node.meshIndex)].get();
            if (!mesh) continue;

            const auto& vertices = mesh->getVertices();
            const auto& indices = mesh->getIndices();

            const glm::mat4 M = invModel * node.worldTransform;

            auto xformPos = [&](uint32_t vtxIndex) -> glm::vec3 {
                if (vtxIndex >= vertices.size()) return glm::vec3(0.0f);
                const glm::vec3 p = vertices[vtxIndex].position;
                return glm::vec3(M * glm::vec4(p, 1.0f));
            };

            for (const Primitive& prim : mesh->getPrimitives()) {
                if (prim.vertexCount == 0) continue;

                if (prim.hasIndices() && !indices.empty()) {
                    const uint32_t start = prim.firstIndex;
                    const uint32_t end = prim.firstIndex + prim.indexCount;
                    if (start >= indices.size()) continue;

                    const uint32_t safeEnd = std::min<uint32_t>(end, static_cast<uint32_t>(indices.size()));
                    const uint32_t triCount = (safeEnd - start) / 3u;
                    outTriangles.reserve(outTriangles.size() + triCount);

                    for (uint32_t t = 0; t < triCount; t++) {
                        const uint32_t i0 = start + t * 3u + 0u;
                        const uint32_t i1 = start + t * 3u + 1u;
                        const uint32_t i2 = start + t * 3u + 2u;
                        const uint32_t v0 = prim.firstVertex + indices[i0];
                        const uint32_t v1 = prim.firstVertex + indices[i1];
                        const uint32_t v2 = prim.firstVertex + indices[i2];
                        outTriangles.push_back(VoxelTriangle{xformPos(v0), xformPos(v1), xformPos(v2)});
                    }
                } else {
                    const uint32_t start = prim.firstVertex;
                    const uint32_t end = prim.firstVertex + prim.vertexCount;
                    if (start >= vertices.size()) continue;

                    const uint32_t safeEnd = std::min<uint32_t>(end, static_cast<uint32_t>(vertices.size()));
                    const uint32_t triCount = (safeEnd - start) / 3u;
                    outTriangles.reserve(outTriangles.size() + triCount);

                    for (uint32_t t = 0; t < triCount; t++) {
                        const uint32_t v0 = start + t * 3u + 0u;
                        const uint32_t v1 = start + t * 3u + 1u;
                        const uint32_t v2 = start + t * 3u + 2u;
                        outTriangles.push_back(VoxelTriangle{xformPos(v0), xformPos(v1), xformPos(v2)});
                    }
                }
            }
        }
    }

 static bool mat4ApproxEqual(const glm::mat4& a, const glm::mat4& b, float eps = 1e-6f) {
     for (int c = 0; c < 4; ++c) {
         for (int r = 0; r < 4; ++r) {
             if (std::abs(a[c][r] - b[c][r]) > eps) return false;
         }
     }
     return true;
 }

 struct SdfGpuParams {
     glm::vec4 gridMin;
     glm::vec4 cellSize;
     glm::uvec4 resolution;
     glm::uvec4 misc;
 };

 struct SdfGpuTri {
     glm::vec4 a;
     glm::vec4 b;
     glm::vec4 c;
 };

 static VkPipelineLayout createPresentPipelineLayout(VkDevice device, VkDescriptorSetLayout setLayout) {
     VkPipelineLayoutCreateInfo layoutInfo{};
     layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
     layoutInfo.setLayoutCount = 1;
     layoutInfo.pSetLayouts = &setLayout;

     VkPipelineLayout layout = VK_NULL_HANDLE;
     VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout));
     return layout;
 }

 static VkPipelineLayout createShadowMapPipelineLayout(VkDevice device, VkDescriptorSetLayout setLayout) {
     VkPushConstantRange pushConstantRange{};
     pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
     pushConstantRange.offset = 0;
     pushConstantRange.size = sizeof(glm::mat4);

     VkPipelineLayoutCreateInfo layoutInfo{};
     layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
     layoutInfo.setLayoutCount = 1;
     layoutInfo.pSetLayouts = &setLayout;
     layoutInfo.pushConstantRangeCount = 1;
     layoutInfo.pPushConstantRanges = &pushConstantRange;

     VkPipelineLayout layout = VK_NULL_HANDLE;
     VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout));
     return layout;
 }

 static BoundingBox transformBoundingBox(const BoundingBox& local, const glm::mat4& transform) {
     BoundingBox world;
     const glm::vec3 corners[8] = {
         {local.min.x, local.min.y, local.min.z},
         {local.max.x, local.min.y, local.min.z},
         {local.min.x, local.max.y, local.min.z},
         {local.max.x, local.max.y, local.min.z},
         {local.min.x, local.min.y, local.max.z},
         {local.max.x, local.min.y, local.max.z},
         {local.min.x, local.max.y, local.max.z},
         {local.max.x, local.max.y, local.max.z},
     };
     for (const glm::vec3& c : corners) {
         const glm::vec4 p = transform * glm::vec4(c, 1.0f);
         world.extend(glm::vec3(p));
     }
     return world;
 }

 static bool boundingBoxValid(const BoundingBox& bounds) {
     return bounds.min.x <= bounds.max.x && bounds.min.y <= bounds.max.y && bounds.min.z <= bounds.max.z;
 }

 static BoundingBox computeSceneWorldBounds(const Scene* scene) {
     BoundingBox totalBounds;
     bool first = true;
     if (!scene) {
         return totalBounds;
     }

     for (const auto& model : scene->getModels()) {
         if (!model) continue;
         BoundingBox modelBounds = transformBoundingBox(model->getBoundingBox(), model->getTransform());
         if (!boundingBoxValid(modelBounds)) continue;
         if (first) {
             totalBounds = modelBounds;
             first = false;
         } else {
             totalBounds.min = glm::min(totalBounds.min, modelBounds.min);
             totalBounds.max = glm::max(totalBounds.max, modelBounds.max);
         }
     }

     return totalBounds;
 }

 static const char* presentModeToString(VkPresentModeKHR mode) {
     switch (mode) {
         case VK_PRESENT_MODE_IMMEDIATE_KHR:
             return "IMMEDIATE";
         case VK_PRESENT_MODE_MAILBOX_KHR:
             return "MAILBOX";
         case VK_PRESENT_MODE_FIFO_KHR:
             return "FIFO";
         case VK_PRESENT_MODE_FIFO_RELAXED_KHR:
             return "FIFO_RELAXED";
 #ifdef VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR
         case VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR:
             return "SHARED_DEMAND_REFRESH";
 #endif
 #ifdef VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR
         case VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR:
             return "SHARED_CONTINUOUS_REFRESH";
 #endif
         default:
            return "UNKNOWN";
    }
}

static bool fluidParamsEqual(const FluidParams& a, const FluidParams& b) {
    return std::memcmp(&a, &b, sizeof(FluidParams)) == 0;
}
ImVec4 mixImVec4(const ImVec4& a, const ImVec4& b, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return ImVec4(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        a.w + (b.w - a.w) * t
    );
}

ImVec4 withAlpha(const ImVec4& c, float a) {
    return ImVec4(c.x, c.y, c.z, a);
}

Light makeDefaultSunLight() {
    Light sunLight;
    sunLight.type = Light::Type::Directional;
    sunLight.direction = glm::normalize(glm::vec3(-0.5f, -1.0f, -0.3f));
    sunLight.color = glm::vec3(1.0f, 0.95f, 0.9f);
    sunLight.intensity = 5.0f;
    sunLight.enabled = true;
    return sunLight;
}

bool findMainDirectionalLight(const Scene& scene, glm::vec3& lightDirection, glm::vec3& lightColor, float& lightIntensity) {
    for (const Light& light : scene.getLights()) {
        if (!light.enabled) continue;
        if (light.type != Light::Type::Directional) continue;
        if (light.intensity <= 1e-6f) continue;
        if (glm::dot(light.direction, light.direction) <= 1e-8f) continue;
        lightDirection = glm::normalize(-light.direction);
        lightColor = glm::max(light.color, glm::vec3(0.0f));
        lightIntensity = light.intensity;
        return true;
    }

    lightDirection = glm::vec3(0.0f, 1.0f, 0.0f);
    lightColor = glm::vec3(0.0f);
    lightIntensity = 0.0f;
    return false;
}

uint32_t Application::chooseSsfrResolutionDivisor(VkExtent2D extent) {
    const uint32_t pixels = extent.width * extent.height;
    if (pixels >= 3840u * 2160u) return 3u;
    if (pixels >= 2560u * 1440u) return 2u;
    return 1u;
}

void Application::updateAutoPerformanceSettings() {
    if (m_screenSpaceFluidRenderer && m_autoSsfrResolutionDivisor) {
        const uint32_t desired = chooseSsfrResolutionDivisor(m_swapChain->getExtent());
        const uint32_t current = m_screenSpaceFluidRenderer->getResolutionDivisor();
        if (desired != current) {
            m_pendingSsfrResolutionDivisor = desired;
            m_pendingSsfrResolutionDivisorUpdate = true;
        }
    }

    if ((m_rayTracingRenderer || m_rayTracingCompute) && m_autoRayTracingQuality) {
        const VkExtent2D e = m_swapChain ? m_swapChain->getExtent() : VkExtent2D{1u, 1u};
        const uint64_t w = std::max<uint32_t>(1u, e.width);
        const uint64_t h = std::max<uint32_t>(1u, e.height);
        const uint64_t pixels = w * h;

        int desiredSpp = 1;
        int desiredBounces = 2;

        if (pixels <= 2500000ull) {
            desiredSpp = 2;
            desiredBounces = 2;
        } else if (pixels <= 6000000ull) {
            desiredSpp = 1;
            desiredBounces = 2;
        } else {
            desiredSpp = 1;
            desiredBounces = 2;
        }

        desiredSpp = std::clamp(desiredSpp, 1, 4);
        desiredBounces = std::clamp(desiredBounces, 1, 10);

        if (desiredSpp != m_rtSamplesPerPixel) {
            m_rtSamplesPerPixel = desiredSpp;
            if (m_rayTracingRenderer) {
                m_rayTracingRenderer->setSamplesPerPixel(static_cast<uint32_t>(m_rtSamplesPerPixel));
            }
            if (m_rayTracingCompute) {
                m_rayTracingCompute->setSamplesPerPixel(m_rtSamplesPerPixel);
            }
        }
        if (desiredBounces != m_rtMaxBounces) {
            m_rtMaxBounces = desiredBounces;
            if (m_rayTracingRenderer) {
                m_rayTracingRenderer->setMaxBounces(static_cast<uint32_t>(m_rtMaxBounces));
            }
            if (m_rayTracingCompute) {
                m_rayTracingCompute->setMaxBounces(m_rtMaxBounces);
            }
        }
    }
}

void Application::rebuildRayTracingScene() {
    if (m_rayTracingRenderer && m_rayTracingRenderer->isSupported() && m_scene) {
        m_rayTracingRenderer->buildAccelerationStructures(m_scene->getModelPointers());
    }
}

void Application::clearModelRuntimeCaches(bool resetNaniteSettings) {
    if (m_pbrRenderer) {
        m_pbrRenderer->clearMaterialCache();
        m_pbrRenderer->setMirrorClipPlane(glm::vec4(0.0f), false);
        m_pbrRenderer->setMirrorReflection(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, glm::mat4(1.0f), false);
        m_pbrRenderer->setTransformGizmo(false, glm::vec3(0.0f), 1.0f, 0, -1);
    }

    m_selectedModel = nullptr;
    m_selectedModelIndex = -1;
    m_selectedMaterialIndex = 0;
    m_modelTransforms.clear();
    m_modelPhysicsBodies.clear();
    m_primitiveStates.clear();
    m_sdfEntries.clear();
    m_sdfColliderModels.clear();
    m_sdfError.clear();
    m_sdfStatus.clear();
    m_showSdfBounds = false;
    m_triangleColliderEntries.clear();
    m_triangleColliderModels.clear();
    m_triangleColliderError.clear();
    m_pendingVoxelize = PendingVoxelize{};
    m_pendingSdfBuild = PendingSdfBuild{};
    m_pendingPrimitiveRebuild = PendingPrimitiveRebuild{};
    m_pendingTextureOverride = PendingTextureOverride{};
    m_pendingMaterialUpdate = PendingMaterialUpdate{};
    m_pendingMaterialGeometryDelete = PendingMaterialGeometryDelete{};
    m_pendingSurfaceGeometryOp = PendingSurfaceGeometryOp{};
    m_pendingModelOp = PendingModelOp{};
    m_surfaceGeometryStatus.clear();
    m_sdfShadowBuffersDirty = true;
    m_mirrorReflectionValid = false;
    m_mirrorReflectionViewProj = glm::mat4(1.0f);
    m_modelTransformActive = false;
    m_modelTransformMode = ModelTransformMode::None;
    m_modalTransformActive = false;
    m_modalTransformMode = ModelTransformMode::None;
    m_modalTransformAxis = -1;
    m_modalTransformModel = nullptr;
    m_modalTransformStart = ModelTransformState{};

    if (resetNaniteSettings && m_scene) {
        m_scene->setNaniteLikePixelErrorBudget(1.0f);
        m_scene->setNaniteLikeLodDistanceFloorScale(0.25f);
        m_scene->setNaniteLikeForcedLodLevel(-1);
    }
}

void Application::resetSceneToDefaultState() {
    if (!m_scene) {
        return;
    }

    if (m_context) {
        m_context->waitIdle();
    }
    m_scene->clearModels();
    clearModelRuntimeCaches(true);
    m_scene->clearLights();
    m_scene->addLight(makeDefaultSunLight());
    m_scene->setAmbientLight(glm::vec3(1.0f));
    m_selectedLightIndex = -1;

    rebuildRayTracingScene();
}

void Application::setRenderMode(RenderMode mode) {
    if (mode == m_renderMode) {
        return;
    }

    if (mode == RenderMode::RayTracing) {
        m_renderMode = mode;
        if (m_scene && m_scene->getModels().empty()) {
            setupDefaultCornellBoxScene();
            m_autoRayTracingCornellBoxActive = true;
        } else {
            m_autoRayTracingCornellBoxActive = false;
        }
        return;
    }

    if (m_autoRayTracingCornellBoxActive) {
        resetSceneToDefaultState();
        m_autoRayTracingCornellBoxActive = false;
    }

    m_renderMode = mode;
}

void Application::setupDefaultCornellBoxScene() {
    if (!m_context || !m_scene) {
        return;
    }

    m_scene->clearModels();
    m_scene->clearLights();
    clearModelRuntimeCaches(true);

    const auto addCube = [&](const glm::vec3& translation,
                             const glm::vec3& scale,
                             const glm::vec3& baseColor,
                             float roughness,
                             float metallic,
                             const glm::vec3& emission,
                             float yawDeg) {
        PrimitiveParams params{};
        params.size = glm::vec3(1.0f);
        auto model = Model::createPrimitive(*m_context, PrimitiveType::Cube, params);
        auto& material = model->getMaterials()[0];
        material.baseColorFactor = glm::vec4(baseColor, 1.0f);
        material.roughnessFactor = roughness;
        material.metallicFactor = metallic;
        material.emissiveFactor = emission;

        glm::mat4 transform{1.0f};
        transform = glm::translate(transform, translation);
        if (std::abs(yawDeg) > 1e-4f) {
            transform = glm::rotate(transform, glm::radians(yawDeg), glm::vec3(0.0f, 1.0f, 0.0f));
        }
        transform = glm::scale(transform, scale);
        model->setTransform(transform);

        Model* ptr = m_scene->addModel(std::move(model));
        if (ptr) {
            m_primitiveStates[ptr] = PrimitiveState{PrimitiveType::Cube, params};
        }
    };

    const auto addSphere = [&](const glm::vec3& translation,
                               float radius,
                               const glm::vec3& baseColor,
                               float roughness,
                               float metallic,
                               const glm::vec3& emission) {
        PrimitiveParams params{};
        params.radius = radius;
        params.slices = 128;
        params.stacks = 64;
        auto model = Model::createPrimitive(*m_context, PrimitiveType::Sphere, params);
        auto& material = model->getMaterials()[0];
        material.baseColorFactor = glm::vec4(baseColor, 1.0f);
        material.roughnessFactor = roughness;
        material.metallicFactor = metallic;
        material.emissiveFactor = emission;

        glm::mat4 transform{1.0f};
        transform = glm::translate(transform, translation);
        model->setTransform(transform);

        Model* ptr = m_scene->addModel(std::move(model));
        if (ptr) {
            m_primitiveStates[ptr] = PrimitiveState{PrimitiveType::Sphere, params};
        }
    };

    const auto addGlassCube = [&](const glm::vec3& translation,
                                  const glm::vec3& scale,
                                  const glm::vec3& tint,
                                  float alpha,
                                  float roughness,
                                  float ior,
                                  float transmission,
                                  float thickness,
                                  const glm::vec3& attenuationColor,
                                  float attenuationDistance,
                                  float refractionStrength,
                                  float yawDeg) {
        PrimitiveParams params{};
        params.size = glm::vec3(1.0f);
        auto model = Model::createPrimitive(*m_context, PrimitiveType::Cube, params);
        auto& material = model->getMaterials()[0];
        material.materialModel = MaterialModel::Glass;
        material.alphaMode = AlphaMode::Blend;
        material.baseColorFactor = glm::vec4(tint, alpha);
        material.roughnessFactor = roughness;
        material.metallicFactor = 0.0f;
        material.ior = ior;
        material.transmissionFactor = transmission;
        material.thickness = thickness;
        material.attenuationColor = attenuationColor;
        material.attenuationDistance = attenuationDistance;
        material.refractionStrength = refractionStrength;
        material.doubleSided = false;

        glm::mat4 transform{1.0f};
        transform = glm::translate(transform, translation);
        if (std::abs(yawDeg) > 1e-4f) {
            transform = glm::rotate(transform, glm::radians(yawDeg), glm::vec3(0.0f, 1.0f, 0.0f));
        }
        transform = glm::scale(transform, scale);
        model->setTransform(transform);

        Model* ptr = m_scene->addModel(std::move(model));
        if (ptr) {
            m_primitiveStates[ptr] = PrimitiveState{PrimitiveType::Cube, params};
        }
    };

    addCube(glm::vec3(0.0f, -0.05f, 0.0f), glm::vec3(5.0f, 0.1f, 5.0f), glm::vec3(0.82f), 0.95f, 0.0f, glm::vec3(0.0f), 0.0f);
    addCube(glm::vec3(0.0f, 5.05f, 0.0f), glm::vec3(5.0f, 0.1f, 5.0f), glm::vec3(0.82f), 0.95f, 0.0f, glm::vec3(0.0f), 0.0f);
    addCube(glm::vec3(0.0f, 2.5f, -2.55f), glm::vec3(5.0f, 5.0f, 0.1f), glm::vec3(0.82f), 0.95f, 0.0f, glm::vec3(0.0f), 0.0f);
    addCube(glm::vec3(-2.55f, 2.5f, 0.0f), glm::vec3(0.1f, 5.0f, 5.0f), glm::vec3(0.63f, 0.08f, 0.05f), 0.95f, 0.0f, glm::vec3(0.0f), 0.0f);
    addCube(glm::vec3(2.55f, 2.5f, 0.0f), glm::vec3(0.1f, 5.0f, 5.0f), glm::vec3(0.10f, 0.42f, 0.12f), 0.95f, 0.0f, glm::vec3(0.0f), 0.0f);
    addCube(glm::vec3(0.0f, 4.85f, 0.0f), glm::vec3(1.20f, 0.04f, 1.20f), glm::vec3(1.0f), 0.02f, 0.0f, glm::vec3(18.0f, 15.0f, 12.0f), 0.0f);
    addCube(glm::vec3(-0.85f, 1.0f, -0.60f), glm::vec3(1.10f, 2.00f, 1.10f), glm::vec3(0.78f), 0.65f, 0.0f, glm::vec3(0.0f), -18.0f);
    addCube(glm::vec3(0.95f, 0.60f, 0.70f), glm::vec3(1.20f, 1.20f, 1.20f), glm::vec3(0.78f), 0.55f, 0.0f, glm::vec3(0.0f), 16.0f);
    addSphere(glm::vec3(-1.10f, 0.72f, 1.10f), 0.72f, glm::vec3(0.97f, 0.97f, 0.99f), 0.03f, 1.0f, glm::vec3(0.0f));
    addSphere(glm::vec3(1.20f, 0.58f, -1.10f), 0.58f, glm::vec3(0.95f, 0.82f, 0.58f), 0.06f, 1.0f, glm::vec3(0.0f));
    addGlassCube(glm::vec3(0.30f, 0.82f, 1.55f), glm::vec3(0.70f, 1.45f, 0.16f), glm::vec3(0.96f, 0.99f, 1.0f),
                 0.10f, 0.01f, 1.52f, 1.0f, 0.16f, glm::vec3(0.90f, 0.97f, 1.0f), 2.2f, 0.028f, -10.0f);

    Light boxLight;
    boxLight.type = Light::Type::Point;
    boxLight.position = glm::vec3(0.0f, 4.75f, 0.0f);
    boxLight.color = glm::vec3(1.0f, 0.96f, 0.9f);
    boxLight.intensity = 40.0f;
    boxLight.range = 12.0f;
    boxLight.enabled = true;
    m_scene->addLight(boxLight);
    m_scene->setAmbientLight(glm::vec3(1.0f));
    if (m_rayTracingRenderer) {
        m_rayTracingRenderer->setLightPosition(glm::vec3(0.0f, 4.83f, 0.0f));
        m_rayTracingRenderer->setLightColor(glm::vec3(18.0f, 15.0f, 12.0f));
    }

    m_cameraController.setTarget(glm::vec3(0.0f, 2.15f, 0.0f));
    m_cameraController.setDistance(8.2f);
    m_cameraController.setRotation(0.0f, -4.0f);
    m_cameraController.update(m_camera);

    rebuildRayTracingScene();
}

Model* Application::addLoadedModelToScene(std::unique_ptr<Model> loadedModel) {
    if (!loadedModel) {
        return nullptr;
    }

    if (m_autoRayTracingCornellBoxActive) {
        resetSceneToDefaultState();
        m_autoRayTracingCornellBoxActive = false;
    }

    Model* model = m_scene->addModel(std::move(loadedModel));
    if (!model) {
        return nullptr;
    }

    const ModelRenderComplexity complexity = computeModelRenderComplexity(*model);
    if (complexity.triangleCount >= 1500000ull || complexity.primitiveCount >= 2500ull) {
        m_scene->setNaniteLikePixelErrorBudget(6.0f);
        m_scene->setNaniteLikeLodDistanceFloorScale(0.75f);
        m_scene->setNaniteLikeForcedLodLevel(-1);
        std::cout << "Large scene performance profile enabled: triangles="
                  << complexity.triangleCount
                  << " primitives=" << complexity.primitiveCount
                  << " vertices=" << complexity.vertexCount
                  << std::endl;
    } else if (complexity.triangleCount >= 500000ull || complexity.primitiveCount >= 1000ull) {
        m_scene->setNaniteLikePixelErrorBudget(3.0f);
        m_scene->setNaniteLikeLodDistanceFloorScale(0.55f);
        m_scene->setNaniteLikeForcedLodLevel(-1);
        std::cout << "Medium scene performance profile enabled: triangles="
                  << complexity.triangleCount
                  << " primitives=" << complexity.primitiveCount
                  << " vertices=" << complexity.vertexCount
                  << std::endl;
    }

    m_selectedModel = model;
    m_selectedModelIndex = static_cast<int>(m_scene->getModels().size()) - 1;
    m_modelTransforms.try_emplace(model, ModelTransformState{});
    // Center camera on loaded model
    BoundingBox bounds;
    {
        const BoundingBox local = model->getBoundingBox();
        const glm::mat4 transform = model->getTransform();
        const glm::vec3 corners[8] = {
            {local.min.x, local.min.y, local.min.z},
            {local.max.x, local.min.y, local.min.z},
            {local.min.x, local.max.y, local.min.z},
            {local.max.x, local.max.y, local.min.z},
            {local.min.x, local.min.y, local.max.z},
            {local.max.x, local.min.y, local.max.z},
            {local.min.x, local.max.y, local.max.z},
            {local.max.x, local.max.y, local.max.z},
        };
        for (const glm::vec3& c : corners) {
            const glm::vec4 p = transform * glm::vec4(c, 1.0f);
            bounds.extend(glm::vec3(p));
        }
    }
    glm::vec3 center = bounds.getCenter();
    float radius = bounds.getRadius();
    // m_cameraController.setTarget(center);
    // m_cameraController.setDistance(radius * 2.5f);
    m_cameraController.update(m_camera);
    rebuildRayTracingScene();
    return model;
}

void Application::loadModel(const std::string& filepath) {
    try {
        addLoadedModelToScene(Model::loadFromFile(*m_context, filepath));
    } catch (const std::exception& e) {
        std::cerr << "Failed to load model: " << e.what() << std::endl;
    }
}

void Application::queueModelLoad(const std::string& filepath) {
    if (filepath.empty()) {
        return;
    }
    if (m_asyncImportFuture.valid() || m_pendingAsyncImport.pending || m_pendingScenePresetLoad) {
        m_asyncImportError = "Another import is already running.";
        return;
    }

    m_pendingAsyncImport.pending = true;
    m_pendingAsyncImport.type = AsyncImportType::Model;
    m_pendingAsyncImport.path = filepath;
    m_asyncImportError.clear();
    m_asyncImportStatus = "Queued model import: " + filepath;
}

void Application::loadScene1RockPreview() {
    try {
        const std::filesystem::path rockPath = findExistingPathUpwards(
            std::filesystem::path("assets") / "scene1" / "rock_1k" / "boulder_01_1k.gltf"
        );
        if (rockPath.empty()) {
            std::cerr << "Scene1 rock asset not found: assets/scene1/rock_1k/boulder_01_1k.gltf" << std::endl;
            return;
        }

        resetSceneToDefaultState();
        m_autoRayTracingCornellBoxActive = false;

        m_scene->clearLights();
        Light keyLight;
        keyLight.type = Light::Type::Directional;
        keyLight.direction = glm::normalize(glm::vec3(-0.45f, -1.0f, -0.35f));
        keyLight.color = glm::vec3(1.0f, 0.94f, 0.84f);
        keyLight.intensity = 4.2f;
        keyLight.enabled = true;
        m_scene->addLight(keyLight);

        Light rimLight;
        rimLight.type = Light::Type::Point;
        rimLight.position = glm::vec3(-1.8f, 1.4f, 2.2f);
        rimLight.color = glm::vec3(0.45f, 0.62f, 1.0f);
        rimLight.intensity = 1.4f;
        rimLight.range = 5.0f;
        rimLight.enabled = true;
        m_scene->addLight(rimLight);
        m_scene->setAmbientLight(glm::vec3(0.12f, 0.13f, 0.14f));

        if (m_pbrRenderer) {
            m_pbrRenderer->setEnableIBL(false);
        }

        Model* model = m_scene->loadModel(rockPath.string());
        if (!model) {
            return;
        }

        m_selectedModel = model;
        m_selectedModelIndex = static_cast<int>(m_scene->getModels().size()) - 1;
        m_selectedMaterialIndex = 0;
        m_selectedLightIndex = -1;
        m_modelTransforms.clear();
        m_modelTransforms.try_emplace(model, ModelTransformState{});

        for (PBRMaterial& material : model->getMaterials()) {
            if (!material.occlusionTexture && material.metallicRoughnessTexture) {
                material.occlusionTexture = material.metallicRoughnessTexture;
                material.occlusionStrength = 0.75f;
            }
        }

        const BoundingBox local = model->getBoundingBox();
        const glm::mat4 transform = model->getTransform();
        BoundingBox bounds;
        const glm::vec3 corners[8] = {
            {local.min.x, local.min.y, local.min.z},
            {local.max.x, local.min.y, local.min.z},
            {local.min.x, local.max.y, local.min.z},
            {local.max.x, local.max.y, local.min.z},
            {local.min.x, local.min.y, local.max.z},
            {local.max.x, local.min.y, local.max.z},
            {local.min.x, local.max.y, local.max.z},
            {local.max.x, local.max.y, local.max.z},
        };
        for (const glm::vec3& c : corners) {
            bounds.extend(glm::vec3(transform * glm::vec4(c, 1.0f)));
        }

        const glm::vec3 center = bounds.getCenter();
        const float radius = std::max(bounds.getRadius(), 0.5f);
        m_cameraController.setTarget(center + glm::vec3(0.0f, radius * 0.08f, 0.0f));
        m_cameraController.setDistance(radius * 2.25f);
        m_cameraController.setRotation(-32.0f, -10.0f);
        m_cameraController.update(m_camera);

        std::cout << "Loaded scene1 rock preview: " << rockPath.string() << std::endl;
        rebuildRayTracingScene();
    } catch (const std::exception& e) {
        std::cerr << "Failed to load scene1 rock preview: " << e.what() << std::endl;
    }
}

void Application::loadScenePreset(const std::string& filepath) {
    try {
        const std::filesystem::path configPath = std::filesystem::path(filepath);
        if (configPath.empty()) {
            std::cerr << "Scene preset path is empty." << std::endl;
            return;
        }

        std::ifstream file(configPath);
        if (!file) {
            std::cerr << "Failed to open scene preset: " << configPath.string() << std::endl;
            return;
        }

        nlohmann::json config;
        file >> config;

        const std::filesystem::path sceneDir = configPath.parent_path();

        const auto readVec3 = [](const nlohmann::json& obj, const char* key, const glm::vec3& fallback) {
            if (!obj.contains(key) || !obj[key].is_array() || obj[key].size() < 3) {
                return fallback;
            }
            return glm::vec3(
                obj[key][0].get<float>(),
                obj[key][1].get<float>(),
                obj[key][2].get<float>()
            );
        };

        const auto readIvec3 = [](const nlohmann::json& obj, const char* key, const glm::ivec3& fallback) {
            if (!obj.contains(key) || !obj[key].is_array() || obj[key].size() < 3) {
                return fallback;
            }
            return glm::ivec3(
                obj[key][0].get<int>(),
                obj[key][1].get<int>(),
                obj[key][2].get<int>()
            );
        };

        const auto readVec4 = [](const nlohmann::json& obj, const char* key, const glm::vec4& fallback) {
            if (!obj.contains(key) || !obj[key].is_array() || obj[key].size() < 4) {
                return fallback;
            }
            return glm::vec4(
                obj[key][0].get<float>(),
                obj[key][1].get<float>(),
                obj[key][2].get<float>(),
                obj[key][3].get<float>()
            );
        };

        const auto loadTexture = [&](const nlohmann::json& obj,
                                     const char* key,
                                     VkFormat format) -> std::shared_ptr<Image> {
            if (!obj.contains(key) || !obj[key].is_string()) {
                return nullptr;
            }

            const std::filesystem::path path = sceneDir / obj[key].get<std::string>();
            std::error_code ec;
            if (!std::filesystem::exists(path, ec)) {
                std::cerr << "Scene preset texture missing: " << path.string() << std::endl;
                return nullptr;
            }

            try {
                return Image::createTextureImageWithFormat(*m_context, path.string(), format);
            } catch (const std::exception& e) {
                std::cerr << "Failed to load scene preset texture: " << path.string()
                          << " (" << e.what() << ")" << std::endl;
                return nullptr;
            }
        };

        const auto applyTransform = [&](Model* target, const nlohmann::json& obj) {
            if (!target) {
                return;
            }

            ModelTransformState transformState{};
            transformState.translation = readVec3(obj, "translation", glm::vec3(0.0f));
            transformState.rotationDeg = readVec3(obj, "rotationDeg", glm::vec3(0.0f));
            transformState.scale = obj.value("scale", 1.0f);
            m_modelTransforms[target] = transformState;

            glm::mat4 transform{1.0f};
            transform = glm::translate(transform, transformState.translation);
            transform = glm::rotate(transform, glm::radians(transformState.rotationDeg.x), glm::vec3(1.0f, 0.0f, 0.0f));
            transform = glm::rotate(transform, glm::radians(transformState.rotationDeg.y), glm::vec3(0.0f, 1.0f, 0.0f));
            transform = glm::rotate(transform, glm::radians(transformState.rotationDeg.z), glm::vec3(0.0f, 0.0f, 1.0f));
            transform = glm::scale(transform, glm::vec3(transformState.scale));
            target->setTransform(transform);
        };

        const auto applyMaterialPreset = [&](PBRMaterial& target, const nlohmann::json& mat) {
            if (!mat.is_object()) {
                return;
            }

            target.name = mat.value("name", target.name);
            target.semantic = mat.value("semantic", target.semantic);
            target.baseColorFactor = readVec4(mat, "baseColorFactor", target.baseColorFactor);
            target.metallicFactor = mat.value("metallicFactor", target.metallicFactor);
            target.roughnessFactor = mat.value("roughnessFactor", target.roughnessFactor);
            target.normalScale = mat.value("normalScale", target.normalScale);
            target.occlusionStrength = mat.value("occlusionStrength", target.occlusionStrength);
            target.emissiveFactor = readVec3(mat, "emissiveFactor", target.emissiveFactor);

            const MaterialSemantic presetSemantic = classifyMaterialSemantic(target);
            if (presetSemantic == MaterialSemantic::Mirror) {
                target.materialModel = MaterialModel::Glass;
                target.alphaMode = AlphaMode::Blend;
                target.metallicFactor = 1.0f;
                target.roughnessFactor = std::min(target.roughnessFactor, 0.035f);
                target.ior = 16.0f;
                target.transmissionFactor = 0.0f;
                target.thickness = 0.0f;
                target.refractionStrength = 0.0f;
                target.attenuationDistance = 0.0f;
            } else if (presetSemantic == MaterialSemantic::Light) {
                target.metallicFactor = 0.0f;
                target.roughnessFactor = std::min(target.roughnessFactor, 0.35f);
                target.emissiveFactor = glm::max(target.emissiveFactor, glm::vec3(target.baseColorFactor) * 1.2f);
            } else if (presetSemantic == MaterialSemantic::Floor) {
                target.metallicFactor = 0.0f;
                target.roughnessFactor = std::max(target.roughnessFactor, 0.58f);
            } else if (presetSemantic == MaterialSemantic::Metal) {
                target.metallicFactor = std::max(target.metallicFactor, 0.9f);
                target.roughnessFactor = std::min(target.roughnessFactor, 0.16f);
            }

            if (auto tex = loadTexture(mat, "baseColor", VK_FORMAT_R8G8B8A8_SRGB)) {
                target.baseColorTexture = tex;
            }
            if (auto tex = loadTexture(mat, "normal", VK_FORMAT_R8G8B8A8_UNORM)) {
                target.normalTexture = tex;
            }
            if (auto tex = loadTexture(mat, "roughness", VK_FORMAT_R8G8B8A8_UNORM)) {
                target.metallicRoughnessTexture = tex;
            }
            if (auto tex = loadTexture(mat, "metallicRoughness", VK_FORMAT_R8G8B8A8_UNORM)) {
                target.metallicRoughnessTexture = tex;
            }
            if (auto tex = loadTexture(mat, "ambientOcclusion", VK_FORMAT_R8G8B8A8_UNORM)) {
                target.occlusionTexture = tex;
            }
            if (auto tex = loadTexture(mat, "occlusion", VK_FORMAT_R8G8B8A8_UNORM)) {
                target.occlusionTexture = tex;
            }
            if (auto tex = loadTexture(mat, "emissive", VK_FORMAT_R8G8B8A8_SRGB)) {
                target.emissiveTexture = tex;
            }
        };

        resetSceneToDefaultState();
        m_autoRayTracingCornellBoxActive = false;
        m_modelTransforms.clear();
        m_primitiveStates.clear();

        std::vector<Model*> presetImportedModels;
        std::vector<std::string> presetImportedNames;
        std::vector<std::string> presetImportedPaths;

        if (m_pbrRenderer) {
            const bool enableIBL = config.value("lighting", nlohmann::json{}).value("enableIBL", false);
            m_pbrRenderer->setEnableIBL(enableIBL);
        }

        m_scene->clearLights();
        const nlohmann::json lighting = config.value("lighting", nlohmann::json{});
        m_scene->setAmbientLight(readVec3(lighting, "ambient", glm::vec3(0.08f, 0.09f, 0.10f)));

        const nlohmann::json directional = lighting.value("directional", nlohmann::json{});
        if (!directional.empty()) {
            Light light;
            light.type = Light::Type::Directional;
            light.direction = glm::normalize(readVec3(directional, "direction", glm::vec3(-0.45f, -1.0f, -0.32f)));
            light.color = readVec3(directional, "color", glm::vec3(1.0f, 0.94f, 0.84f));
            light.intensity = directional.value("intensity", 4.5f);
            light.enabled = true;
            m_scene->addLight(light);
        }

        const nlohmann::json lights = lighting.value("lights", nlohmann::json::array());
        if (lights.is_array()) {
            for (const auto& lightJson : lights) {
                if (!lightJson.is_object()) {
                    continue;
                }

                Light light;
                const std::string type = lightJson.value("type", "point");
                if (type == "directional") {
                    light.type = Light::Type::Directional;
                } else if (type == "spot") {
                    light.type = Light::Type::Spot;
                } else {
                    light.type = Light::Type::Point;
                }

                light.position = readVec3(lightJson, "position", light.position);
                light.direction = glm::normalize(readVec3(lightJson, "direction", light.direction));
                light.color = readVec3(lightJson, "color", light.color);
                light.intensity = lightJson.value("intensity", light.intensity);
                light.range = lightJson.value("range", light.range);
                light.innerConeAngle = glm::radians(lightJson.value("innerCone", glm::degrees(light.innerConeAngle)));
                light.outerConeAngle = glm::radians(lightJson.value("outerCone", glm::degrees(light.outerConeAngle)));
                light.enabled = lightJson.value("enabled", true);
                m_scene->addLight(light);
            }
        }

        const nlohmann::json ground = config.value("ground", nlohmann::json{});
        PrimitiveParams params{};
        params.size = readVec3(ground, "size", glm::vec3(18.0f, 0.0f, 12.0f));

        auto model = Model::createPrimitive(*m_context, PrimitiveType::Plane, params);
        if (!model || model->getMaterials().empty()) {
            std::cerr << "Failed to create scene preset ground plane." << std::endl;
            return;
        }

        PBRMaterial& material = model->getMaterials()[0];
        const nlohmann::json mat = ground.value("material", nlohmann::json{});
        material.name = mat.value("name", std::string("Scene Ground"));
        material.semantic = mat.value("semantic", std::string("floor"));
        material.baseColorFactor = readVec4(mat, "baseColorFactor", glm::vec4(1.0f));
        material.metallicFactor = mat.value("metallicFactor", 0.0f);
        material.roughnessFactor = mat.value("roughnessFactor", 1.0f);
        material.normalScale = mat.value("normalScale", 1.25f);
        material.occlusionStrength = mat.value("occlusionStrength", 0.9f);
        material.baseColorTexture = loadTexture(mat, "baseColor", VK_FORMAT_R8G8B8A8_SRGB);
        material.normalTexture = loadTexture(mat, "normal", VK_FORMAT_R8G8B8A8_UNORM);
        material.metallicRoughnessTexture = loadTexture(mat, "roughness", VK_FORMAT_R8G8B8A8_UNORM);
        material.occlusionTexture = loadTexture(mat, "ambientOcclusion", VK_FORMAT_R8G8B8A8_UNORM);

        Model* groundModel = m_scene->addModel(std::move(model));
        if (!groundModel) {
            return;
        }

        applyTransform(groundModel, ground);
        m_primitiveStates[groundModel] = PrimitiveState{PrimitiveType::Plane, params};
        m_selectedModel = groundModel;
        m_selectedModelIndex = static_cast<int>(m_scene->getModels().size()) - 1;
        m_selectedMaterialIndex = 0;
        m_selectedLightIndex = -1;

        const nlohmann::json models = config.value("models", nlohmann::json::array());
        if (models.is_array()) {
            for (const auto& modelJson : models) {
                if (!modelJson.is_object() || !modelJson.contains("path") || !modelJson["path"].is_string()) {
                    continue;
                }

                const std::filesystem::path modelPath = sceneDir / modelJson["path"].get<std::string>();
                std::error_code ec;
                if (!std::filesystem::exists(modelPath, ec)) {
                    std::cerr << "Scene preset model missing: " << modelPath.string() << std::endl;
                    continue;
                }

                Model* imported = m_scene->loadModel(modelPath.string());
                if (!imported) {
                    continue;
                }

                applyTransform(imported, modelJson);
                presetImportedModels.push_back(imported);
                presetImportedNames.push_back(modelJson.value("name", imported->getName()));
                presetImportedPaths.push_back(modelJson["path"].get<std::string>());

                auto& importedMaterials = imported->getMaterials();
                if (modelJson.contains("material") && modelJson["material"].is_object()) {
                    for (auto& importedMaterial : importedMaterials) {
                        applyMaterialPreset(importedMaterial, modelJson["material"]);
                    }
                }
                const nlohmann::json materialOverrides = modelJson.value("materials", nlohmann::json::array());
                if (materialOverrides.is_array()) {
                    for (size_t i = 0; i < materialOverrides.size(); i++) {
                        const auto& materialJson = materialOverrides[i];
                        if (!materialJson.is_object()) {
                            continue;
                        }
                        const size_t materialIndex = materialJson.value("index", static_cast<int>(i));
                        if (materialIndex >= importedMaterials.size()) {
                            continue;
                        }
                        applyMaterialPreset(importedMaterials[materialIndex], materialJson);
                    }
                }
                m_modelTransforms.try_emplace(imported, ModelTransformState{});
                m_selectedModel = imported;
                m_selectedModelIndex = static_cast<int>(m_scene->getModels().size()) - 1;
            }
        }

        const auto findPresetModel = [&](const nlohmann::json& obj) -> Model* {
            if (presetImportedModels.empty()) {
                return nullptr;
            }

            const std::string name = obj.value("model", obj.value("name", std::string{}));
            if (!name.empty()) {
                for (size_t i = 0; i < presetImportedModels.size(); i++) {
                    if (presetImportedNames[i] == name || (presetImportedModels[i] && presetImportedModels[i]->getName() == name)) {
                        return presetImportedModels[i];
                    }
                }
            }

            const std::string path = obj.value("path", std::string{});
            if (!path.empty()) {
                for (size_t i = 0; i < presetImportedModels.size(); i++) {
                    if (presetImportedPaths[i] == path) {
                        return presetImportedModels[i];
                    }
                }
            }

            return presetImportedModels.front();
        };

        const nlohmann::json simulation = config.value("simulation", nlohmann::json{});
        if (simulation.is_object()) {
            const std::string renderMode = simulation.value("defaultFluidRenderMode", std::string{});
            std::string renderModeLower = renderMode;
            std::transform(renderModeLower.begin(), renderModeLower.end(), renderModeLower.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (renderModeLower == "mc" || renderModeLower == "marchingcubes" || renderModeLower == "marching_cubes" || renderModeLower == "marching-cubes") {
                m_fluidRenderMode = FluidRenderMode::MarchingCubesSoftRT;
            } else if (renderModeLower == "ssfr" || renderModeLower == "screen_space") {
                m_fluidRenderMode = FluidRenderMode::SSFR;
            } else if (renderModeLower == "points" || renderModeLower == "point_sprites" || renderModeLower == "point-sprites") {
                m_fluidRenderMode = FluidRenderMode::PointSprites;
            }

            const nlohmann::json mc = simulation.value("marchingCubes", nlohmann::json{});
            if (mc.is_object()) {
                m_mcGridResolution = static_cast<uint32_t>(std::clamp(mc.value("gridResolution", static_cast<int>(m_mcGridResolution)), 16, 256));
                m_mcIsoValue = mc.value("isoValue", m_mcIsoValue);
                m_mcAutoIso = mc.value("autoIso", m_mcAutoIso);
                m_mcAutoIsoFactor = mc.value("autoIsoFactor", m_mcAutoIsoFactor);
                m_mcAutoIsoSmoothing = mc.value("autoIsoSmoothing", m_mcAutoIsoSmoothing);
                m_mcCompositeQuality = static_cast<uint32_t>(std::clamp(mc.value("compositeQuality", static_cast<int>(m_mcCompositeQuality)), 0, 2));
            }

            if (m_simulationPipeline) {
                SimulationSettings& settings = m_simulationPipeline->settings();
                const nlohmann::json simSettings = simulation.value("settings", nlohmann::json{});
                settings.enabled = simSettings.value("enabled", simulation.value("enabled", settings.enabled));
                settings.type = SimulationType::Fluid;
                settings.substeps = std::max(1, simSettings.value("substeps", settings.substeps));
                settings.timeScale = simSettings.value("timeScale", settings.timeScale);
                settings.fluidFixedDt = simSettings.value("fluidFixedDt", settings.fluidFixedDt);

                FluidSimulation& fluid = m_simulationPipeline->fluid();
                const nlohmann::json fluidJson = simulation.value("fluid", nlohmann::json{});
                if (fluidJson.is_object()) {
                    const std::string solver = fluidJson.value("solver", std::string{"PBF"});
                    std::string solverLower = solver;
                    std::transform(solverLower.begin(), solverLower.end(), solverLower.begin(), [](unsigned char c) {
                        return static_cast<char>(std::tolower(c));
                    });
                    if (solverLower == "pbf") {
                        fluid.setSolver(FluidSolverType::PBF);
                    } else if (solverLower == "sph" || solverLower == "wcsph") {
                        fluid.setSolver(FluidSolverType::SPH);
                    } else if (solverLower == "pcisph") {
                        fluid.setSolver(FluidSolverType::PCISPH);
                    } else if (solverLower == "flip") {
                        fluid.setSolver(FluidSolverType::FLIP);
                    } else if (solverLower == "mpm") {
                        fluid.setSolver(FluidSolverType::MPM);
                    } else if (solverLower == "mpm2") {
                        fluid.setSolver(FluidSolverType::MPM2);
                    }

                    FluidParams fp = fluid.getParams();
                    fp.maxParticles = fluidJson.value("maxParticles", fp.maxParticles);
                    fp.particleRadius = fluidJson.value("particleRadius", fp.particleRadius);
                    fp.viscosity = fluidJson.value("viscosity", fp.viscosity);
                    fp.solverIterations = fluidJson.value("solverIterations", fp.solverIterations);
                    fp.flipGridResolution = readIvec3(fluidJson, "gridResolution", fp.flipGridResolution);
                    fp.gravity = readVec3(fluidJson, "gravity", fp.gravity);
                    fp.boundsMin = readVec3(fluidJson, "boundsMin", fp.boundsMin);
                    fp.boundsMax = readVec3(fluidJson, "boundsMax", fp.boundsMax);
                    fp.innerBoundsType = fluidJson.value("innerBoundsType", fp.innerBoundsType);
                    fp.innerCylinderAxis = fluidJson.value("innerCylinderAxis", fp.innerCylinderAxis);
                    fp.innerBoundsCenter = readVec3(fluidJson, "innerBoundsCenter", fp.innerBoundsCenter);
                    fp.innerBoundsRadius = fluidJson.value("innerBoundsRadius", fp.innerBoundsRadius);
                    fp.enableSurfaceTension = fluidJson.value("enableSurfaceTension", fp.enableSurfaceTension);
                    fp.surfaceTensionCoefficient = fluidJson.value("surfaceTensionCoefficient", fp.surfaceTensionCoefficient);
                    fp.surfaceTensionThreshold = fluidJson.value("surfaceTensionThreshold", fp.surfaceTensionThreshold);
                    fp.autoMaxNeighbors = fluidJson.value("autoMaxNeighbors", fp.autoMaxNeighbors);
                    fp.maxNeighbors = fluidJson.value("maxNeighbors", fp.maxNeighbors);
                    fp.maxNeighborsMax = fluidJson.value("maxNeighborsMax", fp.maxNeighborsMax);
                    fp.enableFoam = fluidJson.value("enableFoam", fp.enableFoam);
                    fp.enableAnisotropicKernel = fluidJson.value("enableAnisotropicKernel", fp.enableAnisotropicKernel);
                    fp.anisotropicBaseRadiusScale = fluidJson.value("anisotropicBaseRadiusScale", fp.anisotropicBaseRadiusScale);
                    fp.pbfInitialSpawnEnabled = fluidJson.value("initialSpawnEnabled", fp.pbfInitialSpawnEnabled);
                    fp.pbfInitialSlowFill = fluidJson.value("initialSlowFill", fp.pbfInitialSlowFill);
                    fp.pbfInitialFillRate = fluidJson.value("initialFillRate", fp.pbfInitialFillRate);
                    fp.pbfInitialEmitterRadius = fluidJson.value("initialEmitterRadius", fp.pbfInitialEmitterRadius);
                    fp.pbfInitialEmitterSpeed = fluidJson.value("initialEmitterSpeed", fp.pbfInitialEmitterSpeed);
                    fp.pbfInitialEmitterConeAngleDeg = fluidJson.value("initialEmitterConeAngleDeg", fp.pbfInitialEmitterConeAngleDeg);
                    fp.pbfInitialEmitterCenter = readVec3(fluidJson, "initialEmitterCenter", fp.pbfInitialEmitterCenter);

                    const nlohmann::json emitter = fluidJson.value("emitter", nlohmann::json{});
                    if (emitter.is_object()) {
                        fp.emitterWaterColumn = emitter.value("enabled", fp.emitterWaterColumn);
                        fp.emitterWaterSide = emitter.value("side", fp.emitterWaterSide);
                        fp.emitterWaterRadius = emitter.value("radius", fp.emitterWaterRadius);
                        fp.emitterWaterRate = emitter.value("rate", fp.emitterWaterRate);
                        fp.emitterWaterSpeed = emitter.value("speed", fp.emitterWaterSpeed);
                        fp.emitterWaterCenterY = emitter.value("centerY", fp.emitterWaterCenterY);
                        fp.emitterWaterCenterZ = emitter.value("centerZ", fp.emitterWaterCenterZ);
                    }

                    const nlohmann::json collision = simulation.value("collision", nlohmann::json{});
                    if (collision.is_object()) {
                        const nlohmann::json triangle = collision.value("triangleCollider", nlohmann::json{});
                        fp.pbfEnableTriangleColliders = triangle.value("enabled", fp.pbfEnableTriangleColliders);
                        fp.pbfTriangleColliderThickness = triangle.value("thickness", fp.pbfTriangleColliderThickness);
                        fp.pbfTriangleTwoWayCoupling = triangle.value("twoWayCoupling", fp.pbfTriangleTwoWayCoupling);
                        fp.pbfTriangleCouplingStrength = triangle.value("couplingStrength", fp.pbfTriangleCouplingStrength);
                        fp.pbfTriangleCouplingAngularStrength = triangle.value("couplingAngularStrength", fp.pbfTriangleCouplingAngularStrength);
                        fp.pbfTriangleCouplingMaxParticleDeltaV = triangle.value("maxParticleDeltaV", fp.pbfTriangleCouplingMaxParticleDeltaV);
                    }

                    fluid.setParams(fp);
                    fluid.resetEmitter();
                    m_overrideFluidRenderRadius = true;
                    m_fluidRenderRadius = fp.particleRadius;
                }
            }

            const nlohmann::json collision = simulation.value("collision", nlohmann::json{});
            if (collision.is_object()) {
                const nlohmann::json triangle = collision.value("triangleCollider", nlohmann::json{});
                if (triangle.value("enabled", false)) {
                    m_triangleColliderEntries.clear();
                    const nlohmann::json modelsJson = triangle.value("models", nlohmann::json::array());
                    std::vector<Model*> targets;
                    if (modelsJson.is_array() && !modelsJson.empty()) {
                        for (const auto& modelRef : modelsJson) {
                            if (!modelRef.is_object()) continue;
                            if (Model* target = findPresetModel(modelRef)) {
                                targets.push_back(target);
                            }
                        }
                    } else {
                        targets = presetImportedModels;
                    }

                    for (Model* target : targets) {
                        if (!target) continue;
                        target->updateTransforms();
                        TriangleColliderEntry entry;
                        entry.model = target;
                        appendModelTrianglesModelSpace(*target, entry.triangles);
                        if (!entry.triangles.empty()) {
                            m_triangleColliderEntries.push_back(std::move(entry));
                        }
                    }
                    m_modelPhysicsEnableModelCollisions = !m_triangleColliderEntries.empty();
                }

                const nlohmann::json sdf = collision.value("sdf", nlohmann::json{});
                if (sdf.value("enabled", false)) {
                    m_sdfParams.resolution = readIvec3(sdf, "resolution", m_sdfParams.resolution);
                    m_sdfParams.paddingVoxels = sdf.value("paddingVoxels", m_sdfParams.paddingVoxels);
                    m_sdfParams.signedDistance = sdf.value("signedDistance", m_sdfParams.signedDistance);
                    m_sdfParams.clipBoundsEnabled = sdf.value("clipBoundsEnabled", m_sdfParams.clipBoundsEnabled);
                    m_sdfParams.clipBoundsMin = readVec3(sdf, "clipBoundsMin", m_sdfParams.clipBoundsMin);
                    m_sdfParams.clipBoundsMax = readVec3(sdf, "clipBoundsMax", m_sdfParams.clipBoundsMax);

                    if (sdf.value("buildOnLoad", true)) {
                        m_pendingSdfBuild = PendingSdfBuild{};
                        m_pendingSdfBuild.pending = true;
                        m_pendingSdfBuild.allModels = sdf.value("allModels", true);
                        if (!m_pendingSdfBuild.allModels) {
                            m_pendingSdfBuild.model = findPresetModel(sdf);
                        }
                        m_pendingSdfBuild.params = m_sdfParams;
                        m_showSdfBounds = sdf.value("showBounds", m_showSdfBounds);
                    }
                }
            }
        }

        const nlohmann::json camera = config.value("camera", nlohmann::json{});
        m_cameraController.setTarget(readVec3(camera, "target", glm::vec3(0.0f, 0.2f, 0.0f)));
        m_cameraController.setDistance(camera.value("distance", 13.0f));
        const glm::vec3 cameraRotation = readVec3(camera, "rotation", glm::vec3(-35.0f, -22.0f, 0.0f));
        m_cameraController.setRotation(cameraRotation.x, cameraRotation.y);
        m_cameraController.update(m_camera);

        std::cout << "Loaded scene preset: " << configPath.string() << std::endl;
        rebuildRayTracingScene();
    } catch (const std::exception& e) {
        std::cerr << "Failed to load scene preset: " << e.what() << std::endl;
    }
}

void Application::queueScenePresetLoad(const std::string& filepath) {
    if (filepath.empty()) {
        return;
    }
    if (m_asyncImportFuture.valid() || m_pendingAsyncImport.pending) {
        m_asyncImportError = "Another import is already running.";
        return;
    }
    m_pendingScenePresetLoad = true;
    m_pendingScenePresetPath = filepath;
    m_asyncImportError.clear();
    m_asyncImportStatus = "Queued scene import: " + filepath;
}

void Application::queueScene2PresetLoad() {
    const std::filesystem::path configPath = findExistingPathUpwards(
        std::filesystem::path("assets") / "scene2" / "scene2.json"
    );
    if (configPath.empty()) {
        std::cerr << "Scene 2 config not found: assets/scene2/scene2.json" << std::endl;
        return;
    }

    queueScenePresetLoad(configPath.string());
}

void Application::processPendingScenePresetLoad() {
    if (!m_pendingScenePresetLoad) {
        return;
    }
    if (m_asyncImportFuture.valid() || m_pendingAsyncImport.pending) {
        return;
    }

    const std::string path = m_pendingScenePresetPath;
    m_pendingScenePresetLoad = false;
    m_pendingScenePresetPath.clear();

    if (m_context) {
        m_context->waitIdle();
    }
    loadScenePreset(path);
}

bool Application::processPendingAsyncImport() {
    if (m_pendingAsyncImport.pending && !m_asyncImportFuture.valid()) {
        PendingAsyncImport job = m_pendingAsyncImport;
        m_pendingAsyncImport = PendingAsyncImport{};

        m_asyncImportError.clear();
        m_asyncImportStatus = "Loading model: " + job.path;
        if (m_window) {
            glfwSetWindowTitle(m_window->getHandle(), (m_windowTitle + " - " + m_asyncImportStatus).c_str());
        }

        VulkanContext* context = m_context.get();
        m_asyncImportFuture = std::async(std::launch::async, [context, job]() -> std::unique_ptr<Model> {
            if (!context) {
                throw std::runtime_error("Vulkan context is not available.");
            }
            if (job.type != AsyncImportType::Model) {
                throw std::runtime_error("Unsupported async import type.");
            }
            return Model::loadFromFile(*context, job.path);
        });
        return true;
    }

    if (!m_asyncImportFuture.valid()) {
        return false;
    }

    const auto st = m_asyncImportFuture.wait_for(std::chrono::seconds(0));
    if (st != std::future_status::ready) {
        return true;
    }

    try {
        std::unique_ptr<Model> model = m_asyncImportFuture.get();
        if (m_context) {
            m_context->waitIdle();
        }
        addLoadedModelToScene(std::move(model));
        m_asyncImportStatus.clear();
    } catch (const std::exception& e) {
        m_asyncImportError = e.what();
        m_asyncImportStatus.clear();
    } catch (...) {
        m_asyncImportError = "Unknown async import error.";
        m_asyncImportStatus.clear();
    }

    if (m_window) {
        glfwSetWindowTitle(m_window->getHandle(), m_windowTitle.c_str());
    }

    return false;
}

void Application::createGpuProfilerResources() {
    destroyGpuProfilerResources();
    if (!m_context) {
        return;
    }

    const VkPhysicalDeviceProperties props = m_context->getDeviceProperties();
    m_gpuTimestampPeriodNs = props.limits.timestampPeriod;
    m_gpuProfilerSupported = false;

    const QueueFamilyIndices qfi = m_context->getQueueFamilyIndices();
    if (!qfi.graphicsFamily.has_value()) {
        return;
    }

    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_context->getPhysicalDevice(), &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(m_context->getPhysicalDevice(), &familyCount, families.data());
    if (*qfi.graphicsFamily >= familyCount || families[*qfi.graphicsFamily].timestampValidBits == 0u || m_gpuTimestampPeriodNs <= 0.0f) {
        return;
    }

    VkQueryPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    poolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    poolInfo.queryCount = MAX_FRAMES_IN_FLIGHT * static_cast<uint32_t>(GpuProfileMarker::Count);
    VK_CHECK(vkCreateQueryPool(m_context->getDevice(), &poolInfo, nullptr, &m_gpuProfilerQueryPool));

    m_gpuProfilerSupported = true;
    m_gpuProfilerFramePending.fill(false);
    m_gpuProfileIntervalMs.fill(0.0f);
    m_gpuProfileTotalMs = 0.0f;
    m_gpuProfilerHasValidData = false;
}

void Application::destroyGpuProfilerResources() {
    if (m_context && m_gpuProfilerQueryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_context->getDevice(), m_gpuProfilerQueryPool, nullptr);
        m_gpuProfilerQueryPool = VK_NULL_HANDLE;
    }
    m_gpuProfilerSupported = false;
    m_gpuProfilerFramePending.fill(false);
    m_gpuProfilerHasValidData = false;
}

void Application::readGpuProfilerFrame(uint32_t frameIndex) {
    if (!m_gpuProfilerSupported || m_gpuProfilerQueryPool == VK_NULL_HANDLE || frameIndex >= MAX_FRAMES_IN_FLIGHT) {
        return;
    }
    if (!m_gpuProfilerFramePending[frameIndex]) {
        return;
    }

    constexpr uint32_t markerCount = static_cast<uint32_t>(GpuProfileMarker::Count);
    std::array<uint64_t, markerCount> timestamps{};
    const uint32_t firstQuery = frameIndex * markerCount;
    const VkResult result = vkGetQueryPoolResults(
        m_context->getDevice(),
        m_gpuProfilerQueryPool,
        firstQuery,
        markerCount,
        sizeof(uint64_t) * timestamps.size(),
        timestamps.data(),
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT
    );

    m_gpuProfilerFramePending[frameIndex] = false;
    if (result != VK_SUCCESS) {
        return;
    }

    constexpr size_t intervalCount = static_cast<size_t>(GpuProfileMarker::Count) - 1u;
    for (size_t i = 0; i < intervalCount; ++i) {
        const uint64_t a = timestamps[i];
        const uint64_t b = timestamps[i + 1u];
        m_gpuProfileIntervalMs[i] = (b >= a) ? (static_cast<float>(b - a) * m_gpuTimestampPeriodNs * 1e-6f) : 0.0f;
    }

    const uint64_t first = timestamps.front();
    const uint64_t last = timestamps.back();
    m_gpuProfileTotalMs = (last >= first) ? (static_cast<float>(last - first) * m_gpuTimestampPeriodNs * 1e-6f) : 0.0f;
    m_gpuProfilerHasValidData = true;
}

void Application::beginGpuProfilerFrame(VkCommandBuffer commandBuffer) {
    if (!m_gpuProfilerEnabled || !m_gpuProfilerSupported || m_gpuProfilerQueryPool == VK_NULL_HANDLE) {
        return;
    }

    const uint32_t markerCount = static_cast<uint32_t>(GpuProfileMarker::Count);
    const uint32_t firstQuery = m_currentFrame * markerCount;
    vkCmdResetQueryPool(commandBuffer, m_gpuProfilerQueryPool, firstQuery, markerCount);
    vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_gpuProfilerQueryPool, firstQuery + static_cast<uint32_t>(GpuProfileMarker::FrameStart));
    m_gpuProfilerFramePending[m_currentFrame] = true;
}

void Application::writeGpuProfilerMarker(VkCommandBuffer commandBuffer, GpuProfileMarker marker) {
    if (!m_gpuProfilerEnabled || !m_gpuProfilerSupported || m_gpuProfilerQueryPool == VK_NULL_HANDLE) {
        return;
    }

    const uint32_t markerCount = static_cast<uint32_t>(GpuProfileMarker::Count);
    const uint32_t query = m_currentFrame * markerCount + static_cast<uint32_t>(marker);
    vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_gpuProfilerQueryPool, query);
}

void Application::drawFrame() {
    if (m_pendingSwapchainRecreate) {
        m_pendingSwapchainRecreate = false;
        recreateSwapChain();
        return;
    }

    using CpuProfileClock = std::chrono::steady_clock;
    constexpr size_t cpuMarkerCount = static_cast<size_t>(CpuProfileMarker::Count);
    std::array<CpuProfileClock::time_point, cpuMarkerCount> cpuProfileMarks{};
    auto markCpuProfile = [&](CpuProfileMarker marker) {
        cpuProfileMarks[static_cast<size_t>(marker)] = CpuProfileClock::now();
    };
    auto finishCpuProfile = [&]() {
        constexpr size_t intervalCount = static_cast<size_t>(CpuProfileMarker::Count) - 1u;
        for (size_t i = 0; i < intervalCount; ++i) {
            m_cpuProfileIntervalMs[i] = std::chrono::duration<float, std::milli>(cpuProfileMarks[i + 1u] - cpuProfileMarks[i]).count();
        }
        m_cpuProfileTotalMs = std::chrono::duration<float, std::milli>(
            cpuProfileMarks[static_cast<size_t>(CpuProfileMarker::AfterStartupWork)] - cpuProfileMarks[0]
        ).count();
        m_cpuProfilerHasValidData = true;
    };
    markCpuProfile(CpuProfileMarker::FrameStart);

    auto applyOutputs = [&](const std::vector<SdfBuildOutput>& outputs) {
        if (!m_scene) {
            return;
        }

        for (const SdfBuildOutput& out : outputs) {
            Model* target = nullptr;
            for (const auto& mp : m_scene->getModels()) {
                if (mp.get() == out.model) {
                    if (out.modelName.empty() || (mp && mp->getName() == out.modelName)) {
                        target = mp.get();
                        break;
                    }
                }
            }
            if (!target && !out.modelName.empty()) {
                for (const auto& mp : m_scene->getModels()) {
                    if (mp && mp->getName() == out.modelName) {
                        target = mp.get();
                        break;
                    }
                }
            }
            if (!target) continue;

            SdfEntry* entry = nullptr;
            for (SdfEntry& e : m_sdfEntries) {
                if (e.model == target) {
                    entry = &e;
                    break;
                }
            }
            if (!entry) {
                m_sdfEntries.push_back(SdfEntry{});
                m_sdfEntries.back().model = target;
                m_sdfEntries.back().shadow.enabled = true;
                m_sdfEntries.back().shadow.strength = m_sdfSoftShadowStrength;
                m_sdfEntries.back().shadow.softness = m_sdfSoftShadowSoftness;
                m_sdfEntries.back().shadow.normalBias = m_sdfSoftShadowNormalBias;
                entry = &m_sdfEntries.back();
            }

            entry->volume = out.volume;
            entry->volume.revision = std::max<uint64_t>(entry->volume.revision, m_sdfBuildGeneration);
            entry->surfaceSamples.clear();
            entry->surfaceSamplesResolution = glm::ivec3(0);
            entry->surfaceSamplesValueCount = 0;
        }
        m_sdfShadowBuffersDirty = true;
        if (!m_sdfEntries.empty()) {
            m_showSdfBounds = true;
        }
        m_sdfStatus = "SDF build completed: " + std::to_string(outputs.size()) + " volume(s).";
    };

    if (m_sdfBuildRunningGeneration.has_value() && m_sdfBuildFuture.valid()) {
        const auto st = m_sdfBuildFuture.wait_for(std::chrono::seconds(0));
        if (st == std::future_status::ready) {
            SdfBuildJobResult r = m_sdfBuildFuture.get();
            const uint64_t gen = *m_sdfBuildRunningGeneration;

            m_sdfBuildRunningGeneration.reset();
            m_sdfBuildProgressTotal = 0;

            if (r.generation == gen) {
                if (!r.error.empty()) {
                    m_sdfError = r.error;
                    m_sdfStatus = "SDF build failed.";
                } else if (m_scene) {
                    for (const SdfBuildOutput& out : r.outputs) {
                        Model* target = nullptr;
                        for (const auto& mp : m_scene->getModels()) {
                            if (mp.get() == out.model) {
                                if (out.modelName.empty() || (mp && mp->getName() == out.modelName)) {
                                    target = mp.get();
                                    break;
                                }
                            }
                        }
                        if (!target && !out.modelName.empty()) {
                            for (const auto& mp : m_scene->getModels()) {
                                if (mp && mp->getName() == out.modelName) {
                                    target = mp.get();
                                    break;
                                }
                            }
                        }
                        if (!target) continue;

                        SdfEntry* entry = nullptr;
                        for (SdfEntry& e : m_sdfEntries) {
                            if (e.model == target) {
                                entry = &e;
                                break;
                            }
                        }
                        if (!entry) {
                            m_sdfEntries.push_back(SdfEntry{});
                            m_sdfEntries.back().model = target;
                            m_sdfEntries.back().shadow.enabled = true;
                            m_sdfEntries.back().shadow.strength = m_sdfSoftShadowStrength;
                            m_sdfEntries.back().shadow.softness = m_sdfSoftShadowSoftness;
                            m_sdfEntries.back().shadow.normalBias = m_sdfSoftShadowNormalBias;
                            entry = &m_sdfEntries.back();
                        }

                        entry->volume = out.volume;
                        entry->volume.revision = r.generation;
                        entry->surfaceSamples.clear();
                        entry->surfaceSamplesResolution = glm::ivec3(0);
                        entry->surfaceSamplesValueCount = 0;
                    }
                    m_sdfShadowBuffersDirty = true;
                    if (!m_sdfEntries.empty()) {
                        m_showSdfBounds = true;
                    }
                }
            }
        }
    }

    processPendingScenePresetLoad();
    markCpuProfile(CpuProfileMarker::AfterScenePreset);

    bool commandBufferResetForThisFrame = false;

    if (m_pendingFluidParams.pending && m_simulationPipeline) {
        if (m_context) {
            m_context->waitIdle();
        }
        for (VkCommandBuffer cb : m_commandBuffers) {
            if (cb != VK_NULL_HANDLE) {
                vkResetCommandBuffer(cb, 0);
            }
        }
        commandBufferResetForThisFrame = true;
        FluidSimulation& fluid = m_simulationPipeline->fluid();
        fluid.setParams(m_pendingFluidParams.params);
        if (m_pendingFluidParams.resetEmitter) {
            fluid.resetEmitter();
        }
        m_pendingFluidParams = PendingFluidParams{};
    }

    if (m_simulationPipeline && m_scene) {
        const SimulationSettings& s = m_simulationPipeline->settings();
        if (s.enabled && s.type == SimulationType::Fluid) {
            FluidSimulation& fluid = m_simulationPipeline->fluid();
            const FluidParams fp = fluid.getParams();
            // Two-way coupling only drives rigid bodies when the user has
            // explicitly enabled Model Physics and an SDF exists; otherwise
            // the impulses are silently dropped.
            const bool couplingEligible = m_modelPhysicsSystemEnabled && !m_sdfEntries.empty();
            if (fp.pbfSdfTwoWayCoupling && couplingEligible) {
                const float couplingDt = std::clamp(m_deltaTime, 0.0f, 1.0f / 30.0f);
                const float couplingLinDamp = std::max(0.0f, fp.pbfSdfCouplingSolidLinearDamping);
                const float couplingAngDamp = std::max(0.0f, fp.pbfSdfCouplingSolidAngularDamping);
                float couplingMinRotDeg = fp.pbfSdfCouplingMinSolidRotationDegPerFrame;
                if (!std::isfinite(couplingMinRotDeg) || couplingMinRotDeg < 0.0f) {
                    couplingMinRotDeg = 0.0f;
                }
                float couplingMaxRotDeg = fp.pbfSdfCouplingMaxSolidRotationDegPerFrame;
                if (!std::isfinite(couplingMaxRotDeg) || couplingMaxRotDeg < 0.0f) {
                    couplingMaxRotDeg = 90.0f;
                }
                couplingMaxRotDeg = std::clamp(couplingMaxRotDeg, 0.0f, 90.0f);
                couplingMinRotDeg = std::clamp(couplingMinRotDeg, 0.0f, 90.0f);
                if (couplingMaxRotDeg > 0.0f) {
                    couplingMinRotDeg = std::min(couplingMinRotDeg, couplingMaxRotDeg);
                }

                std::vector<glm::vec3> lin;
                std::vector<glm::vec3> ang;
                const uint32_t n = fluid.consumeSdfCouplingImpulses(lin, ang);
                const uint32_t m = static_cast<uint32_t>(std::min<size_t>(n, m_sdfColliderModels.size()));
                if (m > 0u && lin.size() >= m && ang.size() >= m) {
                    auto clampMag = [](const glm::vec3& v, float maxMag) -> glm::vec3 {
                        if (maxMag <= 0.0f) return glm::vec3(0.0f);
                        const float l2 = glm::dot(v, v);
                        if (l2 <= maxMag * maxMag) return v;
                        const float l = std::sqrt(std::max(0.0f, l2));
                        if (l <= 1e-8f) return glm::vec3(0.0f);
                        return v * (maxMag / l);
                    };

                    const float maxSolidDv = std::max(0.0f, fp.pbfSdfCouplingMaxSolidDeltaV);
                    const float maxSolidDw = std::max(0.0f, fp.pbfSdfCouplingMaxSolidDeltaOmega);

                    for (uint32_t i = 0u; i < m; i++) {
                        Model* model = m_sdfColliderModels[i];
                        if (!model) continue;

                        m_modelTransforms.try_emplace(model, ModelTransformState{});
                        ModelTransformState& st = m_modelTransforms[model];
                        m_modelPhysicsBodies.try_emplace(model, ModelPhysicsBody{});
                        ModelPhysicsBody& body = m_modelPhysicsBodies[model];

                        applyModelMassDefaults(model, body);

                        if (!body.enabled) {
                            body.enabled = true;
                            body.velocity = glm::vec3(0.0f);
                            body.angularVelocity = glm::vec3(0.0f);
                            body.initialized = false;
                        }

                        if (!body.kinematic) {
                            const float mass = std::max(1e-4f, body.mass);
                            const float invMass = 1.0f / mass;

                            // Low-pass the raw per-frame coupling dv so the
                            // stiff position-solver <-> rigid-body feedback
                            // loop stops flipping sign every frame (the
                            // classic "floating solid jitters" symptom).
                            const glm::vec3 linTarget = clampMag(lin[i] * invMass, maxSolidDv);
                            const float couplingAlpha = 0.25f;
                            body.couplingLinSmoothed = glm::mix(body.couplingLinSmoothed, linTarget, couplingAlpha);
                            body.velocity += body.couplingLinSmoothed;

                            if (couplingDt > 0.0f && couplingLinDamp > 0.0f) {
                                const float keep = std::clamp(1.0f - couplingLinDamp * couplingDt, 0.0f, 1.0f);
                                body.velocity *= keep;
                            }

                            // Buoyancy-gravity deadband: when the smoothed
                            // upward coupling dv is within 25% of the dv
                            // that gravity will add next frame, the body
                            // is at floating equilibrium -- bleed tiny
                            // vertical oscillations aggressively.
                            const float gravityDvY = 9.81f * couplingDt;
                            if (body.couplingLinSmoothed.y > 0.0f && gravityDvY > 1e-5f) {
                                const float diff = std::abs(body.couplingLinSmoothed.y - gravityDvY);
                                if (diff < 0.25f * gravityDvY) {
                                    body.velocity.y *= 0.3f;
                                }
                            }

                            if (!body.initialized) {
                                const BoundingBox& bb = model->getBoundingBox();
                                body.comLocal = bb.getCenter();
                                body.localHalfExtents = 0.5f * glm::abs(bb.getExtent() * st.scale);
                            }

                            const glm::vec3 he = glm::max(body.localHalfExtents, glm::vec3(1e-4f));
                            const float x = 2.0f * he.x;
                            const float y = 2.0f * he.y;
                            const float z = 2.0f * he.z;

                            const glm::vec3 inertiaDiag = (mass / 12.0f) * glm::vec3(y * y + z * z, x * x + z * z, x * x + y * y);
                            const glm::vec3 invInertiaDiag = glm::vec3(
                                (inertiaDiag.x > 1e-8f) ? (1.0f / inertiaDiag.x) : 0.0f,
                                (inertiaDiag.y > 1e-8f) ? (1.0f / inertiaDiag.y) : 0.0f,
                                (inertiaDiag.z > 1e-8f) ? (1.0f / inertiaDiag.z) : 0.0f);
                            const glm::mat3 invInertiaLocal(
                                invInertiaDiag.x, 0.0f, 0.0f,
                                0.0f, invInertiaDiag.y, 0.0f,
                                0.0f, 0.0f, invInertiaDiag.z);

                            const glm::quat q = glm::quat(glm::radians(st.rotationDeg));
                            const glm::mat3 R = glm::mat3(glm::toMat4(q));
                            const glm::mat3 invInertiaWorld = R * invInertiaLocal * glm::transpose(R);

                            const glm::vec3 dOmega = invInertiaWorld * ang[i];
                            glm::vec3 dOmegaTarget = clampMag(dOmega, maxSolidDw);
                            if (couplingDt > 0.0f && couplingMinRotDeg > 0.0f) {
                                const float dAngleDeg = glm::degrees(glm::length(dOmegaTarget) * couplingDt);
                                if (dAngleDeg < couplingMinRotDeg) {
                                    dOmegaTarget = glm::vec3(0.0f);
                                }
                            }
                            body.couplingAngSmoothed = glm::mix(body.couplingAngSmoothed, dOmegaTarget, couplingAlpha);
                            body.angularVelocity += body.couplingAngSmoothed;

                            if (couplingDt > 0.0f) {
                                if (couplingAngDamp > 0.0f) {
                                    const float keep = std::clamp(1.0f - couplingAngDamp * couplingDt, 0.0f, 1.0f);
                                    body.angularVelocity *= keep;
                                }
                                if (couplingMaxRotDeg > 0.0f) {
                                    const float maxOmega = glm::radians(couplingMaxRotDeg) / std::max(1e-6f, couplingDt);
                                    body.angularVelocity = clampMag(body.angularVelocity, maxOmega);
                                }
                            }

                            // Residual-jitter deadband. The ~0.5 rad/s
                            // residual we see on a floating body is not
                            // a spike -- it is the steady state of a
                            // tiny per-frame coupling dw (~0.05 rad/s)
                            // fighting a 0.92 per-frame angular damp,
                            // which settles at 0.05/0.08 = 0.625 rad/s.
                            // When both the smoothed coupling signal
                            // and the current angular velocity are
                            // below the visibility threshold, snap to
                            // zero to break the feedback.
                            if (glm::length(body.couplingAngSmoothed) < 0.05f &&
                                glm::length(body.angularVelocity) < 0.6f) {
                                body.angularVelocity = glm::vec3(0.0f);
                                body.couplingAngSmoothed = glm::vec3(0.0f);
                            }
                            // Same treatment for horizontal linear
                            // motion. Vertical is left alone because it
                            // carries the buoyancy signal and must not
                            // be rounded away during the fluid-support
                            // equilibrium bookkeeping.
                            const float hSmoothed2 = body.couplingLinSmoothed.x * body.couplingLinSmoothed.x +
                                                     body.couplingLinSmoothed.z * body.couplingLinSmoothed.z;
                            const float hVel2 = body.velocity.x * body.velocity.x +
                                                body.velocity.z * body.velocity.z;
                            if (hSmoothed2 < 1e-4f && hVel2 < 2.5e-3f) {
                                body.velocity.x = 0.0f;
                                body.velocity.z = 0.0f;
                                body.couplingLinSmoothed.x = 0.0f;
                                body.couplingLinSmoothed.z = 0.0f;
                            }
                        }
                    }
                }
            }

            if (fp.pbfTriangleTwoWayCoupling && couplingEligible) {
                const float couplingDt = std::clamp(m_deltaTime, 0.0f, 1.0f / 30.0f);
                const float couplingLinDamp = std::max(0.0f, fp.pbfSdfCouplingSolidLinearDamping);
                const float couplingAngDamp = std::max(0.0f, fp.pbfSdfCouplingSolidAngularDamping);
                float couplingMinRotDeg = fp.pbfSdfCouplingMinSolidRotationDegPerFrame;
                if (!std::isfinite(couplingMinRotDeg) || couplingMinRotDeg < 0.0f) {
                    couplingMinRotDeg = 0.0f;
                }
                float couplingMaxRotDeg = fp.pbfSdfCouplingMaxSolidRotationDegPerFrame;
                if (!std::isfinite(couplingMaxRotDeg) || couplingMaxRotDeg < 0.0f) {
                    couplingMaxRotDeg = 90.0f;
                }
                couplingMaxRotDeg = std::clamp(couplingMaxRotDeg, 0.0f, 90.0f);
                couplingMinRotDeg = std::clamp(couplingMinRotDeg, 0.0f, 90.0f);
                if (couplingMaxRotDeg > 0.0f) {
                    couplingMinRotDeg = std::min(couplingMinRotDeg, couplingMaxRotDeg);
                }

                std::vector<glm::vec3> lin;
                std::vector<glm::vec3> ang;
                const uint32_t n = fluid.consumeTriangleCouplingImpulses(lin, ang);
                const uint32_t m = static_cast<uint32_t>(std::min<size_t>(n, m_triangleColliderModels.size()));
                if (m > 0u && lin.size() >= m && ang.size() >= m) {
                    auto clampMag = [](const glm::vec3& v, float maxMag) -> glm::vec3 {
                        if (maxMag <= 0.0f) return glm::vec3(0.0f);
                        const float l2 = glm::dot(v, v);
                        if (l2 <= maxMag * maxMag) return v;
                        const float l = std::sqrt(std::max(0.0f, l2));
                        if (l <= 1e-8f) return glm::vec3(0.0f);
                        return v * (maxMag / l);
                    };

                    const float maxSolidDv = std::max(0.0f, fp.pbfSdfCouplingMaxSolidDeltaV);
                    const float maxSolidDw = std::max(0.0f, fp.pbfSdfCouplingMaxSolidDeltaOmega);

                    for (uint32_t i = 0u; i < m; i++) {
                        Model* model = m_triangleColliderModels[i];
                        if (!model) continue;

                        m_modelTransforms.try_emplace(model, ModelTransformState{});
                        ModelTransformState& st = m_modelTransforms[model];
                        m_modelPhysicsBodies.try_emplace(model, ModelPhysicsBody{});
                        ModelPhysicsBody& body = m_modelPhysicsBodies[model];

                        applyModelMassDefaults(model, body);

                        if (!body.enabled) {
                            body.enabled = true;
                            body.velocity = glm::vec3(0.0f);
                            body.angularVelocity = glm::vec3(0.0f);
                            body.initialized = false;
                        }

                        if (!body.kinematic) {
                            const float mass = std::max(1e-4f, body.mass);
                            const float invMass = 1.0f / mass;

                            // Same EMA + buoyancy-gravity deadband as the
                            // SDF coupling path above. Keeps the triangle
                            // feedback loop from driving visible jitter.
                            const glm::vec3 linTarget = clampMag(lin[i] * invMass, maxSolidDv);
                            const float couplingAlpha = 0.25f;
                            body.couplingLinSmoothed = glm::mix(body.couplingLinSmoothed, linTarget, couplingAlpha);
                            body.velocity += body.couplingLinSmoothed;

                            if (couplingDt > 0.0f && couplingLinDamp > 0.0f) {
                                const float keep = std::clamp(1.0f - couplingLinDamp * couplingDt, 0.0f, 1.0f);
                                body.velocity *= keep;
                            }

                            const float gravityDvY = 9.81f * couplingDt;
                            if (body.couplingLinSmoothed.y > 0.0f && gravityDvY > 1e-5f) {
                                const float diff = std::abs(body.couplingLinSmoothed.y - gravityDvY);
                                if (diff < 0.25f * gravityDvY) {
                                    body.velocity.y *= 0.3f;
                                }
                            }

                            if (!body.initialized) {
                                const BoundingBox& bb = model->getBoundingBox();
                                body.comLocal = bb.getCenter();
                                body.localHalfExtents = 0.5f * glm::abs(bb.getExtent() * st.scale);
                            }

                            const glm::vec3 he = glm::max(body.localHalfExtents, glm::vec3(1e-4f));
                            const float x = 2.0f * he.x;
                            const float y = 2.0f * he.y;
                            const float z = 2.0f * he.z;

                            const glm::vec3 inertiaDiag = (mass / 12.0f) * glm::vec3(y * y + z * z, x * x + z * z, x * x + y * y);
                            const glm::vec3 invInertiaDiag = glm::vec3(
                                (inertiaDiag.x > 1e-8f) ? (1.0f / inertiaDiag.x) : 0.0f,
                                (inertiaDiag.y > 1e-8f) ? (1.0f / inertiaDiag.y) : 0.0f,
                                (inertiaDiag.z > 1e-8f) ? (1.0f / inertiaDiag.z) : 0.0f);
                            const glm::mat3 invInertiaLocal(
                                invInertiaDiag.x, 0.0f, 0.0f,
                                0.0f, invInertiaDiag.y, 0.0f,
                                0.0f, 0.0f, invInertiaDiag.z);

                            const glm::quat q = glm::quat(glm::radians(st.rotationDeg));
                            const glm::mat3 R = glm::mat3(glm::toMat4(q));
                            const glm::mat3 invInertiaWorld = R * invInertiaLocal * glm::transpose(R);

                            const glm::vec3 dOmega = invInertiaWorld * ang[i];
                            glm::vec3 dOmegaTarget = clampMag(dOmega, maxSolidDw);
                            if (couplingDt > 0.0f && couplingMinRotDeg > 0.0f) {
                                const float dAngleDeg = glm::degrees(glm::length(dOmegaTarget) * couplingDt);
                                if (dAngleDeg < couplingMinRotDeg) {
                                    dOmegaTarget = glm::vec3(0.0f);
                                }
                            }
                            body.couplingAngSmoothed = glm::mix(body.couplingAngSmoothed, dOmegaTarget, couplingAlpha);
                            body.angularVelocity += body.couplingAngSmoothed;

                            if (couplingDt > 0.0f) {
                                if (couplingAngDamp > 0.0f) {
                                    const float keep = std::clamp(1.0f - couplingAngDamp * couplingDt, 0.0f, 1.0f);
                                    body.angularVelocity *= keep;
                                }
                                if (couplingMaxRotDeg > 0.0f) {
                                    const float maxOmega = glm::radians(couplingMaxRotDeg) / std::max(1e-6f, couplingDt);
                                    body.angularVelocity = clampMag(body.angularVelocity, maxOmega);
                                }
                            }

                            // Residual-jitter deadband (see SDF block
                            // above for the derivation of thresholds).
                            if (glm::length(body.couplingAngSmoothed) < 0.05f &&
                                glm::length(body.angularVelocity) < 0.6f) {
                                body.angularVelocity = glm::vec3(0.0f);
                                body.couplingAngSmoothed = glm::vec3(0.0f);
                            }
                            const float hSmoothed2 = body.couplingLinSmoothed.x * body.couplingLinSmoothed.x +
                                                     body.couplingLinSmoothed.z * body.couplingLinSmoothed.z;
                            const float hVel2 = body.velocity.x * body.velocity.x +
                                                body.velocity.z * body.velocity.z;
                            if (hSmoothed2 < 1e-4f && hVel2 < 2.5e-3f) {
                                body.velocity.x = 0.0f;
                                body.velocity.z = 0.0f;
                                body.couplingLinSmoothed.x = 0.0f;
                                body.couplingLinSmoothed.z = 0.0f;
                            }
                        }
                    }
                }
            }
        }
    }

    if (m_sdfGpuJob.active && m_sdfBuildRunningGeneration.has_value() && m_context) {
        try {
            VkDevice device = m_context->getDevice();
            auto& job = m_sdfGpuJob;

            auto resetPerModelResources = [&]() {
                job.submitted = false;
                job.stage = SdfGpuJob::Stage::Dispatch;
                job.baseVoxel = 0;
                job.chunkCount = 0;
                job.didClearCounts = false;
                job.paramsUbo.reset();
                job.triBuffer.reset();
                job.countsBuffer.reset();
                job.countsReadback.reset();
            };

            auto resetAllResources = [&]() {
                resetPerModelResources();
                if (job.commandBuffer != VK_NULL_HANDLE) {
                    vkFreeCommandBuffers(device, m_context->getCommandPool(), 1, &job.commandBuffer);
                    job.commandBuffer = VK_NULL_HANDLE;
                }
                if (job.fence != VK_NULL_HANDLE) {
                    vkDestroyFence(device, job.fence, nullptr);
                    job.fence = VK_NULL_HANDLE;
                }
                if (job.pipelineLayout != VK_NULL_HANDLE) {
                    vkDestroyPipelineLayout(device, job.pipelineLayout, nullptr);
                    job.pipelineLayout = VK_NULL_HANDLE;
                }
                job.pipeline.reset();
                job.descriptorPool.reset();
                job.setLayout.reset();
                job.descriptorSet = VK_NULL_HANDLE;
                job.paramsUbo.reset();
                job.triBuffer.reset();
                job.countsBuffer.reset();
                job.countsReadback.reset();
            };

            if (job.submitted && job.fence != VK_NULL_HANDLE) {
                VkResult st = vkGetFenceStatus(device, job.fence);
                if (st == VK_SUCCESS) {
                    vkResetFences(device, 1, &job.fence);
                    job.submitted = false;

                    if (job.stage == SdfGpuJob::Stage::Dispatch) {
                        job.baseVoxel += static_cast<uint64_t>(job.chunkCount);
                        m_sdfGpuProgressDone += static_cast<uint64_t>(job.chunkCount);
                        if (job.baseVoxel >= job.voxelCount) {
                            job.stage = SdfGpuJob::Stage::Copy;
                        }
                    } else {
                        if (!job.countsReadback || !job.countsReadback->getMappedMemory()) {
                            throw std::runtime_error("SDF GPU copy stage: missing readback buffer");
                        }

                        job.countsReadback->invalidate();
                        const float* src = reinterpret_cast<const float*>(job.countsReadback->getMappedMemory());
                        std::vector<float> values;
                        values.assign(src, src + static_cast<size_t>(job.voxelCount));

                        float minV = std::numeric_limits<float>::max();
                        float maxV = std::numeric_limits<float>::lowest();
                        for (float v : values) {
                            minV = std::min(minV, v);
                            maxV = std::max(maxV, v);
                        }

                        const auto& in = job.inputs[job.currentInput];

                        SdfVolume vol;
                        vol.meshBoundsMin = job.meshBmin;
                        vol.meshBoundsMax = job.meshBmax;
                        vol.gridBoundsMin = job.gridMin;
                        vol.gridBoundsMax = job.gridMax;
                        vol.resolution = job.res;
                        vol.cellSize = job.cellSize;
                        vol.paddingVoxels = job.pad;
                        vol.signedDistance = in.params.signedDistance;
                        vol.revision = job.generation;
                        vol.values = std::move(values);
                        vol.minValue = (minV == std::numeric_limits<float>::max()) ? 0.0f : minV;
                        vol.maxValue = (maxV == std::numeric_limits<float>::lowest()) ? 0.0f : maxV;

                        SdfBuildOutput out;
                        out.model = in.model;
                        out.modelName = in.modelName;
                        out.volume = std::move(vol);
                        job.outputs.push_back(std::move(out));

                        job.currentInput++;
                        resetPerModelResources();
                    }
                }
            }

            if (!job.submitted) {
                if (job.currentInput >= job.inputs.size()) {
                    if (!job.error.empty()) {
                        m_sdfError = job.error;
                        m_sdfStatus = "SDF build failed.";
                    } else {
                        applyOutputs(job.outputs);
                    }

                    m_sdfGpuStatus.clear();
                    m_sdfGpuProgressDone = 0;
                    m_sdfGpuProgressTotal = 0;
                    job.active = false;
                    m_sdfBuildRunningGeneration.reset();
                    resetAllResources();
                } else {
                    const auto& in = job.inputs[job.currentInput];
                    job.params = in.params;

                    const SdfGenerationParams& params = in.params;
                    bool skippedCurrentInput = false;
                    const glm::ivec3 coreRes(
                        std::max(1, params.resolution.x),
                        std::max(1, params.resolution.y),
                        std::max(1, params.resolution.z)
                    );
                    const int pad = std::max(0, params.paddingVoxels);
                    const glm::ivec3 res = coreRes + glm::ivec3(pad * 2);

                    if (!job.pipeline) {
                        job.setLayout = DescriptorSetLayout::Builder(*m_context)
                            .addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
                            .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
                            .addBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)
                            .build();

                        job.descriptorPool = DescriptorPool::Builder(*m_context)
                            .setMaxSets(1)
                            .addPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1)
                            .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2)
                            .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
                            .build();

                        VkPipelineLayoutCreateInfo layoutInfo{};
                        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                        VkDescriptorSetLayout setLayouts[] = { job.setLayout->getDescriptorSetLayout() };
                        layoutInfo.setLayoutCount = 1;
                        layoutInfo.pSetLayouts = setLayouts;
                        VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &job.pipelineLayout));

                        job.pipeline = std::make_unique<ComputePipeline>(*m_context, "shaders/sdf/voxel_raycast.comp.spv", job.pipelineLayout);
                    }

                    if (job.commandBuffer == VK_NULL_HANDLE) {
                        VkCommandBufferAllocateInfo allocInfo{};
                        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                        allocInfo.commandPool = m_context->getCommandPool();
                        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                        allocInfo.commandBufferCount = 1;
                        VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &job.commandBuffer));
                    }
                    if (job.fence == VK_NULL_HANDLE) {
                        VkFenceCreateInfo info{};
                        info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                        VK_CHECK(vkCreateFence(device, &info, nullptr, &job.fence));
                    }

                    if (!job.triBuffer) {
                        if (in.tris.empty()) {
                            job.error = "SDF GPU build failed: model has no triangles";
                        } else {
                            job.meshBmin = glm::vec3(std::numeric_limits<float>::max());
                            job.meshBmax = glm::vec3(std::numeric_limits<float>::lowest());
                            for (const auto& t : in.tris) {
                                job.meshBmin = glm::min(job.meshBmin, t.a);
                                job.meshBmin = glm::min(job.meshBmin, t.b);
                                job.meshBmin = glm::min(job.meshBmin, t.c);
                                job.meshBmax = glm::max(job.meshBmax, t.a);
                                job.meshBmax = glm::max(job.meshBmax, t.b);
                                job.meshBmax = glm::max(job.meshBmax, t.c);
                            }

                            glm::vec3 coreBmin = job.meshBmin;
                            glm::vec3 coreBmax = job.meshBmax;
                            if (params.clipBoundsEnabled) {
                                const glm::vec3 clipMin = glm::min(params.clipBoundsMin, params.clipBoundsMax);
                                const glm::vec3 clipMax = glm::max(params.clipBoundsMin, params.clipBoundsMax);
                                coreBmin = glm::max(coreBmin, clipMin);
                                coreBmax = glm::min(coreBmax, clipMax);
                            }

                            if (coreBmin.x >= coreBmax.x || coreBmin.y >= coreBmax.y || coreBmin.z >= coreBmax.z) {
                                SdfVolume vol;
                                vol.meshBoundsMin = job.meshBmin;
                                vol.meshBoundsMax = job.meshBmax;
                                vol.gridBoundsMin = coreBmin;
                                vol.gridBoundsMax = coreBmax;
                                vol.resolution = glm::ivec3(0);
                                vol.cellSize = glm::vec3(0.0f);
                                vol.paddingVoxels = pad;

                                SdfBuildOutput out;
                                out.model = in.model;
                                out.modelName = in.modelName;
                                out.volume = std::move(vol);
                                job.outputs.push_back(std::move(out));

                                m_sdfGpuProgressDone += static_cast<uint64_t>(res.x) * static_cast<uint64_t>(res.y) * static_cast<uint64_t>(res.z);
                                job.currentInput++;
                                resetPerModelResources();
                                skippedCurrentInput = true;
                            }

                            if (!skippedCurrentInput) {
                                glm::vec3 extent = coreBmax - coreBmin;
                                extent = glm::max(extent, glm::vec3(1e-6f));
                                job.cellSize = extent / glm::vec3(coreRes);
                                job.gridMin = coreBmin - (glm::vec3(static_cast<float>(pad)) * job.cellSize);
                                job.gridMax = job.gridMin + (glm::vec3(res) * job.cellSize);
                                job.res = res;
                                job.pad = pad;
                                job.voxelCount = static_cast<uint64_t>(res.x) * static_cast<uint64_t>(res.y) * static_cast<uint64_t>(res.z);

                                std::vector<SdfGpuTri> triGpu;
                                triGpu.resize(in.tris.size());
                                for (size_t i = 0; i < in.tris.size(); ++i) {
                                    triGpu[i].a = glm::vec4(in.tris[i].a, 1.0f);
                                    triGpu[i].b = glm::vec4(in.tris[i].b, 1.0f);
                                    triGpu[i].c = glm::vec4(in.tris[i].c, 1.0f);
                                }

                                const VkDeviceSize triBytes = static_cast<VkDeviceSize>(triGpu.size()) * static_cast<VkDeviceSize>(sizeof(SdfGpuTri));
                                job.triBuffer = Buffer::createStorageBuffer(*m_context, triBytes, triGpu.data());

                                const VkDeviceSize countBytes = static_cast<VkDeviceSize>(job.voxelCount) * static_cast<VkDeviceSize>(sizeof(float));
                                job.countsBuffer = std::make_unique<Buffer>(
                                    *m_context,
                                    countBytes,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                );

                                job.countsReadback = std::make_unique<Buffer>(
                                    *m_context,
                                    countBytes,
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                );
                                job.countsReadback->map();

                                job.paramsUbo = Buffer::createUniformBuffer(*m_context, sizeof(SdfGpuParams));
                                job.paramsUbo->map();

                                VkDescriptorBufferInfo uboInfo{job.paramsUbo->getBuffer(), 0, sizeof(SdfGpuParams)};
                                VkDescriptorBufferInfo triInfo{job.triBuffer->getBuffer(), 0, triBytes};
                                VkDescriptorBufferInfo cntInfo{job.countsBuffer->getBuffer(), 0, countBytes};

                                if (job.descriptorSet == VK_NULL_HANDLE) {
                                    DescriptorWriter(*job.setLayout, *job.descriptorPool)
                                        .writeBuffer(0, &uboInfo)
                                        .writeBuffer(1, &triInfo)
                                        .writeBuffer(2, &cntInfo)
                                        .build(job.descriptorSet);
                                } else {
                                    DescriptorWriter(*job.setLayout, *job.descriptorPool)
                                        .writeBuffer(0, &uboInfo)
                                        .writeBuffer(1, &triInfo)
                                        .writeBuffer(2, &cntInfo)
                                        .overwrite(job.descriptorSet);
                                }
                            }
                        }
                    }

                    if (skippedCurrentInput) {
                        // We advanced to the next input; don't submit anything this frame.
                    } else if (!job.error.empty()) {
                        m_sdfError = job.error;
                        m_sdfStatus = "SDF build failed.";
                        m_sdfGpuStatus.clear();
                        m_sdfGpuProgressDone = 0;
                        m_sdfGpuProgressTotal = 0;
                        job.active = false;
                        m_sdfBuildRunningGeneration.reset();
                        resetAllResources();
                    } else {
                        const uint32_t triCount = static_cast<uint32_t>(in.tris.size());
                        const uint64_t remaining = (job.baseVoxel < job.voxelCount) ? (job.voxelCount - job.baseVoxel) : 0ull;
                        const uint32_t maxChunk = 8192u;
                        job.chunkCount = (job.stage == SdfGpuJob::Stage::Dispatch)
                            ? std::min<uint32_t>(maxChunk, static_cast<uint32_t>(std::min<uint64_t>(remaining, static_cast<uint64_t>(maxChunk))))
                            : 0u;

                        VkCommandBuffer cb = job.commandBuffer;
                        vkResetCommandBuffer(cb, 0);

                        VkCommandBufferBeginInfo beginInfo{};
                        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                        VK_CHECK(vkBeginCommandBuffer(cb, &beginInfo));

                        if (job.stage == SdfGpuJob::Stage::Dispatch) {
                            if (!job.didClearCounts) {
                                vkCmdFillBuffer(cb, job.countsBuffer->getBuffer(), 0, VK_WHOLE_SIZE, 0u);

                                VkBufferMemoryBarrier barrier{};
                                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                barrier.buffer = job.countsBuffer->getBuffer();
                                barrier.offset = 0;
                                barrier.size = VK_WHOLE_SIZE;
                                vkCmdPipelineBarrier(cb,
                                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                     0,
                                                     0,
                                                     nullptr,
                                                     1,
                                                     &barrier,
                                                     0,
                                                     nullptr);
                                job.didClearCounts = true;
                            }

                            SdfGpuParams p{};
                            p.gridMin = glm::vec4(job.gridMin, 1.0f);
                            p.cellSize = glm::vec4(job.cellSize, 1.0f);
                            p.resolution = glm::uvec4(
                                static_cast<uint32_t>(job.res.x),
                                static_cast<uint32_t>(job.res.y),
                                static_cast<uint32_t>(job.res.z),
                                0u
                            );
                            p.misc = glm::uvec4(
                                triCount,
                                static_cast<uint32_t>(job.baseVoxel),
                                job.chunkCount,
                                params.signedDistance ? 1u : 0u
                            );

                            job.paramsUbo->copyTo(&p, sizeof(p));

                            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, job.pipeline->getPipeline());
                            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, job.pipelineLayout, 0, 1, &job.descriptorSet, 0, nullptr);

                            const uint32_t groupX = (job.chunkCount + 255u) / 256u;
                            vkCmdDispatch(cb, groupX, 1, 1);

                            m_sdfGpuStatus = "SDF GPU: Dispatch";
                        } else {
                            VkBufferMemoryBarrier barrier{};
                            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            barrier.buffer = job.countsBuffer->getBuffer();
                            barrier.offset = 0;
                            barrier.size = VK_WHOLE_SIZE;
                            vkCmdPipelineBarrier(cb,
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 0,
                                                 0,
                                                 nullptr,
                                                 1,
                                                 &barrier,
                                                 0,
                                                 nullptr);

                            VkBufferCopy region{};
                            region.srcOffset = 0;
                            region.dstOffset = 0;
                            region.size = static_cast<VkDeviceSize>(job.voxelCount) * static_cast<VkDeviceSize>(sizeof(float));
                            vkCmdCopyBuffer(cb, job.countsBuffer->getBuffer(), job.countsReadback->getBuffer(), 1, &region);

                            m_sdfGpuStatus = "SDF GPU: Readback";
                        }

                        VK_CHECK(vkEndCommandBuffer(cb));

                        VkSubmitInfo submit{};
                        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        submit.commandBufferCount = 1;
                        submit.pCommandBuffers = &cb;

                        VkQueue submitQueue = m_context->getGraphicsQueue();
                        const auto qfi = m_context->getQueueFamilyIndices();
                        if (qfi.computeFamily.has_value() && qfi.graphicsFamily.has_value() && qfi.computeFamily.value() == qfi.graphicsFamily.value()) {
                            submitQueue = m_context->getComputeQueue();
                        }

                        m_context->submitQueue(submitQueue, submit, job.fence);
                        job.submitted = true;
                    }
                }
            }
        } catch (const std::exception& e) {
            m_sdfError = e.what();
            m_sdfStatus = "SDF build failed.";
            m_sdfGpuStatus.clear();
            m_sdfGpuProgressDone = 0;
            m_sdfGpuProgressTotal = 0;
            m_sdfGpuJob.active = false;
            m_sdfBuildRunningGeneration.reset();

            VkDevice device = m_context->getDevice();
            if (m_sdfGpuJob.commandBuffer != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(device, m_context->getCommandPool(), 1, &m_sdfGpuJob.commandBuffer);
                m_sdfGpuJob.commandBuffer = VK_NULL_HANDLE;
            }
            if (m_sdfGpuJob.fence != VK_NULL_HANDLE) {
                vkDestroyFence(device, m_sdfGpuJob.fence, nullptr);
                m_sdfGpuJob.fence = VK_NULL_HANDLE;
            }
            if (m_sdfGpuJob.pipelineLayout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, m_sdfGpuJob.pipelineLayout, nullptr);
                m_sdfGpuJob.pipelineLayout = VK_NULL_HANDLE;
            }
            m_sdfGpuJob.pipeline.reset();
            m_sdfGpuJob.descriptorPool.reset();
            m_sdfGpuJob.setLayout.reset();
            m_sdfGpuJob.descriptorSet = VK_NULL_HANDLE;
            m_sdfGpuJob.paramsUbo.reset();
            m_sdfGpuJob.triBuffer.reset();
            m_sdfGpuJob.countsBuffer.reset();
            m_sdfGpuJob.countsReadback.reset();
        }
    }

    updateImGuiDpiScale();
    updateAutoPerformanceSettings();

    {
        if (m_pendingImGuiThemeApply) {
            applyImGuiTheme();
            m_pendingImGuiThemeApply = false;
        }

        const bool needApplySsfr = m_pendingSsfrResolutionDivisorUpdate || m_pendingSsfrThicknessFilterUpdate;
        const bool needApplyFonts = m_pendingImGuiFontRebuild || m_pendingImGuiDpiApply;
        const bool needWaitIdle = needApplyFonts || (m_screenSpaceFluidRenderer && needApplySsfr);
        if (needWaitIdle) {
            m_context->waitIdle();
        }

        if (m_pendingImGuiDpiApply) {
            applyPendingImGuiDpiScale();
        }

        if (m_pendingImGuiFontRebuild) {
            if (m_imguiFontsUploaded) {
                ImGui_ImplVulkan_DestroyFontsTexture();
            }
            ImGui_ImplVulkan_CreateFontsTexture();
            m_imguiFontsUploaded = true;
            m_pendingImGuiFontRebuild = false;
        }
    }

    if (m_screenSpaceFluidRenderer) {
        if (m_pendingSsfrResolutionDivisorUpdate) {
            m_screenSpaceFluidRenderer->setResolutionDivisor(m_pendingSsfrResolutionDivisor);
            m_pendingSsfrResolutionDivisorUpdate = false;
        }
        if (m_pendingSsfrThicknessFilterUpdate) {
            m_screenSpaceFluidRenderer->setThicknessFilterEnabled(m_pendingSsfrThicknessFilterEnabled);
            m_pendingSsfrThicknessFilterUpdate = false;
        }
    }

    if (m_pendingModelOp.pending) {
        m_context->waitIdle();

        if (m_pendingModelOp.clear) {
            if (m_modalTransformActive) {
                cancelModalTransform();
            }

            m_scene->clearModels();
            clearModelRuntimeCaches(true);
            rebuildRayTracingScene();
        } else {
            const auto& models = m_scene->getModels();
            const int idx = m_pendingModelOp.index;
            if (idx >= 0 && idx < static_cast<int>(models.size())) {
                Model* removed = models[static_cast<size_t>(idx)].get();
                if (removed) {
                    if (m_modalTransformActive && m_modalTransformModel == removed) {
                        cancelModalTransform();
                    }
                    m_modelTransforms.erase(removed);
                    m_modelPhysicsBodies.erase(removed);
                    m_primitiveStates.erase(removed);
                    if (m_pendingPrimitiveRebuild.model == removed) {
                        m_pendingPrimitiveRebuild = PendingPrimitiveRebuild{};
                    }
                    if (m_pendingTextureOverride.model == removed) {
                        m_pendingTextureOverride = PendingTextureOverride{};
                    }
                    if (m_pendingMaterialUpdate.model == removed) {
                        m_pendingMaterialUpdate = PendingMaterialUpdate{};
                    }

                    if (m_selectedModel == removed) {
                        m_selectedModel = nullptr;
                        m_selectedModelIndex = -1;
                    }

                    if (m_pendingVoxelize.model == removed) {
                        m_pendingVoxelize = PendingVoxelize{};
                    }

                    if (m_pendingSdfBuild.model == removed) {
                        m_pendingSdfBuild = PendingSdfBuild{};
                    }

                    m_sdfEntries.erase(
                        std::remove_if(
                            m_sdfEntries.begin(),
                            m_sdfEntries.end(),
                            [&](const SdfEntry& e) { return e.model == removed; }
                        ),
                        m_sdfEntries.end()
                    );
                    m_sdfShadowBuffersDirty = true;

                    m_triangleColliderEntries.erase(
                        std::remove_if(
                            m_triangleColliderEntries.begin(),
                            m_triangleColliderEntries.end(),
                            [&](const TriangleColliderEntry& e) { return e.model == removed; }
                        ),
                        m_triangleColliderEntries.end()
                    );
                    m_sdfColliderModels.erase(
                        std::remove(m_sdfColliderModels.begin(), m_sdfColliderModels.end(), removed),
                        m_sdfColliderModels.end()
                    );
                    m_triangleColliderModels.erase(
                        std::remove(m_triangleColliderModels.begin(), m_triangleColliderModels.end(), removed),
                        m_triangleColliderModels.end()
                    );
                }

                m_scene->removeModel(static_cast<size_t>(idx));
                const auto& newModels = m_scene->getModels();
                if (!newModels.empty()) {
                    if (m_pbrRenderer) {
                        m_pbrRenderer->clearMaterialCache();
                    }
                    rebuildRayTracingScene();
                    m_selectedModelIndex = std::clamp(idx, 0, static_cast<int>(newModels.size()) - 1);
                    m_selectedModel = newModels[static_cast<size_t>(m_selectedModelIndex)].get();
                    m_selectedMaterialIndex = 0;
                    if (m_selectedModel) {
                        m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});
                    }
                } else {
                    clearModelRuntimeCaches(true);
                    rebuildRayTracingScene();
                }
            }
        }

        m_pendingModelOp = PendingModelOp{};
    }

    if (m_pendingMaterialGeometryDelete.pending) {
        m_context->waitIdle();

        Model* target = m_pendingMaterialGeometryDelete.model;
        const int materialIndex = m_pendingMaterialGeometryDelete.materialIndex;
        if (target && materialIndex >= 0) {
            const bool removed = target->removePrimitivesByMaterialIndex(materialIndex);
            if (removed) {
                if (m_pendingVoxelize.model == target) {
                    m_pendingVoxelize = PendingVoxelize{};
                }
                if (m_pendingSdfBuild.model == target) {
                    m_pendingSdfBuild = PendingSdfBuild{};
                }

                m_sdfEntries.erase(
                    std::remove_if(
                        m_sdfEntries.begin(),
                        m_sdfEntries.end(),
                        [&](const SdfEntry& e) { return e.model == target; }
                    ),
                    m_sdfEntries.end()
                );
                m_triangleColliderEntries.erase(
                    std::remove_if(
                        m_triangleColliderEntries.begin(),
                        m_triangleColliderEntries.end(),
                        [&](const TriangleColliderEntry& e) { return e.model == target; }
                    ),
                    m_triangleColliderEntries.end()
                );
                m_sdfColliderModels.erase(
                    std::remove(m_sdfColliderModels.begin(), m_sdfColliderModels.end(), target),
                    m_sdfColliderModels.end()
                );
                m_triangleColliderModels.erase(
                    std::remove(m_triangleColliderModels.begin(), m_triangleColliderModels.end(), target),
                    m_triangleColliderModels.end()
                );
                m_modelPhysicsBodies.erase(target);
                m_sdfShadowBuffersDirty = true;
                rebuildRayTracingScene();
            }
        }

        m_pendingMaterialGeometryDelete = PendingMaterialGeometryDelete{};
    }

    if (m_pendingSurfaceGeometryOp.pending) {
        m_context->waitIdle();

        Model* target = m_pendingSurfaceGeometryOp.model;
        bool changed = false;
        if (target) {
            try {
                if (m_pendingSurfaceGeometryOp.type == SurfaceGeometryOpType::Subdivide) {
                    changed = target->subdivideSurface(m_pendingSurfaceGeometryOp.subdivideIterations);
                    m_surfaceGeometryStatus = changed ? "Catmull-Clark subdivision applied" : "Catmull-Clark subdivision made no changes";
                } else if (m_pendingSurfaceGeometryOp.type == SurfaceGeometryOpType::Merge) {
                    changed = target->mergeSurfaceVertices(m_pendingSurfaceGeometryOp.mergeTolerance);
                    m_surfaceGeometryStatus = changed ? "Spatial vertex welding applied" : "Spatial vertex welding made no changes";
                }
            } catch (const std::exception& e) {
                m_surfaceGeometryStatus = e.what();
            }
        }

        if (target && changed) {
            if (m_pendingVoxelize.model == target) {
                m_pendingVoxelize = PendingVoxelize{};
            }
            if (m_pendingSdfBuild.model == target) {
                m_pendingSdfBuild = PendingSdfBuild{};
            }

            m_sdfEntries.erase(
                std::remove_if(
                    m_sdfEntries.begin(),
                    m_sdfEntries.end(),
                    [&](const SdfEntry& e) { return e.model == target; }
                ),
                m_sdfEntries.end()
            );
            m_triangleColliderEntries.erase(
                std::remove_if(
                    m_triangleColliderEntries.begin(),
                    m_triangleColliderEntries.end(),
                    [&](const TriangleColliderEntry& e) { return e.model == target; }
                ),
                m_triangleColliderEntries.end()
            );
            m_sdfColliderModels.erase(
                std::remove(m_sdfColliderModels.begin(), m_sdfColliderModels.end(), target),
                m_sdfColliderModels.end()
            );
            m_triangleColliderModels.erase(
                std::remove(m_triangleColliderModels.begin(), m_triangleColliderModels.end(), target),
                m_triangleColliderModels.end()
            );
            m_modelPhysicsBodies.erase(target);
            m_sdfShadowBuffersDirty = true;
            m_primitiveStates.erase(target);
            if (m_pbrRenderer) {
                m_pbrRenderer->clearMaterialCache();
            }
            rebuildRayTracingScene();
        }

        m_pendingSurfaceGeometryOp = PendingSurfaceGeometryOp{};
    }

    auto applyVisibleSkyboxCubemap = [&](std::shared_ptr<Image> cubemap) {
        if (m_skyboxRenderer) {
            m_skyboxRenderer->setCubemap(cubemap);
        }
    };

    auto applyVisibleSkyboxPanorama = [&](std::shared_ptr<Image> panorama) {
        if (m_skyboxRenderer) {
            m_skyboxRenderer->setPanorama(panorama);
        }
    };

    auto applyEnvironmentCubemap = [&](std::shared_ptr<Image> cubemap, const std::string& sourceId) {
        if (m_screenSpaceFluidRenderer) {
            m_screenSpaceFluidRenderer->setSkyboxCubemap(cubemap);
        }
        if (m_pbrRenderer) {
            // sourceId keys the per-environment IBL disk cache (irradiance + prefilter).
            m_pbrRenderer->setEnvironmentCubemap(cubemap, sourceId);
        }
        if (m_marchingCubesFluidRenderer) {
            m_marchingCubesFluidRenderer->setEnvironmentCubemap(cubemap);
        }
    };

    if (m_pendingSkyboxLoad.pending) {
        try {
            m_context->waitIdle();
            std::unique_ptr<Image> cubemapUnique;
            std::string iblSourceId;
            if (m_pendingSkyboxLoad.isEquirectangular) {
                std::shared_ptr<Image> panorama = Image::createPanoramaTextureImage(*m_context, m_pendingSkyboxLoad.panoramaPath);
                cubemapUnique = Image::createCubeMapImageFromEquirectangular(*m_context, m_pendingSkyboxLoad.panoramaPath, m_pendingSkyboxLoad.equirectFaceSize, true);
                applyVisibleSkyboxPanorama(panorama);
                if (m_marchingCubesFluidRenderer) {
                    m_marchingCubesFluidRenderer->setPanoramaTexture(panorama);
                }
                // Panorama path + face size uniquely identifies the generated cubemap.
                iblSourceId = "pano:" + m_pendingSkyboxLoad.panoramaPath
                            + "|face=" + std::to_string(m_pendingSkyboxLoad.equirectFaceSize);
            } else {
                std::vector<std::string> faces;
                faces.reserve(6);
                for (size_t i = 0; i < 6; i++) {
                    faces.emplace_back(m_pendingSkyboxLoad.faces[i]);
                }
                cubemapUnique = Image::createCubeMapImage(*m_context, faces, m_pendingSkyboxLoad.rotations);
                if (m_marchingCubesFluidRenderer) {
                    m_marchingCubesFluidRenderer->setPanoramaTexture(nullptr);
                }
                // Face paths + rotations uniquely identify the cubemap.
                iblSourceId = "faces:";
                for (size_t i = 0; i < 6; i++) {
                    iblSourceId += faces[i] + "@" + std::to_string(m_pendingSkyboxLoad.rotations[i]) + "|";
                }
            }
            std::shared_ptr<Image> cubemap = std::move(cubemapUnique);
            if (!m_pendingSkyboxLoad.isEquirectangular) {
                applyVisibleSkyboxCubemap(cubemap);
            }
            applyEnvironmentCubemap(cubemap, iblSourceId);
            m_skyboxError.clear();
        } catch (const std::exception& e) {
            m_skyboxError = e.what();
        }

        m_pendingSkyboxLoad.panoramaPath.clear();
        m_pendingSkyboxLoad.equirectFaceSize = 0u;
        m_pendingSkyboxLoad.isEquirectangular = false;
        m_pendingSkyboxLoad.pending = false;
    }

    if (m_pendingPrimitiveRebuild.pending) {
        if (m_pendingPrimitiveRebuild.model) {
            m_context->waitIdle();
            m_pendingPrimitiveRebuild.model->rebuildPrimitive(m_pendingPrimitiveRebuild.type, m_pendingPrimitiveRebuild.params);
            m_primitiveStates[m_pendingPrimitiveRebuild.model] = PrimitiveState{m_pendingPrimitiveRebuild.type, m_pendingPrimitiveRebuild.params};
            rebuildRayTracingScene();
        }
        m_pendingPrimitiveRebuild.pending = false;
        m_pendingPrimitiveRebuild.model = nullptr;
    }

    if (m_pendingVoxelClear) {
        if (m_context) {
            m_context->waitIdle();
        }
        m_voxelParticleBuffer.reset();
        m_voxelParticleCount = 0;
        m_voxelParticleStride = 0;
        m_pendingVoxelClear = false;
    }

    if (m_pendingVoxelize.pending) {
        m_voxelError.clear();
        m_voxelHasData = false;
        m_voxelResult = VoxelizationResult{};
        m_voxelParticleCount = 0;
        m_voxelParticleStride = 0;

        try {
            if (!m_context) {
                throw std::runtime_error("Voxelize failed: missing Vulkan context");
            }
            if (!m_pendingVoxelize.model) {
                throw std::runtime_error("Voxelize failed: no model selected");
            }

            m_context->waitIdle();
            m_voxelParticleBuffer.reset();

            Model& model = *m_pendingVoxelize.model;
            model.updateTransforms();

            std::vector<VoxelTriangle> tris;
            tris.reserve(1024);
            appendModelTrianglesWorld(model, tris);
            if (tris.empty()) {
                throw std::runtime_error("Voxelize failed: model has no triangles");
            }

            if (m_pendingVoxelize.useCellSize) {
                m_voxelResult = voxelizeSolid(tris, m_pendingVoxelize.voxelCellSize);
            } else {
                m_voxelResult = voxelizeSolid(tris, m_pendingVoxelize.resolution);
            }
            m_voxelHasData = true;

            const size_t count = m_voxelResult.centers.size();
            if (count > 0) {
                std::vector<VoxelParticleGpu> gpu;
                gpu.resize(count);
                for (size_t i = 0; i < count; i++) {
                    gpu[i].pos = glm::vec4(m_voxelResult.centers[i], 1.0f);
                    gpu[i].vel = glm::vec4(0.0f);
                }

                const VkDeviceSize bytes = static_cast<VkDeviceSize>(gpu.size()) * static_cast<VkDeviceSize>(sizeof(VoxelParticleGpu));
                m_voxelParticleBuffer = Buffer::createVertexBuffer(*m_context, bytes, gpu.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                m_voxelParticleCount = static_cast<uint32_t>(gpu.size());
                m_voxelParticleStride = static_cast<uint32_t>(sizeof(VoxelParticleGpu));
            }
        } catch (const std::exception& e) {
            m_voxelError = e.what();
        }

        m_pendingVoxelize.pending = false;
        m_pendingVoxelize.model = nullptr;
    }

    if (m_pendingSdfBuild.pending) {
        m_sdfError.clear();
        m_sdfStatus = "SDF build preparing...";
        try {
            if (!m_context) {
                throw std::runtime_error("SDF build failed: missing Vulkan context");
            }
            if (!m_scene) {
                throw std::runtime_error("SDF build failed: missing scene");
            }
            if (m_sdfBuildRunningGeneration.has_value()) {
                throw std::runtime_error("SDF build already running");
            }

            m_pendingSdfBuild.params.resolution.x = std::max(1, m_pendingSdfBuild.params.resolution.x);
            m_pendingSdfBuild.params.resolution.y = std::max(1, m_pendingSdfBuild.params.resolution.y);
            m_pendingSdfBuild.params.resolution.z = std::max(1, m_pendingSdfBuild.params.resolution.z);
            m_pendingSdfBuild.params.paddingVoxels = std::max(0, m_pendingSdfBuild.params.paddingVoxels);

            bool clipToFluidBounds = false;
            glm::vec3 fluidBoundsMinW{0.0f};
            glm::vec3 fluidBoundsMaxW{0.0f};
            if (m_simulationPipeline) {
                const SimulationSettings& s = m_simulationPipeline->settings();
                if (s.enabled && s.type == SimulationType::Fluid) {
                    const FluidParams& fp = m_simulationPipeline->fluid().getParams();
                    clipToFluidBounds = true;
                    fluidBoundsMinW = fp.boundsMin;
                    fluidBoundsMaxW = fp.boundsMax;
                }
            }

            auto worldAabbToLocalAabb = [](const glm::mat4& worldToLocal, const glm::vec3& bminW, const glm::vec3& bmaxW, glm::vec3& outMinL, glm::vec3& outMaxL) {
                const glm::vec3 mn = glm::min(bminW, bmaxW);
                const glm::vec3 mx = glm::max(bminW, bmaxW);

                outMinL = glm::vec3(std::numeric_limits<float>::max());
                outMaxL = glm::vec3(std::numeric_limits<float>::lowest());

                const glm::vec3 corners[8] = {
                    {mn.x, mn.y, mn.z},
                    {mx.x, mn.y, mn.z},
                    {mn.x, mx.y, mn.z},
                    {mx.x, mx.y, mn.z},
                    {mn.x, mn.y, mx.z},
                    {mx.x, mn.y, mx.z},
                    {mn.x, mx.y, mx.z},
                    {mx.x, mx.y, mx.z},
                };

                for (const glm::vec3& cW : corners) {
                    const glm::vec3 cL = glm::vec3(worldToLocal * glm::vec4(cW, 1.0f));
                    outMinL = glm::min(outMinL, cL);
                    outMaxL = glm::max(outMaxL, cL);
                }
            };

            std::vector<Model*> targets;
            if (m_pendingSdfBuild.allModels) {
                const auto& models = m_scene->getModels();
                targets.reserve(models.size());
                for (const auto& mp : models) {
                    if (mp) targets.push_back(mp.get());
                }
            } else {
                if (!m_pendingSdfBuild.model) {
                    throw std::runtime_error("SDF build failed: no model selected");
                }
                targets.push_back(m_pendingSdfBuild.model);
            }

            if (targets.empty()) {
                throw std::runtime_error("SDF build failed: no models");
            }

            struct JobInput {
                Model* model = nullptr;
                std::string modelName;
                std::vector<VoxelTriangle> tris;
                SdfGenerationParams params;
            };

            std::vector<JobInput> inputs;
            inputs.reserve(targets.size());
            size_t totalTriangles = 0;
            for (Model* model : targets) {
                if (!model) continue;
                model->updateTransforms();

                std::vector<VoxelTriangle> tris;
                tris.reserve(4096);
                appendModelTrianglesModelSpace(*model, tris);
                if (tris.empty()) {
                    throw std::runtime_error("SDF build failed: model has no triangles");
                }
                totalTriangles += tris.size();

                JobInput in;
                in.model = model;
                in.modelName = model->getName();
                in.tris = std::move(tris);
                in.params = m_pendingSdfBuild.params;

                if (clipToFluidBounds) {
                    const glm::mat4 localToWorld = model->getTransform();
                    const glm::mat4 worldToLocal = glm::inverse(localToWorld);
                    glm::vec3 clipMinL;
                    glm::vec3 clipMaxL;
                    worldAabbToLocalAabb(worldToLocal, fluidBoundsMinW, fluidBoundsMaxW, clipMinL, clipMaxL);
                    in.params.clipBoundsEnabled = true;
                    in.params.clipBoundsMin = clipMinL;
                    in.params.clipBoundsMax = clipMaxL;
                }

                inputs.push_back(std::move(in));
            }

            if (inputs.empty()) {
                throw std::runtime_error("SDF build failed: no inputs");
            }

            const uint64_t gen = ++m_sdfBuildGeneration;
            m_sdfBuildRunningGeneration = gen;

            const glm::ivec3 coreRes(
                std::max(1, m_pendingSdfBuild.params.resolution.x),
                std::max(1, m_pendingSdfBuild.params.resolution.y),
                std::max(1, m_pendingSdfBuild.params.resolution.z)
            );
            const int pad = std::max(0, m_pendingSdfBuild.params.paddingVoxels);
            const glm::ivec3 res = coreRes + glm::ivec3(pad * 2);
            const uint64_t perModel =
                static_cast<uint64_t>(res.x) *
                static_cast<uint64_t>(res.y) *
                static_cast<uint64_t>(res.z);

            m_sdfBuildProgressDone.store(0, std::memory_order_relaxed);
            m_sdfBuildProgressTotal = perModel * static_cast<uint64_t>(inputs.size());

            const bool useGpuSdfBuild = (m_sdfBuildBackend == SdfBuildBackend::GPU);
            if (useGpuSdfBuild) {
                m_sdfStatus = "SDF GPU build started: " + std::to_string(inputs.size()) + " model(s), " + std::to_string(totalTriangles) + " triangle(s).";
                m_sdfBuildFuture = std::future<SdfBuildJobResult>();
                m_sdfBuildProgressDone.store(0, std::memory_order_relaxed);
                m_sdfBuildProgressTotal = 0;

                m_sdfGpuJob = SdfGpuJob{};
                m_sdfGpuJob.active = true;
                m_sdfGpuJob.generation = gen;
                m_sdfGpuJob.params = m_pendingSdfBuild.params;
                m_sdfGpuJob.inputs.reserve(inputs.size());
                for (auto& in : inputs) {
                    SdfGpuJob::Input gi;
                    gi.model = in.model;
                    gi.modelName = std::move(in.modelName);
                    gi.tris = std::move(in.tris);
                    gi.params = in.params;
                    m_sdfGpuJob.inputs.push_back(std::move(gi));
                }

                m_sdfGpuProgressDone = 0;
                m_sdfGpuProgressTotal = perModel * static_cast<uint64_t>(m_sdfGpuJob.inputs.size());
                m_sdfGpuStatus = "SDF GPU: Starting";
            } else {
                m_sdfStatus = "SDF CPU build started: " + std::to_string(inputs.size()) + " model(s), " + std::to_string(totalTriangles) + " triangle(s).";
                std::atomic<uint64_t>* progress = &m_sdfBuildProgressDone;
                std::packaged_task<SdfBuildJobResult()> task([gen, perModel, progress, inputs = std::move(inputs)]() mutable {
                    SdfBuildJobResult r;
                    r.generation = gen;
                    try {
                        r.outputs.reserve(inputs.size());
                        for (auto& in : inputs) {
                            SdfVolume vol = generateSdfVolume(in.tris, in.params, progress);
                            if (progress && vol.values.empty()) {
                                progress->fetch_add(perModel, std::memory_order_relaxed);
                            }
                            SdfBuildOutput out;
                            out.model = in.model;
                            out.modelName = std::move(in.modelName);
                            out.volume = std::move(vol);
                            r.outputs.push_back(std::move(out));
                        }
                    } catch (const std::exception& e) {
                        r.error = e.what();
                    }
                    return r;
                });

                m_sdfBuildFuture = task.get_future();
                std::thread(std::move(task)).detach();
            }
        } catch (const std::exception& e) {
            m_sdfError = e.what();
            m_sdfStatus = "SDF build failed.";
        }

        m_pendingSdfBuild = PendingSdfBuild{};
    }

    if (m_pendingVoxelInject) {
        m_pendingVoxelInject = false;
        try {
            if (!m_context || !m_simulationPipeline) {
                throw std::runtime_error("Inject failed: missing context or simulation pipeline");
            }
            const SimulationSettings& s = m_simulationPipeline->settings();
            if (!s.enabled || s.type != SimulationType::Fluid) {
                throw std::runtime_error("Inject failed: fluid simulation not enabled");
            }
            if (!m_voxelHasData || m_voxelResult.centers.empty()) {
                throw std::runtime_error("Inject failed: no voxel data");
            }

            std::vector<glm::vec4> positions;
            positions.resize(m_voxelResult.centers.size());
            for (size_t i = 0; i < m_voxelResult.centers.size(); i++) {
                positions[i] = glm::vec4(m_voxelResult.centers[i], 1.0f);
            }

            FluidSimulation& fluid = m_simulationPipeline->fluid();
            m_lastInjectedVoxelCount = fluid.injectParticles(
                positions.data(),
                static_cast<uint32_t>(positions.size()),
                glm::vec3(0.0f)
            );
        } catch (const std::exception& e) {
            m_voxelError = e.what();
        }
    }

    markCpuProfile(CpuProfileMarker::AfterFrameUpdate);

    vkWaitForFences(m_context->getDevice(), 1, &m_inFlightFences[m_currentFrame], VK_TRUE, UINT64_MAX);
    markCpuProfile(CpuProfileMarker::AfterFenceWait);
    readGpuProfilerFrame(m_currentFrame);
    markCpuProfile(CpuProfileMarker::AfterGpuReadback);

    if (m_simulationPipeline) {
        const SimulationSettings& s = m_simulationPipeline->settings();
        if (s.enabled && s.type == SimulationType::Fluid) {
            FluidSimulation& fluid = m_simulationPipeline->fluid();

            std::vector<SdfColliderInput> colliders;
            colliders.reserve(m_sdfEntries.size());
            m_sdfColliderModels.clear();
            m_sdfColliderModels.reserve(m_sdfEntries.size());
            for (const SdfEntry& e : m_sdfEntries) {
                if (!e.model) continue;
                if (e.volume.values.empty()) continue;

                const glm::mat4 localToWorld = e.model->getTransform();
                const glm::mat4 worldToLocal = glm::inverse(localToWorld);

                SdfColliderInput in;
                in.volume = &e.volume;
                in.worldToLocal = worldToLocal;
                in.localToWorld = localToWorld;
                colliders.push_back(in);
                m_sdfColliderModels.push_back(e.model);
            }

            fluid.setSdfColliders(colliders);

            std::vector<TriangleColliderInput> triColliders;
            triColliders.reserve(m_triangleColliderEntries.size());
            m_triangleColliderModels.clear();
            m_triangleColliderModels.reserve(m_triangleColliderEntries.size());
            for (const TriangleColliderEntry& e : m_triangleColliderEntries) {
                if (!e.model) continue;
                if (e.triangles.empty()) continue;

                const glm::mat4 localToWorld = e.model->getTransform();
                const glm::mat4 worldToLocal = glm::inverse(localToWorld);

                TriangleColliderInput in;
                in.triangles = e.triangles.data();
                in.triangleCount = static_cast<uint32_t>(std::min<size_t>(e.triangles.size(), static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
                in.worldToLocal = worldToLocal;
                in.localToWorld = localToWorld;
                triColliders.push_back(in);
                m_triangleColliderModels.push_back(e.model);
            }
            fluid.setTriangleColliders(triColliders);
        }
    }


    uint32_t imageIndex;
    VkResult result = m_swapChain->acquireNextImage(&imageIndex, m_imageAvailableSemaphores[m_currentFrame]);
    markCpuProfile(CpuProfileMarker::AfterAcquire);

    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        recreateSwapChain();
        return;
    } else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
        throw std::runtime_error("Failed to acquire swap chain image!");
    }

    if (imageIndex < m_imagesInFlight.size() && m_imagesInFlight[imageIndex] != VK_NULL_HANDLE) {
        vkWaitForFences(m_context->getDevice(), 1, &m_imagesInFlight[imageIndex], VK_TRUE, UINT64_MAX);
    }
    markCpuProfile(CpuProfileMarker::AfterImageFenceWait);

    if (m_pendingTextureOverride.pending) {
        m_context->waitIdle();
        if (m_pendingTextureOverride.model && m_pbrRenderer) {
            auto& materials = m_pendingTextureOverride.model->getMaterials();

            auto getTex = [&](int idx) -> std::shared_ptr<Image> {
                if (idx < 0) return nullptr;
                if (idx >= static_cast<int>(m_importedTextures.size())) return nullptr;
                return m_importedTextures[static_cast<size_t>(idx)].image;
            };

            for (size_t i = 0; i < materials.size(); i++) {
                if (m_pendingTextureOverride.baseColorTex >= 0) materials[i].baseColorTexture = getTex(m_pendingTextureOverride.baseColorTex);
                if (m_pendingTextureOverride.normalTex >= 0) materials[i].normalTexture = getTex(m_pendingTextureOverride.normalTex);
                if (m_pendingTextureOverride.metallicRoughnessTex >= 0) materials[i].metallicRoughnessTexture = getTex(m_pendingTextureOverride.metallicRoughnessTex);
                if (m_pendingTextureOverride.occlusionTex >= 0) materials[i].occlusionTexture = getTex(m_pendingTextureOverride.occlusionTex);
                if (m_pendingTextureOverride.emissiveTex >= 0) materials[i].emissiveTexture = getTex(m_pendingTextureOverride.emissiveTex);

            }
            m_pbrRenderer->clearMaterialCache();
        }
        m_pendingTextureOverride.pending = false;
        m_pendingTextureOverride.model = nullptr;
    }

    if (m_pendingMaterialUpdate.pending) {
        m_context->waitIdle();
        if (m_pendingMaterialUpdate.model && m_pbrRenderer) {
            auto& materials = m_pendingMaterialUpdate.model->getMaterials();
            const int mi = m_pendingMaterialUpdate.materialIndex;
            if (mi >= 0 && mi < static_cast<int>(materials.size())) {
                m_pbrRenderer->clearMaterialCache();
                rebuildRayTracingScene();
            }
        }
        m_pendingMaterialUpdate.pending = false;
        m_pendingMaterialUpdate.model = nullptr;
        m_pendingMaterialUpdate.materialIndex = -1;
    }
    markCpuProfile(CpuProfileMarker::AfterPendingResourceUpdates);

    if (!commandBufferResetForThisFrame) {
        vkResetCommandBuffer(m_commandBuffers[m_currentFrame], 0);
    }

    vkResetFences(m_context->getDevice(), 1, &m_inFlightFences[m_currentFrame]);

    if (imageIndex < m_imagesInFlight.size()) {
        m_imagesInFlight[imageIndex] = m_inFlightFences[m_currentFrame];
    }

    recordCommandBuffer(m_commandBuffers[m_currentFrame], imageIndex);
    markCpuProfile(CpuProfileMarker::AfterCommandRecord);

    m_swapChain->submitDrawCommandBuffers(&m_commandBuffers[m_currentFrame],
        m_imageAvailableSemaphores[m_currentFrame], m_renderFinishedSemaphores[imageIndex],
        m_inFlightFences[m_currentFrame]);
    markCpuProfile(CpuProfileMarker::AfterQueueSubmit);
    result = m_swapChain->presentImage(&imageIndex, m_renderFinishedSemaphores[imageIndex]);
    markCpuProfile(CpuProfileMarker::AfterQueuePresent);

    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || m_window->wasResized()) {
        m_window->resetResizedFlag();
        recreateSwapChain();
    } else if (result != VK_SUCCESS) {
        throw std::runtime_error("Failed to present swap chain image!");
    }

    if (m_pendingStartupDefaultSkyboxLoad && m_skyboxUseDefault && !m_pendingSkyboxLoad.pending) {
        if (m_pendingStartupDefaultSkyboxDelayFrames > 0u) {
            m_pendingStartupDefaultSkyboxDelayFrames--;
        }
        if (m_pendingStartupDefaultSkyboxDelayFrames == 0u && !m_pendingStartupDefaultSkyboxQueued) {
            try {
                applyDefaultSkyboxPreset(true);
                m_pendingStartupDefaultSkyboxLoad = false;
                m_pendingStartupDefaultSkyboxDelayFrames = 0u;
                m_pendingStartupDefaultSkyboxQueued = false;
                m_skyboxError.clear();
            } catch (const std::exception& e) {
                m_skyboxError = e.what();
                m_skyboxUseDefault = false;
                cancelPendingStartupDefaultSkyboxWork();
            }
        }
    } else if (!m_skyboxUseDefault) {
        cancelPendingStartupDefaultSkyboxWork();
    }
    markCpuProfile(CpuProfileMarker::AfterStartupWork);

    finishCpuProfile();

    m_currentFrame = (m_currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
}

void Application::recordCommandBuffer(VkCommandBuffer commandBuffer, uint32_t imageIndex) {
    using RecordCpuProfileClock = std::chrono::steady_clock;
    constexpr size_t recordCpuMarkerCount = static_cast<size_t>(RecordCpuProfileMarker::Count);
    std::array<RecordCpuProfileClock::time_point, recordCpuMarkerCount> recordCpuProfileMarks{};
    auto markRecordCpuProfile = [&](RecordCpuProfileMarker marker) {
        recordCpuProfileMarks[static_cast<size_t>(marker)] = RecordCpuProfileClock::now();
    };
    auto finishRecordCpuProfile = [&]() {
        constexpr size_t intervalCount = static_cast<size_t>(RecordCpuProfileMarker::Count) - 1u;
        for (size_t i = 0; i < intervalCount; ++i) {
            m_recordCpuProfileIntervalMs[i] = std::chrono::duration<float, std::milli>(recordCpuProfileMarks[i + 1u] - recordCpuProfileMarks[i]).count();
        }
        m_recordCpuProfileTotalMs = std::chrono::duration<float, std::milli>(
            recordCpuProfileMarks[static_cast<size_t>(RecordCpuProfileMarker::AfterEndCommandBuffer)] - recordCpuProfileMarks[0]
        ).count();
        m_recordCpuProfilerHasValidData = true;
    };
    markRecordCpuProfile(RecordCpuProfileMarker::FrameStart);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    VK_CHECK(vkBeginCommandBuffer(commandBuffer, &beginInfo));
    beginGpuProfilerFrame(commandBuffer);

    if (m_simulationPipeline && m_scene) {
        m_simulationPipeline->record(commandBuffer, m_scene->getModelPointers(), m_deltaTime);
    }
    writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterSimulation);
    markRecordCpuProfile(RecordCpuProfileMarker::AfterSimulation);

    VkBuffer fluidParticleVb = VK_NULL_HANDLE;
    uint32_t fluidParticleCount = 0;
    uint32_t fluidParticleStride = 0;
    uint32_t fluidGhostParticleCount = 0;
    bool showFluidGhostParticles = false;
    float fluidParticlePointScale = 1.0f;
    glm::vec4 fluidParticleColor = m_pointSpriteFluidColor;
    float fluidParticleRadius = 0.0f;
    VkBuffer fluidAnisotropyVb = VK_NULL_HANDLE;
    uint32_t fluidAnisotropyStride = 0;
    VkDeviceSize fluidAnisotropyVbSize = 0;
    FluidParams fluidParams{};
    bool didCompositeFluid = false;

    VkBuffer foamParticleVb = VK_NULL_HANDLE;
    uint32_t foamParticleCount = 0;
    uint32_t foamParticleStride = 0;
    float foamParticlePointScale = 1.0f;
    glm::vec4 foamParticleColor(0.95f, 0.95f, 0.98f, 0.45f);
    float foamParticleRadius = 0.0f;

    // NOTE: vkCmdPipelineBarrier is not allowed inside a render pass subpass unless the render pass
    // has an explicit self-dependency. We insert the compute->graphics barrier here, before BeginRenderPass.
    if (m_fluidRenderMode == FluidRenderMode::SSFR_Clear) {
        m_fluidRenderMode = FluidRenderMode::SSFR;
    }
    const bool enableSSFR = (m_fluidRenderMode == FluidRenderMode::SSFR && m_screenSpaceFluidRenderer != nullptr);
    const bool enableMarchingCubes = (m_fluidRenderMode == FluidRenderMode::MarchingCubesSoftRT &&
                                      m_marchingCubesFluidRenderer != nullptr);
    const bool enablePointSprites = (m_fluidRenderMode == FluidRenderMode::PointSprites && m_fluidParticleRenderer != nullptr);

    const LightsUBO lightsUbo = (m_renderMode == RenderMode::PBR && m_scene) ? m_scene->getLightsUBO() : LightsUBO{};
    updateSdfShadowState(lightsUbo);
    updateSceneShadowState(lightsUbo);

    if (m_renderMode == RenderMode::PBR && m_simulationPipeline && m_scene) {
        const SimulationSettings& s = m_simulationPipeline->settings();
        if (s.enabled && s.type == SimulationType::Fluid) {
            FluidSimulation& fluid = m_simulationPipeline->fluid();
            fluidParticleVb = fluid.getRenderParticleBuffer();
            {
                const uint32_t totalCount = fluid.getRenderParticleCount();
                fluidGhostParticleCount = std::min(fluid.getGhostParticleCount(), totalCount);
                fluidParticleCount = totalCount - fluidGhostParticleCount;
            }
            fluidParticleStride = fluid.getRenderParticleStride();
            const VkDeviceSize vbSize = fluid.getRenderParticleBufferSize();

            foamParticleVb = fluid.getRenderFoamParticleBuffer();
            foamParticleCount = fluid.getRenderFoamParticleCount();
            foamParticleStride = fluid.getRenderFoamParticleStride();
            const VkDeviceSize foamVbSize = fluid.getRenderFoamParticleBufferSize();

            const FluidParams params = fluid.getParams();
            showFluidGhostParticles = params.enableGhostParticles && params.showGhostParticles;
            if (!params.enableFoam) {
                foamParticleVb = VK_NULL_HANDLE;
                foamParticleCount = 0;
                foamParticleStride = 0;
            }

            if (params.enableAnisotropicKernel) {
                fluidAnisotropyVb = fluid.getRenderAnisotropyBuffer();
                fluidAnisotropyStride = fluid.getRenderAnisotropyStride();
                fluidAnisotropyVbSize = fluid.getRenderAnisotropyBufferSize();
            }
            fluidParams = params;
            const float simRadius = std::max(1e-6f, params.particleRadius);
            if (!m_overrideFluidRenderRadius) {
                m_fluidRenderRadius = simRadius;
            }
            const float renderRadius = std::max(1e-6f, enablePointSprites ? simRadius : (m_overrideFluidRenderRadius ? m_fluidRenderRadius : simRadius));
            fluidParticleRadius = renderRadius;
            foamParticleRadius = 0.35f * renderRadius;
            const float diameter = std::max(1e-6f, renderRadius * 2.0f);
            const float tanHalfFovy = std::tan(m_camera.getFovY() * 0.5f);
            const float screenHeight = static_cast<float>(m_swapChain->getExtent().height);
            fluidParticlePointScale = diameter * screenHeight / std::max(1e-6f, tanHalfFovy);

            foamParticlePointScale = 0.35f * fluidParticlePointScale;

            if (enableMarchingCubes && fluidParticleVb != VK_NULL_HANDLE && fluidParticleCount > 0 && fluidParticleStride > 0) {
                FluidMeshBackendContext bctx;
                bctx.commandBuffer = commandBuffer;
                bctx.currentFrame = m_currentFrame;
                bctx.fluidParticleVb = fluidParticleVb;
                bctx.fluidParticleCount = fluidParticleCount;
                bctx.fluidParticleStride = fluidParticleStride;
                bctx.fluidParticleVbSize = vbSize;
                bctx.params = params;
                bctx.simRadius = simRadius;
                bctx.mcGridResolution = m_mcGridResolution;
                bctx.mcIsoValue = m_mcIsoValue;
                bctx.mcAutoIso = m_mcAutoIso;
                bctx.mcAutoIsoFactor = m_mcAutoIsoFactor;
                bctx.mcAutoIsoSmoothing = m_mcAutoIsoSmoothing;
                bctx.mcAutoIsoValue = &m_mcAutoIsoValue;
                bctx.mcLastMaxDensity = &m_mcLastMaxDensity;
                bctx.marchingCubes = m_marchingCubesFluidRenderer.get();

                recordMarchingCubesSoftRtPrepass(bctx);
            }

            if (fluidParticleVb != VK_NULL_HANDLE && fluidParticleCount > 0 && fluidParticleStride > 0) {
                VkBufferMemoryBarrier vbBarrier{};
                vbBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                vbBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                vbBarrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
                vbBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vbBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vbBarrier.buffer = fluidParticleVb;
                vbBarrier.offset = 0;
                vbBarrier.size = (vbSize > 0) ? vbSize : VK_WHOLE_SIZE;

                VkBufferMemoryBarrier aniBarrier{};
                aniBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                aniBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                aniBarrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
                aniBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                aniBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                aniBarrier.buffer = fluidAnisotropyVb;
                aniBarrier.offset = 0;
                aniBarrier.size = (fluidAnisotropyVbSize > 0) ? fluidAnisotropyVbSize : VK_WHOLE_SIZE;

                std::array<VkBufferMemoryBarrier, 2> vbBarriers{vbBarrier, aniBarrier};
                const uint32_t vbBarrierCount = (fluidAnisotropyVb != VK_NULL_HANDLE && fluidAnisotropyStride > 0) ? 2u : 1u;
                const VkBufferMemoryBarrier* vbBarriersPtr = (vbBarrierCount == 2u) ? vbBarriers.data() : &vbBarrier;

                vkCmdPipelineBarrier(commandBuffer,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                     0,
                                     0,
                                     nullptr,
                                     vbBarrierCount,
                                     vbBarriersPtr,
                                     0,
                                     nullptr);

                if (enableSSFR) {
                    m_screenSpaceFluidRenderer->renderOffscreenAndFilter(
                        commandBuffer,
                        m_camera,
                        m_currentFrame,
                        fluidParticleVb,
                        fluidParticleCount,
                        fluidParticleStride,
                        fluidParticlePointScale,
                        renderRadius,
                        fluidAnisotropyVb,
                        fluidAnisotropyStride,
                        &lightsUbo
                    );

                    didCompositeFluid = true;
                }
            }

            if (foamParticleVb != VK_NULL_HANDLE && foamParticleCount > 0 && foamParticleStride > 0) {
                VkBufferMemoryBarrier vbBarrier{};
                vbBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                vbBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                vbBarrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
                vbBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vbBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vbBarrier.buffer = foamParticleVb;
                vbBarrier.offset = 0;
                vbBarrier.size = (foamVbSize > 0) ? foamVbSize : VK_WHOLE_SIZE;

                vkCmdPipelineBarrier(commandBuffer,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                     0,
                                     0,
                                     nullptr,
                                     1,
                                     &vbBarrier,
                                     0,
                                     nullptr);
            }
        }
    }

    writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterFluidPrepass);
    markRecordCpuProfile(RecordCpuProfileMarker::AfterFluidPrepass);

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(m_swapChain->getExtent().width);
    viewport.height = static_cast<float>(m_swapChain->getExtent().height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;

    VkRect2D scissor{};
    scissor.offset = {0, 0};
    scissor.extent = m_swapChain->getExtent();

    const bool hasSceneModels = m_scene && !m_scene->getModels().empty();
    const bool hasRenderableFluidParticles =
        fluidParticleVb != VK_NULL_HANDLE &&
        fluidParticleCount > 0 &&
        fluidParticleStride > 0;
    const bool hasRenderableFoamParticles =
        foamParticleVb != VK_NULL_HANDLE &&
        foamParticleCount > 0 &&
        foamParticleStride > 0;
    const bool hasVoxelDebugDraw =
        m_showVoxelParticles &&
        m_voxelParticleBuffer &&
        m_voxelParticleCount > 0 &&
        m_voxelParticleStride > 0 &&
        m_voxelHasData;
    const bool hasSdfBoundsDebugDraw =
        m_showSdfBounds &&
        !m_sdfBuildRunningGeneration.has_value() &&
        !m_sdfEntries.empty();
    const bool ssfrDebugActive =
        m_screenSpaceFluidRenderer &&
        (m_screenSpaceFluidRenderer->getSsfrDebugView() != 0u);
    const bool hasFluidCompositeWork =
        (enableSSFR && hasRenderableFluidParticles) ||
        (enableMarchingCubes && hasRenderableFluidParticles) ||
        (enablePointSprites && hasRenderableFluidParticles) ||
        (showFluidGhostParticles && fluidParticleVb != VK_NULL_HANDLE && fluidGhostParticleCount > 0 && fluidParticleStride > 0) ||
        hasRenderableFoamParticles ||
        ssfrDebugActive;
    const bool emptySceneFastPresent =
        !hasSceneModels &&
        !hasFluidCompositeWork &&
        !hasVoxelDebugDraw &&
        !hasSdfBoundsDebugDraw;

    const bool shadowMapModeEnabled =
        (m_sceneShadowMode == SceneShadowMode::Pcf || m_sceneShadowMode == SceneShadowMode::Pcss);
    const bool causticsEnabled =
        m_screenSpaceFluidRenderer &&
        m_screenSpaceFluidRenderer->isCausticsEnabled();
    const bool canRenderSceneShadowMap =
        shadowMapModeEnabled &&
        m_shadowMapFramebuffer != VK_NULL_HANDLE &&
        (hasSceneModels || hasRenderableFluidParticles);
    const bool canRenderCausticsLightDepth =
        causticsEnabled &&
        m_hasCausticsLightCamera &&
        m_causticsSceneDepthFramebuffer != VK_NULL_HANDLE &&
        (hasSceneModels || hasRenderableFluidParticles);

    if ((canRenderSceneShadowMap || canRenderCausticsLightDepth) &&
        m_shadowMapRenderPass != VK_NULL_HANDLE &&
        m_shadowMapPipeline &&
        m_shadowMapPipelineLayout != VK_NULL_HANDLE &&
        m_shadowMapDescriptorSet != VK_NULL_HANDLE &&
        m_scene) {
        const glm::mat4 lightViewProjection = m_causticsLightCamera.getProjection() * m_causticsLightCamera.getView();
        const glm::mat4* lightViewProjectionPtr = m_hasCausticsLightCamera ? &lightViewProjection : nullptr;
        const VkExtent2D shadowMapExtent{
            std::max(1u, m_shadowMapResolution),
            std::max(1u, m_shadowMapResolution)
        };
        const VkExtent2D causticsLightExtent = m_causticsSceneDepthImage
            ? VkExtent2D{std::max(1u, m_causticsSceneDepthImage->getWidth()), std::max(1u, m_causticsSceneDepthImage->getHeight())}
            : shadowMapExtent;

        VkViewport shadowViewport{};
        shadowViewport.x = 0.0f;
        shadowViewport.y = 0.0f;
        shadowViewport.width = static_cast<float>(shadowMapExtent.width);
        shadowViewport.height = static_cast<float>(shadowMapExtent.height);
        shadowViewport.minDepth = 0.0f;
        shadowViewport.maxDepth = 1.0f;

        VkViewport causticsViewport = shadowViewport;
        causticsViewport.width = static_cast<float>(causticsLightExtent.width);
        causticsViewport.height = static_cast<float>(causticsLightExtent.height);

        VkRect2D shadowScissor{};
        shadowScissor.offset = {0, 0};
        shadowScissor.extent = shadowMapExtent;

        VkRect2D causticsScissor{};
        causticsScissor.offset = {0, 0};
        causticsScissor.extent = causticsLightExtent;

        VkRenderPassBeginInfo shadowPass{};
        shadowPass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        shadowPass.renderPass = m_shadowMapRenderPass;
        shadowPass.framebuffer = m_shadowMapFramebuffer;
        shadowPass.renderArea.offset = {0, 0};
        shadowPass.renderArea.extent = shadowMapExtent;

        VkClearValue shadowClear{};
        shadowClear.depthStencil = {1.0f, 0};
        shadowPass.clearValueCount = 1;
        shadowPass.pClearValues = &shadowClear;

        if (canRenderCausticsLightDepth) {
            VkRenderPassBeginInfo causticsSceneDepthPass = shadowPass;
            causticsSceneDepthPass.framebuffer = m_causticsSceneDepthFramebuffer;
            causticsSceneDepthPass.renderArea.extent = causticsLightExtent;

            vkCmdBeginRenderPass(commandBuffer, &causticsSceneDepthPass, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdSetViewport(commandBuffer, 0, 1, &causticsViewport);
            vkCmdSetScissor(commandBuffer, 0, 1, &causticsScissor);
            vkCmdSetDepthBias(commandBuffer, m_shadowMapDepthBias, 0.0f, m_shadowMapNormalBiasScale);

            m_causticsSceneDepthPipeline->bind(commandBuffer);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowMapPipelineLayout, 0, 1, &m_shadowMapDescriptorSet, 0, nullptr);

            for (Model* model : m_scene->getModelPointers()) {
                if (!model) continue;
                model->draw(commandBuffer, m_shadowMapPipelineLayout, nullptr, lightViewProjectionPtr);
            }

            vkCmdEndRenderPass(commandBuffer);
        }

        if (canRenderSceneShadowMap) {
            vkCmdBeginRenderPass(commandBuffer, &shadowPass, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdSetViewport(commandBuffer, 0, 1, &shadowViewport);
            vkCmdSetScissor(commandBuffer, 0, 1, &shadowScissor);
            vkCmdSetDepthBias(commandBuffer, m_shadowMapDepthBias, 0.0f, m_shadowMapNormalBiasScale);

            m_shadowMapPipeline->bind(commandBuffer);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowMapPipelineLayout, 0, 1, &m_shadowMapDescriptorSet, 0, nullptr);

            for (Model* model : m_scene->getModelPointers()) {
                if (!model) continue;
                model->draw(commandBuffer, m_shadowMapPipelineLayout, nullptr, lightViewProjectionPtr);
            }

            if (m_fluidShadowMapPipeline &&
                fluidParticleVb != VK_NULL_HANDLE &&
                fluidParticleCount > 0 &&
                fluidParticleStride == m_fluidShadowParticleStride &&
                fluidParticleRadius > 1e-6f) {
                m_fluidShadowMapPipeline->bind(commandBuffer);
                vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowMapPipelineLayout, 0, 1, &m_shadowMapDescriptorSet, 0, nullptr);

                VkDeviceSize offsets[] = {0};
                vkCmdBindVertexBuffers(commandBuffer, 0, 1, &fluidParticleVb, offsets);
                vkCmdDraw(commandBuffer, fluidParticleCount, 1, 0, 0);
            }

            vkCmdEndRenderPass(commandBuffer);
        }

        if (enableSSFR &&
            causticsEnabled &&
            m_lightSpaceCausticsRenderer &&
            m_hasCausticsLightCamera &&
            fluidParticleVb != VK_NULL_HANDLE &&
            fluidParticleCount > 0 &&
            fluidParticleStride > 0 &&
            fluidParticleRadius > 1e-6f) {
            syncLightSpaceCausticsSettings();

            const float lightProjScaleY = std::abs(m_causticsLightCamera.getProjection()[1][1]);
            const float lightViewportHeight = static_cast<float>(
                m_causticsSceneDepthImage ? std::max(1u, m_causticsSceneDepthImage->getHeight()) : std::max(1u, m_shadowMapResolution)
            );
            const float lightPointScale = std::max(
                fluidParticleRadius * lightProjScaleY * lightViewportHeight,
                1.0f
            );

            m_lightSpaceCausticsRenderer->renderOffscreenAndFilter(
                commandBuffer,
                m_causticsLightCamera,
                m_currentFrame,
                fluidParticleVb,
                fluidParticleCount,
                fluidParticleStride,
                lightPointScale,
                fluidParticleRadius,
                VK_NULL_HANDLE,
                0u,
                &lightsUbo
            );

            if (m_screenSpaceFluidRenderer) {
                m_screenSpaceFluidRenderer->renderCausticsFromPhotons(
                    commandBuffer,
                    m_camera,
                    m_currentFrame
                );
            }
        }
    }

    writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterShadowDepth);
    markRecordCpuProfile(RecordCpuProfileMarker::AfterShadowDepth);
    writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterLightCaustics);
    markRecordCpuProfile(RecordCpuProfileMarker::AfterLightCaustics);

    // Render based on mode
    if (m_renderMode == RenderMode::PBR) {
        if (m_pbrRenderer) {
            m_pbrRenderer->beginFrame(commandBuffer, m_currentFrame);
            m_pbrRenderer->setRenderPassSlot(0);
        }
        renderMirrorReflectionPass(commandBuffer, viewport, scissor);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterMirrorReflection);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterMirrorReflection);
        if (m_pbrRenderer) {
            m_pbrRenderer->setMirrorClipPlane(glm::vec4(0.0f), false);
            m_pbrRenderer->setRenderPassSlot(1);
        }
        if (m_pbrRenderer && m_scene) {
            m_pbrRenderer->prepareGpuDrivenNanite(commandBuffer, m_scene->getModelPointers(), m_camera);
        }
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterNanitePrepare);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterNanitePrepare);

        // 1) Render scene to offscreenSceneColor + offscreenDepth
        {
            VkRenderPassBeginInfo scenePass{};
            scenePass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            scenePass.renderPass = m_offscreenSceneRenderPass;
            scenePass.framebuffer = m_offscreenSceneFramebuffer;
            scenePass.renderArea.offset = {0, 0};
            scenePass.renderArea.extent = m_swapChain->getExtent();

            std::array<VkClearValue, 2> sceneClears{};
            sceneClears[0].color = {{0.1f, 0.1f, 0.1f, 1.0f}};
            sceneClears[1].depthStencil = {1.0f, 0};
            scenePass.clearValueCount = static_cast<uint32_t>(sceneClears.size());
            scenePass.pClearValues = sceneClears.data();

            vkCmdBeginRenderPass(commandBuffer, &scenePass, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
            vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

            if (m_skyboxEnabled && m_skyboxRenderer && m_skyboxRenderer->hasSkybox()) {
                m_skyboxRenderer->render(commandBuffer, m_camera, m_currentFrame);
            }
            if (m_pbrRenderer && m_scene) {
                m_pbrRenderer->updateLights(m_scene->getLightsUBO());
                if (m_modalTransformActive && m_modalTransformModel) {
                    const BoundingBox worldBounds = transformBoundingBox(m_modalTransformModel->getBoundingBox(), m_modalTransformModel->getTransform());
                    const glm::vec3 origin = boundingBoxValid(worldBounds)
                        ? worldBounds.getCenter()
                        : glm::vec3(m_modalTransformModel->getTransform()[3]);
                    const float distance = glm::length(m_camera.getPosition() - origin);
                    const float gizmoScale = std::clamp(distance * 0.10f, 0.05f, 8.0f);
                    m_pbrRenderer->setTransformGizmo(
                        true,
                        origin,
                        gizmoScale,
                        static_cast<int>(m_modalTransformMode),
                        m_modalTransformAxis
                    );
                } else {
                    m_pbrRenderer->setTransformGizmo(false, glm::vec3(0.0f), 1.0f, 0, -1);
                }
                m_pbrRenderer->renderScene(commandBuffer, m_scene->getModelPointers(), m_camera);
                m_pbrRenderer->endFrame(commandBuffer);
            }

            if (m_showSdfBounds && !m_sdfBuildRunningGeneration.has_value() && m_sdfBoundsPipeline && m_sdfBoundsPipelineLayout != VK_NULL_HANDLE && !m_sdfEntries.empty()) {
                struct PC {
                    glm::mat4 mvp;
                    glm::vec4 bmin;
                    glm::vec4 bmax;
                    glm::vec4 color;
                } pc;

                pc.color = m_sdfBoundsColor;

                m_sdfBoundsPipeline->bind(commandBuffer);
                for (const SdfEntry& e : m_sdfEntries) {
                    if (!e.model) continue;
                    if (e.volume.resolution.x <= 0 || e.volume.resolution.y <= 0 || e.volume.resolution.z <= 0) continue;

                    const glm::mat4 M = e.model->getTransform();
                    pc.mvp = m_camera.getProjection() * m_camera.getView() * M;

                    glm::vec3 bmin = e.volume.gridBoundsMin;
                    glm::vec3 bmax = e.volume.gridBoundsMax;
                    if (e.volume.paddingVoxels > 0) {
                        const glm::vec3 pad = glm::vec3(static_cast<float>(e.volume.paddingVoxels)) * e.volume.cellSize;
                        bmin += pad;
                        bmax -= pad;
                    }

                    pc.bmin = glm::vec4(bmin, 1.0f);
                    pc.bmax = glm::vec4(bmax, 1.0f);

                    vkCmdPushConstants(
                        commandBuffer,
                        m_sdfBoundsPipelineLayout,
                        VK_SHADER_STAGE_VERTEX_BIT,
                        0,
                        sizeof(PC),
                        &pc
                    );

                    vkCmdDraw(commandBuffer, 24u, 1u, 0u, 0u);
                }
            }

            if (m_showVoxelParticles && m_internalFluidParticleRenderer && m_voxelParticleBuffer && m_voxelParticleCount > 0 && m_voxelParticleStride > 0 && m_voxelHasData) {
                const glm::vec3 vs = m_voxelResult.voxelSize;
                const float base = std::max(1e-6f, std::min(vs.x, std::min(vs.y, vs.z)));
                float scale = std::clamp(m_voxelRadiusScale, 0.01f, 10.0f);
                if (m_voxelAutoRadiusScale) {
                    const float targetR = std::max(1e-6f, m_voxelTargetRadius);
                    scale = std::clamp((2.0f * targetR) / base, 0.01f, 10.0f);
                }
                const float radius = 0.5f * base * scale;
                const float tanHalfFovy = std::tan(m_camera.getFovY() * 0.5f);
                const float screenHeight = static_cast<float>(m_swapChain->getExtent().height);
                const float pointScale = radius * screenHeight / std::max(1e-6f, tanHalfFovy);

                m_internalFluidParticleRenderer->render(
                    commandBuffer,
                    m_camera,
                    m_currentFrame,
                    m_voxelParticleBuffer->getBuffer(),
                    m_voxelParticleCount,
                    0u,
                    m_voxelParticleStride,
                    pointScale,
                    m_voxelColor,
                    -1.0f,
                    0.0f,
                    0.0f,
                    radius,
                    &lightsUbo
                );
            }

            vkCmdEndRenderPass(commandBuffer);
        }
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterMainScene);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterMainScene);

        // 2) Transition offscreen scene attachments for sampling
        if (emptySceneFastPresent) {
            VkImageMemoryBarrier colorBarrier{};
            colorBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            colorBarrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            colorBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            colorBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            colorBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            colorBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            colorBarrier.image = m_offscreenSceneColor->getImage();
            colorBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            colorBarrier.subresourceRange.baseMipLevel = 0;
            colorBarrier.subresourceRange.levelCount = 1;
            colorBarrier.subresourceRange.baseArrayLayer = 0;
            colorBarrier.subresourceRange.layerCount = 1;

            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0,
                0,
                nullptr,
                0,
                nullptr,
                1,
                &colorBarrier
            );
        } else {
            VkImageMemoryBarrier colorBarrier{};
            colorBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            colorBarrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            colorBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            colorBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            colorBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            colorBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            colorBarrier.image = m_offscreenSceneColor->getImage();
            colorBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            colorBarrier.subresourceRange.baseMipLevel = 0;
            colorBarrier.subresourceRange.levelCount = 1;
            colorBarrier.subresourceRange.baseArrayLayer = 0;
            colorBarrier.subresourceRange.layerCount = 1;

            VkImageMemoryBarrier depthBarrier{};
            depthBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            depthBarrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            depthBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            depthBarrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            depthBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            depthBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthBarrier.image = m_offscreenDepth->getImage();
            depthBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            depthBarrier.subresourceRange.baseMipLevel = 0;
            depthBarrier.subresourceRange.levelCount = 1;
            depthBarrier.subresourceRange.baseArrayLayer = 0;
            depthBarrier.subresourceRange.layerCount = 1;

            VkImageMemoryBarrier depthCopyBarrier{};
            depthCopyBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            depthCopyBarrier.srcAccessMask = m_offscreenSceneDepthCopyInitialized ? VK_ACCESS_SHADER_READ_BIT : 0;
            depthCopyBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            depthCopyBarrier.oldLayout = m_offscreenSceneDepthCopyInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
            depthCopyBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            depthCopyBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthCopyBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthCopyBarrier.image = m_offscreenSceneDepthCopy->getImage();
            depthCopyBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            depthCopyBarrier.subresourceRange.baseMipLevel = 0;
            depthCopyBarrier.subresourceRange.levelCount = 1;
            depthCopyBarrier.subresourceRange.baseArrayLayer = 0;
            depthCopyBarrier.subresourceRange.layerCount = 1;

            std::array<VkImageMemoryBarrier, 3> barriers{colorBarrier, depthBarrier, depthCopyBarrier};
            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                nullptr,
                0,
                nullptr,
                static_cast<uint32_t>(barriers.size()),
                barriers.data()
            );

            VkImageCopy copyRegion{};
            copyRegion.srcSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            copyRegion.srcSubresource.mipLevel = 0;
            copyRegion.srcSubresource.baseArrayLayer = 0;
            copyRegion.srcSubresource.layerCount = 1;
            copyRegion.dstSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            copyRegion.dstSubresource.mipLevel = 0;
            copyRegion.dstSubresource.baseArrayLayer = 0;
            copyRegion.dstSubresource.layerCount = 1;
            copyRegion.extent.width = m_swapChain->getExtent().width;
            copyRegion.extent.height = m_swapChain->getExtent().height;
            copyRegion.extent.depth = 1;

            vkCmdCopyImage(
                commandBuffer,
                m_offscreenDepth->getImage(),
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                m_offscreenSceneDepthCopy->getImage(),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &copyRegion
            );

            VkImageMemoryBarrier depthAfterCopy{};
            depthAfterCopy.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            depthAfterCopy.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            depthAfterCopy.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            depthAfterCopy.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            depthAfterCopy.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            depthAfterCopy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthAfterCopy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthAfterCopy.image = m_offscreenDepth->getImage();
            depthAfterCopy.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            depthAfterCopy.subresourceRange.baseMipLevel = 0;
            depthAfterCopy.subresourceRange.levelCount = 1;
            depthAfterCopy.subresourceRange.baseArrayLayer = 0;
            depthAfterCopy.subresourceRange.layerCount = 1;

            VkImageMemoryBarrier depthCopyAfterCopy{};
            depthCopyAfterCopy.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            depthCopyAfterCopy.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            depthCopyAfterCopy.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            depthCopyAfterCopy.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            depthCopyAfterCopy.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            depthCopyAfterCopy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthCopyAfterCopy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthCopyAfterCopy.image = m_offscreenSceneDepthCopy->getImage();
            depthCopyAfterCopy.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            depthCopyAfterCopy.subresourceRange.baseMipLevel = 0;
            depthCopyAfterCopy.subresourceRange.levelCount = 1;
            depthCopyAfterCopy.subresourceRange.baseArrayLayer = 0;
            depthCopyAfterCopy.subresourceRange.layerCount = 1;

            std::array<VkImageMemoryBarrier, 2> afterCopyBarriers{depthAfterCopy, depthCopyAfterCopy};
            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                nullptr,
                0,
                nullptr,
                static_cast<uint32_t>(afterCopyBarriers.size()),
                afterCopyBarriers.data()
            );

            m_offscreenSceneDepthCopyInitialized = true;
        }
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterDepthCopy);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterDepthCopy);

        // 3) Composite into offscreenFinalColor (present_scene.frag copies sceneColor and writes depth)

        if (!emptySceneFastPresent) {
            VkRenderPassBeginInfo compositePass{};
            compositePass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            compositePass.renderPass = m_offscreenCompositeRenderPass;
            compositePass.framebuffer = m_offscreenCompositeFramebuffer;
            compositePass.renderArea.offset = {0, 0};
            compositePass.renderArea.extent = m_swapChain->getExtent();

            std::array<VkClearValue, 2> compClears{};
            compClears[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
            compClears[1].depthStencil = {1.0f, 0};
            compositePass.clearValueCount = static_cast<uint32_t>(compClears.size());
            compositePass.pClearValues = compClears.data();

            vkCmdBeginRenderPass(commandBuffer, &compositePass, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
            vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

            if (m_sceneCopyPipeline && m_presentPipelineLayout != VK_NULL_HANDLE && m_sceneCopyDescriptorSet != VK_NULL_HANDLE) {
                m_sceneCopyPipeline->bind(commandBuffer);
                vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_presentPipelineLayout, 0, 1, &m_sceneCopyDescriptorSet, 0, nullptr);
                vkCmdDraw(commandBuffer, 3, 1, 0, 0);
                didCompositeFluid = true;
            }
            writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeSceneCopy);

            bool didDrawGhostParticles = false;

            const bool ssfrDebugActive = (m_screenSpaceFluidRenderer && (m_screenSpaceFluidRenderer->getSsfrDebugView() != 0u));
            if (ssfrDebugActive && (fluidParticleVb == VK_NULL_HANDLE || fluidParticleCount == 0 || fluidParticleStride == 0)) {
                m_screenSpaceFluidRenderer->renderOffscreenAndFilter(
                    commandBuffer,
                    m_camera,
                    m_currentFrame,
                    VK_NULL_HANDLE,
                    0u,
                    0u,
                    1.0f,
                    0.05f,
                    VK_NULL_HANDLE,
                    0u,
                    &lightsUbo
                );
            }
            if ((enableSSFR && m_scene && fluidParticleVb != VK_NULL_HANDLE && fluidParticleCount > 0 && fluidParticleStride > 0) || ssfrDebugActive) {
                m_screenSpaceFluidRenderer->composite(commandBuffer, m_currentFrame, lightsUbo);
                didCompositeFluid = true;
            } else if (enableMarchingCubes && m_marchingCubesFluidRenderer) {
                FluidMeshBackendContext bctx;
                bctx.commandBuffer = commandBuffer;
                bctx.currentFrame = m_currentFrame;
                bctx.fluidParticleColor = fluidParticleColor;
                bctx.params = fluidParams;
                bctx.mcIsoValue = m_mcIsoValue;
                bctx.mcAutoIso = m_mcAutoIso;
                bctx.mcAutoIsoValue = &m_mcAutoIsoValue;
                bctx.mcCompositeQuality = m_mcCompositeQuality;
                if (m_scene) {
                    findMainDirectionalLight(*m_scene, bctx.mainLightDirection, bctx.mainLightColor, bctx.mainLightIntensity);
                }
                bctx.camera = &m_camera;
                bctx.renderExtent = m_swapChain->getExtent();
                bctx.fullScissor = scissor;
                bctx.marchingCubes = m_marchingCubesFluidRenderer.get();
                renderMarchingCubesSoftRtInCompositePass(bctx);
                didCompositeFluid = true;
            } else if (enablePointSprites && fluidParticleVb != VK_NULL_HANDLE && fluidParticleCount > 0 && fluidParticleStride > 0) {
                m_fluidParticleRenderer->render(
                    commandBuffer,
                    m_camera,
                    m_currentFrame,
                    fluidParticleVb,
                    fluidParticleCount,
                    0u,
                    fluidParticleStride,
                    fluidParticlePointScale,
                    fluidParticleColor,
                    -1.0f,
                    0.0f,
                    0.0f,
                    fluidParticleRadius,
                    &lightsUbo
                );

                if (showFluidGhostParticles && fluidGhostParticleCount > 0) {
                    m_fluidParticleRenderer->render(
                        commandBuffer,
                        m_camera,
                        m_currentFrame,
                        fluidParticleVb,
                        fluidGhostParticleCount,
                        fluidParticleCount,
                        fluidParticleStride,
                        fluidParticlePointScale,
                        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f),
                        -1.0f,
                        0.0f,
                        0.0f,
                        fluidParticleRadius,
                        &lightsUbo,
                        true
                    );
                    didDrawGhostParticles = true;
                }
                didCompositeFluid = true;
            }
            writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeFluid);

            if (!didDrawGhostParticles && showFluidGhostParticles && fluidParticleVb != VK_NULL_HANDLE && fluidGhostParticleCount > 0 && fluidParticleStride > 0) {
                m_fluidParticleRenderer->render(
                    commandBuffer,
                    m_camera,
                    m_currentFrame,
                    fluidParticleVb,
                    fluidGhostParticleCount,
                    fluidParticleCount,
                    fluidParticleStride,
                    fluidParticlePointScale,
                    glm::vec4(0.0f, 0.0f, 0.0f, 1.0f),
                    -1.0f,
                    0.0f,
                    0.0f,
                    fluidParticleRadius,
                    &lightsUbo,
                    true
                );
            }

            if (m_foamParticleRenderer && foamParticleVb != VK_NULL_HANDLE && foamParticleCount > 0 && foamParticleStride > 0) {
                if (!enableSSFR || m_ssfrDrawFoamParticles) {
                    glm::vec4 c = foamParticleColor;
                    c.a *= std::clamp(m_ssfrSprayIntensity, 0.0f, 10.0f);

                    const float speedTh = m_ssfrSpraySpeedThreshold;
                    const float speedSoft = m_ssfrSpraySpeedSoftness;
                    const float stretch = m_ssfrSprayStretchScale;

                    m_foamParticleRenderer->render(
                        commandBuffer,
                        m_camera,
                        m_currentFrame,
                        foamParticleVb,
                        foamParticleCount,
                        0u,
                        foamParticleStride,
                        foamParticlePointScale,
                        c,
                        speedTh,
                        speedSoft,
                        stretch,
                        foamParticleRadius,
                        &lightsUbo
                    );
                }
            }
            writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeParticles);

            if (m_pbrRenderer && m_scene && sceneHasGlassOrTransparentMaterials(*m_scene)) {
                m_pbrRenderer->renderGlassScene(commandBuffer, m_scene->getModelPointers(), m_camera);
            }
            writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeGlass);

            vkCmdEndRenderPass(commandBuffer);
        } else {
            writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeSceneCopy);
            writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeFluid);
            writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeParticles);
            writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeGlass);
        }
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterComposite);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterComposite);

        // 4) Transition final color+depth for sampling in present pass

        if (!emptySceneFastPresent) {
            VkImageMemoryBarrier colorBarrier{};
            colorBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            colorBarrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            colorBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            colorBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            colorBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            colorBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            colorBarrier.image = m_offscreenFinalColor->getImage();
            colorBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            colorBarrier.subresourceRange.baseMipLevel = 0;
            colorBarrier.subresourceRange.levelCount = 1;
            colorBarrier.subresourceRange.baseArrayLayer = 0;
            colorBarrier.subresourceRange.layerCount = 1;

            VkImageMemoryBarrier depthBarrier{};
            depthBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            depthBarrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            depthBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            depthBarrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            depthBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            depthBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depthBarrier.image = m_offscreenDepth->getImage();
            depthBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            depthBarrier.subresourceRange.baseMipLevel = 0;
            depthBarrier.subresourceRange.levelCount = 1;
            depthBarrier.subresourceRange.baseArrayLayer = 0;
            depthBarrier.subresourceRange.layerCount = 1;

            std::array<VkImageMemoryBarrier, 2> barriers{colorBarrier, depthBarrier};
            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0,
                0,
                nullptr,
                0,
                nullptr,
                static_cast<uint32_t>(barriers.size()),
                barriers.data()
            );
        }

        // 5) Present offscreenFinalColor to swapchain, with depth, then ImGui

        {
            VkRenderPassBeginInfo swapPass{};
            swapPass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            swapPass.renderPass = m_swapChain->getRenderPass();
            swapPass.framebuffer = m_swapChain->getFramebuffer(imageIndex);
            swapPass.renderArea.offset = {0, 0};
            swapPass.renderArea.extent = m_swapChain->getExtent();

            std::array<VkClearValue, 2> swapClears{};
            swapClears[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
            swapClears[1].depthStencil = {1.0f, 0};
            swapPass.clearValueCount = static_cast<uint32_t>(swapClears.size());
            swapPass.pClearValues = swapClears.data();

            vkCmdBeginRenderPass(commandBuffer, &swapPass, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
            vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

            VkDescriptorSet presentSet = m_presentDescriptorSet;
            if (!didCompositeFluid && m_presentSceneDescriptorSet != VK_NULL_HANDLE) {
                presentSet = m_presentSceneDescriptorSet;
            }

            if (m_presentPipeline && m_presentPipelineLayout != VK_NULL_HANDLE && presentSet != VK_NULL_HANDLE) {
                m_presentPipeline->bind(commandBuffer);
                vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_presentPipelineLayout, 0, 1, &presentSet, 0, nullptr);
                vkCmdDraw(commandBuffer, 3, 1, 0, 0);
            }

            if (m_showImGui) {
                renderImGui();
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), commandBuffer);
            }

            vkCmdEndRenderPass(commandBuffer);
        }
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterPresentUi);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterPresentUi);
    } else {

        VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = m_swapChain->getRenderPass();
        renderPassInfo.framebuffer = m_swapChain->getFramebuffer(imageIndex);
        renderPassInfo.renderArea.offset = {0, 0};
        renderPassInfo.renderArea.extent = m_swapChain->getExtent();

        std::array<VkClearValue, 2> clearValues{};
        clearValues[0].color = {{0.1f, 0.1f, 0.1f, 1.0f}};
        clearValues[1].depthStencil = {1.0f, 0};

        renderPassInfo.clearValueCount = static_cast<uint32_t>(clearValues.size());
        renderPassInfo.pClearValues = clearValues.data();

        vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
        vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        vkCmdEndRenderPass(commandBuffer);
        if (m_rayTracingRenderer) {
            m_rayTracingRenderer->render(commandBuffer, m_camera, imageIndex);
        } else if (m_rayTracingCompute) {
            m_rayTracingCompute->render(commandBuffer, m_camera);
        }
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterMirrorReflection);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterMirrorReflection);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterNanitePrepare);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterNanitePrepare);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterMainScene);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterMainScene);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterDepthCopy);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterDepthCopy);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeSceneCopy);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeFluid);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeParticles);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterCompositeGlass);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterComposite);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterComposite);

        VkRenderPassBeginInfo convergencePassInfo{};
        convergencePassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        convergencePassInfo.renderPass = m_swapChain->getRenderPass();
        convergencePassInfo.framebuffer = m_swapChain->getFramebuffer(imageIndex);
        convergencePassInfo.renderArea.offset = {0, 0};
        convergencePassInfo.renderArea.extent = m_swapChain->getExtent();
        std::array<VkClearValue, 2> convergeClearValues{};
        convergeClearValues[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        convergeClearValues[1].depthStencil = {1.0f, 0};
        convergencePassInfo.clearValueCount = static_cast<uint32_t>(convergeClearValues.size());
        convergencePassInfo.pClearValues = convergeClearValues.data();
        vkCmdBeginRenderPass(commandBuffer, &convergencePassInfo, VK_SUBPASS_CONTENTS_INLINE);

        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
        vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        if (m_rayTracingRenderer) {
            m_rayTracingRenderer->renderToScreen(commandBuffer);
        } else if (m_rayTracingCompute) {
            m_rayTracingCompute->renderToScreen(commandBuffer);
        }

        if (m_showImGui) {
            renderImGui();
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), commandBuffer);
        }

        vkCmdEndRenderPass(commandBuffer);
        writeGpuProfilerMarker(commandBuffer, GpuProfileMarker::AfterPresentUi);
        markRecordCpuProfile(RecordCpuProfileMarker::AfterPresentUi);
    }

    VK_CHECK(vkEndCommandBuffer(commandBuffer));
    markRecordCpuProfile(RecordCpuProfileMarker::AfterEndCommandBuffer);
    finishRecordCpuProfile();
}

void Application::destroyOffscreenResources() {
    if (!m_context) return;
    VkDevice device = m_context->getDevice();

    if (m_pbrRenderer) {
        m_pbrRenderer->resetGlassSceneResources();
    }
    if (m_screenSpaceFluidRenderer) {
        m_screenSpaceFluidRenderer->setCausticsPhotonBuffers({}, VkExtent2D{});
        m_screenSpaceFluidRenderer->setSceneColor(
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        m_screenSpaceFluidRenderer->setSceneDepth(
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        m_screenSpaceFluidRenderer->setCausticsTexture(
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        m_screenSpaceFluidRenderer->setSceneShadowResources(
            VK_NULL_HANDLE,
            sizeof(SceneShadowUbo),
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }
    if (m_marchingCubesFluidRenderer) {
        m_marchingCubesFluidRenderer->resetSceneResources();
    }
    if (m_lightSpaceCausticsRenderer) {
        m_lightSpaceCausticsRenderer->setSceneDepth(
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    destroyShadowMapResources();

    if (m_offscreenSceneFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(device, m_offscreenSceneFramebuffer, nullptr);
        m_offscreenSceneFramebuffer = VK_NULL_HANDLE;
    }
    if (m_offscreenCompositeFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(device, m_offscreenCompositeFramebuffer, nullptr);
        m_offscreenCompositeFramebuffer = VK_NULL_HANDLE;
    }
    if (m_mirrorReflectionFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(device, m_mirrorReflectionFramebuffer, nullptr);
        m_mirrorReflectionFramebuffer = VK_NULL_HANDLE;
    }
    if (m_offscreenSceneRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(device, m_offscreenSceneRenderPass, nullptr);
        m_offscreenSceneRenderPass = VK_NULL_HANDLE;
    }
    if (m_offscreenCompositeRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(device, m_offscreenCompositeRenderPass, nullptr);
        m_offscreenCompositeRenderPass = VK_NULL_HANDLE;
    }

    m_offscreenSceneColor.reset();
    m_offscreenSceneColorMsaa.reset();
    m_offscreenFinalColor.reset();
    m_offscreenDepthMsaa.reset();
    m_offscreenDepth.reset();
    m_offscreenSceneDepthCopy.reset();
    m_mirrorReflectionColorMsaa.reset();
    m_mirrorReflectionDepthMsaa.reset();
    m_mirrorReflectionColor.reset();
    m_mirrorReflectionDepth.reset();
    m_offscreenSampler.reset();

    m_offscreenSceneDepthCopyInitialized = false;
    m_mirrorReflectionValid = false;
}

void Application::createOffscreenResources() {
    destroyOffscreenResources();
    if (!m_context || !m_swapChain) return;

    VkDevice device = m_context->getDevice();
    const VkExtent2D extent = m_swapChain->getExtent();
    const VkSampleCountFlagBits offscreenSamples = m_swapChain->getMsaaSamples();
    const VkFormat colorFormat = m_swapChain->getImageFormat();
    VkFormat offscreenColorFormat = colorFormat;
    if (offscreenColorFormat == VK_FORMAT_B8G8R8A8_SRGB) offscreenColorFormat = VK_FORMAT_B8G8R8A8_UNORM;
    if (offscreenColorFormat == VK_FORMAT_R8G8B8A8_SRGB) offscreenColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
    const VkFormat depthFormat = m_swapChain->getDepthFormat();

    m_offscreenSampler = std::make_unique<Sampler>(*m_context, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
                                                   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f, 1);

    if (offscreenSamples != VK_SAMPLE_COUNT_1_BIT) {
        m_offscreenSceneColorMsaa = std::make_unique<Image>(
            *m_context,
            extent.width,
            extent.height,
            1,
            offscreenSamples,
            offscreenColorFormat,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT
        );
    }

    m_offscreenSceneColor = std::make_unique<Image>(
        *m_context,
        extent.width,
        extent.height,
        1,
        VK_SAMPLE_COUNT_1_BIT,
        offscreenColorFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT
    );

    m_offscreenFinalColor = std::make_unique<Image>(
        *m_context,
        extent.width,
        extent.height,
        1,
        VK_SAMPLE_COUNT_1_BIT,
        offscreenColorFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT
    );

    if (offscreenSamples != VK_SAMPLE_COUNT_1_BIT) {
        m_offscreenDepthMsaa = std::make_unique<Image>(
            *m_context,
            extent.width,
            extent.height,
            1,
            offscreenSamples,
            depthFormat,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT
        );
    }

    m_offscreenDepth = std::make_unique<Image>(
        *m_context,
        extent.width,
        extent.height,
        1,
        VK_SAMPLE_COUNT_1_BIT,
        depthFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT
    );

    m_offscreenSceneDepthCopy = std::make_unique<Image>(
        *m_context,
        extent.width,
        extent.height,
        1,
        VK_SAMPLE_COUNT_1_BIT,
        depthFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT
    );

    if (offscreenSamples != VK_SAMPLE_COUNT_1_BIT) {
        m_mirrorReflectionColorMsaa = std::make_unique<Image>(
            *m_context,
            extent.width,
            extent.height,
            1,
            offscreenSamples,
            offscreenColorFormat,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT
        );
        m_mirrorReflectionDepthMsaa = std::make_unique<Image>(
            *m_context,
            extent.width,
            extent.height,
            1,
            offscreenSamples,
            depthFormat,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT
        );
    }

    m_mirrorReflectionColor = std::make_unique<Image>(
        *m_context,
        extent.width,
        extent.height,
        1,
        VK_SAMPLE_COUNT_1_BIT,
        offscreenColorFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT
    );

    m_mirrorReflectionDepth = std::make_unique<Image>(
        *m_context,
        extent.width,
        extent.height,
        1,
        VK_SAMPLE_COUNT_1_BIT,
        depthFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT
    );

    if (m_offscreenSceneDepthCopy) {
        m_offscreenSceneDepthCopy->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        VkCommandBuffer commandBuffer = m_context->beginSingleTimeCommands();
        VkClearDepthStencilValue clearValue{};
        clearValue.depth = 1.0f;
        clearValue.stencil = 0;

        VkImageSubresourceRange range{};
        range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        range.baseMipLevel = 0;
        range.levelCount = 1;
        range.baseArrayLayer = 0;
        range.layerCount = 1;

        vkCmdClearDepthStencilImage(
            commandBuffer,
            m_offscreenSceneDepthCopy->getImage(),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &clearValue,
            1,
            &range
        );

        m_context->endSingleTimeCommands(commandBuffer);

        m_offscreenSceneDepthCopy->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        m_offscreenSceneDepthCopyInitialized = true;
    }

    createShadowMapResources(depthFormat);

    // Offscreen scene render pass (color+depth). Color stays COLOR_ATTACHMENT_OPTIMAL; depth stays DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
    {
        if (offscreenSamples == VK_SAMPLE_COUNT_1_BIT) {
            VkAttachmentDescription colorAttachment{};
            colorAttachment.format = offscreenColorFormat;
            colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
            colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            colorAttachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            VkAttachmentDescription depthAttachment{};
            depthAttachment.format = depthFormat;
            depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            depthAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkAttachmentReference colorRef{};
            colorRef.attachment = 0;
            colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            VkAttachmentReference depthRef{};
            depthRef.attachment = 1;
            depthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkSubpassDescription subpass{};
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount = 1;
            subpass.pColorAttachments = &colorRef;
            subpass.pDepthStencilAttachment = &depthRef;

            VkSubpassDependency dependency{};
            dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
            dependency.dstSubpass = 0;
            dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            dependency.srcAccessMask = 0;
            dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

            std::array<VkAttachmentDescription, 2> attachments{colorAttachment, depthAttachment};
            VkRenderPassCreateInfo rpInfo{};
            rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
            rpInfo.pAttachments = attachments.data();
            rpInfo.subpassCount = 1;
            rpInfo.pSubpasses = &subpass;
            rpInfo.dependencyCount = 1;
            rpInfo.pDependencies = &dependency;

            VK_CHECK(vkCreateRenderPass(device, &rpInfo, nullptr, &m_offscreenSceneRenderPass));
        } else {
            VkAttachmentDescription2 colorAttachment{};
            colorAttachment.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
            colorAttachment.format = offscreenColorFormat;
            colorAttachment.samples = offscreenSamples;
            colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            colorAttachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            VkAttachmentDescription2 depthAttachment{};
            depthAttachment.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
            depthAttachment.format = depthFormat;
            depthAttachment.samples = offscreenSamples;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            depthAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkAttachmentDescription2 colorResolve{};
            colorResolve.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
            colorResolve.format = offscreenColorFormat;
            colorResolve.samples = VK_SAMPLE_COUNT_1_BIT;
            colorResolve.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            colorResolve.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            colorResolve.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            colorResolve.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            colorResolve.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            colorResolve.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            VkAttachmentDescription2 depthResolve{};
            depthResolve.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
            depthResolve.format = depthFormat;
            depthResolve.samples = VK_SAMPLE_COUNT_1_BIT;
            depthResolve.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            depthResolve.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depthResolve.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            depthResolve.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            depthResolve.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            depthResolve.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkAttachmentReference2 colorRef{};
            colorRef.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
            colorRef.attachment = 0;
            colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            VkAttachmentReference2 depthRef{};
            depthRef.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
            depthRef.attachment = 1;
            depthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkAttachmentReference2 resolveColorRef{};
            resolveColorRef.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
            resolveColorRef.attachment = 2;
            resolveColorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            VkAttachmentReference2 resolveDepthRef{};
            resolveDepthRef.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
            resolveDepthRef.attachment = 3;
            resolveDepthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkSubpassDescriptionDepthStencilResolve depthResolveInfo{};
            depthResolveInfo.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE;
            depthResolveInfo.depthResolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            depthResolveInfo.stencilResolveMode = VK_RESOLVE_MODE_NONE;
            depthResolveInfo.pDepthStencilResolveAttachment = &resolveDepthRef;

            VkSubpassDescription2 subpass{};
            subpass.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount = 1;
            subpass.pColorAttachments = &colorRef;
            subpass.pResolveAttachments = &resolveColorRef;
            subpass.pDepthStencilAttachment = &depthRef;
            subpass.pNext = &depthResolveInfo;

            VkSubpassDependency2 dependency{};
            dependency.sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
            dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
            dependency.dstSubpass = 0;
            dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            dependency.srcAccessMask = 0;
            dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

            std::array<VkAttachmentDescription2, 4> attachments{colorAttachment, depthAttachment, colorResolve, depthResolve};
            VkRenderPassCreateInfo2 rpInfo{};
            rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
            rpInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
            rpInfo.pAttachments = attachments.data();
            rpInfo.subpassCount = 1;
            rpInfo.pSubpasses = &subpass;
            rpInfo.dependencyCount = 1;
            rpInfo.pDependencies = &dependency;

            VK_CHECK(vkCreateRenderPass2(device, &rpInfo, nullptr, &m_offscreenSceneRenderPass));
        }
    }

    // Offscreen composite render pass (finalColor + depth). Final color will be sampled later.
    {
        VkAttachmentDescription colorAttachment{};
        colorAttachment.format = offscreenColorFormat;
        colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        colorAttachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkAttachmentDescription depthAttachment{};
        depthAttachment.format = depthFormat;
        depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference colorRef{};
        colorRef.attachment = 0;
        colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkAttachmentReference depthRef{};
        depthRef.attachment = 1;
        depthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorRef;
        subpass.pDepthStencilAttachment = &depthRef;

        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dependency.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        dependency.dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        std::array<VkAttachmentDescription, 2> attachments{colorAttachment, depthAttachment};
        VkRenderPassCreateInfo rpInfo{};
        rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
        rpInfo.pAttachments = attachments.data();
        rpInfo.subpassCount = 1;
        rpInfo.pSubpasses = &subpass;
        rpInfo.dependencyCount = 1;
        rpInfo.pDependencies = &dependency;

        VK_CHECK(vkCreateRenderPass(device, &rpInfo, nullptr, &m_offscreenCompositeRenderPass));
    }

    // Framebuffers
    {
        if (offscreenSamples == VK_SAMPLE_COUNT_1_BIT) {
            std::array<VkImageView, 2> attachments{m_offscreenSceneColor->getImageView(), m_offscreenDepth->getImageView()};
            VkFramebufferCreateInfo fbInfo{};
            fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbInfo.renderPass = m_offscreenSceneRenderPass;
            fbInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
            fbInfo.pAttachments = attachments.data();
            fbInfo.width = extent.width;
            fbInfo.height = extent.height;
            fbInfo.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device, &fbInfo, nullptr, &m_offscreenSceneFramebuffer));
        } else {
            std::array<VkImageView, 4> attachments{
                m_offscreenSceneColorMsaa->getImageView(),
                m_offscreenDepthMsaa->getImageView(),
                m_offscreenSceneColor->getImageView(),
                m_offscreenDepth->getImageView()
            };
            VkFramebufferCreateInfo fbInfo{};
            fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbInfo.renderPass = m_offscreenSceneRenderPass;
            fbInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
            fbInfo.pAttachments = attachments.data();
            fbInfo.width = extent.width;
            fbInfo.height = extent.height;
            fbInfo.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device, &fbInfo, nullptr, &m_offscreenSceneFramebuffer));
        }
    }
    {
        std::array<VkImageView, 2> attachments{m_offscreenFinalColor->getImageView(), m_offscreenDepth->getImageView()};
        VkFramebufferCreateInfo fbInfo{};
        fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbInfo.renderPass = m_offscreenCompositeRenderPass;
        fbInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
        fbInfo.pAttachments = attachments.data();
        fbInfo.width = extent.width;
        fbInfo.height = extent.height;
        fbInfo.layers = 1;
        VK_CHECK(vkCreateFramebuffer(device, &fbInfo, nullptr, &m_offscreenCompositeFramebuffer));
    }
    {
        if (offscreenSamples == VK_SAMPLE_COUNT_1_BIT) {
            std::array<VkImageView, 2> attachments{m_mirrorReflectionColor->getImageView(), m_mirrorReflectionDepth->getImageView()};
            VkFramebufferCreateInfo fbInfo{};
            fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbInfo.renderPass = m_offscreenSceneRenderPass;
            fbInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
            fbInfo.pAttachments = attachments.data();
            fbInfo.width = extent.width;
            fbInfo.height = extent.height;
            fbInfo.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device, &fbInfo, nullptr, &m_mirrorReflectionFramebuffer));
        } else {
            std::array<VkImageView, 4> attachments{
                m_mirrorReflectionColorMsaa->getImageView(),
                m_mirrorReflectionDepthMsaa->getImageView(),
                m_mirrorReflectionColor->getImageView(),
                m_mirrorReflectionDepth->getImageView()
            };
            VkFramebufferCreateInfo fbInfo{};
            fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbInfo.renderPass = m_offscreenSceneRenderPass;
            fbInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
            fbInfo.pAttachments = attachments.data();
            fbInfo.width = extent.width;
            fbInfo.height = extent.height;
            fbInfo.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device, &fbInfo, nullptr, &m_mirrorReflectionFramebuffer));
        }
    }
}

void Application::renderMirrorReflectionPass(VkCommandBuffer commandBuffer, VkViewport viewport, VkRect2D scissor) {
    m_mirrorReflectionValid = false;
    if (!m_mirrorReflectionsEnabled || !m_scene || !sceneHasMirrorMaterials(*m_scene) || !m_pbrRenderer || m_mirrorReflectionFramebuffer == VK_NULL_HANDLE || !m_mirrorReflectionColor || !m_offscreenSampler || !m_swapChain) {
        if (m_pbrRenderer) {
            m_pbrRenderer->setMirrorClipPlane(glm::vec4(0.0f), false);
            m_pbrRenderer->setMirrorReflection(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, glm::mat4(1.0f), false);
        }
        return;
    }

    MirrorPlaneInfo mirror = estimateMirrorPlane(*m_scene);
    if (!mirror.valid) {
        m_pbrRenderer->setMirrorClipPlane(glm::vec4(0.0f), false);
        m_pbrRenderer->setMirrorReflection(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, glm::mat4(1.0f), false);
        return;
    }
    if (!intersectsFrustum(mirror.bounds, glm::mat4(1.0f), m_camera.getProjection() * m_camera.getView())) {
        m_pbrRenderer->setMirrorClipPlane(glm::vec4(0.0f), false);
        m_pbrRenderer->setMirrorReflection(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, glm::mat4(1.0f), false);
        return;
    }

    glm::vec3 n = glm::normalize(mirror.normal);
    const glm::vec3 cameraPos = m_camera.getPosition();
    if (glm::dot(cameraPos - mirror.center, n) < 0.0f) {
        n = -n;
    }

    const glm::mat4 invView = m_camera.getInverseView();
    const glm::vec3 forward = glm::normalize(glm::vec3(invView[2]));
    const glm::vec3 up = glm::normalize(glm::vec3(invView[1]));
    const glm::vec3 reflectedPos = reflectPointAcrossPlane(cameraPos, mirror.center, n);
    const glm::vec3 reflectedTarget = reflectPointAcrossPlane(cameraPos + forward, mirror.center, n);
    glm::vec3 reflectedUp = up - 2.0f * glm::dot(up, n) * n;
    if (glm::dot(reflectedUp, reflectedUp) < 1e-6f) {
        reflectedUp = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    reflectedUp = glm::normalize(reflectedUp);

    Camera mirrorCamera;
    mirrorCamera.setPerspectiveProjection(m_camera.getFovY(), m_camera.getAspect(), m_camera.getNear(), m_camera.getFar());
    mirrorCamera.setViewTarget(reflectedPos, reflectedTarget, reflectedUp);
    m_mirrorReflectionViewProj = mirrorCamera.getProjection() * mirrorCamera.getView();

    m_pbrRenderer->setMirrorClipPlane(glm::vec4(n, -glm::dot(n, mirror.center)), true);
    m_pbrRenderer->prepareGpuDrivenNanite(commandBuffer, m_scene->getModelPointers(), mirrorCamera);

    VkRenderPassBeginInfo reflectionPass{};
    reflectionPass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    reflectionPass.renderPass = m_offscreenSceneRenderPass;
    reflectionPass.framebuffer = m_mirrorReflectionFramebuffer;
    reflectionPass.renderArea.offset = {0, 0};
    reflectionPass.renderArea.extent = m_swapChain->getExtent();

    std::array<VkClearValue, 2> clears{};
    clears[0].color = {{0.04f, 0.04f, 0.045f, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};
    reflectionPass.clearValueCount = static_cast<uint32_t>(clears.size());
    reflectionPass.pClearValues = clears.data();

    vkCmdBeginRenderPass(commandBuffer, &reflectionPass, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
    vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

    if (m_skyboxEnabled && m_skyboxRenderer && m_skyboxRenderer->hasSkybox()) {
        m_skyboxRenderer->render(commandBuffer, mirrorCamera, m_currentFrame);
    }
    m_pbrRenderer->updateLights(m_scene->getLightsUBO());
    for (auto* model : m_scene->getModelPointers()) {
        if (model) {
            m_pbrRenderer->renderModel(commandBuffer, *model, mirrorCamera);
        }
    }

    vkCmdEndRenderPass(commandBuffer);

    VkImageMemoryBarrier colorBarrier{};
    colorBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    colorBarrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    colorBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    colorBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    colorBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    colorBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    colorBarrier.image = m_mirrorReflectionColor->getImage();
    colorBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    colorBarrier.subresourceRange.baseMipLevel = 0;
    colorBarrier.subresourceRange.levelCount = 1;
    colorBarrier.subresourceRange.baseArrayLayer = 0;
    colorBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &colorBarrier
    );

    m_mirrorReflectionValid = true;
    m_pbrRenderer->setMirrorReflection(
        m_mirrorReflectionColor->getImageView(),
        m_offscreenSampler->getSampler(),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        m_mirrorReflectionViewProj,
        true
    );
}
void Application::destroyShadowMapResources() {
    if (!m_context) {
        return;
    }

    VkDevice device = m_context->getDevice();

    m_shadowMapPipeline.reset();
    m_causticsSceneDepthPipeline.reset();
    m_fluidShadowMapPipeline.reset();

    if (m_shadowMapPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, m_shadowMapPipelineLayout, nullptr);
        m_shadowMapPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_shadowMapFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(device, m_shadowMapFramebuffer, nullptr);
        m_shadowMapFramebuffer = VK_NULL_HANDLE;
    }
    if (m_causticsSceneDepthFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(device, m_causticsSceneDepthFramebuffer, nullptr);
        m_causticsSceneDepthFramebuffer = VK_NULL_HANDLE;
    }
    if (m_shadowMapRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(device, m_shadowMapRenderPass, nullptr);
        m_shadowMapRenderPass = VK_NULL_HANDLE;
    }

    m_shadowMapDescriptorPool.reset();
    m_shadowMapSetLayout.reset();
    m_shadowMapDescriptorSet = VK_NULL_HANDLE;
    m_shadowMapImage.reset();
    m_causticsSceneDepthImage.reset();
    m_shadowMapSampler.reset();
    m_hasCausticsLightCamera = false;

    if (m_screenSpaceFluidRenderer) {
        m_screenSpaceFluidRenderer->setSceneShadowResources(
            m_sceneShadowUbo ? m_sceneShadowUbo->getBuffer() : VK_NULL_HANDLE,
            sizeof(SceneShadowUbo),
            m_sdfShadowObjectBuffer ? m_sdfShadowObjectBuffer->getBuffer() : VK_NULL_HANDLE,
            m_sdfShadowValueBuffer ? m_sdfShadowValueBuffer->getBuffer() : VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }
    syncLightSpaceCausticsResources();
}

void Application::recreateShadowMapPipeline() {
    if (!m_context || m_shadowMapRenderPass == VK_NULL_HANDLE || !m_shadowMapSetLayout) {
        return;
    }

    VkDevice device = m_context->getDevice();
    m_shadowMapPipeline.reset();
    m_causticsSceneDepthPipeline.reset();
    m_fluidShadowMapPipeline.reset();
    if (m_shadowMapPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, m_shadowMapPipelineLayout, nullptr);
        m_shadowMapPipelineLayout = VK_NULL_HANDLE;
    }

    m_shadowMapPipelineLayout = createShadowMapPipelineLayout(device, m_shadowMapSetLayout->getDescriptorSetLayout());

    PipelineConfigInfo cfg{};
    Pipeline::defaultPipelineConfigInfo(cfg);
    cfg.multisampleInfo.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    cfg.renderPass = m_shadowMapRenderPass;
    cfg.pipelineLayout = m_shadowMapPipelineLayout;
    cfg.bindingDescriptions = {Vertex::getBindingDescription()};
    cfg.attributeDescriptions = {
        VkVertexInputAttributeDescription{
            0,
            0,
            VK_FORMAT_R32G32B32_SFLOAT,
            static_cast<uint32_t>(offsetof(Vertex, position))
        }
    };
    cfg.rasterizationInfo.depthBiasEnable = VK_TRUE;
    cfg.colorBlendAttachment.colorWriteMask = 0;
    cfg.depthStencilInfo.depthTestEnable = VK_TRUE;
    cfg.depthStencilInfo.depthWriteEnable = VK_TRUE;
    cfg.depthStencilInfo.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    cfg.dynamicStateEnables = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
    cfg.dynamicStateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    cfg.dynamicStateInfo.pDynamicStates = cfg.dynamicStateEnables.data();
    cfg.dynamicStateInfo.dynamicStateCount = static_cast<uint32_t>(cfg.dynamicStateEnables.size());

    m_shadowMapPipeline = std::make_unique<Pipeline>(
        *m_context,
        "shaders/shadow/shadow_map.vert.spv",
        "shaders/shadow/shadow_map.frag.spv",
        cfg
    );

    PipelineConfigInfo causticsDepthCfg = cfg;
    causticsDepthCfg.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;

    m_causticsSceneDepthPipeline = std::make_unique<Pipeline>(
        *m_context,
        "shaders/shadow/shadow_map.vert.spv",
        "shaders/shadow/shadow_map.frag.spv",
        causticsDepthCfg
    );

    PipelineConfigInfo fluidCfg{};
    Pipeline::defaultPipelineConfigInfo(fluidCfg);
    fluidCfg.multisampleInfo.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    fluidCfg.renderPass = m_shadowMapRenderPass;
    fluidCfg.pipelineLayout = m_shadowMapPipelineLayout;
    fluidCfg.bindingDescriptions = {
        VkVertexInputBindingDescription{
            0,
            m_fluidShadowParticleStride,
            VK_VERTEX_INPUT_RATE_VERTEX
        }
    };
    fluidCfg.attributeDescriptions = {
        VkVertexInputAttributeDescription{
            0,
            0,
            VK_FORMAT_R32G32B32A32_SFLOAT,
            0
        },
        VkVertexInputAttributeDescription{
            1,
            0,
            VK_FORMAT_R32G32B32A32_SFLOAT,
            static_cast<uint32_t>(sizeof(glm::vec4))
        }
    };
    fluidCfg.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    fluidCfg.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
    fluidCfg.rasterizationInfo.depthBiasEnable = VK_TRUE;
    fluidCfg.colorBlendAttachment.colorWriteMask = 0;
    fluidCfg.depthStencilInfo.depthTestEnable = VK_TRUE;
    fluidCfg.depthStencilInfo.depthWriteEnable = VK_TRUE;
    fluidCfg.depthStencilInfo.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    fluidCfg.dynamicStateEnables = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
    fluidCfg.dynamicStateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    fluidCfg.dynamicStateInfo.pDynamicStates = fluidCfg.dynamicStateEnables.data();
    fluidCfg.dynamicStateInfo.dynamicStateCount = static_cast<uint32_t>(fluidCfg.dynamicStateEnables.size());

    m_fluidShadowMapPipeline = std::make_unique<Pipeline>(
        *m_context,
        "shaders/fluid/particle_shadow.vert.spv",
        "shaders/fluid/particle_shadow.frag.spv",
        fluidCfg
    );
}

void Application::createShadowMapResources(VkFormat depthFormat) {
    destroyShadowMapResources();
    if (!m_context) {
        return;
    }

    VkDevice device = m_context->getDevice();
    const uint32_t resolution = std::max(256u, m_shadowMapResolution);
    const VkExtent2D swapExtent = m_swapChain ? m_swapChain->getExtent() : VkExtent2D{resolution, resolution};
    const VkExtent2D causticsLightExtent{
        std::max(1u, swapExtent.width),
        std::max(1u, swapExtent.height)
    };

    m_shadowMapImage = std::make_unique<Image>(
        *m_context,
        resolution,
        resolution,
        1,
        VK_SAMPLE_COUNT_1_BIT,
        depthFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT
    );
    m_shadowMapImage->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);

    m_causticsSceneDepthImage = std::make_unique<Image>(
        *m_context,
        causticsLightExtent.width,
        causticsLightExtent.height,
        1,
        VK_SAMPLE_COUNT_1_BIT,
        depthFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT
    );
    m_causticsSceneDepthImage->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);

    m_shadowMapSampler = std::make_unique<Sampler>(
        *m_context,
        VK_FILTER_LINEAR,
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        1.0f,
        1
    );

    if (!m_shadowMapPassUbo) {
        m_shadowMapPassUbo = Buffer::createUniformBuffer(*m_context, sizeof(ShadowMapPassUbo));
        m_shadowMapPassUbo->map();
    }

    {
        VkAttachmentDescription depthAttachment{};
        depthAttachment.format = depthFormat;
        depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference depthRef{};
        depthRef.attachment = 0;
        depthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 0;
        subpass.pDepthStencilAttachment = &depthRef;

        std::array<VkSubpassDependency, 2> dependencies{};
        dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[0].dstSubpass = 0;
        dependencies[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        dependencies[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        dependencies[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dependencies[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        dependencies[1].srcSubpass = 0;
        dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[1].srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependencies[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependencies[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        dependencies[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkRenderPassCreateInfo rpInfo{};
        rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpInfo.attachmentCount = 1;
        rpInfo.pAttachments = &depthAttachment;
        rpInfo.subpassCount = 1;
        rpInfo.pSubpasses = &subpass;
        rpInfo.dependencyCount = static_cast<uint32_t>(dependencies.size());
        rpInfo.pDependencies = dependencies.data();

        VK_CHECK(vkCreateRenderPass(device, &rpInfo, nullptr, &m_shadowMapRenderPass));
    }

    {
        VkImageView attachments[] = {m_shadowMapImage->getImageView()};
        VkFramebufferCreateInfo fbInfo{};
        fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbInfo.renderPass = m_shadowMapRenderPass;
        fbInfo.attachmentCount = 1;
        fbInfo.pAttachments = attachments;
        fbInfo.width = resolution;
        fbInfo.height = resolution;
        fbInfo.layers = 1;
        VK_CHECK(vkCreateFramebuffer(device, &fbInfo, nullptr, &m_shadowMapFramebuffer));
    }

    {
        VkImageView attachments[] = {m_causticsSceneDepthImage->getImageView()};
        VkFramebufferCreateInfo fbInfo{};
        fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbInfo.renderPass = m_shadowMapRenderPass;
        fbInfo.attachmentCount = 1;
        fbInfo.pAttachments = attachments;
        fbInfo.width = causticsLightExtent.width;
        fbInfo.height = causticsLightExtent.height;
        fbInfo.layers = 1;
        VK_CHECK(vkCreateFramebuffer(device, &fbInfo, nullptr, &m_causticsSceneDepthFramebuffer));
    }

    m_shadowMapDescriptorPool = DescriptorPool::Builder(*m_context)
        .setMaxSets(1)
        .addPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();

    m_shadowMapSetLayout = DescriptorSetLayout::Builder(*m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();

    VkDescriptorBufferInfo shadowPassInfo{};
    shadowPassInfo.buffer = m_shadowMapPassUbo->getBuffer();
    shadowPassInfo.offset = 0;
    shadowPassInfo.range = sizeof(ShadowMapPassUbo);

    DescriptorWriter(*m_shadowMapSetLayout, *m_shadowMapDescriptorPool)
        .writeBuffer(0, &shadowPassInfo)
        .build(m_shadowMapDescriptorSet);

    recreateShadowMapPipeline();
    syncLightSpaceCausticsResources();
}

void Application::syncLightSpaceCausticsResources() {
    if (m_lightSpaceCausticsRenderer) {
        if (m_causticsSceneDepthImage && m_shadowMapSampler) {
            m_lightSpaceCausticsRenderer->setSceneDepth(
                m_causticsSceneDepthImage->getImageView(),
                m_shadowMapSampler->getSampler(),
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
            );
        } else {
            m_lightSpaceCausticsRenderer->setSceneDepth(
                VK_NULL_HANDLE,
                VK_NULL_HANDLE,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
        }
    }

    if (!m_screenSpaceFluidRenderer || !m_lightSpaceCausticsRenderer) {
        if (m_screenSpaceFluidRenderer) {
            m_screenSpaceFluidRenderer->setCausticsTexture(
                VK_NULL_HANDLE,
                VK_NULL_HANDLE,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
            m_screenSpaceFluidRenderer->setCausticsPhotonBuffers({}, VkExtent2D{});
        }
        return;
    }

    std::vector<VkBuffer> photonBuffers(MAX_FRAMES_IN_FLIGHT, VK_NULL_HANDLE);
    bool anyValid = false;
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        photonBuffers[i] = m_lightSpaceCausticsRenderer->getGeneratedCausticsPhotonBuffer(i);
        anyValid = anyValid || (photonBuffers[i] != VK_NULL_HANDLE);
    }

    m_screenSpaceFluidRenderer->setCausticsTexture(
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    );

    if (anyValid) {
        m_screenSpaceFluidRenderer->setCausticsPhotonBuffers(
            photonBuffers,
            m_lightSpaceCausticsRenderer->getGeneratedCausticsPhotonExtent()
        );
    } else {
        m_screenSpaceFluidRenderer->setCausticsPhotonBuffers({}, VkExtent2D{});
    }
}

void Application::syncLightSpaceCausticsSettings() {
    if (!m_screenSpaceFluidRenderer || !m_lightSpaceCausticsRenderer) {
        return;
    }

    const float mainRaymarchMaxDistance = std::max(m_screenSpaceFluidRenderer->getRaymarchMaxDistance(), 0.01f);
    float lightRaymarchMaxDistance = mainRaymarchMaxDistance;
    uint32_t lightRaymarchSteps = m_screenSpaceFluidRenderer->getRaymarchSteps();
    if (m_hasCausticsLightCamera) {
        const float lightDepthSpan = std::max(m_causticsLightCamera.getFar() - m_causticsLightCamera.getNear(), 0.01f);
        lightRaymarchMaxDistance = std::max(lightDepthSpan, mainRaymarchMaxDistance);
        const float stepScale = std::clamp(lightRaymarchMaxDistance / mainRaymarchMaxDistance, 1.0f, 4.0f);
        lightRaymarchSteps = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::ceil(static_cast<float>(m_screenSpaceFluidRenderer->getRaymarchSteps()) * stepScale)),
            m_screenSpaceFluidRenderer->getRaymarchSteps(),
            256u
        );
    }

    m_lightSpaceCausticsRenderer->setResolutionDivisor(1);
    m_lightSpaceCausticsRenderer->setAdaptiveROIEnabled(false);
    m_lightSpaceCausticsRenderer->setThicknessScale(m_screenSpaceFluidRenderer->getThicknessScale());
    // PBF reference (PositionBasedFluids/src/renderer/caustics.cpp) refracts
    // photons through the PER-PARTICLE-rendered fluid surface, whose
    // per-particle curvature variation is what produces the classic bright
    // caustic curves on the receiver.  Our SSFR surface is a bilateral-filtered
    // depth map: great for smooth main-view shading, but when used as the
    // photon refractor it homogenises the surface normals, so neighbouring
    // photons all refract identically and land as a uniform wash (no focus
    // lines).  Override to a near-unfiltered light-space surface so the
    // photon tracer sees the real per-particle bumps; the 3-iter Gaussian
    // blur downstream in the caustics post-process then smooths the sharp
    // per-photon disc pattern into continuous curves (exactly PBF's design).
    m_lightSpaceCausticsRenderer->setFilterRadius(0u);
    m_lightSpaceCausticsRenderer->setDepthSigma(m_screenSpaceFluidRenderer->getDepthSigma());
    m_lightSpaceCausticsRenderer->setThicknessFilterEnabled(false);
    m_lightSpaceCausticsRenderer->setCausticsEnabled(m_screenSpaceFluidRenderer->isCausticsEnabled());
    m_lightSpaceCausticsRenderer->setSsfrShadingMode(ScreenSpaceFluidRenderer::SsfrShadingMode::Pbf);
    m_lightSpaceCausticsRenderer->setPbfShadingEnabled(true);
    m_lightSpaceCausticsRenderer->setPbfFluidColor(m_screenSpaceFluidRenderer->getPbfFluidColor());
    m_lightSpaceCausticsRenderer->setPbfRefractionIor(m_screenSpaceFluidRenderer->getPbfRefractionIor());
    m_lightSpaceCausticsRenderer->setPbfRefractScale(m_screenSpaceFluidRenderer->getPbfRefractScale());
    m_lightSpaceCausticsRenderer->setPbfAttenScale(m_screenSpaceFluidRenderer->getPbfAttenScale());
    m_lightSpaceCausticsRenderer->setPbfReflectWeight(m_screenSpaceFluidRenderer->getPbfReflectWeight());
    m_lightSpaceCausticsRenderer->setPbfCausticsIntensity(m_screenSpaceFluidRenderer->getPbfCausticsIntensity());
    m_lightSpaceCausticsRenderer->setPbfCausticsPhotonRadius(m_screenSpaceFluidRenderer->getPbfCausticsPhotonRadius());
    m_lightSpaceCausticsRenderer->setPbfDispersionIor(m_screenSpaceFluidRenderer->getPbfDispersionIor());
    m_lightSpaceCausticsRenderer->setRaymarchRefractionEnabled(m_screenSpaceFluidRenderer->isRaymarchRefractionEnabled());
    m_lightSpaceCausticsRenderer->setRaymarchReflectionEnabled(false);
    m_lightSpaceCausticsRenderer->setRaymarchSteps(lightRaymarchSteps);
    m_lightSpaceCausticsRenderer->setRaymarchRefineSteps(m_screenSpaceFluidRenderer->getRaymarchRefineSteps());
    m_lightSpaceCausticsRenderer->setRaymarchMaxDistance(lightRaymarchMaxDistance);
    m_lightSpaceCausticsRenderer->setRaymarchDepthBias(m_screenSpaceFluidRenderer->getRaymarchDepthBias());
    m_lightSpaceCausticsRenderer->setRaymarchStartOffset(m_screenSpaceFluidRenderer->getRaymarchStartOffset());
    m_lightSpaceCausticsRenderer->setSsfrDebugView(0u);
}

void Application::destroyPresentResources() {
    if (!m_context) return;
    VkDevice device = m_context->getDevice();

    m_sceneCopyPipeline.reset();
    m_presentPipeline.reset();

    if (m_presentPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, m_presentPipelineLayout, nullptr);
        m_presentPipelineLayout = VK_NULL_HANDLE;
    }
    m_presentSetLayout.reset();
    m_presentDescriptorPool.reset();
    m_sceneCopyDescriptorSet = VK_NULL_HANDLE;
    m_presentDescriptorSet = VK_NULL_HANDLE;
    m_presentSceneDescriptorSet = VK_NULL_HANDLE;
}

void Application::createPresentResources() {
    destroyPresentResources();
    if (!m_context || !m_swapChain || !m_offscreenFinalColor || !m_offscreenDepth || !m_offscreenSceneDepthCopy || !m_offscreenSampler) return;

    m_presentDescriptorPool = DescriptorPool::Builder(*m_context)
        .setMaxSets(3)
        .addPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 9)
        .addPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .build();

    m_presentSetLayout = DescriptorSetLayout::Builder(*m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .build();

    m_presentPipelineLayout = createPresentPipelineLayout(m_context->getDevice(), m_presentSetLayout->getDescriptorSetLayout());

    {
        PipelineConfigInfo cfg{};
        Pipeline::defaultPipelineConfigInfo(cfg);
        cfg.multisampleInfo.rasterizationSamples = m_swapChain->getMsaaSamples();
        cfg.renderPass = m_swapChain->getRenderPass();
        cfg.pipelineLayout = m_presentPipelineLayout;

        cfg.bindingDescriptions.clear();
        cfg.attributeDescriptions.clear();

        cfg.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        cfg.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
        cfg.depthStencilInfo.depthTestEnable = VK_TRUE;
        cfg.depthStencilInfo.depthWriteEnable = VK_TRUE;
        cfg.depthStencilInfo.depthCompareOp = VK_COMPARE_OP_ALWAYS;

        m_presentPipeline = std::make_unique<Pipeline>(
            *m_context,
            "shaders/postprocess/fullscreen.vert.spv",
            "shaders/postprocess/present_scene.frag.spv",
            cfg
        );
    }

    {
        PipelineConfigInfo cfg{};
        Pipeline::defaultPipelineConfigInfo(cfg);
        cfg.multisampleInfo.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        cfg.renderPass = m_offscreenCompositeRenderPass;
        cfg.pipelineLayout = m_presentPipelineLayout;

        cfg.bindingDescriptions.clear();
        cfg.attributeDescriptions.clear();

        cfg.inputAssemblyInfo.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        cfg.rasterizationInfo.cullMode = VK_CULL_MODE_NONE;
        cfg.depthStencilInfo.depthTestEnable = VK_FALSE;
        cfg.depthStencilInfo.depthWriteEnable = VK_FALSE;

        m_sceneCopyPipeline = std::make_unique<Pipeline>(
            *m_context,
            "shaders/postprocess/fullscreen.vert.spv",
            "shaders/shadow/scene_copy_sdf_shadow.frag.spv",
            cfg
        );
    }

    if (!m_sdfShadowUbo) {
        m_sdfShadowUbo = Buffer::createUniformBuffer(*m_context, sizeof(SdfShadowUbo));
        m_sdfShadowUbo->map();
    }
    if (!m_sceneShadowUbo) {
        m_sceneShadowUbo = Buffer::createUniformBuffer(*m_context, sizeof(SceneShadowUbo));
        m_sceneShadowUbo->map();
    }

    if (m_sdfShadowBuffersDirty || !m_sdfShadowObjectBuffer || !m_sdfShadowValueBuffer) {
        rebuildSdfShadowBuffers();
    }

    updatePresentDescriptorSets();
}

void Application::updatePresentDescriptorSets() {
    if (!m_context || !m_presentSetLayout || !m_presentDescriptorPool || !m_offscreenSampler || !m_offscreenFinalColor || !m_offscreenDepth || !m_offscreenSceneDepthCopy || !m_sceneShadowUbo || !m_sdfShadowObjectBuffer || !m_sdfShadowValueBuffer || !m_shadowMapImage || !m_shadowMapSampler) {
        return;
    }

    VkDescriptorImageInfo finalColorInfo{};
    finalColorInfo.sampler = m_offscreenSampler->getSampler();
    finalColorInfo.imageView = m_offscreenFinalColor->getImageView();
    finalColorInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorImageInfo finalDepthInfo{};
    finalDepthInfo.sampler = m_offscreenSampler->getSampler();
    finalDepthInfo.imageView = m_offscreenDepth->getImageView();
    finalDepthInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorImageInfo sceneColorInfo{};
    sceneColorInfo.sampler = m_offscreenSampler->getSampler();
    sceneColorInfo.imageView = m_offscreenSceneColor ? m_offscreenSceneColor->getImageView() : VK_NULL_HANDLE;
    sceneColorInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorImageInfo sceneDepthCopyInfo{};
    sceneDepthCopyInfo.sampler = m_offscreenSampler->getSampler();
    sceneDepthCopyInfo.imageView = m_offscreenSceneDepthCopy->getImageView();
    sceneDepthCopyInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorBufferInfo shadowUboInfo{};
    shadowUboInfo.buffer = m_sceneShadowUbo->getBuffer();
    shadowUboInfo.offset = 0;
    shadowUboInfo.range = sizeof(SceneShadowUbo);

    VkDescriptorBufferInfo shadowObjectsInfo{};
    shadowObjectsInfo.buffer = m_sdfShadowObjectBuffer->getBuffer();
    shadowObjectsInfo.offset = 0;
    shadowObjectsInfo.range = VK_WHOLE_SIZE;

    VkDescriptorBufferInfo shadowValuesInfo{};
    shadowValuesInfo.buffer = m_sdfShadowValueBuffer->getBuffer();
    shadowValuesInfo.offset = 0;
    shadowValuesInfo.range = VK_WHOLE_SIZE;

    VkDescriptorImageInfo shadowMapInfo{};
    shadowMapInfo.sampler = m_shadowMapSampler->getSampler();
    shadowMapInfo.imageView = m_shadowMapImage->getImageView();
    shadowMapInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    auto writeSet = [&](VkDescriptorSet& set, const VkDescriptorImageInfo& colorInfo, const VkDescriptorImageInfo& depthInfo) {
        DescriptorWriter writer(*m_presentSetLayout, *m_presentDescriptorPool);
        writer
            .writeImage(0, const_cast<VkDescriptorImageInfo*>(&colorInfo))
            .writeImage(1, const_cast<VkDescriptorImageInfo*>(&depthInfo))
            .writeBuffer(2, &shadowUboInfo)
            .writeBuffer(3, &shadowObjectsInfo)
            .writeBuffer(4, &shadowValuesInfo)
            .writeImage(5, &shadowMapInfo);
        if (set == VK_NULL_HANDLE) {
            writer.build(set);
        } else {
            writer.overwrite(set);
        }
    };

    writeSet(m_presentDescriptorSet, finalColorInfo, finalDepthInfo);

    if (sceneColorInfo.imageView != VK_NULL_HANDLE) {
        writeSet(m_presentSceneDescriptorSet, sceneColorInfo, sceneDepthCopyInfo);
        writeSet(m_sceneCopyDescriptorSet, sceneColorInfo, sceneDepthCopyInfo);
    }
}

void Application::rebuildSdfShadowBuffers() {
    if (!m_context) {
        return;
    }

    std::vector<SdfShadowObjectGpu> objects;
    std::vector<float> values;
    objects.reserve(m_sdfEntries.size());

    uint32_t baseOffset = 0u;
    for (const SdfEntry& e : m_sdfEntries) {
        if (!e.model) continue;
        if (!sdfVolumeValid(e.volume)) continue;

        const glm::ivec3 res = e.volume.resolution;
        const size_t valueCount = static_cast<size_t>(std::max(0, res.x)) * static_cast<size_t>(std::max(0, res.y)) * static_cast<size_t>(std::max(0, res.z));
        if (valueCount == 0 || e.volume.values.size() < valueCount) continue;

        SdfShadowObjectGpu obj{};
        obj.worldToLocal = glm::inverse(e.model->getTransform());
        obj.gridMin = glm::vec4(e.volume.gridBoundsMin, 0.0f);
        obj.gridMax = glm::vec4(e.volume.gridBoundsMax, 0.0f);
        obj.cellSize = glm::vec4(e.volume.cellSize, 0.0f);
        obj.resolutionAndBase = glm::uvec4(
            static_cast<uint32_t>(std::max(1, res.x)),
            static_cast<uint32_t>(std::max(1, res.y)),
            static_cast<uint32_t>(std::max(1, res.z)),
            baseOffset
        );
        obj.shadowParams = glm::vec4(
            e.shadow.strength,
            e.shadow.softness,
            e.shadow.normalBias,
            e.shadow.enabled ? 1.0f : 0.0f
        );
        objects.push_back(obj);

        values.insert(values.end(), e.volume.values.begin(), e.volume.values.begin() + static_cast<std::ptrdiff_t>(valueCount));
        baseOffset += static_cast<uint32_t>(valueCount);
    }

    m_sdfShadowObjectCount = static_cast<uint32_t>(objects.size());

    if (objects.empty()) {
        SdfShadowObjectGpu dummy{};
        dummy.worldToLocal = glm::mat4(1.0f);
        dummy.gridMin = glm::vec4(-1.0f);
        dummy.gridMax = glm::vec4(1.0f);
        dummy.cellSize = glm::vec4(1.0f);
        dummy.resolutionAndBase = glm::uvec4(1u, 1u, 1u, 0u);
        dummy.shadowParams = glm::vec4(0.0f, 8.0f, 0.015f, 0.0f);
        objects.push_back(dummy);
        values.push_back(1e6f);
    }

    const VkDeviceSize objectBytes = static_cast<VkDeviceSize>(objects.size() * sizeof(SdfShadowObjectGpu));
    if (!m_sdfShadowObjectBuffer || m_sdfShadowObjectBuffer->getSize() < objectBytes) {
        m_sdfShadowObjectBuffer = std::make_unique<Buffer>(
            *m_context,
            objectBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        );
        m_sdfShadowObjectBuffer->map();
    }
    m_sdfShadowObjectBuffer->copyTo(objects.data(), objectBytes);
    m_sdfShadowObjectBuffer->flush(objectBytes);

    const VkDeviceSize valueBytes = static_cast<VkDeviceSize>(std::max<size_t>(1u, values.size()) * sizeof(float));
    m_sdfShadowValueBuffer = Buffer::createStorageBuffer(*m_context, valueBytes, values.data());

    m_sdfShadowBuffersDirty = false;
    updatePresentDescriptorSets();
    if (m_screenSpaceFluidRenderer) {
        m_screenSpaceFluidRenderer->setSceneShadowResources(
            m_sceneShadowUbo ? m_sceneShadowUbo->getBuffer() : VK_NULL_HANDLE,
            sizeof(SceneShadowUbo),
            m_sdfShadowObjectBuffer ? m_sdfShadowObjectBuffer->getBuffer() : VK_NULL_HANDLE,
            m_sdfShadowValueBuffer ? m_sdfShadowValueBuffer->getBuffer() : VK_NULL_HANDLE,
            m_shadowMapImage ? m_shadowMapImage->getImageView() : VK_NULL_HANDLE,
            m_shadowMapSampler ? m_shadowMapSampler->getSampler() : VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
    }
}

void Application::updateSdfShadowState(const LightsUBO& lights) {
    if (!m_context) {
        return;
    }

    if (!m_sdfShadowUbo) {
        m_sdfShadowUbo = Buffer::createUniformBuffer(*m_context, sizeof(SdfShadowUbo));
        m_sdfShadowUbo->map();
    }

    if (m_sdfShadowBuffersDirty || !m_sdfShadowObjectBuffer || !m_sdfShadowValueBuffer) {
        rebuildSdfShadowBuffers();
    }

    std::vector<SdfShadowObjectGpu> objects;
    objects.reserve(std::max<size_t>(1u, m_sdfEntries.size()));

    uint32_t baseOffset = 0u;
    for (const SdfEntry& e : m_sdfEntries) {
        if (!e.model) continue;
        if (!sdfVolumeValid(e.volume)) continue;

        const glm::ivec3 res = e.volume.resolution;
        const size_t valueCount = static_cast<size_t>(std::max(0, res.x)) * static_cast<size_t>(std::max(0, res.y)) * static_cast<size_t>(std::max(0, res.z));
        if (valueCount == 0 || e.volume.values.size() < valueCount) continue;

        SdfShadowObjectGpu obj{};
        obj.worldToLocal = glm::inverse(e.model->getTransform());
        obj.gridMin = glm::vec4(e.volume.gridBoundsMin, 0.0f);
        obj.gridMax = glm::vec4(e.volume.gridBoundsMax, 0.0f);
        obj.cellSize = glm::vec4(e.volume.cellSize, 0.0f);
        obj.resolutionAndBase = glm::uvec4(
            static_cast<uint32_t>(std::max(1, res.x)),
            static_cast<uint32_t>(std::max(1, res.y)),
            static_cast<uint32_t>(std::max(1, res.z)),
            baseOffset
        );
        obj.shadowParams = glm::vec4(
            e.shadow.strength,
            e.shadow.softness,
            e.shadow.normalBias,
            e.shadow.enabled ? 1.0f : 0.0f
        );
        objects.push_back(obj);
        baseOffset += static_cast<uint32_t>(valueCount);
    }

    if (objects.empty()) {
        SdfShadowObjectGpu dummy{};
        dummy.worldToLocal = glm::mat4(1.0f);
        dummy.gridMin = glm::vec4(-1.0f);
        dummy.gridMax = glm::vec4(1.0f);
        dummy.cellSize = glm::vec4(1.0f);
        dummy.resolutionAndBase = glm::uvec4(1u, 1u, 1u, 0u);
        dummy.shadowParams = glm::vec4(0.0f, 8.0f, 0.015f, 0.0f);
        objects.push_back(dummy);
    }

    const VkDeviceSize objectBytes = static_cast<VkDeviceSize>(objects.size() * sizeof(SdfShadowObjectGpu));
    if (!m_sdfShadowObjectBuffer || m_sdfShadowObjectBuffer->getSize() < objectBytes) {
        m_sdfShadowObjectBuffer = std::make_unique<Buffer>(
            *m_context,
            objectBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        );
        m_sdfShadowObjectBuffer->map();
        updatePresentDescriptorSets();
    }
    m_sdfShadowObjectBuffer->copyTo(objects.data(), objectBytes);
    m_sdfShadowObjectBuffer->flush(objectBytes);

    bool anyModelShadowEnabled = false;
    for (const SdfEntry& e : m_sdfEntries) {
        if (!e.model) continue;
        if (!sdfVolumeValid(e.volume)) continue;
        if (!e.shadow.enabled) continue;
        anyModelShadowEnabled = true;
        break;
    }

    glm::vec3 lightDir(0.0f, 1.0f, 0.0f);
    uint32_t enabled = 0u;
    if (m_sceneShadowMode == SceneShadowMode::Sdf && m_sdfSoftShadowEnabled && anyModelShadowEnabled && m_sdfShadowObjectCount > 0u) {
        const int lightCount = std::clamp(lights.numLights, 0, 8);
        for (int i = 0; i < lightCount; i++) {
            const LightData& light = lights.lights[i];
            if (light.type != 0) continue;
            if (light.intensity <= 1e-6f) continue;
            const glm::vec3 dir = -glm::vec3(light.direction);
            if (glm::dot(dir, dir) <= 1e-8f) continue;
            lightDir = glm::normalize(dir);
            enabled = 1u;
            break;
        }
    }

    SdfShadowUbo ubo{};
    ubo.invView = m_camera.getInverseView();
    ubo.invProj = glm::inverse(m_camera.getProjection());
    ubo.cameraPosAndStrength = glm::vec4(m_camera.getPosition(), enabled != 0u ? 1.0f : 0.0f);
    ubo.lightDirAndMaxDistance = glm::vec4(lightDir, m_sdfSoftShadowMaxDistance);
    ubo.shadowParams0 = glm::vec4(
        m_sdfSoftShadowSoftness,
        m_sdfSoftShadowNormalBias,
        0.75f,
        0.0f
    );
    ubo.shadowParams1 = glm::uvec4(
        m_sdfShadowObjectCount,
        std::max(1u, m_sdfSoftShadowMaxSteps),
        enabled,
        0u
    );

    m_sdfShadowUbo->copyTo(&ubo, sizeof(ubo));
    m_sdfShadowUbo->flush(sizeof(ubo));
}

void Application::updateSceneShadowState(const LightsUBO& lights) {
    if (!m_context) {
        return;
    }

    if (!m_sceneShadowUbo) {
        m_sceneShadowUbo = Buffer::createUniformBuffer(*m_context, sizeof(SceneShadowUbo));
        m_sceneShadowUbo->map();
    }
    if (!m_shadowMapPassUbo) {
        m_shadowMapPassUbo = Buffer::createUniformBuffer(*m_context, sizeof(ShadowMapPassUbo));
        m_shadowMapPassUbo->map();
    }

    bool anyModelShadowEnabled = false;
    for (const SdfEntry& e : m_sdfEntries) {
        if (!e.model) continue;
        if (!sdfVolumeValid(e.volume)) continue;
        if (!e.shadow.enabled) continue;
        anyModelShadowEnabled = true;
        break;
    }

    glm::vec3 lightDir(0.0f, 1.0f, 0.0f);
    uint32_t hasDirectionalLight = 0u;
    const int lightCount = std::clamp(lights.numLights, 0, 8);
    for (int i = 0; i < lightCount; i++) {
        const LightData& light = lights.lights[i];
        if (light.type != 0) continue;
        if (light.intensity <= 1e-6f) continue;
        const glm::vec3 dir = -glm::vec3(light.direction);
        if (glm::dot(dir, dir) <= 1e-8f) continue;
        lightDir = glm::normalize(dir);
        hasDirectionalLight = 1u;
        break;
    }

    SceneShadowUbo ubo{};
    ubo.invView = m_camera.getInverseView();
    ubo.invProj = glm::inverse(m_camera.getProjection());
    ubo.cameraPosAndStrength = glm::vec4(m_camera.getPosition(), m_sceneShadowStrength);
    ubo.lightDirAndMaxDistance = glm::vec4(lightDir, m_sdfSoftShadowMaxDistance);
    ubo.shadowParams0 = glm::vec4(
        m_sdfSoftShadowSoftness,
        m_sdfSoftShadowNormalBias,
        0.75f,
        0.0f
    );
    ubo.shadowParams1 = glm::uvec4(
        m_sdfShadowObjectCount,
        std::max(1u, m_sdfSoftShadowMaxSteps),
        0u,
        static_cast<uint32_t>(m_sceneShadowMode)
    );
    ubo.shadowMapParams0 = glm::vec4(
        m_shadowMapDepthBias,
        m_shadowMapNormalBiasScale,
        m_shadowMapPcfRadius,
        m_shadowMapLightSize
    );
    ubo.shadowMapParams1 = glm::vec4(
        m_shadowMapPcssBlockerRadius,
        m_shadowMapPcssMaxFilterRadius,
        static_cast<float>(std::max(1u, m_shadowMapResolution)),
        0.0f
    );
    ubo.shadowMapParams2 = glm::uvec4(
        std::max(1u, m_shadowMapPcfSamples),
        std::max(1u, m_shadowMapPcssBlockerSamples),
        std::max(1u, m_shadowMapPcssFilterSamples),
        0u
    );

    const bool sdfModeEnabled =
        m_sceneShadowMode == SceneShadowMode::Sdf &&
        m_sdfSoftShadowEnabled &&
        anyModelShadowEnabled &&
        m_sdfShadowObjectCount > 0u &&
        hasDirectionalLight != 0u;

    const bool shadowMapModeEnabled =
        (m_sceneShadowMode == SceneShadowMode::Pcf || m_sceneShadowMode == SceneShadowMode::Pcss) &&
        hasDirectionalLight != 0u &&
        m_scene &&
        !m_scene->getModels().empty();
    const bool causticsLightSpaceEnabled =
        hasDirectionalLight != 0u &&
        m_scene &&
        !m_scene->getModels().empty();

    float fluidShadowRadius = 0.0f;
    BoundingBox fluidBounds;
    bool hasFluidBounds = false;
    if (m_simulationPipeline) {
        const SimulationSettings& settings = m_simulationPipeline->settings();
        if (settings.enabled && settings.type == SimulationType::Fluid) {
            const FluidParams& fluidParams = m_simulationPipeline->fluid().getParams();
            fluidShadowRadius = std::max(1e-6f, m_overrideFluidRenderRadius ? m_fluidRenderRadius : fluidParams.particleRadius);
            const glm::vec3 boundsMin = glm::min(fluidParams.boundsMin, fluidParams.boundsMax) - glm::vec3(fluidShadowRadius * 2.0f);
            const glm::vec3 boundsMax = glm::max(fluidParams.boundsMin, fluidParams.boundsMax) + glm::vec3(fluidShadowRadius * 2.0f);
            fluidBounds.min = boundsMin;
            fluidBounds.max = boundsMax;
            hasFluidBounds = boundingBoxValid(fluidBounds);
        }
    }

    ShadowMapPassUbo passUbo{};
    passUbo.fluidParticleShadowParams = glm::vec4(
        static_cast<float>(std::max(1u, m_shadowMapResolution)),
        fluidShadowRadius,
        1.0f,
        0.0f
    );
    m_hasCausticsLightCamera = false;

    if (causticsLightSpaceEnabled) {
        BoundingBox sceneBounds = computeSceneWorldBounds(m_scene.get());
        if (hasFluidBounds) {
            if (boundingBoxValid(sceneBounds)) {
                sceneBounds.extend(fluidBounds);
            } else {
                sceneBounds = fluidBounds;
            }
        }
        if (boundingBoxValid(sceneBounds)) {
            const glm::vec3 center = sceneBounds.getCenter();
            const glm::vec3 extent = glm::max(sceneBounds.getExtent(), glm::vec3(0.5f));
            const float radius = std::max(glm::length(extent) * 0.5f, 1.0f);
            const glm::vec3 up = (std::abs(lightDir.y) < 0.95f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
            const glm::vec3 lightPos = center + lightDir * (radius * 2.5f);

            Camera lightCamera;
            lightCamera.setViewTarget(lightPos, center, up);

            float minX = std::numeric_limits<float>::max();
            float minY = std::numeric_limits<float>::max();
            float minZ = std::numeric_limits<float>::max();
            float maxX = std::numeric_limits<float>::lowest();
            float maxY = std::numeric_limits<float>::lowest();
            float maxZ = std::numeric_limits<float>::lowest();

            const glm::vec3 corners[8] = {
                {sceneBounds.min.x, sceneBounds.min.y, sceneBounds.min.z},
                {sceneBounds.max.x, sceneBounds.min.y, sceneBounds.min.z},
                {sceneBounds.min.x, sceneBounds.max.y, sceneBounds.min.z},
                {sceneBounds.max.x, sceneBounds.max.y, sceneBounds.min.z},
                {sceneBounds.min.x, sceneBounds.min.y, sceneBounds.max.z},
                {sceneBounds.max.x, sceneBounds.min.y, sceneBounds.max.z},
                {sceneBounds.min.x, sceneBounds.max.y, sceneBounds.max.z},
                {sceneBounds.max.x, sceneBounds.max.y, sceneBounds.max.z},
            };
            for (const glm::vec3& c : corners) {
                glm::vec3 p = glm::vec3(lightCamera.getView() * glm::vec4(c, 1.0f));
                minX = std::min(minX, p.x);
                minY = std::min(minY, p.y);
                minZ = std::min(minZ, p.z);
                maxX = std::max(maxX, p.x);
                maxY = std::max(maxY, p.y);
                maxZ = std::max(maxZ, p.z);
            }

            const float marginXY = std::max(0.5f, radius * 0.15f);
            const float marginZ = std::max(1.0f, radius * 1.5f);
            lightCamera.setOrthographicProjection(
                minX - marginXY,
                maxX + marginXY,
                maxY + marginXY,
                minY - marginXY,
                std::max(0.01f, minZ - marginZ),
                std::max(std::max(0.02f, minZ - marginZ) + 0.1f, maxZ + marginZ)
            );

            ubo.lightViewProj = lightCamera.getProjection() * lightCamera.getView();
            passUbo.lightViewProj = ubo.lightViewProj;
            passUbo.lightView = lightCamera.getView();
            passUbo.lightProj = lightCamera.getProjection();
            m_causticsLightCamera = lightCamera;
            m_hasCausticsLightCamera = true;

            ubo.shadowParams1.z = 1u;
        }
    } else if (sdfModeEnabled) {
        ubo.shadowParams1.z = 1u;
    }

    m_shadowMapPassUbo->copyTo(&passUbo, sizeof(passUbo));
    m_shadowMapPassUbo->flush(sizeof(passUbo));

    m_sceneShadowUbo->copyTo(&ubo, sizeof(ubo));
    m_sceneShadowUbo->flush(sizeof(ubo));
}

void Application::renderImGui() {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    static bool showClothBoundsOverlay = true;
    static bool showFluidBoundsOverlay = false;
    static bool showModelPhysicsBoundsOverlay = false;
    static bool showViewSphere = true;
    static float fovDeg = 45.0f;
    static float nearPlane = 0.1f;
    static float farPlane = 300.0f;

    float menuBarHeight = 0.0f;
    if (ImGui::BeginMainMenuBar()) {
        menuBarHeight = ImGui::GetWindowSize().y;

        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("Load Model...")) {
                openFileBrowser(FileBrowserMode::Model, [this](const std::string& fullPath) {
                    strncpy(m_modelPathInput, fullPath.c_str(), sizeof(m_modelPathInput) - 1);
                    m_modelPathInput[sizeof(m_modelPathInput) - 1] = '\0';
                    queueModelLoad(fullPath);
                });
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Save Settings")) {
                saveUserSettings();
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Scenes")) {
            if (ImGui::MenuItem("Scene 2 - River Environment")) {
                queueScene2PresetLoad();
            }
            if (ImGui::MenuItem("Import Scene JSON...")) {
                openFileBrowser(FileBrowserMode::ScenePreset, [this](const std::string& fullPath) {
                    queueScenePresetLoad(fullPath);
                });
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("View")) {
            ImGui::MenuItem("Main Panel", nullptr, &m_showMainPanel);
            ImGui::MenuItem("Models", nullptr, &m_showModelStatePanel);
            ImGui::MenuItem("Inspector", nullptr, &m_showInspectorPanel);
            ImGui::MenuItem("Model Physics", nullptr, &m_showModelPhysicsPanel);
            ImGui::Separator();
            ImGui::MenuItem("Cloth Bounds Overlay", nullptr, &showClothBoundsOverlay);
            ImGui::MenuItem("Fluid Bounds Overlay", nullptr, &showFluidBoundsOverlay);
            ImGui::MenuItem("Model Physics Bounds Overlay", nullptr, &showModelPhysicsBoundsOverlay);
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Layout")) {
            if (ImGui::MenuItem("Reset Layout")) {
                m_showMainPanel = true;
                m_showModelStatePanel = true;
                m_showInspectorPanel = true;
                m_mainPanelWidth = 420.0f;
                m_inspectorWidth = 360.0f;
                m_modelStateHeight = 220.0f;
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Camera")) {
            bool viewChanged = false;

            glm::vec3 target = m_cameraController.getTarget();
            if (ImGui::DragFloat3("Target", glm::value_ptr(target), 0.05f)) {
                m_cameraController.setTarget(target);
                viewChanged = true;
            }

            glm::vec3 pos = m_cameraController.getPosition();
            if (ImGui::DragFloat3("Position", glm::value_ptr(pos), 0.05f)) {
                m_cameraController.setPosition(pos);
                viewChanged = true;
            }

            float distance = m_cameraController.getDistance();
            if (ImGui::SliderFloat("Distance", &distance, 0.1f, 1000.0f, "%.2f", ImGuiSliderFlags_Logarithmic)) {
                m_cameraController.setDistance(distance);
                viewChanged = true;
            }

            float yaw = m_cameraController.getYaw();
            float pitch = m_cameraController.getPitch();
            if (ImGui::DragFloat("Yaw (deg)", &yaw, 0.2f, -3600.0f, 3600.0f, "%.2f")) {
                m_cameraController.setRotation(yaw, pitch);
                viewChanged = true;
            }
            if (ImGui::DragFloat("Pitch (deg)", &pitch, 0.2f, -89.0f, 89.0f, "%.2f")) {
                m_cameraController.setRotation(yaw, pitch);
                viewChanged = true;
            }

            ImGui::Separator();

            if (ImGui::MenuItem("Front")) {
                m_cameraController.setRotation(0.0f, 0.0f);
                viewChanged = true;
            }
            if (ImGui::MenuItem("Back")) {
                m_cameraController.setRotation(180.0f, 0.0f);
                viewChanged = true;
            }
            if (ImGui::MenuItem("Left")) {
                m_cameraController.setRotation(-90.0f, 0.0f);
                viewChanged = true;
            }
            if (ImGui::MenuItem("Right")) {
                m_cameraController.setRotation(90.0f, 0.0f);
                viewChanged = true;
            }
            if (ImGui::MenuItem("Top")) {
                m_cameraController.setRotation(0.0f, 89.0f);
                viewChanged = true;
            }
            if (ImGui::MenuItem("Bottom")) {
                m_cameraController.setRotation(0.0f, -89.0f);
                viewChanged = true;
            }
            if (ImGui::MenuItem("Iso")) {
                m_cameraController.setRotation(45.0f, 35.264f);
                viewChanged = true;
            }

            if (viewChanged) {
                m_cameraController.update(m_camera);
            }

            ImGui::Separator();
            ImGui::MenuItem("View Sphere", nullptr, &showViewSphere);

            ImGui::Separator();
            ImGui::TextDisabled("Controls");
            if (ImGui::MenuItem("Force Fly (ignore selection)", nullptr, &m_moveMode)) {
                // Persist immediately so the choice survives a restart.
                saveUserSettings();
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Default (off): with no model selected, WASD/QE fly\n"
                    "the camera; with a model selected, G/R/S open the\n"
                    "scale/translate/rotate modal and WASD needs Alt or\n"
                    "RMB to fly.\n"
                    "On: WASD/QE always fly and G/R/S never open modal,\n"
                    "even while a model is selected.");
            }
            ImGui::SliderFloat("Move Speed", &m_cameraMoveSpeedMul, 0.1f, 10.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
            const bool moveSpeedCommitted = ImGui::IsItemDeactivatedAfterEdit();
            ImGui::SliderFloat("Rotation Speed", &m_cameraLookSpeedMul, 0.1f, 5.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
            const bool lookSpeedCommitted = ImGui::IsItemDeactivatedAfterEdit();
            if (moveSpeedCommitted || lookSpeedCommitted) {
                // Save only after the slider drag ends, not every frame,
                // to avoid thrashing the settings file during a drag.
                saveUserSettings();
            }
            if (ImGui::MenuItem("Reset Speeds")) {
                m_cameraMoveSpeedMul = 1.0f;
                m_cameraLookSpeedMul = 1.0f;
                saveUserSettings();
            }

            ImGui::EndMenu();
        }

        ImGui::EndMainMenuBar();
    }

    auto addPrimitive = [&](PrimitiveType type) {
        try {
            PrimitiveParams params;
            switch (type) {
                case PrimitiveType::Cube:
                    params.size = glm::vec3(1.0f);
                    break;
                case PrimitiveType::Plane:
                    params.size = glm::vec3(2.0f, 0.0f, 2.0f);
                    break;
                case PrimitiveType::Cloth: {
                    params.size = glm::vec3(2.0f, 0.0f, 2.0f);
                    if (m_simulationPipeline) {
                        const ClothParams clothParams = m_simulationPipeline->cloth().getParams();
                        params.slices = std::max(2, clothParams.width);
                        params.stacks = std::max(2, clothParams.height);
                    } else {
                        params.slices = 32;
                        params.stacks = 32;
                    }
                    break;
                }
                case PrimitiveType::Sphere:
                    params.radius = 1.0f;
                    params.slices = 32;
                    params.stacks = 16;
                    break;
                case PrimitiveType::Ellipsoid:
                    params.radii = glm::vec3(1.0f, 0.75f, 1.25f);
                    params.slices = 32;
                    params.stacks = 16;
                    break;
                case PrimitiveType::Cylinder:
                    params.radius = 1.0f;
                    params.height = 2.0f;
                    params.slices = 32;
                    params.stacks = 1;
                    break;
                case PrimitiveType::Cone:
                    params.radius = 1.0f;
                    params.height = 2.0f;
                    params.slices = 32;
                    params.stacks = 1;
                    break;
                case PrimitiveType::RandomConvex: {
                    static uint32_t s_seed = 1;
                    params.vertexCount = 24;
                    params.seed = s_seed++;
                    params.jitter = 0.25f;
                    break;
                }
            }

            auto model = Model::createPrimitive(*m_context, type, params);
            Model* ptr = m_scene->addModel(std::move(model));
            if (!ptr) return;

            m_selectedModel = ptr;
            m_selectedModelIndex = static_cast<int>(m_scene->getModels().size()) - 1;

            ModelTransformState st{};
            st.translation = glm::vec3(static_cast<float>(m_selectedModelIndex) * 2.5f, 0.0f, 0.0f);
            st.rotationDeg = glm::vec3(0.0f);
            st.scale = 1.0f;
            m_modelTransforms[ptr] = st;

            glm::mat4 transform{1.0f};
            transform = glm::translate(transform, st.translation);
            transform = glm::scale(transform, glm::vec3(st.scale));
            ptr->setTransform(transform);

            m_primitiveStates[ptr] = PrimitiveState{type, params};
            rebuildRayTracingScene();
        } catch (const std::exception& e) {
            std::cerr << "Failed to create primitive: " << e.what() << std::endl;
        }
    };

    if (m_openSceneContextMenu) {
        ImGui::SetNextWindowPos(ImVec2(static_cast<float>(m_sceneContextMenuX), static_cast<float>(m_sceneContextMenuY)), ImGuiCond_Always);
        ImGui::OpenPopup("SceneContextMenu");
        m_openSceneContextMenu = false;
    }
    if (ImGui::BeginPopup("SceneContextMenu")) {
        if (ImGui::BeginMenu("Add Primitive")) {
            if (ImGui::MenuItem("Cube")) addPrimitive(PrimitiveType::Cube);
            if (ImGui::MenuItem("Sphere")) addPrimitive(PrimitiveType::Sphere);
            if (ImGui::MenuItem("Ellipsoid")) addPrimitive(PrimitiveType::Ellipsoid);
            if (ImGui::MenuItem("Plane")) addPrimitive(PrimitiveType::Plane);
            if (ImGui::MenuItem("Cloth")) addPrimitive(PrimitiveType::Cloth);
            ImGui::Separator();
            if (ImGui::MenuItem("Cylinder")) addPrimitive(PrimitiveType::Cylinder);
            if (ImGui::MenuItem("Cone")) addPrimitive(PrimitiveType::Cone);
            if (ImGui::MenuItem("Random Convex")) addPrimitive(PrimitiveType::RandomConvex);
            ImGui::EndMenu();
        }

        const bool canAddLight = m_scene && (m_scene->getLights().size() < 8);
        if (ImGui::BeginMenu("Add Light", canAddLight)) {
            if (ImGui::MenuItem("Point")) {
                Light newLight;
                newLight.type = Light::Type::Point;
                newLight.position = glm::vec3(2.0f, 2.0f, 2.0f);
                newLight.color = glm::vec3(1.0f);
                newLight.intensity = 5.0f;
                newLight.range = 10.0f;
                newLight.enabled = true;
                m_scene->addLight(newLight);
            }
            if (ImGui::MenuItem("Directional")) {
                Light newLight;
                newLight.type = Light::Type::Directional;
                newLight.direction = glm::normalize(glm::vec3(-0.5f, -1.0f, -0.3f));
                newLight.color = glm::vec3(1.0f, 0.95f, 0.9f);
                newLight.intensity = 5.0f;
                newLight.enabled = true;
                m_scene->addLight(newLight);
            }
            if (ImGui::MenuItem("Spot")) {
                Light newLight;
                newLight.type = Light::Type::Spot;
                newLight.position = glm::vec3(2.0f, 2.0f, 2.0f);
                newLight.direction = glm::normalize(glm::vec3(-1.0f, -1.0f, -1.0f));
                newLight.color = glm::vec3(1.0f);
                newLight.intensity = 5.0f;
                newLight.range = 10.0f;
                newLight.innerConeAngle = glm::radians(30.0f);
                newLight.outerConeAngle = glm::radians(45.0f);
                newLight.enabled = true;
                m_scene->addLight(newLight);
            }
            ImGui::EndMenu();
        }
        ImGui::EndPopup();
    }

    {
        ImGuiIO& io = ImGui::GetIO();
        const bool showRightPanels = (m_showModelStatePanel || m_showInspectorPanel);
        const float viewportMinW = 240.0f;
        const float rightMinW = showRightPanels ? 220.0f : 0.0f;
        float leftWidth = std::max(260.0f, m_mainPanelWidth);
        float rightWidth = std::max(220.0f, m_inspectorWidth);
        const float availH = std::max(1.0f, io.DisplaySize.y - menuBarHeight);

        const float modelStateMinH = 120.0f;
        const float inspectorMinH = 160.0f;
        const float panelSplitterH = (m_showModelStatePanel && m_showInspectorPanel) ? 8.0f : 0.0f;

        float modelStateH = 0.0f;
        if (m_showModelStatePanel) {
            if (m_showInspectorPanel) {
                modelStateH = std::clamp(m_modelStateHeight, modelStateMinH, std::max(modelStateMinH, availH - inspectorMinH));
            } else {
                modelStateH = availH;
            }
        }

        if (m_scene) {
            const auto& models = m_scene->getModels();
            if (models.empty()) {
                m_selectedModelIndex = -1;
                m_selectedModel = nullptr;
            } else {
                if (m_selectedModelIndex < 0 || m_selectedModelIndex >= static_cast<int>(models.size())) {
                    m_selectedModelIndex = 0;
                    m_selectedMaterialIndex = 0;
                }
                m_selectedModel = models[static_cast<size_t>(m_selectedModelIndex)].get();
                if (m_selectedModel) {
                    m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});
                }
            }
        }

        if (m_showMainPanel) {
            ImGui::SetNextWindowPos(ImVec2(0.0f, menuBarHeight), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(leftWidth, availH), ImGuiCond_Always);
            ImGui::SetNextWindowSizeConstraints(
                ImVec2(260.0f, availH),
                ImVec2(std::max(260.0f, io.DisplaySize.x - rightMinW - viewportMinW), availH)
            );
            ImGui::Begin("VulkanGraphicsLab", nullptr, ImGuiWindowFlags_NoMove);
            {
                const float w = std::max(260.0f, ImGui::GetWindowSize().x);
                leftWidth = w;
                m_mainPanelWidth = w;
            }
        
        ImGui::Text("FPS: %.1f", 1.0f / m_deltaTime);
        ImGui::Text("Frame Time: %.3f ms", m_deltaTime * 1000.0f);
        if (m_cpuProfilerHasValidData && ImGui::TreeNode("CPU Frame Breakdown")) {
            static constexpr const char* kCpuProfileIntervalNames[] = {
                "Scene Preset",
                "Frame Update",
                "Fence Wait",
                "GPU Readback",
                "Acquire",
                "Image Fence Wait",
                "Pending Resources",
                "Command Record",
                "Queue Submit",
                "Queue Present",
                "Startup Work"
            };
            ImGui::Text("Total: %.3f ms", m_cpuProfileTotalMs);
            for (size_t i = 0; i < m_cpuProfileIntervalMs.size(); ++i) {
                ImGui::Text("%s: %.3f ms", kCpuProfileIntervalNames[i], m_cpuProfileIntervalMs[i]);
            }
            ImGui::TreePop();
        }
        if (m_recordCpuProfilerHasValidData && ImGui::TreeNode("Record CPU Breakdown")) {
            static constexpr const char* kRecordCpuProfileIntervalNames[] = {
                "Simulation",
                "Fluid Prepass",
                "Shadow Depth",
                "Light Caustics",
                "Mirror Reflection",
                "Nanite Prepare",
                "Main Scene",
                "Depth Copy",
                "Composite",
                "Present UI",
                "End Command Buffer"
            };
            ImGui::Text("Total: %.3f ms", m_recordCpuProfileTotalMs);
            for (size_t i = 0; i < m_recordCpuProfileIntervalMs.size(); ++i) {
                ImGui::Text("%s: %.3f ms", kRecordCpuProfileIntervalNames[i], m_recordCpuProfileIntervalMs[i]);
            }
            ImGui::TreePop();
        }
        if (m_gpuProfilerSupported) {
            ImGui::Text("GPU Frame: %s", m_gpuProfilerHasValidData ? "valid" : "warming up");
            if (m_gpuProfilerHasValidData && ImGui::TreeNode("GPU Pass Timings")) {
                static constexpr const char* kGpuProfileIntervalNames[] = {
                    "Simulation",
                    "Fluid Prepass",
                    "Shadow Depth",
                    "Light Caustics",
                    "Mirror Reflection",
                    "Nanite Prepare",
                    "Main Scene",
                    "Depth Copy",
                    "Composite Scene Copy",
                    "Composite Fluid/MC",
                    "Composite Particles",
                    "Composite Glass",
                    "Composite End",
                    "Present UI"
                };
                ImGui::Text("Total: %.3f ms", m_gpuProfileTotalMs);
                for (size_t i = 0; i < m_gpuProfileIntervalMs.size(); ++i) {
                    ImGui::Text("%s: %.3f ms", kGpuProfileIntervalNames[i], m_gpuProfileIntervalMs[i]);
                }
                ImGui::TreePop();
            }
        }
        
        ImGui::Separator();

        auto drawFluidRenderControls = [&]() {
            if (m_fluidRenderMode == FluidRenderMode::SSFR_Clear) {
                m_fluidRenderMode = FluidRenderMode::SSFR;
            }

            static const char* renderModes[] = {
                "Point Sprites",
                "SSFR",
                "Marching Cubes"
            };
            static const FluidRenderMode renderModeMap[] = {
                FluidRenderMode::PointSprites,
                FluidRenderMode::SSFR,
                FluidRenderMode::MarchingCubesSoftRT
            };

            int mode = 1;
            for (int i = 0; i < 3; i++) {
                if (m_fluidRenderMode == renderModeMap[i]) {
                    mode = i;
                    break;
                }
            }

            if (ImGui::Combo("Fluid Render", &mode, renderModes, 3)) {
                mode = std::clamp(mode, 0, 2);
                m_fluidRenderMode = renderModeMap[mode];
            }

            if (m_fluidRenderMode == FluidRenderMode::MarchingCubesSoftRT) {
                ImGui::Text("Marching Cubes");
            }
            if ((m_fluidRenderMode == FluidRenderMode::SSFR) && m_screenSpaceFluidRenderer == nullptr) {
                ImGui::Text("SSFR renderer not available");
            }

            if (m_fluidRenderMode == FluidRenderMode::PointSprites) {
                if (m_fluidParticleRenderer) {
                    ImGui::ColorEdit4("PS Fluid Color##fluid", glm::value_ptr(m_pointSpriteFluidColor));

                    float amb = m_fluidParticleRenderer->getSphereAmbient();
                    if (ImGui::DragFloat("PS Ambient##fluid", &amb, 0.01f, 0.0f, 4.0f, "%.3f")) {
                        m_fluidParticleRenderer->setSphereAmbient(amb);
                        if (m_internalFluidParticleRenderer) {
                            m_internalFluidParticleRenderer->setSphereAmbient(amb);
                        }
                    }

                    float sp = m_fluidParticleRenderer->getSphereSpecPower();
                    float si = m_fluidParticleRenderer->getSphereSpecIntensity();
                    bool changed = false;
                    changed |= ImGui::DragFloat("PS Spec Power##fluid", &sp, 1.0f, 1.0f, 256.0f, "%.0f");
                    changed |= ImGui::DragFloat("PS Spec Intensity##fluid", &si, 0.01f, 0.0f, 8.0f, "%.3f");
                    if (changed) {
                        m_fluidParticleRenderer->setSphereSpecular(sp, si);
                        if (m_internalFluidParticleRenderer) {
                            m_internalFluidParticleRenderer->setSphereSpecular(sp, si);
                        }
                    }
                }
            }

            if (m_fluidRenderMode == FluidRenderMode::MarchingCubesSoftRT) {
                static const char* mcGridItems[] = { "64^3", "96^3", "128^3", "160^3", "192^3" };
                int mcIdx = 0;
                if (m_mcGridResolution == 96) mcIdx = 1;
                if (m_mcGridResolution == 128) mcIdx = 2;
                if (m_mcGridResolution == 160) mcIdx = 3;
                if (m_mcGridResolution == 192) mcIdx = 4;
                if (ImGui::Combo("MC Grid Res##mc", &mcIdx, mcGridItems, 5)) {
                    const uint32_t values[] = {64u, 96u, 128u, 160u, 192u};
                    m_mcGridResolution = values[std::clamp(mcIdx, 0, 4)];

                }

                static const char* mcQualityItems[] = { "High", "Medium", "Low" };
                int mcQualityIdx = static_cast<int>(std::clamp(m_mcCompositeQuality, 0u, 2u));
                if (ImGui::Combo("MC Composite Quality##mc", &mcQualityIdx, mcQualityItems, 3)) {
                    m_mcCompositeQuality = static_cast<uint32_t>(std::clamp(mcQualityIdx, 0, 2));
                }

                ImGui::Checkbox("MC Auto Iso##mc", &m_mcAutoIso);
                ImGui::BeginDisabled(!m_mcAutoIso);
                ImGui::DragFloat("MC Auto Factor##mc", &m_mcAutoIsoFactor, 0.01f, 0.0f, 1.0f, "%.3f");
                ImGui::DragFloat("MC Auto Smooth##mc", &m_mcAutoIsoSmoothing, 0.01f, 0.0f, 1.0f, "%.3f");
                ImGui::Text("MC Density Max: %.3f", m_mcLastMaxDensity);
                ImGui::Text("MC Auto Iso: %.3f", m_mcAutoIsoValue);
                ImGui::EndDisabled();

                ImGui::BeginDisabled(m_mcAutoIso);
                ImGui::DragFloat("MC IsoValue##mc", &m_mcIsoValue, 0.01f, 0.0f, 2.0f, "%.3f");
                ImGui::EndDisabled();
            }

            const float simRadius = [&]() {
                if (m_simulationPipeline) {
                    const SimulationSettings& settings = m_simulationPipeline->settings();
                    if (settings.type == SimulationType::Fluid) {
                        return std::max(1e-6f, m_simulationPipeline->fluid().getParams().particleRadius);
                    }
                }
                return std::max(1e-6f, m_fluidRenderRadius);
            }();

            if (!m_overrideFluidRenderRadius) {
                m_fluidRenderRadius = simRadius;
            }
            if (ImGui::Checkbox("Override Render Radius##ssfr", &m_overrideFluidRenderRadius)) {
                if (m_overrideFluidRenderRadius) {
                    m_fluidRenderRadius = simRadius;
                }
            }
            ImGui::BeginDisabled(!m_overrideFluidRenderRadius);
            ImGui::DragFloat("Render Radius##ssfr", &m_fluidRenderRadius, 0.0005f, 0.0001f, 1.0f, "%.4f");
            ImGui::EndDisabled();

            if (m_screenSpaceFluidRenderer) {
                ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                if (ImGui::CollapsingHeader("SSFR Settings##ssfr_settings")) {
                    const bool uiEnableSSFR = (m_fluidRenderMode == FluidRenderMode::SSFR);
                    ImGui::BeginDisabled(!uiEnableSSFR);

                    float ssfrThicknessScale = m_screenSpaceFluidRenderer->getThicknessScale();
                    if (ImGui::DragFloat("Thickness Scale##ssfr", &ssfrThicknessScale, 1.0f, 0.0f, 1000.0f, "%.1f")) {
                        m_screenSpaceFluidRenderer->setThicknessScale(ssfrThicknessScale);
                    }

                    int ssfrResDiv = static_cast<int>(m_screenSpaceFluidRenderer->getResolutionDivisor());
                    bool autoSsfr = m_autoSsfrResolutionDivisor;
                    if (ImGui::Checkbox("Auto SSFR Resolution##ssfr", &autoSsfr)) {
                        m_autoSsfrResolutionDivisor = autoSsfr;
                        if (m_autoSsfrResolutionDivisor) {
                            updateAutoPerformanceSettings();
                        }
                    }

                    ImGui::BeginDisabled(m_autoSsfrResolutionDivisor);
                    if (ImGui::SliderInt("SSFR Resolution Div##ssfr", &ssfrResDiv, 1, 4)) {
                        if (ssfrResDiv != 1 && ssfrResDiv != 2 && ssfrResDiv != 4) {
                            ssfrResDiv = (ssfrResDiv <= 2) ? 2 : 4;
                        }
                        m_pendingSsfrResolutionDivisor = static_cast<uint32_t>(ssfrResDiv);
                        m_pendingSsfrResolutionDivisorUpdate = true;
                    }
                    ImGui::EndDisabled();

                    ScreenSpaceFluidRenderer::SsfrShadingMode ssfrMode = m_screenSpaceFluidRenderer->getSsfrShadingMode();

                    bool ssfrThicknessFilter = m_screenSpaceFluidRenderer->isThicknessFilterEnabled();
                    ImGui::BeginDisabled(ssfrMode == ScreenSpaceFluidRenderer::SsfrShadingMode::GlassWater);
                    if (ImGui::Checkbox("Thickness Filter##ssfr", &ssfrThicknessFilter)) {
                        m_pendingSsfrThicknessFilterEnabled = ssfrThicknessFilter;
                        m_pendingSsfrThicknessFilterUpdate = true;
                    }
                    ImGui::EndDisabled();

                    bool ssfrAdaptiveROI = m_screenSpaceFluidRenderer->isAdaptiveROIEnabled();
                    if (ImGui::Checkbox("Adaptive ROI##ssfr", &ssfrAdaptiveROI)) {
                        m_screenSpaceFluidRenderer->setAdaptiveROIEnabled(ssfrAdaptiveROI);
                    }

                    ImGui::Separator();

                    int ssfrFilterRadius = static_cast<int>(m_screenSpaceFluidRenderer->getFilterRadius());
                    if (ImGui::DragInt("Filter Radius##ssfr", &ssfrFilterRadius, 1.0f, 0, 64)) {
                        ssfrFilterRadius = std::max(0, ssfrFilterRadius);
                        m_screenSpaceFluidRenderer->setFilterRadius(static_cast<uint32_t>(ssfrFilterRadius));
                    }

                    float ssfrDepthSigma = m_screenSpaceFluidRenderer->getDepthSigma();
                    if (ImGui::DragFloat("Depth Sigma##ssfr", &ssfrDepthSigma, 0.001f, 0.000001f, 1.0f, "%.4f")) {
                        m_screenSpaceFluidRenderer->setDepthSigma(ssfrDepthSigma);
                    }

                    ImGui::Separator();

                    bool ssfrPbf = m_screenSpaceFluidRenderer->isPbfShadingEnabled();
                    if (ImGui::Checkbox("PBF Shading##ssfr", &ssfrPbf)) {
                        m_screenSpaceFluidRenderer->setPbfShadingEnabled(ssfrPbf);
                    }

                    bool ssfrCaustics = m_screenSpaceFluidRenderer->isCausticsEnabled();
                    if (ImGui::Checkbox("Caustics##ssfr", &ssfrCaustics)) {
                        m_screenSpaceFluidRenderer->setCausticsEnabled(ssfrCaustics);
                    }

                    bool ssfrGlass = (ssfrMode == ScreenSpaceFluidRenderer::SsfrShadingMode::GlassWater);
                    if (ImGui::Checkbox("Glass Water Shading##ssfr", &ssfrGlass)) {
                        if (ssfrGlass) {
                            m_screenSpaceFluidRenderer->setSsfrShadingMode(ScreenSpaceFluidRenderer::SsfrShadingMode::GlassWater);
                        } else {
                            m_screenSpaceFluidRenderer->setSsfrShadingMode(ScreenSpaceFluidRenderer::SsfrShadingMode::Classic);
                        }
                    }

                    glm::vec3 pbfColor = m_screenSpaceFluidRenderer->getPbfFluidColor();
                    if (ImGui::ColorEdit3("PBF Fluid Color##ssfr", glm::value_ptr(pbfColor))) {
                        m_screenSpaceFluidRenderer->setPbfFluidColor(pbfColor);
                    }

                    float pbfIor = m_screenSpaceFluidRenderer->getPbfRefractionIor();
                    if (ImGui::DragFloat("PBF IOR##ssfr", &pbfIor, 0.001f, 1.0f, 3.0f, "%.3f")) {
                        m_screenSpaceFluidRenderer->setPbfRefractionIor(pbfIor);
                    }

                    float pbfRefractScale = m_screenSpaceFluidRenderer->getPbfRefractScale();
                    if (ImGui::DragFloat("PBF Refract Scale##ssfr", &pbfRefractScale, 0.0001f, 0.0f, 0.2f, "%.4f")) {
                        m_screenSpaceFluidRenderer->setPbfRefractScale(pbfRefractScale);
                    }

                    float pbfAttenScale = m_screenSpaceFluidRenderer->getPbfAttenScale();
                    if (ImGui::DragFloat("PBF Atten Scale##ssfr", &pbfAttenScale, 0.0001f, 0.0f, 1.0f, "%.4f")) {
                        m_screenSpaceFluidRenderer->setPbfAttenScale(pbfAttenScale);
                    }

                    float pbfReflectW = m_screenSpaceFluidRenderer->getPbfReflectWeight();
                    if (ImGui::DragFloat("PBF Reflect Weight##ssfr", &pbfReflectW, 0.001f, 0.0f, 1.0f, "%.3f")) {
                        m_screenSpaceFluidRenderer->setPbfReflectWeight(pbfReflectW);
                    }

                    ImGui::BeginDisabled(!m_screenSpaceFluidRenderer->isCausticsEnabled());
                    float pbfCausticsIntensity = m_screenSpaceFluidRenderer->getPbfCausticsIntensity();
                    if (ImGui::DragFloat("PBF Caustics Intensity##ssfr", &pbfCausticsIntensity, 0.01f, 0.0f, 12.0f, "%.3f")) {
                        m_screenSpaceFluidRenderer->setPbfCausticsIntensity(pbfCausticsIntensity);
                    }

                    float pbfCausticsPhotonRadius = m_screenSpaceFluidRenderer->getPbfCausticsPhotonRadius();
                    if (ImGui::DragFloat("PBF Caustics Photon Radius##ssfr", &pbfCausticsPhotonRadius, 0.1f, 0.0f, 256.0f, "%.1f")) {
                        m_screenSpaceFluidRenderer->setPbfCausticsPhotonRadius(pbfCausticsPhotonRadius);
                    }
                    ImGui::EndDisabled();

                    glm::vec3 pbfDispersionIor = m_screenSpaceFluidRenderer->getPbfDispersionIor();
                    if (ImGui::DragFloat3("PBF Dispersion IOR##ssfr", glm::value_ptr(pbfDispersionIor), 0.001f, 1.0f, 3.0f, "%.3f")) {
                        m_screenSpaceFluidRenderer->setPbfDispersionIor(pbfDispersionIor);
                    }

                    ImGui::Separator();

                    bool rmRefract = m_screenSpaceFluidRenderer->isRaymarchRefractionEnabled();
                    if (ImGui::Checkbox("Raymarch Refraction##ssfr", &rmRefract)) {
                        m_screenSpaceFluidRenderer->setRaymarchRefractionEnabled(rmRefract);
                    }

                    bool rmReflect = m_screenSpaceFluidRenderer->isRaymarchReflectionEnabled();
                    if (ImGui::Checkbox("Raymarch Reflection##ssfr", &rmReflect)) {
                        m_screenSpaceFluidRenderer->setRaymarchReflectionEnabled(rmReflect);
                    }

                    {
                        int dbgView = static_cast<int>(m_screenSpaceFluidRenderer->getSsfrDebugView());
                        const char* dbgItems[] = {
                            "Off",
                            "Alpha",
                            "EdgeMask",
                            "ThicknessFactor",
                            "ThickGate",
                            "Coverage",
                            "DepthEdgeSuppress",
                            "Occluded",
                            "ReflectDelta",
                            "ReflectPxOffset",
                            "AllowReflect",
                            "SceneDepthGap",
                            "CausticsMask",
                            "ReceiverW",
                            "CausticsEnergy"
                        };
                        if (ImGui::Combo("SSFR Debug View##ssfr", &dbgView, dbgItems, IM_ARRAYSIZE(dbgItems))) {
                            dbgView = std::max(0, std::min(dbgView, static_cast<int>(IM_ARRAYSIZE(dbgItems) - 1)));
                            m_screenSpaceFluidRenderer->setSsfrDebugView(static_cast<uint32_t>(dbgView));
                        }
                    }

                    int rmSteps = static_cast<int>(m_screenSpaceFluidRenderer->getRaymarchSteps());
                    if (ImGui::DragInt("Raymarch Steps##ssfr", &rmSteps, 1.0f, 4, 256)) {
                        rmSteps = std::max(4, rmSteps);
                        m_screenSpaceFluidRenderer->setRaymarchSteps(static_cast<uint32_t>(rmSteps));
                    }

                    int rmRefine = static_cast<int>(m_screenSpaceFluidRenderer->getRaymarchRefineSteps());
                    if (ImGui::DragInt("Raymarch Refine Steps##ssfr", &rmRefine, 1.0f, 0, 8)) {
                        rmRefine = std::clamp(rmRefine, 0, 8);
                        m_screenSpaceFluidRenderer->setRaymarchRefineSteps(static_cast<uint32_t>(rmRefine));
                    }

                    float rmMaxDist = m_screenSpaceFluidRenderer->getRaymarchMaxDistance();
                    if (ImGui::DragFloat("Raymarch Max Dist##ssfr", &rmMaxDist, 0.05f, 0.01f, 100.0f, "%.2f")) {
                        m_screenSpaceFluidRenderer->setRaymarchMaxDistance(rmMaxDist);
                    }

                    float rmBias = m_screenSpaceFluidRenderer->getRaymarchDepthBias();
                    if (ImGui::DragFloat("Raymarch Depth Bias##ssfr", &rmBias, 0.0005f, 0.0f, 0.2f, "%.4f")) {
                        m_screenSpaceFluidRenderer->setRaymarchDepthBias(rmBias);
                    }

                    float rmStart = m_screenSpaceFluidRenderer->getRaymarchStartOffset();
                    if (ImGui::DragFloat("Raymarch Start Offset##ssfr", &rmStart, 0.0005f, 0.0f, 1.0f, "%.4f")) {
                        m_screenSpaceFluidRenderer->setRaymarchStartOffset(rmStart);
                    }

                    ImGui::EndDisabled();
                }
            }
        };

        if (ImGui::BeginTabBar("##main_tabs")) {
            if (ImGui::BeginTabItem("Render")) {

        if (ImGui::CollapsingHeader("SwapChain")) {
            if (m_swapChain) {
                ImGui::Text("Present Mode: %s", presentModeToString(m_swapChain->getPresentMode()));

                bool preferImmediate = m_preferImmediatePresentMode;
                if (ImGui::Checkbox("Prefer IMMEDIATE (Tearing)", &preferImmediate)) {
                    m_preferImmediatePresentMode = preferImmediate;
                    m_pendingSwapchainRecreate = true;
                }

                ImGui::Text("Available Present Modes:");
                const auto& modes = m_swapChain->getAvailablePresentModes();
                for (const VkPresentModeKHR m : modes) {
                    ImGui::Text("  %s", presentModeToString(m));
                }
            }
        }

        if (ImGui::CollapsingHeader("Render Mode")) {
            int mode = static_cast<int>(m_renderMode);
            if (ImGui::RadioButton("PBR", &mode, 0)) setRenderMode(RenderMode::PBR);
            if (ImGui::RadioButton("Ray Tracing", &mode, 1)) setRenderMode(RenderMode::RayTracing);
            ImGui::Checkbox("Planar Mirror Reflections (expensive)", &m_mirrorReflectionsEnabled);
            ImGui::TextDisabled("Off: mirrors use shader environment/SSR fallback without a second scene pass.");

            if (m_renderMode == RenderMode::RayTracing) {
                ImGui::Separator();
                ImGui::Text("Backend: %s", m_rayTracingRenderer ? "Vulkan RT (TLAS/BLAS)" : "Compute fallback");

                bool autoRt = m_autoRayTracingQuality;
                if (ImGui::Checkbox("Auto Quality##rt", &autoRt)) {
                    m_autoRayTracingQuality = autoRt;
                    if (m_autoRayTracingQuality) {
                        updateAutoPerformanceSettings();
                    }
                }

                ImGui::BeginDisabled(m_autoRayTracingQuality);
                int maxBounces = m_rtMaxBounces;
                int samplesPerPixel = m_rtSamplesPerPixel;
                if (ImGui::SliderInt("Max Bounces", &maxBounces, 1, 10)) {
                    m_rtMaxBounces = std::clamp(maxBounces, 1, 10);
                    if (m_rayTracingRenderer) {
                        m_rayTracingRenderer->setMaxBounces(static_cast<uint32_t>(m_rtMaxBounces));
                    }
                    if (m_rayTracingCompute) {
                        m_rayTracingCompute->setMaxBounces(m_rtMaxBounces);
                    }
                }
                if (ImGui::SliderInt("Samples/Pixel", &samplesPerPixel, 1, 100)) {
                    m_rtSamplesPerPixel = std::clamp(samplesPerPixel, 1, 100);
                    if (m_rayTracingRenderer) {
                        m_rayTracingRenderer->setSamplesPerPixel(static_cast<uint32_t>(m_rtSamplesPerPixel));
                    }
                    if (m_rayTracingCompute) {
                        m_rayTracingCompute->setSamplesPerPixel(m_rtSamplesPerPixel);
                    }
                }
                ImGui::EndDisabled();

                if (m_autoRayTracingQuality) {
                    ImGui::Text("Auto: %d spp, %d bounces", m_rtSamplesPerPixel, m_rtMaxBounces);
                }
            }
        }

        if (ImGui::CollapsingHeader("Nanite-like LOD##render_tab")) {
            if (m_scene) {
                constexpr int naniteHistorySize = 240;
                static std::array<float, naniteHistorySize> naniteFpsHistory{};
                static std::array<float, naniteHistorySize> naniteBuildProgressHistory{};
                static std::array<float, naniteHistorySize> naniteVisibleLodHistory{};
                static std::array<float, naniteHistorySize> naniteVisibleIndexKeepHistory{};
                static int naniteHistoryOffset = 0;
                static int naniteHistoryCount = 0;
                static int naniteLastRecordedFrame = -1;

                bool enabled = m_scene->isNaniteLikeEnabled();
                if (ImGui::Checkbox("Enable Nanite-like LOD", &enabled)) {
                    m_scene->setNaniteLikeEnabled(enabled);
                }

                bool progressive = m_scene->isNaniteLikeProgressiveBuildEnabled();
                if (ImGui::Checkbox("Progressive LOD Build", &progressive)) {
                    m_scene->setNaniteLikeProgressiveBuildEnabled(progressive);
                    naniteVisibleIndexKeepHistory.fill(0.0f);
                    naniteHistoryOffset = 0;
                    naniteHistoryCount = 0;
                    naniteLastRecordedFrame = -1;
                }

                float pixelErrorBudget = m_scene->getNaniteLikePixelErrorBudget();
                if (ImGui::DragFloat("Pixel Error Budget##nanite", &pixelErrorBudget, 0.05f, 0.05f, 16.0f, "%.2f px")) {
                    m_scene->setNaniteLikePixelErrorBudget(pixelErrorBudget);
                }

                float lodDistanceFloorScale = m_scene->getNaniteLikeLodDistanceFloorScale();
                if (ImGui::DragFloat("LOD Distance Floor##nanite", &lodDistanceFloorScale, 0.01f, 0.0f, 1.0f, "%.2f x radius")) {
                    m_scene->setNaniteLikeLodDistanceFloorScale(lodDistanceFloorScale);
                }

                int forcedLodLevel = m_scene->getNaniteLikeForcedLodLevel();
                if (ImGui::DragInt("Force LOD Level##nanite", &forcedLodLevel, 0.05f, -1, 8)) {
                    m_scene->setNaniteLikeForcedLodLevel(forcedLodLevel);
                }

                if (ImGui::Button("Force Rebuild Nanite-like LODs")) {
                    m_scene->forceRebuildNaniteLikeLods();
                    naniteFpsHistory.fill(0.0f);
                    naniteBuildProgressHistory.fill(0.0f);
                    naniteVisibleLodHistory.fill(0.0f);
                    naniteVisibleIndexKeepHistory.fill(0.0f);
                    naniteHistoryOffset = 0;
                    naniteHistoryCount = 0;
                    naniteLastRecordedFrame = -1;
                }

                const NaniteLikeSceneStats stats = m_scene->getNaniteLikeStats();
                const bool naniteHasBuiltLods = stats.lodMeshCount > 0;
                const bool naniteBuildAttemptedButEmpty = stats.attemptedMeshCount > 0 && !naniteHasBuiltLods;
                const double originalM = static_cast<double>(stats.originalIndexCount) / 1000000.0;
                const double lowestM = static_cast<double>(stats.lowestLodIndexCount) / 1000000.0;
                const double ratio = stats.originalIndexCount > 0
                    ? static_cast<double>(stats.lowestLodIndexCount) / static_cast<double>(stats.originalIndexCount)
                    : 1.0;
                const double runtimeOriginalM = static_cast<double>(stats.runtimeOriginalIndexCount) / 1000000.0;
                const double runtimeSelectedM = static_cast<double>(stats.runtimeSelectedIndexCount) / 1000000.0;
                const double runtimeRatio = stats.runtimeOriginalIndexCount > 0
                    ? static_cast<double>(stats.runtimeSelectedIndexCount) / static_cast<double>(stats.runtimeOriginalIndexCount)
                    : 1.0;
                const float buildProgress = stats.meshCount > 0
                    ? 100.0f * static_cast<float>(stats.attemptedMeshCount) / static_cast<float>(stats.meshCount)
                    : 0.0f;
                const float visibleLodRatio = stats.runtimeRenderedMeshCount > 0
                    ? 100.0f * static_cast<float>(stats.runtimeRenderedLodMeshCount) / static_cast<float>(stats.runtimeRenderedMeshCount)
                    : 0.0f;
                const float visibleIndexKeepRatio = stats.runtimeOriginalIndexCount > 0
                    ? 100.0f * static_cast<float>(stats.runtimeSelectedIndexCount) / static_cast<float>(stats.runtimeOriginalIndexCount)
                    : 100.0f;
                const float fps = m_deltaTime > 0.0f ? 1.0f / m_deltaTime : 0.0f;

                const int naniteCurrentFrame = ImGui::GetFrameCount();
                if (naniteLastRecordedFrame != naniteCurrentFrame) {
                    naniteLastRecordedFrame = naniteCurrentFrame;
                    naniteFpsHistory[static_cast<size_t>(naniteHistoryOffset)] = fps;
                    naniteBuildProgressHistory[static_cast<size_t>(naniteHistoryOffset)] = buildProgress;
                    naniteVisibleLodHistory[static_cast<size_t>(naniteHistoryOffset)] = visibleLodRatio;
                    naniteVisibleIndexKeepHistory[static_cast<size_t>(naniteHistoryOffset)] = visibleIndexKeepRatio;
                    naniteHistoryOffset = (naniteHistoryOffset + 1) % naniteHistorySize;
                    naniteHistoryCount = std::min(naniteHistoryCount + 1, naniteHistorySize);
                }

                ImGui::Text("Models: %u  Meshes: %u", stats.modelCount, stats.meshCount);
                ImGui::Text("LOD Built: %u / %u  Attempted: %u", stats.lodMeshCount, stats.meshCount, stats.attemptedMeshCount);
                if (!enabled && naniteHasBuiltLods) {
                    ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.28f, 1.0f), "LODs are built but Nanite-like LOD is disabled; visible indices stay at LOD0.");
                }
                if (naniteBuildAttemptedButEmpty) {
                    ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.28f, 1.0f), "No valid LOD was generated for the current mesh; Enable will keep drawing LOD0.");
                }
                ImGui::Text("Build Status: %s", stats.lastBuildMessage.empty() ? "not started" : stats.lastBuildMessage.c_str());
                ImGui::Text("Rejected: empty %u  too small %u  no reduction %u  not eligible %u",
                            stats.rejectedEmptyCount, stats.rejectedTooSmallCount,
                            stats.rejectedNoReductionCount, stats.notEligibleMeshCount);
                ImGui::Text("Generated Budget: %.2fM -> %.2fM (%.1f%%)", originalM, lowestM, ratio * 100.0);

                ImGui::Text("Visible LOD Meshes: %u / %u  Max LOD: %u", stats.runtimeRenderedLodMeshCount, stats.runtimeRenderedMeshCount, stats.runtimeMaxSelectedLodLevel);
                if (enabled && naniteHasBuiltLods && stats.runtimeRenderedMeshCount > 0u && stats.runtimeRenderedLodMeshCount == 0u) {
                    ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.28f, 1.0f), "Current view selected LOD0 for all visible meshes.");
                }
                ImGui::Text("Visible Cluster Draws: %u submitted  Candidates visited: %u  Culled: %u",
                            stats.runtimeSubmittedClusterCount, stats.runtimeCandidateClusterCount, stats.runtimeCulledClusterCount);
                ImGui::Text("GPU-Driven Indirect: %u / %u batches prepared  Command slots: %u  CountBuffer: %s",
                            stats.runtimeGpuDrivenBatchCount,
                            stats.runtimeIndirectBatchCount,
                            stats.runtimeIndirectCommandSlotCount,
                            (m_context && m_context->isDrawIndirectCountSupported()) ? "vkCmdDrawIndexedIndirectCount" : "fixed drawCount fallback");
                ImGui::Text("Visible Indices: %.2fM -> %.2fM (%.1f%%)", runtimeOriginalM, runtimeSelectedM, runtimeRatio * 100.0);

                ImGui::Separator();
                ImGui::Text("Recorded Frames: %d / %d", naniteHistoryCount, naniteHistorySize);
                ImGui::Text("Build Progress: %.1f%%  Visible LOD Ratio: %.1f%%  Visible Index Keep: %.1f%%", buildProgress, visibleLodRatio, visibleIndexKeepRatio);
                if (ImGui::Button("Clear Nanite-like Record")) {
                    naniteFpsHistory.fill(0.0f);
                    naniteBuildProgressHistory.fill(0.0f);
                    naniteVisibleLodHistory.fill(0.0f);
                    naniteVisibleIndexKeepHistory.fill(0.0f);
                    naniteHistoryOffset = 0;
                    naniteHistoryCount = 0;
                    naniteLastRecordedFrame = -1;
                }
                if (naniteHistoryCount > 0) {
                    const ImVec2 graphSize(0.0f, 48.0f);
                    ImGui::PlotLines("FPS##nanite_history", naniteFpsHistory.data(), naniteHistoryCount, naniteHistoryOffset, nullptr, 0.0f, 240.0f, graphSize);
                    ImGui::PlotLines("Build Progress %##nanite_history", naniteBuildProgressHistory.data(), naniteHistoryCount, naniteHistoryOffset, nullptr, 0.0f, 100.0f, graphSize);
                    ImGui::PlotLines("Visible LOD Mesh %##nanite_history", naniteVisibleLodHistory.data(), naniteHistoryCount, naniteHistoryOffset, nullptr, 0.0f, 100.0f, graphSize);
                    ImGui::PlotLines("Visible Index Keep %##nanite_history", naniteVisibleIndexKeepHistory.data(), naniteHistoryCount, naniteHistoryOffset, nullptr, 0.0f, 100.0f, graphSize);
                }
            } else {
                ImGui::Text("No scene loaded");
            }
        }

        ImGui::SetNextItemOpen(true, ImGuiCond_FirstUseEver);
        if (ImGui::CollapsingHeader("Fluid Rendering##render_tab")) {
            drawFluidRenderControls();
        }

        if (ImGui::CollapsingHeader("Anti-Aliasing")) {
            bool msaaEnabled = m_msaaEnabled;
            if (ImGui::Checkbox("MSAA (4x)", &msaaEnabled)) {
                m_msaaEnabled = msaaEnabled;
                m_pendingSwapchainRecreate = true;
            }
        }

        if (ImGui::CollapsingHeader("UI")) {
            bool autoDpi = m_autoUiDpiScale;
            if (ImGui::Checkbox("Auto UI DPI Scale", &autoDpi)) {
                m_autoUiDpiScale = autoDpi;
                if (m_autoUiDpiScale) {
                    updateImGuiDpiScale();
                }
            }

            if (!m_autoUiDpiScale) {
                float uiScale = m_imguiDpiScale;
                if (ImGui::DragFloat("UI Scale", &uiScale, 0.05f, 0.5f, 3.0f, "%.2f")) {
                    applyImGuiDpiScale(uiScale, true);
                }
            } else {
                float xscale = 1.0f;
                float yscale = 1.0f;
                if (m_window) {
                    glfwGetWindowContentScale(m_window->getHandle(), &xscale, &yscale);
                }
                const VkExtent2D extent = m_window ? m_window->getExtent() : VkExtent2D{0, 0};
                const float contentScale = std::max(0.5f, 0.5f * (xscale + yscale));
                const float widthScale = (extent.width > 0) ? (static_cast<float>(extent.width) / 1920.0f) : 1.0f;
                const float heightScale = (extent.height > 0) ? (static_cast<float>(extent.height) / 1080.0f) : 1.0f;
                const float resolutionScale = std::clamp(std::max(widthScale, heightScale), 1.0f, 3.0f);
                ImGui::Text("UI Scale: %.2f (content %.2f, resolution %.2f)", m_imguiDpiScale, contentScale, resolutionScale);
            }

            float baseFont = m_imguiBaseFontSize;
            if (ImGui::DragFloat("Base Font Size", &baseFont, 0.5f, 10.0f, 40.0f, "%.1f")) {
                m_imguiBaseFontSize = std::clamp(baseFont, 8.0f, 64.0f);
                applyImGuiDpiScale(m_imguiDpiScale, true);
            }

            ImGui::Separator();

            const char* themeItems[] = {"Dark Slate", "Soft Light", "Classic Brass", "Emerald", "Cherry", "Nord"};
            int theme = std::clamp(m_imguiThemePreset, 0, 5);
            if (ImGui::Combo("Theme##ui", &theme, themeItems, 6)) {
                m_imguiThemePreset = theme;
                m_pendingImGuiThemeApply = true;
            }

            bool compact = m_imguiCompactMode;
            if (ImGui::Checkbox("Compact Mode##ui", &compact)) {
                m_imguiCompactMode = compact;
                m_pendingImGuiThemeApply = true;
            }
        }

                ImGui::EndTabItem();
            }

            if (ImGui::BeginTabItem("World")) {

        if (ImGui::CollapsingHeader("Environment/Skybox")) {
            ImGui::Checkbox("Enable Skybox", &m_skyboxEnabled);

            bool useDefault = m_skyboxUseDefault;
            if (ImGui::Checkbox("Default Skybox##skybox", &useDefault)) {
                m_skyboxUseDefault = useDefault;
                if (m_skyboxUseDefault) {
                    try {
                        cancelPendingStartupDefaultSkyboxWork();
                        applyDefaultSkyboxPreset(true);
                        m_skyboxError.clear();
                    } catch (const std::exception& e) {
                        m_skyboxError = e.what();
                        m_skyboxUseDefault = false;
                        cancelPendingStartupDefaultSkyboxWork();
                    }
                } else {
                    cancelPendingStartupDefaultSkyboxWork();
                }
                saveUserSettings();
            }

            bool flipVertical = m_skyboxFlipVertical;
            if (ImGui::Checkbox("Flip Vertical##skybox", &flipVertical)) {
                m_skyboxFlipVertical = flipVertical;
                if (m_skyboxRenderer) {
                    m_skyboxRenderer->setFlipVertical(m_skyboxFlipVertical);
                }
            }

            int skyboxEquirectFaceSize = static_cast<int>(m_skyboxEquirectFaceSize);
            if (ImGui::DragInt("Panorama Cubemap Face Size##skybox", &skyboxEquirectFaceSize, 16.0f, 0, 8192)) {
                m_skyboxEquirectFaceSize = static_cast<uint32_t>(std::clamp(skyboxEquirectFaceSize, 0, 8192));
                saveUserSettings();
                if (m_skyboxUseDefault) {
                    try {
                        cancelPendingStartupDefaultSkyboxWork();
                        applyDefaultSkyboxPreset(true);
                        m_skyboxError.clear();
                    } catch (const std::exception& e) {
                        m_skyboxError = e.what();
                    }
                }
            }
            ImGui::TextDisabled("0 = Auto (derive from panorama)");

            if (!m_skyboxError.empty()) {
                ImGui::TextColored(ImVec4(1.0f, 0.3f, 0.3f, 1.0f), "%s", m_skyboxError.c_str());
            }

            ImGui::Separator();
            ImGui::TextUnformatted("Manual Import");

            // Mode toggle: panorama (single HDR/PNG) vs 6-face cubemap.
            int importMode = m_skyboxManualIsPanorama ? 0 : 1;
            if (ImGui::RadioButton("Panorama (HDR/PNG)##skybox_mode_pano", importMode == 0)) {
                if (!m_skyboxManualIsPanorama) {
                    m_skyboxManualIsPanorama = true;
                    saveUserSettings();
                }
            }
            ImGui::SameLine();
            if (ImGui::RadioButton("6 Faces##skybox_mode_faces", importMode == 1)) {
                if (m_skyboxManualIsPanorama) {
                    m_skyboxManualIsPanorama = false;
                    saveUserSettings();
                }
            }

            if (m_skyboxManualIsPanorama) {
                ImGui::TextUnformatted("Panorama File");
                ImGui::SetNextItemWidth(-120);
                if (ImGui::InputText("##skybox_panorama_path", m_skyboxPanoramaPath.data(), m_skyboxPanoramaPath.size())) {
                    saveUserSettings();
                }
                ImGui::SameLine();
                if (ImGui::Button("Browse##skybox_panorama_browse")) {
                    openFileBrowser(FileBrowserMode::Skybox, [this](const std::string& fullPath) {
                        auto& buf = m_skyboxPanoramaPath;
                        strncpy(buf.data(), fullPath.c_str(), buf.size() - 1);
                        buf[buf.size() - 1] = '\0';
                        saveUserSettings();
                    });
                }
                ImGui::TextDisabled(".hdr / .exr give real HDR radiance for IBL; .png / .jpg clamp to [0,1].");
            } else {
                static const char* faceNames[6] = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
                static const char* rotationItems[4] = {"0", "90", "180", "270"};
                for (int i = 0; i < 6; i++) {
                    ImGui::Text("Face %s", faceNames[i]);
                    ImGui::SetNextItemWidth(-240);
                    const std::string faceLabel = std::string("##skybox_face_") + std::to_string(i);
                    if (ImGui::InputText(faceLabel.c_str(), m_skyboxFacePaths[static_cast<size_t>(i)].data(),
                                          m_skyboxFacePaths[static_cast<size_t>(i)].size())) {
                        saveUserSettings();
                    }
                    ImGui::SameLine();
                    const std::string browseLabel = std::string("Browse##skybox_browse_") + std::to_string(i);
                    if (ImGui::Button(browseLabel.c_str())) {
                        openFileBrowser(FileBrowserMode::Skybox, [this, i](const std::string& fullPath) {
                            auto& buf = m_skyboxFacePaths[static_cast<size_t>(i)];
                            strncpy(buf.data(), fullPath.c_str(), buf.size() - 1);
                            buf[buf.size() - 1] = '\0';
                            saveUserSettings();
                        });
                    }
                    ImGui::SameLine();
                    int rot = std::clamp(m_skyboxFaceRotations[static_cast<size_t>(i)], 0, 3);
                    ImGui::SetNextItemWidth(70);
                    const std::string rotLabel = std::string("##skybox_rot_") + std::to_string(i);
                    if (ImGui::Combo(rotLabel.c_str(), &rot, rotationItems, 4)) {
                        m_skyboxFaceRotations[static_cast<size_t>(i)] = rot;
                        saveUserSettings();
                    }
                }
            }

            if (ImGui::Button("Load Skybox")) {
                m_skyboxError.clear();
                // queueManualSkyboxLoad() validates and fills m_pendingSkyboxLoad;
                // returns false and sets m_skyboxError on missing / bad paths.
                if (queueManualSkyboxLoad()) {
                    cancelPendingStartupDefaultSkyboxWork();
                    m_skyboxUseDefault = false;
                    saveUserSettings();
                }
            }
            ImGui::SameLine();
            ImGui::TextDisabled("Loading overrides 'Default Skybox' and feeds IBL.");
        }

        if (ImGui::CollapsingHeader("Gizmos")) {
            static bool showAxisWidget = true;
            static bool showWorldAxes = false;
            static float worldAxisLength = 10.0f;
            static float worldMajorStep = 1.0f;
            static float worldMinorStep = 0.1f;

            if (ImGui::Button(showAxisWidget ? "Disable Axis Widget" : "Enable Axis Widget")) {
                showAxisWidget = !showAxisWidget;
            }
            ImGui::SameLine();
            if (ImGui::Button(showWorldAxes ? "Disable World Axes" : "Enable World Axes")) {
                showWorldAxes = !showWorldAxes;
            }

            if (showWorldAxes) {
                ImGui::DragFloat("Axis Length##world", &worldAxisLength, 0.1f, 0.1f, 100000.0f, "%.2f");
                ImGui::DragFloat("Major Step##world", &worldMajorStep, 0.1f, 0.01f, 100000.0f, "%.2f");
                ImGui::DragFloat("Minor Step##world", &worldMinorStep, 0.01f, 0.001f, 100000.0f, "%.3f");

                if (m_pbrRenderer) {
                    m_pbrRenderer->setAxisGizmo(showWorldAxes, worldAxisLength, worldMajorStep, worldMinorStep);
                }
            } else {
                if (m_pbrRenderer) {
                    m_pbrRenderer->setAxisGizmo(false, worldAxisLength, worldMajorStep, worldMinorStep);
                }
            }

            if (showAxisWidget) {
                const ImVec2 widgetSize(120.0f, 120.0f);

                ImGui::BeginChild("##axis_widget", widgetSize, true,
                                  ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

                ImDrawList* draw = ImGui::GetWindowDrawList();
                const ImVec2 p0 = ImGui::GetCursorScreenPos();
                const ImVec2 center(p0.x + widgetSize.x * 0.5f, p0.y + widgetSize.y * 0.5f);
                const float scale = widgetSize.x * 0.35f;

                const glm::mat3 viewRot = glm::mat3(m_camera.getView());

                auto toU32 = [](float r, float g, float b, float a) {
                    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
                };

                draw->AddCircleFilled(center, scale * 1.25f, toU32(0.05f, 0.05f, 0.05f, 0.55f));
                draw->AddCircle(center, scale * 1.25f, toU32(1.0f, 1.0f, 1.0f, 0.15f), 0, 1.5f);
                draw->AddCircleFilled(center, 2.5f, toU32(0.95f, 0.95f, 0.95f, 0.9f));

                auto drawAxis = [&](const glm::vec3& axis, const char* label, float r, float g, float b) {
                    glm::vec3 v = viewRot * axis;
                    float a = (v.z > 0.0f) ? 0.35f : 1.0f;
                    ImU32 col = toU32(r, g, b, a);
                    ImVec2 tip(center.x + v.x * scale, center.y - v.y * scale);
                    draw->AddLine(center, tip, col, 2.5f);
                    draw->AddCircleFilled(tip, 3.5f, col);
                    draw->AddText(ImVec2(tip.x + 5.0f, tip.y - 8.0f), col, label);

                    for (int ti = 1; ti <= 4; ti++) {
                        const float t = (scale * 0.20f) * static_cast<float>(ti);
                        const ImVec2 p(center.x + v.x * t, center.y - v.y * t);
                        const ImVec2 n(-v.y, -v.x);
                        draw->AddLine(ImVec2(p.x - n.x * 1.25f, p.y - n.y * 1.25f), ImVec2(p.x + n.x * 1.25f, p.y + n.y * 1.25f), col, 1.0f);
                    }
                };

                drawAxis(glm::vec3(1.0f, 0.0f, 0.0f), "X", 1.0f, 0.2f, 0.2f);
                drawAxis(glm::vec3(0.0f, 1.0f, 0.0f), "Y", 0.2f, 1.0f, 0.2f);
                drawAxis(glm::vec3(0.0f, 0.0f, 1.0f), "Z", 0.2f, 0.5f, 1.0f);

                ImGui::EndChild();
            }
        }

                ImGui::EndTabItem();
            }

            if (ImGui::BeginTabItem("Simulation")) {

        if (ImGui::CollapsingHeader("Simulation")) {
            if (!m_simulationPipeline) {
                ImGui::Text("SimulationPipeline not available");
            } else {
                SimulationSettings& s = m_simulationPipeline->settings();

                if (!s.enabled) {
                    bool manualEmptyFluid = false;
                    if (s.type == SimulationType::Fluid) {
                        const FluidParams fp = m_simulationPipeline->fluid().getParams();
                        manualEmptyFluid = !fp.pbfInitialSpawnEnabled && !fp.pbfInitialSlowFill && !fp.emitterWaterColumn;
                    }
                    if (manualEmptyFluid) {
                        ImGui::BeginDisabled();
                    }
                    if (ImGui::Button("Start Simulation")) {
                        if (s.type == SimulationType::Cloth) {
                            bool hasClothModel = false;
                            if (m_scene) {
                                for (const auto& m : m_scene->getModels()) {
                                    if (m && m->getName() == "Cloth") {
                                        hasClothModel = true;
                                        break;
                                    }
                                }
                            }
                            if (!hasClothModel) {
                                addPrimitive(PrimitiveType::Cloth);
                            }
                        }

                        if (s.type != SimulationType::None) {
                            s.enabled = true;
                        }
                    }
                    if (manualEmptyFluid) {
                        ImGui::EndDisabled();
                        ImGui::TextDisabled("Manual empty fluid: use Start Faucet Fluid below.");
                    }
                } else {
                    if (ImGui::Button("Stop Simulation")) {
                        s.enabled = false;
                    }
                }

                if (s.type == SimulationType::Fluid) {
                    ImGui::Separator();
                    ImGui::TextUnformatted("Manual Scene Fluid");
                    const bool sdfBusy = m_sdfBuildRunningGeneration.has_value();
                    if (sdfBusy) {
                        ImGui::BeginDisabled();
                    }
                    if (ImGui::Button("1) Build SDF Selected##manual_scene_sdf")) {
                        if (m_selectedModel) {
                            m_pendingSdfBuild.pending = true;
                            m_pendingSdfBuild.allModels = false;
                            m_pendingSdfBuild.model = m_selectedModel;
                            m_pendingSdfBuild.params = m_sdfParams;
                            m_sdfError.clear();
                        } else {
                            m_sdfError = "No selected model for SDF build.";
                        }
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("1b) Build SDF All##manual_scene_sdf")) {
                        m_pendingSdfBuild.pending = true;
                        m_pendingSdfBuild.allModels = true;
                        m_pendingSdfBuild.model = nullptr;
                        m_pendingSdfBuild.params = m_sdfParams;
                        m_sdfError.clear();
                    }
                    if (sdfBusy) {
                        ImGui::EndDisabled();
                    }

                    FluidSimulation& manualFluid = m_simulationPipeline->fluid();
                    if (ImGui::Button("2) Start Faucet Fluid 30k r=0.008##manual_scene_fluid")) {
                        if (manualFluid.getSolverType() != FluidSolverType::PBF) {
                            manualFluid.setSolver(FluidSolverType::PBF);
                        }
                        FluidParams fp = manualFluid.getParams();
                        fp.maxParticles = 30000;
                        fp.particleRadius = 0.008f;
                        fp.pbfInitialSpawnEnabled = false;
                        fp.pbfInitialSlowFill = false;
                        fp.pbfInitialSpawnVersion++;
                        fp.emitterWaterColumn = true;
                        fp.emitterWaterSide = std::clamp(fp.emitterWaterSide, 0, 1);
                        fp.emitterWaterRadius = std::max(fp.particleRadius, fp.emitterWaterRadius);
                        fp.emitterWaterRate = std::max(1.0f, fp.emitterWaterRate);
                        fp.emitterWaterSpeed = std::max(0.01f, fp.emitterWaterSpeed);
                        m_pendingFluidParams.pending = true;
                        m_pendingFluidParams.resetEmitter = true;
                        m_pendingFluidParams.params = fp;
                        m_overrideFluidRenderRadius = true;
                        m_fluidRenderRadius = fp.particleRadius;
                        s.type = SimulationType::Fluid;
                        s.enabled = true;
                        s.substeps = std::max(s.substeps, 4);
                        s.fluidFixedDt = std::min(s.fluidFixedDt, 1.0f / 240.0f);
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Stop/Clear Faucet##manual_scene_fluid")) {
                        FluidParams fp = manualFluid.getParams();
                        fp.pbfInitialSpawnEnabled = false;
                        fp.pbfInitialSlowFill = false;
                        fp.pbfInitialSpawnVersion++;
                        fp.emitterWaterColumn = false;
                        m_pendingFluidParams.pending = true;
                        m_pendingFluidParams.resetEmitter = true;
                        m_pendingFluidParams.params = fp;
                    }
                }

                ImGui::BeginDisabled(s.enabled);

                const char* simTypes[] = {"None", "Cloth", "Fluid"};
                int simType = static_cast<int>(s.type);
                if (ImGui::Combo("Type", &simType, simTypes, 3)) {
                    s.type = static_cast<SimulationType>(simType);
                }

                ImGui::SliderInt("Substeps", &s.substeps, 1, 16);
                ImGui::DragFloat("Time Scale", &s.timeScale, 0.05f, 0.0f, 10.0f, "%.2f");

                if (s.type == SimulationType::Fluid) {
                    ImGui::DragFloat("Fluid Fixed Dt", &s.fluidFixedDt, 0.0001f, 1.0f / 2000.0f, 1.0f / 15.0f, "%.6f");
                    s.fluidFixedDt = std::clamp(s.fluidFixedDt, 1.0f / 2000.0f, 1.0f / 15.0f);
                }

                if (s.type == SimulationType::Cloth) {
                    ClothSimulation& cloth = m_simulationPipeline->cloth();
                    const char* clothSolvers[] = {"PBD", "XPBD", "Implicit", "Spring"};
                    int solver = static_cast<int>(cloth.getSolverType());
                    if (ImGui::Combo("Solver##cloth", &solver, clothSolvers, 4)) {
                        cloth.setSolver(static_cast<ClothSolverType>(solver));
                    }

                    bool hasClothModel = false;
                    if (m_scene) {
                        for (const auto& m : m_scene->getModels()) {
                            if (m && m->getName() == "Cloth") {
                                hasClothModel = true;
                                break;
                            }
                        }
                    }
                    if (!hasClothModel) {
                        ImGui::Text("No Cloth model in scene");
                        if (ImGui::Button("Add Cloth Primitive##sim")) {
                            addPrimitive(PrimitiveType::Cloth);
                        }
                        ImGui::Separator();
                    }

                    ClothParams params = cloth.getParams();
                    if (ImGui::Button("Apply PBF_ULTIMATE_MR Spring Preset##cloth")) {
                        params.width = 50;
                        params.height = 50;
                        params.particleMass = 0.05f;
                        params.springStiffness = 1000.0f;
                        params.damping = 0.002f;
                        params.solverIterations = 16;
                        s.substeps = std::max(s.substeps, 8);
                    }
                    ImGui::DragInt("Width##cloth", &params.width, 1.0f, 2, 512);
                    ImGui::DragInt("Height##cloth", &params.height, 1.0f, 2, 512);
                    ImGui::DragFloat("Mass##cloth", &params.particleMass, 0.01f, 0.0001f, 1000.0f, "%.4f");
                    ImGui::DragFloat("Spring Stiffness##cloth", &params.springStiffness, 1.0f, 0.0f, 100000.0f, "%.1f");
                    ImGui::DragFloat("Damping##cloth", &params.damping, 0.001f, 0.0f, 10.0f, "%.4f");
                    ImGui::DragInt("Iterations##cloth", &params.solverIterations, 1.0f, 1, 128);
                    ImGui::DragFloat("Implicit Omega##cloth", &params.implicitOmega, 0.01f, 0.0f, 1.0f, "%.2f");
                    ImGui::DragFloat3("Gravity##cloth", glm::value_ptr(params.gravity), 0.1f);
                    ImGui::Checkbox("Enable Bounds##cloth", &params.enableBounds);
                    ImGui::DragFloat3("Bounds Min##cloth", glm::value_ptr(params.boundsMin), 0.1f);
                    ImGui::DragFloat3("Bounds Max##cloth", glm::value_ptr(params.boundsMax), 0.1f);
                    ImGui::DragFloat("Bounds Friction##cloth", &params.boundsFriction, 0.01f, 0.0f, 1.0f, "%.2f");

                    const int pinGridCols = std::max(1, params.width);
                    const int pinGridRows = std::max(1, params.height);

                    auto ensurePinStorage = [&]() {
                        const size_t desiredPins = static_cast<size_t>(pinGridCols) * static_cast<size_t>(pinGridRows);
                        if (params.pins.size() != desiredPins) {
                            std::vector<uint32_t> resizedPins(desiredPins, 0u);
                            const size_t copyCount = std::min(params.pins.size(), desiredPins);
                            for (size_t i = 0; i < copyCount; i++) {
                                resizedPins[i] = params.pins[i] ? 1u : 0u;
                            }
                            params.pins = std::move(resizedPins);
                            params.pinsVersion++;
                        }
                        params.pinRows = std::clamp(params.pinRows, 1, pinGridRows);
                        params.pinCols = std::clamp(params.pinCols, 1, pinGridCols);
                    };

                    auto setPinAt = [&](int row, int col, bool pinned) {
                        ensurePinStorage();
                        row = std::clamp(row, 0, pinGridRows - 1);
                        col = std::clamp(col, 0, pinGridCols - 1);
                        params.pinRows = row + 1;
                        params.pinCols = col + 1;
                        const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(pinGridCols) + static_cast<size_t>(col);
                        const uint32_t value = pinned ? 1u : 0u;
                        if (params.pins[idx] != value) {
                            params.pins[idx] = value;
                            params.pinsVersion++;
                        }
                    };

                    auto togglePinAt = [&](int row, int col) {
                        ensurePinStorage();
                        row = std::clamp(row, 0, pinGridRows - 1);
                        col = std::clamp(col, 0, pinGridCols - 1);
                        params.pinRows = row + 1;
                        params.pinCols = col + 1;
                        const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(pinGridCols) + static_cast<size_t>(col);
                        params.pins[idx] = params.pins[idx] ? 0u : 1u;
                        params.pinsVersion++;
                    };

                    auto clearPins = [&]() {
                        ensurePinStorage();
                        bool changed = false;
                        for (uint32_t& pin : params.pins) {
                            if (pin != 0u) {
                                pin = 0u;
                                changed = true;
                            }
                        }
                        if (changed) {
                            params.pinsVersion++;
                        }
                    };

                    auto applyPinRect = [&](int row0, int col0, int row1, int col1, bool pinned) {
                        ensurePinStorage();
                        row0 = std::clamp(row0, 0, pinGridRows - 1);
                        col0 = std::clamp(col0, 0, pinGridCols - 1);
                        row1 = std::clamp(row1, 0, pinGridRows - 1);
                        col1 = std::clamp(col1, 0, pinGridCols - 1);
                        const int minRow = std::min(row0, row1);
                        const int maxRow = std::max(row0, row1);
                        const int minCol = std::min(col0, col1);
                        const int maxCol = std::max(col0, col1);
                        params.pinRows = maxRow + 1;
                        params.pinCols = maxCol + 1;
                        const uint32_t value = pinned ? 1u : 0u;
                        bool changed = false;
                        for (int r = minRow; r <= maxRow; r++) {
                            for (int c = minCol; c <= maxCol; c++) {
                                const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(pinGridCols) + static_cast<size_t>(c);
                                if (idx < params.pins.size() && params.pins[idx] != value) {
                                    params.pins[idx] = value;
                                    changed = true;
                                }
                            }
                        }
                        if (changed) {
                            params.pinsVersion++;
                        }
                    };

                    if (ImGui::Checkbox("Enable Pins##cloth", &params.enablePins)) {
                        if (params.enablePins) {
                            ensurePinStorage();
                        }
                    }
                    ImGui::BeginDisabled(!params.enablePins);
                    {
                        ensurePinStorage();

                        ImGui::InputInt("Pin Row##cloth", &params.pinRows, 1, 1);
                        ImGui::InputInt("Pin Col##cloth", &params.pinCols, 1, 1);
                        params.pinRows = std::clamp(params.pinRows, 1, pinGridRows);
                        params.pinCols = std::clamp(params.pinCols, 1, pinGridCols);

                        if (ImGui::Button("Pin Point##cloth")) {
                            setPinAt(params.pinRows - 1, params.pinCols - 1, true);
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Unpin Point##cloth")) {
                            setPinAt(params.pinRows - 1, params.pinCols - 1, false);
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Clear Pins##cloth")) {
                            clearPins();
                        }

                        int pinnedCount = 0;
                        for (uint32_t pin : params.pins) {
                            pinnedCount += (pin != 0u) ? 1 : 0;
                        }
                        ImGui::Text("Pinned Points: %d", pinnedCount);

                        const size_t maxPreviewCells = 4096;
                        if (static_cast<size_t>(pinGridCols) * static_cast<size_t>(pinGridRows) <= maxPreviewCells) {
                            ImGui::SliderFloat("Pin Grid Zoom##cloth", &m_clothPinGridZoom, 1.0f, 8.0f, "%.1fx");
                            const float cellSize = std::clamp(6.0f * m_clothPinGridZoom, 6.0f, 48.0f);
                            const ImVec2 canvasSize(cellSize * static_cast<float>(pinGridCols), cellSize * static_cast<float>(pinGridRows));
                            ImGui::BeginChild("Pin Grid##cloth", ImVec2(0.0f, 420.0f), true, ImGuiWindowFlags_HorizontalScrollbar);
                            ImVec2 canvasPos = ImGui::GetCursorScreenPos();
                            ImGui::InvisibleButton("Pin Grid Canvas##cloth", canvasSize);

                            const bool hovered = ImGui::IsItemHovered();
                            int hoveredRow = -1;
                            int hoveredCol = -1;
                            const ImVec2 mousePos = ImGui::GetIO().MousePos;
                            if (hovered || m_clothPinDragActive) {
                                hoveredCol = std::clamp(static_cast<int>((mousePos.x - canvasPos.x) / cellSize), 0, pinGridCols - 1);
                                hoveredRow = std::clamp(static_cast<int>((mousePos.y - canvasPos.y) / cellSize), 0, pinGridRows - 1);
                            }

                            if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                                m_clothPinDragActive = true;
                                m_clothPinDragValue = true;
                                m_clothPinDragStartRow = hoveredRow;
                                m_clothPinDragStartCol = hoveredCol;
                                m_clothPinDragEndRow = hoveredRow;
                                m_clothPinDragEndCol = hoveredCol;
                                params.pinRows = hoveredRow + 1;
                                params.pinCols = hoveredCol + 1;
                            }
                            if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                                m_clothPinDragActive = true;
                                m_clothPinDragValue = false;
                                m_clothPinDragStartRow = hoveredRow;
                                m_clothPinDragStartCol = hoveredCol;
                                m_clothPinDragEndRow = hoveredRow;
                                m_clothPinDragEndCol = hoveredCol;
                                params.pinRows = hoveredRow + 1;
                                params.pinCols = hoveredCol + 1;
                            }

                            if (m_clothPinDragActive) {
                                m_clothPinDragEndRow = hoveredRow;
                                m_clothPinDragEndCol = hoveredCol;
                                params.pinRows = hoveredRow + 1;
                                params.pinCols = hoveredCol + 1;
                                const ImGuiMouseButton dragButton = m_clothPinDragValue ? ImGuiMouseButton_Left : ImGuiMouseButton_Right;
                                if (!ImGui::IsMouseDown(dragButton)) {
                                    if (m_clothPinDragStartRow >= 0 && m_clothPinDragStartCol >= 0 &&
                                        m_clothPinDragEndRow >= 0 && m_clothPinDragEndCol >= 0) {
                                        applyPinRect(m_clothPinDragStartRow, m_clothPinDragStartCol,
                                                     m_clothPinDragEndRow, m_clothPinDragEndCol,
                                                     m_clothPinDragValue);
                                    }
                                    m_clothPinDragActive = false;
                                    m_clothPinDragStartRow = -1;
                                    m_clothPinDragStartCol = -1;
                                    m_clothPinDragEndRow = -1;
                                    m_clothPinDragEndCol = -1;
                                }
                            }

                            ImDrawList* drawList = ImGui::GetWindowDrawList();
                            for (int r = 0; r < pinGridRows; r++) {
                                for (int c = 0; c < pinGridCols; c++) {
                                    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(pinGridCols) + static_cast<size_t>(c);
                                    const bool pinned = (idx < params.pins.size()) && (params.pins[idx] != 0u);
                                    const bool selected = (params.pinRows == r + 1) && (params.pinCols == c + 1);
                                    const bool cellHovered = (hoveredRow == r) && (hoveredCol == c);
                                    const ImVec2 cellMin(canvasPos.x + static_cast<float>(c) * cellSize, canvasPos.y + static_cast<float>(r) * cellSize);
                                    const ImVec2 cellMax(cellMin.x + cellSize, cellMin.y + cellSize);
                                    const ImU32 fillColor = pinned ? IM_COL32(60, 180, 90, 255) : IM_COL32(55, 55, 60, 255);
                                    const ImU32 borderColor = selected ? IM_COL32(255, 220, 0, 255) : (cellHovered ? IM_COL32(200, 200, 200, 255) : IM_COL32(90, 90, 95, 255));
                                    drawList->AddRectFilled(cellMin, cellMax, fillColor);
                                    drawList->AddRect(cellMin, cellMax, borderColor);
                                }
                            }

                            if (m_clothPinDragActive && m_clothPinDragStartRow >= 0 && m_clothPinDragStartCol >= 0 &&
                                m_clothPinDragEndRow >= 0 && m_clothPinDragEndCol >= 0) {
                                const int minRow = std::min(m_clothPinDragStartRow, m_clothPinDragEndRow);
                                const int maxRow = std::max(m_clothPinDragStartRow, m_clothPinDragEndRow);
                                const int minCol = std::min(m_clothPinDragStartCol, m_clothPinDragEndCol);
                                const int maxCol = std::max(m_clothPinDragStartCol, m_clothPinDragEndCol);
                                const ImVec2 rectMin(canvasPos.x + static_cast<float>(minCol) * cellSize,
                                                     canvasPos.y + static_cast<float>(minRow) * cellSize);
                                const ImVec2 rectMax(canvasPos.x + static_cast<float>(maxCol + 1) * cellSize,
                                                     canvasPos.y + static_cast<float>(maxRow + 1) * cellSize);
                                const ImU32 overlayColor = m_clothPinDragValue ? IM_COL32(80, 220, 120, 64) : IM_COL32(220, 80, 80, 64);
                                const ImU32 outlineColor = m_clothPinDragValue ? IM_COL32(80, 220, 120, 220) : IM_COL32(220, 80, 80, 220);
                                drawList->AddRectFilled(rectMin, rectMax, overlayColor);
                                drawList->AddRect(rectMin, rectMax, outlineColor, 0.0f, 0, 2.0f);
                            }

                            ImGui::EndChild();
                        } else {
                            ImGui::Text("Pin grid preview hidden for cloth sizes above 4096 points.");
                        }
                    }
                    ImGui::EndDisabled();

                    ImGui::Checkbox("Show Bounds Overlay##cloth", &showClothBoundsOverlay);
                    ImGui::SameLine();
                    if (ImGui::Button("Fit Camera To Bounds##cloth")) {
                        Model* lastClothModel = nullptr;
                        if (m_scene) {
                            for (const auto& m : m_scene->getModels()) {
                                if (m && m->getName() == "Cloth") {
                                    lastClothModel = m.get();
                                }
                            }
                        }

                        if (lastClothModel) {
                            const glm::vec3 bmin = glm::min(params.boundsMin, params.boundsMax);
                            const glm::vec3 bmax = glm::max(params.boundsMin, params.boundsMax);
                            const glm::mat4 transform = lastClothModel->getTransform();

                            BoundingBox bounds;
                            const glm::vec3 corners[8] = {
                                {bmin.x, bmin.y, bmin.z},
                                {bmax.x, bmin.y, bmin.z},
                                {bmin.x, bmax.y, bmin.z},
                                {bmax.x, bmax.y, bmin.z},
                                {bmin.x, bmin.y, bmax.z},
                                {bmax.x, bmin.y, bmax.z},
                                {bmin.x, bmax.y, bmax.z},
                                {bmax.x, bmax.y, bmax.z},
                            };

                            for (const glm::vec3& c : corners) {
                                const glm::vec4 p = transform * glm::vec4(c, 1.0f);
                                bounds.extend(glm::vec3(p));
                            }

                            const glm::vec3 center = bounds.getCenter();
                            const float radius = std::max(bounds.getRadius(), 0.001f);
                            m_cameraController.setTarget(center);
                            m_cameraController.setDistance(radius * 2.5f);
                            m_cameraController.update(m_camera);
                        }
                    }

                    ImGui::Checkbox("Enable Sphere##cloth", &params.enableSphere);
                    ImGui::BeginDisabled(!params.enableSphere);
                    ImGui::Checkbox("Sphere Use Scene##cloth", &params.sphereUseScene);
                    ImGui::BeginDisabled(params.sphereUseScene);
                    ImGui::DragFloat("Sphere Center##cloth", &params.sphereCenter.x, 0.05f);
                    ImGui::DragFloat("Sphere Center##cloth", &params.sphereCenter.y, 0.05f);
                    ImGui::DragFloat("Sphere Center##cloth", &params.sphereCenter.z, 0.05f);
                    ImGui::DragFloat("Sphere Radius##cloth", &params.sphereRadius, 0.01f, 0.0f, 1000.0f, "%.3f");
                    ImGui::EndDisabled();
                    ImGui::DragFloat("Sphere Friction##cloth", &params.sphereFriction, 0.01f, 0.0f, 1.0f, "%.2f");
                    ImGui::DragFloat("Sphere Restitution##cloth", &params.sphereRestitution, 0.01f, 0.0f, 1.0f, "%.2f");
                    ImGui::EndDisabled();

                    cloth.setParams(params);
                    ImGui::Text("Active: %s", cloth.getActiveSolverName());
                }

                if (s.type == SimulationType::Fluid) {
                    FluidSimulation& fluid = m_simulationPipeline->fluid();
                    const char* fluidSolvers[] = {"PBF", "SPH", "MPM", "PCISPH", "FLIP", "MPM2"};
                    int solver = static_cast<int>(fluid.getSolverType());
                    if (ImGui::Combo("Solver##fluid", &solver, fluidSolvers, 6)) {
                        fluid.setSolver(static_cast<FluidSolverType>(solver));
                        if (fluid.getSolverType() == FluidSolverType::SPH) {
                            s.substeps = std::max(s.substeps, 8);
                            s.fluidFixedDt = std::min(s.fluidFixedDt, 1.0f / 240.0f);
                        }
                        if (fluid.getSolverType() == FluidSolverType::MPM) {
                            s.substeps = 1;
                            s.fluidFixedDt = std::min(s.fluidFixedDt, 1.0f / 1000.0f);
                        }
                        if (fluid.getSolverType() == FluidSolverType::FLIP) {
                            s.substeps = 1;
                            s.fluidFixedDt = std::max(s.fluidFixedDt, 1.0f / 120.0f);
                        }
                        if (fluid.getSolverType() == FluidSolverType::MPM2) {
                            s.substeps = 1;
                            s.fluidFixedDt = std::max(s.fluidFixedDt, 1.0f / 120.0f);
                        }
                    }

                    ImGui::SameLine();
                    if (ImGui::Button("Reset To Defaults##fluid")) {
                        fluid.resetParamsToSolverDefaults();

                        if (fluid.getSolverType() == FluidSolverType::MPM) {
                            s.substeps = 1;
                            s.fluidFixedDt = std::min(s.fluidFixedDt, 1.0f / 1000.0f);
                        }
                    }

                    FluidParams params = fluid.getParams();

                    const FluidSolverType activeSolver = fluid.getSolverType();
                    const bool isPbfSolver = (activeSolver == FluidSolverType::PBF);
                    const bool isWcsphSolver = (activeSolver == FluidSolverType::SPH);
                    const bool isPcisphSolver = (activeSolver == FluidSolverType::PCISPH);
                    const bool isMpmSolver = (activeSolver == FluidSolverType::MPM);
                    const bool isFlipSolver = (activeSolver == FluidSolverType::FLIP);
                    const bool isMpm2Solver = (activeSolver == FluidSolverType::MPM2);

                    if (isPbfSolver || isWcsphSolver || isPcisphSolver) {
                        const float sphRadius = 4.0f * std::max(1e-6f, params.particleRadius);
                        ImGui::Text("SPH Radius (h): %.6f", sphRadius);

                        if (isPcisphSolver) {
                            constexpr float gridCellSize = 0.02f;
                            const float ratio = sphRadius / gridCellSize;
                            ImGui::Text("Grid Cell Size: %.3f", gridCellSize);
                            if (ratio > 1.0f) {
                                ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "Warning: h/cell = %.2f", ratio);
                            } else {
                                ImGui::Text("h/cell: %.2f", ratio);
                            }
                        }
                    }

                    if (isFlipSolver) {
                        ImGui::TextUnformatted("FLIP (GPU): WIP");

                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("FLIP Params##fluid_flip_params")) {
                            ImGui::DragInt("Max Particles##fluid", &params.maxParticles, 64.0f, 1, 10'000'000);
                            ImGui::DragFloat("Radius##fluid", &params.particleRadius, 0.001f, 0.0001f, 1.0f, "%.4f");

                            ImGui::DragInt3("Grid Resolution XYZ##fluid", glm::value_ptr(params.flipGridResolution), 1.0f, 16, 255);

                            ImGui::DragInt("Pressure Iterations##fluid", &params.solverIterations, 1.0f, 1, 256);
                            ImGui::DragFloat("Viscosity (WIP)##fluid", &params.viscosity, 0.001f, 0.0f, 1000.0f, "%.4f");
                            ImGui::DragFloat3("Gravity##fluid", glm::value_ptr(params.gravity), 0.1f);
                        }
                    }

                    if (isMpm2Solver) {
                        ImGui::TextUnformatted("MPM2 (GPU): WIP");

                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("MPM2 Params##fluid_mpm2_params")) {
                            ImGui::DragInt("Max Particles##fluid_mpm2", &params.maxParticles, 64.0f, 1, 10'000'000);
                            ImGui::DragFloat("Radius##fluid_mpm2", &params.particleRadius, 0.001f, 0.0001f, 1.0f, "%.4f");

                            ImGui::DragInt3("Grid Resolution XYZ##fluid_mpm2", glm::value_ptr(params.flipGridResolution), 1.0f, 16, 255);

                            ImGui::DragInt("Substeps##fluid_mpm2", &params.mpm2Substeps, 1.0f, 1, 32);
                            ImGui::DragFloat("Stiffness##fluid_mpm2", &params.mpm2Stiffness, 0.01f, 0.0f, 100.0f, "%.3f");
                            ImGui::DragFloat("Rest Density##fluid_mpm2", &params.mpm2RestDensity, 0.01f, 0.0001f, 100.0f, "%.4f");
                            ImGui::DragFloat("Viscosity##fluid_mpm2", &params.mpm2Viscosity, 0.001f, 0.0f, 10.0f, "%.4f");
                            ImGui::SliderFloat("FLIP Ratio##fluid_mpm2", &params.mpm2FlipRatio, 0.0f, 1.0f, "%.3f");
                            ImGui::DragFloat3("Gravity##fluid_mpm2", glm::value_ptr(params.gravity), 0.1f);
                        }
                    }

                    if (isMpmSolver) {
                        ImGui::TextUnformatted("MPM (GPU): WIP");

                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("MPM Params##fluid_mpm_params")) {
                            ImGui::DragInt("Max Particles##fluid_mpm", &params.maxParticles, 64.0f, 1, 10'000'000);
                            ImGui::DragFloat("Radius##fluid_mpm", &params.particleRadius, 0.001f, 0.0001f, 1.0f, "%.4f");

                            ImGui::DragInt3("Grid Resolution XYZ##fluid_mpm", glm::value_ptr(params.mpmGridResolution), 1.0f, 16, 255);

                            ImGui::DragInt("Substeps##fluid_mpm", &params.mpmSubsteps, 1.0f, 1, 32);
                            ImGui::SliderFloat("FLIP Ratio##fluid_mpm", &params.mpmFlipRatio, 0.0f, 1.0f, "%.3f");
                            ImGui::DragFloat("Elastic Lambda##fluid_mpm", &params.mpmElasticLambda, 0.1f, 0.0f, 10000.0f, "%.6f");
                            ImGui::DragFloat("Elastic Mu##fluid_mpm", &params.mpmElasticMu, 0.0001f, 0.0f, 10000.0f, "%.8f");
                            ImGui::DragInt("Elastic Model##fluid_mpm", &params.mpmElasticModel, 1.0f, 0, 2);
                            ImGui::DragInt("Plastic Model##fluid_mpm", &params.mpmPlasticModel, 1.0f, 0, 2);
                            ImGui::DragFloat("Particle Volume0 (0=auto)##fluid_mpm", &params.mpmParticleVolume0, 1e-8f, 0.0f, 1.0f, "%.9f");
                            ImGui::DragFloat3("Gravity##fluid_mpm", glm::value_ptr(params.gravity), 0.1f);
                        }
                    }

                    if (!isFlipSolver && !isMpm2Solver && !isMpmSolver) {
                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("Fluid Params##fluid_params")) {
                            ImGui::DragInt("Max Particles##fluid", &params.maxParticles, 64.0f, 1, 10'000'000);

                            const char* radiusLabel = isPcisphSolver ? "Particle Radius##fluid" : "Radius##fluid";
                            const float radiusSpeed = isPcisphSolver ? 0.00025f : 0.001f;
                            const bool radiusEdited = ImGui::DragFloat(radiusLabel, &params.particleRadius, radiusSpeed, 0.0001f, 1.0f, "%.4f");

                            const bool restDensityDerived = isPbfSolver || isWcsphSolver;
                            if (restDensityDerived) {
                                const float pr = std::max(1e-6f, params.particleRadius);
                                const float d = 2.0f * pr;
                                params.restDensity = 1.0f / std::max(1e-6f, d * d * d);
                            }
                            ImGui::BeginDisabled(restDensityDerived);
                            ImGui::DragFloat("Rest Density##fluid", &params.restDensity, 1.0f, 0.0f, 100000.0f, "%.1f");
                            ImGui::EndDisabled();

                            ImGui::BeginDisabled(isPcisphSolver || isMpmSolver || isMpm2Solver);
                            ImGui::DragFloat("Viscosity##fluid", &params.viscosity, 0.001f, 0.0f, 1000.0f, "%.4f");
                            ImGui::EndDisabled();

                            if (isWcsphSolver) {
                                ImGui::DragFloat("WCSPH Stiffness##fluid", &params.wcsphStiffness, 1.0f, 0.0f, 5000.0f, "%.1f");
                                ImGui::DragFloat("WCSPH Near Stiffness##fluid", &params.wcsphNearStiffness, 1.0f, 0.0f, 5000.0f, "%.1f");
                                ImGui::DragFloat("WCSPH Max Accel (0=off)##fluid", &params.wcsphMaxA, 1.0f, 0.0f, 10000.0f, "%.1f");
                                params.wcsphStiffness = std::max(0.0f, params.wcsphStiffness);
                                params.wcsphNearStiffness = std::max(0.0f, params.wcsphNearStiffness);
                                params.wcsphMaxA = std::max(0.0f, params.wcsphMaxA);
                            }

                            const char* iterLabel = isPcisphSolver ? "PCISPH Iterations##fluid" : "Solver Iterations##fluid";
                            ImGui::DragInt(iterLabel, &params.solverIterations, 1.0f, 1, 64);
                            ImGui::DragFloat3("Gravity##fluid", glm::value_ptr(params.gravity), 0.1f);

                            if (isPbfSolver && radiusEdited) {
                                const float pr = std::max(1e-6f, params.particleRadius);
                                constexpr float refPr = 0.008f;
                                constexpr float refStepDt = 1.0f / 240.0f;

                                const float desiredStepDt = refStepDt * (pr / refPr);

                                const float dtFixed = std::clamp(s.fluidFixedDt, 1.0f / 2000.0f, 1.0f / 15.0f);
                                const int targetSubsteps = std::clamp(
                                    static_cast<int>(std::ceil(dtFixed / std::max(desiredStepDt, 1e-9f))),
                                    1,
                                    8
                                );
                                s.substeps = targetSubsteps;

                                params.solverIterations = 2;
                                params.maxNeighbors = 80;
                                params.maxNeighborsMax = 80;
                            }

                            if (isPbfSolver) {
                                ImGui::Checkbox("Auto Max Neighbors##fluid", &params.autoMaxNeighbors);
                                ImGui::DragInt("Max Neighbors##fluid", &params.maxNeighbors, 1.0f, 1, 8192);
                                ImGui::DragInt("Max Neighbors Cap##fluid", &params.maxNeighborsMax, 1.0f, 1, 8192);
                            }
                        }
                    }

                    if (isPbfSolver || isWcsphSolver) {
                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("Ghost Particles##fluid_ghost")) {
                            ImGui::Checkbox("Enable Ghost Particles##fluid", &params.enableGhostParticles);
                            ImGui::BeginDisabled(!params.enableGhostParticles);
                            ImGui::Checkbox("Show Ghost Particles##fluid", &params.showGhostParticles);
                            ImGui::DragInt("Ghost Layers##fluid", &params.ghostLayers, 1.0f, 1, 16);
                            ImGui::EndDisabled();
                        }

                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("Surface Tension##fluid_tension")) {
                            bool surfaceTension = params.enableSurfaceTension;
                            if (ImGui::Checkbox("Surface Tension##fluid", &surfaceTension)) {
                                params.enableSurfaceTension = surfaceTension;
                            }

                            ImGui::BeginDisabled(!params.enableSurfaceTension);
                            if (ImGui::SliderFloat("Tension Coeff##fluid", &params.surfaceTensionCoefficient, 0.0f, 0.1f, "%.4f")) {
                                params.surfaceTensionCoefficient = std::max(0.0f, params.surfaceTensionCoefficient);
                            }
                            if (ImGui::SliderFloat("Tension Threshold##fluid", &params.surfaceTensionThreshold, 0.01f, 2.0f, "%.2f")) {
                                params.surfaceTensionThreshold = std::max(0.0f, params.surfaceTensionThreshold);
                            }
                            ImGui::EndDisabled();
                        }

                        if (isPbfSolver) {
                            ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                            if (ImGui::CollapsingHeader("Foam / Splash##fluid_foam")) {
                                ImGui::Checkbox("Enable Foam / Splash##fluid", &params.enableFoam);

                                ImGui::BeginDisabled(!params.enableFoam);
                                ImGui::DragFloat("Impact Threshold##fluid_foam", &params.foamImpactThreshold, 0.01f, 0.0f, 10.0f, "%.3f");
                                ImGui::DragFloat("Drag##fluid_foam", &params.foamDrag, 0.005f, 0.0f, 5.0f, "%.3f");
                                ImGui::DragFloat("Buoyancy##fluid_foam", &params.foamBuoyancy, 0.01f, -10.0f, 10.0f, "%.3f");
                                ImGui::DragFloat("Lifetime##fluid_foam", &params.foamLifetime, 0.01f, 0.0f, 10.0f, "%.3f");
                                ImGui::DragFloat("Speed Limit##fluid_foam", &params.foamSpeedLimit, 0.01f, 0.0f, 20.0f, "%.3f");
                                ImGui::DragFloat("Normal Boost##fluid_foam", &params.foamNormalBoost, 0.01f, 0.0f, 10.0f, "%.3f");
                                ImGui::EndDisabled();

                                ImGui::Separator();

                                ImGui::Checkbox("Draw Foam In SSFR##fluid_foam", &m_ssfrDrawFoamParticles);
                                ImGui::DragFloat("Splash Intensity##fluid_foam", &m_ssfrSprayIntensity, 0.01f, 0.0f, 10.0f, "%.3f");
                                ImGui::DragFloat("Splash Speed Threshold##fluid_foam", &m_ssfrSpraySpeedThreshold, 0.01f, -1.0f, 10.0f, "%.3f");
                                ImGui::DragFloat("Splash Speed Softness##fluid_foam", &m_ssfrSpraySpeedSoftness, 0.01f, 0.0f, 5.0f, "%.3f");
                                ImGui::DragFloat("Splash Stretch Scale##fluid_foam", &m_ssfrSprayStretchScale, 0.001f, 0.0f, 1.0f, "%.3f");

                                params.foamImpactThreshold = std::max(0.0f, params.foamImpactThreshold);
                                params.foamDrag = std::max(0.0f, params.foamDrag);
                                params.foamLifetime = std::max(0.0f, params.foamLifetime);
                                params.foamSpeedLimit = std::max(0.0f, params.foamSpeedLimit);
                                params.foamNormalBoost = std::max(0.0f, params.foamNormalBoost);
                                m_ssfrSprayIntensity = std::max(0.0f, m_ssfrSprayIntensity);
                                m_ssfrSpraySpeedSoftness = std::max(0.0f, m_ssfrSpraySpeedSoftness);
                                m_ssfrSprayStretchScale = std::max(0.0f, m_ssfrSprayStretchScale);
                            }
                        }
                    }

                    if (isPbfSolver) {
                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("SDF Coupling (PBF)##fluid_pbf_sdf")) {
                            const bool hasSdf = !m_sdfEntries.empty();
                            ImGui::BeginDisabled(!hasSdf);

                            ImGui::Checkbox("Two-Way Coupling##fluid_pbf_sdf", &params.pbfSdfTwoWayCoupling);
                            ImGui::BeginDisabled(!params.pbfSdfTwoWayCoupling);
                            ImGui::DragFloat("Strength##fluid_pbf_sdf", &params.pbfSdfCouplingStrength, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Angular Strength##fluid_pbf_sdf", &params.pbfSdfCouplingAngularStrength, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Max Particle dV##fluid_pbf_sdf", &params.pbfSdfCouplingMaxParticleDeltaV, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Max Solid dV##fluid_pbf_sdf", &params.pbfSdfCouplingMaxSolidDeltaV, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Max Solid dOmega##fluid_pbf_sdf", &params.pbfSdfCouplingMaxSolidDeltaOmega, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Solid Linear Damping##fluid_pbf_sdf", &params.pbfSdfCouplingSolidLinearDamping, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Solid Angular Damping##fluid_pbf_sdf", &params.pbfSdfCouplingSolidAngularDamping, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Min Solid Rot (deg/frame)##fluid_pbf_sdf", &params.pbfSdfCouplingMinSolidRotationDegPerFrame, 0.05f, 0.0f, 90.0f, "%.3f");
                            ImGui::DragFloat("Max Solid Rot (deg/frame)##fluid_pbf_sdf", &params.pbfSdfCouplingMaxSolidRotationDegPerFrame, 0.05f, 0.0f, 90.0f, "%.3f");
                            ImGui::Checkbox("Keep Solids In Bounds##fluid_pbf_sdf", &params.pbfSdfKeepSolidsInBounds);

                            ImGui::EndDisabled();

                            params.pbfSdfCouplingStrength = std::max(0.0f, params.pbfSdfCouplingStrength);
                            params.pbfSdfCouplingAngularStrength = std::max(0.0f, params.pbfSdfCouplingAngularStrength);
                            params.pbfSdfCouplingMaxParticleDeltaV = std::max(0.0f, params.pbfSdfCouplingMaxParticleDeltaV);
                            params.pbfSdfCouplingMaxSolidDeltaV = std::max(0.0f, params.pbfSdfCouplingMaxSolidDeltaV);
                            params.pbfSdfCouplingMaxSolidDeltaOmega = std::max(0.0f, params.pbfSdfCouplingMaxSolidDeltaOmega);
                            params.pbfSdfCouplingSolidLinearDamping = std::max(0.0f, params.pbfSdfCouplingSolidLinearDamping);
                            params.pbfSdfCouplingSolidAngularDamping = std::max(0.0f, params.pbfSdfCouplingSolidAngularDamping);
                            if (!std::isfinite(params.pbfSdfCouplingMinSolidRotationDegPerFrame) || params.pbfSdfCouplingMinSolidRotationDegPerFrame < 0.0f) {
                                params.pbfSdfCouplingMinSolidRotationDegPerFrame = 0.0f;
                            }
                            params.pbfSdfCouplingMinSolidRotationDegPerFrame = std::clamp(params.pbfSdfCouplingMinSolidRotationDegPerFrame, 0.0f, 90.0f);
                            if (!std::isfinite(params.pbfSdfCouplingMaxSolidRotationDegPerFrame) || params.pbfSdfCouplingMaxSolidRotationDegPerFrame <= 0.0f) {
                                params.pbfSdfCouplingMaxSolidRotationDegPerFrame = 90.0f;
                            }
                            params.pbfSdfCouplingMaxSolidRotationDegPerFrame = std::clamp(params.pbfSdfCouplingMaxSolidRotationDegPerFrame, 0.0f, 90.0f);
                            if (params.pbfSdfCouplingMaxSolidRotationDegPerFrame > 0.0f) {
                                params.pbfSdfCouplingMinSolidRotationDegPerFrame = std::min(
                                    params.pbfSdfCouplingMinSolidRotationDegPerFrame,
                                    params.pbfSdfCouplingMaxSolidRotationDegPerFrame
                                );
                            }

                            ImGui::EndDisabled();
                            if (!hasSdf) {
                                ImGui::TextUnformatted("No SDF collider available");
                            }
                        }

                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("Triangle Colliders (PBF)##fluid_pbf_tri")) {
                            ImGui::Checkbox("Enable##fluid_pbf_tri", &params.pbfEnableTriangleColliders);
                            ImGui::DragFloat("Thickness##fluid_pbf_tri", &params.pbfTriangleColliderThickness, 0.0001f, 0.0f, 1.0f, "%.5f");
                            if (!std::isfinite(params.pbfTriangleColliderThickness) || params.pbfTriangleColliderThickness < 0.0f) {
                                params.pbfTriangleColliderThickness = std::max(0.0f, params.pbfTriangleColliderThickness);
                                if (!std::isfinite(params.pbfTriangleColliderThickness)) {
                                    params.pbfTriangleColliderThickness = 0.0f;
                                }
                            }

                            ImGui::Checkbox("Two-way Coupling##fluid_pbf_tri", &params.pbfTriangleTwoWayCoupling);
                            ImGui::BeginDisabled(!params.pbfTriangleTwoWayCoupling);
                            ImGui::DragFloat("Coupling Strength##fluid_pbf_tri", &params.pbfTriangleCouplingStrength, 0.01f, 0.0f, 100.0f, "%.3f");
                            ImGui::DragFloat("Coupling Angular##fluid_pbf_tri", &params.pbfTriangleCouplingAngularStrength, 0.01f, 0.0f, 100.0f, "%.3f");
                            ImGui::DragFloat("Max Particle dV##fluid_pbf_tri", &params.pbfTriangleCouplingMaxParticleDeltaV, 0.01f, 0.0f, 100.0f, "%.3f");

                            ImGui::DragFloat("Max Solid dV##fluid_pbf_tri", &params.pbfSdfCouplingMaxSolidDeltaV, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Max Solid dOmega##fluid_pbf_tri", &params.pbfSdfCouplingMaxSolidDeltaOmega, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Solid Linear Damping##fluid_pbf_tri", &params.pbfSdfCouplingSolidLinearDamping, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Solid Angular Damping##fluid_pbf_tri", &params.pbfSdfCouplingSolidAngularDamping, 0.05f, 0.0f, 1000.0f, "%.3f");
                            ImGui::DragFloat("Min Solid Rot (deg/frame)##fluid_pbf_tri", &params.pbfSdfCouplingMinSolidRotationDegPerFrame, 0.05f, 0.0f, 90.0f, "%.3f");
                            ImGui::DragFloat("Max Solid Rot (deg/frame)##fluid_pbf_tri", &params.pbfSdfCouplingMaxSolidRotationDegPerFrame, 0.05f, 0.0f, 90.0f, "%.3f");
                            ImGui::Checkbox("Keep Solids In Bounds##fluid_pbf_tri", &params.pbfSdfKeepSolidsInBounds);

                            if (m_selectedModel) {
                                m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});
                                m_modelPhysicsBodies.try_emplace(m_selectedModel, ModelPhysicsBody{});
                                ModelPhysicsBody& body = m_modelPhysicsBodies[m_selectedModel];
                                if (!body.enabled) {
                                    body.enabled = true;
                                    body.velocity = glm::vec3(0.0f);
                                    body.angularVelocity = glm::vec3(0.0f);
                                    body.initialized = false;
                                }
                            }

                            if (ImGui::Button("Clear##fluid_pbf_tri")) {
                                m_triangleColliderEntries.clear();
                                m_triangleColliderError.clear();
                            }

                            ImGui::SameLine();
                            bool canEditSelected = (m_selectedModel != nullptr);
                            ImGui::BeginDisabled(!canEditSelected);
                            if (ImGui::Button("Add/Replace Selected##fluid_pbf_tri")) {
                                try {
                                    if (!m_selectedModel) {
                                        throw std::runtime_error("No selected model");
                                    }

                                    TriangleColliderEntry* entry = nullptr;
                                    for (TriangleColliderEntry& e : m_triangleColliderEntries) {
                                        if (e.model == m_selectedModel) {
                                            entry = &e;
                                            break;
                                        }
                                    }
                                    if (!entry) {
                                        m_triangleColliderEntries.push_back(TriangleColliderEntry{});
                                        m_triangleColliderEntries.back().model = m_selectedModel;
                                        entry = &m_triangleColliderEntries.back();
                                    }

                                    entry->triangles.clear();
                                    entry->triangles.reserve(1024);
                                    appendModelTrianglesModelSpace(*m_selectedModel, entry->triangles);
                                    if (entry->triangles.empty()) {
                                        throw std::runtime_error("Selected model has no triangles");
                                    }
                                    m_triangleColliderError.clear();

                                    m_modelPhysicsEnableModelCollisions = true;

                                    {
                                        m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});
                                        m_modelPhysicsBodies.try_emplace(m_selectedModel, ModelPhysicsBody{});
                                        ModelPhysicsBody& body = m_modelPhysicsBodies[m_selectedModel];
                                        if (!body.enabled) {
                                            body.enabled = true;
                                            body.velocity = glm::vec3(0.0f);
                                            body.angularVelocity = glm::vec3(0.0f);
                                            body.initialized = false;
                                        }
                                    }

                                    for (const SdfEntry& sdfEntry : m_sdfEntries) {
                                        if (!sdfEntry.model) continue;
                                        if (!sdfVolumeValid(sdfEntry.volume)) continue;

                                        m_modelTransforms.try_emplace(sdfEntry.model, ModelTransformState{});
                                        m_modelPhysicsBodies.try_emplace(sdfEntry.model, ModelPhysicsBody{});
                                        ModelPhysicsBody& body = m_modelPhysicsBodies[sdfEntry.model];
                                        if (!body.enabled) {
                                            body.enabled = true;
                                            body.velocity = glm::vec3(0.0f);
                                            body.angularVelocity = glm::vec3(0.0f);
                                            body.initialized = false;
                                        }
                                    }
                                } catch (const std::exception& e) {
                                    m_triangleColliderError = e.what();
                                }
                            }
                            ImGui::SameLine();
                            if (ImGui::Button("Remove Selected##fluid_pbf_tri")) {
                                if (m_selectedModel) {
                                    m_triangleColliderEntries.erase(
                                        std::remove_if(
                                            m_triangleColliderEntries.begin(),
                                            m_triangleColliderEntries.end(),
                                            [&](const TriangleColliderEntry& e) { return e.model == m_selectedModel; }
                                        ),
                                        m_triangleColliderEntries.end()
                                    );
                                }
                            }
                            ImGui::EndDisabled();

                            uint64_t totalTris = 0u;
                            for (const TriangleColliderEntry& e : m_triangleColliderEntries) {
                                totalTris += static_cast<uint64_t>(e.triangles.size());
                            }
                            ImGui::Text("Triangle Colliders: %d", static_cast<int>(m_triangleColliderEntries.size()));
                            ImGui::Text("Total Triangles: %llu", static_cast<unsigned long long>(totalTris));
                            if (!m_triangleColliderError.empty()) {
                                ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%s", m_triangleColliderError.c_str());
                            }
                        }
                    }

                    if (s.enabled) {
                        ImGui::EndDisabled();
                    }

                    bool resetInjector = false;
                    if (isPbfSolver || isWcsphSolver || isMpmSolver || isMpm2Solver) {
                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("Emitter/Injector##fluid_injector")) {
                            ImGui::Checkbox("Water Column Injector##fluid", &params.emitterWaterColumn);
                            if (params.emitterWaterColumn) {
                                const glm::vec3 bmin = glm::min(params.boundsMin, params.boundsMax);
                                const glm::vec3 bmax = glm::max(params.boundsMin, params.boundsMax);

                                const char* injectorSides[] = {"X Min -> +X", "X Max -> -X"};
                                int side = std::clamp(params.emitterWaterSide, 0, 1);
                                if (ImGui::Combo("Injector Side##fluid", &side, injectorSides, 2)) {
                                    params.emitterWaterSide = side;
                                }

                                ImGui::DragFloat("Injector Radius##fluid", &params.emitterWaterRadius, 0.001f, 0.0f, 10.0f, "%.3f");
                                ImGui::DragFloat("Injector Center Y##fluid", &params.emitterWaterCenterY, 0.01f, bmin.y, bmax.y, "%.3f");
                                ImGui::DragFloat("Injector Center Z##fluid", &params.emitterWaterCenterZ, 0.01f, bmin.z, bmax.z, "%.3f");
                                ImGui::DragFloat("Injector Rate##fluid", &params.emitterWaterRate, 10.0f, 0.0f, 20000.0f, "%.0f");
                                ImGui::DragFloat("Injector Speed##fluid", &params.emitterWaterSpeed, 0.05f, 0.0f, 10.0f, "%.2f");

                                if (ImGui::Button("Reset Injector Accumulator##fluid")) {
                                    resetInjector = true;
                                }
                            }
                        }
                    }

                    if (isPbfSolver) {
                        ImGui::SetNextItemOpen(true, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("Initial Spawn (PBF)##fluid_pbf_initial_spawn")) {
                            ImGui::TextUnformatted("This affects initial fluid spawn only");

                            ImGui::Checkbox("Initial Spawn Enabled##fluid_pbf_initial", &params.pbfInitialSpawnEnabled);

                            static const char* spawnModes[] = {"All At Once", "Slow Fill"};
                            int spawnMode = params.pbfInitialSlowFill ? 1 : 0;
                            if (ImGui::Combo("Initial Spawn Mode##fluid_pbf_initial", &spawnMode, spawnModes, 2)) {
                                params.pbfInitialSlowFill = (spawnMode == 1);
                            }

                            ImGui::BeginDisabled(!params.pbfInitialSlowFill);
                            ImGui::DragFloat("Fill Rate##fluid_pbf_initial", &params.pbfInitialFillRate, 10.0f, 0.0f, 20000.0f, "%.0f");
                            params.pbfInitialFillRate = std::max(0.0f, params.pbfInitialFillRate);

                            ImGui::DragFloat3("Emitter Center##fluid_pbf_initial", glm::value_ptr(params.pbfInitialEmitterCenter), 0.01f);
                            ImGui::DragFloat("Emitter Radius##fluid_pbf_initial", &params.pbfInitialEmitterRadius, 0.001f, 0.0f, 10.0f, "%.3f");
                            ImGui::DragFloat("Emitter Speed##fluid_pbf_initial", &params.pbfInitialEmitterSpeed, 0.05f, 0.0f, 10.0f, "%.2f");
                            ImGui::DragFloat("Cone Angle (deg)##fluid_pbf_initial", &params.pbfInitialEmitterConeAngleDeg, 0.25f, 0.0f, 89.0f, "%.2f");
                            params.pbfInitialEmitterRadius = std::max(0.0f, params.pbfInitialEmitterRadius);
                            params.pbfInitialEmitterSpeed = std::max(0.0f, params.pbfInitialEmitterSpeed);
                            if (!std::isfinite(params.pbfInitialEmitterConeAngleDeg) || params.pbfInitialEmitterConeAngleDeg < 0.0f) {
                                params.pbfInitialEmitterConeAngleDeg = 0.0f;
                            }
                            params.pbfInitialEmitterConeAngleDeg = std::clamp(params.pbfInitialEmitterConeAngleDeg, 0.0f, 89.0f);
                            ImGui::EndDisabled();

                            if (ImGui::Button("Restart Initial Spawn##fluid_pbf_initial")) {
                                params.pbfInitialSpawnVersion++;
                            }
                        }
                    }

                    if (isWcsphSolver || isPcisphSolver) {
                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("Neighbors##fluid_neighbors")) {
                            ImGui::Checkbox("Auto Max Neighbors##fluid", &params.autoMaxNeighbors);
                            ImGui::DragInt("Max Neighbors##fluid", &params.maxNeighbors, 1.0f, 1, 8192);
                            ImGui::DragInt("Max Neighbors Cap##fluid", &params.maxNeighborsMax, 1.0f, 1, 8192);
                        }
                    }

                    if (isPbfSolver) {
                        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                        if (ImGui::CollapsingHeader("Anisotropy (PBF)##fluid_aniso")) {
                            ImGui::Checkbox("Anisotropic Kernel (PBF)##fluid", &params.enableAnisotropicKernel);
                            ImGui::BeginDisabled(!params.enableAnisotropicKernel);
                            ImGui::DragFloat("Ani Base Radius Scale##fluid", &params.anisotropicBaseRadiusScale, 0.01f, 0.0f, 10.0f, "%.2f");
                            ImGui::DragFloat("Ani Max Ratio##fluid", &params.anisotropicMaxRatio, 0.05f, 1.0f, 20.0f, "%.2f");
                            ImGui::DragFloat("Ani Min Scale##fluid", &params.anisotropicMinScale, 0.01f, 0.0f, 2.0f, "%.2f");
                            ImGui::DragFloat("Ani Max Scale##fluid", &params.anisotropicMaxScale, 0.01f, 0.0f, 2.0f, "%.2f");
                            ImGui::DragFloat("Ani Neighbor Threshold##fluid", &params.anisotropicNeighborThreshold, 0.25f, 0.0f, 128.0f, "%.2f");
                            params.anisotropicBaseRadiusScale = std::max(0.0f, params.anisotropicBaseRadiusScale);
                            params.anisotropicMaxRatio = std::max(1.0f, params.anisotropicMaxRatio);
                            params.anisotropicMinScale = std::max(0.0f, params.anisotropicMinScale);
                            params.anisotropicMaxScale = std::max(0.0f, params.anisotropicMaxScale);
                            params.anisotropicNeighborThreshold = std::max(0.0f, params.anisotropicNeighborThreshold);
                            ImGui::EndDisabled();
                        }
                    }

                    ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                    if (ImGui::CollapsingHeader("Bounds##fluid_bounds")) {
                        ImGui::DragFloat3("Bounds Min##fluid", glm::value_ptr(params.boundsMin), 0.01f);
                        ImGui::DragFloat3("Bounds Max##fluid", glm::value_ptr(params.boundsMax), 0.01f);
                        ImGui::Checkbox("Show Bounds Overlay##fluid", &showFluidBoundsOverlay);
                    }

                    ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
                    if (ImGui::CollapsingHeader("Inner Bounds##fluid_inner")) {
                        static const char* innerItems[] = {"None", "Sphere", "Cylinder"};
                        int innerType = std::clamp(params.innerBoundsType, 0, 2);
                        if (ImGui::Combo("Inner Bounds##fluid", &innerType, innerItems, 3)) {
                            params.innerBoundsType = innerType;
                        }

                        ImGui::BeginDisabled(params.innerBoundsType == 0);

                        if (params.innerBoundsType == 2) {
                            static const char* axisItems[] = {"X", "Y", "Z"};
                            int axis = std::clamp(params.innerCylinderAxis, 0, 2);
                            if (ImGui::Combo("Cylinder Axis##fluid", &axis, axisItems, 3)) {
                                params.innerCylinderAxis = axis;
                            }
                        }

                        ImGui::DragFloat3("Inner Center##fluid", glm::value_ptr(params.innerBoundsCenter), 0.01f);
                        ImGui::DragFloat("Inner Radius##fluid", &params.innerBoundsRadius, 0.01f, 0.0f, 1000.0f, "%.3f");

                        if (ImGui::Button("Fit Inner To Box##fluid")) {
                            const glm::vec3 bmin = glm::min(params.boundsMin, params.boundsMax);
                            const glm::vec3 bmax = glm::max(params.boundsMin, params.boundsMax);
                            const glm::vec3 center = 0.5f * (bmin + bmax);
                            const glm::vec3 ext = glm::max(bmax - bmin, glm::vec3(1e-6f));

                            params.innerBoundsCenter = center;
                            if (params.innerBoundsType == 1) {
                                params.innerBoundsRadius = 0.5f * std::min(std::min(ext.x, ext.y), ext.z);
                            } else if (params.innerBoundsType == 2) {
                                int axis = std::clamp(params.innerCylinderAxis, 0, 2);
                                float r = 0.0f;
                                if (axis == 0) {
                                    r = 0.5f * std::min(ext.y, ext.z);
                                } else if (axis == 1) {
                                    r = 0.5f * std::min(ext.x, ext.z);
                                } else {
                                    r = 0.5f * std::min(ext.x, ext.y);
                                }
                                params.innerBoundsRadius = r;
                            }
                        }

                        ImGui::EndDisabled();
                    }

                    ImGui::Separator();
                    ImGui::TextDisabled("Model Physics moved to its own panel. View \u2192 Model Physics.");
                    if (ImGui::SmallButton("Open Model Physics Panel")) {
                        m_showModelPhysicsPanel = true;
                    }
                    ImGui::TextUnformatted("Fluid rendering controls are available in the Render tab.");

                    if (!fluidParamsEqual(params, fluid.getParams()) || resetInjector) {
                        m_pendingFluidParams.pending = true;
                        m_pendingFluidParams.resetEmitter = m_pendingFluidParams.resetEmitter || resetInjector;
                        m_pendingFluidParams.params = params;
                    }
                    ImGui::Text("Active: %s", fluid.getActiveSolverName());

                    if (s.enabled) {
                        ImGui::BeginDisabled(true);
                    }
                }

                ImGui::EndDisabled();
            }
        }

                ImGui::EndTabItem();
            }

            ImGui::EndTabBar();
        }

        ImGui::End();
    }

    // =====================================================================
    // Model Physics -- standalone floating panel.
    //
    // The entire system is gated by the presence of at least one SDF
    // collider: without an SDF there is no collision geometry, so the
    // controls below are greyed out until the user has run SDF build.
    //
    // Bounds default to the active fluid simulation's bounds and keep
    // tracking them while Auto-Sync is on; turning Auto-Sync off lets the
    // user set a custom collision box that is independent of the fluid.
    // =====================================================================
    if (m_showModelPhysicsPanel) {
        ImGui::SetNextWindowSize(ImVec2(360.0f, 560.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowPos(ImVec2(440.0f, 80.0f), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Model Physics", &m_showModelPhysicsPanel)) {
            const bool hasSdf = !m_sdfEntries.empty();

            FluidSimulation* fluidPtr = nullptr;
            FluidParams fp{};
            bool fluidActive = false;
            if (m_simulationPipeline) {
                const SimulationSettings& ss = m_simulationPipeline->settings();
                if (ss.type == SimulationType::Fluid) {
                    fluidPtr = &m_simulationPipeline->fluid();
                    fp = fluidPtr->getParams();
                    fluidActive = true;
                }
            }

            if (m_modelPhysicsBoundsAutoSync && fluidActive) {
                m_modelPhysicsGlobalBoundsMin = fp.boundsMin;
                m_modelPhysicsGlobalBoundsMax = fp.boundsMax;
            }

            if (!hasSdf) {
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f),
                    "SDF not generated.");
                ImGui::TextDisabled("Go to Simulation \u2192 Fluid \u2192 SDF Colliders \u2192 Build SDF.");
            } else {
                ImGui::TextColored(ImVec4(0.45f, 0.9f, 0.45f, 1.0f),
                    "SDF ready  \u2022  %d collider(s)",
                    static_cast<int>(m_sdfEntries.size()));
            }

            ImGui::Separator();

            ImGui::BeginDisabled(!hasSdf);

            // ---------- System toggles ----------
            ImGui::Checkbox("Enable Model Physics##mp_system", &m_modelPhysicsSystemEnabled);
            ImGui::SameLine();
            ImGui::TextDisabled("(?)");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Master switch. Runs rigid-body integration and "
                                   "collision resolution on models that have a body enabled.");
            }

            ImGui::Checkbox("Object-Object Collisions##mp_sys", &m_modelPhysicsEnableModelCollisions);
            ImGui::SameLine();
            ImGui::TextDisabled("(?)");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Resolve collisions between physics-enabled models "
                                   "using their SDFs / mesh geometry.");
            }

            ImGui::BeginDisabled(!fluidActive);
            bool twoWay = fp.pbfSdfTwoWayCoupling;
            if (ImGui::Checkbox("Two-Way Fluid Coupling##mp_sys", &twoWay)) {
                fp.pbfSdfTwoWayCoupling = twoWay;
                if (fp.pbfEnableTriangleColliders) {
                    fp.pbfTriangleTwoWayCoupling = twoWay;
                }
                if (fluidPtr) fluidPtr->setParams(fp);
            }
            ImGui::SameLine();
            ImGui::TextDisabled("(?)");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Fluid pushes rigid bodies and bodies push fluid. "
                                   "Requires SDF + active fluid simulation.");
            }
            ImGui::EndDisabled();
            if (!fluidActive) {
                ImGui::Indent();
                ImGui::TextDisabled("Start a Fluid simulation to enable coupling.");
                ImGui::Unindent();
            }

            ImGui::Checkbox("Show Bounds Overlay##mp_sys", &showModelPhysicsBoundsOverlay);

            ImGui::Separator();

            // ---------- Simulation Bounds ----------
            ImGui::TextUnformatted("Simulation Bounds");
            ImGui::BeginDisabled(!fluidActive);
            ImGui::Checkbox("Auto-Sync From Fluid##mp_bounds", &m_modelPhysicsBoundsAutoSync);
            ImGui::EndDisabled();
            if (!fluidActive) {
                ImGui::Indent();
                ImGui::TextDisabled("Auto-sync requires an active Fluid simulation.");
                ImGui::Unindent();
            }

            ImGui::BeginDisabled(m_modelPhysicsBoundsAutoSync && fluidActive);
            ImGui::DragFloat3("Min##mp_bounds", glm::value_ptr(m_modelPhysicsGlobalBoundsMin), 0.05f);
            ImGui::DragFloat3("Max##mp_bounds", glm::value_ptr(m_modelPhysicsGlobalBoundsMax), 0.05f);
            ImGui::EndDisabled();

            if (fluidActive) {
                if (ImGui::SmallButton("Copy From Fluid##mp_bounds")) {
                    m_modelPhysicsGlobalBoundsMin = fp.boundsMin;
                    m_modelPhysicsGlobalBoundsMax = fp.boundsMax;
                }
            }

            ImGui::Separator();

            // ---------- Selected Body ----------
            if (!m_selectedModel) {
                ImGui::TextUnformatted("Selected Body: <none>");
                ImGui::TextDisabled("Select a model from the Models panel.");
            } else {
                ImGui::Text("Selected Body: %s", m_selectedModel->getName().c_str());
                m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});
                m_modelPhysicsBodies.try_emplace(m_selectedModel, ModelPhysicsBody{});
                ModelPhysicsBody& body = m_modelPhysicsBodies[m_selectedModel];
                applyModelMassDefaults(m_selectedModel, body);

                bool bodyEnabled = body.enabled;
                if (ImGui::Checkbox("Enable For Selected##mp_body", &bodyEnabled)) {
                    body.enabled = bodyEnabled;
                    if (bodyEnabled) {
                        body.velocity = glm::vec3(0.0f);
                        body.angularVelocity = glm::vec3(0.0f);
                        body.initialized = false;
                    }
                }

                if (ImGui::Checkbox("Kinematic (Static)##mp_body", &body.kinematic)) {
                    if (body.kinematic) {
                        body.velocity = glm::vec3(0.0f);
                        body.angularVelocity = glm::vec3(0.0f);
                    }
                }

                {
                    const std::string modelName = m_selectedModel->getName();
                    float mass = getModelMassSetting(modelName, body.mass);
                    if (ImGui::DragFloat("Mass##mp_body", &mass, 0.1f, 0.001f, 10000.0f, "%.3f")) {
                        const bool done = ImGui::IsItemDeactivatedAfterEdit();
                        setModelMassSetting(modelName, mass, done);
                        body.mass = getModelMassSetting(modelName, mass);
                    }
                }

                if (ImGui::Button("Reset Velocity##mp_body")) body.velocity = glm::vec3(0.0f);
                ImGui::SameLine();
                if (ImGui::Button("Reset Angular##mp_body")) body.angularVelocity = glm::vec3(0.0f);
                ImGui::TextDisabled("Velocity: %.3f  %.3f  %.3f", body.velocity.x, body.velocity.y, body.velocity.z);
                ImGui::TextDisabled("Angular: %.3f  %.3f  %.3f", body.angularVelocity.x, body.angularVelocity.y, body.angularVelocity.z);
            }

            ImGui::Separator();
            if (ImGui::Button("Disable All Bodies##mp")) {
                for (auto& kv : m_modelPhysicsBodies) {
                    kv.second.enabled = false;
                }
            }

            ImGui::EndDisabled(); // hasSdf gate
        }
        ImGui::End();
    }

        const float leftX = m_showMainPanel ? leftWidth : 0.0f;
        const float maxRightW = std::max(rightMinW, io.DisplaySize.x - leftX - viewportMinW);
        if (showRightPanels) {
            rightWidth = std::clamp(std::max(220.0f, m_inspectorWidth), rightMinW, maxRightW);
        } else {
            rightWidth = 0.0f;
        }

        float rightX = showRightPanels ? (io.DisplaySize.x - rightWidth) : io.DisplaySize.x;
        m_inspectorWidth = rightWidth;

        if (showRightPanels) {
            const float widthSplitterW = 8.0f;
            ImGui::SetNextWindowPos(ImVec2(rightX - widthSplitterW, menuBarHeight), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(widthSplitterW, availH), ImGuiCond_Always);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
            ImGui::Begin(
                "##right_panel_width_splitter",
                nullptr,
                ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_NoTitleBar |
                    ImGuiWindowFlags_NoScrollbar |
                    ImGuiWindowFlags_NoScrollWithMouse |
                    ImGuiWindowFlags_NoCollapse |
                    ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoBringToFrontOnFocus |
                    ImGuiWindowFlags_NoNavFocus |
                    ImGuiWindowFlags_NoBackground);
            ImGui::InvisibleButton("##right_panel_width_splitter_btn", ImVec2(widthSplitterW, availH));
            const bool widthActive = ImGui::IsItemActive();
            const bool widthHovered = ImGui::IsItemHovered();
            static float widthSplitterDragStartWidth = 0.0f;
            static float widthSplitterDragStartMouseX = 0.0f;
            if (widthHovered || widthActive) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            }
            if (ImGui::IsItemActivated()) {
                widthSplitterDragStartWidth = rightWidth;
                widthSplitterDragStartMouseX = io.MousePos.x;
            }
            if (widthActive) {
                rightWidth = std::clamp(widthSplitterDragStartWidth - (io.MousePos.x - widthSplitterDragStartMouseX), rightMinW, maxRightW);
                rightX = io.DisplaySize.x - rightWidth;
                m_inspectorWidth = rightWidth;
            }
            const bool widthDeactivated = ImGui::IsItemDeactivated();
            ImGui::End();
            ImGui::PopStyleVar();

            const ImU32 widthLineCol = widthActive
                ? IM_COL32(124, 174, 220, 255)
                : (widthHovered ? IM_COL32(104, 150, 196, 230) : IM_COL32(82, 96, 112, 150));
            ImGui::GetForegroundDrawList()->AddLine(
                ImVec2(rightX, menuBarHeight),
                ImVec2(rightX, menuBarHeight + availH),
                widthLineCol,
                widthActive || widthHovered ? 2.0f : 1.0f);
            if (widthDeactivated) {
                saveUserSettings();
            }
        }

        const float viewportX = leftX;
        const float viewportW = std::max(1.0f, rightX - viewportX);
        if (viewportW > 1.0f && availH > 1.0f) {
            ImGui::SetNextWindowPos(ImVec2(viewportX, menuBarHeight), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(viewportW, availH), ImGuiCond_Always);
            ImGui::Begin(
                "Viewport",
                nullptr,
                ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_NoTitleBar |
                    ImGuiWindowFlags_NoScrollbar |
                    ImGuiWindowFlags_NoScrollWithMouse |
                    ImGuiWindowFlags_NoCollapse |
                    ImGuiWindowFlags_NoBackground |
                    ImGuiWindowFlags_NoInputs |
                    ImGuiWindowFlags_NoBringToFrontOnFocus |
                    ImGuiWindowFlags_NoNavFocus);
            ImGui::End();
        }

        if (m_showModelStatePanel) {
            const float maxModelStateH = m_showInspectorPanel ? std::max(modelStateMinH, availH - inspectorMinH) : availH;

            modelStateH = std::clamp(modelStateH, modelStateMinH, maxModelStateH);

            ImGui::SetNextWindowPos(ImVec2(rightX, menuBarHeight), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(rightWidth, modelStateH), ImGuiCond_Always);
            ImGui::SetNextWindowSizeConstraints(ImVec2(220.0f, modelStateMinH), ImVec2(io.DisplaySize.x, availH));
            ImGui::Begin(
                "Models",
                nullptr,
                ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_NoSavedSettings);
            {
                const float x = ImGui::GetWindowPos().x;
                const float w = ImGui::GetWindowSize().x;
                rightX = x;
                rightWidth = w;
                m_inspectorWidth = w;
            }

                if (!m_scene) {
                    ImGui::Text("No scene");
                } else {
                    const auto& models = m_scene->getModels();
                    if (!models.empty()) {
                        // Only clamp an out-of-range index; -1 is a
                        // legitimate "no selection" state that puts
                        // WASD into fly mode (see updateCamera).
                        if (m_selectedModelIndex >= static_cast<int>(models.size())) {
                            m_selectedModelIndex = -1;
                            m_selectedModel = nullptr;
                        } else if (m_selectedModelIndex >= 0) {
                            m_selectedModel = models[static_cast<size_t>(m_selectedModelIndex)].get();
                        } else {
                            m_selectedModel = nullptr;
                        }

                        if (ImGui::BeginListBox("Models##models_panel_models", ImVec2(-FLT_MIN, -100.0f))) {
                            for (int i = 0; i < static_cast<int>(models.size()); i++) {
                                Model* ptr = models[static_cast<size_t>(i)].get();
                                const bool selected = (i == m_selectedModelIndex);
                                std::string label = std::to_string(i) + ": " + (ptr ? ptr->getName() : std::string("<null>"));

                                if (ImGui::Selectable(label.c_str(), selected)) {
                                    if (selected) {
                                        // Click again on the current
                                        // row -> deselect. Leaves the
                                        // list with no selection and
                                        // hands WASD back to fly.
                                        m_selectedModelIndex = -1;
                                        m_selectedModel = nullptr;
                                        m_selectedMaterialIndex = 0;
                                    } else {
                                        m_selectedModelIndex = i;
                                        m_selectedModel = ptr;
                                        m_selectedMaterialIndex = 0;
                                        if (m_selectedModel) {
                                            m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});
                                        }
                                    }
                                }
                                if (selected) {
                                    ImGui::SetItemDefaultFocus();
                                }
                                if (selected && ptr) {
                                    const auto& materials = ptr->getMaterials();
                                    const std::vector<uint32_t> materialUseCounts = ptr->getMaterialPrimitiveUseCounts();
                                    if (!materials.empty()) {
                                        ImGui::Indent(16.0f);
                                        for (int materialIndex = 0; materialIndex < static_cast<int>(materials.size()); materialIndex++) {
                                            const uint32_t primitiveUseCount =
                                                materialIndex < static_cast<int>(materialUseCounts.size())
                                                    ? materialUseCounts[static_cast<size_t>(materialIndex)]
                                                    : 0u;
                                            if (primitiveUseCount == 0u) {
                                                continue;
                                            }
                                            const PBRMaterial& material = materials[static_cast<size_t>(materialIndex)];
                                            std::string materialLabel = "mat " + std::to_string(materialIndex) + ": ";
                                            materialLabel += material.name.empty() ? std::string("<unnamed>") : material.name;
                                            if (!material.semantic.empty()) {
                                                materialLabel += " [" + material.semantic + "]";
                                            }
                                            materialLabel += " (" + std::to_string(primitiveUseCount) + " prims)";
                                            materialLabel += "##models_panel_material_" + std::to_string(i) + "_" + std::to_string(materialIndex);

                                            const bool materialSelected = (materialIndex == m_selectedMaterialIndex);
                                            if (ImGui::Selectable(materialLabel.c_str(), materialSelected)) {
                                                m_selectedModelIndex = i;
                                                m_selectedModel = ptr;
                                                m_selectedMaterialIndex = materialIndex;
                                                m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});
                                            }
                                        }
                                        ImGui::Unindent(16.0f);
                                    }
                                }
                            }
                            ImGui::EndListBox();
                        }

                        const bool validSelection = (m_selectedModelIndex >= 0 && m_selectedModelIndex < static_cast<int>(models.size()));
                        if (!validSelection) {
                            ImGui::BeginDisabled();
                        }
                        if (ImGui::Button("Deselect##models_panel")) {
                            m_selectedModelIndex = -1;
                            m_selectedModel = nullptr;
                            m_selectedMaterialIndex = 0;
                        }
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                            ImGui::SetTooltip(
                                "Clear selection so WASD/QE fly the camera\n"
                                "without colliding with the G/R/S modal.\n"
                                "(Tip: clicking the selected row also deselects.)");
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Delete Selected##models_panel")) {
                            m_pendingModelOp.pending = true;
                            m_pendingModelOp.clear = false;
                            m_pendingModelOp.index = m_selectedModelIndex;
                        }
                        const bool validMaterialSelection =
                            validSelection &&
                            m_selectedModel &&
                            m_selectedMaterialIndex >= 0 &&
                            m_selectedMaterialIndex < static_cast<int>(m_selectedModel->getMaterials().size()) &&
                            m_selectedMaterialIndex < static_cast<int>(m_selectedModel->getMaterialPrimitiveUseCounts().size()) &&
                            m_selectedModel->getMaterialPrimitiveUseCounts()[static_cast<size_t>(m_selectedMaterialIndex)] > 0u;
                        if (validSelection && !validMaterialSelection) {
                            ImGui::BeginDisabled();
                        }
                        if (ImGui::Button("Delete Material Geometry##models_panel")) {
                            m_pendingMaterialGeometryDelete.pending = true;
                            m_pendingMaterialGeometryDelete.model = m_selectedModel;
                            m_pendingMaterialGeometryDelete.materialIndex = m_selectedMaterialIndex;
                        }
                        if (validSelection && !validMaterialSelection) {
                            ImGui::EndDisabled();
                        }
                        if (!validSelection) {
                            ImGui::EndDisabled();
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Clear Models##models_panel")) {
                            m_pendingModelOp.pending = true;
                            m_pendingModelOp.clear = true;
                            m_pendingModelOp.index = -1;
                        }
                    } else {
                        // Empty model list -> there is nothing to
                        // select; make sure cached pointers follow.
                        m_selectedModelIndex = -1;
                        m_selectedModel = nullptr;
                    }
                }

            ImGui::End();

        }

        if (m_showInspectorPanel) {
            const float inspectorY = menuBarHeight + (m_showModelStatePanel ? modelStateH : 0.0f);
            const float inspectorH = std::max(1.0f, availH - (m_showModelStatePanel ? modelStateH : 0.0f));

            ImGui::SetNextWindowPos(ImVec2(rightX, inspectorY), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(rightWidth, inspectorH), ImGuiCond_Always);
            ImGui::SetNextWindowSizeConstraints(ImVec2(220.0f, inspectorMinH), ImVec2(io.DisplaySize.x, availH));
            ImGui::Begin(
                "Inspector",
                nullptr,
                ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_NoSavedSettings);
            {
                const float x = ImGui::GetWindowPos().x;
                const float w = ImGui::GetWindowSize().x;
                rightX = x;
                rightWidth = w;
                m_inspectorWidth = w;
            }
 
             if (ImGui::BeginTabBar("##inspector_tabs")) {
                 if (ImGui::BeginTabItem("Assets")) {
 
                     if (ImGui::CollapsingHeader("Textures")) {
                         static const char* importTypes[] = {
                             "BaseColor (sRGB)",
                             "Normal (Linear)",
                             "MetallicRoughness (Linear)",
                             "Occlusion (Linear)",
                             "Emissive (sRGB)"
                         };
                         const int importTypeCount = static_cast<int>(sizeof(importTypes) / sizeof(importTypes[0]));
 
                         ImGui::Text("Texture Path:");
                         ImGui::SetNextItemWidth(-160);
                         ImGui::InputText("##texture_path", m_texturePathInput, sizeof(m_texturePathInput));
                         ImGui::SameLine();
                         if (ImGui::Button("Browse##texture")) {
                             openFileBrowser(FileBrowserMode::Texture, [this](const std::string& fullPath) {
                                 strncpy(m_texturePathInput, fullPath.c_str(), sizeof(m_texturePathInput) - 1);
                                 m_texturePathInput[sizeof(m_texturePathInput) - 1] = '\0';
                             });
                         }
                         ImGui::SameLine();
            if (ImGui::Button("Import")) {
                if (strlen(m_texturePathInput) > 0) {
                    VkFormat fmt = VK_FORMAT_R8G8B8A8_SRGB;
                    if (m_textureImportType == 1 || m_textureImportType == 2 || m_textureImportType == 3) {
                        fmt = VK_FORMAT_R8G8B8A8_UNORM;
                    }

                    try {
                        std::string path(m_texturePathInput);
                        std::string name;
                        try {
                            name = std::filesystem::path(path).filename().string();
                        } catch (...) {
                            name = path;
                        }

                        ImportedTexture entry;
                        entry.name = name;
                        entry.path = path;
                        entry.format = fmt;
                        entry.image = Image::createTextureImageWithFormat(*m_context, path, fmt, true);
                        m_importedTextures.push_back(std::move(entry));
                    } catch (const std::exception& e) {
                        std::cerr << "Failed to import texture: " << e.what() << std::endl;
                    }
                }
            }

            ImGui::Combo("Import Type", &m_textureImportType, importTypes, importTypeCount);

            if (!m_importedTextures.empty()) {
                std::vector<const char*> texItems;
                texItems.reserve(m_importedTextures.size() + 1);
                texItems.push_back("None");
                for (auto& t : m_importedTextures) {
                    texItems.push_back(t.name.c_str());
                }

                ImGui::Separator();
                ImGui::Text("Overrides (apply to selected model)");

                const int texItemCount = static_cast<int>(texItems.size());

                int baseColorSel = m_overrideBaseColorTex + 1;
                int normalSel = m_overrideNormalTex + 1;
                int mrSel = m_overrideMetallicRoughnessTex + 1;
                int occSel = m_overrideOcclusionTex + 1;
                int emiSel = m_overrideEmissiveTex + 1;

                baseColorSel = std::clamp(baseColorSel, 0, texItemCount - 1);
                normalSel = std::clamp(normalSel, 0, texItemCount - 1);
                mrSel = std::clamp(mrSel, 0, texItemCount - 1);
                occSel = std::clamp(occSel, 0, texItemCount - 1);
                emiSel = std::clamp(emiSel, 0, texItemCount - 1);

                if (ImGui::Combo("BaseColor", &baseColorSel, texItems.data(), texItemCount)) {
                    m_overrideBaseColorTex = baseColorSel - 1;
                }
                if (ImGui::Combo("Normal", &normalSel, texItems.data(), texItemCount)) {
                    m_overrideNormalTex = normalSel - 1;
                }
                if (ImGui::Combo("MetallicRoughness", &mrSel, texItems.data(), texItemCount)) {
                    m_overrideMetallicRoughnessTex = mrSel - 1;
                }
                if (ImGui::Combo("Occlusion", &occSel, texItems.data(), texItemCount)) {
                    m_overrideOcclusionTex = occSel - 1;
                }
                if (ImGui::Combo("Emissive", &emiSel, texItems.data(), texItemCount)) {
                    m_overrideEmissiveTex = emiSel - 1;
                }

                if (ImGui::Button("Apply Overrides")) {
                    if (m_selectedModel && m_pbrRenderer) {
                        m_pendingTextureOverride.model = m_selectedModel;
                        m_pendingTextureOverride.baseColorTex = m_overrideBaseColorTex;
                        m_pendingTextureOverride.normalTex = m_overrideNormalTex;
                        m_pendingTextureOverride.metallicRoughnessTex = m_overrideMetallicRoughnessTex;
                        m_pendingTextureOverride.occlusionTex = m_overrideOcclusionTex;
                        m_pendingTextureOverride.emissiveTex = m_overrideEmissiveTex;
                        m_pendingTextureOverride.pending = true;
                    }
                }

                ImGui::SameLine();
                if (ImGui::Button("Clear Overrides")) {
                    m_overrideBaseColorTex = -1;
                    m_overrideNormalTex = -1;
                    m_overrideMetallicRoughnessTex = -1;
                    m_overrideOcclusionTex = -1;
                    m_overrideEmissiveTex = -1;
                }
            } else {
                ImGui::Text("Imported textures: 0");
            }
        }

        if (ImGui::CollapsingHeader("Load Model")) {
            if (!m_asyncImportStatus.empty()) {
                ImGui::TextDisabled("%s", m_asyncImportStatus.c_str());
            }
            if (!m_asyncImportError.empty()) {
                ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.25f, 1.0f), "%s", m_asyncImportError.c_str());
            }

            // Path input
            ImGui::Text("Model Path:");
            ImGui::SetNextItemWidth(-80);
            ImGui::InputText("##path", m_modelPathInput, sizeof(m_modelPathInput));
            ImGui::SameLine();
            if (ImGui::Button("Load")) {
                if (strlen(m_modelPathInput) > 0) {
                    queueModelLoad(m_modelPathInput);
                    // Add to recent files
                    std::string path(m_modelPathInput);
                    auto it = (std::find)(m_recentFiles.begin(), m_recentFiles.end(), path);
                    if (it != m_recentFiles.end()) {
                        m_recentFiles.erase(it);
                    }
                    m_recentFiles.insert(m_recentFiles.begin(), path);
                    if (m_recentFiles.size() > 10) {
                        m_recentFiles.pop_back();
                    }
                }
            }
            if (ImGui::Button("Browse...")) {
                openFileBrowser(FileBrowserMode::Model, [this](const std::string& fullPath) {
                    strncpy(m_modelPathInput, fullPath.c_str(), sizeof(m_modelPathInput) - 1);
                    m_modelPathInput[sizeof(m_modelPathInput) - 1] = '\0';
                    queueModelLoad(fullPath);

                    auto it = (std::find)(m_recentFiles.begin(), m_recentFiles.end(), fullPath);
                    if (it != m_recentFiles.end()) {
                        m_recentFiles.erase(it);
                    }
                    m_recentFiles.insert(m_recentFiles.begin(), fullPath);
                    if (m_recentFiles.size() > 10) {
                        m_recentFiles.pop_back();
                    }
                });
            }
        }

        // Recent files
        if (!m_recentFiles.empty() && ImGui::TreeNode("Recent Files")) {
            for (size_t i = 0; i < m_recentFiles.size(); i++) {
                const auto& file = m_recentFiles[i];

                std::string filename;
                try {
                    filename = std::filesystem::path(file).filename().string();
                } catch (...) {
                    filename.clear();
                }

                const std::string displayName = filename.empty() ? std::string("(unnamed)") : filename;
                const std::string label = displayName + "##recent_" + std::to_string(i);

                if (ImGui::Selectable(label.c_str())) {
                    strncpy(m_modelPathInput, file.c_str(), sizeof(m_modelPathInput) - 1);
                    m_modelPathInput[sizeof(m_modelPathInput) - 1] = '\0';
                    queueModelLoad(file);
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("%s", file.c_str());
                }
            }
            ImGui::TreePop();
        }

        if (ImGui::CollapsingHeader("SSFR Debug")) {
            if (m_screenSpaceFluidRenderer && (m_fluidRenderMode == FluidRenderMode::SSFR)) {
                const auto roiDbg = m_screenSpaceFluidRenderer->getRoiDebugInfo(m_currentFrame);
                ImGui::Text("Full Dispatch: %ux%u", roiDbg.fullDispatchW, roiDbg.fullDispatchH);
                ImGui::Text("ROI Dispatch: %ux%u", roiDbg.dispatchW, roiDbg.dispatchH);
                ImGui::Text("ROI Rect (SSFR): (%d,%d) %ux%u", roiDbg.x, roiDbg.y, roiDbg.w, roiDbg.h);
                ImGui::Text("ROI Coverage: %.2f%%", 100.0f * roiDbg.coverage);
            } else {
                ImGui::Text("SSFR disabled");
            }
        }

                ImGui::EndTabItem();
            }

                if (ImGui::BeginTabItem("Scene")) {

        if (ImGui::CollapsingHeader("Lighting")) {
            glm::vec3 ambient = m_scene->getAmbientLight();
            if (ImGui::ColorEdit3("Ambient", glm::value_ptr(ambient))) {
                m_scene->setAmbientLight(ambient);
            }

            bool enableIBL = m_pbrRenderer ? m_pbrRenderer->getEnableIBL() : true;
            if (ImGui::Checkbox("Enable IBL", &enableIBL)) {
                if (m_pbrRenderer) {
                    m_pbrRenderer->setEnableIBL(enableIBL);
                }
            }
            ImGui::TextDisabled("IBL uses the loaded skybox environment map and ignores custom lights.");

            auto& lights = m_scene->getLights();
            ImGui::Text("Lights: %d / 8", static_cast<int>(lights.size()));

            if (lights.empty()) {
                m_selectedLightIndex = -1;
            } else {
                m_selectedLightIndex = std::clamp(m_selectedLightIndex, 0, static_cast<int>(lights.size()) - 1);
            }

            if (ImGui::BeginListBox("Lights##inspector_lights", ImVec2(-FLT_MIN, 120.0f))) {
                for (int i = 0; i < static_cast<int>(lights.size()); i++) {
                    const bool selected = (i == m_selectedLightIndex);
                    const std::string label = std::string("Light ") + std::to_string(i);
                    if (ImGui::Selectable(label.c_str(), selected)) {
                        m_selectedLightIndex = i;
                    }
                    if (selected) {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndListBox();
            }

            int removeLightIndex = -1;
            if (m_selectedLightIndex >= 0 && m_selectedLightIndex < static_cast<int>(lights.size())) {
                Light& light = lights[static_cast<size_t>(m_selectedLightIndex)];

                if (ImGui::Button("Delete Selected")) {
                    removeLightIndex = m_selectedLightIndex;
                }

                ImGui::Checkbox("Enabled", &light.enabled);

                int type = static_cast<int>(light.type);
                const char* types[] = {"Directional", "Point", "Spot"};
                if (ImGui::Combo("Type", &type, types, 3)) {
                    light.type = static_cast<Light::Type>(type);
                }

                ImGui::ColorEdit3("Color", glm::value_ptr(light.color));
                ImGui::DragFloat("Intensity", &light.intensity, 0.05f, 0.0f, 1000.0f, "%.3f");

                if (light.type == Light::Type::Point || light.type == Light::Type::Spot) {
                    ImGui::DragFloat3("Position", glm::value_ptr(light.position), 0.05f);
                    ImGui::DragFloat("Range", &light.range, 0.1f, 0.0f, 10000.0f, "%.2f");
                }

                if (light.type == Light::Type::Directional || light.type == Light::Type::Spot) {
                    glm::vec3 dir = light.direction;
                    if (ImGui::DragFloat3("Direction", glm::value_ptr(dir), 0.01f, -1.0f, 1.0f, "%.3f")) {
                        if (glm::length(dir) > 0.0001f) {
                            light.direction = glm::normalize(dir);
                        }
                    }
                }

                if (light.type == Light::Type::Spot) {
                    float innerDeg = glm::degrees(light.innerConeAngle);
                    float outerDeg = glm::degrees(light.outerConeAngle);
                    bool changed = false;
                    changed |= ImGui::DragFloat("Inner Cone (deg)", &innerDeg, 0.1f, 0.0f, 179.0f, "%.1f");
                    changed |= ImGui::DragFloat("Outer Cone (deg)", &outerDeg, 0.1f, 0.0f, 179.0f, "%.1f");
                    if (changed) {
                        if (outerDeg < innerDeg) outerDeg = innerDeg;
                        light.innerConeAngle = glm::radians(innerDeg);
                        light.outerConeAngle = glm::radians(outerDeg);
                    }
                }
            }

            ImGui::SameLine();
            if (ImGui::Button("Clear Lights")) {
                m_scene->clearLights();
                m_selectedLightIndex = -1;
            }

            if (removeLightIndex >= 0) {
                m_scene->removeLight(static_cast<size_t>(removeLightIndex));
                if (m_selectedLightIndex >= static_cast<int>(m_scene->getLights().size())) {
                    m_selectedLightIndex = static_cast<int>(m_scene->getLights().size()) - 1;
                }
            }
        }

        ImGui::SetNextItemOpen(false, ImGuiCond_FirstUseEver);
        if (ImGui::CollapsingHeader("Simulation (Info)")) {
            if (!m_simulationPipeline) {
                ImGui::Text("SimulationPipeline not available");
            } else {
                const SimulationSettings& s = m_simulationPipeline->settings();
                if (s.type == SimulationType::Fluid) {
                    FluidSimulation& fluid = m_simulationPipeline->fluid();
                    ImGui::Text("Active: %s", fluid.getActiveSolverName());
                    ImGui::Text("Particles: %u", fluid.getRenderParticleCount());
                    ImGui::Text("Ghost: %u", fluid.getGhostParticleCount());
                    ImGui::Text("Stride: %u bytes", fluid.getRenderParticleStride());
                    ImGui::Text("Buffer: %llu bytes", static_cast<unsigned long long>(fluid.getRenderParticleBufferSize()));
                }
            }
        }

                    ImGui::EndTabItem();
                }

                if (ImGui::BeginTabItem("Model")) {

        if (!m_selectedModel) {
            ImGui::Text("No model selected");
        } else {
            ImGui::Text("%s", m_selectedModel->getName().c_str());
            ImGui::Separator();
            ImGui::Text("G: Move  R: Rotate  S: Scale");
            ImGui::Text("X/Y/Z: Constrain axis  Enter/LMB: Confirm  Esc/RMB: Cancel");

            if (ImGui::CollapsingHeader("Model Statistics", ImGuiTreeNodeFlags_DefaultOpen)) {
                const auto& meshes = m_selectedModel->getMeshes();
                uint64_t totalVertices = 0;
                uint64_t totalIndices = 0;
                uint64_t totalDrawElements = 0;
                uint64_t totalTriangles = 0;
                uint64_t totalPrimitives = 0;
                uint64_t indexedPrimitives = 0;
                uint64_t nonIndexedPrimitives = 0;
                uint64_t naniteClusterNodes = 0;
                uint64_t naniteRootClusters = 0;

                for (const auto& mesh : meshes) {
                    if (!mesh) {
                        continue;
                    }
                    totalVertices += static_cast<uint64_t>(mesh->getVertices().size());
                    totalIndices += static_cast<uint64_t>(mesh->getIndices().size());
                    naniteClusterNodes += static_cast<uint64_t>(mesh->getNaniteLikeClusterNodes().size());
                    naniteRootClusters += static_cast<uint64_t>(mesh->getNaniteLikeRootClusterNodes().size());
                    for (const Primitive& primitive : mesh->getPrimitives()) {
                        const uint64_t elementCount = static_cast<uint64_t>(primitive.hasIndices() ? primitive.indexCount : primitive.vertexCount);
                        totalDrawElements += elementCount;
                        totalTriangles += elementCount / 3u;
                        totalPrimitives++;
                        if (primitive.hasIndices()) {
                            indexedPrimitives++;
                        } else {
                            nonIndexedPrimitives++;
                        }
                    }
                }

                const BoundingBox& bounds = m_selectedModel->getBoundingBox();
                const glm::vec3 extent = bounds.max - bounds.min;
                ImGui::Text("Meshes: %llu", static_cast<unsigned long long>(meshes.size()));
                ImGui::Text("Primitives: %llu  Indexed: %llu  Non-indexed: %llu",
                            static_cast<unsigned long long>(totalPrimitives),
                            static_cast<unsigned long long>(indexedPrimitives),
                            static_cast<unsigned long long>(nonIndexedPrimitives));
                ImGui::Text("Vertices: %llu", static_cast<unsigned long long>(totalVertices));
                ImGui::Text("Index Buffer Indices: %llu", static_cast<unsigned long long>(totalIndices));
                ImGui::Text("Draw Elements: %llu", static_cast<unsigned long long>(totalDrawElements));
                ImGui::Text("Triangles: %llu", static_cast<unsigned long long>(totalTriangles));
                ImGui::Text("Materials: %llu", static_cast<unsigned long long>(m_selectedModel->getMaterials().size()));
                ImGui::Text("Nodes: %llu  Roots: %llu",
                            static_cast<unsigned long long>(m_selectedModel->getNodes().size()),
                            static_cast<unsigned long long>(m_selectedModel->getRootNodes().size()));
                ImGui::Text("Bounds Min: %.3f  %.3f  %.3f", bounds.min.x, bounds.min.y, bounds.min.z);
                ImGui::Text("Bounds Max: %.3f  %.3f  %.3f", bounds.max.x, bounds.max.y, bounds.max.z);
                ImGui::Text("Bounds Size: %.3f  %.3f  %.3f", extent.x, extent.y, extent.z);
                ImGui::Text("Nanite Clusters: %llu  Roots: %llu",
                            static_cast<unsigned long long>(naniteClusterNodes),
                            static_cast<unsigned long long>(naniteRootClusters));

                if (ImGui::TreeNode("Mesh / Primitive Tree##model_statistics_mesh_tree")) {
                    for (size_t meshIndex = 0; meshIndex < meshes.size(); ++meshIndex) {
                        const auto& mesh = meshes[meshIndex];
                        if (!mesh) {
                            continue;
                        }

                        uint64_t meshDrawElements = 0;
                        uint64_t meshTriangles = 0;
                        for (const Primitive& primitive : mesh->getPrimitives()) {
                            const uint64_t elementCount = static_cast<uint64_t>(primitive.hasIndices() ? primitive.indexCount : primitive.vertexCount);
                            meshDrawElements += elementCount;
                            meshTriangles += elementCount / 3u;
                        }

                        std::string meshLabel = "Mesh " + std::to_string(meshIndex) +
                            "  V:" + std::to_string(mesh->getVertices().size()) +
                            "  I:" + std::to_string(mesh->getIndices().size()) +
                            "  T:" + std::to_string(meshTriangles) +
                            "##model_statistics_mesh_" + std::to_string(meshIndex);

                        if (ImGui::TreeNode(meshLabel.c_str())) {
                            const BoundingBox& meshBounds = mesh->getBoundingBox();
                            const glm::vec3 meshExtent = meshBounds.max - meshBounds.min;
                            ImGui::Text("Draw Elements: %llu", static_cast<unsigned long long>(meshDrawElements));
                            ImGui::Text("Primitives: %llu", static_cast<unsigned long long>(mesh->getPrimitives().size()));
                            ImGui::Text("Bounds Size: %.3f  %.3f  %.3f", meshExtent.x, meshExtent.y, meshExtent.z);
                            ImGui::Text("Nanite LODs: %u", mesh->getNaniteLikeLodCount());

                            if (ImGui::TreeNode("Primitives##model_statistics_primitives")) {
                                const auto& primitives = mesh->getPrimitives();
                                for (size_t primitiveIndex = 0; primitiveIndex < primitives.size(); ++primitiveIndex) {
                                    const Primitive& primitive = primitives[primitiveIndex];
                                    const uint64_t elementCount = static_cast<uint64_t>(primitive.hasIndices() ? primitive.indexCount : primitive.vertexCount);
                                    ImGui::Text("Primitive %llu: material %d, %s, elements %llu, triangles %llu",
                                                static_cast<unsigned long long>(primitiveIndex),
                                                primitive.materialIndex,
                                                primitive.hasIndices() ? "indexed" : "non-indexed",
                                                static_cast<unsigned long long>(elementCount),
                                                static_cast<unsigned long long>(elementCount / 3u));
                                }
                                ImGui::TreePop();
                            }
                            ImGui::TreePop();
                        }
                    }
                    ImGui::TreePop();
                }
            }

            if (m_modalTransformActive) {
                const char* mode = "None";
                if (m_modalTransformMode == ModelTransformMode::Translate) mode = "Move";
                else if (m_modalTransformMode == ModelTransformMode::Rotate) mode = "Rotate";
                else if (m_modalTransformMode == ModelTransformMode::Scale) mode = "Scale";

                const char* axis = "Free";
                if (m_modalTransformAxis == 0) axis = "X";
                else if (m_modalTransformAxis == 1) axis = "Y";
                else if (m_modalTransformAxis == 2) axis = "Z";

                ImGui::Separator();
                ImGui::Text("Mode: %s", mode);
                ImGui::Text("Axis: %s", axis);
            }

            m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});
            ModelTransformState& st = m_modelTransforms[m_selectedModel];

            ImGui::Separator();
            ImGui::DragFloat3("Translation", glm::value_ptr(st.translation), 0.01f);
            ImGui::DragFloat3("Rotation (deg)", glm::value_ptr(st.rotationDeg), 0.1f);
            ImGui::DragFloat("Scale", &st.scale, 0.01f, 0.001f, 1000.0f, "%.3f");

            {
                const std::string modelName = m_selectedModel->getName();
                float fallbackMass = 100.0f;
                auto bit = m_modelPhysicsBodies.find(m_selectedModel);
                if (bit != m_modelPhysicsBodies.end()) {
                    fallbackMass = bit->second.mass;
                    applyModelMassDefaults(m_selectedModel, bit->second);
                    fallbackMass = bit->second.mass;
                }
                float mass = getModelMassSetting(modelName, fallbackMass);
                if (ImGui::DragFloat("Mass##model", &mass, 0.1f, 0.001f, 10000.0f, "%.3f")) {
                    const bool done = ImGui::IsItemDeactivatedAfterEdit();
                    setModelMassSetting(modelName, mass, done);
                }
            }

            ImGui::Separator();
            ImGui::DragFloat("Move Speed", &m_modelTranslateSpeed, 0.1f, 0.01f, 1000.0f, "%.2f");
            ImGui::DragFloat("Rotate Speed (deg)", &m_modelRotateSpeedDeg, 1.0f, 1.0f, 720.0f, "%.0f");
            ImGui::DragFloat("Scale Speed", &m_modelScaleSpeed, 0.1f, 0.01f, 1000.0f, "%.2f");

            ImGui::Separator();
            if (ImGui::CollapsingHeader("Surface Geometry")) {
                ImGui::SliderInt("Catmull-Clark Iterations##surface_geometry", &m_surfaceSubdivideIterations, 1, 3);
                if (ImGui::Button("Apply Catmull-Clark##surface_geometry")) {
                    m_pendingSurfaceGeometryOp.pending = true;
                    m_pendingSurfaceGeometryOp.model = m_selectedModel;
                    m_pendingSurfaceGeometryOp.type = SurfaceGeometryOpType::Subdivide;
                    m_pendingSurfaceGeometryOp.subdivideIterations = static_cast<uint32_t>(std::clamp(m_surfaceSubdivideIterations, 1, 3));
                }
                ImGui::DragFloat("Weld Tolerance##surface_geometry", &m_surfaceMergeTolerance, 0.00001f, 0.000001f, 1.0f, "%.6f");
                if (ImGui::Button("Weld Nearby Vertices##surface_geometry")) {
                    m_pendingSurfaceGeometryOp.pending = true;
                    m_pendingSurfaceGeometryOp.model = m_selectedModel;
                    m_pendingSurfaceGeometryOp.type = SurfaceGeometryOpType::Merge;
                    m_pendingSurfaceGeometryOp.mergeTolerance = std::max(m_surfaceMergeTolerance, 0.000001f);
                }
                if (!m_surfaceGeometryStatus.empty()) {
                    ImGui::TextWrapped("%s", m_surfaceGeometryStatus.c_str());
                }
            }

            auto pit = m_primitiveStates.find(m_selectedModel);
            if (pit != m_primitiveStates.end()) {
                PrimitiveState& ps = pit->second;

                ImGui::Separator();
                if (ImGui::CollapsingHeader("Primitive")) {
                    const char* typeItems[] = {"Cube", "Sphere", "Ellipsoid", "Plane", "Cylinder", "Cone", "RandomConvex"};
                    int typeIdx = static_cast<int>(ps.type);
                    if (ImGui::Combo("Type", &typeIdx, typeItems, 7)) {
                        ps.type = static_cast<PrimitiveType>(typeIdx);
                    }

                    switch (ps.type) {
                        case PrimitiveType::Cube:
                            ImGui::DragFloat3("Size", glm::value_ptr(ps.params.size), 0.01f, 0.001f, 1000.0f, "%.3f");
                            break;
                        case PrimitiveType::Plane:
                            ImGui::DragFloat("Width", &ps.params.size.x, 0.01f, 0.001f, 10000.0f, "%.3f");
                            ImGui::DragFloat("Depth", &ps.params.size.z, 0.01f, 0.001f, 10000.0f, "%.3f");
                            break;
                        case PrimitiveType::Sphere:
                            ImGui::DragFloat("Radius", &ps.params.radius, 0.01f, 0.0001f, 10000.0f, "%.3f");
                            ImGui::SliderInt("Slices", &ps.params.slices, 3, 256);
                            ImGui::SliderInt("Stacks", &ps.params.stacks, 2, 256);
                            break;
                        case PrimitiveType::Ellipsoid:
                            ImGui::DragFloat3("Radii", glm::value_ptr(ps.params.radii), 0.01f, 0.0001f, 10000.0f, "%.3f");
                            ImGui::SliderInt("Slices", &ps.params.slices, 3, 256);
                            ImGui::SliderInt("Stacks", &ps.params.stacks, 2, 256);
                            break;
                        case PrimitiveType::Cylinder:
                            ImGui::DragFloat("Radius", &ps.params.radius, 0.01f, 0.0001f, 10000.0f, "%.3f");
                            ImGui::DragFloat("Height", &ps.params.height, 0.01f, 0.0001f, 10000.0f, "%.3f");
                            ImGui::SliderInt("Slices", &ps.params.slices, 3, 256);
                            ImGui::SliderInt("Stacks", &ps.params.stacks, 1, 256);
                            break;
                        case PrimitiveType::Cone:
                            ImGui::DragFloat("Radius", &ps.params.radius, 0.01f, 0.0001f, 10000.0f, "%.3f");
                            ImGui::DragFloat("Height", &ps.params.height, 0.01f, 0.0001f, 10000.0f, "%.3f");
                            ImGui::SliderInt("Slices", &ps.params.slices, 3, 256);
                            ImGui::SliderInt("Stacks", &ps.params.stacks, 1, 256);
                            break;
                        case PrimitiveType::RandomConvex:
                            ImGui::SliderInt("Vertex Count", &ps.params.vertexCount, 4, 48);
                            ImGui::DragFloat("Jitter", &ps.params.jitter, 0.01f, 0.0f, 1.0f, "%.3f");
                            ImGui::InputScalar("Seed", ImGuiDataType_U32, &ps.params.seed);
                            break;
                    }

                    if (ImGui::Button("Apply Primitive")) {
                        m_pendingPrimitiveRebuild.model = m_selectedModel;
                        m_pendingPrimitiveRebuild.type = ps.type;
                        m_pendingPrimitiveRebuild.params = ps.params;
                        m_pendingPrimitiveRebuild.pending = true;
                    }
                }
            }

             if (ImGui::CollapsingHeader("Voxelization")) {
                 if (ImGui::Checkbox("Auto Voxel Radius", &m_voxelAutoRadiusScale)) {
                     if (m_voxelAutoRadiusScale) {
                         float target = m_voxelTargetRadius;
                         if (m_voxelHasData) {
                             const glm::vec3 vs = m_voxelResult.voxelSize;
                             const float base = std::max(1e-6f, std::min(vs.x, std::min(vs.y, vs.z)));
                             target = 0.5f * base;
                         } else if (m_simulationPipeline) {
                             const FluidParams& fp = m_simulationPipeline->fluid().getParams();
                             target = fp.particleRadius;
                         }
                         m_voxelTargetRadius = std::max(1e-6f, target);
                     }
                 }
                 if (m_voxelAutoRadiusScale) {
                     ImGui::DragFloat("Target Radius##voxel", &m_voxelTargetRadius, 0.0005f, 0.0f, 10.0f, "%.6f");
                     const float cellSize = 2.0f * std::max(1e-6f, m_voxelTargetRadius);
                     ImGui::Text("Auto Cell Size: %.6f", cellSize);
                 }

                 if (m_voxelAutoRadiusScale) {
                     ImGui::BeginDisabled();
                 }
                 ImGui::DragInt3("Resolution", glm::value_ptr(m_voxelResolution), 1.0f, 1, 1024);
                 if (m_voxelAutoRadiusScale) {
                     ImGui::EndDisabled();
                 }
                 m_voxelResolution.x = std::max(1, m_voxelResolution.x);
                 m_voxelResolution.y = std::max(1, m_voxelResolution.y);
                 m_voxelResolution.z = std::max(1, m_voxelResolution.z);

                 if (ImGui::Button("Voxelize Selected")) {
                     m_pendingVoxelize.pending = true;
                     m_pendingVoxelize.model = m_selectedModel;
                     if (m_voxelAutoRadiusScale) {
                         m_pendingVoxelize.useCellSize = true;
                         m_pendingVoxelize.voxelCellSize = 2.0f * std::max(1e-6f, m_voxelTargetRadius);
                     } else {
                         m_pendingVoxelize.useCellSize = false;
                         m_pendingVoxelize.resolution = m_voxelResolution;
                     }
                     m_showVoxelParticles = true;
                 }

                 ImGui::SameLine();
                 if (ImGui::Button("Clear Voxel Data")) {
                     m_pendingVoxelClear = true;
                     m_pendingVoxelInject = false;
                     m_pendingVoxelize.pending = false;
                     m_pendingVoxelize.model = nullptr;
                     m_pendingSdfBuild = PendingSdfBuild{};
                     m_sdfEntries.clear();
                     m_sdfError.clear();
                     m_showSdfBounds = false;
                     m_sdfShadowBuffersDirty = true;
                     m_showVoxelParticles = false;
                     m_voxelHasData = false;
                     m_voxelError.clear();
                     m_voxelResult = VoxelizationResult{};
                     m_voxelParticleCount = 0;
                     m_voxelParticleStride = 0;
                     m_lastInjectedVoxelCount = 0;
                 }

                 ImGui::Checkbox("Show Voxel Particles", &m_showVoxelParticles);
                 ImGui::Checkbox("Voxel As Fluid Particles", &m_voxelAsFluidParticles);

                 if (m_voxelAsFluidParticles) {
                     const bool canInject =
                         m_voxelHasData &&
                         !m_voxelResult.centers.empty() &&
                         m_simulationPipeline &&
                         (m_simulationPipeline->settings().type == SimulationType::Fluid);

                     if (!canInject) {
                         ImGui::BeginDisabled();
                     }
                     if (ImGui::Button("Inject Voxels Into Fluid")) {
                         m_pendingVoxelInject = true;
                     }
                     if (!canInject) {
                         ImGui::EndDisabled();
                     }
                 }

                 ImGui::ColorEdit4("Voxel Color", glm::value_ptr(m_voxelColor));

                 if (m_voxelAutoRadiusScale) {
                     ImGui::BeginDisabled();
                 }
                 ImGui::DragFloat("Voxel Radius Scale", &m_voxelRadiusScale, 0.01f, 0.01f, 10.0f, "%.3f");
                 if (m_voxelAutoRadiusScale) {
                     ImGui::EndDisabled();
                 }

                 if (m_voxelHasData) {
                     const glm::vec3 vs = m_voxelResult.voxelSize;
                     const float base = std::max(1e-6f, std::min(vs.x, std::min(vs.y, vs.z)));
                     float scale = std::clamp(m_voxelRadiusScale, 0.01f, 10.0f);
                     if (m_voxelAutoRadiusScale) {
                         const float targetR = std::max(1e-6f, m_voxelTargetRadius);
                         scale = std::clamp((2.0f * targetR) / base, 0.01f, 10.0f);
                     }
                     const float radius = 0.5f * base * scale;
                     ImGui::Text("Voxel Radius: %.6f", radius);
                 }

                 if (!m_voxelError.empty()) {
                     ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%s", m_voxelError.c_str());
                 }

                 if (m_voxelHasData) {
                     ImGui::Text("Voxels: %u", m_voxelParticleCount);
                     ImGui::Text("Resolution: (%d, %d, %d)", m_voxelResult.resolution.x, m_voxelResult.resolution.y, m_voxelResult.resolution.z);
                     ImGui::Text("Bounds Min: (%.3f, %.3f, %.3f)", m_voxelResult.boundsMin.x, m_voxelResult.boundsMin.y, m_voxelResult.boundsMin.z);
                     ImGui::Text("Bounds Max: (%.3f, %.3f, %.3f)", m_voxelResult.boundsMax.x, m_voxelResult.boundsMax.y, m_voxelResult.boundsMax.z);
                     ImGui::Text("Voxel Size: (%.6f, %.6f, %.6f)", m_voxelResult.voxelSize.x, m_voxelResult.voxelSize.y, m_voxelResult.voxelSize.z);
                     if (m_voxelAsFluidParticles) {
                         ImGui::Text("Injected: %u", m_lastInjectedVoxelCount);
                     }
                 }
             }

             if (ImGui::CollapsingHeader("SDF")) {
                 ImGui::DragInt3("Resolution##sdf", glm::value_ptr(m_sdfParams.resolution), 1.0f, 1, 2048);
                 m_sdfParams.resolution.x = std::max(1, m_sdfParams.resolution.x);
                 m_sdfParams.resolution.y = std::max(1, m_sdfParams.resolution.y);
                 m_sdfParams.resolution.z = std::max(1, m_sdfParams.resolution.z);

                 ImGui::DragInt("Padding Voxels##sdf", &m_sdfParams.paddingVoxels, 1.0f, 0, 128);
                 m_sdfParams.paddingVoxels = std::max(0, m_sdfParams.paddingVoxels);
                 ImGui::Checkbox("Signed Distance##sdf", &m_sdfParams.signedDistance);
                 if (!m_sdfParams.signedDistance && m_sdfBuildBackend == SdfBuildBackend::GPU) {
                     ImGui::TextDisabled("GPU unsigned SDF writes exact surface distances.");
                 }

                 const bool sdfBusy = m_sdfBuildRunningGeneration.has_value();
                 if (sdfBusy) {
                     ImGui::BeginDisabled();
                 }
                 {
                     const char* items[] = {"CPU", "GPU"};
                     int backend = (m_sdfBuildBackend == SdfBuildBackend::GPU) ? 1 : 0;
                     if (ImGui::Combo("Backend##sdf", &backend, items, 2)) {
                         m_sdfBuildBackend = (backend == 1) ? SdfBuildBackend::GPU : SdfBuildBackend::CPU;
                     }
                 }
                 if (sdfBusy) {
                     ImGui::EndDisabled();
                 }

                 if (sdfBusy) {
                     if (m_sdfGpuJob.active) {
                         if (!m_sdfGpuStatus.empty()) {
                             ImGui::Text("%s", m_sdfGpuStatus.c_str());
                         } else {
                             ImGui::Text("SDF GPU: Building...");
                         }
                         const uint64_t total = m_sdfGpuProgressTotal;
                         const uint64_t done = m_sdfGpuProgressDone;
                         float frac = 0.0f;
                         if (total > 0) {
                             frac = std::min(1.0f, static_cast<float>(double(done) / double(total)));
                         }
                         ImGui::ProgressBar(frac, ImVec2(-1.0f, 0.0f));
                     } else {
                         ImGui::Text("SDF: Building...");
                         const uint64_t total = m_sdfBuildProgressTotal;
                         const uint64_t done = m_sdfBuildProgressDone.load(std::memory_order_relaxed);
                         float frac = 0.0f;
                         if (total > 0) {
                             frac = std::min(1.0f, static_cast<float>(double(done) / double(total)));
                         }
                         ImGui::ProgressBar(frac, ImVec2(-1.0f, 0.0f));
                     }
                     ImGui::BeginDisabled();
                 }

                 if (ImGui::Button("Build SDF (Selected)")) {
                    if (m_selectedModel) {
                        m_pendingSdfBuild.pending = true;
                        m_pendingSdfBuild.allModels = false;
                        m_pendingSdfBuild.model = m_selectedModel;
                        m_pendingSdfBuild.params = m_sdfParams;
                        m_sdfError.clear();
                        m_sdfStatus = "SDF build queued for selected model.";
                    } else {
                        m_sdfError = "SDF build failed: no model selected";
                        m_sdfStatus = "SDF build failed.";
                    }
                }

                 ImGui::SameLine();
                 if (ImGui::Button("Build SDF (All Models)")) {
                    m_pendingSdfBuild.pending = true;
                    m_pendingSdfBuild.allModels = true;
                    m_pendingSdfBuild.model = nullptr;
                    m_pendingSdfBuild.params = m_sdfParams;
                    m_sdfError.clear();
                    m_sdfStatus = "SDF build queued for all models.";
                }

                 ImGui::SameLine();
                 if (ImGui::Button("Clear SDF Data")) {
                     if (m_context) {
                         m_context->waitIdle();
                     }
                     m_sdfEntries.clear();
                    m_sdfError.clear();
                    m_sdfStatus.clear();
                    m_showSdfBounds = false;
                    m_sdfShadowBuffersDirty = true;
                }

                 if (sdfBusy) {
                    ImGui::EndDisabled();
                }

                if (!m_sdfStatus.empty()) {
                    ImGui::TextWrapped("%s", m_sdfStatus.c_str());
                }
                if (!m_sdfError.empty()) {
                    ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%s", m_sdfError.c_str());
                }

                 ImGui::Checkbox("Show SDF Bounds", &m_showSdfBounds);
                 ImGui::ColorEdit4("Bounds Color##sdf", glm::value_ptr(m_sdfBoundsColor));
                 const char* shadowModes[] = {"None", "SDF", "PCF", "PCSS"};
                 int sceneShadowMode = static_cast<int>(m_sceneShadowMode);
                 if (ImGui::Combo("Scene Shadow Technique", &sceneShadowMode, shadowModes, 4)) {
                     m_sceneShadowMode = static_cast<SceneShadowMode>(sceneShadowMode);
                 }
                 ImGui::DragFloat("Scene Shadow Strength##scene_shadow", &m_sceneShadowStrength, 0.01f, 0.0f, 1.0f, "%.3f");

                 if (m_sceneShadowMode == SceneShadowMode::Sdf) {
                     ImGui::Checkbox("Enable SDF Soft Shadow", &m_sdfSoftShadowEnabled);
                     ImGui::DragFloat("Shadow Max Distance##sdf_shadow", &m_sdfSoftShadowMaxDistance, 0.1f, 0.1f, 1000.0f, "%.2f");
                     int shadowSteps = static_cast<int>(m_sdfSoftShadowMaxSteps);
                     if (ImGui::DragInt("Shadow Max Steps##sdf_shadow", &shadowSteps, 1.0f, 1, 256)) {
                         m_sdfSoftShadowMaxSteps = static_cast<uint32_t>(std::max(1, shadowSteps));
                     }
                 } else if (m_sceneShadowMode == SceneShadowMode::Pcf || m_sceneShadowMode == SceneShadowMode::Pcss) {
                     int shadowMapResolution = static_cast<int>(m_shadowMapResolution);
                     if (ImGui::DragInt("Shadow Map Resolution##scene_shadow", &shadowMapResolution, 64.0f, 256, 8192)) {
                         uint32_t newResolution = static_cast<uint32_t>(std::max(256, shadowMapResolution));
                         if (newResolution != m_shadowMapResolution) {
                             m_shadowMapResolution = newResolution;
                             m_pendingSwapchainRecreate = true;
                         }
                     }
                     ImGui::DragFloat("Shadow Depth Bias##scene_shadow", &m_shadowMapDepthBias, 0.0001f, 0.0f, 0.05f, "%.5f");
                     ImGui::DragFloat("Shadow Normal Bias Scale##scene_shadow", &m_shadowMapNormalBiasScale, 0.0005f, 0.0f, 0.2f, "%.4f");
                     ImGui::DragFloat("PCF Radius##scene_shadow", &m_shadowMapPcfRadius, 0.05f, 0.1f, 32.0f, "%.2f");
                     int pcfSamples = static_cast<int>(m_shadowMapPcfSamples);
                     if (ImGui::DragInt("PCF Samples##scene_shadow", &pcfSamples, 1.0f, 1, 24)) {
                         m_shadowMapPcfSamples = static_cast<uint32_t>(std::clamp(pcfSamples, 1, 24));
                     }

                     if (m_sceneShadowMode == SceneShadowMode::Pcss) {
                         ImGui::DragFloat("PCSS Light Size##scene_shadow", &m_shadowMapLightSize, 0.001f, 0.001f, 2.0f, "%.4f");
                         ImGui::DragFloat("PCSS Blocker Radius##scene_shadow", &m_shadowMapPcssBlockerRadius, 0.05f, 0.1f, 32.0f, "%.2f");
                         ImGui::DragFloat("PCSS Max Filter Radius##scene_shadow", &m_shadowMapPcssMaxFilterRadius, 0.05f, 0.5f, 64.0f, "%.2f");
                         int blockerSamples = static_cast<int>(m_shadowMapPcssBlockerSamples);
                         if (ImGui::DragInt("PCSS Blocker Samples##scene_shadow", &blockerSamples, 1.0f, 1, 24)) {
                             m_shadowMapPcssBlockerSamples = static_cast<uint32_t>(std::clamp(blockerSamples, 1, 24));
                         }
                         int filterSamples = static_cast<int>(m_shadowMapPcssFilterSamples);
                         if (ImGui::DragInt("PCSS Filter Samples##scene_shadow", &filterSamples, 1.0f, 1, 24)) {
                             m_shadowMapPcssFilterSamples = static_cast<uint32_t>(std::clamp(filterSamples, 1, 24));
                         }
                     }
                 }

                 SdfEntry* selectedSdfEntry = nullptr;
                 if (m_selectedModel) {
                     for (SdfEntry& e : m_sdfEntries) {
                         if (e.model == m_selectedModel) {
                             selectedSdfEntry = &e;
                             break;
                         }
                     }
                 }

                 if (selectedSdfEntry) {
                     ImGui::Separator();
                     ImGui::Text("Selected Model Shadow: %s", selectedSdfEntry->model ? selectedSdfEntry->model->getName().c_str() : "(null)");
                     bool selectedEnabled = selectedSdfEntry->shadow.enabled;
                     if (ImGui::Checkbox("Enable Selected Shadow##sdf_shadow_selected", &selectedEnabled)) {
                         selectedSdfEntry->shadow.enabled = selectedEnabled;
                         m_sdfShadowBuffersDirty = true;
                     }

                     float selectedStrength = selectedSdfEntry->shadow.strength;
                     if (ImGui::DragFloat("Shadow Strength (Selected)##sdf_shadow_selected", &selectedStrength, 0.01f, 0.0f, 1.0f, "%.3f")) {
                         selectedSdfEntry->shadow.strength = selectedStrength;
                         m_sdfShadowBuffersDirty = true;
                     }

                     float selectedSoftness = selectedSdfEntry->shadow.softness;
                     if (ImGui::DragFloat("Shadow Softness (Selected)##sdf_shadow_selected", &selectedSoftness, 0.1f, 0.1f, 64.0f, "%.2f")) {
                         selectedSdfEntry->shadow.softness = selectedSoftness;
                         m_sdfShadowBuffersDirty = true;
                     }

                     float selectedBias = selectedSdfEntry->shadow.normalBias;
                     if (ImGui::DragFloat("Shadow Bias (Selected)##sdf_shadow_selected", &selectedBias, 0.0005f, 0.0001f, 0.2f, "%.4f")) {
                         selectedSdfEntry->shadow.normalBias = selectedBias;
                         m_sdfShadowBuffersDirty = true;
                     }
                 } else if (m_selectedModel) {
                     ImGui::Separator();
                     ImGui::Text("Selected model has no SDF volume");
                 }

                 ImGui::Separator();
                 ImGui::Text("Defaults For New SDF Models");
                 ImGui::DragFloat("Default Shadow Strength##sdf_shadow_default", &m_sdfSoftShadowStrength, 0.01f, 0.0f, 1.0f, "%.3f");
                 ImGui::DragFloat("Default Shadow Softness##sdf_shadow_default", &m_sdfSoftShadowSoftness, 0.1f, 0.1f, 64.0f, "%.2f");
                 ImGui::DragFloat("Default Shadow Bias##sdf_shadow_default", &m_sdfSoftShadowNormalBias, 0.0005f, 0.0001f, 0.2f, "%.4f");

                 if (!m_sdfError.empty()) {
                     ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%s", m_sdfError.c_str());
                 }

                 if (m_sdfEntries.empty()) {
                     ImGui::Text("SDF Volumes: 0");
                 } else {
                     ImGui::Text("SDF Volumes: %d", static_cast<int>(m_sdfEntries.size()));
                     for (const SdfEntry& e : m_sdfEntries) {
                         if (!e.model) continue;
                         const glm::ivec3 res = e.volume.resolution;
                         const glm::vec3 scale(
                             glm::length(glm::vec3(e.model->getTransform()[0])),
                             glm::length(glm::vec3(e.model->getTransform()[1])),
                             glm::length(glm::vec3(e.model->getTransform()[2]))
                         );
                         const glm::vec3 cellWorld = e.volume.cellSize * scale;
                         ImGui::Separator();
                         ImGui::Text("Model: %s", e.model->getName().c_str());
                         ImGui::Text("Resolution: (%d, %d, %d)", res.x, res.y, res.z);
                         ImGui::Text("Padding Voxels: %d", e.volume.paddingVoxels);
                         ImGui::Text("Cell Size World: (%.6f, %.6f, %.6f)", cellWorld.x, cellWorld.y, cellWorld.z);
                         ImGui::Text("Shadow: %s | Strength %.2f | Softness %.2f | Bias %.4f",
                             e.shadow.enabled ? "On" : "Off",
                             e.shadow.strength,
                             e.shadow.softness,
                             e.shadow.normalBias);
                     }
                 }
             }

            if (ImGui::CollapsingHeader("Materials")) {
                if (!m_pbrRenderer) {
                    ImGui::Text("PBRRenderer not available");
                } else {
                    auto& materials = m_selectedModel->getMaterials();
                    if (materials.empty()) {
                        ImGui::Text("Materials: 0");
                    } else {
                        m_selectedMaterialIndex = std::clamp(m_selectedMaterialIndex, 0, static_cast<int>(materials.size()) - 1);

                        if (ImGui::BeginListBox("Materials##model_materials", ImVec2(-FLT_MIN, 120.0f))) {
                            for (int i = 0; i < static_cast<int>(materials.size()); i++) {
                                const bool selected = (i == m_selectedMaterialIndex);
                                const PBRMaterial& material = materials[static_cast<size_t>(i)];
                                std::string label = std::to_string(i) + ": ";
                                label += material.name.empty() ? std::string("<unnamed>") : material.name;
                                if (!material.semantic.empty()) {
                                    label += " [" + material.semantic + "]";
                                }
                                if (ImGui::Selectable(label.c_str(), selected)) {
                                    m_selectedMaterialIndex = i;
                                }
                                if (selected) {
                                    ImGui::SetItemDefaultFocus();
                                }
                            }
                            ImGui::EndListBox();
                        }

                        PBRMaterial& mat = materials[static_cast<size_t>(m_selectedMaterialIndex)];

                        bool edited = false;

                        int model = static_cast<int>(mat.materialModel);
                        const char* modelItems[] = {"Standard", "Glass"};
                        if (ImGui::Combo("Model##mat_model", &model, modelItems, 2)) {
                            mat.materialModel = static_cast<MaterialModel>(model);
                            edited = true;
                        }

                        int alphaMode = static_cast<int>(mat.alphaMode);
                        const char* alphaItems[] = {"Opaque", "Mask", "Blend"};
                        if (ImGui::Combo("Alpha Mode##mat_alpha", &alphaMode, alphaItems, 3)) {
                            mat.alphaMode = static_cast<AlphaMode>(alphaMode);
                            edited = true;
                        }

                        edited |= ImGui::ColorEdit4("BaseColor##mat_basecolor", glm::value_ptr(mat.baseColorFactor));
                        edited |= ImGui::DragFloat("Metallic##mat_m", &mat.metallicFactor, 0.01f, 0.0f, 1.0f, "%.3f");
                        edited |= ImGui::DragFloat("Roughness##mat_r", &mat.roughnessFactor, 0.01f, 0.0f, 1.0f, "%.3f");
                        edited |= ImGui::DragFloat("Normal Scale##mat_n", &mat.normalScale, 0.01f, 0.0f, 5.0f, "%.3f");
                        edited |= ImGui::DragFloat("Occlusion Strength##mat_occ", &mat.occlusionStrength, 0.01f, 0.0f, 2.0f, "%.3f");
                        edited |= ImGui::ColorEdit3("Emissive##mat_e", glm::value_ptr(mat.emissiveFactor));
                        edited |= ImGui::DragFloat("Alpha Cutoff##mat_cutoff", &mat.alphaCutoff, 0.01f, 0.0f, 1.0f, "%.3f");
                        edited |= ImGui::Checkbox("Double Sided##mat_ds", &mat.doubleSided);

                        if (mat.materialModel == MaterialModel::Glass) {
                            ImGui::Separator();
                            ImGui::Text("Glass");
                            edited |= ImGui::DragFloat("IOR##glass_ior", &mat.ior, 0.01f, 1.0f, 3.0f, "%.3f");
                            edited |= ImGui::DragFloat("Transmission##glass_trans", &mat.transmissionFactor, 0.01f, 0.0f, 1.0f, "%.3f");
                            edited |= ImGui::DragFloat("Thickness##glass_thick", &mat.thickness, 0.01f, 0.0f, 100.0f, "%.3f");
                            edited |= ImGui::ColorEdit3("Attenuation Color##glass_col", glm::value_ptr(mat.attenuationColor));
                            edited |= ImGui::DragFloat("Attenuation Distance##glass_dist", &mat.attenuationDistance, 0.01f, 0.001f, 10000.0f, "%.3f");
                            edited |= ImGui::DragFloat("Refraction Strength##glass_refr", &mat.refractionStrength, 0.0005f, 0.0f, 0.2f, "%.4f");

                            if (ImGui::Button("Preset: Glass")) {
                                mat.materialModel = MaterialModel::Glass;
                                mat.alphaMode = AlphaMode::Blend;
                                mat.baseColorFactor = glm::vec4(1.0f, 1.0f, 1.0f, 0.15f);
                                mat.metallicFactor = 0.0f;
                                mat.roughnessFactor = 0.02f;
                                mat.ior = 1.5f;
                                mat.transmissionFactor = 1.0f;
                                mat.thickness = 1.0f;
                                mat.attenuationColor = glm::vec3(1.0f);
                                mat.attenuationDistance = 1.0f;
                                mat.refractionStrength = 0.02f;
                                edited = true;
                            }
                        } else {
                            ImGui::Separator();
                            ImGui::Text("Metal Presets");

                            static int metalPreset = 0;
                            const char* metalPresetItems[] = {
                                "Chrome (Polished)",
                                "Gold (Polished)",
                                "Copper (Polished)",
                                "Aluminum (Polished)",
                                "Steel (Polished)",
                                "Brushed Metal"
                            };

                            edited |= ImGui::Combo("Preset##metal_preset", &metalPreset, metalPresetItems, 6);

                            if (ImGui::Button("Apply Metal Preset")) {
                                mat.materialModel = MaterialModel::Standard;
                                mat.alphaMode = AlphaMode::Opaque;
                                mat.transmissionFactor = 0.0f;
                                mat.thickness = 1.0f;
                                mat.refractionStrength = 0.0f;

                                mat.metallicFactor = 1.0f;

                                if (metalPreset == 0) {
                                    mat.baseColorFactor = glm::vec4(0.549f, 0.556f, 0.554f, 1.0f);
                                    mat.roughnessFactor = 0.08f;
                                } else if (metalPreset == 1) {
                                    mat.baseColorFactor = glm::vec4(1.000f, 0.766f, 0.336f, 1.0f);
                                    mat.roughnessFactor = 0.12f;
                                } else if (metalPreset == 2) {
                                    mat.baseColorFactor = glm::vec4(0.955f, 0.637f, 0.538f, 1.0f);
                                    mat.roughnessFactor = 0.18f;
                                } else if (metalPreset == 3) {
                                    mat.baseColorFactor = glm::vec4(0.913f, 0.921f, 0.925f, 1.0f);
                                    mat.roughnessFactor = 0.15f;
                                } else if (metalPreset == 4) {
                                    mat.baseColorFactor = glm::vec4(0.560f, 0.570f, 0.580f, 1.0f);
                                    mat.roughnessFactor = 0.20f;
                                } else {
                                    mat.baseColorFactor = glm::vec4(0.750f, 0.750f, 0.750f, 1.0f);
                                    mat.roughnessFactor = 0.55f;
                                }

                                edited = true;
                            }
                        }

                        if (edited) {
                            ImGui::SameLine();
                            ImGui::Text("(edited)");
                        }

                        if (ImGui::Button("Apply Material")) {
                            m_pendingMaterialUpdate.model = m_selectedModel;
                            m_pendingMaterialUpdate.materialIndex = m_selectedMaterialIndex;
                            m_pendingMaterialUpdate.pending = true;
                        }
                    }
                }
            }
        }

                    ImGui::EndTabItem();
                }

                ImGui::EndTabBar();
            }

        ImGui::End();
    }

        if (m_showModelStatePanel && m_showInspectorPanel) {
            const float splitterH = panelSplitterH;
            const float splitterY = menuBarHeight + modelStateH - splitterH * 0.5f;
            const float maxModelStateH = std::max(modelStateMinH, availH - inspectorMinH);

            ImGui::SetNextWindowPos(ImVec2(rightX, splitterY), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(rightWidth, splitterH), ImGuiCond_Always);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
            ImGui::Begin(
                "##models_inspector_splitter",
                nullptr,
                ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_NoTitleBar |
                    ImGuiWindowFlags_NoScrollbar |
                    ImGuiWindowFlags_NoScrollWithMouse |
                    ImGuiWindowFlags_NoCollapse |
                    ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoNavFocus |
                    ImGuiWindowFlags_NoBackground);
            ImDrawList* splitterDrawList = ImGui::GetWindowDrawList();
            const ImVec2 splitterMin = ImGui::GetWindowPos();
            const ImVec2 splitterMax(splitterMin.x + ImGui::GetWindowSize().x, splitterMin.y + ImGui::GetWindowSize().y);
            ImGui::InvisibleButton("##models_inspector_splitter_btn", ImVec2(rightWidth, splitterH));

            const bool active = ImGui::IsItemActive();
            const bool hovered = ImGui::IsItemHovered();
            static float splitterDragStartHeight = 0.0f;
            static float splitterDragStartMouseY = 0.0f;
            if (hovered || active) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
            }
            if (ImGui::IsItemActivated()) {
                splitterDragStartHeight = modelStateH;
                splitterDragStartMouseY = io.MousePos.y;
            }
            if (active) {
                const float targetHeight = splitterDragStartHeight + (io.MousePos.y - splitterDragStartMouseY);
                m_modelStateHeight = std::clamp(targetHeight, modelStateMinH, maxModelStateH);
                modelStateH = m_modelStateHeight;
            }
            const ImU32 splitterCol = active
                ? IM_COL32(124, 174, 220, 255)
                : (hovered ? IM_COL32(104, 150, 196, 230) : IM_COL32(82, 96, 112, 190));
            const float gripY = splitterMin.y + splitterH * 0.5f;
            splitterDrawList->AddLine(
                ImVec2(splitterMin.x, gripY),
                ImVec2(splitterMax.x, gripY),
                splitterCol,
                active || hovered ? 2.0f : 1.0f);
            const bool deactivated = ImGui::IsItemDeactivated();
            ImGui::End();
            ImGui::PopStyleVar();

            if (deactivated) {
                saveUserSettings();
            }
        }

    if (m_showFileBrowser) {
        renderFileBrowser();
    }

    if (showViewSphere) {
        ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGuiIO& io = ImGui::GetIO();
        const float size = 124.0f;
        const float r = 50.0f;
        const float pad = 14.0f;

        const ImVec2 winPos(vp->Pos.x + io.DisplaySize.x - pad - size, vp->Pos.y + menuBarHeight + pad);
        ImGui::SetNextWindowPos(winPos, ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(size, size), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.0f);

        const ImGuiWindowFlags flags =
            ImGuiWindowFlags_NoDecoration |
            ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoSavedSettings |
            ImGuiWindowFlags_NoFocusOnAppearing |
            ImGuiWindowFlags_NoNav;

        if (ImGui::Begin("##ViewSphere", nullptr, flags)) {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const ImVec2 p0 = ImGui::GetWindowPos();
            const ImVec2 center(p0.x + size * 0.5f, p0.y + size * 0.5f);

            ImGui::InvisibleButton("##vsphere_drag_surface", ImVec2(size, size));
            const bool sphereHovered = ImGui::IsItemHovered();

            const float R = r;
            const float markerOrbit = R * 0.76f;
            const float markerHitRadius = 13.0f;
            auto clamp01 = [](float v) -> float { return std::clamp(v, 0.0f, 1.0f); };

            const float yaw = m_cameraController.getYaw();
            const float pitch = m_cameraController.getPitch();

            auto forwardFromYawPitch = [&](float yDeg, float pDeg) -> glm::vec3 {
                const float yr = glm::radians(yDeg);
                const float pr = glm::radians(pDeg);
                const float cp = std::cos(pr);
                return glm::normalize(glm::vec3(std::sin(yr) * cp, std::sin(pr), std::cos(yr) * cp));
            };

            auto snapToView = [&](float yDeg, float pDeg) {
                m_cameraController.setRotation(yDeg, pDeg);
                m_cameraController.update(m_camera);
            };

            const glm::vec3 camFwd = forwardFromYawPitch(yaw, pitch);
            const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
            glm::vec3 camRight = glm::cross(worldUp, camFwd);
            if (glm::dot(camRight, camRight) < 1e-8f) {
                camRight = glm::vec3(1.0f, 0.0f, 0.0f);
            }
            camRight = glm::normalize(camRight);
            const glm::vec3 camUp = glm::normalize(glm::cross(camFwd, camRight));

            auto toView = [&](const glm::vec3& vWorld) -> glm::vec3 {
                return glm::vec3(glm::dot(vWorld, camRight), glm::dot(vWorld, camUp), glm::dot(vWorld, camFwd));
            };

            struct ViewSphereMarker {
                glm::vec3 dir;
                const char* label;
                const char* tooltip;
                float yaw;
                float pitch;
                ImU32 color;
                ImVec2 pos;
                float z;
                bool hovered;
            };

            ViewSphereMarker markers[] = {
                {glm::vec3(0.0f, 0.0f, 1.0f), "F", "Front", 0.0f, 0.0f, IM_COL32(70, 145, 255, 255), ImVec2(), 0.0f, false},
                {glm::vec3(0.0f, 0.0f, -1.0f), "B", "Back", 180.0f, 0.0f, IM_COL32(70, 145, 255, 255), ImVec2(), 0.0f, false},
                {glm::vec3(1.0f, 0.0f, 0.0f), "R", "Right", 90.0f, 0.0f, IM_COL32(255, 105, 105, 255), ImVec2(), 0.0f, false},
                {glm::vec3(-1.0f, 0.0f, 0.0f), "L", "Left", -90.0f, 0.0f, IM_COL32(255, 105, 105, 255), ImVec2(), 0.0f, false},
                {glm::vec3(0.0f, 1.0f, 0.0f), "T", "Top", 0.0f, 89.0f, IM_COL32(105, 235, 145, 255), ImVec2(), 0.0f, false},
                {glm::vec3(0.0f, -1.0f, 0.0f), "D", "Bottom", 0.0f, -89.0f, IM_COL32(105, 235, 145, 255), ImVec2(), 0.0f, false},
            };

            int hoveredMarker = -1;
            for (int i = 0; i < 6; ++i) {
                const glm::vec3 v = toView(glm::normalize(markers[i].dir));
                markers[i].pos = ImVec2(center.x + v.x * markerOrbit, center.y - v.y * markerOrbit);
                markers[i].z = v.z;
                const float dx = io.MousePos.x - markers[i].pos.x;
                const float dy = io.MousePos.y - markers[i].pos.y;
                markers[i].hovered = sphereHovered && (dx * dx + dy * dy <= markerHitRadius * markerHitRadius);
                if (markers[i].hovered && (hoveredMarker < 0 || markers[i].z > markers[hoveredMarker].z)) {
                    hoveredMarker = i;
                }
            }

            const ImU32 panelShadow = IM_COL32(0, 0, 0, 95);
            const ImU32 panelFill = sphereHovered ? IM_COL32(22, 26, 34, 190) : IM_COL32(18, 21, 28, 165);
            const ImU32 panelEdge = sphereHovered ? IM_COL32(255, 255, 255, 80) : IM_COL32(255, 255, 255, 42);
            dl->AddRectFilled(ImVec2(p0.x + 5.0f, p0.y + 7.0f), ImVec2(p0.x + size + 5.0f, p0.y + size + 7.0f), panelShadow, 20.0f);
            dl->AddRectFilled(p0, ImVec2(p0.x + size, p0.y + size), panelFill, 20.0f);
            dl->AddRect(p0, ImVec2(p0.x + size, p0.y + size), panelEdge, 20.0f, 0, 1.2f);

            dl->AddCircleFilled(ImVec2(center.x + 2.0f, center.y + 3.0f), R + 2.0f, IM_COL32(0, 0, 0, 92), 72);
            dl->AddCircleFilled(center, R, sphereHovered ? IM_COL32(38, 45, 58, 232) : IM_COL32(31, 37, 49, 218), 72);
            dl->AddCircle(center, R, sphereHovered ? IM_COL32(255, 255, 255, 150) : IM_COL32(245, 248, 255, 90), 72, 1.8f);

            auto drawMarker = [&](const ViewSphereMarker& marker, bool active) {
                const float z01 = clamp01(0.5f * (marker.z + 1.0f));
                const float radius = active ? 12.0f : (7.0f + 2.0f * z01);
                const int alpha = active ? 255 : static_cast<int>(80.0f + 155.0f * z01);
                const ImU32 halo = active ? IM_COL32(255, 255, 255, 105) : IM_COL32(255, 255, 255, static_cast<int>(28.0f + 32.0f * z01));
                const ImU32 fill = active ? marker.color : (marker.z >= 0.0f ? marker.color : IM_COL32(120, 128, 145, alpha));
                dl->AddCircleFilled(marker.pos, radius + 4.0f, halo, 24);
                dl->AddCircleFilled(marker.pos, radius, fill, 24);
                dl->AddCircle(marker.pos, radius, IM_COL32(255, 255, 255, active ? 230 : 120), 24, 1.0f);

                const ImVec2 ts = ImGui::CalcTextSize(marker.label);
                dl->AddText(ImVec2(marker.pos.x - ts.x * 0.5f + 1.0f, marker.pos.y - ts.y * 0.5f + 1.0f), IM_COL32(0, 0, 0, 120), marker.label);
                dl->AddText(ImVec2(marker.pos.x - ts.x * 0.5f, marker.pos.y - ts.y * 0.5f), IM_COL32(255, 255, 255, active ? 255 : alpha), marker.label);
            };

            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < 6; ++i) {
                    if ((pass == 0 && markers[i].z >= 0.0f) || (pass == 1 && markers[i].z < 0.0f)) {
                        continue;
                    }
                    drawMarker(markers[i], i == hoveredMarker);
                }
            }

            static bool dragging = false;
            static ImVec2 pressPos{};
            static float yawStart = 0.0f;
            static float pitchStart = 0.0f;
            static int pressedMarker = -1;

            if (sphereHovered && hoveredMarker >= 0) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ImGui::SetTooltip("Snap to %s view", markers[hoveredMarker].tooltip);
            } else if (sphereHovered) {
                ImGui::SetTooltip("Drag to orbit camera\nClick a label to snap view");
            }

            if (sphereHovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                dragging = false;
                pressPos = io.MousePos;
                yawStart = yaw;
                pitchStart = pitch;
                pressedMarker = hoveredMarker;
            }

            if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && (pressedMarker >= 0 || sphereHovered || dragging)) {
                const float dxp = io.MousePos.x - pressPos.x;
                const float dyp = io.MousePos.y - pressPos.y;
                const float dist2 = dxp * dxp + dyp * dyp;
                if (!dragging && pressedMarker < 0 && dist2 > 9.0f) {
                    dragging = true;
                }
                if (dragging) {
                    const float newYaw = yawStart + (dxp / std::max(1.0f, R)) * 180.0f;
                    float newPitch = pitchStart + (-dyp / std::max(1.0f, R)) * 90.0f;
                    newPitch = std::clamp(newPitch, -89.0f, 89.0f);
                    m_cameraController.setRotation(newYaw, newPitch);
                    m_cameraController.update(m_camera);
                }
            }

            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                if (!dragging && pressedMarker >= 0) {
                    snapToView(markers[pressedMarker].yaw, markers[pressedMarker].pitch);
                }
                dragging = false;
                pressedMarker = -1;
            }
        }
        ImGui::End();
    }

    if ((showClothBoundsOverlay || showFluidBoundsOverlay || showModelPhysicsBoundsOverlay) && m_scene) {
        const glm::mat4 viewProj = m_camera.getProjection() * m_camera.getView();

        ImDrawList* drawList = ImGui::GetForegroundDrawList();
        const float thickness = 2.0f;

        auto project = [&](const glm::vec3& worldPos, ImVec2& out) -> bool {
            const glm::vec4 clip = viewProj * glm::vec4(worldPos, 1.0f);
            if (clip.w <= 1e-6f) return false;
            const glm::vec3 ndc = glm::vec3(clip) / clip.w;

            ImGuiViewport* vp = ImGui::GetMainViewport();
            const ImGuiIO& io = ImGui::GetIO();
            const VkExtent2D extent = m_swapChain ? m_swapChain->getExtent() : VkExtent2D{0, 0};
            const float fbW = std::max(1.0f, static_cast<float>(extent.width));
            const float fbH = std::max(1.0f, static_cast<float>(extent.height));
            const float px = (ndc.x * 0.5f + 0.5f) * fbW;
            const float py = (ndc.y * 0.5f + 0.5f) * fbH;
            const float sx = std::max(1e-6f, io.DisplayFramebufferScale.x);
            const float sy = std::max(1e-6f, io.DisplayFramebufferScale.y);
            out.x = vp->Pos.x + px / sx;
            out.y = vp->Pos.y + py / sy;
            return true;
        };

        auto addLineDashed = [&](const ImVec2& a, const ImVec2& b, ImU32 col) {
            const float dx = b.x - a.x;
            const float dy = b.y - a.y;
            const float len = std::sqrt(dx * dx + dy * dy);
            if (len <= 1e-3f) return;

            const float dashLen = 8.0f;
            const float gapLen = 4.0f;
            const float step = dashLen + gapLen;

            const float ux = dx / len;
            const float uy = dy / len;

            float t = 0.0f;
            while (t < len) {
                const float t0 = t;
                const float t1 = std::min(t + dashLen, len);

                const ImVec2 p0{a.x + ux * t0, a.y + uy * t0};
                const ImVec2 p1{a.x + ux * t1, a.y + uy * t1};
                drawList->AddLine(p0, p1, col, thickness);

                t += step;
            }
        };

        auto drawEdgesForCorners = [&](const glm::vec3 worldCorners[8], ImU32 col, bool dashed) {
            auto drawEdge = [&](int a, int b) {
                ImVec2 pa, pb;
                if (!project(worldCorners[a], pa)) return;
                if (!project(worldCorners[b], pb)) return;
                if (dashed) addLineDashed(pa, pb, col);
                else drawList->AddLine(pa, pb, col, thickness);
            };

            drawEdge(0, 1);
            drawEdge(1, 3);
            drawEdge(3, 2);
            drawEdge(2, 0);

            drawEdge(4, 5);
            drawEdge(5, 7);
            drawEdge(7, 6);
            drawEdge(6, 4);

            drawEdge(0, 4);
            drawEdge(1, 5);
            drawEdge(2, 6);
            drawEdge(3, 7);
        };

        if (m_simulationPipeline) {
            const SimulationSettings& s = m_simulationPipeline->settings();

            if (s.type == SimulationType::Cloth) {
                if (!showClothBoundsOverlay) {
                    // nothing
                } else {
                    const ClothParams params = m_simulationPipeline->cloth().getParams();
                    if (params.enableBounds) {
                        Model* lastClothModel = nullptr;
                        for (const auto& m : m_scene->getModels()) {
                            if (m && m->getName() == "Cloth") {
                                lastClothModel = m.get();
                            }
                        }

                        if (lastClothModel) {
                            const glm::vec3 bmin = glm::min(params.boundsMin, params.boundsMax);
                            const glm::vec3 bmax = glm::max(params.boundsMin, params.boundsMax);
                            const glm::mat4 transform = lastClothModel->getTransform();

                            glm::vec3 worldCorners[8];
                            const glm::vec3 localCorners[8] = {
                                {bmin.x, bmin.y, bmin.z},
                                {bmax.x, bmin.y, bmin.z},
                                {bmin.x, bmax.y, bmin.z},
                                {bmax.x, bmax.y, bmin.z},
                                {bmin.x, bmin.y, bmax.z},
                                {bmax.x, bmin.y, bmax.z},
                                {bmin.x, bmax.y, bmax.z},
                                {bmax.x, bmax.y, bmax.z},
                            };

                            for (int i = 0; i < 8; i++) {
                                const glm::vec4 p = transform * glm::vec4(localCorners[i], 1.0f);
                                worldCorners[i] = glm::vec3(p);
                            }

                            const ImU32 col = IM_COL32(255, 220, 0, 200);
                            drawEdgesForCorners(worldCorners, col, false);
                        }
                    }
                }
            } else if (s.type == SimulationType::Fluid) {
                if (!showFluidBoundsOverlay) {
                    // nothing
                } else {
                    glm::vec3 worldCorners[8];
                    const FluidParams params = m_simulationPipeline->fluid().getParams();
                    const glm::vec3 bmin = glm::min(params.boundsMin, params.boundsMax);
                    const glm::vec3 bmax = glm::max(params.boundsMin, params.boundsMax);
                    const glm::vec3 localCorners[8] = {
                        {bmin.x, bmin.y, bmin.z},
                        {bmax.x, bmin.y, bmin.z},
                        {bmin.x, bmax.y, bmin.z},
                        {bmax.x, bmax.y, bmin.z},
                        {bmin.x, bmin.y, bmax.z},
                        {bmax.x, bmin.y, bmax.z},
                        {bmin.x, bmax.y, bmax.z},
                        {bmax.x, bmax.y, bmax.z},
                    };

                    for (int i = 0; i < 8; i++) {
                        worldCorners[i] = localCorners[i];
                    }

                    const ImU32 col = IM_COL32(0, 200, 255, 200);
                    drawEdgesForCorners(worldCorners, col, false);
                }
            }
        }

        if (showModelPhysicsBoundsOverlay) {
            glm::vec3 worldCorners[8];
            const glm::vec3 bmin = glm::min(m_modelPhysicsGlobalBoundsMin, m_modelPhysicsGlobalBoundsMax);
            const glm::vec3 bmax = glm::max(m_modelPhysicsGlobalBoundsMin, m_modelPhysicsGlobalBoundsMax);
            const glm::vec3 localCorners[8] = {
                {bmin.x, bmin.y, bmin.z},
                {bmax.x, bmin.y, bmin.z},
                {bmin.x, bmax.y, bmin.z},
                {bmax.x, bmax.y, bmin.z},
                {bmin.x, bmin.y, bmax.z},
                {bmax.x, bmin.y, bmax.z},
                {bmin.x, bmax.y, bmax.z},
                {bmax.x, bmax.y, bmax.z},
            };

            for (int i = 0; i < 8; i++) {
                worldCorners[i] = localCorners[i];
            }

            const ImU32 col = IM_COL32(255, 100, 255, 220);
            drawEdgesForCorners(worldCorners, col, true);
        }
    }

    ImGui::Render();
}

}

void Application::openFileBrowser(FileBrowserMode mode, std::function<void(const std::string&)> onSelect) {
    m_fileBrowserMode = mode;
    m_fileBrowserOnSelect = std::move(onSelect);
    m_fileBrowserSelected.clear();
    m_fileBrowserSearch[0] = '\0';
    m_showFileBrowser = true;

    m_fileBrowserError.clear();
    if (m_currentDirectory.empty()) {
        try {
            m_currentDirectory = std::filesystem::current_path().string();
        } catch (const std::exception& e) {
            m_currentDirectory.clear();
            m_fileBrowserError = e.what();
        }
    }

    if (!m_currentDirectory.empty()) {
        auto it = (std::find)(m_recentDirectories.begin(), m_recentDirectories.end(), m_currentDirectory);
        if (it != m_recentDirectories.end()) {
            m_recentDirectories.erase(it);
        }
        m_recentDirectories.insert(m_recentDirectories.begin(), m_currentDirectory);
        if (m_recentDirectories.size() > 10) {
            m_recentDirectories.pop_back();
        }
    }

    refreshDirectoryEntries();
}

void Application::refreshDirectoryEntries() {
    m_directoryEntries.clear();
    m_fileBrowserError.clear();

    if (m_currentDirectory.empty()) {
        m_fileBrowserError = "Current directory is empty";
        return;
    }

    try {
        // Add parent directory entry
        m_directoryEntries.push_back("..");

        std::vector<std::string> dirs;
        std::vector<std::string> files;

        std::error_code ec;
        std::filesystem::directory_iterator it(
            m_currentDirectory,
            std::filesystem::directory_options::skip_permission_denied,
            ec);
        if (ec) {
            m_fileBrowserError = ec.message();
            return;
        }

        const std::filesystem::directory_iterator end;
        for (; it != end; it.increment(ec)) {
            if (ec) {
                m_fileBrowserError = ec.message();
                break;
            }

            const auto& entry = *it;
            std::string name;
            try {
                name = entry.path().filename().string();
            } catch (...) {
                continue;
            }

            std::error_code typeEc;
            const bool isDir = entry.is_directory(typeEc);
            if (typeEc) {
                continue;
            }

            if (isDir) {
                if (strlen(m_fileBrowserSearch) > 0) {
                    std::string nLower = name;
                    std::transform(nLower.begin(), nLower.end(), nLower.begin(), ::tolower);
                    std::string q = m_fileBrowserSearch;
                    std::transform(q.begin(), q.end(), q.begin(), ::tolower);
                    if (nLower.find(q) == std::string::npos) {
                        continue;
                    }
                }
                dirs.push_back("[DIR] " + name);
            } else {
                std::string ext;
                try {
                    ext = entry.path().extension().string();
                } catch (...) {
                    continue;
                }
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

                bool extOk = false;
                if (m_fileBrowserMode == FileBrowserMode::Model) {
                    extOk = (ext == ".gltf" || ext == ".glb" || ext == ".obj");
                } else if (m_fileBrowserMode == FileBrowserMode::Texture) {
                    extOk = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".tga" || ext == ".bmp" || ext == ".hdr");
                } else if (m_fileBrowserMode == FileBrowserMode::ScenePreset) {
                    extOk = (ext == ".json");
                } else {
                    extOk = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".tga" || ext == ".bmp" || ext == ".hdr");
                }
                if (!extOk) {
                    continue;
                }

                if (strlen(m_fileBrowserSearch) > 0) {
                    std::string nLower = name;
                    std::transform(nLower.begin(), nLower.end(), nLower.begin(), ::tolower);
                    std::string q = m_fileBrowserSearch;
                    std::transform(q.begin(), q.end(), q.begin(), ::tolower);
                    if (nLower.find(q) == std::string::npos) {
                        continue;
                    }
                }

                files.push_back(name);
            }
        }

        // Sort and add directories first, then files
        std::sort(dirs.begin(), dirs.end());
        std::sort(files.begin(), files.end());

        for (const auto& dir : dirs) {
            m_directoryEntries.push_back(dir);
        }
        for (const auto& file : files) {
            m_directoryEntries.push_back(file);
        }
    } catch (const std::exception& e) {
        m_fileBrowserError = e.what();
        std::cerr << "Error reading directory: " << e.what() << std::endl;
    }
}

void Application::renderFileBrowser() {
    ImGui::SetNextWindowSize(ImVec2(500, 400), ImGuiCond_FirstUseEver);

    if (ImGui::Begin("File Browser", &m_showFileBrowser)) {
        // Current path display
        ImGui::Text("Current: %s", m_currentDirectory.c_str());
        if (!m_fileBrowserError.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.3f, 0.3f, 1.0f), "%s", m_fileBrowserError.c_str());
        }

        if (!m_recentDirectories.empty() && ImGui::TreeNode("Recent Directories")) {
            for (size_t i = 0; i < m_recentDirectories.size(); i++) {
                const std::string& dir = m_recentDirectories[i];
                std::string label = dir + "##recent_dir_" + std::to_string(i);
                if (ImGui::Selectable(label.c_str())) {
                    m_currentDirectory = dir;
                    m_fileBrowserSelected.clear();
                    refreshDirectoryEntries();
                }
            }
            ImGui::TreePop();
        }

        bool searchChanged = false;
        ImGui::SetNextItemWidth(-60);
        searchChanged |= ImGui::InputText("Search", m_fileBrowserSearch, sizeof(m_fileBrowserSearch));
        ImGui::SameLine();
        if (ImGui::Button("Clear##search")) {
            m_fileBrowserSearch[0] = '\0';
            searchChanged = true;
        }
        if (searchChanged) {
            m_fileBrowserSelected.clear();
            refreshDirectoryEntries();
        }

        ImGui::Separator();

        ImGui::BeginChild("FileList", ImVec2(0, -30), true);

        for (size_t i = 0; i < m_directoryEntries.size(); i++) {
            const auto& entry = m_directoryEntries[i];

            const bool isDir = (entry == ".." || entry.rfind("[DIR] ", 0) == 0);
            const std::string displayName = entry.empty() ? std::string("(empty)") : entry;
            const std::string label = displayName + "##entry_" + std::to_string(i);

            const bool isSelected = (!isDir && m_fileBrowserSelected == entry);

            if (isDir) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.8f, 0.2f, 1.0f));
            }

            if (ImGui::Selectable(label.c_str(), isSelected, ImGuiSelectableFlags_AllowDoubleClick)) {
                if (ImGui::IsMouseDoubleClicked(0)) {
                    try {
                        if (entry == "..") {
                            std::filesystem::path path(m_currentDirectory);
                            std::filesystem::path parent = path.parent_path();
                            if (!parent.empty() && parent != path) {
                                m_currentDirectory = parent.string();
                                m_fileBrowserSelected.clear();

                                auto it = (std::find)(m_recentDirectories.begin(), m_recentDirectories.end(), m_currentDirectory);
                                if (it != m_recentDirectories.end()) {
                                    m_recentDirectories.erase(it);
                                }
                                m_recentDirectories.insert(m_recentDirectories.begin(), m_currentDirectory);
                                if (m_recentDirectories.size() > 10) {
                                    m_recentDirectories.pop_back();
                                }

                                refreshDirectoryEntries();
                            }
                        } else if (entry.rfind("[DIR] ", 0) == 0) {
                            std::string dirName = entry.substr(6);
                            m_currentDirectory = (std::filesystem::path(m_currentDirectory) / dirName).string();
                            m_fileBrowserSelected.clear();

                            auto it = (std::find)(m_recentDirectories.begin(), m_recentDirectories.end(), m_currentDirectory);
                            if (it != m_recentDirectories.end()) {
                                m_recentDirectories.erase(it);
                            }
                            m_recentDirectories.insert(m_recentDirectories.begin(), m_currentDirectory);
                            if (m_recentDirectories.size() > 10) {
                                m_recentDirectories.pop_back();
                            }

                            refreshDirectoryEntries();
                        } else {
                            std::string fullPath = (std::filesystem::path(m_currentDirectory) / entry).string();
                            if (m_fileBrowserOnSelect) {
                                m_fileBrowserOnSelect(fullPath);
                            }

                            auto it = (std::find)(m_recentDirectories.begin(), m_recentDirectories.end(), m_currentDirectory);
                            if (it != m_recentDirectories.end()) {
                                m_recentDirectories.erase(it);
                            }
                            m_recentDirectories.insert(m_recentDirectories.begin(), m_currentDirectory);
                            if (m_recentDirectories.size() > 10) {
                                m_recentDirectories.pop_back();
                            }

                            m_showFileBrowser = false;
                        }
                    } catch (const std::exception& e) {
                        m_fileBrowserError = e.what();
                    }
                } else if (!isDir) {
                    m_fileBrowserSelected = entry;
                }
            }

            if (!isDir && ImGui::IsItemHovered()) {
                std::string fullPath = (std::filesystem::path(m_currentDirectory) / entry).string();
                ImGui::SetTooltip("%s", fullPath.c_str());
            }

            if (isDir) {
                ImGui::PopStyleColor();
            }
        }

        ImGui::EndChild();
        // Close button
        if (m_fileBrowserSelected.empty()) {
            ImGui::BeginDisabled();
        }
        if (ImGui::Button("Open")) {
            try {
                std::string fullPath = (std::filesystem::path(m_currentDirectory) / m_fileBrowserSelected).string();
                if (m_fileBrowserOnSelect) {
                    m_fileBrowserOnSelect(fullPath);
                }
                m_showFileBrowser = false;
            } catch (const std::exception& e) {
                m_fileBrowserError = e.what();
            }
        }
        if (m_fileBrowserSelected.empty()) {
            ImGui::EndDisabled();
        }
        ImGui::SameLine();
        if (ImGui::Button("Close")) {
            m_showFileBrowser = false;
        }
    }
    ImGui::End();
}

void Application::setupCallbacks() {
    m_window->setKeyCallback([this](int key, int action, int mods) {
        onKey(key, action, mods);
    });
    m_window->setMouseButtonCallback([this](int button, int action, int mods) {
        onMouseButton(button, action, mods);
    });
    m_window->setCursorPosCallback([this](double xpos, double ypos) {
        onCursorPos(xpos, ypos);
    });
    m_window->setScrollCallback([this](double xoffset, double yoffset) {
        onScroll(xoffset, yoffset);
    });
}

void Application::onKey(int key, int action, int mods) {
    if (action == GLFW_PRESS) {
        if (m_modalTransformActive) {
            if (key == GLFW_KEY_ESCAPE) {
                cancelModalTransform();
                return;
            }
            if (key == GLFW_KEY_ENTER || key == GLFW_KEY_KP_ENTER) {
                confirmModalTransform();
                return;
            }
            if (key == GLFW_KEY_X) {
                toggleModalAxis(0);
                return;
            }
            if (key == GLFW_KEY_Y) {
                toggleModalAxis(1);
                return;
            }
            if (key == GLFW_KEY_Z) {
                toggleModalAxis(2);
                return;
            }
            if (key == GLFW_KEY_G) {
                beginModalTransform(ModelTransformMode::Translate);
                return;
            }
            if (key == GLFW_KEY_R) {
                beginModalTransform(ModelTransformMode::Rotate);
                return;
            }
            if (key == GLFW_KEY_S) {
                beginModalTransform(ModelTransformMode::Scale);
                return;
            }
        }

        const ImGuiIO& io = ImGui::GetIO();
        const bool transformShortcut =
            (key == GLFW_KEY_G) ||
            (key == GLFW_KEY_S) ||
            (key == GLFW_KEY_R && !(mods & GLFW_MOD_CONTROL));
        const bool allowTransformShortcutThroughUi =
            transformShortcut && m_selectedModel && !io.WantTextInput && !m_showFileBrowser;
        if (io.WantCaptureKeyboard && !allowTransformShortcutThroughUi) return;

        // Fly-cam owns WASD/QE (and conveniently S/G/R too). While the
        // user is flying (Move-mode on, Alt held, or RMB held), swallow
        // the modal triggers so pressing S for "back" does not
        // accidentally put the selected model into scale-modal.
        GLFWwindow* winHandle = m_window->getHandle();
        const bool flyActive = m_rmbCameraActive ||
            (glfwGetKey(winHandle, GLFW_KEY_LEFT_ALT) == GLFW_PRESS) ||
            (glfwGetKey(winHandle, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS);

        if (key == GLFW_KEY_ESCAPE) {
            glfwSetWindowShouldClose(m_window->getHandle(), GLFW_TRUE);
        } else if (key == GLFW_KEY_H) {
            m_showImGui = !m_showImGui;
        } else if (key == GLFW_KEY_R && (mods & GLFW_MOD_CONTROL)) {
            setRenderMode((m_renderMode == RenderMode::PBR) ? RenderMode::RayTracing : RenderMode::PBR);
        } else if (key == GLFW_KEY_G && !flyActive) {
            beginModalTransform(ModelTransformMode::Translate);
        } else if (key == GLFW_KEY_R && !flyActive) {
            beginModalTransform(ModelTransformMode::Rotate);
        } else if (key == GLFW_KEY_S && !flyActive) {
            beginModalTransform(ModelTransformMode::Scale);
        }
    }
}

void Application::onMouseButton(int button, int action, int mods) {
    (void)mods;

    // Always clean up RMB fly-cam state on release, even if the cursor
    // drifted over ImGui between press and release; otherwise the cached
    // m_rmbCameraActive flag would leak and wedge the camera into
    // "always looking" mode.
    if (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_RELEASE && m_rmbCameraActive) {
        const bool wasTap = !m_rmbDidDrag;
        const bool overImGui = ImGui::GetIO().WantCaptureMouse;
        m_rmbCameraActive = false;
        m_rmbDidDrag = false;
        // Only open the scene context menu when the release really was
        // a viewport click: (1) no drag happened, (2) not inside a
        // modal-transform (RMB there = cancel), (3) cursor is not over
        // an ImGui panel (otherwise the popup would spawn behind the UI
        // at an unexpected position).
        if (wasTap && !m_modalTransformActive && !overImGui) {
            m_window->getCursorPos(m_sceneContextMenuX, m_sceneContextMenuY);
            m_openSceneContextMenu = true;
        }
        return;
    }

    if (m_modalTransformActive) {
        if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
            confirmModalTransform();
            return;
        }
        if (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS) {
            cancelModalTransform();
            return;
        }
    }

    if (ImGui::GetIO().WantCaptureMouse) return;

    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        if (action == GLFW_PRESS) {
            GLFWwindow* window = m_window->getHandle();
            const bool altDown = (glfwGetKey(window, GLFW_KEY_LEFT_ALT) == GLFW_PRESS) ||
                                 (glfwGetKey(window, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS);
            if (altDown && !m_modalTransformActive) {
                double mx = 0.0;
                double my = 0.0;
                m_window->getCursorPos(mx, my);

                int winW = 0;
                int winH = 0;
                glfwGetWindowSize(window, &winW, &winH);
                const float w = std::max(1.0f, static_cast<float>(winW));
                const float h = std::max(1.0f, static_cast<float>(winH));
                const float ndcX = static_cast<float>(mx / w) * 2.0f - 1.0f;
                const float ndcY = static_cast<float>(my / h) * 2.0f - 1.0f;

                const glm::mat4 invVP = glm::inverse(m_camera.getProjection() * m_camera.getView());
                glm::vec4 nearH = invVP * glm::vec4(ndcX, ndcY, 0.0f, 1.0f);
                glm::vec4 farH = invVP * glm::vec4(ndcX, ndcY, 1.0f, 1.0f);
                if (std::abs(nearH.w) > 1e-6f && std::abs(farH.w) > 1e-6f) {
                    const glm::vec3 nearP = glm::vec3(nearH) / nearH.w;
                    const glm::vec3 farP = glm::vec3(farH) / farH.w;

                    const glm::vec3 origin = m_camera.getPosition();
                    glm::vec3 dir = farP - origin;
                    const float dirL = glm::length(dir);
                    if (dirL > 1e-6f) dir /= dirL;
                    else dir = glm::vec3(0.0f, 0.0f, -1.0f);

                    bool hit = false;
                    glm::vec3 hitP{0.0f};

                    if (m_simulationPipeline) {
                        const FluidParams fp = m_simulationPipeline->fluid().getParams();
                        const glm::vec3 bmin = glm::min(fp.boundsMin, fp.boundsMax);
                        const glm::vec3 bmax = glm::max(fp.boundsMin, fp.boundsMax);

                        float tmin = 0.0f;
                        float tmax = 1e30f;
                        for (int a = 0; a < 3; ++a) {
                            const float o = origin[a];
                            const float d = dir[a];
                            if (std::abs(d) < 1e-6f) {
                                if (o < bmin[a] || o > bmax[a]) {
                                    tmin = 1e30f;
                                    tmax = 0.0f;
                                    break;
                                }
                            } else {
                                const float invD = 1.0f / d;
                                float t0 = (bmin[a] - o) * invD;
                                float t1 = (bmax[a] - o) * invD;
                                if (t0 > t1) {
                                    float tmp = t0;
                                    t0 = t1;
                                    t1 = tmp;
                                }
                                tmin = std::max(tmin, t0);
                                tmax = std::min(tmax, t1);
                                if (tmax < tmin) break;
                            }
                        }

                        if (tmax >= tmin) {
                            const float t = (tmin > 0.0f) ? tmin : tmax;
                            if (t > 0.0f) {
                                hit = true;
                                hitP = origin + dir * t;
                            }
                        }
                    }

                    if (!hit) {
                        const glm::vec3 target = m_cameraController.getTarget();
                        const glm::vec3 camPos = m_cameraController.getPosition();
                        glm::vec3 forward = target - camPos;
                        const float fL = glm::length(forward);
                        if (fL > 1e-6f) forward /= fL;
                        const float denom = glm::dot(dir, forward);
                        if (std::abs(denom) > 1e-6f) {
                            const float t = glm::dot(target - origin, forward) / denom;
                            if (t > 0.0f) {
                                hit = true;
                                hitP = origin + dir * t;
                            }
                        }
                    }

                    if (hit) {
                        m_cameraController.setTarget(hitP);
                        m_cameraController.update(m_camera);
                    }
                }
            }
            m_mousePressed = true;
            m_window->getCursorPos(m_lastMouseX, m_lastMouseY);
        } else if (action == GLFW_RELEASE) {
            m_mousePressed = false;
            m_modelTransformActive = false;
            m_modelTransformMode = ModelTransformMode::None;
        }
    }

    if (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS) {
        // UE-style: arm the fly-cam and defer the menu decision until
        // release. The RELEASE handler above will open the menu only if
        // no drag happened in between.
        m_rmbCameraActive = true;
        m_rmbDidDrag = false;
        m_window->getCursorPos(m_rmbPressX, m_rmbPressY);
        m_lastMouseX = m_rmbPressX;
        m_lastMouseY = m_rmbPressY;
    }
}

void Application::onCursorPos(double xpos, double ypos) {
    // RMB fly-cam takes precedence over everything and ignores ImGui's
    // capture flag: once armed on the viewport, the drag must keep
    // tracking even if the cursor wanders over an ImGui panel,
    // otherwise the delta stored in m_lastMouseX/Y becomes stale and
    // the view flicks when the cursor re-enters the viewport. This also
    // guarantees m_rmbDidDrag updates correctly for the release-time
    // tap-vs-drag decision.
    if (m_rmbCameraActive && !m_modalTransformActive) {
        const float rawX = static_cast<float>(xpos - m_lastMouseX);
        const float rawY = static_cast<float>(ypos - m_lastMouseY);
        const float lookMul = std::max(0.0f, m_cameraLookSpeedMul);

        const double dxFromPress = xpos - m_rmbPressX;
        const double dyFromPress = ypos - m_rmbPressY;
        if (!m_rmbDidDrag && (dxFromPress * dxFromPress + dyFromPress * dyFromPress) > 16.0) {
            m_rmbDidDrag = true;
        }

        if (m_rmbDidDrag) {
            // First-person look with FPS convention: cursor-right
            // turns the camera right (world slides left), cursor-down
            // looks down (world slides up). The orbit math is done by
            // processMouseMovement; we then shift target by the camera
            // position delta so the camera stays pinned in place -
            // visually it rotates around itself, not around target.
            // Negating both deltas feeds the FPS direction into the
            // base controller (whose native direction is "grab").
            // Side-effect: after a look, target lands along the new
            // look direction, so a subsequent LMB orbit pivots around
            // whatever the user was just looking at.
            const glm::vec3 posBefore = m_cameraController.getPosition();
            m_cameraController.processMouseMovement(-rawX * lookMul, -rawY * lookMul);
            const glm::vec3 posAfter = m_cameraController.getPosition();
            const glm::vec3 target = m_cameraController.getTarget();
            m_cameraController.setTarget(target + (posBefore - posAfter));
            m_cameraController.update(m_camera);
        }

        m_lastMouseX = xpos;
        m_lastMouseY = ypos;
        return;
    }

    if (m_modalTransformActive && m_modalTransformModel) {
        auto it = m_modelTransforms.find(m_modalTransformModel);
        if (it != m_modelTransforms.end()) {
            ModelTransformState st = m_modalTransformStart;

            const double dx = xpos - m_modalTransformStartMouseX;
            const double dy = ypos - m_modalTransformStartMouseY;

            const glm::mat4 invView = glm::inverse(m_camera.getView());
            const glm::vec3 camRight = glm::normalize(glm::vec3(invView[0]));
            const glm::vec3 camUp = glm::normalize(glm::vec3(invView[1]));

            if (m_modalTransformMode == ModelTransformMode::Translate) {
                const float k = m_modelTranslateSpeed * 0.005f;

                glm::vec3 delta = camRight * static_cast<float>(dx * k) + camUp * static_cast<float>(-dy * k);
                if (m_modalTransformAxis == 0) delta = glm::vec3(static_cast<float>((dx - dy) * k), 0.0f, 0.0f);
                else if (m_modalTransformAxis == 1) delta = glm::vec3(0.0f, static_cast<float>((dx - dy) * k), 0.0f);
                else if (m_modalTransformAxis == 2) delta = glm::vec3(0.0f, 0.0f, static_cast<float>((dx - dy) * k));

                st.translation += delta;
            } else if (m_modalTransformMode == ModelTransformMode::Rotate) {
                const float k = m_modelRotateSpeedDeg * 0.01f;

                if (m_modalTransformAxis == 0) st.rotationDeg.x += static_cast<float>(dx * k);
                else if (m_modalTransformAxis == 1) st.rotationDeg.y += static_cast<float>(dx * k);
                else if (m_modalTransformAxis == 2) st.rotationDeg.z += static_cast<float>(dx * k);
                else {
                    st.rotationDeg.y += static_cast<float>(dx * k);
                    st.rotationDeg.x += static_cast<float>(dy * k);
                }
            } else if (m_modalTransformMode == ModelTransformMode::Scale) {
                const float k = m_modelScaleSpeed * 0.005f;
                const float s = 1.0f + static_cast<float>(-dy * k);
                st.scale = std::max(0.001f, st.scale * s);
            }

            it->second = st;
        }

        m_lastMouseX = xpos;
        m_lastMouseY = ypos;
        return;
    }

    if (ImGui::GetIO().WantCaptureMouse) return;

    if (m_mousePressed) {
        float xoffset = static_cast<float>(xpos - m_lastMouseX);
        float yoffset = static_cast<float>(ypos - m_lastMouseY);

        if (m_modelTransformActive && m_selectedModel) {
            auto it = m_modelTransforms.find(m_selectedModel);
            if (it != m_modelTransforms.end()) {
                ModelTransformState& st = it->second;

                const glm::mat4 invView = glm::inverse(m_camera.getView());
                const glm::vec3 right = glm::normalize(glm::vec3(invView[0]));
                const glm::vec3 up = glm::normalize(glm::vec3(invView[1]));

                if (m_modelTransformMode == ModelTransformMode::Translate) {
                    const float k = m_modelTranslateSpeed * 0.005f;
                    st.translation += right * (xoffset * k);
                    st.translation += up * (-yoffset * k);
                } else if (m_modelTransformMode == ModelTransformMode::Rotate) {
                    const float k = m_modelRotateSpeedDeg * 0.01f;
                    st.rotationDeg.y += xoffset * k;
                    st.rotationDeg.x += yoffset * k;
                } else if (m_modelTransformMode == ModelTransformMode::Scale) {
                    const float k = m_modelScaleSpeed * 0.005f;
                    const float s = 1.0f + (-yoffset * k);
                    st.scale = std::max(0.001f, st.scale * s);
                }
            }
        } else {
            const float lookMul = std::max(0.0f, m_cameraLookSpeedMul);
            // LMB orbit uses the "grab and pan" convention: cursor
            // drag right slides the world right, drag down slides
            // the world down (feels right for inspecting a model).
            // The base controller's native direction is already grab,
            // so we pass the raw offsets through without negation.
            m_cameraController.processMouseMovement(xoffset * lookMul, yoffset * lookMul);
            m_cameraController.update(m_camera);
        }
    }

    m_lastMouseX = xpos;
    m_lastMouseY = ypos;
}

void Application::beginModalTransform(ModelTransformMode mode) {
    if (!m_selectedModel) return;

    m_modelTransforms.try_emplace(m_selectedModel, ModelTransformState{});

    m_mousePressed = false;
    m_modelTransformActive = false;
    m_modelTransformMode = ModelTransformMode::None;
    m_rmbCameraActive = false;
    m_rmbDidDrag = false;

    m_modalTransformActive = true;
    m_modalTransformMode = mode;
    m_modalTransformAxis = -1;
    m_modalTransformModel = m_selectedModel;
    m_modalTransformStart = m_modelTransforms[m_selectedModel];
    m_window->getCursorPos(m_modalTransformStartMouseX, m_modalTransformStartMouseY);
}

void Application::confirmModalTransform() {
    m_modalTransformActive = false;
    m_modalTransformMode = ModelTransformMode::None;
    m_modalTransformAxis = -1;
    m_modalTransformModel = nullptr;
}

void Application::cancelModalTransform() {
    if (m_modalTransformModel) {
        m_modelTransforms[m_modalTransformModel] = m_modalTransformStart;
    }
    confirmModalTransform();
}

void Application::toggleModalAxis(int axis) {
    if (m_modalTransformAxis == axis) m_modalTransformAxis = -1;
    else m_modalTransformAxis = axis;
}

void Application::onScroll(double xoffset, double yoffset) {
    (void)xoffset;
    if (ImGui::GetIO().WantCaptureMouse) return;

    m_cameraController.processScroll(static_cast<float>(yoffset));
    m_cameraController.update(m_camera);
}

void Application::updateModelPhysics(float deltaTime) {
    if (!m_modelPhysicsSystemEnabled) return;
    // Model Physics is gated by the presence of at least one SDF. Bodies
    // keep their state but no integration / collision runs until the user
    // has generated the SDFs that back the collision queries.
    if (m_sdfEntries.empty()) return;
    if (!m_scene) return;

    const float dt = std::clamp(deltaTime, 0.0f, 1.0f / 30.0f);
    if (dt <= 0.0f) return;

    for (auto& it : m_modelPhysicsBodies) {
        Model* model = it.first;
        ModelPhysicsBody& body = it.second;

        if (!model) continue;
        if (!body.enabled) continue;

        if (m_modalTransformActive && m_modalTransformModel == model) {
            body.initialized = false;
            continue;
        }
        if (m_modelTransformActive && m_selectedModel == model) {
            body.initialized = false;
            continue;
        }

        m_modelTransforms.try_emplace(model, ModelTransformState{});
        ModelTransformState& st = m_modelTransforms[model];

        if (!body.initialized) {
            body.position = st.translation;

            const glm::vec3 rotRad0 = glm::radians(st.rotationDeg);
            body.orientation = glm::quat(rotRad0);

            const BoundingBox& bb = model->getBoundingBox();
            body.comLocal = bb.getCenter();
            body.localHalfExtents = 0.5f * glm::abs(bb.getExtent() * st.scale);

            body.initialized = true;
        }

        if (body.kinematic) {
            body.velocity = glm::vec3(0.0f);
            body.angularVelocity = glm::vec3(0.0f);

            body.position = st.translation;
            body.orientation = glm::quat(glm::radians(st.rotationDeg));

            glm::mat4 transform{1.0f};
            transform = glm::translate(transform, st.translation);
            transform *= glm::toMat4(body.orientation);
            transform = glm::scale(transform, glm::vec3(st.scale));
            model->setTransform(transform);
            continue;
        }

        // Physical constants. These used to live per-body and in
        // m_modelPhysicsUseGlobalBounds; they are now fixed defaults
        // since the UI exposes none of them.
        const glm::vec3 kGravity{0.0f, -9.81f, 0.0f};
        const float kLinearDamping = 5.0f;
        const float kAngularDamping = 5.0f;
        const float kRestitution = 0.35f;
        const float kFriction = 0.05f;

        glm::vec3 pos = body.position;
        glm::vec3 vel = body.velocity;
        glm::quat q = body.orientation;
        glm::vec3 omega = body.angularVelocity;

        vel += kGravity * dt;

        const float linearKeep = std::clamp(1.0f - kLinearDamping * dt, 0.0f, 1.0f);
        vel *= linearKeep;

        const float angularKeep = std::clamp(1.0f - kAngularDamping * dt, 0.0f, 1.0f);
        omega *= angularKeep;

        {
            const glm::quat dq = glm::quat(0.0f, omega.x, omega.y, omega.z) * q;
            q = glm::normalize(q + (0.5f * dt) * dq);
        }

        pos += vel * dt;

        {
            // Shared collision box. Auto-synced with the active Fluid
            // bounds by the Model Physics panel; otherwise user-defined.
            const glm::vec3 bmin = glm::min(m_modelPhysicsGlobalBoundsMin, m_modelPhysicsGlobalBoundsMax);
            const glm::vec3 bmax = glm::max(m_modelPhysicsGlobalBoundsMin, m_modelPhysicsGlobalBoundsMax);
            const float bounceStopSpeed = 0.5f;
            const float sleepLinearSpeed = 0.02f;
            const float sleepAngularSpeed = 0.05f;

            {
                const glm::mat4 RS = glm::scale(glm::toMat4(q), glm::vec3(st.scale));
                const auto& nodes = model->getNodes();
                const auto& meshes = model->getMeshes();

                bool supportedY = false;

                glm::vec3 minPt[3] = {glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f)};
                glm::vec3 maxPt[3] = {glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f)};
                glm::vec3 minVal{std::numeric_limits<float>::max()};
                glm::vec3 maxVal{std::numeric_limits<float>::lowest()};

                auto considerPoint = [&](const glm::vec3& p) {
                    for (int axis = 0; axis < 3; axis++) {
                        if (p[axis] < minVal[axis]) {
                            minVal[axis] = p[axis];
                            minPt[axis] = p;
                        }
                        if (p[axis] > maxVal[axis]) {
                            maxVal[axis] = p[axis];
                            maxPt[axis] = p;
                        }
                    }
                };

                std::function<void(int32_t, const glm::mat4&)> walk = [&](int32_t nodeIndex, const glm::mat4& parent) {
                    if (nodeIndex < 0 || nodeIndex >= static_cast<int32_t>(nodes.size())) return;
                    const Node& node = nodes[static_cast<size_t>(nodeIndex)];
                    const glm::mat4 nodeM = parent * node.localTransform;

                    if (node.meshIndex >= 0 && node.meshIndex < static_cast<int32_t>(meshes.size())) {
                        const Mesh* mesh = meshes[static_cast<size_t>(node.meshIndex)].get();
                        if (mesh) {
                            const glm::mat4 M = RS * nodeM;
                            const BoundingBox& bb = mesh->getBoundingBox();
                            const glm::vec3 c[8] = {
                                {bb.min.x, bb.min.y, bb.min.z},
                                {bb.max.x, bb.min.y, bb.min.z},
                                {bb.min.x, bb.max.y, bb.min.z},
                                {bb.max.x, bb.max.y, bb.min.z},
                                {bb.min.x, bb.min.y, bb.max.z},
                                {bb.max.x, bb.min.y, bb.max.z},
                                {bb.min.x, bb.max.y, bb.max.z},
                                {bb.max.x, bb.max.y, bb.max.z},
                            };
                            for (int i = 0; i < 8; i++) {
                                considerPoint(glm::vec3(M * glm::vec4(c[i], 1.0f)));
                            }
                        }
                    }

                    for (int childIndex : node.children) {
                        walk(childIndex, nodeM);
                    }
                };

                const auto& roots = model->getRootNodes();
                for (int32_t root : roots) {
                    walk(root, glm::mat4(1.0f));
                }

                if (!std::isfinite(minVal.x) || minVal.x == std::numeric_limits<float>::max()) {
                    const BoundingBox& bb = model->getBoundingBox();
                    const glm::vec3 c[8] = {
                        {bb.min.x, bb.min.y, bb.min.z},
                        {bb.max.x, bb.min.y, bb.min.z},
                        {bb.min.x, bb.max.y, bb.min.z},
                        {bb.max.x, bb.max.y, bb.min.z},
                        {bb.min.x, bb.min.y, bb.max.z},
                        {bb.max.x, bb.min.y, bb.max.z},
                        {bb.min.x, bb.max.y, bb.max.z},
                        {bb.max.x, bb.max.y, bb.max.z},
                    };
                    for (int i = 0; i < 8; i++) {
                        considerPoint(glm::vec3(RS * glm::vec4(c[i], 1.0f)));
                    }
                }

                const glm::vec3 he = glm::max(body.localHalfExtents, glm::vec3(1e-4f));
                body.mass = std::max(1e-4f, body.mass);
                const float invMass = 1.0f / body.mass;

                const float x = 2.0f * he.x;
                const float y = 2.0f * he.y;
                const float z = 2.0f * he.z;
                const glm::vec3 inertiaDiag = (body.mass / 12.0f) * glm::vec3(y * y + z * z, x * x + z * z, x * x + y * y);
                const glm::vec3 invInertiaDiag = glm::vec3(
                    (inertiaDiag.x > 1e-8f) ? (1.0f / inertiaDiag.x) : 0.0f,
                    (inertiaDiag.y > 1e-8f) ? (1.0f / inertiaDiag.y) : 0.0f,
                    (inertiaDiag.z > 1e-8f) ? (1.0f / inertiaDiag.z) : 0.0f);
                const glm::mat3 invInertiaLocal(
                    invInertiaDiag.x, 0.0f, 0.0f,
                    0.0f, invInertiaDiag.y, 0.0f,
                    0.0f, 0.0f, invInertiaDiag.z);

                const glm::mat3 R = glm::mat3(glm::toMat4(q));
                const glm::mat3 invInertiaWorld = R * invInertiaLocal * glm::transpose(R);

                const glm::vec3 comWorld = pos + glm::vec3(RS * glm::vec4(body.comLocal, 1.0f));

                auto applyContact = [&](const glm::vec3& contactWorld, const glm::vec3& normal, float penetration) {
                    if (penetration <= 0.0f) return;

                    const glm::vec3 r = contactWorld - comWorld;
                    const glm::vec3 vContact = vel + glm::cross(omega, r);
                    const float vn = glm::dot(vContact, normal);

                    if (vn < 0.0f) {
                        const glm::vec3 rn = glm::cross(r, normal);
                        float denom = invMass + glm::dot(rn, invInertiaWorld * rn);
                        if (denom < 1e-8f) denom = 1e-8f;

                        const float impactSpeed = -vn;
                        const float e = (impactSpeed < bounceStopSpeed) ? 0.0f : kRestitution;
                        const float j = -(1.0f + e) * vn / denom;
                        const glm::vec3 impulseN = j * normal;
                        vel += impulseN * invMass;
                        omega += invInertiaWorld * glm::cross(r, impulseN);

                        if (impactSpeed < bounceStopSpeed) {
                            const glm::vec3 v2 = vel + glm::cross(omega, r);
                            const float vn2 = glm::dot(v2, normal);
                            if (std::abs(vn2) < sleepLinearSpeed || (vn2 > 0.0f && vn2 < bounceStopSpeed)) {
                                const float j2 = -vn2 / denom;
                                const glm::vec3 impulse2 = j2 * normal;
                                vel += impulse2 * invMass;
                                omega += invInertiaWorld * glm::cross(r, impulse2);
                            }
                        }

                        const glm::vec3 vt = vContact - vn * normal;
                        const float vtLen = glm::length(vt);
                        if (vtLen > 1e-6f && kFriction > 0.0f) {
                            const glm::vec3 t = vt / vtLen;
                            const glm::vec3 rt = glm::cross(r, t);
                            float denomT = invMass + glm::dot(rt, invInertiaWorld * rt);
                            if (denomT < 1e-8f) denomT = 1e-8f;

                            float jt = -glm::dot(vContact, t) / denomT;
                            const float jtMax = kFriction * j;
                            jt = std::clamp(jt, -jtMax, jtMax);

                            const glm::vec3 impulseT = jt * t;
                            vel += impulseT * invMass;
                            omega += invInertiaWorld * glm::cross(r, impulseT);
                        }
                    }

                    pos += normal * penetration;
                };

                for (int axis = 0; axis < 3; axis++) {
                    glm::vec3 axisN(0.0f);
                    axisN[axis] = 1.0f;

                    const float penMin = bmin[axis] - (pos[axis] + minVal[axis]);
                    if (axis == 1 && penMin > 0.0f) {
                        supportedY = true;
                    }
                    applyContact(pos + minPt[axis], axisN, penMin);

                    const float penMax = (pos[axis] + maxVal[axis]) - bmax[axis];
                    applyContact(pos + maxPt[axis], -axisN, penMax);
                }

                if (supportedY) {
                    const float supportedVelYSleep = 0.1f;
                    const float supportedOmegaSleep = 0.2f;
                    if (std::abs(vel.y) < std::max(supportedVelYSleep, sleepLinearSpeed)) {
                        vel.y = 0.0f;
                    }
                    if (glm::length(omega) < supportedOmegaSleep) {
                        omega = glm::vec3(0.0f);
                    }
                }
            }

            if (glm::length(vel) < sleepLinearSpeed) {
                vel = glm::vec3(0.0f);
            }
            if (glm::length(omega) < sleepAngularSpeed) {
                omega = glm::vec3(0.0f);
            }
        }

        st.translation = pos;
        st.rotationDeg = glm::degrees(glm::eulerAngles(q));
        body.velocity = vel;
        body.position = pos;
        body.orientation = q;
        body.angularVelocity = omega;

        glm::mat4 transform{1.0f};
        transform = glm::translate(transform, st.translation);
        transform *= glm::toMat4(q);
        transform = glm::scale(transform, glm::vec3(st.scale));

        model->setTransform(transform);
    }

    if (m_modelPhysicsEnableModelCollisions) {
        std::unordered_map<Model*, SdfEntry*> sdfByModel;
        sdfByModel.reserve(m_sdfEntries.size());

        std::unordered_map<Model*, const TriangleColliderEntry*> triByModel;
        triByModel.reserve(m_triangleColliderEntries.size());

        auto rebuildSurfaceSamples = [&](SdfEntry& e) {
            e.surfaceSamples.clear();

            if (!e.model) {
                e.surfaceSamplesResolution = glm::ivec3(0);
                e.surfaceSamplesValueCount = 0;
                return;
            }

            if (!sdfVolumeValid(e.volume)) {
                e.surfaceSamplesResolution = glm::ivec3(0);
                e.surfaceSamplesValueCount = 0;
                return;
            }

            const glm::ivec3 res = e.volume.resolution;
            const size_t voxelCount = static_cast<size_t>(std::max(1, res.x)) *
                                      static_cast<size_t>(std::max(1, res.y)) *
                                      static_cast<size_t>(std::max(1, res.z));

            int step = 1;
            if (voxelCount > (256ull * 256ull * 256ull)) {
                step = 8;
            } else if (voxelCount > (128ull * 128ull * 128ull)) {
                step = 4;
            } else if (voxelCount > (64ull * 64ull * 64ull)) {
                step = 2;
            }

            const glm::vec3 cs = glm::max(e.volume.cellSize, glm::vec3(1e-6f));
            const float surfBand = 0.75f * std::min(cs.x, std::min(cs.y, cs.z));

            const size_t maxSamples = 20000;
            e.surfaceSamples.reserve(std::min(maxSamples, voxelCount / static_cast<size_t>(step * step * step)));

            auto signf = [](float v) { return (v > 0.0f) ? 1 : ((v < 0.0f) ? -1 : 0); };
            auto sampleD = [&](int x, int y, int z) {
                return e.volume.values[sdfFlattenIndex(x, y, z, res)];
            };

            for (int z = 0; z < res.z; z += step) {
                for (int y = 0; y < res.y; y += step) {
                    for (int x = 0; x < res.x; x += step) {
                        const float d = sampleD(x, y, z);

                        bool surface = (std::abs(d) <= surfBand);
                        if (!surface) {
                            const int s0 = signf(d);
                            if (s0 != 0) {
                                const int xn = std::min(x + step, res.x - 1);
                                const int yn = std::min(y + step, res.y - 1);
                                const int zn = std::min(z + step, res.z - 1);
                                const int sx = signf(sampleD(xn, y, z));
                                const int sy = signf(sampleD(x, yn, z));
                                const int sz = signf(sampleD(x, y, zn));
                                surface = (sx != 0 && sx != s0) || (sy != 0 && sy != s0) || (sz != 0 && sz != s0);
                            }
                        }

                        if (!surface) continue;

                        const glm::vec3 p = e.volume.gridBoundsMin + (glm::vec3(x + 0.5f, y + 0.5f, z + 0.5f) * cs);
                        e.surfaceSamples.push_back(p);
                        if (e.surfaceSamples.size() >= maxSamples) {
                            z = res.z;
                            y = res.y;
                            break;
                        }
                    }
                }
            }

            e.surfaceSamplesResolution = res;
            e.surfaceSamplesValueCount = e.volume.values.size();
        };

        for (SdfEntry& e : m_sdfEntries) {
            if (!e.model) continue;
            if (!sdfVolumeValid(e.volume)) continue;

            if (e.surfaceSamples.empty() || e.surfaceSamplesResolution != e.volume.resolution || e.surfaceSamplesValueCount != e.volume.values.size()) {
                rebuildSurfaceSamples(e);
            }
            sdfByModel[e.model] = &e;
        }

        for (const TriangleColliderEntry& e : m_triangleColliderEntries) {
            if (!e.model) continue;
            if (e.triangles.empty()) continue;
            triByModel[e.model] = &e;
        }

        struct Entry {
            Model* model = nullptr;
            ModelPhysicsBody* body = nullptr;
            ModelTransformState* st = nullptr;
            glm::vec3 pos{0.0f};
            glm::vec3 vel{0.0f};
            glm::quat q{1.0f, 0.0f, 0.0f, 0.0f};
            glm::vec3 omega{0.0f};
            float scale = 1.0f;
            glm::vec3 offsetMin{0.0f};
            glm::vec3 offsetMax{0.0f};
            glm::vec3 aabbMin{0.0f};
            glm::vec3 aabbMax{0.0f};
            glm::vec3 comWorld{0.0f};
            float invMass = 1.0f;
            glm::mat3 invInertiaWorld{0.0f};
        };

        auto computeOffsetRange = [&](Entry& e) {
            if (!e.model || !e.body || !e.st) return;

            // Collision shape is always the exact mesh (SDF-equivalent)
            // AABB of the oriented model; the sphere/box approximations
            // are no longer exposed or supported.
            glm::vec3 offsetMin{std::numeric_limits<float>::max()};
            glm::vec3 offsetMax{std::numeric_limits<float>::lowest()};

            const glm::mat4 RS = glm::scale(glm::toMat4(e.q), glm::vec3(e.scale));
            const auto& nodes = e.model->getNodes();
            const auto& meshes = e.model->getMeshes();
            const bool exactMesh = true;
            const size_t maxExactVertsPerMesh = 20000;
            const size_t maxExactVertsPerModel = 60000;
            size_t scanned = 0;

            auto considerPoint = [&](const glm::vec3& p) {
                offsetMin = glm::min(offsetMin, p);
                offsetMax = glm::max(offsetMax, p);
            };

            std::function<void(int32_t, const glm::mat4&)> walk = [&](int32_t nodeIndex, const glm::mat4& parent) {
                if (nodeIndex < 0 || nodeIndex >= static_cast<int32_t>(nodes.size())) return;
                const Node& node = nodes[static_cast<size_t>(nodeIndex)];
                const glm::mat4 nodeM = parent * node.localTransform;

                if (node.meshIndex >= 0 && node.meshIndex < static_cast<int32_t>(meshes.size())) {
                    const Mesh* mesh = meshes[static_cast<size_t>(node.meshIndex)].get();
                    if (mesh) {
                        const glm::mat4 M = RS * nodeM;
                        const auto& verts = mesh->getVertices();
                        const bool canScan = exactMesh &&
                                            !verts.empty() &&
                                            verts.size() <= maxExactVertsPerMesh &&
                                            (scanned + verts.size()) <= maxExactVertsPerModel;

                        if (canScan) {
                            for (const Vertex& vtx : verts) {
                                considerPoint(glm::vec3(M * glm::vec4(vtx.position, 1.0f)));
                            }
                            scanned += verts.size();
                        } else {
                            const BoundingBox& bb = mesh->getBoundingBox();
                            const glm::vec3 c[8] = {
                                {bb.min.x, bb.min.y, bb.min.z},
                                {bb.max.x, bb.min.y, bb.min.z},
                                {bb.min.x, bb.max.y, bb.min.z},
                                {bb.max.x, bb.max.y, bb.min.z},
                                {bb.min.x, bb.min.y, bb.max.z},
                                {bb.max.x, bb.min.y, bb.max.z},
                                {bb.min.x, bb.max.y, bb.max.z},
                                {bb.max.x, bb.max.y, bb.max.z},
                            };
                            for (int i = 0; i < 8; i++) {
                                considerPoint(glm::vec3(M * glm::vec4(c[i], 1.0f)));
                            }
                        }
                    }
                }

                for (int childIndex : node.children) {
                    walk(childIndex, nodeM);
                }
            };

            const auto& roots = e.model->getRootNodes();
            for (int32_t root : roots) {
                walk(root, glm::mat4(1.0f));
            }

            if (!std::isfinite(offsetMin.x) || offsetMin.x == std::numeric_limits<float>::max()) {
                const BoundingBox& bb = e.model->getBoundingBox();
                const glm::vec3 c[8] = {
                    {bb.min.x, bb.min.y, bb.min.z},
                    {bb.max.x, bb.min.y, bb.min.z},
                    {bb.min.x, bb.max.y, bb.min.z},
                    {bb.max.x, bb.max.y, bb.min.z},
                    {bb.min.x, bb.min.y, bb.max.z},
                    {bb.max.x, bb.min.y, bb.max.z},
                    {bb.min.x, bb.max.y, bb.max.z},
                    {bb.max.x, bb.max.y, bb.max.z},
                };
                for (int i = 0; i < 8; i++) {
                    considerPoint(glm::vec3(RS * glm::vec4(c[i], 1.0f)));
                }
            }

            e.offsetMin = offsetMin;
            e.offsetMax = offsetMax;
        };

        auto updateDerived = [&](Entry& e) {
            computeOffsetRange(e);
            e.aabbMin = e.pos + e.offsetMin;
            e.aabbMax = e.pos + e.offsetMax;

            if (e.body->kinematic) {
                e.vel = glm::vec3(0.0f);
                e.omega = glm::vec3(0.0f);
                e.invMass = 0.0f;
                e.invInertiaWorld = glm::mat3(0.0f);
            } else {
                e.body->mass = std::max(1e-4f, e.body->mass);
                e.invMass = 1.0f / e.body->mass;

                const glm::vec3 he = glm::max(e.body->localHalfExtents, glm::vec3(1e-4f));
                const float x = 2.0f * he.x;
                const float y = 2.0f * he.y;
                const float z = 2.0f * he.z;
                const glm::vec3 inertiaDiag = (e.body->mass / 12.0f) * glm::vec3(y * y + z * z, x * x + z * z, x * x + y * y);
                const glm::vec3 invInertiaDiag = glm::vec3(
                    (inertiaDiag.x > 1e-8f) ? (1.0f / inertiaDiag.x) : 0.0f,
                    (inertiaDiag.y > 1e-8f) ? (1.0f / inertiaDiag.y) : 0.0f,
                    (inertiaDiag.z > 1e-8f) ? (1.0f / inertiaDiag.z) : 0.0f);
                const glm::mat3 invInertiaLocal(
                    invInertiaDiag.x, 0.0f, 0.0f,
                    0.0f, invInertiaDiag.y, 0.0f,
                    0.0f, 0.0f, invInertiaDiag.z);

                const glm::mat3 R = glm::mat3(glm::toMat4(e.q));
                e.invInertiaWorld = R * invInertiaLocal * glm::transpose(R);
            }

            const glm::mat4 RS = glm::scale(glm::toMat4(e.q), glm::vec3(e.scale));
            e.comWorld = e.pos + glm::vec3(RS * glm::vec4(e.body->comLocal, 1.0f));
        };

        std::vector<Entry> entries;
        entries.reserve(m_modelPhysicsBodies.size());
        for (auto& kv : m_modelPhysicsBodies) {
            Model* model = kv.first;
            ModelPhysicsBody& body = kv.second;
            if (!model) continue;
            if (!body.enabled) continue;

            if (m_modalTransformActive && m_modalTransformModel == model) {
                continue;
            }
            if (m_modelTransformActive && m_selectedModel == model) {
                continue;
            }

            auto stIt = m_modelTransforms.find(model);
            if (stIt == m_modelTransforms.end()) continue;
            ModelTransformState& st = stIt->second;

            Entry e;
            e.model = model;
            e.body = &body;
            e.st = &st;
            e.scale = st.scale;
            e.pos = st.translation;
            e.vel = body.velocity;
            e.q = body.orientation;
            e.omega = body.angularVelocity;

            updateDerived(e);
            entries.push_back(e);
        }

        auto applyPairContact = [&](Entry& a, Entry& b, const glm::vec3& contactWorld, const glm::vec3& normal, float penetration) {
            if (penetration <= 0.0f) return;

            const float invMassA = a.invMass;
            const float invMassB = b.invMass;
            const float invMassSum = invMassA + invMassB;
            if (invMassSum > 0.0f) {
                const float slop = 1e-4f;
                const float correctedPen = std::max(0.0f, penetration - slop);
                const glm::vec3 corr = normal * correctedPen;
                a.pos += corr * (invMassA / invMassSum);
                b.pos -= corr * (invMassB / invMassSum);
            }

            updateDerived(a);
            updateDerived(b);

            const glm::vec3 rA = contactWorld - a.comWorld;
            const glm::vec3 rB = contactWorld - b.comWorld;

            const glm::vec3 vA = a.vel + glm::cross(a.omega, rA);
            const glm::vec3 vB = b.vel + glm::cross(b.omega, rB);
            const glm::vec3 vRel = vA - vB;
            const float vn = glm::dot(vRel, normal);
            if (vn >= 0.0f) return;

            const glm::vec3 rnA = glm::cross(rA, normal);
            const glm::vec3 rnB = glm::cross(rB, normal);
            float denom = invMassA + invMassB;
            denom += glm::dot(rnA, a.invInertiaWorld * rnA);
            denom += glm::dot(rnB, b.invInertiaWorld * rnB);
            if (denom < 1e-8f) denom = 1e-8f;

            // Restitution/friction are system-wide constants (same values
            // as the world-bounds collision path).
            const float kRestitution = 0.35f;
            const float kFriction = 0.05f;

            const float impactSpeed = -vn;
            const float e = (impactSpeed < 0.5f) ? 0.0f : kRestitution;
            const float j = -(1.0f + e) * vn / denom;
            const glm::vec3 impulseN = j * normal;

            a.vel += impulseN * invMassA;
            b.vel -= impulseN * invMassB;
            a.omega += a.invInertiaWorld * glm::cross(rA, impulseN);
            b.omega -= b.invInertiaWorld * glm::cross(rB, impulseN);

            const float mu = kFriction;
            if (mu > 0.0f) {
                const glm::vec3 vA2 = a.vel + glm::cross(a.omega, rA);
                const glm::vec3 vB2 = b.vel + glm::cross(b.omega, rB);
                const glm::vec3 vRel2 = vA2 - vB2;
                const float vn2 = glm::dot(vRel2, normal);
                const glm::vec3 vt = vRel2 - vn2 * normal;
                const float vtLen = glm::length(vt);
                if (vtLen > 1e-6f) {
                    const glm::vec3 t = vt / vtLen;
                    const glm::vec3 rtA = glm::cross(rA, t);
                    const glm::vec3 rtB = glm::cross(rB, t);
                    float denomT = invMassA + invMassB;
                    denomT += glm::dot(rtA, a.invInertiaWorld * rtA);
                    denomT += glm::dot(rtB, b.invInertiaWorld * rtB);
                    if (denomT < 1e-8f) denomT = 1e-8f;

                    float jt = -glm::dot(vRel2, t) / denomT;
                    const float jtMax = mu * j;
                    jt = std::clamp(jt, -jtMax, jtMax);

                    const glm::vec3 impulseT = jt * t;
                    a.vel += impulseT * invMassA;
                    b.vel -= impulseT * invMassB;
                    a.omega += a.invInertiaWorld * glm::cross(rA, impulseT);
                    b.omega -= b.invInertiaWorld * glm::cross(rB, impulseT);
                }
            }
        };

        for (int iter = 0; iter < 8; iter++) {
            for (auto& e : entries) {
                updateDerived(e);
            }

            auto makeTransform = [&](const Entry& e) {
                glm::mat4 M(1.0f);
                M = glm::translate(M, e.pos);
                M *= glm::toMat4(e.q);
                float s = e.scale;
                if (std::abs(s) < 1e-6f) {
                    s = (s < 0.0f) ? -1e-6f : 1e-6f;
                }
                M = glm::scale(M, glm::vec3(s));
                return M;
            };

            auto applySdfContactsOneWay = [&](Entry& a, const SdfEntry& aSdf, Entry& b, const SdfEntry& bSdf, const glm::vec3& overlapMinW, const glm::vec3& overlapMaxW) {
                if (aSdf.surfaceSamples.empty()) return 0u;
                if (!sdfVolumeValid(bSdf.volume)) return 0u;

                uint32_t contacts = 0u;
                const uint32_t maxContacts = 128u;
                const size_t stride = std::max<size_t>(1, aSdf.surfaceSamples.size() / 2048);

                glm::mat4 MA = makeTransform(a);
                glm::mat4 MB = makeTransform(b);
                glm::mat4 worldToB = glm::inverse(MB);
                glm::mat3 invTransB = glm::transpose(glm::inverse(glm::mat3(MB)));

                const glm::vec3 gmin = glm::min(bSdf.volume.gridBoundsMin, bSdf.volume.gridBoundsMax);
                const glm::vec3 gmax = glm::max(bSdf.volume.gridBoundsMin, bSdf.volume.gridBoundsMax);
                const glm::vec3 cs = glm::max(bSdf.volume.cellSize, glm::vec3(1e-6f));
                const float maxCell = std::max(cs.x, std::max(cs.y, cs.z));
                const float bScaleAbs = std::max(1e-6f, std::abs(b.scale));
                const float maxCellW = maxCell * bScaleAbs;
                const float maxPen = 20.0f * maxCellW;
                const float marginLocal = 1.5f * maxCell;
                const glm::vec3 overlapPad = glm::vec3(2.0f * maxCellW);
                const glm::vec3 overlapMin = overlapMinW - overlapPad;
                const glm::vec3 overlapMax = overlapMaxW + overlapPad;

                for (size_t i = 0; i < aSdf.surfaceSamples.size(); i += stride) {
                    const glm::vec3 pWorld = glm::vec3(MA * glm::vec4(aSdf.surfaceSamples[i], 1.0f));

                    if (pWorld.x < overlapMin.x || pWorld.y < overlapMin.y || pWorld.z < overlapMin.z ||
                        pWorld.x > overlapMax.x || pWorld.y > overlapMax.y || pWorld.z > overlapMax.z) {
                        continue;
                    }
                    const glm::vec3 pB = glm::vec3(worldToB * glm::vec4(pWorld, 1.0f));

                    if (pB.x < gmin.x || pB.y < gmin.y || pB.z < gmin.z || pB.x > gmax.x || pB.y > gmax.y || pB.z > gmax.z) {
                        continue;
                    }

                    const float d = sdfSampleTrilinearCpu(bSdf.volume, pB);
                    if (!(d < marginLocal)) continue;

                    glm::vec3 gradLocal = sdfSampleGradCpu(bSdf.volume, pB);
                    const float gl2 = glm::dot(gradLocal, gradLocal);
                    if (!(gl2 > 1e-10f)) continue;

                    {
                        const glm::vec3 gn = gradLocal * (1.0f / std::sqrt(gl2));
                        const float eps = 0.5f * maxCell;
                        const glm::vec3 pPlus = glm::clamp(pB + gn * eps, gmin, gmax);
                        const glm::vec3 pMinus = glm::clamp(pB - gn * eps, gmin, gmax);
                        const float dPlus = sdfSampleTrilinearCpu(bSdf.volume, pPlus);
                        const float dMinus = sdfSampleTrilinearCpu(bSdf.volume, pMinus);
                        if (dPlus < dMinus) {
                            gradLocal = -gradLocal;
                        }
                    }

                    glm::vec3 nWorld = invTransB * gradLocal;
                    const float nl2 = glm::dot(nWorld, nWorld);
                    if (!(nl2 > 1e-12f)) continue;
                    nWorld *= 1.0f / std::sqrt(nl2);

                    const float penetration = std::clamp((marginLocal - d) * bScaleAbs, 0.0f, maxPen);
                    applyPairContact(a, b, pWorld, nWorld, penetration);
                    contacts++;

                    if (contacts >= maxContacts) break;

                    MA = makeTransform(a);
                    MB = makeTransform(b);
                    worldToB = glm::inverse(MB);
                    invTransB = glm::transpose(glm::inverse(glm::mat3(MB)));
                }

                if (contacts == 0u) {
                    const glm::vec3 center = 0.5f * (overlapMinW + overlapMaxW);
                    const glm::vec3 he = 0.5f * (overlapMaxW - overlapMinW);
                    const glm::vec3 corners[9] = {
                        center,
                        center + glm::vec3(+he.x, +he.y, +he.z),
                        center + glm::vec3(+he.x, +he.y, -he.z),
                        center + glm::vec3(+he.x, -he.y, +he.z),
                        center + glm::vec3(+he.x, -he.y, -he.z),
                        center + glm::vec3(-he.x, +he.y, +he.z),
                        center + glm::vec3(-he.x, +he.y, -he.z),
                        center + glm::vec3(-he.x, -he.y, +he.z),
                        center + glm::vec3(-he.x, -he.y, -he.z),
                    };

                    for (const glm::vec3& pWorld : corners) {
                        const glm::vec3 pB = glm::vec3(worldToB * glm::vec4(pWorld, 1.0f));
                        if (pB.x < gmin.x || pB.y < gmin.y || pB.z < gmin.z || pB.x > gmax.x || pB.y > gmax.y || pB.z > gmax.z) {
                            continue;
                        }
                        const float d = sdfSampleTrilinearCpu(bSdf.volume, pB);
                        if (!(d < marginLocal)) continue;

                        glm::vec3 gradLocal = sdfSampleGradCpu(bSdf.volume, pB);
                        const float gl2 = glm::dot(gradLocal, gradLocal);
                        if (!(gl2 > 1e-10f)) continue;

                        {
                            const glm::vec3 gn = gradLocal * (1.0f / std::sqrt(gl2));
                            const float eps = 0.5f * maxCell;
                            const glm::vec3 pPlus = glm::clamp(pB + gn * eps, gmin, gmax);
                            const glm::vec3 pMinus = glm::clamp(pB - gn * eps, gmin, gmax);
                            const float dPlus = sdfSampleTrilinearCpu(bSdf.volume, pPlus);
                            const float dMinus = sdfSampleTrilinearCpu(bSdf.volume, pMinus);
                            if (dPlus < dMinus) {
                                gradLocal = -gradLocal;
                            }
                        }

                        glm::vec3 nWorld = invTransB * gradLocal;
                        const float nl2 = glm::dot(nWorld, nWorld);
                        if (!(nl2 > 1e-12f)) continue;
                        nWorld *= 1.0f / std::sqrt(nl2);

                        const float penetration = std::clamp((marginLocal - d) * bScaleAbs, 0.0f, maxPen);
                        applyPairContact(a, b, pWorld, nWorld, penetration);
                        contacts++;

                        if (contacts >= 16u) break;
                    }
                }
                return contacts;
            };

            auto applyTriangleVsSdfContactsOneWay = [&](Entry& triBody, const TriangleColliderEntry& triEntry, Entry& sdfBody, const SdfEntry& sdfEntry, const glm::vec3& overlapMinW, const glm::vec3& overlapMaxW) {
                if (triEntry.triangles.empty()) return 0u;
                if (!sdfVolumeValid(sdfEntry.volume)) return 0u;

                glm::mat4 MTri = makeTransform(triBody);
                glm::mat4 MSdf = makeTransform(sdfBody);
                glm::mat4 worldToSdf = glm::inverse(MSdf);
                glm::mat3 invTransSdf = glm::transpose(glm::inverse(glm::mat3(MSdf)));

                const glm::vec3 gmin = glm::min(sdfEntry.volume.gridBoundsMin, sdfEntry.volume.gridBoundsMax);
                const glm::vec3 gmax = glm::max(sdfEntry.volume.gridBoundsMin, sdfEntry.volume.gridBoundsMax);
                const glm::vec3 cs = glm::max(sdfEntry.volume.cellSize, glm::vec3(1e-6f));
                const float maxCell = std::max(cs.x, std::max(cs.y, cs.z));
                const float sdfScaleAbs = std::max(1e-6f, std::abs(sdfBody.scale));
                const float maxCellW = maxCell * sdfScaleAbs;
                const float maxPen = 20.0f * maxCellW;
                const float marginLocal = 1.5f * maxCell;
                const glm::vec3 overlapPad = glm::vec3(2.0f * maxCellW);
                const glm::vec3 overlapMin = overlapMinW - overlapPad;
                const glm::vec3 overlapMax = overlapMaxW + overlapPad;

                uint32_t contacts = 0u;
                const uint32_t maxContacts = 128u;
                const size_t stride = std::max<size_t>(1, triEntry.triangles.size() / 4096);

                auto sampleWorldPoint = [&](const glm::vec3& pWorld) {
                    if (contacts >= maxContacts) return;
                    if (pWorld.x < overlapMin.x || pWorld.y < overlapMin.y || pWorld.z < overlapMin.z ||
                        pWorld.x > overlapMax.x || pWorld.y > overlapMax.y || pWorld.z > overlapMax.z) {
                        return;
                    }

                    const glm::vec3 pSdf = glm::vec3(worldToSdf * glm::vec4(pWorld, 1.0f));
                    if (pSdf.x < gmin.x || pSdf.y < gmin.y || pSdf.z < gmin.z || pSdf.x > gmax.x || pSdf.y > gmax.y || pSdf.z > gmax.z) {
                        return;
                    }

                    const float d = sdfSampleTrilinearCpu(sdfEntry.volume, pSdf);
                    if (!(d < marginLocal)) return;

                    glm::vec3 gradLocal = sdfSampleGradCpu(sdfEntry.volume, pSdf);
                    const float gl2 = glm::dot(gradLocal, gradLocal);
                    if (!(gl2 > 1e-10f)) return;

                    glm::vec3 nWorld = invTransSdf * gradLocal;
                    const float nl2 = glm::dot(nWorld, nWorld);
                    if (!(nl2 > 1e-12f)) return;
                    nWorld *= 1.0f / std::sqrt(nl2);

                    const float penetration = std::clamp((marginLocal - d) * sdfScaleAbs, 0.0f, maxPen);
                    if (penetration <= 0.0f) return;

                    applyPairContact(triBody, sdfBody, pWorld, nWorld, penetration);
                    contacts++;

                    MTri = makeTransform(triBody);
                    MSdf = makeTransform(sdfBody);
                    worldToSdf = glm::inverse(MSdf);
                    invTransSdf = glm::transpose(glm::inverse(glm::mat3(MSdf)));
                };

                auto sampleLocalPoint = [&](const glm::vec3& pLocal) {
                    const glm::vec3 pWorld = glm::vec3(MTri * glm::vec4(pLocal, 1.0f));
                    sampleWorldPoint(pWorld);
                };

                for (size_t i = 0; i < triEntry.triangles.size(); i += stride) {
                    const VoxelTriangle& t = triEntry.triangles[i];
                    const glm::vec3 centroid = (t.a + t.b + t.c) / 3.0f;
                    const glm::vec3 ab = 0.5f * (t.a + t.b);
                    const glm::vec3 bc = 0.5f * (t.b + t.c);
                    const glm::vec3 ca = 0.5f * (t.c + t.a);

                    sampleLocalPoint(t.a);
                    sampleLocalPoint(t.b);
                    sampleLocalPoint(t.c);
                    sampleLocalPoint(centroid);
                    sampleLocalPoint(ab);
                    sampleLocalPoint(bc);
                    sampleLocalPoint(ca);

                    if (contacts >= maxContacts) break;
                }

                return contacts;
            };

            auto probeOverlapContacts = [&](Entry& a, const SdfEntry& aSdf, Entry& b, const SdfEntry& bSdf, const glm::vec3& overlapMinW, const glm::vec3& overlapMaxW) {
                if (!sdfVolumeValid(aSdf.volume) || !sdfVolumeValid(bSdf.volume)) return 0u;

                glm::mat4 MA = makeTransform(a);
                glm::mat4 MB = makeTransform(b);
                glm::mat4 worldToA = glm::inverse(MA);
                glm::mat4 worldToB = glm::inverse(MB);
                glm::mat3 invTransB = glm::transpose(glm::inverse(glm::mat3(MB)));

                const glm::vec3 gminA = glm::min(aSdf.volume.gridBoundsMin, aSdf.volume.gridBoundsMax);
                const glm::vec3 gmaxA = glm::max(aSdf.volume.gridBoundsMin, aSdf.volume.gridBoundsMax);
                const glm::vec3 gminB = glm::min(bSdf.volume.gridBoundsMin, bSdf.volume.gridBoundsMax);
                const glm::vec3 gmaxB = glm::max(bSdf.volume.gridBoundsMin, bSdf.volume.gridBoundsMax);

                const glm::vec3 csA = glm::max(aSdf.volume.cellSize, glm::vec3(1e-6f));
                const glm::vec3 csB = glm::max(bSdf.volume.cellSize, glm::vec3(1e-6f));
                const float maxCellA = std::max(csA.x, std::max(csA.y, csA.z));
                const float maxCellB = std::max(csB.x, std::max(csB.y, csB.z));
                const float marginALocal = 1.5f * maxCellA;
                const float marginBLocal = 1.5f * maxCellB;
                const float aScaleAbs = std::max(1e-6f, std::abs(a.scale));
                const float bScaleAbs = std::max(1e-6f, std::abs(b.scale));
                const float maxCellW = std::max(
                    std::max(csA.x, std::max(csA.y, csA.z)) * aScaleAbs,
                    std::max(csB.x, std::max(csB.y, csB.z)) * bScaleAbs
                );
                const float maxPen = 20.0f * maxCellW;

                const glm::vec3 center = 0.5f * (overlapMinW + overlapMaxW);
                const glm::vec3 he = 0.5f * (overlapMaxW - overlapMinW);
                const glm::vec3 heSafe = glm::max(he, glm::vec3(1e-5f));

                const float tvals[3] = {0.25f, 0.5f, 0.75f};
                uint32_t contacts = 0u;

                for (int iz = 0; iz < 3; iz++) {
                    for (int iy = 0; iy < 3; iy++) {
                        for (int ix = 0; ix < 3; ix++) {
                            const glm::vec3 pWorld = center + glm::vec3(
                                (tvals[ix] - 0.5f) * 2.0f * heSafe.x,
                                (tvals[iy] - 0.5f) * 2.0f * heSafe.y,
                                (tvals[iz] - 0.5f) * 2.0f * heSafe.z
                            );

                            const glm::vec3 pA = glm::vec3(worldToA * glm::vec4(pWorld, 1.0f));
                            const glm::vec3 pB = glm::vec3(worldToB * glm::vec4(pWorld, 1.0f));

                            if (pA.x < gminA.x || pA.y < gminA.y || pA.z < gminA.z || pA.x > gmaxA.x || pA.y > gmaxA.y || pA.z > gmaxA.z) {
                                continue;
                            }
                            if (pB.x < gminB.x || pB.y < gminB.y || pB.z < gminB.z || pB.x > gmaxB.x || pB.y > gmaxB.y || pB.z > gmaxB.z) {
                                continue;
                            }

                            const float dA = sdfSampleTrilinearCpu(aSdf.volume, pA);
                            const float dB = sdfSampleTrilinearCpu(bSdf.volume, pB);
                            if (!(dA < marginALocal && dB < marginBLocal)) continue;

                            glm::vec3 gradLocalB = sdfSampleGradCpu(bSdf.volume, pB);
                            const float gl2 = glm::dot(gradLocalB, gradLocalB);
                            if (!(gl2 > 1e-10f)) continue;

                            {
                                const glm::vec3 gn = gradLocalB * (1.0f / std::sqrt(gl2));
                                const float eps = 0.5f * maxCellB;
                                const glm::vec3 pPlus = glm::clamp(pB + gn * eps, gminB, gmaxB);
                                const glm::vec3 pMinus = glm::clamp(pB - gn * eps, gminB, gmaxB);
                                const float dPlus = sdfSampleTrilinearCpu(bSdf.volume, pPlus);
                                const float dMinus = sdfSampleTrilinearCpu(bSdf.volume, pMinus);
                                if (dPlus < dMinus) {
                                    gradLocalB = -gradLocalB;
                                }
                            }

                            glm::vec3 nWorld = invTransB * gradLocalB;
                            const float nl2 = glm::dot(nWorld, nWorld);
                            if (!(nl2 > 1e-12f)) continue;
                            nWorld *= 1.0f / std::sqrt(nl2);

                            const float penA = (marginALocal - dA) * aScaleAbs;
                            const float penB = (marginBLocal - dB) * bScaleAbs;
                            const float penetration = std::clamp(std::min(penA, penB), 0.0f, maxPen);
                            if (penetration <= 0.0f) continue;

                            applyPairContact(a, b, pWorld, nWorld, penetration);
                            contacts++;
                            if (contacts >= 8u) return contacts;

                            MA = makeTransform(a);
                            MB = makeTransform(b);
                            worldToA = glm::inverse(MA);
                            worldToB = glm::inverse(MB);
                            invTransB = glm::transpose(glm::inverse(glm::mat3(MB)));
                        }
                    }
                }

                return contacts;
            };

            for (size_t i = 0; i < entries.size(); i++) {
                for (size_t j = i + 1; j < entries.size(); j++) {
                    Entry& a = entries[i];
                    Entry& b = entries[j];

                    const glm::vec3 overlap = glm::min(a.aabbMax, b.aabbMax) - glm::max(a.aabbMin, b.aabbMin);
                    if (overlap.x <= 0.0f || overlap.y <= 0.0f || overlap.z <= 0.0f) continue;

                    const glm::vec3 overlapMin = glm::max(a.aabbMin, b.aabbMin);
                    const glm::vec3 overlapMax = glm::min(a.aabbMax, b.aabbMax);

                    uint32_t sdfContacts = 0u;
                    SdfEntry* aSdf = nullptr;
                    SdfEntry* bSdf = nullptr;
                    const TriangleColliderEntry* aTri = nullptr;
                    const TriangleColliderEntry* bTri = nullptr;
                    {
                        const auto ita = sdfByModel.find(a.model);
                        if (ita != sdfByModel.end()) aSdf = ita->second;
                        const auto itb = sdfByModel.find(b.model);
                        if (itb != sdfByModel.end()) bSdf = itb->second;

                        const auto itat = triByModel.find(a.model);
                        if (itat != triByModel.end()) aTri = itat->second;
                        const auto itbt = triByModel.find(b.model);
                        if (itbt != triByModel.end()) bTri = itbt->second;
                    }
                    if (aSdf && bSdf) {
                        sdfContacts += applySdfContactsOneWay(a, *aSdf, b, *bSdf, overlapMin, overlapMax);
                        sdfContacts += applySdfContactsOneWay(b, *bSdf, a, *aSdf, overlapMin, overlapMax);

                        if (sdfContacts == 0u) {
                            sdfContacts += probeOverlapContacts(a, *aSdf, b, *bSdf, overlapMin, overlapMax);
                        }
                    } else if (aTri && bSdf) {
                        sdfContacts += applyTriangleVsSdfContactsOneWay(a, *aTri, b, *bSdf, overlapMin, overlapMax);
                    } else if (bTri && aSdf) {
                        sdfContacts += applyTriangleVsSdfContactsOneWay(b, *bTri, a, *aSdf, overlapMin, overlapMax);
                    }

                    {
                        const glm::vec3 overlap2 = glm::min(a.aabbMax, b.aabbMax) - glm::max(a.aabbMin, b.aabbMin);
                        if (overlap2.x > 0.0f && overlap2.y > 0.0f && overlap2.z > 0.0f) {
                            int axis = 0;
                            float penetration = overlap2.x;
                            if (overlap2.y < penetration) {
                                axis = 1;
                                penetration = overlap2.y;
                            }
                            if (overlap2.z < penetration) {
                                axis = 2;
                                penetration = overlap2.z;
                            }

                            glm::vec3 normal(0.0f);
                            const float centerA = 0.5f * (a.aabbMin[axis] + a.aabbMax[axis]);
                            const float centerB = 0.5f * (b.aabbMin[axis] + b.aabbMax[axis]);
                            normal[axis] = (centerA < centerB) ? -1.0f : 1.0f;

                            const glm::vec3 overlapMin2 = glm::max(a.aabbMin, b.aabbMin);
                            const glm::vec3 overlapMax2 = glm::min(a.aabbMax, b.aabbMax);
                            const glm::vec3 contact = 0.5f * (overlapMin2 + overlapMax2);

                            applyPairContact(a, b, contact, normal, penetration);
                        }
                    }

                    if (sdfContacts == 0u) {
                        int axis = 0;
                        float penetration = overlap.x;
                        if (overlap.y < penetration) {
                            axis = 1;
                            penetration = overlap.y;
                        }
                        if (overlap.z < penetration) {
                            axis = 2;
                            penetration = overlap.z;
                        }

                        glm::vec3 normal(0.0f);
                        const float centerA = 0.5f * (a.aabbMin[axis] + a.aabbMax[axis]);
                        const float centerB = 0.5f * (b.aabbMin[axis] + b.aabbMax[axis]);
                        normal[axis] = (centerA < centerB) ? -1.0f : 1.0f;

                        const glm::vec3 contact = 0.5f * (overlapMin + overlapMax);

                        applyPairContact(a, b, contact, normal, penetration);
                    }
                }
            }
        }

        for (Entry& e : entries) {
            if (!e.model || !e.body || !e.st) continue;
            e.st->translation = e.pos;
            e.body->velocity = e.vel;

            {
                e.body->position = e.pos;
                e.body->orientation = e.q;
                e.body->angularVelocity = e.omega;
                e.st->rotationDeg = glm::degrees(glm::eulerAngles(e.q));
            }

            glm::mat4 transform{1.0f};
            transform = glm::translate(transform, e.st->translation);
            transform *= glm::toMat4(e.q);
            transform = glm::scale(transform, glm::vec3(e.st->scale));
            e.model->setTransform(transform);
        }
    }
}

void Application::updateSelectedModelTransform(float deltaTime) {
    (void)deltaTime;
    if (!m_selectedModel) return;

    auto it = m_modelTransforms.find(m_selectedModel);
    if (it == m_modelTransforms.end()) return;

    const ModelTransformState& state = it->second;

    glm::mat4 transform{1.0f};
    transform = glm::translate(transform, state.translation);

    const glm::vec3 rotRad = glm::radians(state.rotationDeg);
    glm::quat q = glm::quat(rotRad);
    {
        auto bit = m_modelPhysicsBodies.find(m_selectedModel);
        if (bit != m_modelPhysicsBodies.end()) {
            const ModelPhysicsBody& body = bit->second;
            const bool manualTransformActive =
                (m_modalTransformActive && m_modalTransformModel == m_selectedModel) ||
                (m_modelTransformActive && m_selectedModel);
            if (body.enabled && !manualTransformActive) {
                q = body.orientation;
            }
        }
    }
    transform *= glm::toMat4(q);

    transform = glm::scale(transform, glm::vec3(state.scale));

    m_selectedModel->setTransform(transform);
}

} // namespace vkgltf
