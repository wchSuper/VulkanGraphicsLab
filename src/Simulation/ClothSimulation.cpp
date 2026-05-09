#include "Simulation/ClothSimulation.h"
#include "Core/Pipeline.h"
#include "Renderer/Model.h"

#include <algorithm>
#include <cmath>

namespace vkgltf {

namespace {

struct ClothGpuBuffers {
    std::unique_ptr<Buffer> positions;
    std::unique_ptr<Buffer> velocities;
};

struct ClothPointGpu {
    glm::vec4 pos;
    glm::vec4 vel;
    glm::vec4 deltaPos;
};

struct ClothSimUBO {
    float deltaT = 0.0f;
    float particleMass = 1.0f;
    float damping = 0.01f;
    float springStiffness = 0.0f;

    float restDistH = 0.1f;
    float restDistV = 0.1f;
    float restDistShear = 0.1414f;
    float pad1 = 0.0f;

    alignas(16) glm::vec4 gravity{0.0f, -9.81f, 0.0f, 0.0f};
    alignas(8) glm::ivec2 particleCount{1, 1};
    alignas(8) glm::ivec2 pad2{0, 0};

    alignas(16) glm::vec4 boundsMin{-5.0f, -5.0f, -5.0f, 1.0f};
    alignas(16) glm::vec4 boundsMax{5.0f, 5.0f, 5.0f, 0.0f};

    alignas(16) glm::vec4 sphereCenterRadius{0.0f, 0.0f, 0.0f, 0.0f};
    alignas(16) glm::vec4 sphereParams{0.0f, 0.0f, 0.0f, 0.0f};
    alignas(16) glm::vec4 miscParams{0.0f, 0.0f, 0.0f, 0.0f};
};

class PBDClothSolver final : public IClothSolver {
public:
    const char* name() const override { return "PBD"; }

    void init(VulkanContext& context) override {
        if (m_initialized) return;

        m_context = &context;

        VkDescriptorPoolSize poolSizes[2]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSizes[0].descriptorCount = 2;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[1].descriptorCount = 10;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = 2;
        VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

        VkDescriptorSetLayoutBinding bindings[6]{};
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

        bindings[4].binding = 4;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = 5;
        layoutInfo.pBindings = bindings;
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

        m_uniformBuffer = Buffer::createUniformBuffer(context, sizeof(ClothSimUBO));
        m_uniformBuffer->map();

        m_pipelinePbd1 = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_pbd1.comp.spv", m_pipelineLayout);
        m_pipelinePbd2 = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_pbd2.comp.spv", m_pipelineLayout);
        m_pipelinePbd3 = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_pbd3.comp.spv", m_pipelineLayout);
        m_pipelineNormals = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_normals.comp.spv", m_pipelineLayout);

        m_initialized = true;
    }

    ~PBDClothSolver() override {
        if (!m_context) return;
        m_context->waitIdle();

        m_pipelinePbd3.reset();
        m_pipelinePbd2.reset();
        m_pipelinePbd1.reset();
        m_pipelineNormals.reset();
        m_particleBuffers = {};
        m_uniformBuffer.reset();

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

    void step(float dt) override {
        m_time += dt;
    }

    void record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float dt) override {
        if (!m_initialized || !m_context) {
            return;
        }

        Model* clothModel = nullptr;
        for (Model* m : models) {
            if (!m) continue;
            if (m->getName() == "Cloth") {
                clothModel = m;
            }
        }
        if (!clothModel) {
            if (!m_warnedNoClothModel) {
                std::cerr << "Cloth solver: no model named \"Cloth\" found (add a Cloth primitive to run simulation)" << std::endl;
                m_warnedNoClothModel = true;
            }
            return;
        }
        m_warnedNoClothModel = false;

        const auto& meshes = clothModel->getMeshes();
        if (meshes.empty() || !meshes[0]) return;

        Mesh* mesh = meshes[0].get();
        Buffer* vertexBuffer = mesh->getVertexBuffer();
        if (!vertexBuffer) return;

        const auto& verts = mesh->getVertices();
        if (verts.empty()) return;

        const bool reinitParticles = (m_boundVertexBuffer != vertexBuffer);

        const uint32_t particleCount = static_cast<uint32_t>(verts.size());
        if (reinitParticles || !m_particleBuffers[0] || !m_particleBuffers[1] || m_particleCount != particleCount) {
            std::vector<ClothPointGpu> points;
            points.resize(verts.size());
            for (size_t i = 0; i < verts.size(); i++) {
                points[i].pos = glm::vec4(verts[i].position, 1.0f);
                points[i].vel = glm::vec4(0.0f);
                points[i].deltaPos = glm::vec4(0.0f);
            }

            const VkDeviceSize bytes = sizeof(ClothPointGpu) * points.size();
            m_particleBuffers[0] = Buffer::createStorageBuffer(*m_context, bytes, points.data());
            m_particleBuffers[1] = Buffer::createStorageBuffer(*m_context, bytes, points.data());
            m_particleCount = particleCount;

            m_descriptorDirty = true;
        }

        bool pinDirty = false;
        const VkDeviceSize pinBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(particleCount);
        if (!m_pinBuffer || m_pinBufferCount != particleCount) {
            m_pinBuffer = std::make_unique<Buffer>(*m_context, pinBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            m_pinBuffer->map();
            m_pinBufferCount = particleCount;
            pinDirty = true;
            m_descriptorDirty = true;
        }

        if (m_boundVertexBuffer != vertexBuffer) {
            m_boundVertexBuffer = vertexBuffer;
            m_descriptorDirty = true;
        }

        int cols = 1;
        {
            const float z0 = verts[0].position.z;
            cols = 1;
            for (size_t i = 1; i < verts.size(); i++) {
                if (std::abs(verts[i].position.z - z0) > 1e-6f) {
                    break;
                }
                cols++;
            }
        }
        int rows = (cols > 0) ? static_cast<int>(verts.size()) / cols : 1;
        if (cols * rows != static_cast<int>(verts.size())) {
            cols = static_cast<int>(verts.size());
            rows = 1;
        }

        if (m_lastPinsVersion != m_params.pinsVersion || m_lastEnablePins != m_params.enablePins ||
            m_lastPinCols != m_params.pinCols || m_lastPinRows != m_params.pinRows) {
            pinDirty = true;
        }

        if (pinDirty) {
            std::vector<uint32_t> pinsGpu;
            pinsGpu.resize(particleCount, 0u);
            if (m_params.enablePins) {
                const bool canCopy = (m_params.pins.size() == particleCount);
                if (canCopy) {
                    for (size_t i = 0; i < pinsGpu.size(); i++) {
                        pinsGpu[i] = m_params.pins[i] ? 1u : 0u;
                    }
                } else if (rows > 0 && cols > 0 && m_params.pinRows > 0 && m_params.pinCols > 0) {
                    const int selectedRow = std::clamp(m_params.pinRows - 1, 0, rows - 1);
                    const int selectedCol = std::clamp(m_params.pinCols - 1, 0, cols - 1);
                    const size_t idx = static_cast<size_t>(selectedRow) * static_cast<size_t>(cols) + static_cast<size_t>(selectedCol);
                    if (idx < pinsGpu.size()) {
                        pinsGpu[idx] = 1u;
                    }
                }
            }

            m_pinBuffer->copyTo(pinsGpu.data(), pinBytes);
            m_lastPinsVersion = m_params.pinsVersion;
            m_lastEnablePins = m_params.enablePins;
            m_lastPinCols = m_params.pinCols;
            m_lastPinRows = m_params.pinRows;
        }

        const BoundingBox& bb = mesh->getBoundingBox();
        const float dx = (cols > 1) ? ((bb.max.x - bb.min.x) / static_cast<float>(cols - 1)) : 0.0f;
        const float dz = (rows > 1) ? ((bb.max.z - bb.min.z) / static_cast<float>(rows - 1)) : 0.0f;

        ClothSimUBO ubo{};
        ubo.deltaT = dt;
        ubo.particleMass = std::max(1e-6f, m_params.particleMass);
        ubo.damping = m_params.damping;
        ubo.springStiffness = std::max(0.0f, m_params.springStiffness);
        ubo.restDistH = dx;
        ubo.restDistV = dz;
        ubo.restDistShear = std::sqrt(dx * dx + dz * dz);
        ubo.gravity = glm::vec4(m_params.gravity, 0.0f);
        ubo.particleCount = glm::ivec2(cols, rows);

        const glm::vec3 boundsMin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 boundsMax = glm::max(m_params.boundsMin, m_params.boundsMax);
        ubo.boundsMin = glm::vec4(boundsMin, m_params.enableBounds ? 1.0f : 0.0f);
        ubo.boundsMax = glm::vec4(boundsMax, 0.0f);

        glm::vec3 sphereCenterWorld = m_params.sphereCenter;
        float sphereRadiusWorld = std::max(0.0f, m_params.sphereRadius);
        if (m_params.enableSphere && m_params.sphereUseScene) {
            Model* sphereModel = nullptr;
            for (Model* m : models) {
                if (!m) continue;
                if (m->getName() == "Sphere") {
                    sphereModel = m;
                }
            }
            if (sphereModel) {
                const BoundingBox& sbbLocal = sphereModel->getBoundingBox();
                const glm::mat4 transform = sphereModel->getTransform();
                const glm::vec3 corners[8] = {
                    {sbbLocal.min.x, sbbLocal.min.y, sbbLocal.min.z},
                    {sbbLocal.max.x, sbbLocal.min.y, sbbLocal.min.z},
                    {sbbLocal.min.x, sbbLocal.max.y, sbbLocal.min.z},
                    {sbbLocal.max.x, sbbLocal.max.y, sbbLocal.min.z},
                    {sbbLocal.min.x, sbbLocal.min.y, sbbLocal.max.z},
                    {sbbLocal.max.x, sbbLocal.min.y, sbbLocal.max.z},
                    {sbbLocal.min.x, sbbLocal.max.y, sbbLocal.max.z},
                    {sbbLocal.max.x, sbbLocal.max.y, sbbLocal.max.z},
                };

                BoundingBox sbbWorld;
                for (const glm::vec3& c : corners) {
                    const glm::vec4 p = transform * glm::vec4(c, 1.0f);
                    sbbWorld.extend(glm::vec3(p));
                }

                sphereCenterWorld = sbbWorld.getCenter();
                const glm::vec3 ext = sbbWorld.getExtent();
                sphereRadiusWorld = 0.5f * std::max(std::max(ext.x, ext.y), ext.z);
            }
        }

        glm::vec3 sphereCenter = sphereCenterWorld;
        float sphereRadius = sphereRadiusWorld;
        {
            const glm::mat4 worldToCloth = glm::inverse(clothModel->getTransform());
            const glm::vec4 c = worldToCloth * glm::vec4(sphereCenterWorld, 1.0f);
            sphereCenter = glm::vec3(c);

            const float s0 = glm::length(glm::vec3(worldToCloth[0]));
            const float s1 = glm::length(glm::vec3(worldToCloth[1]));
            const float s2 = glm::length(glm::vec3(worldToCloth[2]));
            const float s = std::max(std::max(s0, s1), s2);
            if (std::isfinite(s) && s > 0.0f) {
                sphereRadius *= s;
            }
        }

        ubo.sphereCenterRadius = glm::vec4(sphereCenter, sphereRadius);
        ubo.sphereParams = glm::vec4(m_params.sphereFriction, m_params.sphereRestitution, m_params.enableSphere ? 1.0f : 0.0f, 0.0f);
        ubo.miscParams = glm::vec4(m_params.enablePins ? 1.0f : 0.0f, m_params.implicitOmega, m_params.boundsFriction, 0.0f);

        m_uniformBuffer->copyTo(&ubo, sizeof(ubo));

        const int readIdx = 0;

        if (m_descriptorDirty) {
            if (m_descriptorEverBound) {
                m_context->waitIdle();
            }

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffer->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(ClothSimUBO);

            VkDescriptorBufferInfo vbInfo{};
            vbInfo.buffer = vertexBuffer->getBuffer();
            vbInfo.offset = 0;
            vbInfo.range = vertexBuffer->getSize();

            VkDescriptorBufferInfo pinInfo{};
            pinInfo.buffer = m_pinBuffer->getBuffer();
            pinInfo.offset = 0;
            pinInfo.range = m_pinBuffer->getSize();

            for (int setIdx = 0; setIdx < 2; setIdx++) {
                const int inIdx = setIdx;
                const int outIdx = 1 - setIdx;

                VkDescriptorBufferInfo inInfo{};
                inInfo.buffer = m_particleBuffers[inIdx]->getBuffer();
                inInfo.offset = 0;
                inInfo.range = m_particleBuffers[inIdx]->getSize();

                VkDescriptorBufferInfo outInfo{};
                outInfo.buffer = m_particleBuffers[outIdx]->getBuffer();
                outInfo.offset = 0;
                outInfo.range = m_particleBuffers[outIdx]->getSize();

                VkWriteDescriptorSet writes[5]{};
                writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[0].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[0].dstBinding = 0;
                writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                writes[0].descriptorCount = 1;
                writes[0].pBufferInfo = &uboInfo;

                writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[1].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[1].dstBinding = 1;
                writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[1].descriptorCount = 1;
                writes[1].pBufferInfo = &inInfo;

                writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[2].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[2].dstBinding = 2;
                writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[2].descriptorCount = 1;
                writes[2].pBufferInfo = &outInfo;

                writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[3].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[3].dstBinding = 3;
                writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[3].descriptorCount = 1;
                writes[3].pBufferInfo = &vbInfo;

                writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[4].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[4].dstBinding = 4;
                writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[4].descriptorCount = 1;
                writes[4].pBufferInfo = &pinInfo;

                vkUpdateDescriptorSets(m_context->getDevice(), 5, writes, 0, nullptr);
            }

            m_descriptorDirty = false;
        }

        const uint32_t groupX = (static_cast<uint32_t>(cols) + 9u) / 10u;
        const uint32_t groupY = (static_cast<uint32_t>(rows) + 9u) / 10u;

        VkMemoryBarrier computeBarrier{};
        computeBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        computeBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        computeBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(readIdx)];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
        m_descriptorEverBound = true;

        m_pipelinePbd1->bind(commandBuffer);
        vkCmdDispatch(commandBuffer, groupX, groupY, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);

        const int iterations = std::max(1, m_params.solverIterations);
        for (int i = 0; i < iterations; i++) {
            m_pipelinePbd2->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, groupX, groupY, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);

            m_pipelinePbd3->bind(commandBuffer);
            vkCmdDispatch(commandBuffer, groupX, groupY, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);
        }

        {
            VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(readIdx)];
            m_pipelineNormals->bind(commandBuffer);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
            vkCmdDispatch(commandBuffer, groupX, groupY, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);
        }

        VkBufferMemoryBarrier vbBarrier{};
        vbBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        vbBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vbBarrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        vbBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vbBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vbBarrier.buffer = vertexBuffer->getBuffer();
        vbBarrier.offset = 0;
        vbBarrier.size = vertexBuffer->getSize();

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 1, &vbBarrier, 0, nullptr);
    }

    void setParams(const ClothParams& params) override {
        m_params = params;
    }

    const ClothParams& getParams() const override {
        return m_params;
    }

private:
    bool m_initialized = false;
    float m_time = 0.0f;
    ClothParams m_params{};

    VulkanContext* m_context = nullptr;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool m_descriptorDirty = true;
    bool m_descriptorEverBound = false;
    Buffer* m_boundVertexBuffer = nullptr;

    std::unique_ptr<Buffer> m_uniformBuffer;
    std::array<std::unique_ptr<Buffer>, 2> m_particleBuffers;
    std::unique_ptr<Buffer> m_pinBuffer;
    uint32_t m_particleCount = 0;
    uint32_t m_pinBufferCount = 0;

    uint32_t m_lastPinsVersion = 0;
    bool m_lastEnablePins = true;
    int m_lastPinCols = 0;
    int m_lastPinRows = 0;

    std::unique_ptr<ComputePipeline> m_pipelinePbd1;
    std::unique_ptr<ComputePipeline> m_pipelinePbd2;

    std::unique_ptr<ComputePipeline> m_pipelinePbd3;

    std::unique_ptr<ComputePipeline> m_pipelineNormals;

bool m_warnedNoClothModel = false;
};

class SpringClothSolver final : public IClothSolver {
public:
const char* name() const override { return "Spring"; }

void init(VulkanContext& context) override {
    if (m_initialized) return;

    m_context = &context;

    VkDescriptorPoolSize poolSizes[2]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = 2;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[1].descriptorCount = 8;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = 2;
    VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

    VkDescriptorSetLayoutBinding bindings[5]{};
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

    bindings[4].binding = 4;
    bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[4].descriptorCount = 1;
    bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 5;
    layoutInfo.pBindings = bindings;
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

    m_uniformBuffer = Buffer::createUniformBuffer(context, sizeof(ClothSimUBO));
    m_uniformBuffer->map();

    m_pipelineSpring = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_spring.comp.spv", m_pipelineLayout);
    m_pipelineNormals = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_normals.comp.spv", m_pipelineLayout);

    m_initialized = true;
}

~SpringClothSolver() override {
    if (!m_context) return;
    m_context->waitIdle();

    m_pipelineSpring.reset();
    m_pipelineNormals.reset();
    m_particleBuffers = {};
    m_uniformBuffer.reset();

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
}

void step(float dt) override {
    m_time += dt;
}

void record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float dt) override {
    if (!m_initialized || !m_context) {
        return;
    }

    Model* clothModel = nullptr;
    for (Model* m : models) {
        if (!m) continue;
        if (m->getName() == "Cloth") {
            clothModel = m;
        }
    }
    if (!clothModel) {
        if (!m_warnedNoClothModel) {
            std::cerr << "Cloth solver: no model named \"Cloth\" found (add a Cloth primitive to run simulation)" << std::endl;
            m_warnedNoClothModel = true;
        }
        return;
    }
    m_warnedNoClothModel = false;

    const auto& meshes = clothModel->getMeshes();
    if (meshes.empty() || !meshes[0]) return;

    Mesh* mesh = meshes[0].get();
    Buffer* vertexBuffer = mesh->getVertexBuffer();
    if (!vertexBuffer) return;

    const auto& verts = mesh->getVertices();
    if (verts.empty()) return;

    const bool reinitParticles = (m_boundVertexBuffer != vertexBuffer);

    const uint32_t particleCount = static_cast<uint32_t>(verts.size());
    if (reinitParticles || !m_particleBuffers[0] || !m_particleBuffers[1] || m_particleCount != particleCount) {
        std::vector<ClothPointGpu> points;
        points.resize(verts.size());
        for (size_t i = 0; i < verts.size(); i++) {
            points[i].pos = glm::vec4(verts[i].position, 1.0f);
            points[i].vel = glm::vec4(0.0f);
            points[i].deltaPos = glm::vec4(0.0f);
        }

        const VkDeviceSize bytes = sizeof(ClothPointGpu) * points.size();
        m_particleBuffers[0] = Buffer::createStorageBuffer(*m_context, bytes, points.data());
        m_particleBuffers[1] = Buffer::createStorageBuffer(*m_context, bytes, points.data());

        m_particleCount = particleCount;
        m_readIdx = 0;

        m_descriptorDirty = true;
    }

    bool pinDirty = false;
    const VkDeviceSize pinBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(particleCount);
    if (!m_pinBuffer || m_pinBufferCount != particleCount) {
        m_pinBuffer = std::make_unique<Buffer>(*m_context, pinBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        m_pinBuffer->map();
        m_pinBufferCount = particleCount;
        pinDirty = true;
        m_descriptorDirty = true;
    }

    if (m_boundVertexBuffer != vertexBuffer) {
        m_boundVertexBuffer = vertexBuffer;
        m_descriptorDirty = true;
    }

    int cols = 1;
    {
        const float z0 = verts[0].position.z;
        cols = 1;
        for (size_t i = 1; i < verts.size(); i++) {
            if (std::abs(verts[i].position.z - z0) > 1e-6f) {
                break;
            }
            cols++;
        }
    }
    int rows = (cols > 0) ? static_cast<int>(verts.size()) / cols : 1;
    if (cols * rows != static_cast<int>(verts.size())) {
        cols = static_cast<int>(verts.size());
        rows = 1;
    }

    if (m_lastPinsVersion != m_params.pinsVersion || m_lastEnablePins != m_params.enablePins ||
        m_lastPinCols != m_params.pinCols || m_lastPinRows != m_params.pinRows) {
        pinDirty = true;
    }

    if (pinDirty) {
        std::vector<uint32_t> pinsGpu;
        pinsGpu.resize(particleCount, 0u);
        if (m_params.enablePins) {
            const bool canCopy = (m_params.pins.size() == particleCount);
            if (canCopy) {
                for (size_t i = 0; i < pinsGpu.size(); i++) {
                    pinsGpu[i] = m_params.pins[i] ? 1u : 0u;
                }
            } else if (rows > 0 && cols > 0 && m_params.pinRows > 0 && m_params.pinCols > 0) {
                const int selectedRow = std::clamp(m_params.pinRows - 1, 0, rows - 1);
                const int selectedCol = std::clamp(m_params.pinCols - 1, 0, cols - 1);
                const size_t idx = static_cast<size_t>(selectedRow) * static_cast<size_t>(cols) + static_cast<size_t>(selectedCol);
                if (idx < pinsGpu.size()) {
                    pinsGpu[idx] = 1u;
                }
            }
        }

        m_pinBuffer->copyTo(pinsGpu.data(), pinBytes);
        m_lastPinsVersion = m_params.pinsVersion;
        m_lastEnablePins = m_params.enablePins;
        m_lastPinCols = m_params.pinCols;
        m_lastPinRows = m_params.pinRows;
    }

    const BoundingBox& bb = mesh->getBoundingBox();
    const float dx = (cols > 1) ? ((bb.max.x - bb.min.x) / static_cast<float>(cols - 1)) : 0.0f;
    const float dz = (rows > 1) ? ((bb.max.z - bb.min.z) / static_cast<float>(rows - 1)) : 0.0f;

    const int iterations = std::max(1, m_params.solverIterations);
    const float stepDt = (iterations > 0) ? (dt / static_cast<float>(iterations)) : dt;

    ClothSimUBO ubo{};
    ubo.deltaT = stepDt;
    ubo.particleMass = std::max(1e-6f, m_params.particleMass);
    ubo.damping = m_params.damping;
    ubo.springStiffness = std::max(0.0f, m_params.springStiffness);
    ubo.restDistH = dx;
    ubo.restDistV = dz;
    ubo.restDistShear = std::sqrt(dx * dx + dz * dz);
    ubo.gravity = glm::vec4(m_params.gravity, 0.0f);
    ubo.particleCount = glm::ivec2(cols, rows);

    const glm::vec3 boundsMin = glm::min(m_params.boundsMin, m_params.boundsMax);
    const glm::vec3 boundsMax = glm::max(m_params.boundsMin, m_params.boundsMax);
    ubo.boundsMin = glm::vec4(boundsMin, m_params.enableBounds ? 1.0f : 0.0f);
    ubo.boundsMax = glm::vec4(boundsMax, 0.0f);

    glm::vec3 sphereCenterWorld = m_params.sphereCenter;
    float sphereRadiusWorld = std::max(0.0f, m_params.sphereRadius);
    if (m_params.enableSphere && m_params.sphereUseScene) {
        Model* sphereModel = nullptr;
        for (Model* m : models) {
            if (!m) continue;
            if (m->getName() == "Sphere") {
                sphereModel = m;
            }
        }
        if (sphereModel) {
            const BoundingBox& sbbLocal = sphereModel->getBoundingBox();
            const glm::mat4 transform = sphereModel->getTransform();
            const glm::vec3 corners[8] = {
                {sbbLocal.min.x, sbbLocal.min.y, sbbLocal.min.z},
                {sbbLocal.max.x, sbbLocal.min.y, sbbLocal.min.z},
                {sbbLocal.min.x, sbbLocal.max.y, sbbLocal.min.z},
                {sbbLocal.max.x, sbbLocal.max.y, sbbLocal.min.z},
                {sbbLocal.min.x, sbbLocal.min.y, sbbLocal.max.z},
                {sbbLocal.max.x, sbbLocal.min.y, sbbLocal.max.z},
                {sbbLocal.min.x, sbbLocal.max.y, sbbLocal.max.z},
                {sbbLocal.max.x, sbbLocal.max.y, sbbLocal.max.z},
            };

            BoundingBox sbbWorld;
            for (const glm::vec3& c : corners) {
                const glm::vec4 p = transform * glm::vec4(c, 1.0f);
                sbbWorld.extend(glm::vec3(p));
            }

            sphereCenterWorld = sbbWorld.getCenter();
            const glm::vec3 ext = sbbWorld.getExtent();
            sphereRadiusWorld = 0.5f * std::max(std::max(ext.x, ext.y), ext.z);
        }
    }

    glm::vec3 sphereCenter = sphereCenterWorld;
    float sphereRadius = sphereRadiusWorld;
    {
        const glm::mat4 worldToCloth = glm::inverse(clothModel->getTransform());
        const glm::vec4 c = worldToCloth * glm::vec4(sphereCenterWorld, 1.0f);
        sphereCenter = glm::vec3(c);

        const float s0 = glm::length(glm::vec3(worldToCloth[0]));
        const float s1 = glm::length(glm::vec3(worldToCloth[1]));
        const float s2 = glm::length(glm::vec3(worldToCloth[2]));
        const float s = std::max(std::max(s0, s1), s2);
        if (std::isfinite(s) && s > 0.0f) {
            sphereRadius *= s;
        }
    }

    ubo.sphereCenterRadius = glm::vec4(sphereCenter, sphereRadius);
    ubo.sphereParams = glm::vec4(m_params.sphereFriction, m_params.sphereRestitution, m_params.enableSphere ? 1.0f : 0.0f, 0.0f);
    ubo.miscParams = glm::vec4(m_params.enablePins ? 1.0f : 0.0f, m_params.implicitOmega, m_params.boundsFriction, 0.0f);

    m_uniformBuffer->copyTo(&ubo, sizeof(ubo));

    if (m_descriptorDirty) {
        if (m_descriptorEverBound) {
            m_context->waitIdle();
        }

        VkDescriptorBufferInfo uboInfo{};
        uboInfo.buffer = m_uniformBuffer->getBuffer();
        uboInfo.offset = 0;
        uboInfo.range = sizeof(ClothSimUBO);

        VkDescriptorBufferInfo vbInfo{};
        vbInfo.buffer = vertexBuffer->getBuffer();
        vbInfo.offset = 0;
        vbInfo.range = vertexBuffer->getSize();

        VkDescriptorBufferInfo pinInfo{};
        pinInfo.buffer = m_pinBuffer->getBuffer();
        pinInfo.offset = 0;
        pinInfo.range = m_pinBuffer->getSize();

        for (int setIdx = 0; setIdx < 2; setIdx++) {
            const int inIdx = setIdx;
            const int outIdx = 1 - setIdx;

            VkDescriptorBufferInfo inInfo{};
            inInfo.buffer = m_particleBuffers[inIdx]->getBuffer();
            inInfo.offset = 0;
            inInfo.range = m_particleBuffers[inIdx]->getSize();

            VkDescriptorBufferInfo outInfo{};
            outInfo.buffer = m_particleBuffers[outIdx]->getBuffer();
            outInfo.offset = 0;
            outInfo.range = m_particleBuffers[outIdx]->getSize();

            VkWriteDescriptorSet writes[5]{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
            writes[0].dstBinding = 0;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[0].descriptorCount = 1;
            writes[0].pBufferInfo = &uboInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
            writes[1].dstBinding = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[1].descriptorCount = 1;
            writes[1].pBufferInfo = &inInfo;

            writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[2].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
            writes[2].dstBinding = 2;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[2].descriptorCount = 1;
            writes[2].pBufferInfo = &outInfo;

            writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
            writes[3].dstBinding = 3;
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[3].descriptorCount = 1;
            writes[3].pBufferInfo = &vbInfo;

            writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[4].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
            writes[4].dstBinding = 4;
            writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[4].descriptorCount = 1;
            writes[4].pBufferInfo = &pinInfo;

            vkUpdateDescriptorSets(m_context->getDevice(), 5, writes, 0, nullptr);
        }

        m_descriptorDirty = false;
    }

    const uint32_t groupX = (static_cast<uint32_t>(cols) + 9u) / 10u;
    const uint32_t groupY = (static_cast<uint32_t>(rows) + 9u) / 10u;

    VkMemoryBarrier computeBarrier{};
    computeBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    computeBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    computeBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

    m_pipelineSpring->bind(commandBuffer);
    for (int i = 0; i < iterations; i++) {
        VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
        m_descriptorEverBound = true;

        vkCmdDispatch(commandBuffer, groupX, groupY, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);
        m_readIdx = 1 - m_readIdx;
    }

    {
        VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
        m_pipelineNormals->bind(commandBuffer);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
        m_descriptorEverBound = true;
        vkCmdDispatch(commandBuffer, groupX, groupY, 1);
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);
    }

    VkBufferMemoryBarrier vbBarrier{};
    vbBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    vbBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    vbBarrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
    vbBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    vbBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    vbBarrier.buffer = vertexBuffer->getBuffer();
    vbBarrier.offset = 0;
    vbBarrier.size = vertexBuffer->getSize();

    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 1, &vbBarrier, 0, nullptr);
}

void setParams(const ClothParams& params) override {
    m_params = params;
}

const ClothParams& getParams() const override {
    return m_params;
}

private:
bool m_initialized = false;
float m_time = 0.0f;
ClothParams m_params{};

VulkanContext* m_context = nullptr;
VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
std::array<VkDescriptorSet, 2> m_descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};
bool m_descriptorDirty = true;
bool m_descriptorEverBound = false;
Buffer* m_boundVertexBuffer = nullptr;

std::unique_ptr<Buffer> m_uniformBuffer;
std::array<std::unique_ptr<Buffer>, 2> m_particleBuffers;
uint32_t m_particleCount = 0;
std::unique_ptr<Buffer> m_pinBuffer;
uint32_t m_pinBufferCount = 0;

uint32_t m_lastPinsVersion = 0;
bool m_lastEnablePins = true;
int m_lastPinCols = 0;
int m_lastPinRows = 0;
int m_readIdx = 0;

std::unique_ptr<ComputePipeline> m_pipelineSpring;

std::unique_ptr<ComputePipeline> m_pipelineNormals;

bool m_warnedNoClothModel = false;
};

class XPBDClothSolver final : public IClothSolver {
public:
    const char* name() const override { return "XPBD"; }

    void init(VulkanContext& context) override {
        if (m_initialized) return;

        m_gpu.positions = std::make_unique<Buffer>(
            context,
            sizeof(glm::vec4) * 1,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        );

        m_initialized = true;
    }

    void reset() override {
        m_time = 0.0f;
    }

    void step(float dt) override {
        m_time += dt;
    }

    void setParams(const ClothParams& params) override {
        m_params = params;
    }

    const ClothParams& getParams() const override {
        return m_params;
    }

    void record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float dt) override {
        // No-op
    }

private:
    bool m_initialized = false;
    float m_time = 0.0f;
    ClothParams m_params{};
    ClothGpuBuffers m_gpu{};
};

class ImplicitClothSolver final : public IClothSolver {
public:
    const char* name() const override { return "Implicit"; }

    void init(VulkanContext& context) override {
        if (m_initialized) return;

        m_context = &context;

        VkDescriptorPoolSize poolSizes[2]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSizes[0].descriptorCount = 2;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[1].descriptorCount = 10;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = 2;
        VK_CHECK(vkCreateDescriptorPool(context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));

        VkDescriptorSetLayoutBinding bindings[6]{};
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

        bindings[4].binding = 4;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[5].binding = 5;
        bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[5].descriptorCount = 1;
        bindings[5].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = 6;
        layoutInfo.pBindings = bindings;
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

        m_uniformBuffer = Buffer::createUniformBuffer(context, sizeof(ClothSimUBO));
        m_uniformBuffer->map();

        m_pipelineRhs = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_implicit_rhs.comp.spv", m_pipelineLayout);
        m_pipelineJacobi = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_implicit_jacobi.comp.spv", m_pipelineLayout);
        m_pipelineIntegrate = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_implicit_integrate.comp.spv", m_pipelineLayout);
        m_pipelineNormals = std::make_unique<ComputePipeline>(context, "shaders/cloth/computecloth_normals.comp.spv", m_pipelineLayout);

        m_initialized = true;
    }

    ~ImplicitClothSolver() override {
        if (!m_context) return;
        m_context->waitIdle();

        m_pipelineIntegrate.reset();
        m_pipelineJacobi.reset();
        m_pipelineRhs.reset();
        m_pipelineNormals.reset();
        m_particleBuffers = {};
        m_rhsBuffer.reset();
        m_uniformBuffer.reset();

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
    }

    void step(float dt) override {
        m_time += dt;
    }

    void setParams(const ClothParams& params) override {
        m_params = params;
    }

    const ClothParams& getParams() const override {
        return m_params;
    }

    void record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float dt) override {
        // No-op
        if (!m_initialized || !m_context) {
            return;
        }

        Model* clothModel = nullptr;
        for (Model* m : models) {
            if (!m) continue;
            if (m->getName() == "Cloth") {
                clothModel = m;
            }
        }
        if (!clothModel) {
            if (!m_warnedNoClothModel) {
                std::cerr << "Cloth solver: no model named \"Cloth\" found (add a Cloth primitive to run simulation)" << std::endl;
                m_warnedNoClothModel = true;
            }
            return;
        }
        m_warnedNoClothModel = false;

        const auto& meshes = clothModel->getMeshes();
        if (meshes.empty() || !meshes[0]) return;

        Mesh* mesh = meshes[0].get();
        Buffer* vertexBuffer = mesh->getVertexBuffer();
        if (!vertexBuffer) return;

        const auto& verts = mesh->getVertices();
        if (verts.empty()) return;

        const bool reinitParticles = (m_boundVertexBuffer != vertexBuffer);

        const uint32_t particleCount = static_cast<uint32_t>(verts.size());
        if (reinitParticles || !m_particleBuffers[0] || !m_particleBuffers[1] || m_particleCount != particleCount) {
            std::vector<ClothPointGpu> points;
            points.resize(verts.size());
            for (size_t i = 0; i < verts.size(); i++) {
                points[i].pos = glm::vec4(verts[i].position, 1.0f);
                points[i].vel = glm::vec4(0.0f);
                points[i].deltaPos = glm::vec4(0.0f);
            }

            const VkDeviceSize bytes = sizeof(ClothPointGpu) * points.size();
            m_particleBuffers[0] = Buffer::createStorageBuffer(*m_context, bytes, points.data());
            m_particleBuffers[1] = Buffer::createStorageBuffer(*m_context, bytes, points.data());

            const VkDeviceSize rhsBytes = sizeof(glm::vec4) * static_cast<VkDeviceSize>(points.size());
            m_rhsBuffer = Buffer::createStorageBuffer(*m_context, rhsBytes);

            m_particleCount = particleCount;
            m_readIdx = 0;

            m_descriptorDirty = true;
        }

        bool pinDirty = false;
        const VkDeviceSize pinBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(particleCount);
        if (!m_pinBuffer || m_pinBufferCount != particleCount) {
            m_pinBuffer = std::make_unique<Buffer>(*m_context, pinBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            m_pinBuffer->map();
            m_pinBufferCount = particleCount;
            pinDirty = true;
            m_descriptorDirty = true;
        }

        if (m_boundVertexBuffer != vertexBuffer) {
            m_boundVertexBuffer = vertexBuffer;
            m_descriptorDirty = true;
        }

        int cols = 1;
        {
            const float z0 = verts[0].position.z;
            cols = 1;
            for (size_t i = 1; i < verts.size(); i++) {
                if (std::abs(verts[i].position.z - z0) > 1e-6f) {
                    break;
                }
                cols++;
            }
        }
        int rows = (cols > 0) ? static_cast<int>(verts.size()) / cols : 1;
        if (cols * rows != static_cast<int>(verts.size())) {
            cols = static_cast<int>(verts.size());
            rows = 1;
        }

        if (m_lastPinsVersion != m_params.pinsVersion || m_lastEnablePins != m_params.enablePins ||
            m_lastPinCols != m_params.pinCols || m_lastPinRows != m_params.pinRows) {
            pinDirty = true;
        }

        if (pinDirty) {
            std::vector<uint32_t> pinsGpu;
            pinsGpu.resize(particleCount, 0u);
            if (m_params.enablePins) {
                const bool canCopy = (m_params.pinCols == cols && m_params.pinRows == rows && m_params.pins.size() == particleCount);
                if (canCopy) {
                    for (size_t i = 0; i < pinsGpu.size(); i++) {
                        pinsGpu[i] = m_params.pins[i] ? 1u : 0u;
                    }
                } else {
                    for (int x = 0; x < cols && static_cast<uint32_t>(x) < particleCount; x++) {
                        pinsGpu[static_cast<size_t>(x)] = 1u;
                    }
                }
            }

            m_pinBuffer->copyTo(pinsGpu.data(), pinBytes);
            m_lastPinsVersion = m_params.pinsVersion;
            m_lastEnablePins = m_params.enablePins;
            m_lastPinCols = m_params.pinCols;
            m_lastPinRows = m_params.pinRows;
        }

        const BoundingBox& bb = mesh->getBoundingBox();
        const float dx = (cols > 1) ? ((bb.max.x - bb.min.x) / static_cast<float>(cols - 1)) : 0.0f;
        const float dz = (rows > 1) ? ((bb.max.z - bb.min.z) / static_cast<float>(rows - 1)) : 0.0f;

        const int jacobiIterations = std::max(1, m_params.solverIterations);

        ClothSimUBO ubo{};
        ubo.deltaT = dt;
        ubo.particleMass = std::max(1e-6f, m_params.particleMass);
        ubo.damping = m_params.damping;
        ubo.springStiffness = std::max(0.0f, m_params.springStiffness);
        ubo.restDistH = dx;
        ubo.restDistV = dz;
        ubo.restDistShear = std::sqrt(dx * dx + dz * dz);
        ubo.gravity = glm::vec4(m_params.gravity, 0.0f);
        ubo.particleCount = glm::ivec2(cols, rows);

        const glm::vec3 boundsMin = glm::min(m_params.boundsMin, m_params.boundsMax);
        const glm::vec3 boundsMax = glm::max(m_params.boundsMin, m_params.boundsMax);
        ubo.boundsMin = glm::vec4(boundsMin, m_params.enableBounds ? 1.0f : 0.0f);
        ubo.boundsMax = glm::vec4(boundsMax, 0.0f);

        glm::vec3 sphereCenterWorld = m_params.sphereCenter;
        float sphereRadiusWorld = std::max(0.0f, m_params.sphereRadius);
        if (m_params.enableSphere && m_params.sphereUseScene) {
            Model* sphereModel = nullptr;
            for (Model* m : models) {
                if (!m) continue;
                if (m->getName() == "Sphere") {
                    sphereModel = m;
                }
            }
            if (sphereModel) {
                const BoundingBox& sbbLocal = sphereModel->getBoundingBox();
                const glm::mat4 transform = sphereModel->getTransform();
                const glm::vec3 corners[8] = {
                    {sbbLocal.min.x, sbbLocal.min.y, sbbLocal.min.z},
                    {sbbLocal.max.x, sbbLocal.min.y, sbbLocal.min.z},
                    {sbbLocal.min.x, sbbLocal.max.y, sbbLocal.min.z},
                    {sbbLocal.max.x, sbbLocal.max.y, sbbLocal.min.z},
                    {sbbLocal.min.x, sbbLocal.min.y, sbbLocal.max.z},
                    {sbbLocal.max.x, sbbLocal.min.y, sbbLocal.max.z},
                    {sbbLocal.min.x, sbbLocal.max.y, sbbLocal.max.z},
                    {sbbLocal.max.x, sbbLocal.max.y, sbbLocal.max.z},
                };

                BoundingBox sbbWorld;
                for (const glm::vec3& c : corners) {
                    const glm::vec4 p = transform * glm::vec4(c, 1.0f);
                    sbbWorld.extend(glm::vec3(p));
                }

                sphereCenterWorld = sbbWorld.getCenter();
                const glm::vec3 ext = sbbWorld.getExtent();
                sphereRadiusWorld = 0.5f * std::max(std::max(ext.x, ext.y), ext.z);
            }
        }

        glm::vec3 sphereCenter = sphereCenterWorld;
        float sphereRadius = sphereRadiusWorld;
        {
            const glm::mat4 worldToCloth = glm::inverse(clothModel->getTransform());
            const glm::vec4 c = worldToCloth * glm::vec4(sphereCenterWorld, 1.0f);
            sphereCenter = glm::vec3(c);

            const float s0 = glm::length(glm::vec3(worldToCloth[0]));
            const float s1 = glm::length(glm::vec3(worldToCloth[1]));
            const float s2 = glm::length(glm::vec3(worldToCloth[2]));
            const float s = std::max(std::max(s0, s1), s2);
            if (std::isfinite(s) && s > 0.0f) {
                sphereRadius *= s;
            }
        }

        ubo.sphereCenterRadius = glm::vec4(sphereCenter, sphereRadius);
        ubo.sphereParams = glm::vec4(m_params.sphereFriction, m_params.sphereRestitution, m_params.enableSphere ? 1.0f : 0.0f, 0.0f);
        ubo.miscParams = glm::vec4(m_params.enablePins ? 1.0f : 0.0f, m_params.implicitOmega, m_params.boundsFriction, 0.0f);

        m_uniformBuffer->copyTo(&ubo, sizeof(ubo));

        if (m_descriptorDirty) {
            if (m_descriptorEverBound) {
                m_context->waitIdle();
            }

            VkDescriptorBufferInfo uboInfo{};
            uboInfo.buffer = m_uniformBuffer->getBuffer();
            uboInfo.offset = 0;
            uboInfo.range = sizeof(ClothSimUBO);

            VkDescriptorBufferInfo vbInfo{};
            vbInfo.buffer = vertexBuffer->getBuffer();
            vbInfo.offset = 0;
            vbInfo.range = vertexBuffer->getSize();

            VkDescriptorBufferInfo pinInfo{};
            pinInfo.buffer = m_pinBuffer->getBuffer();
            pinInfo.offset = 0;
            pinInfo.range = m_pinBuffer->getSize();

            for (int setIdx = 0; setIdx < 2; setIdx++) {
                const int inIdx = setIdx;
                const int outIdx = 1 - setIdx;

                VkDescriptorBufferInfo inInfo{};
                inInfo.buffer = m_particleBuffers[inIdx]->getBuffer();
                inInfo.offset = 0;
                inInfo.range = m_particleBuffers[inIdx]->getSize();

                VkDescriptorBufferInfo outInfo{};
                outInfo.buffer = m_particleBuffers[outIdx]->getBuffer();
                outInfo.offset = 0;
                outInfo.range = m_particleBuffers[outIdx]->getSize();

                VkWriteDescriptorSet writes[6]{};
                writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[0].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[0].dstBinding = 0;
                writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                writes[0].descriptorCount = 1;
                writes[0].pBufferInfo = &uboInfo;

                writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[1].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[1].dstBinding = 1;
                writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[1].descriptorCount = 1;
                writes[1].pBufferInfo = &inInfo;

                writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[2].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[2].dstBinding = 2;
                writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[2].descriptorCount = 1;
                writes[2].pBufferInfo = &outInfo;

                writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[3].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[3].dstBinding = 3;
                writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[3].descriptorCount = 1;
                writes[3].pBufferInfo = &vbInfo;

                writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[4].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[4].dstBinding = 4;
                writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[4].descriptorCount = 1;
                writes[4].pBufferInfo = &pinInfo;

                VkDescriptorBufferInfo rhsInfo{};
                rhsInfo.buffer = m_rhsBuffer->getBuffer();
                rhsInfo.offset = 0;
                rhsInfo.range = m_rhsBuffer->getSize();

                writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[5].dstSet = m_descriptorSets[static_cast<size_t>(setIdx)];
                writes[5].dstBinding = 5;
                writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[5].descriptorCount = 1;
                writes[5].pBufferInfo = &rhsInfo;

                vkUpdateDescriptorSets(m_context->getDevice(), 6, writes, 0, nullptr);
            }

            m_descriptorDirty = false;
        }

        const uint32_t groupX = (static_cast<uint32_t>(cols) + 9u) / 10u;
        const uint32_t groupY = (static_cast<uint32_t>(rows) + 9u) / 10u;

        VkMemoryBarrier computeBarrier{};
        computeBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        computeBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        computeBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        {
            VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
            m_pipelineRhs->bind(commandBuffer);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
            m_descriptorEverBound = true;

            vkCmdDispatch(commandBuffer, groupX, groupY, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);
        }

        m_pipelineJacobi->bind(commandBuffer);
        for (int i = 0; i < jacobiIterations; i++) {
            VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
            m_descriptorEverBound = true;

            vkCmdDispatch(commandBuffer, groupX, groupY, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);
            m_readIdx = 1 - m_readIdx;
        }

        {
            VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
            m_pipelineIntegrate->bind(commandBuffer);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
            m_descriptorEverBound = true;

            vkCmdDispatch(commandBuffer, groupX, groupY, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);
            m_readIdx = 1 - m_readIdx;
        }

        {
            VkDescriptorSet set = m_descriptorSets[static_cast<size_t>(m_readIdx)];
            m_pipelineNormals->bind(commandBuffer);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
            m_descriptorEverBound = true;
            vkCmdDispatch(commandBuffer, groupX, groupY, 1);
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &computeBarrier, 0, nullptr, 0, nullptr);
        }

        VkBufferMemoryBarrier vbBarrier{};
        vbBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        vbBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vbBarrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        vbBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vbBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vbBarrier.buffer = vertexBuffer->getBuffer();
        vbBarrier.offset = 0;
        vbBarrier.size = vertexBuffer->getSize();

        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 1, &vbBarrier, 0, nullptr);
    }

private:
    bool m_initialized = false;
    float m_time = 0.0f;
    ClothParams m_params{};
    ClothGpuBuffers m_gpu{};

    VulkanContext* m_context = nullptr;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descriptorSets{VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool m_descriptorDirty = true;
    bool m_descriptorEverBound = false;
    Buffer* m_boundVertexBuffer = nullptr;

    std::unique_ptr<Buffer> m_uniformBuffer;
    std::array<std::unique_ptr<Buffer>, 2> m_particleBuffers;
    uint32_t m_particleCount = 0;
    std::unique_ptr<Buffer> m_rhsBuffer;
    std::unique_ptr<Buffer> m_pinBuffer;
    uint32_t m_pinBufferCount = 0;

    uint32_t m_lastPinsVersion = 0;
    bool m_lastEnablePins = true;
    int m_lastPinCols = 0;
    int m_lastPinRows = 0;
    int m_readIdx = 0;

    std::unique_ptr<ComputePipeline> m_pipelineRhs;
    std::unique_ptr<ComputePipeline> m_pipelineJacobi;
    std::unique_ptr<ComputePipeline> m_pipelineIntegrate;

    std::unique_ptr<ComputePipeline> m_pipelineNormals;

    bool m_warnedNoClothModel = false;
};

std::unique_ptr<IClothSolver> createClothSolver(ClothSolverType type) {
    switch (type) {
        case ClothSolverType::PBD:
            return std::make_unique<PBDClothSolver>();
        case ClothSolverType::XPBD:
            return std::make_unique<XPBDClothSolver>();
        case ClothSolverType::Implicit:
            return std::make_unique<ImplicitClothSolver>();
        case ClothSolverType::Spring:
            return std::make_unique<SpringClothSolver>();
        default:
            return std::make_unique<PBDClothSolver>();
    }
}

} // namespace

ClothSimulation::ClothSimulation(VulkanContext& context)
    : m_context(context) {}

ClothSimulation::~ClothSimulation() = default;

void ClothSimulation::ensureSolver() {
    if (m_solver && m_activeSolverType == m_solverType) {
        return;
    }

    m_context.waitIdle();

    auto oldSolver = std::move(m_solver);
    const ClothSolverType oldType = m_activeSolverType;

    try {
        std::unique_ptr<IClothSolver> newSolver = createClothSolver(m_solverType);
        newSolver->init(m_context);
        newSolver->setParams(m_params);

        m_solver = std::move(newSolver);
        m_activeSolverType = m_solverType;
    } catch (const std::exception& e) {
        std::cerr << "Cloth solver switch failed: " << e.what() << std::endl;
        m_solver = std::move(oldSolver);
        m_solverType = oldType;
        m_activeSolverType = oldType;
    }
}

void ClothSimulation::setSolver(ClothSolverType type) {
    if (m_solverType == type) {
        return;
    }

    m_solverType = type;
}

void ClothSimulation::setParams(const ClothParams& params) {
    m_params = params;
    if (m_solver) {
        m_solver->setParams(m_params);
    }
}

const ClothParams& ClothSimulation::getParams() const {
    return m_params;
}

const char* ClothSimulation::getActiveSolverName() const {
    if (!m_solver) return "<none>";
    return m_solver->name();
}

void ClothSimulation::update(float dt, int substeps) {
    ensureSolver();
    const float stepDt = (substeps > 0) ? (dt / static_cast<float>(substeps)) : dt;
    for (int i = 0; i < substeps; i++) {
        m_solver->step(stepDt);
    }
}

void ClothSimulation::record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float dt, int substeps) {
    ensureSolver();
    const float stepDt = (substeps > 0) ? (dt / static_cast<float>(substeps)) : dt;
    for (int i = 0; i < substeps; i++) {
        m_solver->record(commandBuffer, models, stepDt);
    }
}

} // namespace vkgltf
