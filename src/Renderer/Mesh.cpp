#include "Renderer/Mesh.h"
#include "Renderer/NaniteLike.h"
#include "Core/Descriptors.h"

#include <limits>

namespace vkgltf {

namespace {

struct GpuDrivenNaniteClusterSource {
    glm::vec4 boundsMin{0.0f};
    glm::vec4 boundsMax{0.0f};
    uint32_t indexCount = 0u;
    uint32_t firstIndex = 0u;
    int32_t vertexOffset = 0;
    uint32_t firstInstance = 0u;
};

float boundingBoxCenterDistance2(const BoundingBox& a, const BoundingBox& b) {
    const glm::vec3 d = a.getCenter() - b.getCenter();
    return glm::dot(d, d);
}

uint32_t appendNaniteLikeClusterNodes(
    std::vector<NaniteLikeClusterNode>& nodes,
    const std::vector<Primitive>& primitives,
    uint32_t lodLevel,
    float lodError
) {
    const uint32_t firstNode = static_cast<uint32_t>(nodes.size());
    for (uint32_t i = 0u; i < static_cast<uint32_t>(primitives.size()); ++i) {
        const Primitive& primitive = primitives[i];
        NaniteLikeClusterNode node{};
        node.boundingBox = primitive.boundingBox;
        node.lodLevel = lodLevel;
        node.primitiveIndex = i;
        node.materialIndex = primitive.materialIndex;
        node.lodError = lodError;
        nodes.push_back(std::move(node));
    }
    return firstNode;
}

void linkNaniteLikeClusterLevels(
    std::vector<NaniteLikeClusterNode>& nodes,
    uint32_t fineFirst,
    uint32_t fineCount,
    uint32_t coarseFirst,
    uint32_t coarseCount
) {
    if (fineCount == 0u || coarseCount == 0u) {
        return;
    }

    for (uint32_t fineOffset = 0u; fineOffset < fineCount; ++fineOffset) {
        const uint32_t fineIndex = fineFirst + fineOffset;
        NaniteLikeClusterNode& fine = nodes[fineIndex];
        uint32_t bestParent = coarseFirst;
        float bestScore = std::numeric_limits<float>::max();

        for (uint32_t coarseOffset = 0u; coarseOffset < coarseCount; ++coarseOffset) {
            const uint32_t coarseIndex = coarseFirst + coarseOffset;
            const NaniteLikeClusterNode& coarse = nodes[coarseIndex];
            float score = boundingBoxCenterDistance2(fine.boundingBox, coarse.boundingBox);
            if (fine.materialIndex != coarse.materialIndex) {
                score += coarse.boundingBox.getRadius() * coarse.boundingBox.getRadius() + 1.0f;
            }
            if (score < bestScore) {
                bestScore = score;
                bestParent = coarseIndex;
            }
        }

        fine.parentIndex = bestParent;
        nodes[bestParent].children.push_back(fineIndex);
        nodes[bestParent].boundingBox.extend(fine.boundingBox);
    }
}

}

Mesh::Mesh(VulkanContext& context, const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices, bool vertexStorage)
    : m_context(context), m_vertices(vertices), m_indices(indices), m_vertexStorage(vertexStorage) {
    createVertexBuffer(vertices, vertexStorage);
    if (!indices.empty()) {
        createIndexBuffer(indices);
    }
    calculateBoundingBox(vertices);
}

void Mesh::createVertexBuffer(const std::vector<Vertex>& vertices, bool vertexStorage) {
    m_vertexCount = static_cast<uint32_t>(vertices.size());
    VkDeviceSize bufferSize = sizeof(Vertex) * vertices.size();
    if (vertexStorage) {
        m_vertexBuffer = Buffer::createVertexBuffer(m_context, bufferSize, vertices.data(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    } else {
        m_vertexBuffer = Buffer::createVertexBuffer(m_context, bufferSize, vertices.data());
    }
}

void Mesh::createIndexBuffer(const std::vector<uint32_t>& indices) {
    m_indexCount = static_cast<uint32_t>(indices.size());
    VkDeviceSize bufferSize = sizeof(uint32_t) * indices.size();
    m_indexBuffer = Buffer::createIndexBuffer(m_context, bufferSize, indices.data());
}

void Mesh::calculateBoundingBox(const std::vector<Vertex>& vertices) {
    m_boundingBox = BoundingBox{};
    for (const auto& vertex : vertices) {
        m_boundingBox.extend(vertex.position);
    }
    if (vertices.empty()) {
        m_boundingBox.min = glm::vec3(0.0f);
        m_boundingBox.max = glm::vec3(0.0f);
    }
}

std::vector<MeshIndirectDrawBatch> Mesh::createIndirectDrawBatches(const std::vector<Primitive>& primitives) {
    std::map<int32_t, std::vector<VkDrawIndexedIndirectCommand>> commandsByMaterial;
    std::map<int32_t, std::vector<GpuDrivenNaniteClusterSource>> sourcesByMaterial;
    std::map<int32_t, uint32_t> primitiveCounts;
    std::map<int32_t, uint32_t> indexCounts;

    for (const Primitive& primitive : primitives) {
        if (!primitive.hasIndices()) {
            continue;
        }

        VkDrawIndexedIndirectCommand command{};
        command.indexCount = primitive.indexCount;
        command.instanceCount = 1u;
        command.firstIndex = primitive.firstIndex;
        command.vertexOffset = static_cast<int32_t>(primitive.firstVertex);
        command.firstInstance = 0u;

        commandsByMaterial[primitive.materialIndex].push_back(command);

        GpuDrivenNaniteClusterSource source{};
        source.boundsMin = glm::vec4(primitive.boundingBox.min, 0.0f);
        source.boundsMax = glm::vec4(primitive.boundingBox.max, 0.0f);
        source.indexCount = primitive.indexCount;
        source.firstIndex = primitive.firstIndex;
        source.vertexOffset = static_cast<int32_t>(primitive.firstVertex);
        source.firstInstance = 0u;
        sourcesByMaterial[primitive.materialIndex].push_back(source);

        primitiveCounts[primitive.materialIndex]++;
        indexCounts[primitive.materialIndex] += primitive.indexCount;
    }

    std::vector<MeshIndirectDrawBatch> batches;
    batches.reserve(commandsByMaterial.size());
    for (auto& entry : commandsByMaterial) {
        if (entry.second.empty()) {
            continue;
        }

        MeshIndirectDrawBatch batch{};
        batch.materialIndex = entry.first;
        batch.commandCount = static_cast<uint32_t>(entry.second.size());
        batch.primitiveCount = primitiveCounts[entry.first];
        batch.indexCount = indexCounts[entry.first];
        const VkDeviceSize bufferSize = sizeof(VkDrawIndexedIndirectCommand) * static_cast<VkDeviceSize>(entry.second.size());
        const VkDeviceSize sourceBufferSize = sizeof(GpuDrivenNaniteClusterSource) * static_cast<VkDeviceSize>(sourcesByMaterial[entry.first].size());
        uint32_t zeroCount = 0u;
        batch.sourceBuffer = Buffer::createStorageBuffer(m_context, sourceBufferSize, sourcesByMaterial[entry.first].data());
        batch.commandBuffer = Buffer::createStorageBuffer(m_context, bufferSize, entry.second.data(), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        batch.gpuCommandBuffer = Buffer::createStorageBuffer(m_context, bufferSize, nullptr, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        batch.gpuCountBuffer = Buffer::createStorageBuffer(m_context, sizeof(uint32_t), &zeroCount, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        batches.push_back(std::move(batch));
    }

    return batches;
}

void Mesh::addPrimitive(const Primitive& primitive) {
    m_primitives.push_back(primitive);
    m_indirectDrawBatches = createIndirectDrawBatches(m_primitives);
}

void Mesh::rebuildGeometry(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices, const std::vector<Primitive>& primitives) {
    m_vertices = vertices;
    m_indices = indices;
    m_primitives = primitives;

    m_vertexBuffer.reset();
    m_indexBuffer.reset();
    m_vertexCount = 0;
    m_indexCount = 0;
    if (!m_vertices.empty()) {
        createVertexBuffer(m_vertices, m_vertexStorage);
    }
    if (!m_indices.empty()) {
        createIndexBuffer(m_indices);
    }

    calculateBoundingBox(m_vertices);
    m_lods.clear();
    m_indirectDrawBatches = createIndirectDrawBatches(m_primitives);
    m_naniteLikeClusterNodes.clear();
    m_naniteLikeRootClusterNodes.clear();
    m_naniteLikeLodBuildAttempted = false;
    m_naniteLikeLodBuildNotEligible = false;
    m_naniteLikeRejectedEmpty = 0;
    m_naniteLikeRejectedTooSmall = 0;
    m_naniteLikeRejectedNoReduction = 0;
    m_naniteLikeBuildMessage.clear();
}

void Mesh::bind(VkCommandBuffer commandBuffer) {
    VkBuffer buffers[] = {m_vertexBuffer->getBuffer()};
    VkDeviceSize offsets[] = {0};
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, buffers, offsets);

    if (m_indexBuffer) {
        vkCmdBindIndexBuffer(commandBuffer, m_indexBuffer->getBuffer(), 0, VK_INDEX_TYPE_UINT32);
    }
}

void Mesh::bindLod(VkCommandBuffer commandBuffer, uint32_t lodLevel) {
    if (lodLevel == 0u || lodLevel > static_cast<uint32_t>(m_lods.size())) {
        bind(commandBuffer);
        return;
    }

    const MeshLodLevel& lod = m_lods[static_cast<size_t>(lodLevel - 1u)];
    if (!lod.vertexBuffer) {
        bind(commandBuffer);
        return;
    }

    VkBuffer buffers[] = {lod.vertexBuffer->getBuffer()};
    VkDeviceSize offsets[] = {0};
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, buffers, offsets);

    if (lod.indexBuffer) {
        vkCmdBindIndexBuffer(commandBuffer, lod.indexBuffer->getBuffer(), 0, VK_INDEX_TYPE_UINT32);
    }
}

void Mesh::draw(VkCommandBuffer commandBuffer) {
    if (m_indexBuffer) {
        vkCmdDrawIndexed(commandBuffer, m_indexCount, 1, 0, 0, 0);
    } else {
        vkCmdDraw(commandBuffer, m_vertexCount, 1, 0, 0);
    }
}

void Mesh::drawPrimitive(VkCommandBuffer commandBuffer, const Primitive& primitive) {
    if (primitive.hasIndices()) {
        vkCmdDrawIndexed(commandBuffer, primitive.indexCount, 1, primitive.firstIndex, primitive.firstVertex, 0);
    } else {
        vkCmdDraw(commandBuffer, primitive.vertexCount, 1, primitive.firstVertex, 0);
    }
}

void Mesh::drawIndirectBatch(VkCommandBuffer commandBuffer, const MeshIndirectDrawBatch& batch, uint64_t gpuDrivenFrameToken) {
    const bool useGpuCommandBuffer = gpuDrivenFrameToken != 0 && batch.gpuPreparedFrameToken == gpuDrivenFrameToken && batch.gpuCommandBuffer;
    const Buffer* indirectBuffer = useGpuCommandBuffer ? batch.gpuCommandBuffer.get() : batch.commandBuffer.get();
    if (!indirectBuffer || batch.commandCount == 0u) {
        return;
    }

    const VkDeviceSize stride = sizeof(VkDrawIndexedIndirectCommand);
    if (useGpuCommandBuffer && batch.gpuCountBuffer && m_context.isDrawIndirectCountSupported()) {
        vkCmdDrawIndexedIndirectCount(
            commandBuffer,
            indirectBuffer->getBuffer(),
            0,
            batch.gpuCountBuffer->getBuffer(),
            0,
            batch.commandCount,
            static_cast<uint32_t>(stride)
        );
        batch.gpuPreparedFrameToken = 0;
        return;
    }

    if (m_context.getDeviceFeatures().multiDrawIndirect) {
        vkCmdDrawIndexedIndirect(commandBuffer, indirectBuffer->getBuffer(), 0, batch.commandCount, static_cast<uint32_t>(stride));
        if (useGpuCommandBuffer) {
            batch.gpuPreparedFrameToken = 0;
        }
        return;
    }

    for (uint32_t i = 0u; i < batch.commandCount; ++i) {
        vkCmdDrawIndexedIndirect(commandBuffer, indirectBuffer->getBuffer(), stride * i, 1u, static_cast<uint32_t>(stride));
    }
    if (useGpuCommandBuffer) {
        batch.gpuPreparedFrameToken = 0;
    }
}

bool Mesh::prepareGpuDrivenNaniteResources(DescriptorSetLayout& setLayout, DescriptorPool& descriptorPool, uint32_t lodLevel) {
    std::vector<MeshIndirectDrawBatch>& batches =
        (lodLevel == 0u || lodLevel > static_cast<uint32_t>(m_lods.size()))
            ? m_indirectDrawBatches
            : m_lods[static_cast<size_t>(lodLevel - 1u)].indirectDrawBatches;

    bool preparedAny = false;
    for (MeshIndirectDrawBatch& batch : batches) {
        batch.gpuPreparedFrameToken = 0;
        if (!batch.sourceBuffer || !batch.gpuCommandBuffer || !batch.gpuCountBuffer || batch.commandCount == 0u) {
            continue;
        }
        if (batch.gpuDescriptorSet != VK_NULL_HANDLE) {
            preparedAny = true;
            continue;
        }

        VkDescriptorBufferInfo sourceInfo{};
        sourceInfo.buffer = batch.sourceBuffer->getBuffer();
        sourceInfo.offset = 0;
        sourceInfo.range = batch.sourceBuffer->getSize();

        VkDescriptorBufferInfo outputInfo{};
        outputInfo.buffer = batch.gpuCommandBuffer->getBuffer();
        outputInfo.offset = 0;
        outputInfo.range = batch.gpuCommandBuffer->getSize();

        VkDescriptorBufferInfo countInfo{};
        countInfo.buffer = batch.gpuCountBuffer->getBuffer();
        countInfo.offset = 0;
        countInfo.range = batch.gpuCountBuffer->getSize();

        if (DescriptorWriter(setLayout, descriptorPool)
                .writeBuffer(0, &sourceInfo)
                .writeBuffer(1, &outputInfo)
                .writeBuffer(2, &countInfo)
                .build(batch.gpuDescriptorSet)) {
            preparedAny = true;
        }
    }

    return preparedAny;
}

void Mesh::dispatchGpuDrivenNanite(VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout, uint32_t lodLevel,
                                   const glm::mat4& worldTransform, const glm::mat4& viewProjection, uint64_t gpuDrivenFrameToken) {
    std::vector<MeshIndirectDrawBatch>& batches =
        (lodLevel == 0u || lodLevel > static_cast<uint32_t>(m_lods.size()))
            ? m_indirectDrawBatches
            : m_lods[static_cast<size_t>(lodLevel - 1u)].indirectDrawBatches;

    std::vector<VkBufferMemoryBarrier> transferBarriers;
    transferBarriers.reserve(batches.size() * 2u);
    std::vector<VkBufferMemoryBarrier> drawBarriers;
    drawBarriers.reserve(batches.size() * 2u);

    for (MeshIndirectDrawBatch& batch : batches) {
        batch.gpuPreparedFrameToken = 0;
        if (batch.gpuDescriptorSet == VK_NULL_HANDLE || !batch.gpuCommandBuffer || !batch.gpuCountBuffer || batch.commandCount == 0u) {
            continue;
        }

        vkCmdFillBuffer(commandBuffer, batch.gpuCommandBuffer->getBuffer(), 0, batch.gpuCommandBuffer->getSize(), 0u);
        vkCmdFillBuffer(commandBuffer, batch.gpuCountBuffer->getBuffer(), 0, sizeof(uint32_t), 0u);

        VkBufferMemoryBarrier outputTransferBarrier{};
        outputTransferBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        outputTransferBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        outputTransferBarrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        outputTransferBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        outputTransferBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        outputTransferBarrier.buffer = batch.gpuCommandBuffer->getBuffer();
        outputTransferBarrier.offset = 0;
        outputTransferBarrier.size = batch.gpuCommandBuffer->getSize();
        transferBarriers.push_back(outputTransferBarrier);

        VkBufferMemoryBarrier countTransferBarrier{};
        countTransferBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        countTransferBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        countTransferBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        countTransferBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        countTransferBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        countTransferBarrier.buffer = batch.gpuCountBuffer->getBuffer();
        countTransferBarrier.offset = 0;
        countTransferBarrier.size = batch.gpuCountBuffer->getSize();
        transferBarriers.push_back(countTransferBarrier);
    }

    if (!transferBarriers.empty()) {
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            nullptr,
            static_cast<uint32_t>(transferBarriers.size()),
            transferBarriers.data(),
            0,
            nullptr
        );
    }

    for (MeshIndirectDrawBatch& batch : batches) {
        if (batch.gpuDescriptorSet == VK_NULL_HANDLE || !batch.gpuCommandBuffer || !batch.gpuCountBuffer || batch.commandCount == 0u) {
            continue;
        }

        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &batch.gpuDescriptorSet, 0, nullptr);

        GpuDrivenNanitePushConstants push{};
        push.viewProjection = viewProjection;
        push.worldTransform = worldTransform;
        push.commandCount = batch.commandCount;
        vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GpuDrivenNanitePushConstants), &push);

        vkCmdDispatch(commandBuffer, (batch.commandCount + 63u) / 64u, 1u, 1u);
        batch.gpuPreparedFrameToken = gpuDrivenFrameToken;

        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = batch.gpuCommandBuffer->getBuffer();
        barrier.offset = 0;
        barrier.size = batch.gpuCommandBuffer->getSize();
        drawBarriers.push_back(barrier);

        VkBufferMemoryBarrier countBarrier{};
        countBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        countBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        countBarrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        countBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        countBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        countBarrier.buffer = batch.gpuCountBuffer->getBuffer();
        countBarrier.offset = 0;
        countBarrier.size = batch.gpuCountBuffer->getSize();
        drawBarriers.push_back(countBarrier);
    }

    if (!drawBarriers.empty()) {
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
            0,
            0,
            nullptr,
            static_cast<uint32_t>(drawBarriers.size()),
            drawBarriers.data(),
            0,
            nullptr
        );
    }
}

void Mesh::buildNaniteLikeLods() {
    if (m_naniteLikeLodBuildAttempted || !m_lods.empty()) {
        return;
    }
    m_naniteLikeLodBuildAttempted = true;
    m_naniteLikeClusterNodes.clear();
    m_naniteLikeRootClusterNodes.clear();
    m_naniteLikeLodBuildNotEligible = false;
    m_naniteLikeRejectedEmpty = 0;
    m_naniteLikeRejectedTooSmall = 0;
    m_naniteLikeRejectedNoReduction = 0;
    m_naniteLikeBuildMessage.clear();

    const NaniteLikeBuildResult buildResult = NaniteLikeBuilder::buildDetailed(m_vertices, m_indices, m_primitives);
    m_naniteLikeLodBuildNotEligible = buildResult.notEligible;
    m_naniteLikeRejectedEmpty = buildResult.rejectedEmpty;
    m_naniteLikeRejectedTooSmall = buildResult.rejectedTooSmall;
    m_naniteLikeRejectedNoReduction = buildResult.rejectedNoReduction;
    m_naniteLikeBuildMessage = buildResult.message;

    const std::vector<NaniteLikeLodData>& lodData = buildResult.lods;
    m_lods.reserve(lodData.size());

    for (const NaniteLikeLodData& data : lodData) {
        if (data.vertices.empty() || data.indices.empty() || data.primitives.empty()) {
            continue;
        }

        MeshLodLevel lod{};
        lod.vertexCount = static_cast<uint32_t>(data.vertices.size());
        lod.indexCount = static_cast<uint32_t>(data.indices.size());
        lod.primitives = data.primitives;
        lod.indirectDrawBatches = createIndirectDrawBatches(lod.primitives);
        lod.ratio = data.ratio;
        lod.lodError = data.lodError;

        const VkDeviceSize vertexBytes = sizeof(Vertex) * static_cast<VkDeviceSize>(data.vertices.size());
        const VkDeviceSize indexBytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(data.indices.size());
        lod.vertexBuffer = Buffer::createVertexBuffer(m_context, vertexBytes, data.vertices.data());
        lod.indexBuffer = Buffer::createIndexBuffer(m_context, indexBytes, data.indices.data());

        m_lods.push_back(std::move(lod));
    }

    if (!m_lods.empty()) {
        const uint32_t lodCount = getNaniteLikeLodCount();
        std::vector<uint32_t> levelFirst(lodCount, 0u);
        std::vector<uint32_t> levelCount(lodCount, 0u);

        levelFirst[0] = appendNaniteLikeClusterNodes(m_naniteLikeClusterNodes, m_primitives, 0u, 0.0f);
        levelCount[0] = static_cast<uint32_t>(m_primitives.size());

        for (uint32_t lodLevel = 1u; lodLevel < lodCount; ++lodLevel) {
            MeshLodLevel& lod = m_lods[static_cast<size_t>(lodLevel - 1u)];
            levelFirst[lodLevel] = appendNaniteLikeClusterNodes(
                m_naniteLikeClusterNodes,
                lod.primitives,
                lodLevel,
                lod.lodError
            );
            levelCount[lodLevel] = static_cast<uint32_t>(lod.primitives.size());
            lod.firstClusterNode = levelFirst[lodLevel];
            lod.clusterNodeCount = levelCount[lodLevel];
        }

        for (uint32_t lodLevel = 0u; lodLevel + 1u < lodCount; ++lodLevel) {
            linkNaniteLikeClusterLevels(
                m_naniteLikeClusterNodes,
                levelFirst[lodLevel],
                levelCount[lodLevel],
                levelFirst[lodLevel + 1u],
                levelCount[lodLevel + 1u]
            );
        }

        const uint32_t rootLevel = lodCount - 1u;
        m_naniteLikeRootClusterNodes.reserve(levelCount[rootLevel]);
        for (uint32_t i = 0u; i < levelCount[rootLevel]; ++i) {
            m_naniteLikeRootClusterNodes.push_back(levelFirst[rootLevel] + i);
        }
    }
}

void Mesh::forceRebuildNaniteLikeLods() {
    m_lods.clear();
    m_naniteLikeClusterNodes.clear();
    m_naniteLikeRootClusterNodes.clear();
    m_naniteLikeLodBuildAttempted = false;
    m_naniteLikeLodBuildNotEligible = false;
    m_naniteLikeRejectedEmpty = 0;
    m_naniteLikeRejectedTooSmall = 0;
    m_naniteLikeRejectedNoReduction = 0;
    m_naniteLikeBuildMessage.clear();
    buildNaniteLikeLods();
}

const std::vector<Primitive>& Mesh::getPrimitivesForLod(uint32_t lodLevel) const {
    if (lodLevel == 0u || lodLevel > static_cast<uint32_t>(m_lods.size())) {
        return m_primitives;
    }

    const MeshLodLevel& lod = m_lods[static_cast<size_t>(lodLevel - 1u)];
    return lod.primitives.empty() ? m_primitives : lod.primitives;
}

const std::vector<MeshIndirectDrawBatch>& Mesh::getIndirectDrawBatchesForLod(uint32_t lodLevel) const {
    if (lodLevel == 0u || lodLevel > static_cast<uint32_t>(m_lods.size())) {
        return m_indirectDrawBatches;
    }

    const MeshLodLevel& lod = m_lods[static_cast<size_t>(lodLevel - 1u)];
    return lod.indirectDrawBatches.empty() ? m_indirectDrawBatches : lod.indirectDrawBatches;
}

uint32_t Mesh::getIndexCountForLod(uint32_t lodLevel) const {
    if (lodLevel == 0u || lodLevel > static_cast<uint32_t>(m_lods.size())) {
        return m_indexCount;
    }

    return m_lods[static_cast<size_t>(lodLevel - 1u)].indexCount;
}

uint32_t Mesh::chooseNaniteLikeLod(float distanceToBounds, float projectionScalePixels, float pixelErrorBudget, float worldErrorScale) const {
    if (m_lods.empty()) {
        return 0u;
    }

    const float safeDistance = std::max(distanceToBounds, 1e-4f);
    const float safeProjectionScale = std::max(projectionScalePixels, 1.0f);
    const float safePixelErrorBudget = std::max(pixelErrorBudget, 0.05f);
    const float safeWorldErrorScale = std::max(worldErrorScale, 1e-4f);
    const float originalDrawCount = static_cast<float>(std::max<size_t>(m_primitives.size(), 1u));
    const float originalIndexCount = static_cast<float>(std::max(m_indexCount, 1u));
    const float drawCallIndexCost = 1024.0f;
    const float originalEstimatedCost = originalIndexCount + originalDrawCount * drawCallIndexCost;

    uint32_t selected = 0u;
    for (uint32_t lodLevel = 1u; lodLevel <= static_cast<uint32_t>(m_lods.size()); ++lodLevel) {
        const float worldError = getNaniteLikeLodError(lodLevel) * safeWorldErrorScale;
        const float projectedErrorPixels = worldError * safeProjectionScale / safeDistance;
        if (projectedErrorPixels <= safePixelErrorBudget) {
            const MeshLodLevel& lod = m_lods[static_cast<size_t>(lodLevel - 1u)];
            const float lodIndexCount = static_cast<float>(std::max(lod.indexCount, 1u));
            const float lodDrawCount = static_cast<float>(std::max<size_t>(lod.indirectDrawBatches.size(), 1u));
            const float lodEstimatedCost = lodIndexCount + lodDrawCount * drawCallIndexCost;
            if (lodEstimatedCost < originalEstimatedCost * 0.95f) {
                selected = lodLevel;
            }
        } else {
            break;
        }
    }

    return selected;
}

float Mesh::getNaniteLikeLodError(uint32_t lodLevel) const {
    if (lodLevel == 0u || lodLevel > static_cast<uint32_t>(m_lods.size())) {
        return 0.0f;
    }

    return m_lods[static_cast<size_t>(lodLevel - 1u)].lodError;
}

uint32_t Mesh::getLowestNaniteLikeLodIndexCount() const {
    if (m_lods.empty()) {
        return m_indexCount;
    }

    return m_lods.back().indexCount;
}

} // namespace vkgltf
