#include "Core/Buffer.h"

namespace vkgltf {

Buffer::Buffer(VulkanContext& context, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties)
    : m_context(context), m_size(size), m_usage(usage) {
    
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VK_CHECK(vkCreateBuffer(m_context.getDevice(), &bufferInfo, nullptr, &m_buffer));

    VkMemoryRequirements memRequirements;
    vkGetBufferMemoryRequirements(m_context.getDevice(), m_buffer, &memRequirements);
    m_allocationSize = memRequirements.size;

    VkMemoryAllocateFlagsInfo allocFlagsInfo{};
    allocFlagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        allocFlagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    }

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memRequirements.size;
    allocInfo.memoryTypeIndex = m_context.findMemoryType(memRequirements.memoryTypeBits, properties);
    allocInfo.pNext = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? &allocFlagsInfo : nullptr;

    VK_CHECK(vkAllocateMemory(m_context.getDevice(), &allocInfo, nullptr, &m_memory));
    vkBindBufferMemory(m_context.getDevice(), m_buffer, m_memory, 0);
}

Buffer::~Buffer() {
    if (m_mappedMemory) {
        unmap();
    }
    if (m_buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(m_context.getDevice(), m_buffer, nullptr);
    }
    if (m_memory != VK_NULL_HANDLE) {
        vkFreeMemory(m_context.getDevice(), m_memory, nullptr);
    }
}

Buffer::Buffer(Buffer&& other) noexcept
    : m_context(other.m_context), m_buffer(other.m_buffer), m_memory(other.m_memory),
      m_size(other.m_size), m_allocationSize(other.m_allocationSize), m_mappedMemory(other.m_mappedMemory), m_usage(other.m_usage) {
    other.m_buffer = VK_NULL_HANDLE;
    other.m_memory = VK_NULL_HANDLE;
    other.m_allocationSize = 0;
    other.m_mappedMemory = nullptr;
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        if (m_mappedMemory) unmap();
        if (m_buffer != VK_NULL_HANDLE) vkDestroyBuffer(m_context.getDevice(), m_buffer, nullptr);
        if (m_memory != VK_NULL_HANDLE) vkFreeMemory(m_context.getDevice(), m_memory, nullptr);

        m_buffer = other.m_buffer;
        m_memory = other.m_memory;
        m_size = other.m_size;
        m_allocationSize = other.m_allocationSize;
        m_mappedMemory = other.m_mappedMemory;
        m_usage = other.m_usage;

        other.m_buffer = VK_NULL_HANDLE;
        other.m_memory = VK_NULL_HANDLE;
        other.m_allocationSize = 0;
        other.m_mappedMemory = nullptr;
    }
    return *this;
}

VkDeviceAddress Buffer::getDeviceAddress() const {
    VkBufferDeviceAddressInfo addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    addressInfo.buffer = m_buffer;
    return vkGetBufferDeviceAddress(m_context.getDevice(), &addressInfo);
}

void Buffer::map(VkDeviceSize size, VkDeviceSize offset) {
    if (m_mappedMemory) {
        return;
    }
    VK_CHECK(vkMapMemory(m_context.getDevice(), m_memory, offset, size, 0, &m_mappedMemory));
}

void Buffer::unmap() {
    if (m_mappedMemory) {
        vkUnmapMemory(m_context.getDevice(), m_memory);
        m_mappedMemory = nullptr;
    }
}

void Buffer::copyTo(const void* data, VkDeviceSize size) {
    if (m_mappedMemory) {
        memcpy(m_mappedMemory, data, static_cast<size_t>(size));
    }
}

void Buffer::flush(VkDeviceSize size, VkDeviceSize offset) {
    if (m_memory == VK_NULL_HANDLE) return;

    if (size == 0) return;

    const VkDeviceSize atomSize = std::max<VkDeviceSize>(1, m_context.getDeviceProperties().limits.nonCoherentAtomSize);
    const VkDeviceSize allocSize = (m_allocationSize > 0) ? m_allocationSize : m_size;

    if (offset >= allocSize) return;

    const VkDeviceSize alignedOffset = offset - (offset % atomSize);
    offset = alignedOffset;

    if (size != VK_WHOLE_SIZE) {
        VkDeviceSize end = offset + size;
        end = std::min(end, allocSize);
        VkDeviceSize alignedEnd = ((end + atomSize - 1) / atomSize) * atomSize;
        alignedEnd = std::min(alignedEnd, allocSize);
        if (alignedEnd <= alignedOffset) return;
        size = alignedEnd - alignedOffset;
    }

    VkMappedMemoryRange mappedRange{};
    mappedRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mappedRange.memory = m_memory;
    mappedRange.offset = offset;
    mappedRange.size = size;
    VK_CHECK(vkFlushMappedMemoryRanges(m_context.getDevice(), 1, &mappedRange));
}

void Buffer::invalidate(VkDeviceSize size, VkDeviceSize offset) {
    if (m_memory == VK_NULL_HANDLE) return;

    if (size == 0) return;

    const VkDeviceSize atomSize = std::max<VkDeviceSize>(1, m_context.getDeviceProperties().limits.nonCoherentAtomSize);
    const VkDeviceSize allocSize = (m_allocationSize > 0) ? m_allocationSize : m_size;

    if (offset >= allocSize) return;

    const VkDeviceSize alignedOffset = offset - (offset % atomSize);
    offset = alignedOffset;

    if (size != VK_WHOLE_SIZE) {
        VkDeviceSize end = offset + size;
        end = std::min(end, allocSize);
        VkDeviceSize alignedEnd = ((end + atomSize - 1) / atomSize) * atomSize;
        alignedEnd = std::min(alignedEnd, allocSize);
        if (alignedEnd <= alignedOffset) return;
        size = alignedEnd - alignedOffset;
    }

    VkMappedMemoryRange mappedRange{};
    mappedRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mappedRange.memory = m_memory;
    mappedRange.offset = offset;
    mappedRange.size = size;
    VK_CHECK(vkInvalidateMappedMemoryRanges(m_context.getDevice(), 1, &mappedRange));
}

void Buffer::copyBuffer(VulkanContext& context, VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size) {
    VkCommandBuffer commandBuffer = context.beginSingleTimeCommands();

    VkBufferCopy copyRegion{};
    copyRegion.size = size;
    vkCmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, 1, &copyRegion);

    context.endSingleTimeCommands(commandBuffer);
}

std::unique_ptr<Buffer> Buffer::createStagingBuffer(VulkanContext& context, VkDeviceSize size, const void* data) {
    auto buffer = std::make_unique<Buffer>(context, size, 
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    
    if (data) {
        buffer->map();
        buffer->copyTo(data, size);
        buffer->unmap();
    }
    
    return buffer;
}

std::unique_ptr<Buffer> Buffer::createVertexBuffer(VulkanContext& context, VkDeviceSize size, const void* data) {
    auto stagingBuffer = createStagingBuffer(context, size, data);

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (context.isRayTracingSupported()) {
        usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }

    auto vertexBuffer = std::make_unique<Buffer>(context, size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    copyBuffer(context, stagingBuffer->getBuffer(), vertexBuffer->getBuffer(), size);

    return vertexBuffer;
}

std::unique_ptr<Buffer> Buffer::createVertexBuffer(VulkanContext& context, VkDeviceSize size, const void* data, VkBufferUsageFlags extraUsage) {
    auto stagingBuffer = createStagingBuffer(context, size, data);

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage;
    if (context.isRayTracingSupported()) {
        usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }

    auto vertexBuffer = std::make_unique<Buffer>(context, size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    copyBuffer(context, stagingBuffer->getBuffer(), vertexBuffer->getBuffer(), size);

    return vertexBuffer;
}

std::unique_ptr<Buffer> Buffer::createIndexBuffer(VulkanContext& context, VkDeviceSize size, const void* data) {
    auto stagingBuffer = createStagingBuffer(context, size, data);

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (context.isRayTracingSupported()) {
        usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }

    auto indexBuffer = std::make_unique<Buffer>(context, size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    copyBuffer(context, stagingBuffer->getBuffer(), indexBuffer->getBuffer(), size);

    return indexBuffer;
}

std::unique_ptr<Buffer> Buffer::createUniformBuffer(VulkanContext& context, VkDeviceSize size) {
    auto buffer = std::make_unique<Buffer>(context, size,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    return buffer;
}

std::unique_ptr<Buffer> Buffer::createStorageBuffer(VulkanContext& context, VkDeviceSize size, const void* data, VkBufferUsageFlags extraUsage) {
    if (data) {
        auto stagingBuffer = createStagingBuffer(context, size, data);

        VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extraUsage;
        if (context.isRayTracingSupported()) {
            usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }

        auto storageBuffer = std::make_unique<Buffer>(context, size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        copyBuffer(context, stagingBuffer->getBuffer(), storageBuffer->getBuffer(), size);
        return storageBuffer;
    } else {
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extraUsage;
        if (context.isRayTracingSupported()) {
            usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }
        return std::make_unique<Buffer>(context, size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
}

} // namespace vkgltf
