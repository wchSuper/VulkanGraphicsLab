#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"

namespace vkgltf {

class Buffer {
public:
    Buffer(VulkanContext& context, VkDeviceSize size, VkBufferUsageFlags usage, 
           VkMemoryPropertyFlags properties);
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    VkBuffer getBuffer() const { return m_buffer; }
    VkDeviceMemory getMemory() const { return m_memory; }
    VkDeviceSize getSize() const { return m_size; }
    void* getMappedMemory() const { return m_mappedMemory; }
    VkDeviceAddress getDeviceAddress() const;

    void map(VkDeviceSize size = VK_WHOLE_SIZE, VkDeviceSize offset = 0);
    void unmap();
    void copyTo(const void* data, VkDeviceSize size);
    void flush(VkDeviceSize size = VK_WHOLE_SIZE, VkDeviceSize offset = 0);
    void invalidate(VkDeviceSize size = VK_WHOLE_SIZE, VkDeviceSize offset = 0);

    static void copyBuffer(VulkanContext& context, VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size);

    static std::unique_ptr<Buffer> createStagingBuffer(VulkanContext& context, VkDeviceSize size, const void* data = nullptr);
    static std::unique_ptr<Buffer> createVertexBuffer(VulkanContext& context, VkDeviceSize size, const void* data);
    static std::unique_ptr<Buffer> createVertexBuffer(VulkanContext& context, VkDeviceSize size, const void* data, VkBufferUsageFlags extraUsage);
    static std::unique_ptr<Buffer> createIndexBuffer(VulkanContext& context, VkDeviceSize size, const void* data);
    static std::unique_ptr<Buffer> createUniformBuffer(VulkanContext& context, VkDeviceSize size);
    static std::unique_ptr<Buffer> createStorageBuffer(VulkanContext& context, VkDeviceSize size, const void* data = nullptr, VkBufferUsageFlags extraUsage = 0);

private:
    VulkanContext& m_context;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VkDeviceMemory m_memory = VK_NULL_HANDLE;
    VkDeviceSize m_size = 0;
    VkDeviceSize m_allocationSize = 0;
    void* m_mappedMemory = nullptr;
    VkBufferUsageFlags m_usage;
};

} // namespace vkgltf
