#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"

namespace vkgltf {

class DescriptorSetLayout {
public:
    class Builder {
    public:
        Builder(VulkanContext& context) : m_context(context) {}

        Builder& addBinding(uint32_t binding, VkDescriptorType descriptorType,
                           VkShaderStageFlags stageFlags, uint32_t count = 1);
        std::unique_ptr<DescriptorSetLayout> build() const;

    private:
        VulkanContext& m_context;
        std::unordered_map<uint32_t, VkDescriptorSetLayoutBinding> m_bindings{};
    };

    DescriptorSetLayout(VulkanContext& context, std::unordered_map<uint32_t, VkDescriptorSetLayoutBinding> bindings);
    ~DescriptorSetLayout();

    DescriptorSetLayout(const DescriptorSetLayout&) = delete;
    DescriptorSetLayout& operator=(const DescriptorSetLayout&) = delete;

    VkDescriptorSetLayout getDescriptorSetLayout() const { return m_descriptorSetLayout; }
    const std::unordered_map<uint32_t, VkDescriptorSetLayoutBinding>& getBindings() const { return m_bindings; }

private:
    VulkanContext& m_context;
    VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
    std::unordered_map<uint32_t, VkDescriptorSetLayoutBinding> m_bindings;
};

class DescriptorPool {
public:
    class Builder {
    public:
        Builder(VulkanContext& context) : m_context(context) {}

        Builder& addPoolSize(VkDescriptorType descriptorType, uint32_t count);
        Builder& setPoolFlags(VkDescriptorPoolCreateFlags flags);
        Builder& setMaxSets(uint32_t count);
        std::unique_ptr<DescriptorPool> build() const;

    private:
        VulkanContext& m_context;
        std::vector<VkDescriptorPoolSize> m_poolSizes{};
        uint32_t m_maxSets = 1000;
        VkDescriptorPoolCreateFlags m_poolFlags = 0;
    };

    DescriptorPool(VulkanContext& context, uint32_t maxSets, VkDescriptorPoolCreateFlags poolFlags,
                   const std::vector<VkDescriptorPoolSize>& poolSizes);
    ~DescriptorPool();

    DescriptorPool(const DescriptorPool&) = delete;
    DescriptorPool& operator=(const DescriptorPool&) = delete;

    bool allocateDescriptor(const VkDescriptorSetLayout descriptorSetLayout, VkDescriptorSet& descriptor) const;
    void freeDescriptors(std::vector<VkDescriptorSet>& descriptors) const;
    void resetPool();

    VkDescriptorPool getPool() const { return m_descriptorPool; }
    VulkanContext& getContext() { return m_context; }

private:
    friend class DescriptorWriter;
    VulkanContext& m_context;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
};

class DescriptorWriter {
public:
    DescriptorWriter(DescriptorSetLayout& setLayout, DescriptorPool& pool);

    DescriptorWriter& writeBuffer(uint32_t binding, VkDescriptorBufferInfo* bufferInfo);
    DescriptorWriter& writeImage(uint32_t binding, VkDescriptorImageInfo* imageInfo);
    DescriptorWriter& writeAccelerationStructure(uint32_t binding, VkWriteDescriptorSetAccelerationStructureKHR* asInfo);

    bool build(VkDescriptorSet& set);
    void overwrite(VkDescriptorSet& set);

private:
    DescriptorSetLayout& m_setLayout;
    DescriptorPool& m_pool;
    std::vector<VkWriteDescriptorSet> m_writes;
    std::vector<std::unique_ptr<VkDescriptorBufferInfo>> m_bufferInfos;
    std::vector<std::unique_ptr<VkDescriptorImageInfo>> m_imageInfos;
    std::vector<std::unique_ptr<VkWriteDescriptorSetAccelerationStructureKHR>> m_accelerationStructureInfos;
    std::vector<std::unique_ptr<VkAccelerationStructureKHR>> m_accelerationStructureHandles;
};

} // namespace vkgltf
