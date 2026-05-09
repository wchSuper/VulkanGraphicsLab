#include "Core/Descriptors.h"

namespace vkgltf {

// DescriptorSetLayout::Builder
DescriptorSetLayout::Builder& DescriptorSetLayout::Builder::addBinding(
    uint32_t binding, VkDescriptorType descriptorType, VkShaderStageFlags stageFlags, uint32_t count) {
    
    VkDescriptorSetLayoutBinding layoutBinding{};
    layoutBinding.binding = binding;
    layoutBinding.descriptorType = descriptorType;
    layoutBinding.descriptorCount = count;
    layoutBinding.stageFlags = stageFlags;
    layoutBinding.pImmutableSamplers = nullptr;
    m_bindings[binding] = layoutBinding;
    return *this;
}

std::unique_ptr<DescriptorSetLayout> DescriptorSetLayout::Builder::build() const {
    return std::make_unique<DescriptorSetLayout>(m_context, m_bindings);
}

// DescriptorSetLayout
DescriptorSetLayout::DescriptorSetLayout(VulkanContext& context, 
    std::unordered_map<uint32_t, VkDescriptorSetLayoutBinding> bindings)
    : m_context(context), m_bindings(bindings) {
    
    std::vector<VkDescriptorSetLayoutBinding> setLayoutBindings{};
    for (auto& kv : bindings) {
        setLayoutBindings.push_back(kv.second);
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(setLayoutBindings.size());
    layoutInfo.pBindings = setLayoutBindings.data();

    VK_CHECK(vkCreateDescriptorSetLayout(m_context.getDevice(), &layoutInfo, nullptr, &m_descriptorSetLayout));
}

DescriptorSetLayout::~DescriptorSetLayout() {
    vkDestroyDescriptorSetLayout(m_context.getDevice(), m_descriptorSetLayout, nullptr);
}

// DescriptorPool::Builder
DescriptorPool::Builder& DescriptorPool::Builder::addPoolSize(VkDescriptorType descriptorType, uint32_t count) {
    m_poolSizes.push_back({descriptorType, count});
    return *this;
}

DescriptorPool::Builder& DescriptorPool::Builder::setPoolFlags(VkDescriptorPoolCreateFlags flags) {
    m_poolFlags = flags;
    return *this;
}

DescriptorPool::Builder& DescriptorPool::Builder::setMaxSets(uint32_t count) {
    m_maxSets = count;
    return *this;
}

std::unique_ptr<DescriptorPool> DescriptorPool::Builder::build() const {
    return std::make_unique<DescriptorPool>(m_context, m_maxSets, m_poolFlags, m_poolSizes);
}

// DescriptorPool
DescriptorPool::DescriptorPool(VulkanContext& context, uint32_t maxSets, VkDescriptorPoolCreateFlags poolFlags,
                               const std::vector<VkDescriptorPoolSize>& poolSizes)
    : m_context(context) {
    
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = maxSets;
    poolInfo.flags = poolFlags;

    VK_CHECK(vkCreateDescriptorPool(m_context.getDevice(), &poolInfo, nullptr, &m_descriptorPool));
}

DescriptorPool::~DescriptorPool() {
    vkDestroyDescriptorPool(m_context.getDevice(), m_descriptorPool, nullptr);
}

bool DescriptorPool::allocateDescriptor(const VkDescriptorSetLayout descriptorSetLayout, VkDescriptorSet& descriptor) const {
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_descriptorPool;
    allocInfo.pSetLayouts = &descriptorSetLayout;
    allocInfo.descriptorSetCount = 1;

    VkResult result = vkAllocateDescriptorSets(m_context.getDevice(), &allocInfo, &descriptor);
    return result == VK_SUCCESS;
}

void DescriptorPool::freeDescriptors(std::vector<VkDescriptorSet>& descriptors) const {
    vkFreeDescriptorSets(m_context.getDevice(), m_descriptorPool, 
                         static_cast<uint32_t>(descriptors.size()), descriptors.data());
}

void DescriptorPool::resetPool() {
    vkResetDescriptorPool(m_context.getDevice(), m_descriptorPool, 0);
}

// DescriptorWriter
DescriptorWriter::DescriptorWriter(DescriptorSetLayout& setLayout, DescriptorPool& pool)
    : m_setLayout(setLayout), m_pool(pool) {}

DescriptorWriter& DescriptorWriter::writeBuffer(uint32_t binding, VkDescriptorBufferInfo* bufferInfo) {
    auto& bindingDescription = m_setLayout.getBindings().at(binding);
    auto storedInfo = std::make_unique<VkDescriptorBufferInfo>(*bufferInfo);

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.descriptorType = bindingDescription.descriptorType;
    write.dstBinding = binding;
    write.pBufferInfo = storedInfo.get();
    write.descriptorCount = 1;

    m_bufferInfos.push_back(std::move(storedInfo));
    m_writes.push_back(write);
    return *this;
}

DescriptorWriter& DescriptorWriter::writeImage(uint32_t binding, VkDescriptorImageInfo* imageInfo) {
    auto& bindingDescription = m_setLayout.getBindings().at(binding);
    auto storedInfo = std::make_unique<VkDescriptorImageInfo>(*imageInfo);

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.descriptorType = bindingDescription.descriptorType;
    write.dstBinding = binding;
    write.pImageInfo = storedInfo.get();
    write.descriptorCount = 1;

    m_imageInfos.push_back(std::move(storedInfo));
    m_writes.push_back(write);
    return *this;
}

DescriptorWriter& DescriptorWriter::writeAccelerationStructure(uint32_t binding, 
    VkWriteDescriptorSetAccelerationStructureKHR* asInfo) {
    auto storedInfo = std::make_unique<VkWriteDescriptorSetAccelerationStructureKHR>(*asInfo);
    if (asInfo->accelerationStructureCount == 1 && asInfo->pAccelerationStructures) {
        auto storedHandle = std::make_unique<VkAccelerationStructureKHR>(*asInfo->pAccelerationStructures);
        storedInfo->pAccelerationStructures = storedHandle.get();
        m_accelerationStructureHandles.push_back(std::move(storedHandle));
    }
    
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.pNext = storedInfo.get();

    m_accelerationStructureInfos.push_back(std::move(storedInfo));
    m_writes.push_back(write);
    return *this;
}

bool DescriptorWriter::build(VkDescriptorSet& set) {
    bool success = m_pool.allocateDescriptor(m_setLayout.getDescriptorSetLayout(), set);
    if (!success) {
        return false;
    }
    overwrite(set);
    return true;
}

void DescriptorWriter::overwrite(VkDescriptorSet& set) {
    for (auto& write : m_writes) {
        write.dstSet = set;
    }
    vkUpdateDescriptorSets(m_pool.m_context.getDevice(), static_cast<uint32_t>(m_writes.size()), 
                           m_writes.data(), 0, nullptr);
}

} // namespace vkgltf
