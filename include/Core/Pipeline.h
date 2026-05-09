#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"

namespace vkgltf {

struct PipelineConfigInfo {
    std::vector<VkVertexInputBindingDescription> bindingDescriptions{};
    std::vector<VkVertexInputAttributeDescription> attributeDescriptions{};
    VkPipelineViewportStateCreateInfo viewportInfo{};
    VkPipelineInputAssemblyStateCreateInfo inputAssemblyInfo{};
    VkPipelineRasterizationStateCreateInfo rasterizationInfo{};
    VkPipelineMultisampleStateCreateInfo multisampleInfo{};
    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachments{};
    VkPipelineColorBlendStateCreateInfo colorBlendInfo{};
    VkPipelineDepthStencilStateCreateInfo depthStencilInfo{};
    std::vector<VkDynamicState> dynamicStateEnables{};
    VkPipelineDynamicStateCreateInfo dynamicStateInfo{};
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    uint32_t subpass = 0;
};

class Pipeline {
public:
    Pipeline(VulkanContext& context, const std::string& vertShaderPath, const std::string& fragShaderPath,
             const PipelineConfigInfo& configInfo);
    ~Pipeline();

    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    void bind(VkCommandBuffer commandBuffer);

    static void defaultPipelineConfigInfo(PipelineConfigInfo& configInfo);
    static void enableAlphaBlending(PipelineConfigInfo& configInfo);

    VkPipeline getPipeline() const { return m_graphicsPipeline; }

    static std::vector<char> readFile(const std::string& filepath);

private:
    void createGraphicsPipeline(const std::string& vertShaderPath, const std::string& fragShaderPath,
                                 const PipelineConfigInfo& configInfo);
    VkShaderModule createShaderModule(const std::vector<char>& code);

    VulkanContext& m_context;
    VkPipeline m_graphicsPipeline = VK_NULL_HANDLE;
    VkShaderModule m_vertShaderModule = VK_NULL_HANDLE;
    VkShaderModule m_fragShaderModule = VK_NULL_HANDLE;
};

class ComputePipeline {
public:
    ComputePipeline(VulkanContext& context, const std::string& compShaderPath, VkPipelineLayout layout);
    ~ComputePipeline();

    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;

    void bind(VkCommandBuffer commandBuffer);
    VkPipeline getPipeline() const { return m_computePipeline; }

private:
    VulkanContext& m_context;
    VkPipeline m_computePipeline = VK_NULL_HANDLE;
    VkShaderModule m_compShaderModule = VK_NULL_HANDLE;
};

} // namespace vkgltf
