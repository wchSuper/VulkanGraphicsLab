#pragma once

#include "Core/Common.h"
#include "Core/VulkanContext.h"
#include "Core/Buffer.h"
#include "Core/Image.h"
#include "Renderer/Camera.h"

namespace vkgltf {

struct RTSphere {
    alignas(16) glm::vec3 center;
    alignas(4) float radius;
    alignas(16) glm::vec3 albedo;
    alignas(4) float metallic;
    alignas(16) glm::vec3 emission;
    alignas(4) float roughness;
};

struct RTPlane {
    alignas(16) glm::vec3 normal;
    alignas(4) float distance;
    alignas(16) glm::vec3 albedo;
    alignas(4) float metallic;
};

struct RTCameraUBO {
    alignas(16) glm::mat4 viewInverse;
    alignas(16) glm::mat4 projInverse;
    alignas(16) glm::vec3 cameraPos;
    alignas(4) float time;
};

struct RTSceneUBO {
    RTSphere spheres[16];
    RTPlane planes[4];
    alignas(4) int numSpheres;
    alignas(4) int numPlanes;
    alignas(4) int maxBounces;
    alignas(4) int samplesPerPixel;
    alignas(16) glm::vec3 sunDirection;
    alignas(4) float sunIntensity;
    alignas(16) glm::vec3 skyColorZenith;
    alignas(4) float pad1;
    alignas(16) glm::vec3 skyColorHorizon;
    alignas(4) float pad2;
};

class RayTracingCompute {
public:
    RayTracingCompute(VulkanContext& context, uint32_t width, uint32_t height, VkRenderPass renderPass,
                      VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT);
    ~RayTracingCompute();

    RayTracingCompute(const RayTracingCompute&) = delete;
    RayTracingCompute& operator=(const RayTracingCompute&) = delete;

    void resize(uint32_t width, uint32_t height, VkRenderPass renderPass,
                VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT);
    void render(VkCommandBuffer commandBuffer, const Camera& camera);
    void renderToScreen(VkCommandBuffer commandBuffer);
    
    void setMaxBounces(int bounces) { m_sceneData.maxBounces = bounces; }
    void setSamplesPerPixel(int samples) { m_sceneData.samplesPerPixel = samples; }
    void setSunDirection(const glm::vec3& dir) { m_sceneData.sunDirection = dir; }
    void setSunIntensity(float intensity) { m_sceneData.sunIntensity = intensity; }
    
    void clearScene();
    void addSphere(const glm::vec3& center, float radius, const glm::vec3& albedo, 
                   float metallic = 0.0f, float roughness = 0.5f, const glm::vec3& emission = glm::vec3(0.0f));
    void addPlane(const glm::vec3& normal, float distance, const glm::vec3& albedo, float metallic = 0.0f);
    
    void setupDefaultScene();

private:
    void createStorageImage();
    void createDescriptorSets();
    void createComputePipeline();
    void createFullscreenPipeline(VkRenderPass renderPass);
    void updateDescriptorSets();

    VulkanContext& m_context;
    uint32_t m_width;
    uint32_t m_height;
    VkSampleCountFlagBits m_msaaSamples = VK_SAMPLE_COUNT_1_BIT;
    VkRenderPass m_fullscreenRenderPass = VK_NULL_HANDLE;

    // Storage image for ray tracing output
    std::unique_ptr<Image> m_storageImage;
    VkImageView m_storageImageView = VK_NULL_HANDLE;
    VkSampler m_sampler = VK_NULL_HANDLE;

    // Uniform buffers
    std::unique_ptr<Buffer> m_cameraBuffer;
    std::unique_ptr<Buffer> m_sceneBuffer;

    // Compute pipeline
    VkDescriptorSetLayout m_computeDescriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet m_computeDescriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout m_computePipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_computePipeline = VK_NULL_HANDLE;

    // Fullscreen pipeline for displaying result
    VkDescriptorSetLayout m_fullscreenDescriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_fullscreenDescriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout m_fullscreenPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_fullscreenPipeline = VK_NULL_HANDLE;

    // Scene data
    RTSceneUBO m_sceneData{};
    float m_time = 0.0f;
};

} // namespace vkgltf
