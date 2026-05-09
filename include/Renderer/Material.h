#pragma once

#include "Core/Common.h"
#include "Core/Image.h"
#include "Core/Buffer.h"
#include "Core/Descriptors.h"

namespace vkgltf {

enum class AlphaMode {
    Opaque = 0,
    Mask = 1,
    Blend = 2
};

enum class MaterialModel {
    Standard = 0,
    Glass = 1
};

enum class MaterialSemantic {
    Default = 0,
    Light = 1,
    Floor = 2,
    Mirror = 3,
    Metal = 4
};

struct PBRMaterial {
    std::string name;
    std::string semantic;

    glm::vec4 baseColorFactor{1.0f};
    float metallicFactor = 0.0f;  // Default to non-metallic
    float roughnessFactor = 0.5f; // Default medium roughness
    float normalScale = 1.0f;
    float occlusionStrength = 1.0f;
    glm::vec3 emissiveFactor{0.0f};
    float alphaCutoff = 0.5f;
    AlphaMode alphaMode = AlphaMode::Opaque;
    bool doubleSided = false;

    MaterialModel materialModel = MaterialModel::Standard;
    float ior = 1.5f;
    float transmissionFactor = 0.0f;
    float thickness = 1.0f;
    glm::vec3 attenuationColor{1.0f};
    float attenuationDistance = 1.0f;
    float refractionStrength = 0.02f;

    std::shared_ptr<Image> baseColorTexture;
    std::shared_ptr<Image> metallicRoughnessTexture;
    std::shared_ptr<Image> normalTexture;
    std::shared_ptr<Image> occlusionTexture;
    std::shared_ptr<Image> emissiveTexture;

    std::shared_ptr<Sampler> baseColorSampler;
    std::shared_ptr<Sampler> metallicRoughnessSampler;
    std::shared_ptr<Sampler> normalSampler;
    std::shared_ptr<Sampler> occlusionSampler;
    std::shared_ptr<Sampler> emissiveSampler;
};

MaterialSemantic classifyMaterialSemantic(const PBRMaterial& material);

class MaterialSystem {
public:
    MaterialSystem(VulkanContext& context, DescriptorPool& descriptorPool);
    ~MaterialSystem();

    MaterialSystem(const MaterialSystem&) = delete;
    MaterialSystem& operator=(const MaterialSystem&) = delete;

    void createMaterialDescriptorSet(PBRMaterial& material);
    VkDescriptorSet getOrCreateDescriptorSet(PBRMaterial& material);
    void updateMaterialDescriptorSet(PBRMaterial& material, VkDescriptorSet descriptorSet);

    DescriptorSetLayout& getMaterialDescriptorSetLayout() { return *m_materialDescriptorSetLayout; }
    VkDescriptorSet getDescriptorSet(size_t index) const { return m_descriptorSets[index]; }
    size_t getMaterialCount() const { return m_descriptorSets.size(); }
    void clearMaterials();

    std::shared_ptr<Image> getDefaultWhiteTexture() const { return m_defaultWhiteTexture; }
    std::shared_ptr<Image> getDefaultNormalTexture() const { return m_defaultNormalTexture; }
    std::shared_ptr<Image> getDefaultBlackTexture() const { return m_defaultBlackTexture; }
    std::shared_ptr<Sampler> getDefaultSampler() const { return m_defaultSampler; }

private:
    void createDefaultTextures();
    void createDescriptorSetLayout();

    VulkanContext& m_context;
    DescriptorPool& m_descriptorPool;

    std::unique_ptr<DescriptorSetLayout> m_materialDescriptorSetLayout;
    std::vector<VkDescriptorSet> m_descriptorSets;
    std::vector<std::unique_ptr<Buffer>> m_materialUniformBuffers;
    std::unordered_map<const PBRMaterial*, size_t> m_materialToIndex;

    std::shared_ptr<Image> m_defaultWhiteTexture;
    std::shared_ptr<Image> m_defaultNormalTexture;
    std::shared_ptr<Image> m_defaultBlackTexture;
    std::shared_ptr<Sampler> m_defaultSampler;
};

} // namespace vkgltf
