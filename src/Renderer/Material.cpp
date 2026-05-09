#include "Renderer/Material.h"

#include <algorithm>
#include <cctype>

namespace vkgltf {

namespace {
std::string normalizedMaterialText(const PBRMaterial& material) {
    std::string text = material.semantic + " " + material.name;
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}
}

MaterialSemantic classifyMaterialSemantic(const PBRMaterial& material) {
    const std::string text = normalizedMaterialText(material);

    const bool mirrorFrame = text.find("mirror_frame") != std::string::npos ||
                             text.find("frame") != std::string::npos ||
                             text.find("remas") != std::string::npos;
    if (!mirrorFrame && (text.find("mirror") != std::string::npos || text.find("veidrod") != std::string::npos)) {
        return MaterialSemantic::Mirror;
    }
    if (text.find("lamp") != std::string::npos || text.find("light") != std::string::npos ||
        text.find("emissive") != std::string::npos || text.find("led") != std::string::npos ||
        text.find("halsviesa") != std::string::npos) {
        return MaterialSemantic::Light;
    }
    if (text.find("chrome") != std::string::npos || text.find("cromas") != std::string::npos ||
        text.find("metal") != std::string::npos || text.find("rankena") != std::string::npos ||
        text.find("handle") != std::string::npos || text.find("sink_drain") != std::string::npos) {
        return MaterialSemantic::Metal;
    }
    if (text.find("floor") != std::string::npos || text.find("ground") != std::string::npos ||
        text.find("tile") != std::string::npos || text.find("grout") != std::string::npos ||
        text.find("plytele") != std::string::npos || text.find("siules") != std::string::npos ||
        text.find("wall") != std::string::npos || text.find("sienos") != std::string::npos) {
        return MaterialSemantic::Floor;
    }

    return MaterialSemantic::Default;
}

MaterialSystem::MaterialSystem(VulkanContext& context, DescriptorPool& descriptorPool)
    : m_context(context), m_descriptorPool(descriptorPool) {
    createDefaultTextures();
    createDescriptorSetLayout();
}

MaterialSystem::~MaterialSystem() {}

void MaterialSystem::createDefaultTextures() {
    // Create default white texture (1x1 white pixel)
    unsigned char whitePixel[] = {255, 255, 255, 255};
    m_defaultWhiteTexture = Image::createTextureImageFromMemory(m_context, whitePixel, 1, 1, 4, false);

    // Create default normal texture (1x1 normal pointing up)
    unsigned char normalPixel[] = {128, 128, 255, 255};
    m_defaultNormalTexture = Image::createTextureImageFromMemoryWithFormat(m_context, normalPixel, 1, 1, 4, VK_FORMAT_R8G8B8A8_UNORM, false);

    // Create default black texture
    unsigned char blackPixel[] = {0, 0, 0, 255};
    m_defaultBlackTexture = Image::createTextureImageFromMemory(m_context, blackPixel, 1, 1, 4, false);

    // Create default sampler
    m_defaultSampler = std::make_shared<Sampler>(m_context);
}

void MaterialSystem::createDescriptorSetLayout() {
    m_materialDescriptorSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // baseColor
        .addBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // metallicRoughness
        .addBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // normal
        .addBinding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // occlusion
        .addBinding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT) // emissive
        .build();
}

void MaterialSystem::createMaterialDescriptorSet(PBRMaterial& material) {
    // Create uniform buffer for material
    auto uniformBuffer = Buffer::createUniformBuffer(m_context, sizeof(PBRMaterialUBO));

    PBRMaterialUBO ubo{};
    ubo.baseColorFactor = material.baseColorFactor;
    ubo.metallicFactor = material.metallicFactor;
    ubo.roughnessFactor = material.roughnessFactor;
    ubo.normalScale = material.normalScale;
    ubo.occlusionStrength = material.occlusionStrength;
    ubo.emissiveFactor = material.emissiveFactor;
    ubo.alphaCutoff = material.alphaCutoff;
    ubo.hasBaseColorTexture = material.baseColorTexture ? 1 : 0;
    ubo.hasMetallicRoughnessTexture = material.metallicRoughnessTexture ? 1 : 0;
    ubo.hasNormalTexture = material.normalTexture ? 1 : 0;
    ubo.hasOcclusionTexture = material.occlusionTexture ? 1 : 0;
    ubo.hasEmissiveTexture = material.emissiveTexture ? 1 : 0;
    ubo.alphaMode = static_cast<int>(material.alphaMode);
    ubo.materialModel = static_cast<int>(material.materialModel);
    ubo.materialSemantic = static_cast<int>(classifyMaterialSemantic(material));
    ubo.ior = material.ior;
    ubo.transmissionFactor = material.transmissionFactor;
    ubo.thickness = material.thickness;
    ubo.attenuationColor = material.attenuationColor;
    ubo.attenuationDistance = material.attenuationDistance;
    ubo.refractionStrength = material.refractionStrength;

    uniformBuffer->map();
    uniformBuffer->copyTo(&ubo, sizeof(ubo));
    uniformBuffer->unmap();
    m_materialUniformBuffers.push_back(std::move(uniformBuffer));

    // Set up samplers
    if (!material.baseColorSampler) material.baseColorSampler = m_defaultSampler;
    if (!material.metallicRoughnessSampler) material.metallicRoughnessSampler = m_defaultSampler;
    if (!material.normalSampler) material.normalSampler = m_defaultSampler;
    if (!material.occlusionSampler) material.occlusionSampler = m_defaultSampler;
    if (!material.emissiveSampler) material.emissiveSampler = m_defaultSampler;

    VkDescriptorSet descriptorSet;
    
    VkDescriptorBufferInfo bufferInfo{};
    bufferInfo.buffer = m_materialUniformBuffers.back()->getBuffer();
    bufferInfo.offset = 0;
    bufferInfo.range = sizeof(PBRMaterialUBO);

    auto getImageInfo = [&](std::shared_ptr<Image> tex, std::shared_ptr<Image> defaultTex, 
                            std::shared_ptr<Sampler> sampler) -> VkDescriptorImageInfo {
        VkDescriptorImageInfo imageInfo{};
        imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imageInfo.imageView = tex ? tex->getImageView() : defaultTex->getImageView();
        imageInfo.sampler = sampler->getSampler();
        return imageInfo;
    };

    VkDescriptorImageInfo baseColorInfo = getImageInfo(material.baseColorTexture, m_defaultWhiteTexture, material.baseColorSampler);
    VkDescriptorImageInfo metallicRoughnessInfo = getImageInfo(material.metallicRoughnessTexture, m_defaultWhiteTexture, material.metallicRoughnessSampler);
    VkDescriptorImageInfo normalInfo = getImageInfo(material.normalTexture, m_defaultNormalTexture, material.normalSampler);
    VkDescriptorImageInfo occlusionInfo = getImageInfo(material.occlusionTexture, m_defaultWhiteTexture, material.occlusionSampler);
    VkDescriptorImageInfo emissiveInfo = getImageInfo(material.emissiveTexture, m_defaultBlackTexture, material.emissiveSampler);

    DescriptorWriter(*m_materialDescriptorSetLayout, m_descriptorPool)
        .writeBuffer(0, &bufferInfo)
        .writeImage(1, &baseColorInfo)
        .writeImage(2, &metallicRoughnessInfo)
        .writeImage(3, &normalInfo)
        .writeImage(4, &occlusionInfo)
        .writeImage(5, &emissiveInfo)
        .build(descriptorSet);

    m_descriptorSets.push_back(descriptorSet);
    m_materialToIndex[&material] = m_descriptorSets.size() - 1;
}

VkDescriptorSet MaterialSystem::getOrCreateDescriptorSet(PBRMaterial& material) {
    auto it = m_materialToIndex.find(&material);
    if (it != m_materialToIndex.end()) {
        const size_t idx = it->second;
        if (idx < m_descriptorSets.size()) {
            return m_descriptorSets[idx];
        }
    }

    createMaterialDescriptorSet(material);
    return m_descriptorSets.back();
}

void MaterialSystem::updateMaterialDescriptorSet(PBRMaterial& material, VkDescriptorSet descriptorSet) {
    vkDeviceWaitIdle(m_context.getDevice());

    size_t index = static_cast<size_t>(-1);
    auto it = m_materialToIndex.find(&material);
    if (it != m_materialToIndex.end()) {
        index = it->second;
    } else {
        for (size_t i = 0; i < m_descriptorSets.size(); i++) {
            if (m_descriptorSets[i] == descriptorSet) {
                index = i;
                break;
            }
        }
    }
    if (index == static_cast<size_t>(-1) || index >= m_descriptorSets.size()) {
        createMaterialDescriptorSet(material);
        return;
    }

    PBRMaterialUBO ubo{};
    ubo.baseColorFactor = material.baseColorFactor;
    ubo.metallicFactor = material.metallicFactor;
    ubo.roughnessFactor = material.roughnessFactor;
    ubo.normalScale = material.normalScale;
    ubo.occlusionStrength = material.occlusionStrength;
    ubo.emissiveFactor = material.emissiveFactor;
    ubo.alphaCutoff = material.alphaCutoff;
    ubo.hasBaseColorTexture = material.baseColorTexture ? 1 : 0;
    ubo.hasMetallicRoughnessTexture = material.metallicRoughnessTexture ? 1 : 0;
    ubo.hasNormalTexture = material.normalTexture ? 1 : 0;
    ubo.hasOcclusionTexture = material.occlusionTexture ? 1 : 0;
    ubo.hasEmissiveTexture = material.emissiveTexture ? 1 : 0;
    ubo.alphaMode = static_cast<int>(material.alphaMode);
    ubo.materialModel = static_cast<int>(material.materialModel);
    ubo.materialSemantic = static_cast<int>(classifyMaterialSemantic(material));
    ubo.ior = material.ior;
    ubo.transmissionFactor = material.transmissionFactor;
    ubo.thickness = material.thickness;
    ubo.attenuationColor = material.attenuationColor;
    ubo.attenuationDistance = material.attenuationDistance;
    ubo.refractionStrength = material.refractionStrength;

    auto uniformBuffer = Buffer::createUniformBuffer(m_context, sizeof(PBRMaterialUBO));
    uniformBuffer->map();
    uniformBuffer->copyTo(&ubo, sizeof(ubo));
    uniformBuffer->unmap();

    if (!material.baseColorSampler) material.baseColorSampler = m_defaultSampler;
    if (!material.metallicRoughnessSampler) material.metallicRoughnessSampler = m_defaultSampler;
    if (!material.normalSampler) material.normalSampler = m_defaultSampler;
    if (!material.occlusionSampler) material.occlusionSampler = m_defaultSampler;
    if (!material.emissiveSampler) material.emissiveSampler = m_defaultSampler;

    VkDescriptorBufferInfo bufferInfo{};
    bufferInfo.buffer = uniformBuffer->getBuffer();
    bufferInfo.offset = 0;
    bufferInfo.range = sizeof(PBRMaterialUBO);

    auto getImageInfo = [&](std::shared_ptr<Image> tex, std::shared_ptr<Image> defaultTex,
                            std::shared_ptr<Sampler> sampler) -> VkDescriptorImageInfo {
        VkDescriptorImageInfo imageInfo{};
        imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imageInfo.imageView = tex ? tex->getImageView() : defaultTex->getImageView();
        imageInfo.sampler = sampler->getSampler();
        return imageInfo;
    };

    VkDescriptorImageInfo baseColorInfo = getImageInfo(material.baseColorTexture, m_defaultWhiteTexture, material.baseColorSampler);
    VkDescriptorImageInfo metallicRoughnessInfo = getImageInfo(material.metallicRoughnessTexture, m_defaultWhiteTexture, material.metallicRoughnessSampler);
    VkDescriptorImageInfo normalInfo = getImageInfo(material.normalTexture, m_defaultNormalTexture, material.normalSampler);
    VkDescriptorImageInfo occlusionInfo = getImageInfo(material.occlusionTexture, m_defaultWhiteTexture, material.occlusionSampler);
    VkDescriptorImageInfo emissiveInfo = getImageInfo(material.emissiveTexture, m_defaultBlackTexture, material.emissiveSampler);

    VkDescriptorSet newDescriptorSet = VK_NULL_HANDLE;
    const bool built = DescriptorWriter(*m_materialDescriptorSetLayout, m_descriptorPool)
                           .writeBuffer(0, &bufferInfo)
                           .writeImage(1, &baseColorInfo)
                           .writeImage(2, &metallicRoughnessInfo)
                           .writeImage(3, &normalInfo)
                           .writeImage(4, &occlusionInfo)
                           .writeImage(5, &emissiveInfo)
                           .build(newDescriptorSet);
    if (!built || newDescriptorSet == VK_NULL_HANDLE) {
        return;
    }

    if (m_descriptorSets[index] != VK_NULL_HANDLE) {
        std::vector<VkDescriptorSet> oldDescriptorSets{m_descriptorSets[index]};
        vkFreeDescriptorSets(m_context.getDevice(), m_descriptorPool.getPool(),
                             static_cast<uint32_t>(oldDescriptorSets.size()), oldDescriptorSets.data());
    }
    m_descriptorSets[index] = newDescriptorSet;
    if (index >= m_materialUniformBuffers.size()) {
        m_materialUniformBuffers.resize(index + 1);
    }
    m_materialUniformBuffers[index] = std::move(uniformBuffer);
    m_materialToIndex[&material] = index;
}

void MaterialSystem::clearMaterials() {
    // Wait for GPU to finish using these resources
    vkDeviceWaitIdle(m_context.getDevice());
    
    // Free descriptor sets
    if (!m_descriptorSets.empty()) {
        vkFreeDescriptorSets(m_context.getDevice(), m_descriptorPool.getPool(), 
                            static_cast<uint32_t>(m_descriptorSets.size()), m_descriptorSets.data());
        m_descriptorSets.clear();
    }
    
    // Clear uniform buffers
    m_materialUniformBuffers.clear();
    m_materialToIndex.clear();
}

} // namespace vkgltf
