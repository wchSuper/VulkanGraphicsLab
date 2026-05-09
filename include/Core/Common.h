#pragma once

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/hash.hpp>
#include <glm/gtx/quaternion.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vkgltf {

constexpr uint32_t MAX_FRAMES_IN_FLIGHT = 3;

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 texCoord;
    glm::vec4 tangent;
    glm::vec4 color;

    static VkVertexInputBindingDescription getBindingDescription() {
        VkVertexInputBindingDescription bindingDescription{};
        bindingDescription.binding = 0;
        bindingDescription.stride = sizeof(Vertex);
        bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        return bindingDescription;
    }

    static std::array<VkVertexInputAttributeDescription, 5> getAttributeDescriptions() {
        std::array<VkVertexInputAttributeDescription, 5> attributeDescriptions{};

        attributeDescriptions[0].binding = 0;
        attributeDescriptions[0].location = 0;
        attributeDescriptions[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        attributeDescriptions[0].offset = offsetof(Vertex, position);

        attributeDescriptions[1].binding = 0;
        attributeDescriptions[1].location = 1;
        attributeDescriptions[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        attributeDescriptions[1].offset = offsetof(Vertex, normal);

        attributeDescriptions[2].binding = 0;
        attributeDescriptions[2].location = 2;
        attributeDescriptions[2].format = VK_FORMAT_R32G32_SFLOAT;
        attributeDescriptions[2].offset = offsetof(Vertex, texCoord);

        attributeDescriptions[3].binding = 0;
        attributeDescriptions[3].location = 3;
        attributeDescriptions[3].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attributeDescriptions[3].offset = offsetof(Vertex, tangent);

        attributeDescriptions[4].binding = 0;
        attributeDescriptions[4].location = 4;
        attributeDescriptions[4].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attributeDescriptions[4].offset = offsetof(Vertex, color);

        return attributeDescriptions;
    }

    bool operator==(const Vertex& other) const {
        return position == other.position && normal == other.normal && 
               texCoord == other.texCoord && tangent == other.tangent && color == other.color;
    }
};

struct UniformBufferObject {
    alignas(16) glm::mat4 model;
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
    alignas(16) glm::mat4 normalMatrix;
    alignas(16) glm::mat4 mirrorViewProj;
    alignas(16) glm::vec3 cameraPos;
    // Single IBL toggle. 1 = IBL + direct lights, 0 = direct lights only.
    alignas(4) float enableIBL;
    alignas(16) glm::vec4 mirrorParams;
    alignas(16) glm::vec4 mirrorClipPlane;
};

struct PBRMaterialUBO {
    alignas(16) glm::vec4 baseColorFactor;
    alignas(4) float metallicFactor;
    alignas(4) float roughnessFactor;
    alignas(4) float normalScale;
    alignas(4) float occlusionStrength;
    alignas(16) glm::vec3 emissiveFactor;
    alignas(4) float alphaCutoff;
    alignas(4) int hasBaseColorTexture;
    alignas(4) int hasMetallicRoughnessTexture;
    alignas(4) int hasNormalTexture;
    alignas(4) int hasOcclusionTexture;
    alignas(4) int hasEmissiveTexture;
    alignas(4) int alphaMode;
    alignas(4) int materialModel;
    alignas(4) int materialSemantic;
    alignas(4) float ior;
    alignas(4) float transmissionFactor;
    alignas(4) float thickness;
    alignas(16) glm::vec3 attenuationColor;
    alignas(4) float attenuationDistance;
    alignas(4) float refractionStrength;
    alignas(16) glm::vec3 padding;
};

struct LightData {
    alignas(16) glm::vec4 position;
    alignas(16) glm::vec4 color;
    alignas(16) glm::vec4 direction;
    alignas(4) float intensity;
    alignas(4) float range;
    alignas(4) float innerConeAngle;
    alignas(4) float outerConeAngle;
    alignas(4) int type; // 0: directional, 1: point, 2: spot
    // std140: next member has 16-byte alignment, so pad to 16 and keep struct stride compatible with GLSL
    alignas(16) glm::vec3 padding;
};

struct LightsUBO {
    LightData lights[8];
    alignas(4) int numLights;
    // Match GLSL: vec3 padding (base alignment 16)
    alignas(16) glm::vec3 padding;
};

#define VK_CHECK(result)                                           \
    do {                                                           \
        VkResult res = (result);                                   \
        if (res != VK_SUCCESS) {                                   \
            std::cerr << "Vulkan error: " << res << " at "         \
                      << __FILE__ << ":" << __LINE__ << std::endl; \
            throw std::runtime_error("Vulkan error");              \
        }                                                          \
    } while (0)

} // namespace vkgltf

namespace std {
template <>
struct hash<vkgltf::Vertex> {
    size_t operator()(vkgltf::Vertex const& vertex) const {
        return ((hash<glm::vec3>()(vertex.position) ^
                (hash<glm::vec3>()(vertex.normal) << 1)) >> 1) ^
               (hash<glm::vec2>()(vertex.texCoord) << 1);
    }
};
} // namespace std
