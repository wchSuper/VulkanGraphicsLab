#pragma once

#include "Core/Common.h"

#include <vector>

namespace vkgltf {

struct VoxelTriangle {
    glm::vec3 a{0.0f};
    glm::vec3 b{0.0f};
    glm::vec3 c{0.0f};
};

struct VoxelizationResult {
    glm::vec3 boundsMin{0.0f};
    glm::vec3 boundsMax{0.0f};
    glm::ivec3 resolution{0};
    glm::vec3 voxelSize{0.0f};
    std::vector<glm::vec3> centers;
};

VoxelizationResult voxelizeSolid(const std::vector<VoxelTriangle>& triangles, const glm::ivec3& resolution);

VoxelizationResult voxelizeSolid(const std::vector<VoxelTriangle>& triangles, float voxelCellSize);

} // namespace vkgltf
