#pragma once

#include "Core/Common.h"
#include "Renderer/Voxelizer.h"

#include <atomic>
#include <vector>

namespace vkgltf {

struct SdfGenerationParams {
    glm::ivec3 resolution{64, 64, 64};
    int paddingVoxels = 1;
    bool signedDistance = false;

    bool clipBoundsEnabled = false;
    glm::vec3 clipBoundsMin{0.0f};
    glm::vec3 clipBoundsMax{0.0f};
};

struct SdfVolume {
    glm::vec3 meshBoundsMin{0.0f};
    glm::vec3 meshBoundsMax{0.0f};

    glm::vec3 gridBoundsMin{0.0f};
    glm::vec3 gridBoundsMax{0.0f};

    glm::ivec3 resolution{0};
    glm::vec3 cellSize{0.0f};
    int paddingVoxels = 0;
    bool signedDistance = false;

    std::vector<float> values;

    float minValue = 0.0f;
    float maxValue = 0.0f;
    uint64_t revision = 0;
    double buildTimeMs = 0.0;
};

SdfVolume generateSdfVolume(
    const std::vector<VoxelTriangle>& triangles,
    const SdfGenerationParams& params,
    std::atomic<uint64_t>* progressDone = nullptr
);

SdfVolume generateSdfVolumeFromVoxelCounts(
    const std::vector<uint32_t>& counts,
    const glm::vec3& meshBoundsMin,
    const glm::vec3& meshBoundsMax,
    const SdfGenerationParams& params
);

} // namespace vkgltf
