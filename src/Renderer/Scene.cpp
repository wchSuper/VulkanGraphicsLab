#include "Renderer/Scene.h"

namespace vkgltf {

Scene::Scene(VulkanContext& context) : m_context(context) {
    // Add main directional light (sun)
    Light sunLight;
    sunLight.type = Light::Type::Directional;
    sunLight.direction = glm::normalize(glm::vec3(-0.5f, -1.0f, -0.3f));
    sunLight.color = glm::vec3(1.0f, 0.95f, 0.9f);
    sunLight.intensity = 5.0f;
    m_lights.push_back(sunLight);
}

Model* Scene::loadModel(const std::string& filepath) {
    auto model = Model::loadFromFile(m_context, filepath);
    model->setNaniteLikeEnabled(m_naniteLikeEnabled);
    model->setNaniteLikePixelErrorBudget(m_naniteLikePixelErrorBudget);
    model->setNaniteLikeLodDistanceFloorScale(m_naniteLikeLodDistanceFloorScale);
    model->setNaniteLikeForcedLodLevel(m_naniteLikeForcedLodLevel);
    Model* ptr = model.get();
    m_models.push_back(std::move(model));
    m_modelPointerCacheDirty = true;
    return ptr;
}

Model* Scene::addModel(std::unique_ptr<Model> model) {
    if (!model) return nullptr;
    model->setNaniteLikeEnabled(m_naniteLikeEnabled);
    model->setNaniteLikePixelErrorBudget(m_naniteLikePixelErrorBudget);
    model->setNaniteLikeLodDistanceFloorScale(m_naniteLikeLodDistanceFloorScale);
    model->setNaniteLikeForcedLodLevel(m_naniteLikeForcedLodLevel);
    Model* ptr = model.get();
    m_models.push_back(std::move(model));
    m_modelPointerCacheDirty = true;
    return ptr;
}

void Scene::removeModel(size_t index) {
    if (index < m_models.size()) {
        m_models.erase(m_models.begin() + index);
        m_modelPointerCacheDirty = true;
    }
}

void Scene::clearModels() {
    m_models.clear();
    m_modelPointerCache.clear();
    m_modelPointerCacheDirty = false;
}

void Scene::addLight(const Light& light) {
    if (m_lights.size() < 8) {
        m_lights.push_back(light);
    }
}

void Scene::removeLight(size_t index) {
    if (index < m_lights.size()) {
        m_lights.erase(m_lights.begin() + index);
    }
}

void Scene::clearLights() {
    m_lights.clear();
}

void Scene::update(float deltaTime) {
    for (auto& model : m_models) {
        model->updateTransforms();
    }

    if (!m_naniteLikeProgressiveBuildEnabled) {
        return;
    }

    for (auto& model : m_models) {
        if (model && model->buildNextNaniteLikeLodMesh()) {
            break;
        }
    }
}

void Scene::setNaniteLikeEnabled(bool enabled) {
    m_naniteLikeEnabled = enabled;
    for (auto& model : m_models) {
        if (model) {
            model->setNaniteLikeEnabled(enabled);
        }
    }
}

void Scene::setNaniteLikePixelErrorBudget(float budget) {
    m_naniteLikePixelErrorBudget = std::max(0.05f, budget);
    for (auto& model : m_models) {
        if (model) {
            model->setNaniteLikePixelErrorBudget(m_naniteLikePixelErrorBudget);
        }
    }
}

void Scene::setNaniteLikeLodDistanceFloorScale(float scale) {
    m_naniteLikeLodDistanceFloorScale = std::clamp(scale, 0.0f, 1.0f);
    for (auto& model : m_models) {
        if (model) {
            model->setNaniteLikeLodDistanceFloorScale(m_naniteLikeLodDistanceFloorScale);
        }
    }
}

void Scene::setNaniteLikeForcedLodLevel(int32_t lodLevel) {
    m_naniteLikeForcedLodLevel = std::clamp(lodLevel, -1, 8);
    for (auto& model : m_models) {
        if (model) {
            model->setNaniteLikeForcedLodLevel(m_naniteLikeForcedLodLevel);
        }
    }
}

void Scene::forceRebuildNaniteLikeLods() {
    for (auto& model : m_models) {
        if (model) {
            model->forceRebuildNaniteLikeLods();
        }
    }
}

NaniteLikeSceneStats Scene::getNaniteLikeStats() const {
    NaniteLikeSceneStats stats{};
    stats.modelCount = static_cast<uint32_t>(m_models.size());
    for (const auto& model : m_models) {
        if (!model) {
            continue;
        }

        const NaniteLikeDrawStats& drawStats = model->getNaniteLikeDrawStats();
        stats.runtimeRenderedMeshCount += drawStats.renderedMeshCount;
        stats.runtimeRenderedLodMeshCount += drawStats.renderedLodMeshCount;
        stats.runtimeCandidateClusterCount += drawStats.candidateClusterCount;
        stats.runtimeSubmittedClusterCount += drawStats.submittedClusterCount;
        stats.runtimeCulledClusterCount += drawStats.culledClusterCount;
        stats.runtimeIndirectBatchCount += drawStats.indirectBatchCount;
        stats.runtimeGpuDrivenBatchCount += drawStats.gpuDrivenBatchCount;
        stats.runtimeIndirectCommandSlotCount += drawStats.indirectCommandSlotCount;
        stats.runtimeOriginalIndexCount += drawStats.originalIndexCount;
        stats.runtimeSelectedIndexCount += drawStats.selectedIndexCount;
        if (drawStats.maxSelectedLodLevel > stats.runtimeMaxSelectedLodLevel) {
            stats.runtimeMaxSelectedLodLevel = drawStats.maxSelectedLodLevel;
        }

        for (const auto& mesh : model->getMeshes()) {
            if (!mesh) {
                continue;
            }

            stats.meshCount++;
            stats.originalIndexCount += mesh->getIndexCount();
            stats.lowestLodIndexCount += mesh->getLowestNaniteLikeLodIndexCount();
            if (mesh->isNaniteLikeLodBuildAttempted()) {
                stats.attemptedMeshCount++;
            }
            if (mesh->isNaniteLikeLodBuildNotEligible()) {
                stats.notEligibleMeshCount++;
            }
            stats.rejectedEmptyCount += mesh->getNaniteLikeRejectedEmptyCount();
            stats.rejectedTooSmallCount += mesh->getNaniteLikeRejectedTooSmallCount();
            stats.rejectedNoReductionCount += mesh->getNaniteLikeRejectedNoReductionCount();
            if (!mesh->getNaniteLikeBuildMessage().empty()) {
                stats.lastBuildMessage = mesh->getNaniteLikeBuildMessage();
            }
            if (mesh->hasNaniteLikeLods()) {
                stats.lodMeshCount++;
            }
        }
    }

    return stats;
}

const std::vector<Model*>& Scene::getModelPointers() const {
    if (m_modelPointerCacheDirty) {
        m_modelPointerCache.clear();
        m_modelPointerCache.reserve(m_models.size());
        for (const auto& model : m_models) {
            m_modelPointerCache.push_back(model.get());
        }
        m_modelPointerCacheDirty = false;
    }
    return m_modelPointerCache;
}

LightsUBO Scene::getLightsUBO() const {
    LightsUBO ubo{};
    ubo.numLights = static_cast<int>(std::min(m_lights.size(), size_t(8)));

    for (size_t i = 0; i < ubo.numLights; i++) {
        const auto& light = m_lights[i];
        ubo.lights[i].position = glm::vec4(light.position, 1.0f);
        ubo.lights[i].color = glm::vec4(light.color, 1.0f);
        ubo.lights[i].direction = glm::vec4(light.direction, 0.0f);
        ubo.lights[i].intensity = light.intensity;
        ubo.lights[i].range = light.range;
        ubo.lights[i].innerConeAngle = light.innerConeAngle;
        ubo.lights[i].outerConeAngle = light.outerConeAngle;
        ubo.lights[i].type = static_cast<int>(light.type);
    }

    // Carry the scene-wide ambient color in the previously-unused padding slot.
    // The PBR shader reads this as a cheap fill light, so surfaces don't go
    // fully black when IBL is turned off.
    ubo.padding = m_ambientLight;

    return ubo;
}

BoundingBox Scene::getSceneBoundingBox() const {
    BoundingBox sceneBounds;
    for (const auto& model : m_models) {
        sceneBounds.extend(model->getBoundingBox());
    }
    return sceneBounds;
}

} // namespace vkgltf
