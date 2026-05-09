#include "Simulation/SimulationPipeline.h"

#include "Simulation/ClothSimulation.h"
#include "Simulation/FluidSimulation.h"

#include <cmath>

namespace vkgltf {

SimulationPipeline::SimulationPipeline(VulkanContext& context)
    : m_context(context) {
    m_cloth = std::make_unique<ClothSimulation>(m_context);
    m_fluid = std::make_unique<FluidSimulation>(m_context);
}

SimulationPipeline::~SimulationPipeline() = default;

void SimulationPipeline::update(float deltaTime) {
    if (!m_settings.enabled) {
        m_fluidAccumulator = 0.0f;
        m_fluidSubstepsThisFrame = 0;
        m_fluidDtThisFrame = 0.0f;
        return;
    }

    m_fluidSubstepsThisFrame = 0;
    m_fluidDtThisFrame = 0.0f;

    const float dtRaw = std::max(0.0f, deltaTime * m_settings.timeScale);
    const int substeps = std::max(1, m_settings.substeps);

    const float dtCloth = std::min(dtRaw, 1.0f / 30.0f);
    const float dtFluidFrame = std::min(dtRaw, 1.0f / 30.0f);

    const float dtFluidFixed = std::clamp(m_settings.fluidFixedDt, 1.0f / 2000.0f, 1.0f / 15.0f);
    constexpr int maxFluidTicksPerFrame = 1;

    switch (m_settings.type) {
        case SimulationType::Cloth:
            if (m_cloth) {
                m_cloth->update(dtCloth, substeps);
            }
            m_fluidAccumulator = 0.0f;
            break;
        case SimulationType::Fluid:
            if (m_fluid) {
                m_fluidAccumulator += dtFluidFrame;
                m_fluidAccumulator = std::min(m_fluidAccumulator, dtFluidFixed * static_cast<float>(maxFluidTicksPerFrame));

                const int fluidTicksWanted = static_cast<int>(m_fluidAccumulator / dtFluidFixed);
                const int fluidTicksThisFrame = std::min(fluidTicksWanted, maxFluidTicksPerFrame);
                if (fluidTicksThisFrame > 0) {
                    m_fluidAccumulator -= dtFluidFixed * static_cast<float>(fluidTicksThisFrame);
                }

                int effectiveFluidSubsteps = substeps;
                if (m_fluid->getSolverType() == FluidSolverType::PBF) {
                    const FluidParams& fp = m_fluid->getParams();
                    const float pr = std::max(1e-6f, fp.particleRadius);
                    constexpr float referencePbfParticleRadius = 0.008f;
                    if (pr < referencePbfParticleRadius) {
                        const float radiusRatio = std::clamp(referencePbfParticleRadius / pr, 1.0f, 8.0f);
                        const int targetSubsteps = std::clamp(static_cast<int>(std::ceil(radiusRatio)), 1, 8);
                        effectiveFluidSubsteps = std::max(effectiveFluidSubsteps, targetSubsteps);
                    }
                }

                const int substepsFluid = fluidTicksThisFrame * effectiveFluidSubsteps;
                const float dtFluidSim = dtFluidFixed * static_cast<float>(fluidTicksThisFrame);

                m_fluidSubstepsThisFrame = substepsFluid;
                m_fluidDtThisFrame = dtFluidSim;

                m_fluid->update(dtFluidSim, substepsFluid);
            }
            break;
        case SimulationType::None:
        default:
            m_fluidAccumulator = 0.0f;
            break;
    }
}

void SimulationPipeline::record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float deltaTime) {
    if (!m_settings.enabled) {
        return;
    }

    const float dtRaw = deltaTime * m_settings.timeScale;
    const int substeps = std::max(1, m_settings.substeps);

    const float dtCloth = std::min(dtRaw, 1.0f / 30.0f);

    switch (m_settings.type) {
        case SimulationType::Cloth:
            if (m_cloth) {
                m_cloth->record(commandBuffer, models, dtCloth, substeps);
            }
            break;
        case SimulationType::Fluid:
            if (m_fluid) {
                m_fluid->record(commandBuffer, m_fluidDtThisFrame, m_fluidSubstepsThisFrame);
            }
            break;
        case SimulationType::None:
        default:
            break;
    }
}

ClothSimulation& SimulationPipeline::cloth() {
    return *m_cloth;
}

const ClothSimulation& SimulationPipeline::cloth() const {
    return *m_cloth;
}

FluidSimulation& SimulationPipeline::fluid() {
    return *m_fluid;
}

const FluidSimulation& SimulationPipeline::fluid() const {
    return *m_fluid;
}

} // namespace vkgltf
