#pragma once

#include <cstdint>
#include <vector>

#include "Core/Common.h"
#include "Core/VulkanContext.h"

namespace vkgltf {

class Model;

enum class SimulationType {
    None = 0,
    Cloth = 1,
    Fluid = 2,
};

enum class ClothSolverType {
    PBD = 0,
    XPBD = 1,
    Implicit = 2,
    Spring = 3,
};

enum class FluidSolverType {
    PBF = 0,
    SPH = 1,
    MPM = 2,
    PCISPH = 3,
    FLIP = 4,
    MPM2 = 5,
};

struct SimulationSettings {
    bool enabled = false;
    SimulationType type = SimulationType::None;
    int substeps = 1;
    float timeScale = 1.0f;
    float fluidFixedDt = 1.0f / 240.0f;
};

struct ClothParams {
    int width = 32;
    int height = 32;
    float particleMass = 1.0f;
    float springStiffness = 200.0f;
    float damping = 0.01f;
    int solverIterations = 8;
    float implicitOmega = 0.8f;
    glm::vec3 gravity{0.0f, -9.81f, 0.0f};
    bool enableBounds = true;
    glm::vec3 boundsMin{-5.0f, -5.0f, -5.0f};
    glm::vec3 boundsMax{5.0f, 5.0f, 5.0f};
    float boundsFriction = 0.0f;

    bool enablePins = true;
    int pinCols = 0;
    int pinRows = 0;
    uint32_t pinsVersion = 1;
    std::vector<uint32_t> pins;

    bool enableSphere = false;
    bool sphereUseScene = true;
    glm::vec3 sphereCenter{0.0f, 0.5f, 0.0f};
    float sphereRadius = 0.5f;
    float sphereFriction = 0.1f;
    float sphereRestitution = 0.0f;
};

struct FluidParams {
    int maxParticles = 65536;
    float particleRadius = 0.008f;
    float restDensity = 1000.0f;
    float viscosity = 0.0f;
    int solverIterations = 2;
    glm::ivec3 flipGridResolution{64, 64, 64};
    glm::vec3 gravity{0.0f, -9.81f, 0.0f};
    glm::vec3 boundsMin{0.0f, 0.0f, 0.0f};
    glm::vec3 boundsMax{1.0f, 1.0f, 0.60f};

    int innerBoundsType = 0;
    int innerCylinderAxis = 1;
    glm::vec3 innerBoundsCenter{0.5f, 0.5f, 0.30f};
    float innerBoundsRadius = 0.5f;

    bool enableSurfaceTension = false;
    float surfaceTensionCoefficient = 0.01f;
    float surfaceTensionThreshold = 0.5f;

    bool autoMaxNeighbors = false;
    int maxNeighbors = 80;
    int maxNeighborsMax = 80;

    bool pbfInitialSpawnEnabled = true;
    bool pbfInitialSlowFill = false;
    float pbfInitialFillRate = 4000.0f;
    float pbfInitialEmitterRadius = 0.05f;
    float pbfInitialEmitterSpeed = 2.0f;
    float pbfInitialEmitterConeAngleDeg = 25.0f;
    glm::vec3 pbfInitialEmitterCenter = glm::vec3(0.5f, 0.1f, 0.5f);
    uint32_t pbfInitialSpawnVersion = 1u;

    bool emitterWaterColumn = false;
    int emitterWaterSide = 0;
    float emitterWaterRadius = 0.08f;
    float emitterWaterRate = 4000.0f;
    float emitterWaterSpeed = 2.0f;
    float emitterWaterCenterY = 0.6f;
    float emitterWaterCenterZ = 0.3f;

    bool enableFoam = false;
    float foamImpactThreshold = 1.5f;
    float foamDrag = 0.15f;
    float foamBuoyancy = 0.75f;
    float foamLifetime = 1.0f;
    float foamSpeedLimit = 1.0f;
    float foamNormalBoost = 1.5f;

    bool enableGhostParticles = false;
    bool showGhostParticles = false;
    int ghostLayers = 1;

    bool pbfSdfTwoWayCoupling = false;
    float pbfSdfCouplingStrength = 1.0f;
    float pbfSdfCouplingAngularStrength = 1.0f;
    float pbfSdfCouplingMaxParticleDeltaV = 10.0f;
    float pbfSdfCouplingMaxSolidDeltaV = 5.0f;
    float pbfSdfCouplingMaxSolidDeltaOmega = 10.0f;
    float pbfSdfCouplingSolidLinearDamping = 5.0f;
    float pbfSdfCouplingSolidAngularDamping = 5.0f;
    float pbfSdfCouplingMinSolidRotationDegPerFrame = 0.0f;
    float pbfSdfCouplingMaxSolidRotationDegPerFrame = 90.0f;
    bool pbfSdfKeepSolidsInBounds = true;

    bool pbfEnableTriangleColliders = false;
    float pbfTriangleColliderThickness = 0.002f;

    bool pbfTriangleTwoWayCoupling = false;
    float pbfTriangleCouplingStrength = 1.0f;
    float pbfTriangleCouplingAngularStrength = 1.0f;
    float pbfTriangleCouplingMaxParticleDeltaV = 10.0f;

    bool enableAnisotropicKernel = false;
    float anisotropicBaseRadiusScale = 2.5f;
    float anisotropicMaxRatio = 12.0f;
    float anisotropicMinScale = 0.08f;
    float anisotropicMaxScale = 2.0f;
    float anisotropicNeighborThreshold = 2.0f;

    float wcsphStiffness = 200.0f;
    float wcsphNearStiffness = 300.0f;
    float wcsphMaxA = 0.0f;

    int mpmSubsteps = 2;
    glm::ivec3 mpmGridResolution{64, 64, 64};
    float mpmFlipRatio = 0.95f;
    float mpmElasticLambda = 50.0f;
    float mpmElasticMu = 0.001f;
    int mpmElasticModel = 0;
    int mpmPlasticModel = 0;
    float mpmParticleVolume0 = 0.0f;

    int mpm2Substeps = 4;
    float mpm2Stiffness = 1.8f;
    float mpm2RestDensity = 0.4f;
    float mpm2Viscosity = 0.01f;
    float mpm2FlipRatio = 0.0f;
};

class ClothSimulation;
class FluidSimulation;

class SimulationPipeline {
public:
    explicit SimulationPipeline(VulkanContext& context);
    ~SimulationPipeline();

    SimulationPipeline(const SimulationPipeline&) = delete;
    SimulationPipeline& operator=(const SimulationPipeline&) = delete;

    void update(float deltaTime);
    void record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float deltaTime);

    SimulationSettings& settings() { return m_settings; }
    const SimulationSettings& settings() const { return m_settings; }

    ClothSimulation& cloth();
    const ClothSimulation& cloth() const;

    FluidSimulation& fluid();
    const FluidSimulation& fluid() const;

private:
    VulkanContext& m_context;

    SimulationSettings m_settings{};

    float m_fluidAccumulator = 0.0f;
    int m_fluidSubstepsThisFrame = 0;
    float m_fluidDtThisFrame = 0.0f;

    std::unique_ptr<ClothSimulation> m_cloth;
    std::unique_ptr<FluidSimulation> m_fluid;
};

} // namespace vkgltf
