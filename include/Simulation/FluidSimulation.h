#pragma once

#include <array>
#include <vector>

#include "Simulation/SimulationPipeline.h"
#include "Core/Buffer.h"
#include "Renderer/SdfGenerator.h"

namespace vkgltf {

struct SdfColliderInput {
    const SdfVolume* volume = nullptr;
    glm::mat4 worldToLocal{1.0f};
    glm::mat4 localToWorld{1.0f};
};

struct TriangleColliderInput {
    const VoxelTriangle* triangles = nullptr;
    uint32_t triangleCount = 0u;
    glm::mat4 worldToLocal{1.0f};
    glm::mat4 localToWorld{1.0f};
};

class IFluidSolver {
public:
    virtual ~IFluidSolver() = default;
    virtual const char* name() const = 0;
    virtual void init(VulkanContext& context) = 0;
    virtual void reset() = 0;
    virtual void step(float dt) = 0;
    virtual void record(VkCommandBuffer commandBuffer, float dt) = 0;
    virtual void setParams(const FluidParams& params) = 0;
    virtual const FluidParams& getParams() const = 0;

    virtual uint32_t injectParticles(const glm::vec4* positions, uint32_t count, const glm::vec3& initialVelocity) { return 0; }

    virtual void setSdfColliders(const std::vector<SdfColliderInput>& colliders) { (void)colliders; }

    virtual void setTriangleColliders(const std::vector<TriangleColliderInput>& colliders) { (void)colliders; }

    virtual uint32_t consumeSdfCouplingImpulses(std::vector<glm::vec3>& outLinear, std::vector<glm::vec3>& outAngular) {
        (void)outLinear;
        (void)outAngular;
        return 0;
    }

    virtual uint32_t consumeTriangleCouplingImpulses(std::vector<glm::vec3>& outLinear, std::vector<glm::vec3>& outAngular) {
        (void)outLinear;
        (void)outAngular;
        return 0;
    }

    virtual void resetEmitter() {}

    virtual VkBuffer getRenderParticleBuffer() const { return VK_NULL_HANDLE; }
    virtual uint32_t getRenderParticleCount() const { return 0; }
    virtual uint32_t getRenderParticleStride() const { return 0; }
    virtual VkDeviceSize getRenderParticleBufferSize() const { return 0; }

    virtual VkBuffer getRenderAnisotropyBuffer() const { return VK_NULL_HANDLE; }
    virtual uint32_t getRenderAnisotropyStride() const { return 0; }
    virtual VkDeviceSize getRenderAnisotropyBufferSize() const { return 0; }

    virtual uint32_t getGhostParticleCount() const { return 0; }

    virtual VkBuffer getRenderFoamParticleBuffer() const { return VK_NULL_HANDLE; }
    virtual uint32_t getRenderFoamParticleCount() const { return 0; }
    virtual uint32_t getRenderFoamParticleStride() const { return 0; }
    virtual VkDeviceSize getRenderFoamParticleBufferSize() const { return 0; }
};

class FluidSimulation {
public:
    explicit FluidSimulation(VulkanContext& context);
    ~FluidSimulation();

    FluidSimulation(const FluidSimulation&) = delete;
    FluidSimulation& operator=(const FluidSimulation&) = delete;

    void setSolver(FluidSolverType type);
    FluidSolverType getSolverType() const { return m_solverType; }

    FluidParams getDefaultParamsForSolver(FluidSolverType type) const;
    void resetParamsToSolverDefaults();

    void setParams(const FluidParams& params);
    const FluidParams& getParams() const;

    const char* getActiveSolverName() const;

    void resetEmitter();

    uint32_t injectParticles(const glm::vec4* positions, uint32_t count, const glm::vec3& initialVelocity);

    void setSdfColliders(const std::vector<SdfColliderInput>& colliders);

    void setTriangleColliders(const std::vector<TriangleColliderInput>& colliders);

    uint32_t consumeSdfCouplingImpulses(std::vector<glm::vec3>& outLinear, std::vector<glm::vec3>& outAngular);

    uint32_t consumeTriangleCouplingImpulses(std::vector<glm::vec3>& outLinear, std::vector<glm::vec3>& outAngular);

    void update(float dt, int substeps);
    void record(VkCommandBuffer commandBuffer, float dt, int substeps);

    VkBuffer getRenderParticleBuffer() const;
    uint32_t getRenderParticleCount() const;
    uint32_t getRenderParticleStride() const;
    VkDeviceSize getRenderParticleBufferSize() const;

    VkBuffer getRenderAnisotropyBuffer() const;
    uint32_t getRenderAnisotropyStride() const;
    VkDeviceSize getRenderAnisotropyBufferSize() const;

    uint32_t getGhostParticleCount() const;

    VkBuffer getRenderFoamParticleBuffer() const;
    uint32_t getRenderFoamParticleCount() const;
    uint32_t getRenderFoamParticleStride() const;
    VkDeviceSize getRenderFoamParticleBufferSize() const;

private:
    VulkanContext& m_context;
    FluidSolverType m_solverType = FluidSolverType::PBF;
    std::unique_ptr<IFluidSolver> m_solver;

    std::vector<SdfColliderInput> m_sdfColliders;
    std::vector<TriangleColliderInput> m_triangleColliders;

    std::array<FluidParams, 6> m_savedParams{};
    std::array<bool, 6> m_savedParamsValid{false, false, false, false, false, false};

    void ensureSolver();
};

} // namespace vkgltf
