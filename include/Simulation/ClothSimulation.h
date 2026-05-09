#pragma once

#include "Simulation/SimulationPipeline.h"
#include "Core/Buffer.h"

namespace vkgltf {

class Model;

class IClothSolver {
public:
    virtual ~IClothSolver() = default;
    virtual const char* name() const = 0;
    virtual void init(VulkanContext& context) = 0;
    virtual void reset() = 0;
    virtual void step(float dt) = 0;
    virtual void record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float dt) = 0;
    virtual void setParams(const ClothParams& params) = 0;
    virtual const ClothParams& getParams() const = 0;
};

class ClothSimulation {
public:
    explicit ClothSimulation(VulkanContext& context);
    ~ClothSimulation();

    ClothSimulation(const ClothSimulation&) = delete;
    ClothSimulation& operator=(const ClothSimulation&) = delete;

    void setSolver(ClothSolverType type);
    ClothSolverType getSolverType() const { return m_solverType; }

    void setParams(const ClothParams& params);
    const ClothParams& getParams() const;

    const char* getActiveSolverName() const;

    void update(float dt, int substeps);
    void record(VkCommandBuffer commandBuffer, const std::vector<Model*>& models, float dt, int substeps);

private:
    VulkanContext& m_context;
    ClothSolverType m_solverType = ClothSolverType::PBD;
    ClothSolverType m_activeSolverType = ClothSolverType::PBD;
    ClothParams m_params{};
    std::unique_ptr<IClothSolver> m_solver;

    void ensureSolver();
};

} // namespace vkgltf
