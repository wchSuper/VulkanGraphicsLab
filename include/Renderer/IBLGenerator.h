#pragma once

#include "Core/VulkanContext.h"
#include "Core/Image.h"
#include "Core/Pipeline.h"
#include "Core/Descriptors.h"

#include <memory>

namespace vkgltf {

/**
 * UE / glTF-IBL-sampler style split-sum IBL generator.
 *
 * Given a source environment cubemap, produces:
 *   - diffuseIrradiance: small cubemap holding cos-weighted hemisphere irradiance.
 *   - specularPrefiltered: mip-chained cubemap with GGX-prefiltered radiance
 *     per roughness (mip_i corresponds to roughness = i / (mipCount - 1)).
 *   - brdfLUT: 2D RG16F look-up table for (NoV, roughness) -> (DFG1, DFG2).
 *     Shared across all environments, generated once on construction.
 */
class IBLGenerator {
public:
    struct Result {
        std::shared_ptr<Image> diffuseIrradiance;
        std::shared_ptr<Image> specularPrefiltered;
        std::shared_ptr<Image> brdfLUT;
    };

    // Default dimensions follow typical UE4 defaults.
    static constexpr uint32_t kIrradianceSize = 32;
    // 512 yields 10 mip levels, so mid-roughness (e.g. 0.5 -> mip ~5) samples
    // a 32x32 face instead of 16x16. At 16x16 a default-roughness cone
    // surfaces the prefilter texel grid as a visible mosaic under Reinhard
    // tonemapping; 32x32 makes that gradient fine enough to disappear.
    static constexpr uint32_t kPrefilterSize = 512;
    static constexpr uint32_t kBrdfLutSize   = 512;

    explicit IBLGenerator(VulkanContext& context);
    ~IBLGenerator();

    IBLGenerator(const IBLGenerator&) = delete;
    IBLGenerator& operator=(const IBLGenerator&) = delete;

    // Generate irradiance + prefiltered maps from the provided environment cubemap.
    // The cached BRDF LUT is reused.
    // If sourceId is non-empty, the irradiance + prefiltered results are persisted
    // to disk keyed by a hash of the id, and a subsequent call with the same id
    // will load from disk instead of re-running the compute passes.
    Result generate(const std::shared_ptr<Image>& sourceCubemap,
                    const std::string& sourceId = {});

    // Access the cached BRDF LUT (built once at construction or loaded from disk).
    std::shared_ptr<Image> getBrdfLUT() const { return m_brdfLUT; }

private:
    void createBrdfPipeline();
    void createIrradiancePipeline();
    void createPrefilterPipeline();
    void generateBrdfLUT();

    std::shared_ptr<Image> buildIrradiance(const std::shared_ptr<Image>& sourceCubemap,
                                           const std::string& sourceId);
    std::shared_ptr<Image> buildPrefilter(const std::shared_ptr<Image>& sourceCubemap,
                                          const std::string& sourceId);

    VulkanContext& m_context;

    // Shared sampler for reading the source cubemap (linear, anisotropic, full mip range).
    std::shared_ptr<Sampler> m_srcSampler;

    // BRDF LUT (2D, shared across environments).
    VkPipelineLayout m_brdfPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<ComputePipeline> m_brdfPipeline;
    std::unique_ptr<DescriptorSetLayout> m_brdfSetLayout;
    std::shared_ptr<Image> m_brdfLUT;

    // Irradiance (cubemap convolution).
    VkPipelineLayout m_irradiancePipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<ComputePipeline> m_irradiancePipeline;
    std::unique_ptr<DescriptorSetLayout> m_irradianceSetLayout;

    // Prefiltered env (per-mip GGX convolution with push constants).
    VkPipelineLayout m_prefilterPipelineLayout = VK_NULL_HANDLE;
    std::unique_ptr<ComputePipeline> m_prefilterPipeline;
    std::unique_ptr<DescriptorSetLayout> m_prefilterSetLayout;

    // Shared descriptor pool for the one-shot generate() calls.
    std::unique_ptr<DescriptorPool> m_descriptorPool;
};

} // namespace vkgltf
