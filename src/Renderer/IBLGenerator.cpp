#include "Renderer/IBLGenerator.h"
#include "Core/Buffer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace vkgltf {

namespace {

constexpr VkFormat kCubemapFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kBrdfLutFormat = VK_FORMAT_R16G16_SFLOAT;

// --- Cache header -----------------------------------------------------------
// Small binary container for a single GPU image payload. Raw pixel data
// follows the header, packed in order [mip0 face0..5, mip1 face0..5, ...].
// Bumping kCacheVersion invalidates all previous caches (format or shader changes).
constexpr uint32_t kCacheMagic   = 0x314B4956u; // 'VIK1'
constexpr uint32_t kCacheVersion = 7u;

struct CacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t kind;         // 0=2D LUT, 1=Irradiance cube, 2=Prefilter cube
    uint32_t format;       // VkFormat value
    uint32_t width;
    uint32_t height;
    uint32_t mipLevels;
    uint32_t arrayLayers;
};
static_assert(sizeof(CacheHeader) == 32, "CacheHeader size must be stable for on-disk layout");

// --- Small helpers ----------------------------------------------------------
std::filesystem::path executableDir() {
#ifdef _WIN32
    char buffer[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::filesystem::path(std::string(buffer, len)).parent_path();
    }
#endif
    std::error_code ec;
    auto p = std::filesystem::current_path(ec);
    return ec ? std::filesystem::path{} : p;
}

std::filesystem::path cacheDirectory() {
    return executableDir() / "cache" / "ibl";
}

// FNV-1a 64-bit. Stable across runs, good enough to key source identifiers.
uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

uint32_t bytesPerTexel(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R16G16_SFLOAT:        return 4;
        case VK_FORMAT_R16G16B16A16_SFLOAT:  return 8;
        default:                             return 0;
    }
}

uint32_t mipDimension(uint32_t baseSize, uint32_t mip) {
    return std::max(1u, baseSize >> mip);
}

uint64_t totalPayloadBytes(VkFormat format, uint32_t baseSize,
                           uint32_t mipLevels, uint32_t arrayLayers) {
    const uint64_t bpt = bytesPerTexel(format);
    uint64_t total = 0;
    for (uint32_t m = 0; m < mipLevels; ++m) {
        const uint64_t s = mipDimension(baseSize, m);
        total += s * s * bpt * arrayLayers;
    }
    return total;
}

// Readback: copy every mip/layer from `image` (in GENERAL or SHADER_READ_ONLY layout)
// into a freshly sized CPU byte vector. Leaves the image in SHADER_READ_ONLY_OPTIMAL.
std::vector<uint8_t> readbackImageBytes(VulkanContext& context, Image& image,
                                        VkImageLayout currentLayout,
                                        VkFormat format, uint32_t baseSize,
                                        uint32_t mipLevels, uint32_t arrayLayers) {
    const uint64_t totalBytes = totalPayloadBytes(format, baseSize, mipLevels, arrayLayers);
    if (totalBytes == 0) return {};

    // Staging buffer sized for the full payload.
    Buffer staging(context, totalBytes,
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    VkCommandBuffer cmd = context.beginSingleTimeCommands();

    // Transition src image to TRANSFER_SRC_OPTIMAL.
    VkImageMemoryBarrier toSrc{};
    toSrc.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toSrc.oldLayout = currentLayout;
    toSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toSrc.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toSrc.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toSrc.image = image.getImage();
    toSrc.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toSrc.subresourceRange.baseMipLevel = 0;
    toSrc.subresourceRange.levelCount = mipLevels;
    toSrc.subresourceRange.baseArrayLayer = 0;
    toSrc.subresourceRange.layerCount = arrayLayers;
    toSrc.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    toSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toSrc);

    // Queue one copy region per mip (packs all layers of a mip contiguously).
    std::vector<VkBufferImageCopy> copies;
    copies.reserve(mipLevels);
    const uint32_t bpt = bytesPerTexel(format);
    uint64_t offset = 0;
    for (uint32_t m = 0; m < mipLevels; ++m) {
        const uint32_t s = mipDimension(baseSize, m);
        VkBufferImageCopy c{};
        c.bufferOffset = offset;
        c.bufferRowLength = 0;
        c.bufferImageHeight = 0;
        c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        c.imageSubresource.mipLevel = m;
        c.imageSubresource.baseArrayLayer = 0;
        c.imageSubresource.layerCount = arrayLayers;
        c.imageOffset = {0, 0, 0};
        c.imageExtent = {s, s, 1};
        copies.push_back(c);
        offset += static_cast<uint64_t>(s) * s * bpt * arrayLayers;
    }
    vkCmdCopyImageToBuffer(cmd, image.getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           staging.getBuffer(),
                           static_cast<uint32_t>(copies.size()), copies.data());

    // Transition back to SHADER_READ_ONLY_OPTIMAL so the caller can sample it normally.
    VkImageMemoryBarrier toShader = toSrc;
    toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShader.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toShader);

    context.endSingleTimeCommands(cmd);

    // Copy host-visible staging memory into a plain byte vector.
    std::vector<uint8_t> out(totalBytes);
    staging.map(totalBytes, 0);
    if (staging.getMappedMemory()) {
        std::memcpy(out.data(), staging.getMappedMemory(), totalBytes);
    }
    staging.unmap();
    return out;
}

// Upload tightly packed bytes (mip-major, then layer) into a freshly allocated
// sampled+transfer-dst image. Used for cache-hit fast path.
std::shared_ptr<Image> uploadImageFromBytes(VulkanContext& context,
                                            const std::vector<uint8_t>& data,
                                            VkFormat format,
                                            uint32_t baseSize,
                                            uint32_t mipLevels,
                                            uint32_t arrayLayers,
                                            VkImageViewType viewType,
                                            VkImageCreateFlags createFlags) {
    const uint64_t totalBytes = totalPayloadBytes(format, baseSize, mipLevels, arrayLayers);
    if (data.size() != totalBytes || totalBytes == 0) return nullptr;

    auto image = std::make_shared<Image>(
        context, baseSize, baseSize, mipLevels, VK_SAMPLE_COUNT_1_BIT,
        format, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        createFlags,
        arrayLayers,
        viewType);

    Buffer staging(context, totalBytes,
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    staging.map(totalBytes, 0);
    std::memcpy(staging.getMappedMemory(), data.data(), totalBytes);
    staging.unmap();

    image->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkCommandBuffer cmd = context.beginSingleTimeCommands();
    std::vector<VkBufferImageCopy> copies;
    copies.reserve(mipLevels);
    const uint32_t bpt = bytesPerTexel(format);
    uint64_t offset = 0;
    for (uint32_t m = 0; m < mipLevels; ++m) {
        const uint32_t s = mipDimension(baseSize, m);
        VkBufferImageCopy c{};
        c.bufferOffset = offset;
        c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        c.imageSubresource.mipLevel = m;
        c.imageSubresource.baseArrayLayer = 0;
        c.imageSubresource.layerCount = arrayLayers;
        c.imageOffset = {0, 0, 0};
        c.imageExtent = {s, s, 1};
        copies.push_back(c);
        offset += static_cast<uint64_t>(s) * s * bpt * arrayLayers;
    }
    vkCmdCopyBufferToImage(cmd, staging.getBuffer(), image->getImage(),
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<uint32_t>(copies.size()), copies.data());
    context.endSingleTimeCommands(cmd);

    image->transitionLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return image;
}

// Try loading a cache file with an exact header match. Returns empty on mismatch.
bool loadCacheFile(const std::filesystem::path& path, uint32_t kind, VkFormat format,
                   uint32_t baseSize, uint32_t mipLevels, uint32_t arrayLayers,
                   std::vector<uint8_t>& outBytes) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return false;

    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    CacheHeader h{};
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || h.magic != kCacheMagic || h.version != kCacheVersion
        || h.kind != kind
        || h.format != static_cast<uint32_t>(format)
        || h.width != baseSize || h.height != baseSize
        || h.mipLevels != mipLevels || h.arrayLayers != arrayLayers) {
        return false;
    }

    const uint64_t expected = totalPayloadBytes(format, baseSize, mipLevels, arrayLayers);
    outBytes.assign(expected, 0);
    in.read(reinterpret_cast<char*>(outBytes.data()), static_cast<std::streamsize>(expected));
    if (!in || static_cast<uint64_t>(in.gcount()) != expected) {
        outBytes.clear();
        return false;
    }
    return true;
}

bool saveCacheFile(const std::filesystem::path& path, uint32_t kind, VkFormat format,
                   uint32_t baseSize, uint32_t mipLevels, uint32_t arrayLayers,
                   const std::vector<uint8_t>& bytes) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;

    CacheHeader h{};
    h.magic = kCacheMagic;
    h.version = kCacheVersion;
    h.kind = kind;
    h.format = static_cast<uint32_t>(format);
    h.width = baseSize;
    h.height = baseSize;
    h.mipLevels = mipLevels;
    h.arrayLayers = arrayLayers;
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(out);
}

// Creates a transient 2D_ARRAY image view (6 layers) covering a single mip level of a cube image.
// Caller is responsible for destroying the view once the command buffer submission completes.
VkImageView createCubeArrayViewForMip(VkDevice device, VkImage image, VkFormat format,
                                      uint32_t mipLevel) {
    VkImageViewCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.image = image;
    info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    info.format = format;
    info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    info.subresourceRange.baseMipLevel = mipLevel;
    info.subresourceRange.levelCount = 1;
    info.subresourceRange.baseArrayLayer = 0;
    info.subresourceRange.layerCount = 6;

    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(device, &info, nullptr, &view));
    return view;
}

void imageBarrier(VkCommandBuffer cmd, VkImage image,
                  VkImageLayout oldLayout, VkImageLayout newLayout,
                  VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                  VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                  uint32_t baseMip, uint32_t mipCount,
                  uint32_t baseLayer, uint32_t layerCount) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = baseMip;
    barrier.subresourceRange.levelCount = mipCount;
    barrier.subresourceRange.baseArrayLayer = baseLayer;
    barrier.subresourceRange.layerCount = layerCount;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace

IBLGenerator::IBLGenerator(VulkanContext& context)
    : m_context(context) {

    // Sampler used to read the source env cubemap during irradiance / prefilter passes.
    // Enable the full mip range so prefilter's filtered-importance-sampling LOD bias works.
    m_srcSampler = std::make_shared<Sampler>(m_context, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
                                             VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f, 16u);

    // Descriptor pool sized for all three passes (BRDF + irradiance + prefilter-per-mip).
    // Prefilter needs one set per mip of a 128 cubemap = log2(128) + 1 = 8 mips.
    constexpr uint32_t kMaxMips = 16;  // generous upper bound.
    constexpr uint32_t kMaxSets = 2 + kMaxMips;
    m_descriptorPool = DescriptorPool::Builder(m_context)
        .setMaxSets(kMaxSets)
        .setPoolFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT)
        .addPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u + kMaxMips)
        .addPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u + kMaxMips)
        .build();

    createBrdfPipeline();
    createIrradiancePipeline();
    createPrefilterPipeline();

    // BRDF LUT is environment-independent; generate it once.
    generateBrdfLUT();
}

IBLGenerator::~IBLGenerator() {
    if (m_brdfPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_brdfPipelineLayout, nullptr);
    }
    if (m_irradiancePipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_irradiancePipelineLayout, nullptr);
    }
    if (m_prefilterPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_context.getDevice(), m_prefilterPipelineLayout, nullptr);
    }
}

void IBLGenerator::createBrdfPipeline() {
    m_brdfSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    VkDescriptorSetLayout setLayout = m_brdfSetLayout->getDescriptorSetLayout();

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &setLayout;
    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_brdfPipelineLayout));

    m_brdfPipeline = std::make_unique<ComputePipeline>(m_context,
        "shaders/ibl/brdf_lut.comp.spv", m_brdfPipelineLayout);
}

void IBLGenerator::createIrradiancePipeline() {
    m_irradianceSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    VkDescriptorSetLayout setLayout = m_irradianceSetLayout->getDescriptorSetLayout();

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &setLayout;
    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_irradiancePipelineLayout));

    m_irradiancePipeline = std::make_unique<ComputePipeline>(m_context,
        "shaders/ibl/irradiance_convolve.comp.spv", m_irradiancePipelineLayout);
}

void IBLGenerator::createPrefilterPipeline() {
    m_prefilterSetLayout = DescriptorSetLayout::Builder(m_context)
        .addBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)
        .addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VK_SHADER_STAGE_COMPUTE_BIT)
        .build();

    VkDescriptorSetLayout setLayout = m_prefilterSetLayout->getDescriptorSetLayout();

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(float) * 4; // roughness, envRes, mipSize, pad

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &setLayout;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &pushRange;
    VK_CHECK(vkCreatePipelineLayout(m_context.getDevice(), &info, nullptr, &m_prefilterPipelineLayout));

    m_prefilterPipeline = std::make_unique<ComputePipeline>(m_context,
        "shaders/ibl/prefilter_env.comp.spv", m_prefilterPipelineLayout);
}

void IBLGenerator::generateBrdfLUT() {
    // ---- Cache fast path ---------------------------------------------------
    // BRDF LUT is environment-independent, so a single file in cache/ibl/ suffices.
    const std::filesystem::path cachePath = cacheDirectory() / "brdf_lut.bin";
    std::vector<uint8_t> cached;
    if (loadCacheFile(cachePath, /*kind*/ 0, kBrdfLutFormat, kBrdfLutSize,
                      /*mipLevels*/ 1, /*arrayLayers*/ 1, cached)) {
        m_brdfLUT = uploadImageFromBytes(m_context, cached, kBrdfLutFormat,
                                         kBrdfLutSize, 1, 1,
                                         VK_IMAGE_VIEW_TYPE_2D, 0);
        if (m_brdfLUT) return;
        // Upload failed; fall through to compute path.
    }

    // ---- Compute + save ----------------------------------------------------
    // Need TRANSFER_SRC_BIT so we can read the result back for the cache.
    m_brdfLUT = std::make_shared<Image>(
        m_context,
        kBrdfLutSize, kBrdfLutSize, /*mipLevels*/ 1, VK_SAMPLE_COUNT_1_BIT,
        kBrdfLutFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        /*flags*/ 0, /*arrayLayers*/ 1, VK_IMAGE_VIEW_TYPE_2D);

    // UNDEFINED -> GENERAL so we can write via the compute pipeline.
    m_brdfLUT->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorImageInfo dstInfo{};
    dstInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    dstInfo.imageView = m_brdfLUT->getImageView();
    dstInfo.sampler = VK_NULL_HANDLE;

    if (!DescriptorWriter(*m_brdfSetLayout, *m_descriptorPool)
             .writeImage(0, &dstInfo)
             .build(set)) {
        throw std::runtime_error("IBLGenerator: failed to allocate BRDF LUT descriptor set");
    }

    VkCommandBuffer cmd = m_context.beginSingleTimeCommands();
    m_brdfPipeline->bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_brdfPipelineLayout, 0, 1, &set, 0, nullptr);
    const uint32_t groupCount = (kBrdfLutSize + 15u) / 16u;
    vkCmdDispatch(cmd, groupCount, groupCount, 1);
    m_context.endSingleTimeCommands(cmd);

    // Readback the result and persist to the cache for subsequent runs.
    auto bytes = readbackImageBytes(m_context, *m_brdfLUT,
                                    VK_IMAGE_LAYOUT_GENERAL,
                                    kBrdfLutFormat, kBrdfLutSize, 1, 1);
    saveCacheFile(cachePath, /*kind*/ 0, kBrdfLutFormat, kBrdfLutSize, 1, 1, bytes);
    // readbackImageBytes leaves the image in SHADER_READ_ONLY_OPTIMAL.
}

std::shared_ptr<Image> IBLGenerator::buildIrradiance(const std::shared_ptr<Image>& src,
                                                     const std::string& sourceId) {
    // ---- Cache fast path ---------------------------------------------------
    // Only keyed caches are loadable. Without a stable sourceId we can't key safely.
    std::filesystem::path cachePath;
    if (!sourceId.empty()) {
        char name[64];
        std::snprintf(name, sizeof(name), "irr_%016llx.bin",
                      static_cast<unsigned long long>(fnv1a64(sourceId)));
        cachePath = cacheDirectory() / name;

        std::vector<uint8_t> cached;
        if (loadCacheFile(cachePath, /*kind*/ 1, kCubemapFormat, kIrradianceSize,
                          /*mipLevels*/ 1, /*arrayLayers*/ 6, cached)) {
            auto img = uploadImageFromBytes(m_context, cached, kCubemapFormat,
                                            kIrradianceSize, 1, 6,
                                            VK_IMAGE_VIEW_TYPE_CUBE,
                                            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
            if (img) return img;
        }
    }

    // ---- Compute path ------------------------------------------------------
    // TRANSFER_SRC_BIT is added so readback for the cache works.
    auto cube = std::make_shared<Image>(
        m_context,
        kIrradianceSize, kIrradianceSize, /*mipLevels*/ 1, VK_SAMPLE_COUNT_1_BIT,
        kCubemapFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        /*arrayLayers*/ 6, VK_IMAGE_VIEW_TYPE_CUBE);

    cube->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    // The Image's default view is VIEW_TYPE_CUBE (for sampling); storage writes need a 2D_ARRAY view.
    VkImageView arrayView = createCubeArrayViewForMip(m_context.getDevice(), cube->getImage(), kCubemapFormat, 0);

    VkDescriptorImageInfo srcInfo{};
    srcInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    srcInfo.imageView = src->getImageView();
    srcInfo.sampler = m_srcSampler->getSampler();

    VkDescriptorImageInfo dstInfo{};
    dstInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    dstInfo.imageView = arrayView;
    dstInfo.sampler = VK_NULL_HANDLE;

    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!DescriptorWriter(*m_irradianceSetLayout, *m_descriptorPool)
             .writeImage(0, &srcInfo)
             .writeImage(1, &dstInfo)
             .build(set)) {
        vkDestroyImageView(m_context.getDevice(), arrayView, nullptr);
        throw std::runtime_error("IBLGenerator: failed to allocate irradiance descriptor set");
    }

    VkCommandBuffer cmd = m_context.beginSingleTimeCommands();
    m_irradiancePipeline->bind(cmd);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_irradiancePipelineLayout, 0, 1, &set, 0, nullptr);
    const uint32_t gx = (kIrradianceSize + 7u) / 8u;
    vkCmdDispatch(cmd, gx, gx, 6);
    m_context.endSingleTimeCommands(cmd);

    vkDestroyImageView(m_context.getDevice(), arrayView, nullptr);

    // Readback + save if a sourceId was supplied; otherwise just transition.
    if (!cachePath.empty()) {
        auto bytes = readbackImageBytes(m_context, *cube, VK_IMAGE_LAYOUT_GENERAL,
                                        kCubemapFormat, kIrradianceSize, 1, 6);
        saveCacheFile(cachePath, /*kind*/ 1, kCubemapFormat,
                      kIrradianceSize, 1, 6, bytes);
        // readbackImageBytes already left the image in SHADER_READ_ONLY_OPTIMAL.
    } else {
        cube->transitionLayout(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    return cube;
}

std::shared_ptr<Image> IBLGenerator::buildPrefilter(const std::shared_ptr<Image>& src,
                                                    const std::string& sourceId) {
    const uint32_t size = kPrefilterSize;
    const uint32_t mipLevels = static_cast<uint32_t>(std::floor(std::log2(static_cast<float>(size)))) + 1u;

    // ---- Cache fast path ---------------------------------------------------
    std::filesystem::path cachePath;
    if (!sourceId.empty()) {
        char name[64];
        std::snprintf(name, sizeof(name), "pref_%016llx.bin",
                      static_cast<unsigned long long>(fnv1a64(sourceId)));
        cachePath = cacheDirectory() / name;

        std::vector<uint8_t> cached;
        if (loadCacheFile(cachePath, /*kind*/ 2, kCubemapFormat, size,
                          mipLevels, /*arrayLayers*/ 6, cached)) {
            auto img = uploadImageFromBytes(m_context, cached, kCubemapFormat,
                                            size, mipLevels, 6,
                                            VK_IMAGE_VIEW_TYPE_CUBE,
                                            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
            if (img) return img;
        }
    }

    // ---- Compute path ------------------------------------------------------
    auto cube = std::make_shared<Image>(
        m_context,
        size, size, mipLevels, VK_SAMPLE_COUNT_1_BIT,
        kCubemapFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        /*arrayLayers*/ 6, VK_IMAGE_VIEW_TYPE_CUBE);

    cube->transitionLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    const float envResolution = static_cast<float>(src->getWidth());

    // One image view + descriptor set per mip; collect for cleanup after submission.
    std::vector<VkImageView> mipViews(mipLevels, VK_NULL_HANDLE);
    std::vector<VkDescriptorSet> sets(mipLevels, VK_NULL_HANDLE);

    VkDescriptorImageInfo srcInfo{};
    srcInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    srcInfo.imageView = src->getImageView();
    srcInfo.sampler = m_srcSampler->getSampler();

    std::vector<VkDescriptorImageInfo> dstInfos(mipLevels);

    for (uint32_t mip = 0; mip < mipLevels; ++mip) {
        mipViews[mip] = createCubeArrayViewForMip(m_context.getDevice(), cube->getImage(), kCubemapFormat, mip);
        dstInfos[mip].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        dstInfos[mip].imageView = mipViews[mip];
        dstInfos[mip].sampler = VK_NULL_HANDLE;

        if (!DescriptorWriter(*m_prefilterSetLayout, *m_descriptorPool)
                 .writeImage(0, &srcInfo)
                 .writeImage(1, &dstInfos[mip])
                 .build(sets[mip])) {
            for (auto v : mipViews) if (v) vkDestroyImageView(m_context.getDevice(), v, nullptr);
            throw std::runtime_error("IBLGenerator: failed to allocate prefilter descriptor set");
        }
    }

    VkCommandBuffer cmd = m_context.beginSingleTimeCommands();
    m_prefilterPipeline->bind(cmd);

    const float maxMipIdx = static_cast<float>(mipLevels - 1u);
    for (uint32_t mip = 0; mip < mipLevels; ++mip) {
        const float roughness = (mipLevels > 1) ? static_cast<float>(mip) / maxMipIdx : 0.0f;
        const uint32_t mipSize = std::max(1u, size >> mip);

        struct Push {
            float roughness;
            float envResolution;
            float mipSize;
            float _pad;
        } push{ roughness, envResolution, static_cast<float>(mipSize), 0.0f };

        vkCmdPushConstants(cmd, m_prefilterPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_prefilterPipelineLayout, 0, 1, &sets[mip], 0, nullptr);

        const uint32_t gx = (mipSize + 7u) / 8u;
        vkCmdDispatch(cmd, gx, gx, 6);

        // Ensure this mip's writes are visible before the next dispatch reads from the same cube
        // (next iterations sample from src, not cube, so actually no hazard — but leave a barrier
        // between dispatches out of an abundance of caution for driver validation).
        imageBarrier(cmd, cube->getImage(),
                     VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     mip, 1, 0, 6);
    }

    m_context.endSingleTimeCommands(cmd);

    for (auto v : mipViews) if (v) vkDestroyImageView(m_context.getDevice(), v, nullptr);

    // Readback + save if a sourceId was supplied; otherwise just transition.
    if (!cachePath.empty()) {
        auto bytes = readbackImageBytes(m_context, *cube, VK_IMAGE_LAYOUT_GENERAL,
                                        kCubemapFormat, size, mipLevels, 6);
        saveCacheFile(cachePath, /*kind*/ 2, kCubemapFormat,
                      size, mipLevels, 6, bytes);
    } else {
        cube->transitionLayout(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    return cube;
}

IBLGenerator::Result IBLGenerator::generate(const std::shared_ptr<Image>& sourceCubemap,
                                            const std::string& sourceId) {
    Result r{};
    if (!sourceCubemap) return r;

    // Reset the pool so we can allocate fresh sets for this generation pass without leaking.
    m_descriptorPool->resetPool();

    r.diffuseIrradiance = buildIrradiance(sourceCubemap, sourceId);
    r.specularPrefiltered = buildPrefilter(sourceCubemap, sourceId);
    r.brdfLUT = m_brdfLUT;
    return r;
}

} // namespace vkgltf
