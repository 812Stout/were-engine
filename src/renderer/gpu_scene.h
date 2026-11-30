// GPU representation of a scene: shared vertex/index buffers, material and per-draw buffers,
// textures and the flat draw lists the renderer iterates.
#pragma once

#include "core/math.h"
#include "renderer/gpu_resources.h"
#include "scene/scene.h"

#include <vector>

namespace gfx {

class VulkanContext;

// Mirrors 'Material' in shaders/common.glsl (std430).
struct GpuMaterial {
    glm::vec4 baseColorFactor;
    glm::vec3 emissiveFactor; // already multiplied by the emissive strength
    float alphaCutoff;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
    uint32_t flags;
    uint32_t baseColorTexture;
    uint32_t normalTexture;
    uint32_t metallicRoughnessTexture;
    uint32_t emissiveTexture;
    uint32_t occlusionTexture;
    uint32_t heightTexture;
    float heightScale; // UV units of parallax depth per metre of the global height scale
    glm::vec4 transmission; // x factor, y index of refraction, z thickness (0 = thin), w attenuation distance (0 = none)
    glm::vec4 attenuation;  // rgb attenuation colour, w unused
};
static_assert(sizeof(GpuMaterial) == 112);

enum GpuMaterialFlags : uint32_t {
    kMaterialAlphaMask = 1u,
    kMaterialAlphaBlend = 2u,
    kMaterialHasNormalMap = 4u,
    kMaterialHasOcclusionMap = 8u,
    kMaterialHasEmissiveMap = 16u,
    kMaterialHasHeightMap = 32u,
    kMaterialUvClamp = 64u,
    kMaterialTransmissive = 128u,
    kMaterialThinWalled = 256u,
};

// Mirrors 'DrawData' in shaders/common.glsl (std430).
struct GpuDrawData {
    glm::mat4 model;
    glm::mat4 normalMatrix;
    uint32_t material;
    uint32_t pad[3];
};
static_assert(sizeof(GpuDrawData) == 144);

struct DrawItem {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    int32_t vertexOffset = 0;
    uint32_t drawIndex = 0; // index into the draw data buffer
    core::AABB bounds;      // world space
    bool doubleSided = false;
    bool flipWinding = false;
    bool alphaMasked = false;
};

// Reserved slots in the bindless texture array.
constexpr uint32_t kTextureSlotWhite = 0;
constexpr uint32_t kTextureSlotFlatNormal = 1;
constexpr uint32_t kTextureSlotFirstScene = 2;

class GpuScene {
public:
    void create(VulkanContext& context, const scene::Scene& scene);
    void destroy(VulkanContext& context);
    bool valid() const { return vertexBuffer.handle != VK_NULL_HANDLE; }

    // Re-uploads textures (and the material buffer that refers to them) after the scene's
    // texture data changed, e.g. a different size cap or compression mode. The device must be
    // idle. Texture slots keep their indices.
    void recreateTextures(VulkanContext& context, const scene::Scene& scene);

    Buffer vertexBuffer;
    Buffer indexBuffer;
    Buffer materialBuffer;
    std::vector<GpuMaterial> gpuMaterials; // CPU copy of the material buffer (slot 0 = default)
    Buffer drawBuffer;

    std::vector<Image> images;                             // defaults + one per loaded scene image
    std::vector<VkSampler> samplers;
    std::vector<VkDescriptorImageInfo> textureDescriptors; // index = bindless slot

    std::vector<DrawItem> opaqueDraws; // includes alpha-masked materials
    std::vector<DrawItem> blendDraws;

    // Statistics for the overlay.
    uint32_t meshCount = 0;
    uint32_t primitiveCount = 0;
    uint32_t materialCount = 0;
    uint32_t heightMappedMaterialCount = 0;
    uint32_t textureCount = 0;        // scene textures on the GPU (excluding defaults)
    uint32_t compressedTextureCount = 0;
    uint32_t maxTextureDimension = 0;
    uint64_t triangleCount = 0;       // all instances
    uint64_t textureBytes = 0;
    uint64_t geometryBytes = 0;
    double textureUploadSeconds = 0.0;

private:
    void createTexturesAndMaterials(VulkanContext& context, const scene::Scene& scene);
    void destroyTextures(VulkanContext& context);

    std::vector<scene::SamplerDesc> m_samplerDescs; // parallel to 'samplers'
};

} // namespace gfx
