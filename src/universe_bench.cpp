// =============================================================================
// universe_bench.cpp — Infinite Procedural Universe Generator & Renderer
//
// Generates infinite variety of rocks, minerals, soils, dirt, trees, flowers,
// and other plants purely from 64-bit seeds on GPU (zero-copy -> JTC-Direct-BC7
// + Toksvig mip filtering) and renders 6 distinct Planets & Moons at 1080p!
//
// Usage:
//   ./universe_bench                 (generates 32-asset Taxonomy Catalog + 6 Worlds)
//   ./universe_bench --seed 123456   (also generates a custom world from any 64-bit seed)
// =============================================================================

#include "gpu_jtc_direct_enc.hpp"
#include "proc_materials.hpp"
#include "universe_genomes.hpp"
#include "universe_synth.hpp"
#include "universe_flora.hpp"
#include "universe_shaders.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <shaderc/shaderc.hpp>
#include <vulkan/vulkan.h>

// -----------------------------------------------------------------------------
// Minimal 4x4 Column-Major Camera Math
// -----------------------------------------------------------------------------
struct Mat4 { float m[16] = {}; };

static Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k)
                r.m[c * 4 + row] += a.m[k * 4 + row] * b.m[c * 4 + k];
    return r;
}

static Mat4 mat4_lookat(univ::Vec3 eye, univ::Vec3 at, univ::Vec3 up) {
    univ::Vec3 f = univ::norm3(at - eye);
    univ::Vec3 s = univ::norm3(univ::cross3(f, up));
    univ::Vec3 u = univ::cross3(s, f);
    Mat4 r{};
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -univ::dot3(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -univ::dot3(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  univ::dot3(f, eye);
    r.m[15] = 1.0f;
    return r;
}

static Mat4 mat4_persp_vk(float fovYDeg, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fovYDeg * 3.14159265f / 360.0f);
    Mat4 r{};
    r.m[0] = f / aspect;
    r.m[5] = -f; // Vulkan Y-down clip space
    r.m[10] = zf / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (zf * zn) / (zn - zf);
    return r;
}

static Mat4 mat4_ortho_vk(float l, float r, float b, float t, float zn, float zf) {
    Mat4 m{};
    m.m[0]  =  2.0f / (r - l);
    m.m[5]  = -2.0f / (t - b); // Vulkan Y-down clip space
    m.m[10] = -1.0f / (zf - zn);
    m.m[12] = -(r + l) / (r - l);
    m.m[13] =  (t + b) / (t - b);
    m.m[14] = -zn / (zf - zn);
    m.m[15] =  1.0f;
    return m;
}

static Mat4 mat4_inv(const Mat4& M) {
    const float* m = M.m;
    float inv[16];
    inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
    inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
    inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];
    inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
    inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
    inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];
    float det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    Mat4 r{};
    if (std::fabs(det) > 1e-12f) {
        float id = 1.0f / det;
        for (int i = 0; i < 16; ++i) r.m[i] = inv[i] * id;
    }
    return r;
}

static std::vector<uint32_t> compile_glsl(const char* src, shaderc_shader_kind kind, const char* name) {
    shaderc::Compiler c;
    shaderc::CompileOptions o;
    o.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
    o.SetOptimizationLevel(shaderc_optimization_level_performance);
    auto r = c.CompileGlslToSpv(src, kind, name, o);
    if (r.GetCompilationStatus() != shaderc_compilation_status_success)
        throw std::runtime_error(std::string("Shader compile error in ") + name + ":\n" + r.GetErrorMessage());
    return {r.cbegin(), r.cend()};
}

static void write_ppm_rgb(const std::string& path, int W, int H, const std::vector<uint8_t>& rgb) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << W << " " << H << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
}

static void write_ppm_rgba(const std::string& path, int W, int H, const std::vector<uint8_t>& rgba) {
    std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3);
    for (int i = 0; i < W * H; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    write_ppm_rgb(path, W, H, rgb);
}

// -----------------------------------------------------------------------------
// Vulkan Universe Renderer App
// -----------------------------------------------------------------------------
struct UniverseApp {
    static constexpr int FB_W = 1920, FB_H = 1080;
    static constexpr int SHADOW_RES = 2048;
    static constexpr int MAT_RES = 512;
    static constexpr uint32_t MAX_TEXTURES = 64;

    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    uint32_t qFam = 0;
    VkQueue queue = VK_NULL_HANDLE;
    std::string gpuName;
    double tsPeriodNs = 1.0;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool tsPool = VK_NULL_HANDLE;
    double lastPassMs[7] = {}; // [shadow, grassCull, opaque, grass, cutout, sky, post]
    VkSampler sampAniso = VK_NULL_HANDLE;
    VkSampler sampShadow = VK_NULL_HANDLE;
    VkSampler sampLinearClamp = VK_NULL_HANDLE;
    VkSampler sampNearestClamp = VK_NULL_HANDLE;

    VkRenderPass rp = VK_NULL_HANDLE, rpShadow = VK_NULL_HANDLE;
    VkImage colorImg = VK_NULL_HANDLE, depthImg = VK_NULL_HANDLE, shadowImg = VK_NULL_HANDLE;
    VkDeviceMemory colorMem = VK_NULL_HANDLE, depthMem = VK_NULL_HANDLE, shadowMem = VK_NULL_HANDLE;
    VkImageView colorView = VK_NULL_HANDLE, depthView = VK_NULL_HANDLE, shadowView = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE, fbShadow = VK_NULL_HANDLE;

    // Wave 1 & 3: HDR Post-Processing (4-Mip Karis Bloom + Half-Res Depth GTAO/Contact Shadows + AgX) & 512x512 Geomorphology Map!
    VkImage ldrImg = VK_NULL_HANDLE, terrainHeightImg = VK_NULL_HANDLE, aoImg = VK_NULL_HANDLE;
    VkDeviceMemory ldrMem = VK_NULL_HANDLE, terrainHeightMem = VK_NULL_HANDLE, aoMem = VK_NULL_HANDLE;
    VkImageView ldrView = VK_NULL_HANDLE, terrainHeightView = VK_NULL_HANDLE, aoView = VK_NULL_HANDLE;
    static constexpr int BLOOM_MIPS = 4;
    VkImage bloomImg[BLOOM_MIPS] = {};
    VkDeviceMemory bloomMem[BLOOM_MIPS] = {};
    VkImageView bloomView[BLOOM_MIPS] = {};
    int bloomW[BLOOM_MIPS] = {FB_W / 2, FB_W / 4, FB_W / 8, FB_W / 16};
    int bloomH[BLOOM_MIPS] = {FB_H / 2, FB_H / 4, FB_H / 8, FB_H / 16};
    float activeTerrainHalfExtent = 0.0f;

    struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; uint64_t size = 0; };
    Buf uboWorld, ssboMats, rbFb, stgHeight;
    Buf vbOpaque, ibOpaque, vbCutout, ibCutout;
    uint32_t numOpaqueIdx = 0, numCutoutIdx = 0;

    // Wave 2: GPU-Instanced 3D Bezier Meadow Grass Carpet
    static constexpr uint32_t MAX_GRASS_BLADES = 65536u;
    Buf bufGrass, bufGrassInd;
    VkDescriptorSetLayout dslGrass = VK_NULL_HANDLE;
    VkPipelineLayout plGrass = VK_NULL_HANDLE;
    VkDescriptorSet dsGrass = VK_NULL_HANDLE;
    VkPipeline pipeGrassCull = VK_NULL_HANDLE, pipeGrass = VK_NULL_HANDLE;

    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkPipeline pipeSky = VK_NULL_HANDLE, pipeDepthPrepass = VK_NULL_HANDLE, pipeOpaque = VK_NULL_HANDLE, pipeCutout = VK_NULL_HANDLE;
    VkPipeline pipeShadowOpaque = VK_NULL_HANDLE, pipeShadowCutout = VK_NULL_HANDLE;

    VkDescriptorSetLayout dslBloom = VK_NULL_HANDLE, dslPost = VK_NULL_HANDLE, dslGtao = VK_NULL_HANDLE;
    VkPipelineLayout plBloom = VK_NULL_HANDLE, plPost = VK_NULL_HANDLE, plGtao = VK_NULL_HANDLE;
    VkDescriptorSet dsBloomDown[BLOOM_MIPS] = {}, dsBloomUp[BLOOM_MIPS - 1] = {}, dsPost = VK_NULL_HANDLE, dsGtao = VK_NULL_HANDLE;
    VkPipeline pipeBloomDown = VK_NULL_HANDLE, pipeBloomUp = VK_NULL_HANDLE, pipePostAgx = VK_NULL_HANDLE, pipeGtao = VK_NULL_HANDLE;

    jtc::JtcDirectBC7GpuEncoder encoder;
    univ::GpuUniverseSynth synth;

    struct Bc7Tex {
        VkImage p0 = VK_NULL_HANDLE, p1 = VK_NULL_HANDLE;
        VkDeviceMemory m0 = VK_NULL_HANDLE, m1 = VK_NULL_HANDLE;
        VkImageView v0 = VK_NULL_HANDLE, v1 = VK_NULL_HANDLE;
        uint64_t bytes = 0;
        int chosenDiv = 1;
    };
    std::array<Bc7Tex, univ::PLANET_TOTAL_MATS> worldTex{};
    std::array<procmat::PlanetMatGPU, univ::PLANET_TOTAL_MATS> worldMats{};

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
        throw std::runtime_error("UniverseApp: no matching memory type");
    }

    Buf create_buf(uint64_t sz, VkBufferUsageFlags u, VkMemoryPropertyFlags props) {
        Buf b{}; b.size = std::max<uint64_t>(sz, 64);
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = b.size; ci.usage = u;
        VK_CHECK(vkCreateBuffer(dev, &ci, nullptr, &b.buf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, props);
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        return b;
    }
    void destroy_buf(Buf& b) {
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
        b.size = 0;
    }
    void upload_buf(const Buf& b, const void* data, uint64_t sz) {
        if (sz == 0) return;
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &p));
        std::memcpy(p, data, sz);
        vkUnmapMemory(dev, b.mem);
    }

    void create_bc7_img(uint32_t w, uint32_t h, uint32_t mips,
                        VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D; ci.format = VK_FORMAT_BC7_UNORM_BLOCK;
        ci.extent = {w, h, 1}; ci.mipLevels = mips; ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(dev, &ci, nullptr, &img));
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(dev, img, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &mem));
        VK_CHECK(vkBindImageMemory(dev, img, mem, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = VK_FORMAT_BC7_UNORM_BLOCK;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &vi, nullptr, &view));
    }

    void destroy_bc7_tex(Bc7Tex& t) {
        if (t.v0) { vkDestroyImageView(dev, t.v0, nullptr); t.v0 = VK_NULL_HANDLE; }
        if (t.p0) { vkDestroyImage(dev, t.p0, nullptr); t.p0 = VK_NULL_HANDLE; }
        if (t.m0) { vkFreeMemory(dev, t.m0, nullptr); t.m0 = VK_NULL_HANDLE; }
        if (t.v1) { vkDestroyImageView(dev, t.v1, nullptr); t.v1 = VK_NULL_HANDLE; }
        if (t.p1) { vkDestroyImage(dev, t.p1, nullptr); t.p1 = VK_NULL_HANDLE; }
        if (t.m1) { vkFreeMemory(dev, t.m1, nullptr); t.m1 = VK_NULL_HANDLE; }
        t.bytes = 0;
    }

    void init() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "universe_bench"; ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t nDev = 0; vkEnumeratePhysicalDevices(inst, &nDev, nullptr);
        std::vector<VkPhysicalDevice> pds(nDev);
        vkEnumeratePhysicalDevices(inst, &nDev, pds.data());
        pd = pds[0];
        for (auto p : pds) {
            VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(p, &pr);
            if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = p; break; }
        }
        VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(pd, &props);
        gpuName = props.deviceName; tsPeriodNs = double(props.limits.timestampPeriod);

        uint32_t nQ = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nQ, nullptr);
        std::vector<VkQueueFamilyProperties> qps(nQ);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nQ, qps.data());
        for (uint32_t i = 0; i < nQ; ++i)
            if ((qps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) { qFam = i; break; }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qFam; qci.queueCount = 1; qci.pQueuePriorities = &prio;

        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.runtimeDescriptorArray = VK_TRUE;
        f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        f12.descriptorBindingPartiallyBound = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f12; f2.features.samplerAnisotropy = VK_TRUE;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qFam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qFam; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdPool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmdBuf));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 8;
        VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &tsPool));

        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.anisotropyEnable = VK_TRUE; sci.maxAnisotropy = 8.0f; sci.maxLod = 16.0f;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampAniso));

        // Hardware PCF depth-comparison sampler for 2048x2048 directional sun shadow map
        VkSamplerCreateInfo ssci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        ssci.magFilter = VK_FILTER_LINEAR; ssci.minFilter = VK_FILTER_LINEAR;
        ssci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        ssci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        ssci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        ssci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        ssci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        ssci.compareEnable = VK_TRUE;
        ssci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VK_CHECK(vkCreateSampler(dev, &ssci, nullptr, &sampShadow));

        // Linear clamp sampler for HDR bloom pyramid, post-processing & 512x512 terrain geomorphology map
        VkSamplerCreateInfo lsci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        lsci.magFilter = VK_FILTER_LINEAR; lsci.minFilter = VK_FILTER_LINEAR;
        lsci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        lsci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        lsci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        lsci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(dev, &lsci, nullptr, &sampLinearClamp));

        // Nearest clamp sampler for crisp non-interpolated depth buffer sampling (GTAO + Contact Shadows)
        lsci.magFilter = VK_FILTER_NEAREST; lsci.minFilter = VK_FILTER_NEAREST;
        VK_CHECK(vkCreateSampler(dev, &lsci, nullptr, &sampNearestClamp));

        // Offscreen 1080p HDR Color + Depth Framebuffer, 2048x2048 Shadow Map, Bloom Pyramid, GTAO & 512x512 Geomorphology Map
        auto makeFbImg = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags u, VkImageAspectFlags asp,
                             VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
            VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ci.imageType = VK_IMAGE_TYPE_2D; ci.format = fmt; ci.extent = {w, h, 1};
            ci.mipLevels = 1; ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.usage = u; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VK_CHECK(vkCreateImage(dev, &ci, nullptr, &img));
            VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size; mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
            VK_CHECK(vkBindImageMemory(dev, img, mem, 0));
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = fmt;
            vi.subresourceRange = {asp, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(dev, &vi, nullptr, &view));
        };
        makeFbImg(FB_W, FB_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                  VK_IMAGE_ASPECT_COLOR_BIT, colorImg, colorMem, colorView);
        makeFbImg(FB_W, FB_H, VK_FORMAT_R8G8B8A8_UNORM,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                  VK_IMAGE_ASPECT_COLOR_BIT, ldrImg, ldrMem, ldrView);
        makeFbImg(FB_W / 2, FB_H / 2, VK_FORMAT_R8G8_UNORM,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                  VK_IMAGE_ASPECT_COLOR_BIT, aoImg, aoMem, aoView);
        for (int i = 0; i < BLOOM_MIPS; ++i) {
            makeFbImg(uint32_t(bloomW[i]), uint32_t(bloomH[i]), VK_FORMAT_R16G16B16A16_SFLOAT,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, bloomImg[i], bloomMem[i], bloomView[i]);
        }
        makeFbImg(512, 512, VK_FORMAT_R32G32B32A32_SFLOAT,
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  VK_IMAGE_ASPECT_COLOR_BIT, terrainHeightImg, terrainHeightMem, terrainHeightView);
        makeFbImg(FB_W, FB_H, VK_FORMAT_D32_SFLOAT,
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                  VK_IMAGE_ASPECT_DEPTH_BIT, depthImg, depthMem, depthView);
        makeFbImg(SHADOW_RES, SHADOW_RES, VK_FORMAT_D32_SFLOAT,
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                  VK_IMAGE_ASPECT_DEPTH_BIT, shadowImg, shadowMem, shadowView);

        // Depth-only Shadow Render Pass (transitions depth attachment -> DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        {
            VkAttachmentDescription sAtt{};
            sAtt.format = VK_FORMAT_D32_SFLOAT; sAtt.samples = VK_SAMPLE_COUNT_1_BIT;
            sAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; sAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            sAtt.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; sAtt.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            sAtt.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            sAtt.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            VkAttachmentReference sdRef{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription ssp{};
            ssp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            ssp.pDepthStencilAttachment = &sdRef;
            VkSubpassDependency deps[2] = {};
            deps[0].srcSubpass = VK_SUBPASS_EXTERNAL; deps[0].dstSubpass = 0;
            deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            deps[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            deps[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            deps[1].srcSubpass = 0; deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
            deps[1].srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            deps[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            VkRenderPassCreateInfo srpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            srpci.attachmentCount = 1; srpci.pAttachments = &sAtt;
            srpci.subpassCount = 1; srpci.pSubpasses = &ssp;
            srpci.dependencyCount = 2; srpci.pDependencies = deps;
            VK_CHECK(vkCreateRenderPass(dev, &srpci, nullptr, &rpShadow));

            VkFramebufferCreateInfo sfbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            sfbci.renderPass = rpShadow; sfbci.attachmentCount = 1; sfbci.pAttachments = &shadowView;
            sfbci.width = SHADOW_RES; sfbci.height = SHADOW_RES; sfbci.layers = 1;
            VK_CHECK(vkCreateFramebuffer(dev, &sfbci, nullptr, &fbShadow));
        }

        VkAttachmentDescription atts[2] = {};
        atts[0].format = VK_FORMAT_R16G16B16A16_SFLOAT; atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; atts[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        atts[1].format = VK_FORMAT_D32_SFLOAT; atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        VkAttachmentReference cRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1; sp.pColorAttachments = &cRef; sp.pDepthStencilAttachment = &dRef;
        VkSubpassDependency mDep{};
        mDep.srcSubpass = 0; mDep.dstSubpass = VK_SUBPASS_EXTERNAL;
        mDep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        mDep.dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        mDep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mDep.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 2; rpci.pAttachments = atts; rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        rpci.dependencyCount = 1; rpci.pDependencies = &mDep;
        VK_CHECK(vkCreateRenderPass(dev, &rpci, nullptr, &rp));

        VkImageView fbViews[2] = {colorView, depthView};
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp; fbci.attachmentCount = 2; fbci.pAttachments = fbViews;
        fbci.width = FB_W; fbci.height = FB_H; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, nullptr, &fb));

        uboWorld = create_buf(sizeof(univ::WorldUniformGPU), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        ssboMats = create_buf(sizeof(procmat::PlanetMatGPU) * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        rbFb     = create_buf(uint64_t(FB_W) * uint64_t(FB_H) * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        stgHeight = create_buf(512ull * 512ull * 4ull * sizeof(float), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        bufGrass  = create_buf(uint64_t(MAX_GRASS_BLADES) * sizeof(univ::GrassBladeGPU),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufGrassInd = create_buf(16ull,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        // Descriptors (0: WorldUBO, 1: MatSSBO, 2: AnisoSampler, 3: BC7 TexPool[], 4: ShadowMap, 5: TerrainHeightMap, 6: GrassSSBO)
        VkDescriptorSetLayoutBinding binds[7] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_SAMPLER,                1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          MAX_TEXTURES, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        };
        VkDescriptorBindingFlags bFlags[7] = {0, 0, 0, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0, 0};
        VkDescriptorSetLayoutBindingFlagsCreateInfo fciD{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        fciD.bindingCount = 7; fciD.pBindingFlags = bFlags;
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.pNext = &fciD; dslci.bindingCount = 7; dslci.pBindings = binds;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipeLayout));

        // Grass compute cull layout (0: WorldUBO, 1: TerrainHeightMap, 2: GrassOutSSBO, 3: IndirectCmdSSBO)
        {
            VkDescriptorSetLayoutBinding bG[4] = {
                {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            ci.bindingCount = 4; ci.pBindings = bG;
            VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dslGrass));
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pl.setLayoutCount = 1; pl.pSetLayouts = &dslGrass;
            VK_CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &plGrass));
        }

        // Post-processing compute descriptor layouts (Bloom + AgX Composite)
        {
            VkDescriptorSetLayoutBinding bB[2] = {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            ci.bindingCount = 2; ci.pBindings = bB;
            VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dslBloom));
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pl.setLayoutCount = 1; pl.pSetLayouts = &dslBloom;
            pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pcr;
            VK_CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &plBloom));

            VkDescriptorSetLayoutBinding bP[5] = {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            };
            ci.bindingCount = 5; ci.pBindings = bP;
            VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dslPost));
            pl.pSetLayouts = &dslPost;
            VK_CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &plPost));

            VkDescriptorSetLayoutBinding bA[3] = {
                {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            };
            ci.bindingCount = 3; ci.pBindings = bA;
            VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dslGtao));
            pl.pSetLayouts = &dslGtao;
            VK_CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &plGtao));
        }

        VkDescriptorPoolSize psz[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         6},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         8},
            {VK_DESCRIPTOR_TYPE_SAMPLER,                2},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          MAX_TEXTURES},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 26},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          16},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 24; dpci.poolSizeCount = 6; dpci.pPoolSizes = psz;
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &descPool));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

        // Allocate post-processing descriptor sets & bind static HDR/Bloom/LDR views
        for (int i = 0; i < BLOOM_MIPS; ++i) {
            dsai.pSetLayouts = &dslBloom;
            VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dsBloomDown[i]));
            VkDescriptorImageInfo iSrc{sampLinearClamp, (i == 0) ? colorView : bloomView[i - 1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iDst{VK_NULL_HANDLE, bloomView[i], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wb[2] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsBloomDown[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSrc, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsBloomDown[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDst, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(dev, 2, wb, 0, nullptr);
        }
        for (int i = 0; i < BLOOM_MIPS - 1; ++i) {
            dsai.pSetLayouts = &dslBloom;
            VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dsBloomUp[i]));
            VkDescriptorImageInfo iSrc{sampLinearClamp, bloomView[i + 1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iDst{VK_NULL_HANDLE, bloomView[i], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wb[2] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsBloomUp[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSrc, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsBloomUp[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDst, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(dev, 2, wb, 0, nullptr);
        }
        {
            dsai.pSetLayouts = &dslPost;
            VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dsPost));
            VkDescriptorImageInfo iH{sampLinearClamp, colorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iB{sampLinearClamp, bloomView[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iO{VK_NULL_HANDLE, ldrView, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iA{sampLinearClamp, aoView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iD{sampNearestClamp, depthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet wp[5] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPost, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iH, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPost, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iB, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPost, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iO, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPost, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iA, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPost, 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iD, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(dev, 5, wp, 0, nullptr);

            dsai.pSetLayouts = &dslGtao;
            VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dsGtao));
            VkDescriptorBufferInfo bUg{uboWorld.buf, 0, sizeof(univ::WorldUniformGPU)};
            VkDescriptorImageInfo iAoDst{VK_NULL_HANDLE, aoView, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wa[3] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsGtao, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bUg, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsGtao, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iD, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsGtao, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iAoDst, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(dev, 3, wa, 0, nullptr);
        }

        // Bind static buffer/sampler/shadow/heightmap/grass descriptors
        VkDescriptorBufferInfo bU{uboWorld.buf, 0, sizeof(univ::WorldUniformGPU)};
        VkDescriptorBufferInfo bM{ssboMats.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bGr{bufGrass.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bGi{bufGrassInd.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo iS{sampAniso, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorImageInfo iSh{sampShadow, shadowView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iHm{sampLinearClamp, terrainHeightView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet ws[6] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &iS, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iHm, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bGr, nullptr},
        };
        vkUpdateDescriptorSets(dev, 6, ws, 0, nullptr);

        dsai.pSetLayouts = &dslGrass;
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dsGrass));
        VkWriteDescriptorSet wg[4] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsGrass, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsGrass, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iHm, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsGrass, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bGr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsGrass, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bGi, nullptr},
        };
        vkUpdateDescriptorSets(dev, 4, wg, 0, nullptr);

        // Compile graphics pipelines (Sky, Opaque, Cutout + Opaque/Cutout Shadow Map Passes)
        auto mkMod = [&](const std::vector<uint32_t>& code) {
            VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            ci.codeSize = code.size() * 4; ci.pCode = code.data();
            VkShaderModule m = VK_NULL_HANDLE; VK_CHECK(vkCreateShaderModule(dev, &ci, nullptr, &m));
            return m;
        };
        auto make_gfx = [&](const char* vsSrc, const std::string& fsSrc, const char* tag,
                            bool hasVertexInput, bool depthWrite, VkCullModeFlags cull,
                            VkRenderPass targetRp, uint32_t vpW, uint32_t vpH,
                            bool isShadowPass, VkCompareOp depthOp = VK_COMPARE_OP_LESS_OR_EQUAL,
                            bool colorWrite = true) -> VkPipeline {
            auto vs = compile_glsl(vsSrc, shaderc_glsl_vertex_shader, (std::string(tag) + ".vert").c_str());
            VkShaderModule mv = mkMod(vs);
            VkShaderModule mf = VK_NULL_HANDLE;
            VkPipelineShaderStageCreateInfo st[2] = {};
            uint32_t nSt = 1;
            st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, mv, "main", nullptr};
            if (!fsSrc.empty()) {
                auto fs = compile_glsl(fsSrc.c_str(), shaderc_glsl_fragment_shader, (std::string(tag) + ".frag").c_str());
                mf = mkMod(fs);
                st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mf, "main", nullptr};
                nSt = 2;
            }
            VkVertexInputBindingDescription vb{0, sizeof(univ::UnivVert), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription va[4] = {
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(univ::UnivVert, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(univ::UnivVert, nrm)},
                {2, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(univ::UnivVert, uv)},
                {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(univ::UnivVert, extra)},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            if (hasVertexInput) {
                vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vb;
                vi.vertexAttributeDescriptionCount = 4; vi.pVertexAttributeDescriptions = va;
            }
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkViewport vp{0, 0, float(vpW), float(vpH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {vpW, vpH}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = cull;
            rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
            if (isShadowPass) {
                rs.depthBiasEnable = VK_TRUE;
                rs.depthBiasConstantFactor = 1.25f;
                rs.depthBiasSlopeFactor = 1.75f;
            }
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkPipelineDepthStencilStateCreateInfo dsS{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            dsS.depthTestEnable = VK_TRUE;
            dsS.depthWriteEnable = depthWrite ? VK_TRUE : VK_FALSE;
            dsS.depthCompareOp = depthOp;
            VkPipelineColorBlendAttachmentState cba{};
            cba.colorWriteMask = colorWrite ? 0xF : 0x0;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = isShadowPass ? 0 : 1;
            cb.pAttachments = isShadowPass ? nullptr : &cba;

            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            pci.stageCount = nSt; pci.pStages = st; pci.pVertexInputState = &vi;
            pci.pInputAssemblyState = &ia; pci.pViewportState = &vps; pci.pRasterizationState = &rs;
            pci.pMultisampleState = &ms; pci.pDepthStencilState = &dsS; pci.pColorBlendState = &cb;
            pci.layout = pipeLayout; pci.renderPass = targetRp;
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));
            vkDestroyShaderModule(dev, mv, nullptr);
            if (mf) vkDestroyShaderModule(dev, mf, nullptr);
            return pipe;
        };

        pipeSky          = make_gfx(univ::SHADER_UNIV_SKY_VERT,    univ::build_univ_sky_frag(),          "univ_sky",   false, false, VK_CULL_MODE_NONE, rp,       FB_W,       FB_H,       false);
        pipeDepthPrepass = make_gfx(univ::SHADER_UNIV_OBJ_VERT,    "",                                   "univ_zpre",  true,  true,  VK_CULL_MODE_NONE, rp,       FB_W,       FB_H,       false, VK_COMPARE_OP_LESS_OR_EQUAL, false);
        pipeOpaque       = make_gfx(univ::SHADER_UNIV_OBJ_VERT,    univ::build_univ_obj_frag(false),     "univ_opq",   true,  false, VK_CULL_MODE_NONE, rp,       FB_W,       FB_H,       false, VK_COMPARE_OP_EQUAL,         true);
        pipeCutout       = make_gfx(univ::SHADER_UNIV_OBJ_VERT,    univ::build_univ_obj_frag(true),      "univ_cut",   true,  true,  VK_CULL_MODE_NONE, rp,       FB_W,       FB_H,       false);
        pipeGrass        = make_gfx(univ::SHADER_UNIV_GRASS_VERT,  univ::build_univ_grass_frag(),        "univ_grass", false, true,  VK_CULL_MODE_NONE, rp,       FB_W,       FB_H,       false);
        pipeShadowOpaque = make_gfx(univ::SHADER_UNIV_SHADOW_VERT, "",                                   "univ_sh_op", true,  true,  VK_CULL_MODE_NONE, rpShadow, SHADOW_RES, SHADOW_RES, true);
        pipeShadowCutout = make_gfx(univ::SHADER_UNIV_SHADOW_VERT, univ::build_univ_shadow_cutout_frag(),"univ_sh_ct", true,  true,  VK_CULL_MODE_NONE, rpShadow, SHADOW_RES, SHADOW_RES, true);

        // Compile HDR Bloom, AgX Post-Processing & GPU Grass Cull compute pipelines
        auto make_comp = [&](const char* src, const char* tag, VkPipelineLayout layout) -> VkPipeline {
            auto spv = compile_glsl(src, shaderc_glsl_compute_shader, tag);
            VkShaderModule sm = mkMod(spv);
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
            ci.layout = layout;
            VkPipeline p = VK_NULL_HANDLE;
            VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
            vkDestroyShaderModule(dev, sm, nullptr);
            return p;
        };
        pipeBloomDown = make_comp(univ::SHADER_UNIV_BLOOM_DOWN, "univ_bloom_down.comp", plBloom);
        pipeBloomUp   = make_comp(univ::SHADER_UNIV_BLOOM_UP,   "univ_bloom_up.comp",   plBloom);
        pipePostAgx   = make_comp(univ::SHADER_UNIV_POST_AGX,   "univ_post_agx.comp",   plPost);
        pipeGtao      = make_comp(univ::SHADER_UNIV_GTAO,       "univ_gtao.comp",       plGtao);
        pipeGrassCull = make_comp(univ::SHADER_UNIV_GRASS_CULL, "univ_grass_cull.comp", plGrass);

        encoder.init(pd, dev, qFam, queue, 512);
        synth.init(pd, dev, qFam, queue, 512, encoder.scratch_y0_view(), encoder.scratch_y1_view());
    }

    void destroy() {
        vkDeviceWaitIdle(dev);
        for (auto& t : worldTex) destroy_bc7_tex(t);
        synth.destroy();
        encoder.destroy();
        for (auto p : {pipeSky, pipeDepthPrepass, pipeOpaque, pipeCutout, pipeGrass, pipeShadowOpaque, pipeShadowCutout,
                       pipeBloomDown, pipeBloomUp, pipePostAgx, pipeGtao, pipeGrassCull})
            if (p) vkDestroyPipeline(dev, p, nullptr);
        if (plGtao) vkDestroyPipelineLayout(dev, plGtao, nullptr);
        if (dslGtao) vkDestroyDescriptorSetLayout(dev, dslGtao, nullptr);
        if (plGrass) vkDestroyPipelineLayout(dev, plGrass, nullptr);
        if (dslGrass) vkDestroyDescriptorSetLayout(dev, dslGrass, nullptr);
        if (plPost) vkDestroyPipelineLayout(dev, plPost, nullptr);
        if (dslPost) vkDestroyDescriptorSetLayout(dev, dslPost, nullptr);
        if (plBloom) vkDestroyPipelineLayout(dev, plBloom, nullptr);
        if (dslBloom) vkDestroyDescriptorSetLayout(dev, dslBloom, nullptr);
        if (pipeLayout) vkDestroyPipelineLayout(dev, pipeLayout, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (descPool) vkDestroyDescriptorPool(dev, descPool, nullptr);
        destroy_buf(vbOpaque); destroy_buf(ibOpaque); destroy_buf(vbCutout); destroy_buf(ibCutout);
        destroy_buf(uboWorld); destroy_buf(ssboMats); destroy_buf(rbFb); destroy_buf(stgHeight);
        destroy_buf(bufGrass); destroy_buf(bufGrassInd);
        if (aoView) vkDestroyImageView(dev, aoView, nullptr);
        if (aoImg) vkDestroyImage(dev, aoImg, nullptr);
        if (aoMem) vkFreeMemory(dev, aoMem, nullptr);
        if (terrainHeightView) vkDestroyImageView(dev, terrainHeightView, nullptr);
        if (terrainHeightImg) vkDestroyImage(dev, terrainHeightImg, nullptr);
        if (terrainHeightMem) vkFreeMemory(dev, terrainHeightMem, nullptr);
        for (int i = 0; i < BLOOM_MIPS; ++i) {
            if (bloomView[i]) vkDestroyImageView(dev, bloomView[i], nullptr);
            if (bloomImg[i]) vkDestroyImage(dev, bloomImg[i], nullptr);
            if (bloomMem[i]) vkFreeMemory(dev, bloomMem[i], nullptr);
        }
        if (ldrView) vkDestroyImageView(dev, ldrView, nullptr);
        if (ldrImg) vkDestroyImage(dev, ldrImg, nullptr);
        if (ldrMem) vkFreeMemory(dev, ldrMem, nullptr);
        if (fbShadow) vkDestroyFramebuffer(dev, fbShadow, nullptr);
        if (rpShadow) vkDestroyRenderPass(dev, rpShadow, nullptr);
        if (shadowView) vkDestroyImageView(dev, shadowView, nullptr);
        if (shadowImg) vkDestroyImage(dev, shadowImg, nullptr);
        if (shadowMem) vkFreeMemory(dev, shadowMem, nullptr);
        if (fb) vkDestroyFramebuffer(dev, fb, nullptr);
        if (rp) vkDestroyRenderPass(dev, rp, nullptr);
        if (colorView) vkDestroyImageView(dev, colorView, nullptr);
        if (colorImg) vkDestroyImage(dev, colorImg, nullptr);
        if (colorMem) vkFreeMemory(dev, colorMem, nullptr);
        if (depthView) vkDestroyImageView(dev, depthView, nullptr);
        if (depthImg) vkDestroyImage(dev, depthImg, nullptr);
        if (depthMem) vkFreeMemory(dev, depthMem, nullptr);
        if (sampNearestClamp) vkDestroySampler(dev, sampNearestClamp, nullptr);
        if (sampLinearClamp) vkDestroySampler(dev, sampLinearClamp, nullptr);
        if (sampShadow) vkDestroySampler(dev, sampShadow, nullptr);
        if (sampAniso) vkDestroySampler(dev, sampAniso, nullptr);
        if (tsPool) vkDestroyQueryPool(dev, tsPool, nullptr);
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (cmdPool) vkDestroyCommandPool(dev, cmdPool, nullptr);
        if (dev) vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
    }

    // Bake all 10 procedural materials of a PlanetGenome directly on GPU -> JTC-Direct-BC7 + Toksvig!
    struct WorldBakeStats {
        double synthMs = 0.0, encMs = 0.0, totalMs = 0.0;
        uint64_t bc7Bytes = 0;
    };
    WorldBakeStats bake_world_palette(const univ::PlanetGenome& g, double rdLambda = 10.0) {
        WorldBakeStats st{};
        vkDeviceWaitIdle(dev);
        for (int i = 0; i < univ::PLANET_TOTAL_MATS; ++i) {
            destroy_bc7_tex(worldTex[i]);
            bool isFol = (i >= univ::PLANET_SURFACE_MATS);
            double sMs = 0.0;
            uint32_t mFlags = 1u; // hasCh7
            if (!isFol) {
                sMs = synth.synthesize_material_into_scratch(g.surfaceMats[i], MAT_RES, MAT_RES);
                if (g.surfaceMats[i].flags & 1u) mFlags |= 4u; // emissive veins
            } else {
                const auto& fg = g.foliageMats[i - univ::PLANET_SURFACE_MATS];
                sMs = synth.synthesize_foliage_into_scratch(fg, MAT_RES, MAT_RES);
                mFlags |= 2u; // cutout/foliage
                if (fg.flags & 1u) mFlags |= 4u; // bioluminescent
                if (fg.flags & 2u) mFlags |= 8u; // crystalline sheen
            }
            st.synthMs += sMs;

            auto t0 = std::chrono::steady_clock::now();
            auto& tx = worldTex[i];
            auto allocFn = [&](int chosenDiv, int nm0, int w1, int h1, int nm1,
                               VkImage& p0, VkImageView& v0, VkImage& p1, VkImageView& v1) {
                tx.chosenDiv = chosenDiv;
                create_bc7_img(MAT_RES, MAT_RES, uint32_t(nm0), tx.p0, tx.m0, tx.v0);
                create_bc7_img(uint32_t(w1), uint32_t(h1), uint32_t(nm1), tx.p1, tx.m1, tx.v1);
                p0 = tx.p0; v0 = tx.v0; p1 = tx.p1; v1 = tx.v1;
            };
            auto& pm = worldMats[i];
            std::memset(&pm, 0, sizeof(pm));
            tx.bytes = encoder.encode_from_gpu_images_adaptive(
                MAT_RES, MAT_RES, /*hasCh7=*/true, rdLambda, allocFn,
                pm.M0, pm.M1, pm.bias, &tx.chosenDiv, /*toksvigNormals=*/true,
                pm.latMean0, pm.latMean1);
            pm.tex0Idx = uint32_t(i * 2);
            pm.tex1Idx = uint32_t(i * 2 + 1);
            pm.flags = mFlags;
            auto t1 = std::chrono::steady_clock::now();
            st.encMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
            st.bc7Bytes += tx.bytes;
        }
        st.totalMs = st.synthMs + st.encMs;

        // Upload material SSBO & bind all 20 BC7 texture views to descriptor array!
        upload_buf(ssboMats, worldMats.data(), sizeof(worldMats));
        VkDescriptorImageInfo imgs[univ::PLANET_TOTAL_MATS * 2];
        for (int i = 0; i < univ::PLANET_TOTAL_MATS; ++i) {
            imgs[i * 2 + 0] = {VK_NULL_HANDLE, worldTex[i].v0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            imgs[i * 2 + 1] = {VK_NULL_HANDLE, worldTex[i].v1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds; w.dstBinding = 3; w.dstArrayElement = 0;
        w.descriptorCount = univ::PLANET_TOTAL_MATS * 2;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        w.pImageInfo = imgs;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
        return st;
    }

    void upload_world_mesh(const univ::MeshData& m) {
        vkDeviceWaitIdle(dev);
        destroy_buf(vbOpaque); destroy_buf(ibOpaque);
        destroy_buf(vbCutout); destroy_buf(ibCutout);
        numOpaqueIdx = uint32_t(m.opaqueIdx.size());
        numCutoutIdx = uint32_t(m.cutoutIdx.size());
        std::vector<Buf> stagingBufs;
        struct CopyJob { VkBuffer src, dst; VkDeviceSize sz; };
        std::vector<CopyJob> copyJobs;
        auto stage_to_vram = [&](Buf& dstBuf, const void* data, uint64_t sz, VkBufferUsageFlags usage) {
            Buf stg = create_buf(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            upload_buf(stg, data, sz);
            dstBuf = create_buf(sz, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            copyJobs.push_back({stg.buf, dstBuf.buf, sz});
            stagingBufs.push_back(stg);
        };
        if (!m.opaqueVerts.empty()) {
            stage_to_vram(vbOpaque, m.opaqueVerts.data(), m.opaqueVerts.size() * sizeof(univ::UnivVert), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            stage_to_vram(ibOpaque, m.opaqueIdx.data(),   m.opaqueIdx.size() * sizeof(uint32_t),        VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        }
        if (!m.cutoutVerts.empty()) {
            stage_to_vram(vbCutout, m.cutoutVerts.data(), m.cutoutVerts.size() * sizeof(univ::UnivVert), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            stage_to_vram(ibCutout, m.cutoutIdx.data(),   m.cutoutIdx.size() * sizeof(uint32_t),        VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        }

        // Upload 512x512x4 RGBA32F geomorphology map (Height, Thermal Talus, D8 Flow, RidgeMap)!
        activeTerrainHalfExtent = (m.terrainHeight512.size() == 512u * 512u * 4u) ? m.terrainHalfExtent : 0.0f;
        if (m.terrainHeight512.size() == 512u * 512u * 4u) {
            upload_buf(stgHeight, m.terrainHeight512.data(), 512ull * 512ull * 4ull * sizeof(float));
        } else {
            std::vector<float> flat(512u * 512u * 4u, 0.0f);
            for (size_t i = 0; i < 512u * 512u; ++i) {
                flat[i * 4u + 0u] = -1e4f;
                flat[i * 4u + 3u] = 0.5f;
            }
            upload_buf(stgHeight, flat.data(), 512ull * 512ull * 4ull * sizeof(float));
        }
        VK_CHECK(vkResetCommandBuffer(cmdBuf, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmdBuf, &bi));
        for (const auto& j : copyJobs) {
            VkBufferCopy bc{0, 0, j.sz};
            vkCmdCopyBuffer(cmdBuf, j.src, j.dst, 1, &bc);
        }
        auto imgBar = [&](VkImage img, VkImageLayout oldL, VkImageLayout newL,
                          VkAccessFlags srcA, VkAccessFlags dstA,
                          VkPipelineStageFlags srcS, VkPipelineStageFlags dstS) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = srcA; b.dstAccessMask = dstA;
            b.oldLayout = oldL; b.newLayout = newL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmdBuf, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
        };
        imgBar(terrainHeightImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy rg{};
        rg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rg.imageExtent = {512, 512, 1};
        vkCmdCopyBufferToImage(cmdBuf, stgHeight.buf, terrainHeightImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg);
        imgBar(terrainHeightImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        VK_CHECK(vkEndCommandBuffer(cmdBuf));
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmdBuf;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        for (auto& stg : stagingBufs) destroy_buf(stg);
    }

    double render_world_frame(const univ::PlanetGenome& g, univ::Vec3 eye, univ::Vec3 target,
                              std::vector<uint8_t>* outRGBA = nullptr,
                              univ::Vec3 shFocus = {0.0f, 3.0f, -14.0f}, float shExtent = 68.0f) {
        Mat4 view = mat4_lookat(eye, target, {0, 1, 0});
        Mat4 proj = mat4_persp_vk(52.0f, float(FB_W) / float(FB_H), 0.25f, 650.0f);
        Mat4 vp   = mat4_mul(proj, view);
        Mat4 ivp  = mat4_inv(vp);

        // Directional Sun Shadow Camera (tight orthographic frustum covering scene or close-up specimen)
        univ::Vec3 sunD = univ::norm3(univ::Vec3{g.sunDir[0], g.sunDir[1], g.sunDir[2]});
        univ::Vec3 shEye = shFocus + sunD * (shExtent * 1.7f);
        univ::Vec3 shUp  = (std::fabs(sunD.y) > 0.92f) ? univ::Vec3{0, 0, 1} : univ::Vec3{0, 1, 0};
        Mat4 lView = mat4_lookat(shEye, shFocus, shUp);
        Mat4 lProj = mat4_ortho_vk(-shExtent, shExtent, -shExtent, shExtent, 2.0f, shExtent * 3.6f);
        Mat4 lvp   = mat4_mul(lProj, lView);

        univ::WorldUniformGPU u{};
        std::memcpy(u.viewProj, vp.m, 64);
        std::memcpy(u.invViewProj, ivp.m, 64);
        std::memcpy(u.lightViewProj, lvp.m, 64);
        u.camPos[0]=eye.x; u.camPos[1]=eye.y; u.camPos[2]=eye.z; u.camPos[3]=g.rockSlopeThresh;
        u.sunDir[0]=g.sunDir[0]; u.sunDir[1]=g.sunDir[1]; u.sunDir[2]=g.sunDir[2]; u.sunDir[3]=g.sunIntensity;
        u.sunColor[0]=g.sunColor[0]; u.sunColor[1]=g.sunColor[1]; u.sunColor[2]=g.sunColor[2]; u.sunColor[3]=g.atmoDensity;
        u.skyZenith[0]=g.skyZenith[0]; u.skyZenith[1]=g.skyZenith[1]; u.skyZenith[2]=g.skyZenith[2]; u.skyZenith[3]=g.starVisibility;
        u.skyHorizon[0]=g.skyHorizon[0]; u.skyHorizon[1]=g.skyHorizon[1]; u.skyHorizon[2]=g.skyHorizon[2]; u.skyHorizon[3]=g.fogDensity;
        u.fogColor[0]=g.fogColor[0]; u.fogColor[1]=g.fogColor[1]; u.fogColor[2]=g.fogColor[2]; u.fogColor[3]=g.highlandStart;
        u.liquidColor[0]=g.liquidColor[0]; u.liquidColor[1]=g.liquidColor[1]; u.liquidColor[2]=g.liquidColor[2]; u.liquidColor[3]=g.liquidEmissive;
        u.ringParams[0]=g.ringColor[0]; u.ringParams[1]=g.ringColor[1]; u.ringParams[2]=g.ringColor[2];
        u.ringParams[3]=g.hasRings ? g.ringTilt : 0.0f;
        u.compDir[0]=g.companionDir[0]; u.compDir[1]=g.companionDir[1]; u.compDir[2]=g.companionDir[2];
        u.compDir[3]=g.hasCompanion ? g.companionRadius : 0.0f;
        u.compColor[0]=g.companionColor[0]; u.compColor[1]=g.companionColor[1]; u.compColor[2]=g.companionColor[2]; u.compColor[3]=g.hasLiquid ? g.liquidLevel : -999.0f;
        u.extraParams[0] = activeTerrainHalfExtent;
        u.extraParams[1] = (activeTerrainHalfExtent > 1.0f && g.atmoDensity > 0.35f) ? 0.85f : 0.0f;
        u.extraParams[2] = 0.0f; u.extraParams[3] = 0.0f;

        // Wave 2: Derive biome-authentic GPU Bezier meadow grass DNA directly from PlanetGenome physics!
        u.grassParams[0] = 0.0f; u.grassParams[1] = 0.65f; u.grassParams[2] = 40.0f; u.grassParams[3] = 0.0f;
        u.grassBaseCol[0] = 0.09f; u.grassBaseCol[1] = 0.24f; u.grassBaseCol[2] = 0.06f; u.grassBaseCol[3] = 0.0f;
        u.grassTipCol[0]  = 0.28f; u.grassTipCol[1]  = 0.50f; u.grassTipCol[2]  = 0.11f; u.grassTipCol[3]  = 0.65f;
        if (activeTerrainHalfExtent > 1.0f && g.floraDensity > 0.05f && g.atmoDensity > 0.25f && g.physics.insolation >= 0.22f) {
            if (g.terrain.duneAmp > 2.0f && g.hasLiquid) {
                // Sahara Oasis: lush shoreline reeds/sedge tightly hugging the damp turquoise water!
                u.grassParams[0] = 0.85f; u.grassParams[1] = 0.70f; u.grassParams[2] = g.liquidLevel + 2.2f;
                u.grassBaseCol[0] = 0.12f; u.grassBaseCol[1] = 0.25f; u.grassBaseCol[2] = 0.07f; u.grassBaseCol[3] = 1.85f;
                u.grassTipCol[0]  = 0.34f; u.grassTipCol[1]  = 0.44f; u.grassTipCol[2]  = 0.14f; u.grassTipCol[3]  = 0.80f;
            } else if (g.liquidEmissive > 0.5f) {
                // Basalt Caldera: hardy dark Icelandic mossy sedge on highland ledges
                u.grassParams[0] = 0.24f; u.grassParams[1] = 0.38f; u.grassParams[2] = g.highlandStart + 8.0f;
                u.grassBaseCol[0] = 0.08f; u.grassBaseCol[1] = 0.14f; u.grassBaseCol[2] = 0.05f; u.grassBaseCol[3] = 0.0f;
                u.grassTipCol[0]  = 0.22f; u.grassTipCol[1]  = 0.28f; u.grassTipCol[2]  = 0.09f; u.grassTipCol[3]  = 0.90f;
            } else if (g.physics.xenobiology > 0.35f) {
                // Xeno Twilight: alien indigo-to-bioluminescent-cyan meadow fronds!
                u.grassParams[0] = 0.74f; u.grassParams[1] = 0.78f; u.grassParams[2] = g.highlandStart + 20.0f; u.grassParams[3] = 1.45f;
                u.grassBaseCol[0] = 0.08f; u.grassBaseCol[1] = 0.12f; u.grassBaseCol[2] = 0.24f; u.grassBaseCol[3] = 0.0f;
                u.grassTipCol[0]  = 0.18f; u.grassTipCol[1]  = 0.85f; u.grassTipCol[2]  = 0.95f; u.grassTipCol[3]  = 0.55f;
            } else if (g.physics.hydrosphere < 0.18f) {
                // Red Rock Mesa: sparse golden-ochre desert bunchgrass & sagebrush tufts
                u.grassParams[0] = 0.28f; u.grassParams[1] = 0.44f; u.grassParams[2] = g.highlandStart + 14.0f;
                u.grassBaseCol[0] = 0.18f; u.grassBaseCol[1] = 0.17f; u.grassBaseCol[2] = 0.07f; u.grassBaseCol[3] = 0.0f;
                u.grassTipCol[0]  = 0.46f; u.grassTipCol[1]  = 0.38f; u.grassTipCol[2]  = 0.15f; u.grassTipCol[3]  = 0.70f;
            } else {
                // Alpine Valley, Guilin Karst, Mangrove Atoll: lush emerald-to-sunlit-gold meadows!
                u.grassParams[0] = std::clamp(0.68f + 0.22f * g.floraDensity, 0.55f, 0.92f);
                u.grassParams[1] = 0.56f + 0.26f * std::clamp(g.physics.hydrosphere, 0.0f, 1.0f);
                u.grassParams[2] = (g.highlandStart < 30.0f) ? (g.highlandStart + 2.5f) : 65.0f;
                u.grassBaseCol[0] = 0.07f; u.grassBaseCol[1] = 0.22f; u.grassBaseCol[2] = 0.05f; u.grassBaseCol[3] = 0.0f;
                u.grassTipCol[0]  = 0.26f; u.grassTipCol[1]  = 0.48f; u.grassTipCol[2]  = 0.10f; u.grassTipCol[3]  = 0.65f;
            }
        }
        upload_buf(uboWorld, &u, sizeof(u));

        VK_CHECK(vkResetCommandBuffer(cmdBuf, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmdBuf, &bi));
        vkCmdResetQueryPool(cmdBuf, tsPool, 0, 8);
        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsPool, 0);

        VkDeviceSize zero = 0;

        // Pass 1: 2048x2048 Directional Sun Shadow Map (Opaque + Alpha-Cutout Foliage/Flowers)
        {
            VkClearValue sClr{};
            sClr.depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo srbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            srbi.renderPass = rpShadow; srbi.framebuffer = fbShadow;
            srbi.renderArea = {{0, 0}, {SHADOW_RES, SHADOW_RES}};
            srbi.clearValueCount = 1; srbi.pClearValues = &sClr;
            vkCmdBeginRenderPass(cmdBuf, &srbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &ds, 0, nullptr);
            if (numOpaqueIdx > 0) {
                vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeShadowOpaque);
                vkCmdBindVertexBuffers(cmdBuf, 0, 1, &vbOpaque.buf, &zero);
                vkCmdBindIndexBuffer(cmdBuf, ibOpaque.buf, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(cmdBuf, numOpaqueIdx, 1, 0, 0, 0);
            }
            if (numCutoutIdx > 0) {
                vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeShadowCutout);
                vkCmdBindVertexBuffers(cmdBuf, 0, 1, &vbCutout.buf, &zero);
                vkCmdBindIndexBuffer(cmdBuf, ibCutout.buf, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(cmdBuf, numCutoutIdx, 1, 0, 0, 0);
            }
            vkCmdEndRenderPass(cmdBuf);
        }
        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 1);

        // Pass 1b: GPU Compute Grass Carpet Scatter & Frustum Cull (zero CPU geometry!)
        uint32_t initInd[4] = {27u, 0u, 0u, 0u};
        vkCmdUpdateBuffer(cmdBuf, bufGrassInd.buf, 0, sizeof(initInd), initInd);
        {
            VkBufferMemoryBarrier b0{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            b0.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b0.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            b0.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b0.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b0.buffer = bufGrassInd.buf; b0.offset = 0; b0.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &b0, 0, nullptr);
        }
        if (u.grassParams[0] > 0.01f) {
            vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeGrassCull);
            vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, plGrass, 0, 1, &dsGrass, 0, nullptr);
            vkCmdDispatch(cmdBuf, 16u, 16u, 1u); // 256x256 candidate blades
        }
        {
            VkBufferMemoryBarrier b1[2] = {};
            b1[0] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, bufGrass.buf, 0, VK_WHOLE_SIZE};
            b1[1] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, bufGrassInd.buf, 0, VK_WHOLE_SIZE};
            vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                                 0, 0, nullptr, 2, b1, 0, nullptr);
        }
        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 2);

        // Pass 2: Main 1080p HDR PBR Render Pass with 8-tap Vogel-Disk PCF Shadows + GPU Bezier Grass!
        VkClearValue clr[2] = {};
        clr[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        clr[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rbi.renderPass = rp; rbi.framebuffer = fb; rbi.renderArea = {{0, 0}, {FB_W, FB_H}};
        rbi.clearValueCount = 2; rbi.pClearValues = clr;
        vkCmdBeginRenderPass(cmdBuf, &rbi, VK_SUBPASS_CONTENTS_INLINE);

        vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &ds, 0, nullptr);

        if (numOpaqueIdx > 0) {
            // Early-Z Depth Pre-Pass (vertex-only, 0 color writes -> eliminates all opaque terrain/foliage overdraw!)
            vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeDepthPrepass);
            vkCmdBindVertexBuffers(cmdBuf, 0, 1, &vbOpaque.buf, &zero);
            vkCmdBindIndexBuffer(cmdBuf, ibOpaque.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmdBuf, numOpaqueIdx, 1, 0, 0, 0);

            vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeOpaque);
            vkCmdDrawIndexed(cmdBuf, numOpaqueIdx, 1, 0, 0, 0);
        }
        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 3);
        if (u.grassParams[0] > 0.01f) {
            vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeGrass);
            vkCmdDrawIndirect(cmdBuf, bufGrassInd.buf, 0, 1, 16);
        }
        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 4);
        if (numCutoutIdx > 0) {
            vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeCutout);
            vkCmdBindVertexBuffers(cmdBuf, 0, 1, &vbCutout.buf, &zero);
            vkCmdBindIndexBuffer(cmdBuf, ibCutout.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmdBuf, numCutoutIdx, 1, 0, 0, 0);
        }
        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 5);
        // Draw skybox LAST with Early-Z (depth <= 1.0, write=false): hardware culls ~70% of volumetric cloud pixels!
        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeSky);
        vkCmdDraw(cmdBuf, 3, 1, 0, 0);
        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 6);
        vkCmdEndRenderPass(cmdBuf);

        // Pass 3: 4-Mip Karis-Weighted HDR Bloom + AgX Punchy Filmic Tone Mapping!
        auto imgBar = [&](VkImage img, VkImageLayout oldL, VkImageLayout newL,
                          VkAccessFlags srcA, VkAccessFlags dstA,
                          VkPipelineStageFlags srcS, VkPipelineStageFlags dstS) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = srcA; b.dstAccessMask = dstA;
            b.oldLayout = oldL; b.newLayout = newL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmdBuf, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
        };

        // Pass 3a: Half-Res Depth-Buffer GTAO + Screen-Space Micro Sun Contact Shadows (960x540)
        imgBar(aoImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeGtao);
        vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, plGtao, 0, 1, &dsGtao, 0, nullptr);
        struct GtaoPC { int W, H; float aoRad, csDist; } gpc{int(FB_W / 2), int(FB_H / 2), 1.45f, 0.85f};
        vkCmdPushConstants(cmdBuf, plGtao, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &gpc);
        vkCmdDispatch(cmdBuf, uint32_t((FB_W / 2 + 7) / 8), uint32_t((FB_H / 2 + 7) / 8), 1);
        imgBar(aoImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        // Pass 3b: Bloom downsample pyramid (1920x1080 HDR -> 960 -> 480 -> 240 -> 120)
        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeBloomDown);
        for (int i = 0; i < BLOOM_MIPS; ++i) {
            imgBar(bloomImg[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                   0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, plBloom, 0, 1, &dsBloomDown[i], 0, nullptr);
            int pc[4] = {bloomW[i], bloomH[i], (i == 0) ? 1 : 0, 0};
            vkCmdPushConstants(cmdBuf, plBloom, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cmdBuf, uint32_t((bloomW[i] + 7) / 8), uint32_t((bloomH[i] + 7) / 8), 1);
            imgBar(bloomImg[i], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        // Bloom tent-filter upsample pyramid (120 -> 240 -> 480 -> 960)
        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeBloomUp);
        for (int i = BLOOM_MIPS - 2; i >= 0; --i) {
            imgBar(bloomImg[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                   VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, plBloom, 0, 1, &dsBloomUp[i], 0, nullptr);
            int pc[4] = {bloomW[i], bloomH[i], 0, 0};
            vkCmdPushConstants(cmdBuf, plBloom, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cmdBuf, uint32_t((bloomW[i] + 7) / 8), uint32_t((bloomH[i] + 7) / 8), 1);
            imgBar(bloomImg[i], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        // Final HDR + Bloom -> AgX Punchy Filmic Composite -> ldrImg (R8G8B8A8_UNORM)
        imgBar(ldrImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipePostAgx);
        vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, plPost, 0, 1, &dsPost, 0, nullptr);
        struct PostPC { int W, H; float bloomStr, exposure; } ppc{FB_W, FB_H, 0.045f, 1.22f};
        vkCmdPushConstants(cmdBuf, plPost, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &ppc);
        vkCmdDispatch(cmdBuf, uint32_t((FB_W + 7) / 8), uint32_t((FB_H + 7) / 8), 1);
        imgBar(ldrImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

        vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 7);

        if (outRGBA) {
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {FB_W, FB_H, 1};
            vkCmdCopyImageToBuffer(cmdBuf, ldrImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbFb.buf, 1, &r);
        }
        VK_CHECK(vkEndCommandBuffer(cmdBuf));
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmdBuf;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

        uint64_t ts[8] = {};
        VK_CHECK(vkGetQueryPoolResults(dev, tsPool, 0, 8, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT));
        for (int i = 0; i < 7; ++i) lastPassMs[i] = double(ts[i + 1] - ts[i]) * tsPeriodNs * 1e-6;
        if (outRGBA) {
            outRGBA->resize(size_t(FB_W) * size_t(FB_H) * 4);
            void* ptr = nullptr;
            VK_CHECK(vkMapMemory(dev, rbFb.mem, 0, outRGBA->size(), 0, &ptr));
            std::memcpy(outRGBA->data(), ptr, outRGBA->size());
            vkUnmapMemory(dev, rbFb.mem);
        }
        return double(ts[7] - ts[0]) * tsPeriodNs * 1e-6;
    }
};

// -----------------------------------------------------------------------------
// Main: Generate 32-Asset Taxonomy Catalog + 6 Diverse Procedural Planets/Moons
// -----------------------------------------------------------------------------
int main(int argc, char** argv) {
    try {
        uint64_t customSeed = 0;
        bool hasCustomSeed = false;
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], "--seed") == 0) {
                customSeed = std::strtoull(argv[i + 1], nullptr, 0);
                hasCustomSeed = true;
            }
        }

        UniverseApp app;
        app.init();

        std::printf("===========================================================================\n");
        std::printf("  Infinite Procedural Universe Generator (Rocks, Minerals, Soils, Flora)\n");
        std::printf("  GPU: %s | 1920x1080 | Zero-Copy GPU -> JTC-Direct-BC7 + Toksvig\n", app.gpuName.c_str());
        std::printf("===========================================================================\n\n");

        // ---------------------------------------------------------------------
        // [1/2] Synthesize 32 Unique Procedural Asset Swatches (4 Rows x 8 Cols)
        //   Row 0: 8 Rocks & Minerals (crystalline, fractured, stratified, metallic/gem ores)
        //   Row 1: 8 Soils, Dirt & Regoliths (humus, cracked mud, salt, sand, ash, mycelium, ice)
        //   Row 2: 8 Trees, Barks, Woods & Leaves (bark, birch, alien bark, wood, broadleaf, needles, frond)
        //   Row 3: 8 Flowers, Fungi & Exotic Flora (flowers, orchids, bells, mushroom caps, cacti, crystals)
        // ---------------------------------------------------------------------
        std::printf("[1/2] Generating 32-Asset Procedural Taxonomy Catalog (256x256 GPU PBR Swatches)...\n");
        struct SwatchMeta { std::string category; std::string label; uint64_t seed; double synthMs; };
        std::vector<SwatchMeta> swatches;
        const int SW = 256;

        auto emit_mat_swatch = [&](const std::string& cat, const std::string& lbl,
                                   uint64_t sd, const univ::MaterialGenomeGPU& mg) {
            int idx = int(swatches.size());
            double ms = app.synth.synthesize_material_into_scratch(mg, SW, SW);
            auto rgb = app.synth.readback_lit_swatch(app.encoder.scratch_y0_image(), app.encoder.scratch_y1_image(),
                                                     SW, SW, false, (mg.flags & 1u) != 0u);
            char fn[128]; std::snprintf(fn, sizeof(fn), "results/univ_swatch_%02d.ppm", idx);
            write_ppm_rgb(fn, SW, SW, rgb);
            swatches.push_back({cat, lbl, sd, ms});
        };
        auto emit_fol_swatch = [&](const std::string& cat, const std::string& lbl,
                                   uint64_t sd, const univ::FoliageGenomeGPU& fg) {
            int idx = int(swatches.size());
            double ms = app.synth.synthesize_foliage_into_scratch(fg, SW, SW);
            bool isCut = (fg.family <= univ::FFAM_FLOWER_BLOSSOM);
            auto rgb = app.synth.readback_lit_swatch(app.encoder.scratch_y0_image(), app.encoder.scratch_y1_image(),
                                                     SW, SW, isCut, (fg.flags & 1u) != 0u);
            char fn[128]; std::snprintf(fn, sizeof(fn), "results/univ_swatch_%02d.ppm", idx);
            write_ppm_rgb(fn, SW, SW, rgb);
            swatches.push_back({cat, lbl, sd, ms});
        };

        // Row 0: 8 diverse Rocks & Minerals
        const int rockFams[8] = {0, 1, 2, 3, 3, 3, 2, 0};
        const char* rockNames[8] = {"Pink Granite", "Vesicular Basalt", "Red Sandstone", "Gold-Quartz Ore",
                                    "Malachite Copper", "Xeno Amethyst", "Banded Slate", "Emerald Gneiss"};
        for (int i = 0; i < 8; ++i) {
            uint64_t sd = 0x10001ull + uint64_t(i) * 7919ull;
            auto mg = univ::generate_rock_mineral_genome(sd, rockFams[i]);
            if (i == 0) { mg.colA[0]=0.62f; mg.colA[1]=0.48f; mg.colA[2]=0.44f; mg.colB[0]=0.44f; mg.colB[1]=0.37f; mg.colB[2]=0.35f; mg.colC[0]=0.14f; mg.colC[1]=0.12f; mg.colC[2]=0.12f; }
            if (i == 2) { mg.colA[0]=0.62f; mg.colA[1]=0.26f; mg.colA[2]=0.13f; mg.colB[0]=0.36f; mg.colB[1]=0.14f; mg.colB[2]=0.07f; mg.colC[0]=0.82f; mg.colC[1]=0.52f; mg.colC[2]=0.28f; }
            if (i == 3) { mg.colC[0]=0.96f; mg.colC[1]=0.78f; mg.colC[2]=0.22f; mg.pbr[3]=0.95f; mg.flags=2u; }
            if (i == 4) { mg.colC[0]=0.12f; mg.colC[1]=0.78f; mg.colC[2]=0.56f; mg.pbr[3]=0.65f; mg.flags=2u; }
            if (i == 5) { mg.colC[0]=0.72f; mg.colC[1]=0.26f; mg.colC[2]=0.98f; mg.colC[3]=0.90f; mg.flags=3u; }
            if (i == 7) { mg.colA[0]=0.26f; mg.colA[1]=0.38f; mg.colA[2]=0.32f; mg.colB[0]=0.45f; mg.colB[1]=0.58f; mg.colB[2]=0.48f; }
            emit_mat_swatch("Rocks & Minerals", rockNames[i], sd, mg);
        }

        // Row 1: 8 diverse Soils, Dirts & Regoliths
        const int soilFams[8] = {4, 5, 5, 6, 6, 4, 7, 7};
        const char* soilNames[8] = {"Forest Loam+Moss", "Cracked Clay", "Alkali Salt Pan", "Desert Sand Dunes",
                                    "Volcanic Tephra", "Alien Mycelium", "Glacier Blue Ice", "Methane Frost"};
        for (int i = 0; i < 8; ++i) {
            uint64_t sd = 0x20001ull + uint64_t(i) * 6151ull;
            auto mg = univ::generate_soil_dirt_genome(sd, soilFams[i]);
            if (i == 0) { mg.colA[0]=0.22f; mg.colA[1]=0.16f; mg.colA[2]=0.11f; mg.colC[0]=0.18f; mg.colC[1]=0.36f; mg.colC[2]=0.11f; mg.veins[2]=0.68f; }
            if (i == 2) { mg.colA[0]=0.84f; mg.colA[1]=0.80f; mg.colA[2]=0.72f; mg.colC[0]=0.42f; mg.colC[1]=0.36f; mg.colC[2]=0.28f; }
            if (i == 3) { mg.colA[0]=0.84f; mg.colA[1]=0.62f; mg.colA[2]=0.36f; mg.colB[0]=0.66f; mg.colB[1]=0.44f; mg.colB[2]=0.24f; }
            if (i == 4) { mg.colA[0]=0.18f; mg.colA[1]=0.17f; mg.colA[2]=0.16f; mg.colB[0]=0.26f; mg.colB[1]=0.24f; mg.colB[2]=0.22f; }
            if (i == 5) { mg.colA[0]=0.16f; mg.colA[1]=0.10f; mg.colA[2]=0.24f; mg.colC[0]=0.16f; mg.colC[1]=0.82f; mg.colC[2]=0.78f; mg.colC[3]=0.75f; mg.flags=1u; }
            if (i == 7) { mg.colA[0]=0.76f; mg.colA[1]=0.72f; mg.colA[2]=0.88f; mg.colB[0]=0.48f; mg.colB[1]=0.38f; mg.colB[2]=0.68f; }
            emit_mat_swatch("Soils & Regoliths", soilNames[i], sd, mg);
        }

        // Row 2: 8 diverse Bark, Wood & Tree Foliage
        emit_mat_swatch("Trees & Foliage", "Oak Furrowed Bark", 0x30001ull, univ::generate_bark_or_wood_genome(0x30001ull, false, false));
        { auto b = univ::generate_bark_or_wood_genome(0x30002ull, false, false); b.colA[0]=0.82f; b.colA[1]=0.80f; b.colA[2]=0.76f; b.colB[0]=0.18f; b.colB[1]=0.16f; b.colB[2]=0.14f; b.scales[3]=3.2f; emit_mat_swatch("Trees & Foliage", "Papery Birch Bark", 0x30002ull, b); }
        emit_mat_swatch("Trees & Foliage", "Xeno Biolum Bark",  0x30003ull, univ::generate_bark_or_wood_genome(0x30003ull, false, true));
        emit_mat_swatch("Trees & Foliage", "Heartwood Fiber",   0x30004ull, univ::generate_bark_or_wood_genome(0x30004ull, true,  false));
        { auto f = univ::generate_foliage_genome(0x30005ull, univ::FFAM_BROADLEAF_SPRAY, false); f.shape[3]=4.0f; emit_fol_swatch("Trees & Foliage", "Lobed Maple Leaf", 0x30005ull, f); }
        { auto f = univ::generate_foliage_genome(0x30006ull, univ::FFAM_BROADLEAF_SPRAY, false); f.colBase[0]=0.68f; f.colBase[1]=0.14f; f.colBase[2]=0.06f; f.colTip[0]=0.95f; f.colTip[1]=0.58f; f.colTip[2]=0.10f; emit_fol_swatch("Trees & Foliage", "Autumn Crimson", 0x30006ull, f); }
        { auto f = univ::generate_foliage_genome(0x30007ull, univ::FFAM_CONIFER_NEEDLES, false); f.colBase[0]=0.14f; f.colBase[1]=0.32f; f.colBase[2]=0.30f; f.colTip[0]=0.74f; f.colTip[1]=0.88f; f.colTip[2]=0.94f; emit_fol_swatch("Trees & Foliage", "Frosted Pine Needle", 0x30007ull, f); }
        emit_fol_swatch("Trees & Foliage", "Pinnate Fern Frond", 0x30008ull, univ::generate_foliage_genome(0x30008ull, univ::FFAM_PALM_FERN_FROND, false));

        // Row 3: 8 diverse Flowers, Fungi & Exotic Plants
        { auto f = univ::generate_foliage_genome(0x40001ull, univ::FFAM_FLOWER_BLOSSOM, false); f.layout[0]=5; f.shape[0]=0.70f; f.shape[1]=0.18f; f.colBase[0]=0.92f; f.colBase[1]=0.14f; f.colBase[2]=0.34f; f.colTip[0]=1.0f; f.colTip[1]=0.62f; f.colTip[2]=0.74f; emit_fol_swatch("Flowers & Plants", "Crimson 5-Petal", 0x40001ull, f); }
        { auto f = univ::generate_foliage_genome(0x40002ull, univ::FFAM_FLOWER_BLOSSOM, false); f.layout[0]=11; f.shape[0]=0.36f; f.colBase[0]=0.96f; f.colBase[1]=0.95f; f.colBase[2]=0.90f; f.colTip[0]=1.0f; f.colTip[1]=1.0f; f.colTip[2]=0.98f; f.colVein[0]=0.96f; f.colVein[1]=0.76f; f.colVein[2]=0.10f; emit_fol_swatch("Flowers & Plants", "Meadow 11-Daisy", 0x40002ull, f); }
        { auto f = univ::generate_foliage_genome(0x40003ull, univ::FFAM_FLOWER_BLOSSOM, false); f.layout[0]=6; f.shape[0]=0.52f; f.shape[2]=1.25f; f.shape[3]=2.0f; f.colBase[0]=0.26f; f.colBase[1]=0.48f; f.colBase[2]=0.98f; f.colTip[0]=0.78f; f.colTip[1]=0.92f; f.colTip[2]=1.0f; emit_fol_swatch("Flowers & Plants", "Cobalt Star-Lily", 0x40003ull, f); }
        { auto f = univ::generate_foliage_genome(0x40004ull, univ::FFAM_FLOWER_BLOSSOM, true);  f.layout[0]=7; f.shape[0]=0.58f; f.colBase[0]=0.96f; f.colBase[1]=0.16f; f.colBase[2]=0.82f; f.colVein[0]=0.18f; f.colVein[1]=0.98f; f.colVein[2]=0.92f; f.colVein[3]=0.95f; f.flags=1u; emit_fol_swatch("Flowers & Plants", "Xeno Glow Orchid", 0x40004ull, f); }
        { auto f = univ::generate_foliage_genome(0x40005ull, univ::FFAM_MUSHROOM_CAP,    false); f.colBase[0]=0.82f; f.colBase[1]=0.14f; f.colBase[2]=0.10f; f.colTip[0]=0.94f; f.colTip[1]=0.34f; f.colTip[2]=0.14f; emit_fol_swatch("Flowers & Plants", "Amanita Cap", 0x40005ull, f); }
        { auto f = univ::generate_foliage_genome(0x40006ull, univ::FFAM_MUSHROOM_CAP,    true);  f.colBase[0]=0.32f; f.colBase[1]=0.12f; f.colBase[2]=0.66f; f.colVein[0]=0.15f; f.colVein[1]=0.98f; f.colVein[2]=0.95f; f.colVein[3]=0.95f; f.flags=1u; emit_fol_swatch("Flowers & Plants", "Biolum Fungal Cap", 0x40006ull, f); }
        emit_fol_swatch("Flowers & Plants", "Saguaro Cactus Rib", 0x40007ull, univ::generate_foliage_genome(0x40007ull, univ::FFAM_SUCCULENT_RIB, false));
        { auto f = univ::generate_foliage_genome(0x40008ull, univ::FFAM_SUCCULENT_RIB, true); f.colBase[0]=0.22f; f.colBase[1]=0.78f; f.colBase[2]=0.95f; f.colTip[0]=0.72f; f.colTip[1]=0.94f; f.colTip[2]=1.0f; emit_fol_swatch("Flowers & Plants", "Hex Crystal Flora", 0x40008ull, f); }

        double avgSwatchMs = 0.0;
        {
            std::ofstream scsv("results/universe_swatches.csv");
            scsv << "idx,category,label,seed,synth_ms\n";
            for (size_t i = 0; i < swatches.size(); ++i) {
                avgSwatchMs += swatches[i].synthMs;
                scsv << i << "," << swatches[i].category << "," << swatches[i].label << ","
                     << std::hex << "0x" << swatches[i].seed << std::dec << ","
                     << std::fixed << std::setprecision(4) << swatches[i].synthMs << "\n";
            }
        }
        std::printf("  -> 32 unique procedural PBR assets synthesized on GPU! Avg synth = %.2f ms/asset\n\n",
                    avgSwatchMs / double(swatches.size()));

        // ---------------------------------------------------------------------
        // [2/3] Generate, Bake (Zero-Copy JTC-Direct-BC7) & Render 9 Earth-to-Exoplanet Worlds!
        //       ALL 9 worlds come from ONE unified generate_planet_from_physics()
        //       + ONE ~85-line eval_terrain_height(TerrainDNA) + ONE BotanyDNA engine!
        // ---------------------------------------------------------------------
        std::printf("[2/3] Generating & Benchmarking 9 Earth-to-Exoplanet Worlds (1920x1080)...\n");

        struct WorldCfg {
            uint64_t seed;
            const char* name;
            const char* subtitle;
            univ::PlanetPhysics phys;
            univ::TerrainDNA td;
            float camZ;
            float camHeight;
            float tgtZ;
            float tgtHeight;
        };

        auto make_td = [](float amp, float freq, float warp, float ridge,
                          float rivD, float rivF, float valPow,
                          float strata, float strataSh,
                          float karst, float karstSc,
                          float duneA, float duneF, float duneAng,
                          float crater, float caldera,
                          float eroStr, float eroSc, float eroDet,
                          float gullyW, float rRound, float cRound, int eroOct = 5) {
            univ::TerrainDNA t{};
            t.upliftAmp = amp; t.baseFreq = freq; t.warpAmp = warp; t.ridgeWeight = ridge;
            t.riverDepth = rivD; t.riverFreq = rivF; t.valleyPower = valPow;
            t.strataSteps = strata; t.strataSharpness = strataSh;
            t.karstWeight = karst; t.karstScale = karstSc;
            t.duneAmp = duneA; t.duneFreq = duneF; t.duneAngle = duneAng;
            t.craterWeight = crater; t.calderaRadius = caldera;
            t.erosionStrength = eroStr; t.erosionScale = eroSc; t.erosionDetail = eroDet;
            t.gullyWeight = gullyW; t.ridgeRounding = rRound; t.creaseRounding = cRound;
            t.erosionOctaves = eroOct;
            return t;
        };

        const WorldCfg worldCfgs[9] = {
            // Row 1: Earth Alpine, Karst & Red-Rock Geology
            {0xEA17000100001111ull, "Alpine Valley",   "Earth: Glacial Valley & Taiga",
             {0.34f, 0.58f, 0.78f, 0.80f, 0.35f, 0.50f, 0.00f, 0.00f},
             make_td(28.0f, 0.011f, 0.55f, 0.68f, 0.48f, 0.0085f, 2.25f, 0.0f, 0.5f, 0.00f, 0.022f, 0.0f, 0.03f, 0.4f, 0.00f, 0.0f,
                     0.22f, 25.0f, 1.60f, 0.54f, 0.12f, 0.03f, 5),
             28.0f, 11.5f, -32.0f, 5.5f},

            {0xEA17000200002222ull, "Guilin Karst",    "Earth: Limestone Towers & Bamboo",
             {0.58f, 0.82f, 0.82f, 0.72f, 0.25f, 0.50f, 0.00f, 0.00f},
             make_td(28.0f, 0.010f, 0.50f, 0.30f, 0.46f, 0.009f,  1.65f, 0.0f, 0.5f, 0.82f, 0.024f, 0.0f, 0.03f, 0.4f, 0.00f, 0.0f,
                     0.15f, 19.0f, 1.40f, 0.58f, 0.18f, 0.05f, 5),
             26.0f, 4.2f, -24.0f, 9.5f},

            {0xEA17000300003333ull, "Red Rock Mesa",   "Earth: Stratified Canyon & Cacti",
             {0.82f, 0.14f, 0.65f, 0.75f, 0.42f, 0.50f, 0.00f, 0.00f},
             make_td(25.0f, 0.011f, 0.40f, 0.35f, 0.58f, 0.009f,  0.85f, 6.5f, 0.84f, 0.00f, 0.022f, 0.0f, 0.03f, 0.4f, 0.02f, 0.0f,
                     0.20f, 25.0f, 1.48f, 0.56f, 0.18f, 0.06f, 5),
             24.0f, 3.6f, -24.0f, 7.6f},

            // Row 2: Earth Dunes, Tropical Coast & Volcanic Caldera
            {0xEA17000400004444ull, "Sahara Oasis",    "Earth: Barchan Sand Dunes & Palms",
             {0.92f, 0.16f, 0.68f, 0.22f, 0.92f, 0.50f, 0.00f, 0.00f},
             make_td(8.5f,  0.008f, 0.22f, 0.08f, 0.00f, 0.008f,  1.80f, 0.0f, 0.5f, 0.00f, 0.022f, 8.2f, 0.032f, 0.52f, 0.00f, 0.0f,
                     0.00f, 20.0f, 1.00f, 0.50f, 0.10f, 0.10f, 0),
             26.0f, 4.4f, -24.0f, 4.5f},

            {0xEA17000500005555ull, "Mangrove Atoll",  "Earth: Turquoise Lagoon & Banyans",
             {0.76f, 0.84f, 0.82f, 0.35f, 0.35f, 0.50f, 0.00f, 0.00f},
             make_td(15.0f, 0.012f, 0.50f, 0.25f, 0.55f, 0.011f,  1.90f, 0.0f, 0.5f, 0.18f, 0.020f, 0.0f, 0.03f, 0.4f, 0.00f, 0.0f,
                     0.13f, 20.0f, 1.30f, 0.58f, 0.20f, 0.16f, 4),
             24.0f, 3.6f, -24.0f, 6.5f},

            {0xEA17000600006666ull, "Basalt Caldera",  "Earth: Icelandic Volcanic Gorge",
             {0.46f, 0.45f, 0.72f, 0.88f, 0.55f, 0.50f, 0.00f, 0.88f},
             make_td(24.0f, 0.012f, 0.62f, 0.62f, 0.40f, 0.010f,  1.15f, 4.0f, 0.55f, 0.00f, 0.022f, 0.0f, 0.03f, 0.4f, 0.12f, 52.0f,
                     0.20f, 22.0f, 1.55f, 0.55f, 0.12f, 0.04f, 5),
             26.0f, 4.4f, -22.0f, 6.2f},

            // Row 3: Smooth Extrapolations Beyond Earth!
            {0xE000000700007777ull, "Cryo Glacier",    "Extrap: Methane-Ice & Spires Moon",
             {0.08f, 0.48f, 0.55f, 0.76f, 0.68f, 0.32f, 0.00f, 0.00f},
             make_td(26.0f, 0.011f, 0.50f, 0.72f, 0.45f, 0.009f,  2.35f, 0.0f, 0.5f, 0.00f, 0.022f, 2.2f, 0.042f, 0.75f, 0.22f, 0.0f,
                     0.20f, 25.0f, 1.65f, 0.52f, 0.11f, 0.03f, 5),
             26.0f, 6.2f, -26.0f, 5.8f},

            {0xE000000800008888ull, "Xeno Twilight",   "Extrap: Biolum Karst & Lanterns",
             {0.45f, 0.78f, 0.90f, 0.82f, 0.28f, 0.26f, 0.95f, 0.00f},
             make_td(26.0f, 0.011f, 0.60f, 0.45f, 0.45f, 0.009f,  1.55f, 0.0f, 0.5f, 0.68f, 0.023f, 0.0f, 0.03f, 0.4f, 0.10f, 0.0f,
                     0.17f, 21.0f, 1.50f, 0.56f, 0.14f, 0.04f, 5),
             25.0f, 3.8f, -24.0f, 8.4f},

            {0xE000000900009999ull, "Airless Ore",     "Extrap: Cratered Regolith Moon",
             {0.35f, 0.00f, 0.00f, 0.48f, 0.00f, 0.20f, 0.00f, 0.00f},
             make_td(18.0f, 0.013f, 0.30f, 0.32f, 0.00f, 0.008f,  1.40f, 0.0f, 0.5f, 0.00f, 0.022f, 0.0f, 0.03f, 0.4f, 0.98f, 0.0f,
                     0.00f, 20.0f, 1.00f, 0.50f, 0.10f, 0.10f, 0),
             24.0f, 3.4f, -24.0f, 6.2f},
        };

        std::ofstream wcsv("results/universe_summary.csv");
        wcsv << "world_idx,seed,name,subtitle,synth_ms,bc7_ms,total_bake_ms,vram_bc7_mb,vram_uncomp_mb,"
             << "render_1080p_ms,opaque_tris,cutout_tris,species_count,total_dna_bytes\n";

        double uncomp10MB = double(univ::PLANET_TOTAL_MATS) * (512.0 * 512.0 * 8.0 * 1.3333333) / (1024.0 * 1024.0);

        auto run_world = [&](int wIdx, const WorldCfg& cfg, const std::string& outPpm) {
            auto genome = univ::generate_planet_from_physics(cfg.seed, cfg.phys, &cfg.td, cfg.name, cfg.subtitle);
            auto bakeSt = app.bake_world_palette(genome, 10.0);

            univ::MeshData mesh;
            univ::populate_planet_ecosystem(genome, mesh);
            app.upload_world_mesh(mesh);

            float groundEye = univ::eval_terrain_height(genome, 0.0f, cfg.camZ);
            if (genome.hasLiquid) groundEye = std::max(groundEye, genome.liquidLevel + 0.8f);
            float groundTgt = univ::eval_terrain_height(genome, 0.0f, cfg.tgtZ);
            if (genome.hasLiquid) groundTgt = std::max(groundTgt, genome.liquidLevel);
            univ::Vec3 eye = {0.0f, groundEye + cfg.camHeight, cfg.camZ};
            univ::Vec3 tgt = {0.0f, groundTgt + cfg.tgtHeight, cfg.tgtZ};

            for (int k = 0; k < 8; ++k) app.render_world_frame(genome, eye, tgt, nullptr);
            std::vector<double> times;
            std::vector<uint8_t> rgba;
            for (int k = 0; k < 11; ++k) {
                times.push_back(app.render_world_frame(genome, eye, tgt, (k == 10) ? &rgba : nullptr));
            }
            std::sort(times.begin(), times.end());
            double medMs = times[times.size() / 2];
            write_ppm_rgba(outPpm, UniverseApp::FB_W, UniverseApp::FB_H, rgba);

            double bc7MB = double(bakeSt.bc7Bytes) / (1024.0 * 1024.0);
            uint32_t opqTris = uint32_t(mesh.opaqueIdx.size() / 3);
            uint32_t cutTris = uint32_t(mesh.cutoutIdx.size() / 3);
            size_t dnaBytes = sizeof(univ::PlanetPhysics) + sizeof(univ::TerrainDNA);
            for (const auto& sp : genome.species) dnaBytes += sp.byte_footprint();

            std::printf("  [World %d] %-14s (%-34s) | bake=%5.1fms | 1080p=%4.2f ms (%.0f FPS) [sh=%.1f opq=%.1f grs=%.1f cut=%.1f sky=%.1f post=%.1f] | tris=%uk\n",
                        wIdx, genome.name.c_str(), genome.subtitle.c_str(),
                        bakeSt.totalMs, medMs, 1000.0 / std::max(0.01, medMs),
                        app.lastPassMs[0], app.lastPassMs[2], app.lastPassMs[3], app.lastPassMs[4], app.lastPassMs[5], app.lastPassMs[6],
                        (opqTris + cutTris) / 1000u);

            if (wIdx >= 0) {
                wcsv << wIdx << ",0x" << std::hex << cfg.seed << std::dec << ","
                     << genome.name << "," << genome.subtitle << ","
                     << std::fixed << std::setprecision(4)
                     << bakeSt.synthMs << "," << bakeSt.encMs << "," << bakeSt.totalMs << ","
                     << bc7MB << "," << uncomp10MB << "," << medMs << ","
                     << opqTris << "," << cutTris << ","
                     << genome.species.size() << "," << dnaBytes << "\n";
            }
        };

        // Warm up GPU clocks once before timing World 0
        {
            auto warmG = univ::generate_planet_from_physics(0xCAFEBABEull, worldCfgs[0].phys, &worldCfgs[0].td);
            app.bake_world_palette(warmG, 10.0);
        }

        for (int w = 0; w < 9; ++w) {
            char fn[128]; std::snprintf(fn, sizeof(fn), "results/univ_world_%d.ppm", w);
            run_world(w, worldCfgs[w], fn);
        }

        // ---------------------------------------------------------------------
        // [3/3] Unified Single-Grammar Botany Showcase (12 Earth + Extrapolated Species!)
        //       EVERY specimen is built by ONE function: univ::build_morpho_organism()!
        // ---------------------------------------------------------------------
        std::printf("\n[3/3] Rendering 12-Species Unified-Grammar Botany Showcase (1920x1080)...\n");
        {
            std::ofstream bcsv("results/universe_botany.csv");
            bcsv << "idx,seed,species,dna_summary,stages,dna_bytes,tris\n";

            struct SpecCfg {
                uint64_t seed;
                int worldIdx;
                int formId;
                float biolum;
                float camDist;
                float camY;
                float tgtY;
                float shExt;
                int twigLayout; // -1 = default, 0..3 = broadleaf twig morphology
                const char* title;
            };
            const SpecCfg specs[12] = {
                // Row 1: Towering Conifers, Braided Deciduous, Prop-Root Banyan & Weeping Willow
                {0xB07A000100001111ull, 0, univ::FORM_CONIFER_SPIRE,  0.0f, 16.5f, 5.6f, 5.8f, 19.0f, -1, "Giant Redwood + Cones"},
                {0xB07A000200002222ull, 0, univ::FORM_BRAIDED_OAK,    0.0f, 12.6f, 4.4f, 4.5f, 16.0f,  0, "Braided Flowering Oak + Brackets"},
                {0xB07A000300003333ull, 4, univ::FORM_BANYAN_MANGROVE,0.0f, 14.0f, 4.3f, 4.3f, 18.0f,  2, "Banyan Prop-Root Mangrove"},
                {0xB07A000400004444ull, 1, univ::FORM_WEEPING_WILLOW, 0.0f, 13.0f, 4.3f, 4.3f, 16.0f,  3, "Weeping Veil-Willow"},
                // Row 2: Segmented Bamboo, 3D Pinnate Date Palm, Saguaro/Cladode Cacti & Lotus/Shrub
                {0xB07A000500005555ull, 1, univ::FORM_BAMBOO_GROVE,   0.0f, 11.4f, 4.0f, 4.2f, 14.0f,  3, "Segmented Bamboo Grove"},
                {0xB07A000600006666ull, 3, univ::FORM_PINNATE_PALM,   0.0f, 14.2f, 5.0f, 5.3f, 17.0f, -1, "3D Pinnate Date Palm + Dates"},
                {0xB07A000700007777ull, 2, univ::FORM_CACTUS_CLADODE, 0.0f,  8.2f, 2.7f, 2.7f, 10.0f, -1, "Saguaro & Prickly-Pear Cacti"},
                {0xB07A000800008888ull, 2, univ::FORM_LOTUS_SHRUB,    0.0f,  5.9f, 1.95f,1.45f, 7.0f,  0, "3D Lotus Agave & Flowering Shrub"},
                // Row 3: 3D Fern + Fiddleheads, Cattail Reeds & Grass, Wildflower Trio & Xeno-Lantern Flora
                {0xB07A000900009999ull, 0, univ::FORM_FERN_FIDDLEHEAD,0.0f,  3.8f, 1.45f,0.85f, 5.5f, -1, "3D Pinnate Fern + Fiddleheads"},
                {0xB07A000A0000AAAAull, 1, univ::FORM_CATTAIL_GRASS,  0.0f,  4.4f, 1.35f,1.25f, 5.5f, -1, "Cattail Reeds & Meadow Grass"},
                {0xB07A000B0000BBBBull, 0, univ::FORM_WILDFLOWER_TRIO,0.0f,  4.6f, 1.55f,1.08f, 5.0f, -1, "3D Trumpet & Cupped Wildflowers"},
                {0xB07A000C0000CCCCull, 7, univ::FORM_XENO_BIOLUM,    0.9f, 12.2f, 4.5f, 4.5f, 16.0f, -1, "Extrap: Xeno Goblet + Bio-Lanterns"},
            };

            auto plinth_y = [](float wx, float wz, uint32_t seed) {
                float r2 = wx * wx + wz * wz;
                float rim = std::min(1.0f, r2 / 22.0f);
                return univ::fbm2_cpu(wx * 0.085f, wz * 0.085f, seed, 4) * 0.85f * rim
                     + (univ::ridged2_cpu(wx * 0.045f, wz * 0.045f, seed + 31u, 3) - 0.3f) * 2.2f * std::clamp((std::sqrt(r2) - 10.0f) / 24.0f, 0.0f, 1.0f);
            };
            auto make_natural_plinth = [&](univ::MeshData& m, float ext, uint32_t seed) {
                int N = 64;
                uint32_t b = uint32_t(m.opaqueVerts.size());
                for (int iz = 0; iz <= N; ++iz) {
                    float wz = -ext + (float(iz) / N) * 2.0f * ext;
                    for (int ix = 0; ix <= N; ++ix) {
                        float wx = -ext + (float(ix) / N) * 2.0f * ext;
                        float wy = plinth_y(wx, wz, seed);
                        float hL = plinth_y(wx - 0.3f, wz, seed), hR = plinth_y(wx + 0.3f, wz, seed);
                        float hD = plinth_y(wx, wz - 0.3f, seed), hU = plinth_y(wx, wz + 0.3f, seed);
                        univ::Vec3 n = univ::norm3({hL - hR, 0.6f, hD - hU});
                        float curv = std::clamp(0.5f + (wy - 0.25f * (hL + hR + hD + hU)) * 2.5f, 0.0f, 1.0f);
                        m.add_vert(false, {wx, wy, wz}, n, wx * 0.12f, wz * 0.12f, 0.0f, 0.0f, 0.0f, curv);
                    }
                }
                int st = N + 1;
                for (int iz = 0; iz < N; ++iz)
                    for (int ix = 0; ix < N; ++ix) {
                        uint32_t i00 = b + uint32_t(iz * st + ix);
                        m.add_quad(false, i00, i00 + uint32_t(st), i00 + uint32_t(st) + 1, i00 + 1);
                    }
                // Scatter natural river stones / rocks around specimen micro-habitat!
                univ::SeedRng sr(seed ^ 0x9E37u);
                for (int k = 0; k < 7; ++k) {
                    float a = sr.range(0.0f, 6.283f);
                    float rr = sr.range(2.2f, 8.5f);
                    float sx = std::cos(a) * rr, sz = std::sin(a) * rr - 1.5f;
                    float rad = sr.range(0.18f, 0.58f);
                    univ::build_mineral_boulder(m, {sx, plinth_y(sx, sz, seed) - rad * 0.30f, sz}, rad, (k & 1) ? 1 : 0, sr.next_u64());
                }
            };

            for (int i = 0; i < 12; ++i) {
                const auto& sc = specs[i];
                const auto& wc = worldCfgs[sc.worldIdx];
                auto pg = univ::generate_planet_from_physics(wc.seed, wc.phys, &wc.td);
                pg.hasLiquid = false;
                pg.fogDensity *= 0.42f;
                // Sculptural golden-hour side lighting for dramatic 3D botanical modeling!
                if (i != 11) {
                    pg.sunDir[0] = 0.72f; pg.sunDir[1] = 0.44f; pg.sunDir[2] = 0.54f;
                    pg.sunIntensity = 3.35f;
                }
                // Tailor rich natural pigments per showcase card
                if (i == 0) {
                    // Warm reddish sequoia bark + deep forest emerald needles
                    pg.surfaceMats[4].colA[0]=0.36f; pg.surfaceMats[4].colA[1]=0.18f; pg.surfaceMats[4].colA[2]=0.11f;
                    pg.foliageMats[0] = univ::generate_foliage_genome(0x60001ull, univ::FFAM_CONIFER_NEEDLES);
                    pg.foliageMats[0].colBase[0] = 0.08f; pg.foliageMats[0].colBase[1] = 0.28f; pg.foliageMats[0].colBase[2] = 0.13f;
                    pg.foliageMats[0].colTip[0]  = 0.18f; pg.foliageMats[0].colTip[1]  = 0.44f; pg.foliageMats[0].colTip[2]  = 0.19f;
                }
                if (i == 1 || i == 6 || i == 7 || i == 10) {
                    pg.foliageMats[2] = univ::generate_foliage_genome(0x40001ull + uint64_t(i), univ::FFAM_FLOWER_BLOSSOM);
                    pg.foliageMats[2].colBase[0] = 0.96f; pg.foliageMats[2].colBase[1] = 0.22f; pg.foliageMats[2].colBase[2] = 0.46f;
                    pg.foliageMats[2].colTip[0]  = 1.00f; pg.foliageMats[2].colTip[1]  = 0.74f; pg.foliageMats[2].colTip[2]  = 0.84f;
                    pg.foliageMats[2].colVein[0] = 1.00f; pg.foliageMats[2].colVein[1] = 0.82f; pg.foliageMats[2].colVein[2] = 0.14f;
                }
                if (i == 5) {
                    // Golden-amber hanging date clusters!
                    pg.foliageMats[2].colBase[0] = 0.88f; pg.foliageMats[2].colBase[1] = 0.56f; pg.foliageMats[2].colBase[2] = 0.12f;
                    pg.foliageMats[2].colTip[0]  = 0.98f; pg.foliageMats[2].colTip[1]  = 0.76f; pg.foliageMats[2].colTip[2]  = 0.22f;
                }
                if (sc.twigLayout >= 0) {
                    pg.foliageMats[0] = univ::generate_foliage_genome(0x50001ull + uint64_t(i), univ::FFAM_BROADLEAF_SPRAY);
                    pg.foliageMats[0].layout[0] = float(sc.twigLayout);
                    pg.foliageMats[0].colBase[0] = 0.12f; pg.foliageMats[0].colBase[1] = 0.34f; pg.foliageMats[0].colBase[2] = 0.10f;
                    pg.foliageMats[0].colTip[0]  = 0.26f; pg.foliageMats[0].colTip[1]  = 0.54f; pg.foliageMats[0].colTip[2]  = 0.16f;
                }
                if (i == 4) {
                    // Luminous jade-green segmented bamboo culms!
                    pg.foliageMats[1].colBase[0] = 0.24f; pg.foliageMats[1].colBase[1] = 0.48f; pg.foliageMats[1].colBase[2] = 0.14f;
                    pg.foliageMats[1].colTip[0]  = 0.42f; pg.foliageMats[1].colTip[1]  = 0.64f; pg.foliageMats[1].colTip[2]  = 0.22f;
                }
                if (i == 8) {
                    // Luminous golden-chartreuse spiral fiddlehead croziers rising from emerald fern heart!
                    pg.foliageMats[2] = pg.foliageMats[1];
                    pg.foliageMats[2].colBase[0] = 0.48f; pg.foliageMats[2].colBase[1] = 0.72f; pg.foliageMats[2].colBase[2] = 0.14f;
                    pg.foliageMats[2].colTip[0]  = 0.74f; pg.foliageMats[2].colTip[1]  = 0.88f; pg.foliageMats[2].colTip[2]  = 0.24f;
                }
                app.bake_world_palette(pg, 10.0);

                univ::MeshData m;
                uint32_t plSeed = 777u + uint32_t(i) * 97u;
                make_natural_plinth(m, 34.0f, plSeed);

                auto dna = univ::evolve_botany_dna(sc.seed, wc.phys, sc.formId, 4, 6, 8, 9, sc.biolum);
                // Render hero specimen + companion behind it using the EXACT SAME build_morpho_organism()!
                univ::build_morpho_organism(m, dna, {0.0f, plinth_y(0.0f, 0.0f, plSeed), 0.0f}, 1.0f, nullptr);
                float offX = (sc.camDist > 9.0f) ? 4.8f : (sc.camDist * 0.42f);
                float offZ = -offX * 0.65f;
                univ::build_morpho_organism(m, dna, {offX, plinth_y(offX, offZ, plSeed), offZ}, 0.85f, nullptr);
                // Subtle foreground grass tufts around lush tree & wildflower bases for natural grounding!
                if (i <= 4 || i == 10) {
                    int accentForm = (i == 10) ? univ::FORM_CATTAIL_GRASS : univ::FORM_FERN_FIDDLEHEAD;
                    auto tuft = univ::evolve_botany_dna(sc.seed ^ 0x777u, wc.phys, accentForm, 4, 7, 7, 9, 0.0f);
                    if (i == 10) tuft.stageCount = 1; // pure fine swaying grass carpet around wildflowers!
                    float scT = (i == 10) ? 0.52f : 0.55f;
                    float dx = (i == 10) ? 0.65f : 2.2f;
                    univ::build_morpho_organism(m, tuft, {-dx, plinth_y(-dx, 0.8f, plSeed), 0.8f}, scT, nullptr, true);
                    univ::build_morpho_organism(m, tuft, { dx * 1.1f, plinth_y(dx * 1.1f, 0.6f, plSeed), 0.6f}, scT * 0.9f, nullptr, true);
                }

                univ::Vec3 eye = {offX * 0.24f, sc.camY, sc.camDist};
                univ::Vec3 tgt = {offX * 0.24f, sc.tgtY, -0.5f};
                univ::Vec3 shF = {offX * 0.24f, sc.tgtY * 0.8f, -0.8f};

                app.upload_world_mesh(m);
                std::vector<uint8_t> rgba;
                app.render_world_frame(pg, eye, tgt, &rgba, shF, sc.shExt);
                char fn[128]; std::snprintf(fn, sizeof(fn), "results/univ_botany_%d.ppm", i);
                write_ppm_rgba(fn, UniverseApp::FB_W, UniverseApp::FB_H, rgba);

                uint32_t tris = uint32_t((m.opaqueIdx.size() + m.cutoutIdx.size()) / 3);
                char buf[128];
                std::snprintf(buf, sizeof(buf), "%u stages | %zu bytes DNA | tier %u",
                              unsigned(dna.stageCount), dna.byte_footprint(), unsigned(dna.tier));
                std::printf("  [Specimen %2d] %-34s | %-34s | tris=%u\n", i, sc.title, buf, tris);
                bcsv << i << ",0x" << std::hex << sc.seed << std::dec << ","
                     << sc.title << "," << buf << ","
                     << unsigned(dna.stageCount) << "," << dna.byte_footprint() << "," << tris << "\n";
            }
        }

        if (hasCustomSeed) {
            std::printf("\n[Custom Seed] Generating custom planet from seed 0x%llx...\n",
                        static_cast<unsigned long long>(customSeed));
            WorldCfg cCfg = worldCfgs[int(customSeed % 9ull)];
            cCfg.seed = customSeed;
            run_world(-1, cCfg, "results/univ_world_custom.ppm");
        }

        std::printf("\nUniverse Taxonomy Catalog, 9-World Earth-to-Exoplanet Gallery & 12-Species Unified Botany complete!\n");
        app.destroy();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
