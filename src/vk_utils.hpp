#pragma once

#include <shaderc/shaderc.hpp>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef VK_CHECK
#define VK_CHECK(call)                                                                 \
    do {                                                                               \
        VkResult _r = (call);                                                          \
        if (_r != VK_SUCCESS)                                                          \
            throw std::runtime_error(std::string("Vulkan error ") + std::to_string(_r) \
                                     + " at " #call);                                  \
    } while (0)
#endif

namespace vku {

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct Img {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0, mips = 1;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
};

struct CompPipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};

inline std::vector<uint32_t> compile_glsl(const char* src, shaderc_shader_kind kind, const char* name) {
    shaderc::Compiler comp;
    shaderc::CompileOptions opts;
    opts.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
    opts.SetOptimizationLevel(shaderc_optimization_level_performance);
    auto res = comp.CompileGlslToSpv(src, kind, name, opts);
    if (res.GetCompilationStatus() != shaderc_compilation_status_success)
        throw std::runtime_error(std::string("GLSL compile error in ") + name + ":\n" + res.GetErrorMessage());
    return {res.cbegin(), res.cend()};
}
inline std::vector<uint32_t> compile_glsl(const std::string& src, shaderc_shader_kind kind, const char* name) {
    return compile_glsl(src.c_str(), kind, name);
}

inline uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
    if (props & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
        VkMemoryPropertyFlags fb = props & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & fb) == fb) return i;
    }
    throw std::runtime_error("vku::find_mem: no matching Vulkan memory type");
}

inline Buf create_buf(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize sz,
                      VkBufferUsageFlags usage, VkMemoryPropertyFlags props, bool mapMem = false) {
    Buf b{}; b.size = sz;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = std::max<VkDeviceSize>(sz, 16); ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &ci, nullptr, &b.buf));
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(pd, mr.memoryTypeBits, props);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (mapMem) VK_CHECK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped));
    return b;
}

inline void destroy_buf(VkDevice dev, Buf& b) {
    if (b.mapped && b.mem) vkUnmapMemory(dev, b.mem);
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = {};
}

inline void upload_host_buf(VkDevice dev, const Buf& b, const void* data, VkDeviceSize sz) {
    if (b.mapped) { std::memcpy(b.mapped, data, sz); return; }
    void* p = nullptr;
    VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &p));
    std::memcpy(p, data, sz);
    vkUnmapMemory(dev, b.mem);
}

inline VkImageView make_view(VkDevice dev, VkImage img, VkFormat fmt,
                             uint32_t baseMip = 0, uint32_t mipCount = 1,
                             VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) {
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = fmt;
    vi.subresourceRange = {aspect, baseMip, mipCount, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(dev, &vi, nullptr, &v));
    return v;
}

inline Img create_img(VkPhysicalDevice pd, VkDevice dev, uint32_t w, uint32_t h, VkFormat fmt,
                      VkImageUsageFlags usage, uint32_t mips = 1,
                      VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                      VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT) {
    Img im{}; im.w = w; im.h = h; im.mips = mips; im.fmt = fmt;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D; ci.format = fmt; ci.extent = {w, h, 1};
    ci.mipLevels = mips; ci.arrayLayers = 1; ci.samples = samples;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.usage = usage; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev, &ci, nullptr, &im.img));
    VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(dev, im.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &im.mem));
    VK_CHECK(vkBindImageMemory(dev, im.img, im.mem, 0));
    im.view = make_view(dev, im.img, fmt, 0, mips, aspect);
    return im;
}

inline void destroy_img(VkDevice dev, Img& im) {
    if (im.view) vkDestroyImageView(dev, im.view, nullptr);
    if (im.img) vkDestroyImage(dev, im.img, nullptr);
    if (im.mem) vkFreeMemory(dev, im.mem, nullptr);
    im = {};
}

inline void create_cmd_pool_and_fence(VkDevice dev, uint32_t qFamily, VkCommandPool& pool,
                                      VkCommandBuffer& cmd, VkFence& fence) {
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qFamily; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
}

inline VkCommandBuffer begin_cmd(VkCommandBuffer cmd) {
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    return cmd;
}

inline void end_submit_wait(VkDevice dev, VkQueue q, VkFence fence, VkCommandBuffer cmd) {
    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkResetFences(dev, 1, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(q, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
}

inline void barrier_img(VkCommandBuffer cmd, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                        VkAccessFlags srcA, VkAccessFlags dstA,
                        uint32_t baseMip = 0, uint32_t mipCount = 1,
                        VkPipelineStageFlags srcS = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VkPipelineStageFlags dstS = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = srcA; b.dstAccessMask = dstA; b.oldLayout = oldL; b.newLayout = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img; b.subresourceRange = {aspect, baseMip, mipCount, 0, 1};
    vkCmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
}

inline void barrier_comp(VkCommandBuffer cmd,
                         VkAccessFlags dstA = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VkPipelineStageFlags dstS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = dstA;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dstS, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

inline CompPipe create_compute_pipe(VkDevice dev, const char* glsl, const char* name,
                                    const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                    uint32_t pcBytes = 0) {
    CompPipe cp{};
    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dci.bindingCount = uint32_t(bindings.size()); dci.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dci, nullptr, &cp.dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &cp.dsl;
    if (pcBytes > 0) { plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr; }
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &cp.pl));
    auto spv = compile_glsl(glsl, shaderc_glsl_compute_shader, name);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
    pci.layout = cp.pl;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &cp.pipe));
    vkDestroyShaderModule(dev, sm, nullptr);
    return cp;
}

inline void destroy_pipe(VkDevice dev, CompPipe& cp) {
    if (cp.pipe) vkDestroyPipeline(dev, cp.pipe, nullptr);
    if (cp.pl) vkDestroyPipelineLayout(dev, cp.pl, nullptr);
    if (cp.dsl) vkDestroyDescriptorSetLayout(dev, cp.dsl, nullptr);
    cp = {};
}

inline VkWriteDescriptorSet w_img(VkDescriptorSet ds, uint32_t binding, VkDescriptorType type,
                                  const VkDescriptorImageInfo* info, uint32_t count = 1) {
    return {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, binding, 0, count, type, info, nullptr, nullptr};
}

inline VkWriteDescriptorSet w_buf(VkDescriptorSet ds, uint32_t binding, VkDescriptorType type,
                                  const VkDescriptorBufferInfo* info, uint32_t count = 1) {
    return {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, binding, 0, count, type, nullptr, info, nullptr};
}

inline VkDescriptorSet alloc_ds(VkDevice dev, VkDescriptorPool pool, VkDescriptorSetLayout dsl) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &ai, &ds));
    return ds;
}

inline void init_device(const char* appName, bool wantMemBudget,
                        VkInstance& inst, VkPhysicalDevice& pd, VkDevice& dev,
                        uint32_t& qFam, VkQueue& queue, std::string& gpuName, double& tsPeriodNs) {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = appName; ai.apiVersion = VK_API_VERSION_1_2;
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

    std::vector<const char*> devExts;
    if (wantMemBudget) {
        uint32_t ec = 0; vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> eps(ec);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, eps.data());
        for (const auto& ep : eps)
            if (std::strcmp(ep.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
                devExts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME); break;
            }
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(devExts.size());
    dci.ppEnabledExtensionNames = devExts.empty() ? nullptr : devExts.data();
    VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, qFam, 0, &queue);
}

// Column-major 4x4 matrix (Vulkan NDC: Y flipped, Z in [0,1])
struct Mat4 { float m[16] = {}; };

inline Mat4 mat4_identity() { Mat4 r; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f; return r; }

inline Mat4 mat4_mul(const Mat4& A, const Mat4& B) {
    Mat4 R{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k)
                R.m[c * 4 + r] += A.m[k * 4 + r] * B.m[c * 4 + k];
    return R;
}

template <class V>
inline Mat4 mat4_lookat(V eye, V at, V up) {
    auto dot = [](V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    auto norm = [&](V a) { float l = std::sqrt(dot(a, a)); return l > 1e-8f ? V{a.x/l, a.y/l, a.z/l} : V{0, 1, 0}; };
    auto cross = [](V a, V b) { return V{a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}; };
    V f = norm(V{at.x - eye.x, at.y - eye.y, at.z - eye.z});
    V s = norm(cross(f, up)), u = cross(s, f);
    Mat4 M = mat4_identity();
    M.m[0] = s.x; M.m[4] = s.y; M.m[8]  = s.z; M.m[12] = -dot(s, eye);
    M.m[1] = u.x; M.m[5] = u.y; M.m[9]  = u.z; M.m[13] = -dot(u, eye);
    M.m[2] = -f.x; M.m[6] = -f.y; M.m[10] = -f.z; M.m[14] = dot(f, eye);
    return M;
}

inline Mat4 mat4_persp_vk(float fovYDeg, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fovYDeg * 0.5f * 3.1415926535f / 180.0f);
    Mat4 M{};
    M.m[0] = f / aspect; M.m[5] = -f;
    M.m[10] = zf / (zn - zf); M.m[11] = -1.0f; M.m[14] = (zf * zn) / (zn - zf);
    return M;
}

inline Mat4 mat4_ortho_vk(float l, float r, float b, float t, float zn, float zf) {
    Mat4 M{};
    M.m[0] = 2.0f / (r - l); M.m[5] = -2.0f / (t - b); M.m[10] = -1.0f / (zf - zn);
    M.m[12] = -(r + l) / (r - l); M.m[13] = (t + b) / (t - b); M.m[14] = -zn / (zf - zn); M.m[15] = 1.0f;
    return M;
}

inline Mat4 mat4_inv(const Mat4& M) {
    double m[16], inv[16];
    for (int i = 0; i < 16; ++i) m[i] = M.m[i];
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
    double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    double id = (std::abs(det) > 1e-18) ? (1.0 / det) : 0.0;
    Mat4 R{};
    for (int i = 0; i < 16; ++i) R.m[i] = float(inv[i] * id);
    return R;
}

inline void write_ppm_rgb(const std::string& path, int W, int H, const std::vector<uint8_t>& rgb) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << W << " " << H << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(size_t(W) * H * 3));
}

inline void write_ppm_rgba(const std::string& path, int W, int H, const std::vector<uint8_t>& rgba) {
    std::vector<uint8_t> rgb(size_t(W) * H * 3);
    for (size_t i = 0; i < size_t(W) * H; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    write_ppm_rgb(path, W, H, rgb);
}

} // namespace vku
