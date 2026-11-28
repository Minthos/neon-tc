#include "bcn_ref.hpp"
#include "gltf_scene.hpp"
#include "gpu_jtc8_enc.hpp"
#include "gpu_jtc_direct_enc.hpp"
#include "jtc8_codec.hpp"
#include "jtc_direct.hpp"
#include "nntc_scene_helper.hpp"
#include "pbr_gen.hpp"
#include "scene_shaders.hpp"
#include "vk_bench.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace jtc;

// ---------------------------------------------------------------------------
// Minimal column-major 4x4 matrix math (Vulkan clip space: Y-down, Z in [0,1])
// ---------------------------------------------------------------------------
struct Mat4 {
    float m[16]{};
};

inline Mat4 mat4_mul(const Mat4& A, const Mat4& B) {
    Mat4 R{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            R.m[c * 4 + r] = A.m[0 * 4 + r] * B.m[c * 4 + 0] + A.m[1 * 4 + r] * B.m[c * 4 + 1]
                           + A.m[2 * 4 + r] * B.m[c * 4 + 2] + A.m[3 * 4 + r] * B.m[c * 4 + 3];
    return R;
}

inline Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline Mat4 mat4_lookat(Vec3 eye, Vec3 center, Vec3 up) {
    Vec3 f = norm3(center - eye);
    Vec3 s = norm3(cross3(f, up));
    Vec3 u = cross3(s, f);
    Mat4 M{};
    M.m[0] = s.x;  M.m[4] = s.y;  M.m[8]  = s.z;  M.m[12] = -dot3(s, eye);
    M.m[1] = u.x;  M.m[5] = u.y;  M.m[9]  = u.z;  M.m[13] = -dot3(u, eye);
    M.m[2] = -f.x; M.m[6] = -f.y; M.m[10] = -f.z; M.m[14] =  dot3(f, eye);
    M.m[15] = 1.0f;
    return M;
}

inline Mat4 mat4_persp_vk(float fovY_deg, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fovY_deg * 0.5f * 3.14159265f / 180.0f);
    Mat4 M{};
    M.m[0] = f / aspect;
    M.m[5] = -f; // Vulkan Y-down
    M.m[10] = zf / (zn - zf);
    M.m[11] = -1.0f;
    M.m[14] = (zn * zf) / (zn - zf);
    return M;
}

inline Mat4 mat4_ortho_vk(float l, float r, float b, float t, float zn, float zf) {
    Mat4 M{};
    M.m[0] = 2.0f / (r - l);
    M.m[5] = -2.0f / (t - b); // Vulkan Y-down
    M.m[10] = -1.0f / (zf - zn);
    M.m[12] = -(r + l) / (r - l);
    M.m[13] = (t + b) / (t - b);
    M.m[14] = -zn / (zf - zn);
    M.m[15] = 1.0f;
    return M;
}

struct alignas(16) FrameUniformsGPU {
    float viewProj[16];
    float lightVP[16];
    float camPos[4];
    float sunDir[4];
    float sunColor[4];
    float skyColor[4];
    float groundColor[4];
    int screenW;
    int screenH;
    uint32_t frameIdx;
    uint32_t maxMissPerMip;
};

struct LruStateReadback {
    uint32_t clockHand;
    uint32_t frameMissesM2;
    uint32_t frameMissesM1;
    uint32_t frameMissesM0;
    uint32_t frameEvictions;
    uint32_t residentCount;
    uint32_t pad0;
    uint32_t pad1;
};

// ---------------------------------------------------------------------------
// Extended Vulkan 1.2 Context with Graphics + Descriptor Indexing
// ---------------------------------------------------------------------------
class VkSceneCtx {
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memProps{};
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
    };
    struct Img {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t w = 0, h = 0, mips = 1;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
    };

    void init(VkInstance inst, VkPhysicalDevice pd) {
        instance = inst;
        phys = pd;
        vkGetPhysicalDeviceProperties(phys, &props);
        vkGetPhysicalDeviceMemoryProperties(phys, &memProps);

        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
        for (uint32_t i = 0; i < qfCount; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                queueFamily = i;
                break;
            }
        }

        VkPhysicalDeviceVulkan12Features vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        vk12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        vk12.runtimeDescriptorArray = VK_TRUE;
        vk12.descriptorBindingPartiallyBound = VK_TRUE;
        vk12.descriptorBindingVariableDescriptorCount = VK_TRUE;

        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &vk12;
        f2.features.samplerAnisotropy = VK_TRUE;
        f2.features.textureCompressionBC = VK_TRUE;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queueFamily;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 32;
        VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &queryPool));

        VkDescriptorPoolSize poolSizes[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8192},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets = 256;
        dpci.poolSizeCount = 4;
        dpci.pPoolSizes = poolSizes;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));
    }

    ~VkSceneCtx() {
        if (!device) return;
        vkDeviceWaitIdle(device);
        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        if (queryPool) vkDestroyQueryPool(device, queryPool, nullptr);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        vkDestroyDevice(device, nullptr);
    }

    uint32_t find_mem(uint32_t typeBits, VkMemoryPropertyFlags req) {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
            if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & req) == req))
                return i;
        throw std::runtime_error("No matching Vulkan memory type");
    }

    Buf create_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags memFlags) {
        Buf b{}; b.size = sz;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &b.buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, b.buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, memFlags);
        VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(device, b.buf, b.mem, 0));
        return b;
    }

    void destroy_buf(Buf& b) {
        if (b.buf) vkDestroyBuffer(device, b.buf, nullptr);
        if (b.mem) vkFreeMemory(device, b.mem, nullptr);
        b = {};
    }

    Img create_img(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                   uint32_t mips = 1, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                   VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT) {
        Img im{}; im.w = w; im.h = h; im.mips = mips; im.fmt = fmt;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1};
        ici.mipLevels = mips;
        ici.arrayLayers = 1;
        ici.samples = samples;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        VK_CHECK(vkCreateImage(device, &ici, nullptr, &im.img));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device, im.img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &im.mem));
        VK_CHECK(vkBindImageMemory(device, im.img, im.mem, 0));
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = im.img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = fmt;
        ivci.subresourceRange = {aspect, 0, mips, 0, 1};
        VK_CHECK(vkCreateImageView(device, &ivci, nullptr, &im.view));
        return im;
    }

    void destroy_img(Img& im) {
        if (im.view) vkDestroyImageView(device, im.view, nullptr);
        if (im.img) vkDestroyImage(device, im.img, nullptr);
        if (im.mem) vkFreeMemory(device, im.mem, nullptr);
        im = {};
    }

    VkCommandBuffer begin_cmd() {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cmdPool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        return cmd;
    }

    void end_submit_wait(VkCommandBuffer cmd) {
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
    }

    void upload_buf(const Buf& dst, const void* data, VkDeviceSize sz) {
        Buf stg = create_buf(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, sz, 0, &p));
        std::memcpy(p, data, sz);
        vkUnmapMemory(device, stg.mem);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy cp{0, 0, sz};
        vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &cp);
        end_submit_wait(cmd);
        destroy_buf(stg);
    }

    void download_buf(const Buf& src, void* dst, VkDeviceSize sz) {
        Buf stg = create_buf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy cp{0, 0, sz};
        vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &cp);
        end_submit_wait(cmd);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, sz, 0, &p));
        std::memcpy(dst, p, sz);
        vkUnmapMemory(device, stg.mem);
        destroy_buf(stg);
    }

    void upload_img_mips(const Img& im, const std::vector<std::vector<uint8_t>>& mips_data,
                         VkImageLayout finalLayout) {
        VkDeviceSize total = 0;
        for (const auto& m : mips_data) total += m.size();
        Buf stg = create_buf(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        uint8_t* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, total, 0, reinterpret_cast<void**>(&p)));
        std::vector<VkBufferImageCopy> copies;
        VkDeviceSize off = 0;
        uint32_t mw = im.w, mh = im.h;
        for (uint32_t L = 0; L < uint32_t(mips_data.size()); ++L) {
            std::memcpy(p + off, mips_data[L].data(), mips_data[L].size());
            VkBufferImageCopy reg{};
            reg.bufferOffset = off;
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, L, 0, 1};
            reg.imageExtent = {mw, mh, 1};
            copies.push_back(reg);
            off += mips_data[L].size();
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
        }
        vkUnmapMemory(device, stg.mem);

        VkCommandBuffer cmd = begin_cmd();
        VkContext::img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               0, VK_ACCESS_TRANSFER_WRITE_BIT, uint32_t(mips_data.size()));
        vkCmdCopyBufferToImage(cmd, stg.buf, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               uint32_t(copies.size()), copies.data());
        VkContext::img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, uint32_t(mips_data.size()));
        end_submit_wait(cmd);
        destroy_buf(stg);
    }

    // Upload mip 0 and generate full mip chain on GPU via hardware vkCmdBlitImage!
    void upload_img_gpu_mips(const Img& im, const void* mip0_data, size_t mip0_bytes, VkImageLayout finalLayout) {
        Buf stg = create_buf(mip0_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, mip0_bytes, 0, &p));
        std::memcpy(p, mip0_data, mip0_bytes);
        vkUnmapMemory(device, stg.mem);

        VkCommandBuffer cmd = begin_cmd();
        VkContext::img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               0, VK_ACCESS_TRANSFER_WRITE_BIT, im.mips);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {im.w, im.h, 1};
        vkCmdCopyBufferToImage(cmd, stg.buf, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

        int32_t mw = int32_t(im.w), mh = int32_t(im.h);
        for (uint32_t L = 1; L < im.mips; ++L) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = im.img;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, L - 1, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b);

            int32_t nw = std::max(1, mw / 2), nh = std::max(1, mh / 2);
            VkImageBlit bl{};
            bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, L - 1, 0, 1};
            bl.srcOffsets[1] = {mw, mh, 1};
            bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, L, 0, 1};
            bl.dstOffsets[1] = {nw, nh, 1};
            vkCmdBlitImage(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);

            b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.newLayout = finalLayout;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b);
            mw = nw; mh = nh;
        }
        VkImageMemoryBarrier bLast{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        bLast.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bLast.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bLast.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bLast.newLayout = finalLayout;
        bLast.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bLast.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bLast.image = im.img;
        bLast.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, im.mips - 1, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &bLast);
        end_submit_wait(cmd);
        destroy_buf(stg);
    }

    void download_img(const Img& im, VkImageLayout curLayout, void* dst, VkDeviceSize sz) {
        Buf stg = create_buf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer cmd = begin_cmd();
        VkContext::img_barrier(cmd, im.img, curLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, 1);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {im.w, im.h, 1};
        vkCmdCopyImageToBuffer(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.buf, 1, &reg);
        VkContext::img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curLayout,
                               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, 1);
        end_submit_wait(cmd);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, sz, 0, &p));
        std::memcpy(dst, p, sz);
        vkUnmapMemory(device, stg.mem);
        destroy_buf(stg);
    }

    VkShaderModule compile_shader(const std::string& src, shaderc_shader_kind kind, const char* name) {
        shaderc::Compiler comp;
        shaderc::CompileOptions opts;
        opts.SetOptimizationLevel(shaderc_optimization_level_performance);
        opts.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
        auto res = comp.CompileGlslToSpv(src, kind, name, opts);
        if (res.GetCompilationStatus() != shaderc_compilation_status_success) {
            throw std::runtime_error(std::string("Shader compile error (") + name + "):\n" + res.GetErrorMessage());
        }
        std::vector<uint32_t> spv(res.cbegin(), res.cend());
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = spv.size() * 4;
        ci.pCode = spv.data();
        VkShaderModule mod;
        VK_CHECK(vkCreateShaderModule(device, &ci, nullptr, &mod));
        return mod;
    }

    VkSampler create_sampler(bool aniso, float maxAniso = 16.0f, bool clampEdge = false, bool shadowCmp = false, float mipLodBias = 0.0f) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        VkSamplerAddressMode am = clampEdge ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeU = am; sci.addressModeV = am; sci.addressModeW = am;
        sci.mipLodBias = mipLodBias;
        sci.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
        sci.maxAnisotropy = aniso ? std::min(maxAniso, props.limits.maxSamplerAnisotropy) : 1.0f;
        sci.maxLod = 16.0f;
        if (shadowCmp) {
            sci.compareEnable = VK_TRUE;
            sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        }
        VkSampler s;
        VK_CHECK(vkCreateSampler(device, &sci, nullptr, &s));
        return s;
    }
};

struct FrameMetrics {
    double shadow_ms = 0;
    double vis_ms = 0;
    double discover_ms = 0;
    double lru_alloc_ms = 0;
    double decode_ms = 0;
    double shade_ms = 0;
    double total_ms = 0;
    uint32_t misses_m2 = 0, misses_m1 = 0, misses_m0 = 0, evictions = 0, resident = 0;
};

struct CameraPose {
    Vec3 eye;
    Vec3 target;
};

inline std::vector<CameraPose> build_camera_path(const std::string& scene_name, int num_frames) {
    std::vector<CameraPose> path(num_frames);
    for (int i = 0; i < num_frames; ++i) {
        float t = float(i) / float(std::max(1, num_frames - 1));
        if (scene_name == "sponza") {
            // Iconic grand atrium walk from West end looking East, gently rising and panning across arches/drapes
            Vec3 eye = lerp3({-10.2f, 2.2f, -0.8f}, {4.2f, 4.8f, 1.4f}, t);
            Vec3 tgt = lerp3({3.0f, 3.0f, 0.2f}, {11.0f, 3.4f, -1.2f}, t);
            path[i] = {eye, tgt};
        } else {
            // Iconic Bistro exterior Parisian cobblestone street walk past Bistro corner, terrace, lanterns & facades
            Vec3 eye = lerp3({-22.0f, 3.0f, -0.5f}, {-13.5f, 2.5f, 4.8f}, t);
            Vec3 tgt = lerp3({-11.0f, 2.8f, 11.5f}, {-1.5f, 3.0f, 15.5f}, t);
            path[i] = {eye, tgt};
        }
    }
    return path;
}

inline double compute_frame_psnr_and_diff(const std::vector<uint8_t>& ref_rgba,
                                          const std::vector<uint8_t>& test_rgba,
                                          int w, int h,
                                          const std::string& diff_ppm_path,
                                          double& out_mae) {
    size_t n = size_t(w) * h;
    double mse = 0.0, mae = 0.0;
    std::vector<uint8_t> diff_rgb(n * 3);
    for (size_t i = 0; i < n; ++i) {
        double dr = double(test_rgba[i * 4 + 0]) - double(ref_rgba[i * 4 + 0]);
        double dg = double(test_rgba[i * 4 + 1]) - double(ref_rgba[i * 4 + 1]);
        double db = double(test_rgba[i * 4 + 2]) - double(ref_rgba[i * 4 + 2]);
        mse += (dr * dr + dg * dg + db * db) / (255.0 * 255.0);
        double a = (std::abs(dr) + std::abs(dg) + std::abs(db)) / 3.0;
        mae += a;
        // 8x magnified error heatmap (dark blue -> cyan -> yellow -> red)
        float e = clampf(float(a * 8.0 / 255.0), 0.0f, 1.0f);
        float hr = clampf(e * 2.5f - 0.5f, 0.0f, 1.0f);
        float hg = clampf(1.5f - std::abs(e * 2.5f - 1.25f), 0.0f, 1.0f) * (e > 0.01f ? 1.0f : 0.0f);
        float hb = clampf(1.0f - e * 2.0f, 0.0f, 1.0f) * (e > 0.01f ? 0.8f : 0.15f);
        diff_rgb[i * 3 + 0] = uint8_t(hr * 255.0f);
        diff_rgb[i * 3 + 1] = uint8_t(hg * 255.0f);
        diff_rgb[i * 3 + 2] = uint8_t(hb * 255.0f);
    }
    if (!diff_ppm_path.empty()) save_ppm(diff_ppm_path, w, h, diff_rgb);
    mse /= double(n * 3);
    out_mae = mae / double(n);
    return (mse <= 1e-12) ? 99.0 : (10.0 * std::log10(1.0 / mse));
}

inline void save_rgba_as_ppm(const std::string& path, int w, int h, const std::vector<uint8_t>& rgba) {
    size_t n = size_t(w) * h;
    std::vector<uint8_t> rgb(n * 3);
    for (size_t i = 0; i < n; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    save_ppm(path, w, h, rgb);
}

struct SceneSummaryRow {
    std::string scene;
    std::string device;
    std::string mode;
    double vram_tex_mb = 0;
    double vram_lru_mb = 0;
    double vram_total_mb = 0;
    double eff_bpp = 0;
    double cold_frame_ms = 0;
    double steady_total_ms = 0;
    double steady_vis_ms = 0;
    double steady_discover_ms = 0;
    double steady_decode_ms = 0;
    double steady_shade_ms = 0;
    double avg_misses_per_frame = 0;
    double max_resident_tiles = 0;
    double render_psnr_f0 = 0;
    double render_psnr_f30 = 0;
    double render_psnr_f59 = 0;
    double render_mae_avg = 0;
};

inline std::vector<uint32_t> build_coplanar_surface_ids(const LoadedScene& scene, float cosThresh);

struct RunModeFlags {
    bool run_uncomp = true;
    bool run_bcn = true;
    bool run_nntc = true;
    bool run_direct = true;
    bool run_jtc = true;
    bool msaa4 = false;
    bool gpu_direct_enc = true;
    bool nntc_default = false;
    bool direct_quarter = false;
    bool direct_adaptive = true;
    double adaptive_lambda = 1.5e-5;
};

// ---------------------------------------------------------------------------
// Run benchmark (Uncompressed, HW BC1+BC5+BC1, NNTC, JTC-Direct-BC7, and/or JTC-8ch + LRU)
// Supports both 1x and 4x MSAA (2-pass compacted surface-merged visibility buffer)!
// ---------------------------------------------------------------------------
inline std::vector<SceneSummaryRow> run_scene_benchmark(VkInstance inst, VkPhysicalDevice pd,
                                                        const std::string& scene_name,
                                                        const std::string& gltf_path,
                                                        int max_tex_dim,
                                                        float jtc_q_base,
                                                        int num_frames,
                                                        bool save_previews,
                                                        RunModeFlags flags = {}) {
    const int SW = 1920, SH = 1080;
    const int SHADOW_DIM = 2048;
    const uint32_t MAX_MISS_PER_MIP = 8192;
    const bool useMsaa4 = flags.msaa4;
    const std::string msTag = useMsaa4 ? "msaa4_" : "";

    // Stream-encode JTC-8ch directly during scene load when only JTC is requested (keeps host RAM < 2.5 GB at native 4K!)
    const bool stream_jtc_encode = (!flags.run_uncomp && !flags.run_bcn && !flags.run_nntc && !flags.run_direct && flags.run_jtc);
    std::vector<JTC8MaterialEncoded> streamedJtcMats;
    double streamedEncodeSec = 0.0;

    // 1. Load scene (using tiny temporary VkContext for GPU BC7 DDS decoding if needed)
    LoadedScene scene;
    {
        VkContext tmpVk;
        tmpVk.init(inst, pd);
        GpuDdsDecoder ddsDec;
        ddsDec.init(&tmpVk);

        if (stream_jtc_encode) {
            std::cout << "  GPU-accelerated 8-channel JTC encode (max_dim=" << max_tex_dim
                      << ", q=" << std::fixed << std::setprecision(3) << jtc_q_base << ")...\n";
            auto t0 = std::chrono::steady_clock::now();
            scene = load_gltf_scene(scene_name, gltf_path, max_tex_dim, ddsDec, nullptr, false, /*load_pixels=*/false);
            GpuJtc8Encoder gpuEnc;
            gpuEnc.init(&tmpVk);
            streamedJtcMats.resize(scene.materials.size());
            for (size_t mi = 0; mi < scene.materials.size(); ++mi) {
                auto& lm = scene.materials[mi];
                GpuJtc8Encoder::MatSourceDesc d;
                d.alb_path = lm.dds_albedo_path;
                d.nrm_path = lm.dds_normal_path;
                d.orm_path = lm.dds_spec_path;
                d.is_spec_gloss = lm.is_spec_gloss;
                d.is_alpha_masked = lm.is_alpha_masked;
                for (int i = 0; i < 4; ++i) d.baseF[i] = lm.baseF[i];
                d.roughF = lm.roughF; d.metalF = lm.metalF; d.glossF = lm.glossF;

                int nw = 64, nh = 64;
                streamedJtcMats[mi] = gpuEnc.encode_material_gpu(d, max_tex_dim, 1.0f, jtc_q_base, 0.14f,
                                                                 lm.alpha_mask_r8, nw, nh);
                lm.native_w = nw; lm.native_h = nh;
                lm.pbr.width = streamedJtcMats[mi].width;
                lm.pbr.height = streamedJtcMats[mi].height;
                scene.native_mip0_pixels += uint64_t(nw) * uint64_t(nh);
                if ((mi + 1) % 25 == 0) {
                    std::cout << "    GPU-encoded " << (mi + 1) << "/" << scene.materials.size() << " materials...\r" << std::flush;
                }
            }
            streamedEncodeSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "    GPU-loaded & encoded " << streamedJtcMats.size() << " materials in "
                      << std::fixed << std::setprecision(2) << streamedEncodeSec << " s!          \n";
        } else {
            scene = load_gltf_scene(scene_name, gltf_path, max_tex_dim, ddsDec);
        }
    }

    uint32_t numMats = uint32_t(scene.materials.size());
    uint64_t total_mip0_px = 0;
    for (const auto& m : scene.materials) total_mip0_px += uint64_t(m.pbr.width) * m.pbr.height;

    // Initialize main Vulkan 1.2 Graphics+Compute scene context
    VkSceneCtx vk;
    vk.init(inst, pd);
    std::string devName = vk.props.deviceName;
    double tsPeriodMs = double(vk.props.limits.timestampPeriod) * 1e-6;

    std::cout << "\n====================================================================\n";
    std::cout << "  Scene: " << scene_name << " | GPU: " << devName << "\n";
    std::cout << "  Tris: " << (scene.indices.size() / 3) << " | Unique Mats: " << numMats
              << " | Mip0 Mpx: " << std::fixed << std::setprecision(1) << (total_mip0_px / 1e6) << "\n";
    std::cout << "====================================================================\n";

    // Upload geometry buffers (shared across all 3 modes!)
    auto bufVerts = vk.create_buf(scene.vertices.size() * sizeof(SceneVertex),
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufInds = vk.create_buf(scene.indices.size() * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufTriMat = vk.create_buf(scene.tri_mat_id.size() * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufFrameU = vk.create_buf(sizeof(FrameUniformsGPU),
                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk.upload_buf(bufVerts, scene.vertices.data(), bufVerts.size);
    vk.upload_buf(bufInds, scene.indices.data(), bufInds.size);
    vk.upload_buf(bufTriMat, scene.tri_mat_id.data(), bufTriMat.size);

    // Upload lightweight 1-ch alpha masks for alpha-masked materials (shared across all modes!)
    VkSampler sampLinear = vk.create_sampler(false);
    VkSampler sampAniso16 = vk.create_sampler(true, 16.0f);
    VkSampler sampAniso16Bias2 = vk.create_sampler(true, 16.0f, false, false, 2.0f);
    VkSampler sampAniso8Clamp = vk.create_sampler(true, 8.0f, true);
    VkSampler sampShadow = vk.create_sampler(false, 1.0f, true, true);

    std::vector<VkSceneCtx::Img> alphaImgs(numMats);
    uint64_t alpha_mask_bytes = 0;
    {
        std::vector<uint8_t> white4(4, 255);
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            const auto& m = scene.materials[mi];
            if (m.is_alpha_masked) {
                int w = m.pbr.width, h = m.pbr.height;
                std::vector<uint8_t> a;
                if (!m.alpha_mask_r8.empty()) {
                    a = m.alpha_mask_r8;
                } else {
                    a.resize(size_t(w) * h);
                    for (size_t i = 0; i < a.size(); ++i) a[i] = uint8_t(clampf(m.pbr.ch[7][i], 0, 1) * 255.0f + 0.5f);
                }
                alphaImgs[mi] = vk.create_img(w, h, VK_FORMAT_R8_UNORM,
                                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
                vk.upload_img_mips(alphaImgs[mi], {a}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                alpha_mask_bytes += a.size();
            } else {
                alphaImgs[mi] = vk.create_img(2, 2, VK_FORMAT_R8_UNORM,
                                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
                vk.upload_img_mips(alphaImgs[mi], {white4}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
        }
    }

    // Create shared render targets: Shadow Map (2048^2 D32), Vis Buffer (1x or 4x MSAA), Output (1920x1080 RGBA8)
    auto imgShadow = vk.create_img(SHADOW_DIM, SHADOW_DIM, VK_FORMAT_D32_SFLOAT,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
    auto imgVis = vk.create_img(SW, SH, VK_FORMAT_R32_UINT,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, 1);
    auto imgDepth = vk.create_img(SW, SH, VK_FORMAT_D32_SFLOAT,
                                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkSceneCtx::Img imgVisMS{}, imgDepthMS{};
    VkSceneCtx::Buf bufEdgeMeta{}, bufEdgePx{}, bufTriSurf{};
    if (useMsaa4) {
        imgVisMS = vk.create_img(SW, SH, VK_FORMAT_R32_UINT,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                 1, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_4_BIT);
        imgDepthMS = vk.create_img(SW, SH, VK_FORMAT_D32_SFLOAT,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                   1, VK_IMAGE_ASPECT_DEPTH_BIT, VK_SAMPLE_COUNT_4_BIT);
        bufEdgeMeta = vk.create_buf(32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufEdgePx = vk.create_buf(size_t(SW) * SH * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto triSurfIds = build_coplanar_surface_ids(scene, 0.998f);
        bufTriSurf = vk.create_buf(triSurfIds.size() * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buf(bufTriSurf, triSurfIds.data(), bufTriSurf.size);
    }
    auto imgOut = vk.create_img(SW, SH, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
    {
        VkCommandBuffer cmd = vk.begin_cmd();
        VkContext::img_barrier(cmd, imgOut.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        if (useMsaa4)
            VkContext::img_barrier(cmd, imgVis.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        vk.end_submit_wait(cmd);
    }

    // Render passes & framebuffers for Shadow and Visibility Buffer
    VkRenderPass rpShadow = VK_NULL_HANDLE, rpVis = VK_NULL_HANDLE;
    VkFramebuffer fbShadow = VK_NULL_HANDLE, fbVis = VK_NULL_HANDLE;
    {
        VkAttachmentDescription ad{};
        ad.format = VK_FORMAT_D32_SFLOAT; ad.samples = VK_SAMPLE_COUNT_1_BIT;
        ad.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ad.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; ad.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        ad.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ad.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        VkAttachmentReference dref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; sp.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 1; rpci.pAttachments = &ad; rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        VK_CHECK(vkCreateRenderPass(vk.device, &rpci, nullptr, &rpShadow));

        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rpShadow; fbci.attachmentCount = 1; fbci.pAttachments = &imgShadow.view;
        fbci.width = SHADOW_DIM; fbci.height = SHADOW_DIM; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(vk.device, &fbci, nullptr, &fbShadow));
    }
    {
        VkAttachmentDescription ads[2]{};
        ads[0].format = VK_FORMAT_R32_UINT;
        ads[0].samples = useMsaa4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
        ads[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ads[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ads[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ads[0].finalLayout = useMsaa4 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        ads[1].format = VK_FORMAT_D32_SFLOAT;
        ads[1].samples = useMsaa4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
        ads[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ads[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        ads[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ads[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1; sp.pColorAttachments = &cref; sp.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 2; rpci.pAttachments = ads; rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        VK_CHECK(vkCreateRenderPass(vk.device, &rpci, nullptr, &rpVis));

        VkImageView views[2] = {useMsaa4 ? imgVisMS.view : imgVis.view, useMsaa4 ? imgDepthMS.view : imgDepth.view};
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rpVis; fbci.attachmentCount = 2; fbci.pAttachments = views;
        fbci.width = SW; fbci.height = SH; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(vk.device, &fbci, nullptr, &fbVis));
    }

    // Bindless alpha descriptor set for Shadow & Vis raster passes
    VkDescriptorSetLayout dslAlpha = VK_NULL_HANDLE;
    VkDescriptorSet dsAlpha = VK_NULL_HANDLE;
    {
        VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorBindingFlags bf = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        bfci.bindingCount = 1; bfci.pBindingFlags = &bf;
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.pNext = &bfci; ci.bindingCount = 1; ci.pBindings = &b;
        VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &ci, nullptr, &dslAlpha));

        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslAlpha;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsAlpha));
        std::vector<VkDescriptorImageInfo> infos(numMats);
        for (uint32_t i = 0; i < numMats; ++i)
            infos[i] = {sampLinear, alphaImgs[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = dsAlpha; w.dstBinding = 0; w.descriptorCount = numMats;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w.pImageInfo = infos.data();
        vkUpdateDescriptorSets(vk.device, 1, &w, 0, nullptr);
    }

    // Graphics Pipelines: Shadow & VisBuffer
    VkPipelineLayout plShadow = VK_NULL_HANDLE, plVis = VK_NULL_HANDLE;
    VkPipeline pipeShadow = VK_NULL_HANDLE, pipeVis = VK_NULL_HANDLE;
    auto build_gfx = [&](const char* vs, const char* fs, VkRenderPass rp, uint32_t pcBytes, bool hasColor,
                         uint32_t vw, uint32_t vh, VkSampleCountFlagBits samples, VkPipelineLayout& outPl, VkPipeline& outPipe) {
        VkShaderModule vm = vk.compile_shader(vs, shaderc_glsl_vertex_shader, "gfx.vert");
        VkShaderModule fm = vk.compile_shader(fs, shaderc_glsl_fragment_shader, "gfx.frag");
        VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
        };
        VkVertexInputBindingDescription vbd{0, sizeof(SceneVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vad[3] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vbd;
        vi.vertexAttributeDescriptionCount = 3; vi.pVertexAttributeDescriptions = vad;
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, float(vw), float(vh), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {vw, vh}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        if (!hasColor) { rs.depthBiasEnable = VK_TRUE; rs.depthBiasConstantFactor = 1.5f; rs.depthBiasSlopeFactor = 1.75f; }
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = samples;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = hasColor ? 1u : 0u; cb.pAttachments = hasColor ? &cba : nullptr;

        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, pcBytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dslAlpha;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(vk.device, &plci, nullptr, &outPl));

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = stages; gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = outPl; gpci.renderPass = rp;
        VK_CHECK(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &outPipe));
        vkDestroyShaderModule(vk.device, vm, nullptr);
        vkDestroyShaderModule(vk.device, fm, nullptr);
    };
    build_gfx(SHADER_SHADOW_VERT, SHADER_SHADOW_FRAG, rpShadow, 72, false, SHADOW_DIM, SHADOW_DIM, VK_SAMPLE_COUNT_1_BIT, plShadow, pipeShadow);
    build_gfx(SHADER_VIS_VERT, SHADER_VIS_FRAG, rpVis, 76, true, SW, SH, useMsaa4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT, plVis, pipeVis);

    // Helper to record Shadow + Visibility passes
    Vec3 sunDir = (scene_name == "sponza") ? norm3({0.32f, 0.88f, 0.35f}) : norm3({-0.55f, 0.72f, -0.42f});
    Vec3 sunTarget = (scene_name == "sponza") ? Vec3{0.0f, 3.0f, 0.0f} : Vec3{-10.0f, 3.0f, 12.0f};
    float sunRad = (scene_name == "sponza") ? 18.0f : 36.0f;
    Mat4 lightVP = mat4_mul(mat4_ortho_vk(-sunRad, sunRad, -sunRad, sunRad, 1.0f, sunRad * 4.0f),
                            mat4_lookat(sunTarget + sunDir * (sunRad * 2.0f), sunTarget, {0, 1, 0}));

    // Render static shadow map once (and also time it once for reporting)
    auto record_shadow = [&](VkCommandBuffer cmd) {
        VkClearValue cv{}; cv.depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rpShadow; rpbi.framebuffer = fbShadow;
        rpbi.renderArea = {{0, 0}, {SHADOW_DIM, SHADOW_DIM}};
        rpbi.clearValueCount = 1; rpbi.pClearValues = &cv;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeShadow);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plShadow, 0, 1, &dsAlpha, 0, nullptr);
        VkDeviceSize zoff = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &bufVerts.buf, &zoff);
        vkCmdBindIndexBuffer(cmd, bufInds.buf, 0, VK_INDEX_TYPE_UINT32);
        struct { float m[16]; uint32_t matId, masked; } pc;
        std::memcpy(pc.m, lightVP.m, 64);
        for (const auto& dr : scene.draws) {
            pc.matId = dr.matId; pc.masked = dr.isAlphaMasked ? 1u : 0u;
            vkCmdPushConstants(cmd, plShadow, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            vkCmdDrawIndexed(cmd, dr.indexCount, 1, dr.firstIndex, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
    };

    {
        for (int w = 0; w < 3; ++w) {
            VkCommandBuffer cmd = vk.begin_cmd();
            record_shadow(cmd);
            vk.end_submit_wait(cmd);
        }
    }

    auto camPath = build_camera_path(scene_name, num_frames);
    Mat4 proj = mat4_persp_vk(55.0f, float(SW) / float(SH), 0.15f, 250.0f);

    auto make_frame_u = [&](int fi) {
        FrameUniformsGPU fu{};
        Mat4 view = mat4_lookat(camPath[fi].eye, camPath[fi].target, {0, 1, 0});
        Mat4 vp = mat4_mul(proj, view);
        std::memcpy(fu.viewProj, vp.m, 64);
        std::memcpy(fu.lightVP, lightVP.m, 64);
        fu.camPos[0] = camPath[fi].eye.x; fu.camPos[1] = camPath[fi].eye.y; fu.camPos[2] = camPath[fi].eye.z; fu.camPos[3] = 1.0f;
        fu.sunDir[0] = sunDir.x; fu.sunDir[1] = sunDir.y; fu.sunDir[2] = sunDir.z; fu.sunDir[3] = 0.0f;
        fu.sunColor[0] = 3.2f; fu.sunColor[1] = 2.95f; fu.sunColor[2] = 2.55f; fu.sunColor[3] = 1.0f;
        fu.skyColor[0] = 0.36f; fu.skyColor[1] = 0.48f; fu.skyColor[2] = 0.72f; fu.skyColor[3] = 1.0f;
        fu.groundColor[0] = 0.24f; fu.groundColor[1] = 0.20f; fu.groundColor[2] = 0.16f; fu.groundColor[3] = 1.0f;
        fu.screenW = SW; fu.screenH = SH;
        fu.frameIdx = uint32_t(fi + 1);
        fu.maxMissPerMip = MAX_MISS_PER_MIP;
        return fu;
    };

    auto record_vis = [&](VkCommandBuffer cmd, const FrameUniformsGPU& fu) {
        VkClearValue cvs[2]{};
        cvs[0].color.uint32[0] = 0u;
        cvs[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rpVis; rpbi.framebuffer = fbVis;
        rpbi.renderArea = {{0, 0}, {SW, SH}};
        rpbi.clearValueCount = 2; rpbi.pClearValues = cvs;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeVis);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plVis, 0, 1, &dsAlpha, 0, nullptr);
        VkDeviceSize zoff = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &bufVerts.buf, &zoff);
        vkCmdBindIndexBuffer(cmd, bufInds.buf, 0, VK_INDEX_TYPE_UINT32);
        struct { float m[16]; uint32_t firstTri, matId, masked; } pc;
        std::memcpy(pc.m, fu.viewProj, 64);
        for (const auto& dr : scene.draws) {
            pc.firstTri = dr.firstIndex / 3u;
            pc.matId = dr.matId;
            pc.masked = dr.isAlphaMasked ? 1u : 0u;
            vkCmdPushConstants(cmd, plVis, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            vkCmdDrawIndexed(cmd, dr.indexCount, 1, dr.firstIndex, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
    };

    // Helper to build compute pipeline with optional bindless array binding flags
    auto make_comp = [&](const std::string& src, const char* name,
                         const std::vector<VkDescriptorSetLayoutBinding>& bnds,
                         uint32_t pcBytes,
                         VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
        std::vector<VkDescriptorBindingFlags> flags(bnds.size(), 0u);
        for (size_t i = 0; i < bnds.size(); ++i)
            if (bnds[i].descriptorCount > 1) flags[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        bfci.bindingCount = uint32_t(flags.size()); bfci.pBindingFlags = flags.data();
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.pNext = &bfci; dci.bindingCount = uint32_t(bnds.size()); dci.pBindings = bnds.data();
        VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &dci, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        if (pcBytes > 0) { plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr; }
        VK_CHECK(vkCreatePipelineLayout(vk.device, &plci, nullptr, &pl));
        VkShaderModule mod = vk.compile_shader(src, shaderc_glsl_compute_shader, name);
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
        cpci.layout = pl;
        VK_CHECK(vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
        vkDestroyShaderModule(vk.device, mod, nullptr);
    };

    std::vector<SceneSummaryRow> summaries;
    std::array<std::vector<uint8_t>, 3> refFrames; // frames 0, 30, 59
    int snapIdx[3] = {0, num_frames / 2, num_frames - 1};

    // Optional 4x MSAA 2-Pass Surface-Merging Classifier
    VkDescriptorSetLayout dslCls = VK_NULL_HANDLE;
    VkPipelineLayout plCls = VK_NULL_HANDLE;
    VkPipeline pipeCls = VK_NULL_HANDLE;
    VkDescriptorSet dsCls = VK_NULL_HANDLE;
    if (useMsaa4) {
        make_comp(build_shader_msaa4_classify(), "msaa4_classify.comp", {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16, dslCls, plCls, pipeCls);
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslCls;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsCls));
        VkDescriptorImageInfo iV{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iV1{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bS{bufTriSurf.buf, 0, VK_WHOLE_SIZE}, bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[5] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iV, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bS, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iV1, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
        };
        vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
    }

    auto record_vis_and_classify = [&](VkCommandBuffer cmd, const FrameUniformsGPU& fu) {
        record_vis(cmd, fu);
        if (useMsaa4) {
            VkContext::compute_barrier(cmd);
            uint32_t initMeta[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            vkCmdUpdateBuffer(cmd, bufEdgeMeta.buf, 0, sizeof(initMeta), initMeta);
            VkMemoryBarrier ub{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            ub.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ub.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &ub, 0, nullptr, 0, nullptr);
            struct { uint32_t w, h, stats, pad; } pc{uint32_t(SW), uint32_t(SH), 0u, 0u};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeCls);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plCls, 0, 1, &dsCls, 0, nullptr);
            vkCmdPushConstants(cmd, plCls, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            VkMemoryBarrier cb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            cb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            cb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                 0, 1, &cb, 0, nullptr, 0, nullptr);
        }
    };

    // Fast GPU scan of all 60 flythrough frames to identify exact visible materials (for NNTC encoder)
    std::vector<uint8_t> visibleMats(numMats, 1);
    if (flags.run_nntc) {
        VkDescriptorSetLayout dslMark; VkPipelineLayout plMark; VkPipeline pipeMark;
        make_comp(useMsaa4 ? SHADER_MARK_VISIBLE_MATS_MS4 : SHADER_MARK_VISIBLE_MATS_1X, "mark_vis.comp", {
            {0, useMsaa4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8, dslMark, plMark, pipeMark);
        auto bufUsed = vk.create_buf(numMats * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        std::vector<uint32_t> zeros(numMats, 0);
        vk.upload_buf(bufUsed, zeros.data(), bufUsed.size);
        VkDescriptorSet dsMark;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslMark;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsMark));
        VkDescriptorImageInfo iV = useMsaa4
            ? VkDescriptorImageInfo{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
            : VkDescriptorImageInfo{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE}, bU{bufUsed.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[3] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsMark, 0, 0, 1,
             useMsaa4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iV, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsMark, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsMark, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bU, nullptr},
        };
        vkUpdateDescriptorSets(vk.device, 3, w, 0, nullptr);
        for (int fi = 0; fi < num_frames; ++fi) {
            auto fu = make_frame_u(fi);
            VkCommandBuffer cmd = vk.begin_cmd();
            record_vis(cmd, fu);
            VkContext::compute_barrier(cmd);
            struct { uint32_t w, h; } pc{uint32_t(SW), uint32_t(SH)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeMark);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plMark, 0, 1, &dsMark, 0, nullptr);
            vkCmdPushConstants(cmd, plMark, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            vk.end_submit_wait(cmd);
        }
        vk.download_buf(bufUsed, zeros.data(), bufUsed.size);
        uint32_t visCnt = 0;
        for (uint32_t i = 0; i < numMats; ++i) { visibleMats[i] = zeros[i] ? 1 : 0; visCnt += visibleMats[i]; }
        std::cout << "  [Visible Material Scan] " << visCnt << " / " << numMats << " materials visible across " << num_frames << " flythrough frames\n" << std::flush;
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsMark);
        vkDestroyPipeline(vk.device, pipeMark, nullptr); vkDestroyPipelineLayout(vk.device, plMark, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslMark, nullptr);
        vk.destroy_buf(bufUsed);
    }

    // =======================================================================
    // MODE 1 & MODE 2: Hardware PBR Pipeline (Uncompressed RGBA8, then HW BC1+BC5+BC1)
    // =======================================================================
    VkDescriptorSetLayout dslHw = VK_NULL_HANDLE, dslHwMS = VK_NULL_HANDLE;
    VkPipelineLayout plHw = VK_NULL_HANDLE, plHwMS = VK_NULL_HANDLE;
    VkPipeline pipeHw = VK_NULL_HANDLE, pipeHwMS = VK_NULL_HANDLE;
    make_comp(build_shader_shade_hw_pbr(1), "shade_hw_pbr.comp", {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, 0, dslHw, plHw, pipeHw);
    if (useMsaa4) {
        make_comp(build_shader_shade_hw_pbr(2), "shade_hw_pbr_ms4.comp", {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslHwMS, plHwMS, pipeHwMS);
    }

    auto run_hw_mode = [&](bool use_bcn) {
        std::string modeName = use_bcn ? "HW-BC1+BC5+BC1" : "Uncompressed-RGBA8";
        std::cout << "\n  Uploading " << modeName << " textures for " << numMats << " materials...\n";
        auto t0 = std::chrono::steady_clock::now();

        std::vector<VkSceneCtx::Img> imAlb(numMats), imNrm(numMats), imOrm(numMats);
        uint64_t texBytes = alpha_mask_bytes;

        // Prepare mip data in parallel across CPU cores
        struct MatUpload {
            uint32_t w, h;
            std::vector<std::vector<uint8_t>> alb, nrm, orm;
        };
        std::vector<MatUpload> ups(numMats);
        std::atomic<uint32_t> nextM{0};
        int nThreads = std::max(1, int(std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int t = 0; t < nThreads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    uint32_t mi = nextM.fetch_add(1);
                    if (mi >= numMats) break;
                    const auto& src = scene.materials[mi].pbr;
                    ups[mi].w = uint32_t(src.width);
                    ups[mi].h = uint32_t(src.height);
                    PBRTexture cur = src;
                    while (true) {
                        int w = cur.width, h = cur.height;
                        if (use_bcn) {
                            if (w < 4 || h < 4) break;
                            BCnEncoded b = compress_bcn_baselines(cur);
                            std::vector<uint8_t> ba(b.albedo_bc1.size() * sizeof(BC1Block));
                            std::memcpy(ba.data(), b.albedo_bc1.data(), ba.size());
                            std::vector<uint8_t> bn(b.normal_bc5.size() * sizeof(BC4Block));
                            std::memcpy(bn.data(), b.normal_bc5.data(), bn.size());
                            std::vector<uint8_t> bo(b.orm_bc1.size() * sizeof(BC1Block));
                            std::memcpy(bo.data(), b.orm_bc1.data(), bo.size());
                            ups[mi].alb.push_back(std::move(ba));
                            ups[mi].nrm.push_back(std::move(bn));
                            ups[mi].orm.push_back(std::move(bo));
                            if (w == 4 || h == 4) break;
                        } else {
                            size_t n = size_t(w) * h;
                            std::vector<uint8_t> a(n * 4), nr(n * 2), o(n * 4);
                            for (size_t i = 0; i < n; ++i) {
                                a[i * 4 + 0] = uint8_t(clampf(cur.ch[0][i], 0, 1) * 255.0f + 0.5f);
                                a[i * 4 + 1] = uint8_t(clampf(cur.ch[1][i], 0, 1) * 255.0f + 0.5f);
                                a[i * 4 + 2] = uint8_t(clampf(cur.ch[2][i], 0, 1) * 255.0f + 0.5f);
                                a[i * 4 + 3] = 255;
                                nr[i * 2 + 0] = uint8_t(clampf(cur.ch[3][i] * 0.5f + 0.5f, 0, 1) * 255.0f + 0.5f);
                                nr[i * 2 + 1] = uint8_t(clampf(cur.ch[4][i] * 0.5f + 0.5f, 0, 1) * 255.0f + 0.5f);
                                o[i * 4 + 0] = 255;
                                o[i * 4 + 1] = uint8_t(clampf(cur.ch[5][i], 0, 1) * 255.0f + 0.5f);
                                o[i * 4 + 2] = uint8_t(clampf(cur.ch[6][i], 0, 1) * 255.0f + 0.5f);
                                o[i * 4 + 3] = 255;
                            }
                            ups[mi].alb.push_back(std::move(a));
                            ups[mi].nrm.push_back(std::move(nr));
                            ups[mi].orm.push_back(std::move(o));
                            if (w == 1 && h == 1) break;
                        }
                        cur = downsample_pbr(cur);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        for (uint32_t mi = 0; mi < numMats; ++mi) {
            uint32_t mips = uint32_t(ups[mi].alb.size());
            VkFormat fA = use_bcn ? VK_FORMAT_BC1_RGB_UNORM_BLOCK : VK_FORMAT_R8G8B8A8_UNORM;
            VkFormat fN = use_bcn ? VK_FORMAT_BC5_UNORM_BLOCK     : VK_FORMAT_R8G8_UNORM;
            VkFormat fO = use_bcn ? VK_FORMAT_BC1_RGB_UNORM_BLOCK : VK_FORMAT_R8G8B8A8_UNORM;
            imAlb[mi] = vk.create_img(ups[mi].w, ups[mi].h, fA, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mips);
            imNrm[mi] = vk.create_img(ups[mi].w, ups[mi].h, fN, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mips);
            imOrm[mi] = vk.create_img(ups[mi].w, ups[mi].h, fO, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mips);
            vk.upload_img_mips(imAlb[mi], ups[mi].alb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_mips(imNrm[mi], ups[mi].nrm, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_mips(imOrm[mi], ups[mi].orm, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            for (const auto& v : ups[mi].alb) texBytes += v.size();
            for (const auto& v : ups[mi].nrm) texBytes += v.size();
            for (const auto& v : ups[mi].orm) texBytes += v.size();
            ups[mi] = {}; // free host RAM immediately
        }
        auto t1 = std::chrono::steady_clock::now();
        std::cout << "    Prepared & uploaded " << (texBytes / 1e6) << " MB in "
                  << std::chrono::duration<double>(t1 - t0).count() << " s\n";

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = vk.descPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dslHw;
        VkDescriptorSet dsHw;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &dsai, &dsHw));

        VkDescriptorImageInfo iVis{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bI{bufInds.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bU{bufFrameU.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
        std::vector<VkDescriptorImageInfo> iA(numMats), iN(numMats), iO(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            iA[i] = {sampAniso16, imAlb[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iN[i] = {sampAniso16, imNrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iO[i] = {sampAniso16, imOrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkWriteDescriptorSet w[10] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iVis, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 7, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iN.data(), nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iO.data(), nullptr, nullptr},
        };
        vkUpdateDescriptorSets(vk.device, 10, w, 0, nullptr);

        VkDescriptorSet dsHwMS = VK_NULL_HANDLE;
        if (useMsaa4) {
            VkDescriptorSetAllocateInfo ai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai2.descriptorPool = vk.descPool; ai2.descriptorSetCount = 1; ai2.pSetLayouts = &dslHwMS;
            VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai2, &dsHwMS));
            VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE}, bTS{bufTriSurf.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w2[13] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 7, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iN.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iO.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwMS, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTS, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 13, w2, 0, nullptr);
        }

        // Warmup 20 frames so GPU locks full P0 boost clocks before Frame 0
        for (int wm = 0; wm < 20; ++wm) {
            auto fu = make_frame_u(0);
            vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            record_vis_and_classify(cmd, fu);
            if (!useMsaa4) VkContext::compute_barrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHw);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHw, 0, 1, &dsHw, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHwMS);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHwMS, 0, 1, &dsHwMS, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
            vk.end_submit_wait(cmd);
        }

        std::vector<double> visMs, shadeMs, totMs;
        double psnrs[3] = {99, 99, 99};
        double mae_sum = 0.0;

        for (int fi = 0; fi < num_frames; ++fi) {
            auto fu = make_frame_u(fi);
            vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            vkCmdResetQueryPool(cmd, vk.queryPool, 0, 4);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);
            record_vis_and_classify(cmd, fu);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);
            if (!useMsaa4) VkContext::compute_barrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHw);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHw, 0, 1, &dsHw, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHwMS);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHwMS, 0, 1, &dsHwMS, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 2);
            vk.end_submit_wait(cmd);

            uint64_t ts[3]{};
            vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 3, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            double vms = double(ts[1] - ts[0]) * tsPeriodMs;
            double sms = double(ts[2] - ts[1]) * tsPeriodMs;
            visMs.push_back(vms);
            shadeMs.push_back(sms);
            totMs.push_back(vms + sms);

            for (int si = 0; si < 3; ++si) {
                if (fi == snapIdx[si]) {
                    std::vector<uint8_t> rgba(SW * SH * 4);
                    vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
                    if (!use_bcn) {
                        refFrames[si] = rgba;
                        if (save_previews && si == 1)
                            save_rgba_as_ppm("results/render_" + scene_name + "_" + msTag + "uncomp.ppm", SW, SH, rgba);
                    } else {
                        if (!refFrames[si].empty()) {
                            double mae = 0;
                            std::string dp = (save_previews && si == 1) ? ("results/diff_" + scene_name + "_" + msTag + "bcn.ppm") : "";
                            psnrs[si] = compute_frame_psnr_and_diff(refFrames[si], rgba, SW, SH, dp, mae);
                            mae_sum += mae;
                        } else {
                            psnrs[si] = 0.0;
                        }
                        if (save_previews && si == 1)
                            save_rgba_as_ppm("results/render_" + scene_name + "_" + msTag + "bcn.ppm", SW, SH, rgba);
                    }
                }
            }
        }

        // Compute median steady-state (frames 1..N-1)
        auto med = [](std::vector<double> v) {
            if (v.size() > 1) v.erase(v.begin());
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };

        SceneSummaryRow row;
        row.scene = scene_name;
        row.device = devName;
        row.mode = modeName;
        row.vram_tex_mb = double(texBytes) / 1e6;
        row.vram_lru_mb = 0.0;
        row.vram_total_mb = row.vram_tex_mb;
        row.eff_bpp = double(texBytes * 8ull) / double(total_mip0_px);
        row.cold_frame_ms = totMs[0];
        row.steady_vis_ms = med(visMs);
        row.steady_shade_ms = med(shadeMs);
        row.steady_total_ms = med(totMs);
        row.render_psnr_f0 = psnrs[0];
        row.render_psnr_f30 = psnrs[1];
        row.render_psnr_f59 = psnrs[2];
        row.render_mae_avg = mae_sum / 3.0;
        summaries.push_back(row);

        std::printf("  [%s] VRAM: %.1f MB (%.2f bpp) | Frame0: %.2f ms | Steady: %.2f ms (Vis %.2f + Shade %.2f) | Render PSNR: %.2f dB\n",
                    modeName.c_str(), row.vram_total_mb, row.eff_bpp, row.cold_frame_ms,
                    row.steady_total_ms, row.steady_vis_ms, row.steady_shade_ms, row.render_psnr_f30);

        // Free mode textures immediately to keep 4 GB VRAM clean for next mode!
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsHw);
        if (useMsaa4) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsHwMS);
        for (uint32_t i = 0; i < numMats; ++i) {
            vk.destroy_img(imAlb[i]); vk.destroy_img(imNrm[i]); vk.destroy_img(imOrm[i]);
        }
    };

    if (flags.run_uncomp) run_hw_mode(false); // Uncompressed RGBA8+RG8+RGBA8
    if (flags.run_bcn)    run_hw_mode(true);  // Hardware Compressed BC1+BC5+BC1

    // =======================================================================
    // MODE 2b: JTC-Direct-BC7 (Zero-Cache 2-Tap Linear KLT in Pure HW BC7)
    // =======================================================================
    if (flags.run_direct) {
        VkDescriptorSetLayout dslDir = VK_NULL_HANDLE, dslDirMS = VK_NULL_HANDLE;
        VkPipelineLayout plDir = VK_NULL_HANDLE, plDirMS = VK_NULL_HANDLE;
        VkPipeline pipeDir = VK_NULL_HANDLE, pipeDirMS = VK_NULL_HANDLE;
        make_comp(build_shader_shade_direct_bc7(1), "shade_direct_bc7.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslDir, plDir, pipeDir);
        if (useMsaa4) {
            make_comp(build_shader_shade_direct_bc7(2), "shade_direct_bc7_ms4.comp", {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            }, 0, dslDirMS, plDirMS, pipeDirMS);
        }

        struct alignas(16) DirectBC7MatGPU {
            float M0[8][4];
            float M1[8][4];
            float biasLo[4];
            float biasHi[4];
            uint32_t meta[4];
        };

        JtcDirectBC7GpuEncoder gpuDirEnc;
        if (flags.gpu_direct_enc) {
            uint32_t cap = std::max<uint32_t>(1024u, uint32_t(max_tex_dim));
            gpuDirEnc.init(vk.phys, vk.device, vk.queueFamily, vk.queue, cap);
        }

        auto run_direct_bc7_mode = [&](int plane1_div, const std::string& modeName, const std::string& tag) {
            std::cout << "\n  Encoding & uploading " << modeName << " for " << numMats << " materials ("
                      << (flags.gpu_direct_enc ? "Vulkan GPU Compute" : "CPU") << ")...\n";
            auto t0 = std::chrono::steady_clock::now();
            if (flags.gpu_direct_enc) gpuDirEnc.reset_prof();

            JtcDirectBC7Config cfg;
            cfg.name = modeName;
            cfg.plane1_div = plane1_div;
            cfg.plane1_bc7 = true;
            cfg.plane0_bc5_pair = false;

            std::vector<VkSceneCtx::Img> imP0(numMats), imP1(numMats);
            std::vector<DirectBC7MatGPU> matBufData(numMats);
            uint64_t texBytes = alpha_mask_bytes + sizeof(DirectBC7MatGPU) * numMats;
            int adapHist[4]{}; // [0]=1x1, [1]=1/4x, [2]=1/2x, [3]=1x

            for (uint32_t mi = 0; mi < numMats; ++mi) {
                if (flags.gpu_direct_enc) {
                    const auto& pbr = scene.materials[mi].pbr;
                    const PBRTexture* nextPbr = (mi + 1 < numMats) ? &scene.materials[mi + 1].pbr : nullptr;
                    float M0[8][4]{}, M1[8][4]{}, bias[8]{};
                    uint32_t p1ConstFlag = 0u;
                    if (plane1_div == 0) {
                        int chosenDiv = 2;
                        auto allocDst = [&](int cDiv, int nm0, int w1, int h1, int nm1,
                                            VkImage& p0, VkImageView& v0, VkImage& p1, VkImageView& v1) {
                            imP0[mi] = vk.create_img(uint32_t(pbr.width), uint32_t(pbr.height), VK_FORMAT_BC7_UNORM_BLOCK,
                                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(nm0));
                            imP1[mi] = vk.create_img(uint32_t(w1), uint32_t(h1), VK_FORMAT_BC7_UNORM_BLOCK,
                                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(nm1));
                            p0 = imP0[mi].img; v0 = imP0[mi].view;
                            p1 = imP1[mi].img; v1 = imP1[mi].view;
                        };
                        texBytes += gpuDirEnc.encode_to_gpu_images_adaptive(pbr, /*hasCh7=*/false, flags.adaptive_lambda,
                                                                            allocDst, M0, M1, bias, &chosenDiv, nullptr, nextPbr);
                        if (chosenDiv == 0) { adapHist[0]++; p1ConstFlag = 1u; }
                        else if (chosenDiv == 4) adapHist[1]++;
                        else if (chosenDiv == 2) adapHist[2]++;
                        else adapHist[3]++;
                    } else {
                        int numMips = JtcDirectBC7GpuEncoder::compute_num_mips(pbr.width, pbr.height, plane1_div);
                        int w1 = std::max(1, pbr.width / plane1_div);
                        int h1 = std::max(1, pbr.height / plane1_div);
                        imP0[mi] = vk.create_img(uint32_t(pbr.width), uint32_t(pbr.height), VK_FORMAT_BC7_UNORM_BLOCK,
                                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(numMips));
                        imP1[mi] = vk.create_img(uint32_t(w1), uint32_t(h1), VK_FORMAT_BC7_UNORM_BLOCK,
                                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(numMips));
                        texBytes += gpuDirEnc.encode_to_gpu_images(pbr, /*hasCh7=*/false, plane1_div,
                                                                   imP0[mi].img, imP0[mi].view,
                                                                   imP1[mi].img, imP1[mi].view,
                                                                   M0, M1, bias, nullptr, nextPbr);
                    }
                    for (int r = 0; r < 8; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            matBufData[mi].M0[r][c] = M0[r][c];
                            matBufData[mi].M1[r][c] = M1[r][c];
                        }
                        if (r < 4) matBufData[mi].biasLo[r] = bias[r];
                        else       matBufData[mi].biasHi[r - 4] = bias[r];
                    }
                    matBufData[mi].meta[0] = p1ConstFlag;
                } else {
                    JtcDirectBC7Config cpuCfg = cfg;
                    if (cpuCfg.plane1_div == 0) cpuCfg.plane1_div = 2;
                    JtcDirectBC7Asset a = encode_jtc_direct_bc7(scene.materials[mi].pbr, /*hasCh7=*/false, cpuCfg);
                    for (int r = 0; r < 8; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            matBufData[mi].M0[r][c] = a.M0[r][c];
                            matBufData[mi].M1[r][c] = a.M1[r][c];
                        }
                        if (r < 4) matBufData[mi].biasLo[r] = a.bias[r];
                        else       matBufData[mi].biasHi[r - 4] = a.bias[r];
                    }
                    matBufData[mi].meta[0] = 0u;
                    std::vector<std::vector<uint8_t>> m0, m1;
                    m0.reserve(a.num_mips); m1.reserve(a.num_mips);
                    for (int L = 0; L < a.num_mips; ++L) {
                        texBytes += a.mips[L].tex0.size() + a.mips[L].tex1.size();
                        m0.push_back(std::move(a.mips[L].tex0));
                        m1.push_back(std::move(a.mips[L].tex1));
                    }
                    imP0[mi] = vk.create_img(a.mips[0].w0, a.mips[0].h0, VK_FORMAT_BC7_UNORM_BLOCK,
                                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(m0.size()));
                    imP1[mi] = vk.create_img(a.mips[0].w1, a.mips[0].h1, VK_FORMAT_BC7_UNORM_BLOCK,
                                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(m1.size()));
                    vk.upload_img_mips(imP0[mi], m0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    vk.upload_img_mips(imP1[mi], m1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                }
            }

            auto bufDirMats = vk.create_buf(sizeof(DirectBC7MatGPU) * numMats,
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_buf(bufDirMats, matBufData.data(), sizeof(DirectBC7MatGPU) * numMats);

            auto t1 = std::chrono::steady_clock::now();
            std::cout << "    Encoded & uploaded " << std::fixed << std::setprecision(1) << (texBytes / 1e6)
                      << " MB in " << std::chrono::duration<double>(t1 - t0).count() << " s";
            if (flags.gpu_direct_enc) {
                std::printf("  [pack %.0fms | sub1 %.0fms | sub2 %.0fms | sub3 %.0fms (dn %.0f + bc7 %.0f + cp %.0f + rdg %.0f) | cpu %.0fms]",
                            gpuDirEnc.prof_pack_ms, gpuDirEnc.prof_sub1_ms, gpuDirEnc.prof_sub2_ms,
                            gpuDirEnc.prof_sub3_ms, gpuDirEnc.prof_s3_down_ms, gpuDirEnc.prof_s3_bc7_ms,
                            gpuDirEnc.prof_s3_cpy_ms, gpuDirEnc.prof_s3_rdg_ms, gpuDirEnc.prof_cpu_ms);
                if (plane1_div == 0) {
                    std::printf("  | Adaptive split(lam=%.1e): 1x1=%d, 1/4x=%d, 1/2x=%d, 1x=%d",
                                flags.adaptive_lambda, adapHist[0], adapHist[1], adapHist[2], adapHist[3]);
                }
            }
            std::cout << "\n";

            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorPool = vk.descPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dslDir;
            VkDescriptorSet dsDir;
            VK_CHECK(vkAllocateDescriptorSets(vk.device, &dsai, &dsDir));

            VkDescriptorImageInfo iVis{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bI{bufInds.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bU{bufFrameU.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo bDM{bufDirMats.buf, 0, VK_WHOLE_SIZE};
            std::vector<VkDescriptorImageInfo> i0(numMats), i1(numMats);
            for (uint32_t i = 0; i < numMats; ++i) {
                i0[i] = {sampAniso16, imP0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                i1[i] = {sampAniso16, imP1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            }
            VkWriteDescriptorSet w[10] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iVis, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bDM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i0.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDir, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i1.data(), nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 10, w, 0, nullptr);

            VkDescriptorSet dsDirMS = VK_NULL_HANDLE;
            if (useMsaa4) {
                VkDescriptorSetAllocateInfo ai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                ai2.descriptorPool = vk.descPool; ai2.descriptorSetCount = 1; ai2.pSetLayouts = &dslDirMS;
                VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai2, &dsDirMS));
                VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkDescriptorBufferInfo bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE}, bTS{bufTriSurf.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w2[13] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bDM, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i0.data(), nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i1.data(), nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDirMS, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTS, nullptr},
                };
                vkUpdateDescriptorSets(vk.device, 13, w2, 0, nullptr);
            }

            // Warmup 20 frames for locked P0 clocks
            for (int wm = 0; wm < 20; ++wm) {
                auto fu = make_frame_u(0);
                vk.upload_buf(bufFrameU, &fu, sizeof(fu));
                VkCommandBuffer cmd = vk.begin_cmd();
                record_vis_and_classify(cmd, fu);
                if (!useMsaa4) VkContext::compute_barrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDir);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDir, 0, 1, &dsDir, 0, nullptr);
                vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
                if (useMsaa4) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDirMS);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDirMS, 0, 1, &dsDirMS, 0, nullptr);
                    vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
                }
                vk.end_submit_wait(cmd);
            }

            std::vector<double> visMs, shadeMs, totMs;
            double psnrs[3] = {0, 0, 0};
            double mae_sum = 0.0;

            for (int fi = 0; fi < num_frames; ++fi) {
                auto fu = make_frame_u(fi);
                vk.upload_buf(bufFrameU, &fu, sizeof(fu));
                VkCommandBuffer cmd = vk.begin_cmd();
                vkCmdResetQueryPool(cmd, vk.queryPool, 0, 4);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);
                record_vis_and_classify(cmd, fu);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);
                if (!useMsaa4) VkContext::compute_barrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDir);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDir, 0, 1, &dsDir, 0, nullptr);
                vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
                if (useMsaa4) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDirMS);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDirMS, 0, 1, &dsDirMS, 0, nullptr);
                    vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
                }
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 2);
                vk.end_submit_wait(cmd);

                uint64_t ts[3]{};
                vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 3, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                double vms = double(ts[1] - ts[0]) * tsPeriodMs;
                double sms = double(ts[2] - ts[1]) * tsPeriodMs;
                visMs.push_back(vms);
                shadeMs.push_back(sms);
                totMs.push_back(vms + sms);

                for (int si = 0; si < 3; ++si) {
                    if (fi == snapIdx[si]) {
                        std::vector<uint8_t> rgba(SW * SH * 4);
                        vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
                        if (!refFrames[si].empty()) {
                            double mae = 0;
                            std::string dp = (save_previews && si == 1) ? ("results/diff_" + scene_name + "_" + msTag + tag + ".ppm") : "";
                            psnrs[si] = compute_frame_psnr_and_diff(refFrames[si], rgba, SW, SH, dp, mae);
                            mae_sum += mae;
                        }
                        if (save_previews && si == 1)
                            save_rgba_as_ppm("results/render_" + scene_name + "_" + msTag + tag + ".ppm", SW, SH, rgba);
                    }
                }
            }

            auto med = [](std::vector<double> v) {
                if (v.size() > 1) v.erase(v.begin());
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };

            SceneSummaryRow row;
            row.scene = scene_name;
            row.device = devName;
            row.mode = modeName;
            row.vram_tex_mb = double(texBytes) / 1e6;
            row.vram_lru_mb = 0.0;
            row.vram_total_mb = row.vram_tex_mb;
            row.eff_bpp = double(texBytes * 8ull) / double(total_mip0_px);
            row.cold_frame_ms = totMs[0];
            row.steady_vis_ms = med(visMs);
            row.steady_shade_ms = med(shadeMs);
            row.steady_total_ms = med(totMs);
            row.render_psnr_f0 = psnrs[0];
            row.render_psnr_f30 = psnrs[1];
            row.render_psnr_f59 = psnrs[2];
            row.render_mae_avg = mae_sum / 3.0;
            summaries.push_back(row);

            std::printf("  [%s] VRAM: %.1f MB (%.2f bpp) | Frame0: %.2f ms | Steady: %.2f ms (Vis %.2f + Shade %.2f) | Render PSNR: f0=%.2f f30=%.2f f59=%.2f dB (MAE=%.2f)\n",
                        modeName.c_str(), row.vram_total_mb, row.eff_bpp, row.cold_frame_ms,
                        row.steady_total_ms, row.steady_vis_ms, row.steady_shade_ms,
                        psnrs[0], psnrs[1], psnrs[2], row.render_mae_avg);

            vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDir);
            if (useMsaa4) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDirMS);
            vk.destroy_buf(bufDirMats);
            for (uint32_t i = 0; i < numMats; ++i) {
                vk.destroy_img(imP0[i]); vk.destroy_img(imP1[i]);
            }
        };

        if (flags.direct_adaptive)
            run_direct_bc7_mode(0, "JTC-Direct-BC7(Adaptive)", "direct_adaptive");
        if (flags.direct_quarter)
            run_direct_bc7_mode(4, "JTC-Direct-BC7(1x+1/4x)", "direct_quarter");
        run_direct_bc7_mode(2, "JTC-Direct-BC7(1x+1/2x)", "direct_half");
        run_direct_bc7_mode(1, "JTC-Direct-BC7(1x+1x)",   "direct_full");
        if (flags.gpu_direct_enc) gpuDirEnc.destroy();

        vkDestroyPipeline(vk.device, pipeDir, nullptr);
        vkDestroyPipelineLayout(vk.device, plDir, nullptr);
        vkDestroyDescriptorSetLayout(vk.device, dslDir, nullptr);
        if (useMsaa4) {
            vkDestroyPipeline(vk.device, pipeDirMS, nullptr);
            vkDestroyPipelineLayout(vk.device, plDirMS, nullptr);
            vkDestroyDescriptorSetLayout(vk.device, dslDirMS, nullptr);
        }
    }

    // =======================================================================
    // MODE 2c: NNTC (richgel999/nntc, c0=2 BC5 + c1=4 1/4x RGBA8, fast vec4)
    // =======================================================================
    if (flags.run_nntc) {
        VkDescriptorSetLayout dslNntc = VK_NULL_HANDLE, dslNntcMS = VK_NULL_HANDLE;
        VkPipelineLayout plNntc = VK_NULL_HANDLE, plNntcMS = VK_NULL_HANDLE;
        VkPipeline pipeNntc = VK_NULL_HANDLE, pipeNntcMS = VK_NULL_HANDLE;
        make_comp(build_shader_shade_nntc(1), "shade_nntc.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslNntc, plNntc, pipeNntc);
        if (useMsaa4) {
            make_comp(build_shader_shade_nntc(2), "shade_nntc_ms4.comp", {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            }, 0, dslNntcMS, plNntcMS, pipeNntcMS);
        }

        std::cout << "\n  Encoding/loading NNTC" << (flags.nntc_default ? "-Default" : "")
                  << " (c0=2,c1=4) for " << numMats << " materials...\n" << std::flush;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<const PBRTexture*> pbrPtrs(numMats);
        for (uint32_t i = 0; i < numMats; ++i) pbrPtrs[i] = &scene.materials[i].pbr;
        auto nntcMats = encode_scene_nntc(scene_name, pbrPtrs, visibleMats, flags.nntc_default);

        std::vector<VkSceneCtx::Img> imL0(numMats), imL1(numMats);
        std::vector<NntcMatGPU> matBufData(numMats);
        uint64_t texBytes = alpha_mask_bytes;
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            matBufData[mi] = nntcMats[mi].gpu;
            texBytes += nntcMats[mi].total_bytes;
            imL0[mi] = vk.create_img(nntcMats[mi].w0, nntcMats[mi].h0, nntcMats[mi].fmt0,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(nntcMats[mi].mips0.size()));
            imL1[mi] = vk.create_img(nntcMats[mi].w1, nntcMats[mi].h1, nntcMats[mi].fmt1,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(nntcMats[mi].mips1.size()));
            vk.upload_img_mips(imL0[mi], nntcMats[mi].mips0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_mips(imL1[mi], nntcMats[mi].mips1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            nntcMats[mi].mips0.clear(); nntcMats[mi].mips1.clear();
        }
        auto bufNntcMats = vk.create_buf(sizeof(NntcMatGPU) * numMats,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buf(bufNntcMats, matBufData.data(), sizeof(NntcMatGPU) * numMats);
        auto t1 = std::chrono::steady_clock::now();
        std::cout << "    Prepared & uploaded " << std::fixed << std::setprecision(1) << (texBytes / 1e6)
                  << " MB in " << std::chrono::duration<double>(t1 - t0).count() << " s\n" << std::flush;

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = vk.descPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dslNntc;
        VkDescriptorSet dsNntc;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &dsai, &dsNntc));

        VkDescriptorImageInfo iVis{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bI{bufInds.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bU{bufFrameU.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bNM{bufNntcMats.buf, 0, VK_WHOLE_SIZE};
        std::vector<VkDescriptorImageInfo> i0(numMats), i1(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            i0[i] = {sampAniso16,      imL0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            i1[i] = {sampAniso16Bias2, imL1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkWriteDescriptorSet w[10] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iVis, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bNM, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i0.data(), nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntc, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i1.data(), nullptr, nullptr},
        };
        vkUpdateDescriptorSets(vk.device, 10, w, 0, nullptr);

        VkDescriptorSet dsNntcMS = VK_NULL_HANDLE;
        if (useMsaa4) {
            VkDescriptorSetAllocateInfo ai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai2.descriptorPool = vk.descPool; ai2.descriptorSetCount = 1; ai2.pSetLayouts = &dslNntcMS;
            VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai2, &dsNntcMS));
            VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE}, bTS{bufTriSurf.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w2[13] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bNM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i0.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i1.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsNntcMS, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTS, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 13, w2, 0, nullptr);
        }

        for (int wm = 0; wm < 20; ++wm) {
            auto fu = make_frame_u(0);
            vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            record_vis_and_classify(cmd, fu);
            if (!useMsaa4) VkContext::compute_barrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeNntc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plNntc, 0, 1, &dsNntc, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeNntcMS);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plNntcMS, 0, 1, &dsNntcMS, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
            vk.end_submit_wait(cmd);
        }

        std::vector<double> visMs, shadeMs, totMs;
        double psnrs[3] = {0, 0, 0};
        double mae_sum = 0.0;
        for (int fi = 0; fi < num_frames; ++fi) {
            auto fu = make_frame_u(fi);
            vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            vkCmdResetQueryPool(cmd, vk.queryPool, 0, 4);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);
            record_vis_and_classify(cmd, fu);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);
            if (!useMsaa4) VkContext::compute_barrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeNntc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plNntc, 0, 1, &dsNntc, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeNntcMS);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plNntcMS, 0, 1, &dsNntcMS, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 2);
            vk.end_submit_wait(cmd);

            uint64_t ts[3]{};
            vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 3, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            double vms = double(ts[1] - ts[0]) * tsPeriodMs;
            double sms = double(ts[2] - ts[1]) * tsPeriodMs;
            visMs.push_back(vms); shadeMs.push_back(sms); totMs.push_back(vms + sms);

            for (int si = 0; si < 3; ++si) {
                if (fi == snapIdx[si]) {
                    std::vector<uint8_t> rgba(SW * SH * 4);
                    vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
                    if (!refFrames[si].empty()) {
                        double mae = 0;
                        std::string ntag = flags.nntc_default ? "nntc_default" : "nntc";
                        std::string dp = (save_previews && si == 1) ? ("results/diff_" + scene_name + "_" + msTag + ntag + ".ppm") : "";
                        psnrs[si] = compute_frame_psnr_and_diff(refFrames[si], rgba, SW, SH, dp, mae);
                        mae_sum += mae;
                    }
                    if (save_previews && si == 1)
                        save_rgba_as_ppm("results/render_" + scene_name + "_" + msTag + (flags.nntc_default ? "nntc_default" : "nntc") + ".ppm", SW, SH, rgba);
                }
            }
        }

        auto med = [](std::vector<double> v) {
            if (v.size() > 1) v.erase(v.begin());
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };

        SceneSummaryRow row;
        row.scene = scene_name;
        row.device = devName;
        row.mode = flags.nntc_default ? "NNTC-Default(c0=2 c1=4)" : "NNTC(c0=2 c1=4)";
        row.vram_tex_mb = double(texBytes) / 1e6;
        row.vram_lru_mb = 0.0;
        row.vram_total_mb = row.vram_tex_mb;
        row.eff_bpp = double(texBytes * 8ull) / double(total_mip0_px);
        row.cold_frame_ms = totMs[0];
        row.steady_vis_ms = med(visMs);
        row.steady_shade_ms = med(shadeMs);
        row.steady_total_ms = med(totMs);
        row.render_psnr_f0 = psnrs[0];
        row.render_psnr_f30 = psnrs[1];
        row.render_psnr_f59 = psnrs[2];
        row.render_mae_avg = mae_sum / 3.0;
        summaries.push_back(row);

        std::printf("  [%s] VRAM: %.1f MB (%.2f bpp) | Frame0: %.2f ms | Steady: %.2f ms (Vis %.2f + Shade %.2f) | Render PSNR: f0=%.2f f30=%.2f f59=%.2f dB (MAE=%.2f)\n",
                    row.mode.c_str(), row.vram_total_mb, row.eff_bpp, row.cold_frame_ms,
                    row.steady_total_ms, row.steady_vis_ms, row.steady_shade_ms,
                    psnrs[0], psnrs[1], psnrs[2], row.render_mae_avg);

        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsNntc);
        if (useMsaa4) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsNntcMS);
        vk.destroy_buf(bufNntcMats);
        for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(imL0[i]); vk.destroy_img(imL1[i]); }
        vkDestroyPipeline(vk.device, pipeNntc, nullptr);
        vkDestroyPipelineLayout(vk.device, plNntc, nullptr);
        vkDestroyDescriptorSetLayout(vk.device, dslNntc, nullptr);
        if (useMsaa4) {
            vkDestroyPipeline(vk.device, pipeNntcMS, nullptr);
            vkDestroyPipelineLayout(vk.device, plNntcMS, nullptr);
            vkDestroyDescriptorSetLayout(vk.device, dslNntcMS, nullptr);
        }
    }

    // =======================================================================
    // MODE 3: 8-Channel JTC + Persistent GPU LRU Cache (Visibility Buffer)
    // =======================================================================
    if (flags.run_jtc) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<JTC8MaterialEncoded> jtcMats;
        if (stream_jtc_encode) {
            jtcMats = std::move(streamedJtcMats);
        } else {
            std::cout << "\n  Encoding " << numMats << " materials to 8-channel JTC (q="
                      << std::fixed << std::setprecision(3) << jtc_q_base << ")...\n";
            jtcMats.resize(numMats);
            std::atomic<uint32_t> nextM{0};
            int nThreads = std::max(1, int(std::thread::hardware_concurrency()));
            std::vector<std::thread> workers;
            for (int t = 0; t < nThreads; ++t) {
                workers.emplace_back([&]() {
                    while (true) {
                        uint32_t mi = nextM.fetch_add(1);
                        if (mi >= numMats) break;
                        jtcMats[mi] = encode_material_jtc8(scene.materials[mi].pbr,
                                                           scene.materials[mi].is_alpha_masked,
                                                           jtc_q_base, 0.14f);
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
        JTC8SceneBundle bundle = build_jtc8_scene_bundle(jtcMats, alpha_mask_bytes);
        double encSec = stream_jtc_encode ? streamedEncodeSec
                                          : std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "    Encoded in " << std::fixed << std::setprecision(1) << encSec << " s | "
                  << "Payload: " << (bundle.total_payload_bytes / 1e6) << " MB, Dir: " << (bundle.total_dir_bytes / 1e6)
                  << " MB, BaseMip3: " << (bundle.total_base_bytes / 1e6) << " MB | "
                  << "Avg: " << std::fixed << std::setprecision(2) << bundle.avg_bpp_compressed_only() << " bpp | "
                  << "Virtual tiles: " << bundle.total_vtiles << "\n";

        // Upload compressed JTC-8ch bundle to GPU
        auto bufMeta = vk.create_buf(bundle.metas.size() * sizeof(JTC8MatMetaGPU),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufVTileInfo = vk.create_buf(bundle.vtile_info.size() * sizeof(JTC8SceneBundle::VTileInfoGPU),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufDir = vk.create_buf(bundle.global_dir.size() * 4,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufPay = vk.create_buf(bundle.global_payload.size() * 4,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buf(bufMeta, bundle.metas.data(), bufMeta.size);
        vk.upload_buf(bufVTileInfo, bundle.vtile_info.data(), bufVTileInfo.size);
        vk.upload_buf(bufDir, bundle.global_dir.data(), bufDir.size);
        vk.upload_buf(bufPay, bundle.global_payload.data(), bufPay.size);

        // Upload mip>=3 base textures (2 x RGBA8_UNORM per material, full tail down to 1x1!)
        std::vector<VkSceneCtx::Img> base0(numMats), base1(numMats);
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            const auto& jm = jtcMats[mi];
            auto build_u8_mips = [](const std::vector<uint8_t>& m0, int w, int h) {
                std::vector<std::vector<uint8_t>> chain;
                chain.push_back(m0);
                int cw = w, ch = h;
                while (cw > 1 || ch > 1) {
                    int nw = std::max(1, cw / 2), nh = std::max(1, ch / 2);
                    std::vector<uint8_t> nxt(size_t(nw) * nh * 4);
                    resample_rgba8(chain.back().data(), cw, ch, nxt.data(), nw, nh);
                    chain.push_back(std::move(nxt));
                    cw = nw; ch = nh;
                }
                return chain;
            };
            auto c0 = build_u8_mips(jm.base_rgba0, jm.base_w, jm.base_h);
            auto c1 = build_u8_mips(jm.base_rgba1, jm.base_w, jm.base_h);
            base0[mi] = vk.create_img(jm.base_w, jm.base_h, VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(c0.size()));
            base1[mi] = vk.create_img(jm.base_w, jm.base_h, VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(c1.size()));
            vk.upload_img_mips(base0[mi], c0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_mips(base1[mi], c1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        // Persistent 104.9 MB GPU LRU Latent Atlas (2 x 5120x2560 RGBA8_UNORM = 8,192 slots of 40x40 tiles!)
        auto imgLru0 = vk.create_img(LRU_ATLAS_W, LRU_ATLAS_H, VK_FORMAT_R8G8B8A8_UNORM,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        auto imgLru1 = vk.create_img(LRU_ATLAS_W, LRU_ATLAS_H, VK_FORMAT_R8G8B8A8_UNORM,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgLru0.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            VkContext::img_barrier(cmd, imgLru1.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        // GPU LRU control buffers
        uint32_t vtN = std::max(1u, bundle.total_vtiles);
        auto bufPageTbl = vk.create_buf(vtN * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufLastUsed = vk.create_buf(vtN * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufQueued = vk.create_buf(vtN * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufMissCnt = vk.create_buf(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufMissQ = vk.create_buf(3 * MAX_MISS_PER_MIP * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufSlotOwn = vk.create_buf(LRU_NUM_SLOTS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufLruState = vk.create_buf(sizeof(LruStateReadback), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufJobs = vk.create_buf(3 * MAX_MISS_PER_MIP * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufIndirect = vk.create_buf(3 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        // Initialize LRU cache to completely empty!
        {
            std::vector<uint32_t> invVT(vtN, INVALID_SLOT), zeroVT(vtN, 0u);
            std::vector<uint32_t> invSlots(LRU_NUM_SLOTS, INVALID_SLOT);
            uint32_t zero4[4] = {};
            LruStateReadback zState{};
            vk.upload_buf(bufPageTbl, invVT.data(), bufPageTbl.size);
            vk.upload_buf(bufLastUsed, zeroVT.data(), bufLastUsed.size);
            vk.upload_buf(bufQueued, zeroVT.data(), bufQueued.size);
            vk.upload_buf(bufMissCnt, zero4, 16);
            vk.upload_buf(bufSlotOwn, invSlots.data(), bufSlotOwn.size);
            vk.upload_buf(bufLruState, &zState, sizeof(zState));
        }

        // Build the JTC+LRU compute pipelines (1x + optional 4x MSAA indirect edge passes!)
        VkDescriptorSetLayout dslDisc, dslAlloc, dslDec, dslShade;
        VkPipelineLayout plDisc, plAlloc, plDec, plShade;
        VkPipeline pipeDisc, pipeAlloc, pipeDec, pipeShade;
        VkDescriptorSetLayout dslDiscE = VK_NULL_HANDLE, dslShadeE = VK_NULL_HANDLE;
        VkPipelineLayout plDiscE = VK_NULL_HANDLE, plShadeE = VK_NULL_HANDLE;
        VkPipeline pipeDiscE = VK_NULL_HANDLE, pipeShadeE = VK_NULL_HANDLE;

        make_comp(build_shader_lru_discover(1), "lru_discover.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslDisc, plDisc, pipeDisc);
        if (useMsaa4) {
            make_comp(build_shader_lru_discover(2), "lru_discover_ms4.comp", {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            }, 0, dslDiscE, plDiscE, pipeDiscE);
        }

        make_comp(SHADER_LRU_ALLOC, "lru_alloc.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16, dslAlloc, plAlloc, pipeAlloc);

        make_comp(build_shader_jtc8_decode_tile(), "jtc8_decode_tile.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8, dslDec, plDec, pipeDec);

        make_comp(build_shader_shade_jtc8_lru(1), "shade_jtc8_lru.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslShade, plShade, pipeShade);
        if (useMsaa4) {
            make_comp(build_shader_shade_jtc8_lru(2), "shade_jtc8_lru_ms4.comp", {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            }, 0, dslShadeE, plShadeE, pipeShadeE);
        }

        auto alloc_ds = [&](VkDescriptorSetLayout dsl) {
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
            VkDescriptorSet ds; VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &ds));
            return ds;
        };
        VkDescriptorSet dsDisc = alloc_ds(dslDisc);
        VkDescriptorSet dsAlloc = alloc_ds(dslAlloc);
        VkDescriptorSet dsDec = alloc_ds(dslDec);
        VkDescriptorSet dsShade = alloc_ds(dslShade);
        VkDescriptorSet dsDiscE = useMsaa4 ? alloc_ds(dslDiscE) : VK_NULL_HANDLE;
        VkDescriptorSet dsShadeE = useMsaa4 ? alloc_ds(dslShadeE) : VK_NULL_HANDLE;

        // Bind descriptors
        VkDescriptorImageInfo iVis{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iLru0Img{VK_NULL_HANDLE, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru1Img{VK_NULL_HANDLE, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru0Lin{sampLinear, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru1Lin{sampLinear, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru0Aniso{sampAniso8Clamp, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru1Aniso{sampAniso8Clamp, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};

        VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bI{bufInds.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bMeta{bufMeta.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bVti{bufVTileInfo.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bDir{bufDir.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bPay{bufPay.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bU{bufFrameU.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bPT{bufPageTbl.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bLU{bufLastUsed.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bQ{bufQueued.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bMC{bufMissCnt.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bMQ{bufMissQ.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bSO{bufSlotOwn.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bLS{bufLruState.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bDJ{bufJobs.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bInd{bufIndirect.buf, 0, VK_WHOLE_SIZE};

        std::vector<VkDescriptorImageInfo> iB0Lin(numMats), iB1Lin(numMats), iB0An(numMats), iB1An(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            iB0Lin[i] = {sampLinear, base0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB1Lin[i] = {sampLinear, base1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB0An[i] = {sampAniso16, base0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB1An[i] = {sampAniso16, base1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }

        {
            VkWriteDescriptorSet w[11] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iVis, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMC, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMQ, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 11, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[9] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMC, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bSO, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLS, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bDJ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bInd, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 9, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[12] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bVti, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bDir, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPay, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bDJ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iLru0Img, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iLru1Img, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru0Lin, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru1Lin, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 10, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB0Lin.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 11, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB1Lin.data(), nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 12, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[13] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iVis, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru0Aniso, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru1Aniso, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 11, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB0An.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 12, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB1An.data(), nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 13, w, 0, nullptr);
        }
        if (useMsaa4) {
            VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo bEM{bufEdgeMeta.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bTS{bufTriSurf.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet wd[14] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMC, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTS, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 14, wd, 0, nullptr);
            VkWriteDescriptorSet ws[16] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru0Aniso, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru1Aniso, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 11, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB0An.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 12, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB1An.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 15, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTS, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 16, ws, 0, nullptr);
        }

        // Wake GPU out of idle P8 clock state before timing cold Frame 0!
        {
            FrameUniformsGPU fu0 = make_frame_u(0);
            vk.upload_buf(bufFrameU, &fu0, sizeof(fu0));
            for (int w = 0; w < 40; ++w) {
                VkCommandBuffer cmd = vk.begin_cmd();
                record_vis_and_classify(cmd, fu0);
                record_shadow(cmd);
                vk.end_submit_wait(cmd);
            }
        }

        // Run the 60-frame flythrough with LIVE persistent GPU LRU cache!
        std::ofstream fly_csv("results/flythrough_" + scene_name + "_" + msTag + "jtc8.csv");
        fly_csv << "frame,vis_ms,discover_ms,alloc_ms,decode_ms,shade_ms,total_ms,miss_m2,miss_m1,miss_m0,evictions,resident\n";

        std::vector<FrameMetrics> fms(num_frames);
        double psnrs[3] = {};
        double mae_sum = 0.0;

        for (int fi = 0; fi < num_frames; ++fi) {
            auto fu = make_frame_u(fi);
            vk.upload_buf(bufFrameU, &fu, sizeof(fu));

            VkCommandBuffer cmd = vk.begin_cmd();
            vkCmdResetQueryPool(cmd, vk.queryPool, 0, 8);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);

            // 1. Visibility Buffer rasterization (+ MSAA4 classify if enabled)
            record_vis_and_classify(cmd, fu);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);

            // 2. Pass 0: Tile Discovery & LRU Timestamp Touch
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDisc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDisc, 0, 1, &dsDisc, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDiscE);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDiscE, 0, 1, &dsDiscE, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 2);
            VkContext::compute_barrier(cmd);

            // 3. Pass 0b: GPU Persistent LRU Eviction & Slot Allocation
            struct { uint32_t fi, maxM, nSlots, pad; } allocPc{fu.frameIdx, MAX_MISS_PER_MIP, LRU_NUM_SLOTS, 0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeAlloc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plAlloc, 0, 1, &dsAlloc, 0, nullptr);
            vkCmdPushConstants(cmd, plAlloc, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(allocPc), &allocPc);
            vkCmdDispatch(cmd, 1, 1, 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 3);

            // Barrier so indirect buffer & page table are visible to Pass 1
            VkMemoryBarrier indBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            indBar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            indBar.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &indBar, 0, nullptr, 0, nullptr);

            // 4. Pass 1: Indirect 8-channel JTC Tile Decode (mip 2 -> mip 1 -> mip 0 closed-loop!)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDec);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDec, 0, 1, &dsDec, 0, nullptr);
            for (int m = 2; m >= 0; --m) {
                struct { uint32_t mip, maxM; } decPc{uint32_t(m), MAX_MISS_PER_MIP};
                vkCmdPushConstants(cmd, plDec, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(decPc), &decPc);
                vkCmdDispatchIndirect(cmd, bufIndirect.buf, VkDeviceSize(m) * 16u);
                VkContext::compute_barrier(cmd);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 4);

            // 5. Pass 2: Deferred Material Shade via Hardware 8x Aniso TMU on 8-ch Latent LRU Atlas
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeShade);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plShade, 0, 1, &dsShade, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeShadeE);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plShadeE, 0, 1, &dsShadeE, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 5);
            vk.end_submit_wait(cmd);

            uint64_t ts[6]{};
            vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 6, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            LruStateReadback st{};
            vk.download_buf(bufLruState, &st, sizeof(st));

            FrameMetrics fm;
            fm.vis_ms      = double(ts[1] - ts[0]) * tsPeriodMs;
            fm.discover_ms = double(ts[2] - ts[1]) * tsPeriodMs;
            fm.lru_alloc_ms= double(ts[3] - ts[2]) * tsPeriodMs;
            fm.decode_ms   = double(ts[4] - ts[3]) * tsPeriodMs;
            fm.shade_ms    = double(ts[5] - ts[4]) * tsPeriodMs;
            fm.total_ms    = double(ts[5] - ts[0]) * tsPeriodMs;
            fm.misses_m2   = st.frameMissesM2;
            fm.misses_m1   = st.frameMissesM1;
            fm.misses_m0   = st.frameMissesM0;
            fm.evictions   = st.frameEvictions;
            fm.resident    = st.residentCount;
            fms[fi] = fm;

            fly_csv << fi << "," << fm.vis_ms << "," << fm.discover_ms << "," << fm.lru_alloc_ms << ","
                    << fm.decode_ms << "," << fm.shade_ms << "," << fm.total_ms << ","
                    << fm.misses_m2 << "," << fm.misses_m1 << "," << fm.misses_m0 << ","
                    << fm.evictions << "," << fm.resident << "\n";

            for (int si = 0; si < 3; ++si) {
                if (fi == snapIdx[si]) {
                    std::vector<uint8_t> rgba(SW * SH * 4);
                    vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
                    if (!refFrames[si].empty()) {
                        double mae = 0;
                        std::string dp = (save_previews && si == 1) ? ("results/diff_" + scene_name + "_" + msTag + "jtc8.ppm") : "";
                        psnrs[si] = compute_frame_psnr_and_diff(refFrames[si], rgba, SW, SH, dp, mae);
                        mae_sum += mae;
                    } else {
                        psnrs[si] = 0.0;
                    }
                    if (save_previews && si == 1)
                        save_rgba_as_ppm("results/render_" + scene_name + "_" + msTag + "jtc8.ppm", SW, SH, rgba);
                }
            }
        }
        fly_csv.close();

        // Compute steady-state medians (frames 1..N-1)
        auto med_field = [&](auto fn) {
            std::vector<double> v;
            for (int i = 1; i < num_frames; ++i) v.push_back(fn(fms[i]));
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        double steady_misses = 0;
        uint32_t max_res = 0;
        for (int i = 1; i < num_frames; ++i) {
            steady_misses += double(fms[i].misses_m2 + fms[i].misses_m1 + fms[i].misses_m0);
            max_res = std::max(max_res, fms[i].resident);
        }
        steady_misses /= double(std::max(1, num_frames - 1));

        uint64_t compBytes = bundle.total_payload_bytes + bundle.total_dir_bytes + bundle.total_base_bytes
                           + bundle.total_meta_bytes + bundle.total_alpha_mask_bytes;
        double lruMb = double(size_t(LRU_ATLAS_W) * LRU_ATLAS_H * 4 * 2) / 1e6; // 104.86 MB (2 x 5120x2560 x 4B)

        SceneSummaryRow row;
        row.scene = scene_name;
        row.device = devName;
        row.mode = "JTC-8ch+LRU";
        row.vram_tex_mb = double(compBytes) / 1e6;
        row.vram_lru_mb = lruMb;
        row.vram_total_mb = row.vram_tex_mb + row.vram_lru_mb;
        row.eff_bpp = bundle.avg_bpp_compressed_only();
        row.cold_frame_ms = fms[0].total_ms;
        row.steady_vis_ms = med_field([](const FrameMetrics& m) { return m.vis_ms; });
        row.steady_discover_ms = med_field([](const FrameMetrics& m) { return m.discover_ms + m.lru_alloc_ms; });
        row.steady_decode_ms = med_field([](const FrameMetrics& m) { return m.decode_ms; });
        row.steady_shade_ms = med_field([](const FrameMetrics& m) { return m.shade_ms; });
        row.steady_total_ms = med_field([](const FrameMetrics& m) { return m.total_ms; });
        row.avg_misses_per_frame = steady_misses;
        row.max_resident_tiles = double(max_res);
        row.render_psnr_f0 = psnrs[0];
        row.render_psnr_f30 = psnrs[1];
        row.render_psnr_f59 = psnrs[2];
        row.render_mae_avg = mae_sum / 3.0;
        summaries.push_back(row);

        std::printf("  [JTC-8ch+LRU] VRAM: %.1f MB compressed (%.2f bpp) + %.1f MB LRU = %.1f MB total\n",
                    row.vram_tex_mb, row.eff_bpp, row.vram_lru_mb, row.vram_total_mb);
        std::printf("                Cold Frame 0: %.2f ms (misses: %u m2, %u m1, %u m0 | decode %.2f ms)\n",
                    fms[0].total_ms, fms[0].misses_m2, fms[0].misses_m1, fms[0].misses_m0, fms[0].decode_ms);
        std::printf("                Steady (f1..59): %.2f ms (Vis %.2f + Disc %.2f + Dec %.2f + Shade %.2f) | Avg misses/f: %.1f | Resident: %u/%d\n",
                    row.steady_total_ms, row.steady_vis_ms, row.steady_discover_ms, row.steady_decode_ms,
                    row.steady_shade_ms, steady_misses, max_res, LRU_NUM_SLOTS);
        std::printf("                1080p Render PSNR vs Uncompressed: f0=%.2f dB, f30=%.2f dB, f59=%.2f dB (MAE=%.2f/255)\n",
                    psnrs[0], psnrs[1], psnrs[2], row.render_mae_avg);

        // Cleanup JTC resources
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDisc);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsAlloc);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDec);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsShade);
        if (useMsaa4) {
            vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDiscE);
            vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsShadeE);
            vkDestroyPipeline(vk.device, pipeDiscE, nullptr); vkDestroyPipelineLayout(vk.device, plDiscE, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslDiscE, nullptr);
            vkDestroyPipeline(vk.device, pipeShadeE, nullptr); vkDestroyPipelineLayout(vk.device, plShadeE, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslShadeE, nullptr);
        }
        vkDestroyPipeline(vk.device, pipeDisc, nullptr); vkDestroyPipelineLayout(vk.device, plDisc, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslDisc, nullptr);
        vkDestroyPipeline(vk.device, pipeAlloc, nullptr); vkDestroyPipelineLayout(vk.device, plAlloc, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslAlloc, nullptr);
        vkDestroyPipeline(vk.device, pipeDec, nullptr); vkDestroyPipelineLayout(vk.device, plDec, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslDec, nullptr);
        vkDestroyPipeline(vk.device, pipeShade, nullptr); vkDestroyPipelineLayout(vk.device, plShade, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslShade, nullptr);
        vk.destroy_buf(bufMeta); vk.destroy_buf(bufVTileInfo); vk.destroy_buf(bufDir); vk.destroy_buf(bufPay);
        vk.destroy_buf(bufPageTbl); vk.destroy_buf(bufLastUsed); vk.destroy_buf(bufQueued); vk.destroy_buf(bufMissCnt);
        vk.destroy_buf(bufMissQ); vk.destroy_buf(bufSlotOwn); vk.destroy_buf(bufLruState); vk.destroy_buf(bufJobs); vk.destroy_buf(bufIndirect);
        vk.destroy_img(imgLru0); vk.destroy_img(imgLru1);
        for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(base0[i]); vk.destroy_img(base1[i]); }
    }

    // Cleanup shared scene resources
    vkDestroyPipeline(vk.device, pipeHw, nullptr); vkDestroyPipelineLayout(vk.device, plHw, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslHw, nullptr);
    if (useMsaa4) {
        vkDestroyPipeline(vk.device, pipeHwMS, nullptr); vkDestroyPipelineLayout(vk.device, plHwMS, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslHwMS, nullptr);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsCls);
        vkDestroyPipeline(vk.device, pipeCls, nullptr); vkDestroyPipelineLayout(vk.device, plCls, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslCls, nullptr);
        vk.destroy_img(imgVisMS); vk.destroy_img(imgDepthMS);
        vk.destroy_buf(bufEdgeMeta); vk.destroy_buf(bufEdgePx); vk.destroy_buf(bufTriSurf);
    }
    vkDestroyPipeline(vk.device, pipeShadow, nullptr); vkDestroyPipelineLayout(vk.device, plShadow, nullptr);
    vkDestroyPipeline(vk.device, pipeVis, nullptr); vkDestroyPipelineLayout(vk.device, plVis, nullptr);
    vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsAlpha);
    vkDestroyDescriptorSetLayout(vk.device, dslAlpha, nullptr);
    vkDestroyFramebuffer(vk.device, fbShadow, nullptr); vkDestroyRenderPass(vk.device, rpShadow, nullptr);
    vkDestroyFramebuffer(vk.device, fbVis, nullptr); vkDestroyRenderPass(vk.device, rpVis, nullptr);
    vkDestroySampler(vk.device, sampLinear, nullptr); vkDestroySampler(vk.device, sampAniso16, nullptr);
    vkDestroySampler(vk.device, sampAniso16Bias2, nullptr);
    vkDestroySampler(vk.device, sampAniso8Clamp, nullptr); vkDestroySampler(vk.device, sampShadow, nullptr);
    vk.destroy_img(imgShadow); vk.destroy_img(imgVis); vk.destroy_img(imgDepth); vk.destroy_img(imgOut);
    for (uint32_t i = 0; i < numMats; ++i) vk.destroy_img(alphaImgs[i]);
    vk.destroy_buf(bufVerts); vk.destroy_buf(bufInds); vk.destroy_buf(bufTriMat); vk.destroy_buf(bufFrameU);

    return summaries;
}

// ---------------------------------------------------------------------------
// Precompute connected coplanar continuous-(pos, uv, normal) surface IDs per triangle.
// Works identically on indexed (Sponza) and unindexed (Bistro) glTF meshes:
//   - Only merges triangles sharing a smooth (pos, uv, normal) edge
//   - Same material ID + face normal within < 2.5 deg of component seed normal
//   - Preserves trim-sheet UV seams, hard creases, curved specular highlights, and
//     self-occluding mullions/railings/wires while eliminating flat-surface internal edges!
// ---------------------------------------------------------------------------
inline std::vector<uint32_t> build_coplanar_surface_ids(const LoadedScene& scene, float cosThresh = 0.999f) {
    const size_t nV = scene.vertices.size();
    const size_t nT = scene.indices.size() / 3;
    std::vector<uint32_t> triSurf(nT, 0u);
    if (nT == 0) return triSurf;

    struct VKey {
        int32_t px, py, pz, u, v;
        int16_t nx, ny, nz;
        uint32_t idx;
        bool same(const VKey& o) const {
            return px == o.px && py == o.py && pz == o.pz && u == o.u && v == o.v &&
                   nx == o.nx && ny == o.ny && nz == o.nz;
        }
        bool operator<(const VKey& o) const {
            if (px != o.px) return px < o.px;
            if (py != o.py) return py < o.py;
            if (pz != o.pz) return pz < o.pz;
            if (u  != o.u)  return u  < o.u;
            if (v  != o.v)  return v  < o.v;
            if (nx != o.nx) return nx < o.nx;
            if (ny != o.ny) return ny < o.ny;
            return nz < o.nz;
        }
    };
    std::vector<VKey> vkeys(nV);
    for (size_t i = 0; i < nV; ++i) {
        const auto& s = scene.vertices[i];
        vkeys[i] = {
            int32_t(std::llround(s.px * 2000.0)), int32_t(std::llround(s.py * 2000.0)), int32_t(std::llround(s.pz * 2000.0)),
            int32_t(std::llround(s.u  * 2000.0)), int32_t(std::llround(s.v  * 2000.0)),
            int16_t(std::llround(s.nx * 256.0)),  int16_t(std::llround(s.ny * 256.0)),  int16_t(std::llround(s.nz * 256.0)),
            uint32_t(i)
        };
    }
    std::sort(vkeys.begin(), vkeys.end());
    std::vector<uint32_t> svId(nV, 0u);
    uint32_t curSv = 0u;
    for (size_t i = 0; i < nV; ++i) {
        if (i > 0 && !vkeys[i].same(vkeys[i - 1])) curSv++;
        svId[vkeys[i].idx] = curSv;
    }
    vkeys.clear(); vkeys.shrink_to_fit();

    struct F3 { float x, y, z; };
    auto dot3 = [](const F3& a, const F3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    std::vector<F3> fn(nT);
    std::vector<uint8_t> flatShaded(nT, 0u);
    struct EdgeRec { uint64_t key; uint32_t tri; };
    std::vector<EdgeRec> edges;
    edges.reserve(nT * 3);
    for (size_t t = 0; t < nT; ++t) {
        uint32_t i0 = scene.indices[t * 3 + 0];
        uint32_t i1 = scene.indices[t * 3 + 1];
        uint32_t i2 = scene.indices[t * 3 + 2];
        const auto& a = scene.vertices[i0];
        const auto& b = scene.vertices[i1];
        const auto& c = scene.vertices[i2];
        float e1x = b.px - a.px, e1y = b.py - a.py, e1z = b.pz - a.pz;
        float e2x = c.px - a.px, e2y = c.py - a.py, e2z = c.pz - a.pz;
        float nx = e1y * e2z - e1z * e2y;
        float ny = e1z * e2x - e1x * e2z;
        float nz = e1x * e2y - e1y * e2x;
        float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        fn[t] = (len > 1e-8f) ? F3{nx / len, ny / len, nz / len} : F3{a.nx, a.ny, a.nz};

        // Only merge triangles whose interpolated vertex normals don't bend steeply
        // across the triangle (preserves sub-pixel beveled/curved specular highlights!).
        F3 n0{a.nx, a.ny, a.nz}, n1{b.nx, b.ny, b.nz}, n2{c.nx, c.ny, c.nz};
        if (dot3(n0, n1) > 0.995f && dot3(n1, n2) > 0.995f && dot3(n2, n0) > 0.995f) {
            flatShaded[t] = 1u;
            uint32_t s[3] = {svId[i0], svId[i1], svId[i2]};
            for (int e = 0; e < 3; ++e) {
                uint32_t u = s[e], v = s[(e + 1) % 3];
                if (u == v) continue;
                if (u > v) std::swap(u, v);
                edges.push_back({(uint64_t(u) << 32) | uint64_t(v), uint32_t(t)});
            }
        }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeRec& a, const EdgeRec& b) { return a.key < b.key; });

    std::vector<uint32_t> parent(nT);
    for (size_t i = 0; i < nT; ++i) parent[i] = uint32_t(i);
    auto findRoot = [&](uint32_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };

    for (size_t i = 0; i < edges.size(); ) {
        size_t j = i + 1;
        while (j < edges.size() && edges[j].key == edges[i].key) ++j;
        if (j - i >= 2) {
            uint32_t t0 = edges[i].tri;
            uint32_t m0 = scene.tri_mat_id[t0];
            for (size_t k = i + 1; k < j; ++k) {
                uint32_t tk = edges[k].tri;
                if (scene.tri_mat_id[tk] != m0) continue;
                if (dot3(fn[t0], fn[tk]) <= cosThresh) continue;
                uint32_t r0 = findRoot(t0), rk = findRoot(tk);
                if (r0 != rk && dot3(fn[r0], fn[rk]) > cosThresh) {
                    parent[rk] = r0;
                }
            }
        }
        i = j;
    }

    for (size_t t = 0; t < nT; ++t) triSurf[t] = findRoot(uint32_t(t)) + 1u;
    return triSurf;
}

// ---------------------------------------------------------------------------
// 4x MSAA Head-to-Head Comparison:
//   Uncompressed Half-Resolution (0.5x linear, fits in 4 GB VRAM)
//   vs.
//   GPU-Encoded Full-Resolution Compressed (JTC-8ch + Persistent LRU, 4x MSAA)
//   Scored objectively against Exact Chunked Full-4K Uncompressed 4x MSAA Ground Truth!
// ---------------------------------------------------------------------------
inline std::vector<SceneSummaryRow> run_compare_4k_msaa4(VkInstance inst, VkPhysicalDevice pd,
                                                         const std::string& scene_name,
                                                         const std::string& gltf_path,
                                                         float jtc_q_base,
                                                         int num_frames) {
    const int SW = 1920, SH = 1080;
    const int SHADOW_DIM = 2048;
    const uint32_t MAX_MISS_PER_MIP = 8192;

    // 1. Load geometry + material descriptors ONLY (~0.3 s, zero texture CPU RAM!) + GPU-encode Full-Res JTC-8ch!
    LoadedScene scene;
    std::vector<JTC8MaterialEncoded> jtcMats;
    double gpuEncWallSec = 0.0;
    double gpuEncComputeMs = 0.0;

    VkContext encVk;
    encVk.init(inst, pd);
    GpuDdsDecoder ddsDec;
    ddsDec.init(&encVk);
    GpuJtc8Encoder gpuEnc;
    gpuEnc.init(&encVk);

    {
        auto t0 = std::chrono::steady_clock::now();
        scene = load_gltf_scene(scene_name, gltf_path, 4096, ddsDec, nullptr, false, /*load_pixels=*/false);
        std::cout << "\n  [GPU Encoder] Encoding all " << scene.materials.size()
                  << " full-resolution (up to 4096x4096) materials on GPU (q="
                  << std::fixed << std::setprecision(3) << jtc_q_base << ")...\n";
        jtcMats.resize(scene.materials.size());
        for (size_t mi = 0; mi < scene.materials.size(); ++mi) {
            auto& lm = scene.materials[mi];
            GpuJtc8Encoder::MatSourceDesc d;
            d.alb_path = lm.dds_albedo_path;
            d.nrm_path = lm.dds_normal_path;
            d.orm_path = lm.dds_spec_path;
            d.is_spec_gloss = lm.is_spec_gloss;
            d.is_alpha_masked = lm.is_alpha_masked;
            for (int i = 0; i < 4; ++i) d.baseF[i] = lm.baseF[i];
            d.roughF = lm.roughF; d.metalF = lm.metalF; d.glossF = lm.glossF;

            int nw = 64, nh = 64;
            jtcMats[mi] = gpuEnc.encode_material_gpu(d, 4096, 1.0f, jtc_q_base, 0.14f,
                                                     lm.alpha_mask_r8, nw, nh);
            lm.native_w = nw; lm.native_h = nh;
            lm.pbr.width = jtcMats[mi].width;
            lm.pbr.height = jtcMats[mi].height;
            scene.native_mip0_pixels += uint64_t(nw) * uint64_t(nh);
            if ((mi + 1) % 25 == 0 || mi + 1 == scene.materials.size()) {
                std::cout << "    GPU-encoded " << (mi + 1) << "/" << scene.materials.size() << " materials...\r" << std::flush;
            }
        }
        gpuEncWallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        gpuEncComputeMs = gpuEnc.total_gpu_enc_ms;
        std::cout << "    GPU-encoded " << jtcMats.size() << " full-res materials in "
                  << std::fixed << std::setprecision(2) << gpuEncWallSec << " s wall ("
                  << gpuEncComputeMs << " ms pure GPU DCT/entropy compute)!   \n";
    }

    uint32_t numMats = uint32_t(scene.materials.size());
    uint64_t full_mip0_px = 0;
    for (const auto& m : scene.materials) full_mip0_px += uint64_t(m.pbr.width) * m.pbr.height;

    // 2. Main 4x MSAA Vulkan Scene Context
    VkSceneCtx vk;
    vk.init(inst, pd);
    std::string devName = vk.props.deviceName;
    double tsPeriodMs = double(vk.props.limits.timestampPeriod) * 1e-6;

    std::cout << "\n========================================================================\n";
    std::cout << "  4x MSAA Comparison: " << scene_name << " | GPU: " << devName << "\n";
    std::cout << "  Tris: " << (scene.indices.size() / 3) << " | Unique Mats: " << numMats
              << " | Full-Res Mip0 Mpx: " << std::fixed << std::setprecision(1) << (full_mip0_px / 1e6) << "\n";
    std::cout << "========================================================================\n";

    auto bufVerts = vk.create_buf(scene.vertices.size() * sizeof(SceneVertex),
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufInds = vk.create_buf(scene.indices.size() * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufTriMat = vk.create_buf(scene.tri_mat_id.size() * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto triSurfIds = build_coplanar_surface_ids(scene, 0.998f);
    auto bufTriSurf = vk.create_buf(triSurfIds.size() * sizeof(uint32_t),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufFrameU = vk.create_buf(sizeof(FrameUniformsGPU),
                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk.upload_buf(bufVerts, scene.vertices.data(), bufVerts.size);
    vk.upload_buf(bufInds, scene.indices.data(), bufInds.size);
    vk.upload_buf(bufTriMat, scene.tri_mat_id.data(), bufTriMat.size);
    vk.upload_buf(bufTriSurf, triSurfIds.data(), bufTriSurf.size);

    VkSampler sampLinear = vk.create_sampler(false);
    VkSampler sampAniso16 = vk.create_sampler(true, 16.0f);
    VkSampler sampAniso8Clamp = vk.create_sampler(true, 8.0f, true);
    VkSampler sampShadow = vk.create_sampler(false, 1.0f, true, true);

    std::vector<VkSceneCtx::Img> alphaImgs(numMats);
    uint64_t alpha_mask_bytes = 0;
    {
        std::vector<uint8_t> white4(4, 255);
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            const auto& m = scene.materials[mi];
            if (m.is_alpha_masked && !m.alpha_mask_r8.empty()) {
                alphaImgs[mi] = vk.create_img(m.pbr.width, m.pbr.height, VK_FORMAT_R8_UNORM,
                                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
                vk.upload_img_mips(alphaImgs[mi], {m.alpha_mask_r8}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                alpha_mask_bytes += m.alpha_mask_r8.size();
            } else {
                alphaImgs[mi] = vk.create_img(2, 2, VK_FORMAT_R8_UNORM,
                                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
                vk.upload_img_mips(alphaImgs[mi], {white4}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
        }
    }

    // 4x MSAA Visibility Buffer + Shadow Map + Output
    auto imgShadow = vk.create_img(SHADOW_DIM, SHADOW_DIM, VK_FORMAT_D32_SFLOAT,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
    auto imgVisMS = vk.create_img(SW, SH, VK_FORMAT_R32_UINT,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                  1, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_4_BIT);
    auto imgDepthMS = vk.create_img(SW, SH, VK_FORMAT_D32_SFLOAT,
                                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                    1, VK_IMAGE_ASPECT_DEPTH_BIT, VK_SAMPLE_COUNT_4_BIT);
    auto imgOut = vk.create_img(SW, SH, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
    {
        VkCommandBuffer cmd = vk.begin_cmd();
        VkContext::img_barrier(cmd, imgOut.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        vk.end_submit_wait(cmd);
    }

    // Render passes: Shadow (1x) and 4x MSAA VisBuffer (transitions imgVisMS -> SHADER_READ_ONLY_OPTIMAL!)
    VkRenderPass rpShadow = VK_NULL_HANDLE, rpVisMS = VK_NULL_HANDLE;
    VkFramebuffer fbShadow = VK_NULL_HANDLE, fbVisMS = VK_NULL_HANDLE;
    {
        VkAttachmentDescription ad{};
        ad.format = VK_FORMAT_D32_SFLOAT; ad.samples = VK_SAMPLE_COUNT_1_BIT;
        ad.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ad.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ad.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        VkAttachmentReference dref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{}; sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; sp.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 1; rpci.pAttachments = &ad; rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        VK_CHECK(vkCreateRenderPass(vk.device, &rpci, nullptr, &rpShadow));
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rpShadow; fbci.attachmentCount = 1; fbci.pAttachments = &imgShadow.view;
        fbci.width = SHADOW_DIM; fbci.height = SHADOW_DIM; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(vk.device, &fbci, nullptr, &fbShadow));
    }
    {
        VkAttachmentDescription ads[2]{};
        ads[0].format = VK_FORMAT_R32_UINT; ads[0].samples = VK_SAMPLE_COUNT_4_BIT;
        ads[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ads[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ads[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ads[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ads[1].format = VK_FORMAT_D32_SFLOAT; ads[1].samples = VK_SAMPLE_COUNT_4_BIT;
        ads[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ads[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ads[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ads[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1; sp.pColorAttachments = &cref; sp.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 2; rpci.pAttachments = ads; rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        VK_CHECK(vkCreateRenderPass(vk.device, &rpci, nullptr, &rpVisMS));
        VkImageView views[2] = {imgVisMS.view, imgDepthMS.view};
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rpVisMS; fbci.attachmentCount = 2; fbci.pAttachments = views;
        fbci.width = SW; fbci.height = SH; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(vk.device, &fbci, nullptr, &fbVisMS));
    }

    // Bindless alpha set
    VkDescriptorSetLayout dslAlpha = VK_NULL_HANDLE;
    VkDescriptorSet dsAlpha = VK_NULL_HANDLE;
    {
        VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorBindingFlags bf = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        bfci.bindingCount = 1; bfci.pBindingFlags = &bf;
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.pNext = &bfci; ci.bindingCount = 1; ci.pBindings = &b;
        VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &ci, nullptr, &dslAlpha));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslAlpha;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsAlpha));
        std::vector<VkDescriptorImageInfo> infos(numMats);
        for (uint32_t i = 0; i < numMats; ++i)
            infos[i] = {sampLinear, alphaImgs[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = dsAlpha; w.dstBinding = 0; w.descriptorCount = numMats;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w.pImageInfo = infos.data();
        vkUpdateDescriptorSets(vk.device, 1, &w, 0, nullptr);
    }

    VkPipelineLayout plShadow = VK_NULL_HANDLE, plVisMS = VK_NULL_HANDLE;
    VkPipeline pipeShadow = VK_NULL_HANDLE, pipeVisMS = VK_NULL_HANDLE;
    auto build_gfx = [&](const char* vs, const char* fs, VkRenderPass rp, uint32_t pcBytes, bool hasColor,
                         uint32_t vw, uint32_t vh, VkSampleCountFlagBits samples,
                         VkPipelineLayout& outPl, VkPipeline& outPipe) {
        VkShaderModule vm = vk.compile_shader(vs, shaderc_glsl_vertex_shader, "gfx.vert");
        VkShaderModule fm = vk.compile_shader(fs, shaderc_glsl_fragment_shader, "gfx.frag");
        VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
        };
        VkVertexInputBindingDescription vbd{0, sizeof(SceneVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vad[3] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vbd;
        vi.vertexAttributeDescriptionCount = 3; vi.pVertexAttributeDescriptions = vad;
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, float(vw), float(vh), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {vw, vh}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        if (!hasColor) { rs.depthBiasEnable = VK_TRUE; rs.depthBiasConstantFactor = 1.5f; rs.depthBiasSlopeFactor = 1.75f; }
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = samples;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = hasColor ? 1 : 0; cb.pAttachments = hasColor ? &cba : nullptr;
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, pcBytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dslAlpha;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(vk.device, &plci, nullptr, &outPl));
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = stages;
        gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia; gpci.pViewportState = &vps;
        gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms; gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb; gpci.layout = outPl; gpci.renderPass = rp;
        VK_CHECK(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &outPipe));
        vkDestroyShaderModule(vk.device, vm, nullptr); vkDestroyShaderModule(vk.device, fm, nullptr);
    };
    build_gfx(SHADER_SHADOW_VERT, SHADER_SHADOW_FRAG, rpShadow, 72, false, SHADOW_DIM, SHADOW_DIM, VK_SAMPLE_COUNT_1_BIT, plShadow, pipeShadow);
    build_gfx(SHADER_VIS_VERT, SHADER_VIS_FRAG, rpVisMS, 76, true, SW, SH, VK_SAMPLE_COUNT_4_BIT, plVisMS, pipeVisMS);

    Vec3 sunDir = (scene_name == "sponza") ? norm3({0.35f, 0.88f, 0.30f}) : norm3({0.48f, 0.78f, -0.40f});
    Vec3 scCenter = (scene_name == "sponza") ? Vec3{0.0f, 4.0f, 0.0f} : Vec3{-8.0f, 4.0f, 12.0f};
    float scRad = (scene_name == "sponza") ? 18.0f : 38.0f;
    Mat4 lightView = mat4_lookat(scCenter + sunDir * (scRad * 1.5f), scCenter, {0, 1, 0});
    Mat4 lightProj = mat4_ortho_vk(-scRad, scRad, -scRad, scRad, 1.0f, scRad * 4.0f);
    Mat4 lightVP = mat4_mul(lightProj, lightView);

    auto record_shadow = [&](VkCommandBuffer cmd) {
        VkClearValue cv{}; cv.depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        bi.renderPass = rpShadow; bi.framebuffer = fbShadow; bi.renderArea = {{0, 0}, {SHADOW_DIM, SHADOW_DIM}};
        bi.clearValueCount = 1; bi.pClearValues = &cv;
        vkCmdBeginRenderPass(cmd, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeShadow);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plShadow, 0, 1, &dsAlpha, 0, nullptr);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &bufVerts.buf, &off);
        vkCmdBindIndexBuffer(cmd, bufInds.buf, 0, VK_INDEX_TYPE_UINT32);
        struct { float vp[16]; uint32_t matId, masked; } pc{};
        std::memcpy(pc.vp, lightVP.m, 64);
        for (const auto& dr : scene.draws) {
            pc.matId = dr.matId; pc.masked = dr.isAlphaMasked ? 1u : 0u;
            vkCmdPushConstants(cmd, plShadow, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            vkCmdDrawIndexed(cmd, dr.indexCount, 1, dr.firstIndex, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
    };
    for (int w = 0; w < 3; ++w) { VkCommandBuffer cmd = vk.begin_cmd(); record_shadow(cmd); vk.end_submit_wait(cmd); }

    auto camPath = build_camera_path(scene_name, num_frames);
    Mat4 proj = mat4_persp_vk(55.0f, float(SW) / float(SH), 0.15f, 250.0f);
    auto make_frame_u = [&](int fi) {
        FrameUniformsGPU fu{};
        Mat4 view = mat4_lookat(camPath[fi].eye, camPath[fi].target, {0, 1, 0});
        Mat4 vp = mat4_mul(proj, view);
        std::memcpy(fu.viewProj, vp.m, 64);
        std::memcpy(fu.lightVP, lightVP.m, 64);
        fu.camPos[0] = camPath[fi].eye.x; fu.camPos[1] = camPath[fi].eye.y; fu.camPos[2] = camPath[fi].eye.z;
        fu.sunDir[0] = sunDir.x; fu.sunDir[1] = sunDir.y; fu.sunDir[2] = sunDir.z;
        fu.sunColor[0] = 3.2f; fu.sunColor[1] = 2.95f; fu.sunColor[2] = 2.65f;
        fu.skyColor[0] = 0.55f; fu.skyColor[1] = 0.72f; fu.skyColor[2] = 0.98f;
        fu.groundColor[0] = 0.30f; fu.groundColor[1] = 0.25f; fu.groundColor[2] = 0.20f;
        fu.screenW = SW; fu.screenH = SH; fu.frameIdx = uint32_t(fi + 1); fu.maxMissPerMip = MAX_MISS_PER_MIP;
        return fu;
    };

    auto record_vis_ms = [&](VkCommandBuffer cmd, const FrameUniformsGPU& fu) {
        VkClearValue cvs[2]{}; cvs[0].color.uint32[0] = 0; cvs[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        bi.renderPass = rpVisMS; bi.framebuffer = fbVisMS; bi.renderArea = {{0, 0}, {SW, SH}};
        bi.clearValueCount = 2; bi.pClearValues = cvs;
        vkCmdBeginRenderPass(cmd, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeVisMS);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plVisMS, 0, 1, &dsAlpha, 0, nullptr);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &bufVerts.buf, &off);
        vkCmdBindIndexBuffer(cmd, bufInds.buf, 0, VK_INDEX_TYPE_UINT32);
        struct { float vp[16]; uint32_t firstTri, matId, masked; } pc{};
        std::memcpy(pc.vp, fu.viewProj, 64);
        for (const auto& dr : scene.draws) {
            pc.firstTri = dr.firstIndex / 3; pc.matId = dr.matId; pc.masked = dr.isAlphaMasked ? 1u : 0u;
            vkCmdPushConstants(cmd, plVisMS, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            vkCmdDrawIndexed(cmd, dr.indexCount, 1, dr.firstIndex, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
    };

    auto make_comp = [&](const std::string& src, const char* name,
                         const std::vector<VkDescriptorSetLayoutBinding>& bnds, uint32_t pcBytes,
                         VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
        std::vector<VkDescriptorBindingFlags> flags(bnds.size(), 0);
        for (size_t i = 0; i < bnds.size(); ++i)
            if (bnds[i].descriptorCount > 1) flags[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        bfci.bindingCount = uint32_t(flags.size()); bfci.pBindingFlags = flags.data();
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.pNext = &bfci; dci.bindingCount = uint32_t(bnds.size()); dci.pBindings = bnds.data();
        VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &dci, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        if (pcBytes > 0) { plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr; }
        VK_CHECK(vkCreatePipelineLayout(vk.device, &plci, nullptr, &pl));
        VkShaderModule mod = vk.compile_shader(src, shaderc_glsl_compute_shader, name);
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
        cpci.layout = pl;
        VK_CHECK(vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
        vkDestroyShaderModule(vk.device, mod, nullptr);
    };

    int snapIdx[3] = {0, num_frames / 2, num_frames - 1};
    std::array<std::vector<uint8_t>, 3> jtcFrames, halfFrames, gtFrames;
    SceneSummaryRow rowJtc{}, rowHalf{};

    // Shared 2-Pass Compacted 4x MSAA Classifier (splits screen into coherent 1x non-edge pixels + compacted indirect edge list!)
    auto imgVis1x = vk.create_img(SW, SH, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT, 1);
    {
        VkCommandBuffer cmd = vk.begin_cmd();
        VkContext::img_barrier(cmd, imgVis1x.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        vk.end_submit_wait(cmd);
    }
    auto bufEdgeMeta = vk.create_buf(32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufEdgePx = vk.create_buf(size_t(SW) * SH * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    VkDescriptorSetLayout dslCls; VkPipelineLayout plCls; VkPipeline pipeCls;
    make_comp(build_shader_msaa4_classify(), "msaa4_classify.comp", {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, 16, dslCls, plCls, pipeCls);

    VkDescriptorSet dsCls;
    {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslCls;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsCls));
        VkDescriptorImageInfo iV{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iV1{VK_NULL_HANDLE, imgVis1x.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bS{bufTriSurf.buf, 0, VK_WHOLE_SIZE}, bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[5] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iV, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bS, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iV1, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCls, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
        };
        vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
    }

    auto record_classify = [&](VkCommandBuffer cmd, uint32_t collectStats = 0u) {
        uint32_t initMeta[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
        vkCmdUpdateBuffer(cmd, bufEdgeMeta.buf, 0, sizeof(initMeta), initMeta);
        VkMemoryBarrier ub{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ub.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ub.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &ub, 0, nullptr, 0, nullptr);
        struct { uint32_t w, h, stats, pad; } pc{uint32_t(SW), uint32_t(SH), collectStats, 0u};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeCls);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plCls, 0, 1, &dsCls, 0, nullptr);
        vkCmdPushConstants(cmd, plCls, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
        VkMemoryBarrier cb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        cb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        cb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                             0, 1, &cb, 0, nullptr, 0, nullptr);
    };

    // 1-frame exact edge-classification diagnostic on f30
    {
        auto fu30 = make_frame_u(snapIdx[1]);
        vk.upload_buf(bufFrameU, &fu30, sizeof(fu30));
        VkCommandBuffer cmd = vk.begin_cmd();
        record_vis_ms(cmd, fu30);
        VkContext::compute_barrier(cmd);
        record_classify(cmd, 1u);
        vk.end_submit_wait(cmd);
        uint32_t st[8] = {};
        vk.download_buf(bufEdgeMeta, st, sizeof(st));
        double tot = double(SW) * double(SH);
        std::printf("  [4x MSAA Exact Surface Classification f30]\n");
        std::printf("    Pure 1-tri interior:          %6.2f%% (%u px)\n", 100.0 * st[4] / tot, st[4]);
        std::printf("    Same-surface internal edges:  %6.2f%% (%u px) -> merged to 1x (zero UV/seam/mullion loss!)\n", 100.0 * st[5] / tot, st[5]);
        std::printf("    True silhouette/mat/creases:  %6.2f%% (%u px) -> compacted indirect 4x MSAA (%u wgs)\n", 100.0 * st[3] / tot, st[3], st[0]);
        std::printf("    Avg shade evals/pixel:        %.3fx (per-tri) -> %.3fx (surface-merged, %.1f%% fewer extra evals)\n",
                    double(st[6]) / tot, double(st[7]) / tot,
                    100.0 * (1.0 - double(st[7] - uint32_t(tot)) / std::max(1.0, double(st[6] - uint32_t(tot)))));
    }

    // =========================================================================
    // MODE A: Full-Res 4K Compressed (JTC-8ch + Persistent LRU, 4x MSAA)
    // =========================================================================
    {
        JTC8SceneBundle bundle = build_jtc8_scene_bundle(jtcMats, alpha_mask_bytes);
        auto bufMeta = vk.create_buf(bundle.metas.size() * sizeof(JTC8MatMetaGPU),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufVTileInfo = vk.create_buf(bundle.vtile_info.size() * sizeof(JTC8SceneBundle::VTileInfoGPU),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufDir = vk.create_buf(bundle.global_dir.size() * 4,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufPay = vk.create_buf(bundle.global_payload.size() * 4,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buf(bufMeta, bundle.metas.data(), bufMeta.size);
        vk.upload_buf(bufVTileInfo, bundle.vtile_info.data(), bufVTileInfo.size);
        vk.upload_buf(bufDir, bundle.global_dir.data(), bufDir.size);
        vk.upload_buf(bufPay, bundle.global_payload.data(), bufPay.size);

        std::vector<VkSceneCtx::Img> base0(numMats), base1(numMats);
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            const auto& jm = jtcMats[mi];
            uint32_t bmips = 1u + uint32_t(std::floor(std::log2(double(std::max(jm.base_w, jm.base_h)))));
            base0[mi] = vk.create_img(jm.base_w, jm.base_h, VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, bmips);
            base1[mi] = vk.create_img(jm.base_w, jm.base_h, VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, bmips);
            vk.upload_img_gpu_mips(base0[mi], jm.base_rgba0.data(), jm.base_rgba0.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_gpu_mips(base1[mi], jm.base_rgba1.data(), jm.base_rgba1.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        // Free host copy of JTC bitstreams now that they're on GPU!
        jtcMats.clear(); jtcMats.shrink_to_fit();

        auto imgLru0 = vk.create_img(LRU_ATLAS_W, LRU_ATLAS_H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        auto imgLru1 = vk.create_img(LRU_ATLAS_W, LRU_ATLAS_H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgLru0.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            VkContext::img_barrier(cmd, imgLru1.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        uint32_t vtN = std::max(1u, bundle.total_vtiles);
        auto bufPageTbl  = vk.create_buf(vtN * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufLastUsed = vk.create_buf(vtN * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufQueued   = vk.create_buf(vtN * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufMissCnt  = vk.create_buf(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufMissQ    = vk.create_buf(3 * MAX_MISS_PER_MIP * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufSlotOwn  = vk.create_buf(LRU_NUM_SLOTS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufLruState = vk.create_buf(sizeof(LruStateReadback), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufJobs     = vk.create_buf(3 * MAX_MISS_PER_MIP * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufIndirect = vk.create_buf(3 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        {
            std::vector<uint32_t> invVT(vtN, INVALID_SLOT), zeroVT(vtN, 0u), invSlots(LRU_NUM_SLOTS, INVALID_SLOT);
            uint32_t zero4[4] = {}; LruStateReadback zState{};
            vk.upload_buf(bufPageTbl, invVT.data(), bufPageTbl.size);
            vk.upload_buf(bufLastUsed, zeroVT.data(), bufLastUsed.size);
            vk.upload_buf(bufQueued, zeroVT.data(), bufQueued.size);
            vk.upload_buf(bufMissCnt, zero4, 16);
            vk.upload_buf(bufSlotOwn, invSlots.data(), bufSlotOwn.size);
            vk.upload_buf(bufLruState, &zState, sizeof(zState));
        }

        VkDescriptorSetLayout dslDisc1, dslDiscE, dslAlloc, dslDec, dslShade1, dslShadeE;
        VkPipelineLayout plDisc1, plDiscE, plAlloc, plDec, plShade1, plShadeE;
        VkPipeline pipeDisc1, pipeDiscE, pipeAlloc, pipeDec, pipeShade1, pipeShadeE;
        make_comp(build_shader_lru_discover(1), "lru_disc_1x.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslDisc1, plDisc1, pipeDisc1);
        make_comp(build_shader_lru_discover(2), "lru_disc_edges.comp", {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslDiscE, plDiscE, pipeDiscE);
        make_comp(SHADER_LRU_ALLOC, "lru_alloc.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16, dslAlloc, plAlloc, pipeAlloc);
        make_comp(build_shader_jtc8_decode_tile(), "jtc8_dec.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8, dslDec, plDec, pipeDec);
        make_comp(build_shader_shade_jtc8_lru(1), "shade_jtc8_1x.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslShade1, plShade1, pipeShade1);
        make_comp(build_shader_shade_jtc8_lru(2), "shade_jtc8_edges.comp", {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslShadeE, plShadeE, pipeShadeE);

        auto alloc_ds = [&](VkDescriptorSetLayout dsl) {
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
            VkDescriptorSet ds; VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &ds)); return ds;
        };
        VkDescriptorSet dsDisc1 = alloc_ds(dslDisc1), dsDiscE = alloc_ds(dslDiscE), dsAlloc = alloc_ds(dslAlloc), dsDec = alloc_ds(dslDec), dsShade1 = alloc_ds(dslShade1), dsShadeE = alloc_ds(dslShadeE);

        VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iVis1x{VK_NULL_HANDLE, imgVis1x.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iLru0Img{VK_NULL_HANDLE, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru1Img{VK_NULL_HANDLE, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru0Lin{sampLinear, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru1Lin{sampLinear, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru0An{sampAniso8Clamp, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iLru1An{sampAniso8Clamp, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};
        std::vector<VkDescriptorImageInfo> iB0L(numMats), iB1L(numMats), iB0A(numMats), iB1A(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            iB0L[i] = {sampLinear, base0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB1L[i] = {sampLinear, base1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB0A[i] = {sampAniso16, base0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB1A[i] = {sampAniso16, base1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE}, bI{bufInds.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE}, bMeta{bufMeta.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bU{bufFrameU.buf, 0, sizeof(FrameUniformsGPU)}, bPT{bufPageTbl.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bLU{bufLastUsed.buf, 0, VK_WHOLE_SIZE}, bQ{bufQueued.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bMC{bufMissCnt.buf, 0, VK_WHOLE_SIZE}, bMQ{bufMissQ.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bSO{bufSlotOwn.buf, 0, VK_WHOLE_SIZE}, bLS{bufLruState.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bDJ{bufJobs.buf, 0, VK_WHOLE_SIZE}, bIC{bufIndirect.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bVti{bufVTileInfo.buf, 0, VK_WHOLE_SIZE}, bDir{bufDir.buf, 0, VK_WHOLE_SIZE}, bPay{bufPay.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE}, bTS{bufTriSurf.buf, 0, VK_WHOLE_SIZE};

        {
            VkWriteDescriptorSet w[11] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iVis1x, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMC, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc1, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMQ, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 11, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[14] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMC, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDiscE, 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTS, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 14, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[9] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMC, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bSO, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLS, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bDJ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAlloc, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bIC, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 9, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[12] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bVti, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bDir, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPay, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bDJ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iLru0Img, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iLru1Img, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru0Lin, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru1Lin, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 10, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB0L.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec, 11, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB1L.data(), nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 12, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[13] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iVis1x, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru0An, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru1An, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 11, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB0A.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade1, 12, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB1A.data(), nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 13, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[16] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru0An, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru1An, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 11, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB0A.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 12, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB1A.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShadeE, 15, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTS, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 16, w, 0, nullptr);
        }

        // Warmup GPU clocks
        {
            auto fu0 = make_frame_u(0);
            vk.upload_buf(bufFrameU, &fu0, sizeof(fu0));
            for (int w = 0; w < 30; ++w) { VkCommandBuffer cmd = vk.begin_cmd(); record_vis_ms(cmd, fu0); vk.end_submit_wait(cmd); }
        }

        std::ofstream fly_csv("results/flythrough_" + scene_name + "_4k_msaa4.csv");
        fly_csv << "frame,vis_ms,discover_ms,alloc_ms,decode_ms,shade_ms,total_ms,miss_m2,miss_m1,miss_m0,evictions,resident\n";
        std::vector<FrameMetrics> fms(num_frames);

        for (int fi = 0; fi < num_frames; ++fi) {
            auto fu = make_frame_u(fi);
            vk.upload_buf(bufFrameU, &fu, sizeof(fu));

            VkCommandBuffer cmd = vk.begin_cmd();
            vkCmdResetQueryPool(cmd, vk.queryPool, 0, 8);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);
            record_vis_ms(cmd, fu);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);

            VkContext::compute_barrier(cmd);
            record_classify(cmd, 0u);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDisc1);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDisc1, 0, 1, &dsDisc1, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDiscE);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDiscE, 0, 1, &dsDiscE, 0, nullptr);
            vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 2);

            VkContext::compute_barrier(cmd);
            struct { uint32_t frameIdx, maxMiss, numSlots, pad; } allocPc{fu.frameIdx, MAX_MISS_PER_MIP, uint32_t(LRU_NUM_SLOTS), 0u};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeAlloc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plAlloc, 0, 1, &dsAlloc, 0, nullptr);
            vkCmdPushConstants(cmd, plAlloc, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(allocPc), &allocPc);
            vkCmdDispatch(cmd, 1, 1, 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 3);

            VkMemoryBarrier indB{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            indB.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            indB.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                 0, 1, &indB, 0, nullptr, 0, nullptr);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDec);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDec, 0, 1, &dsDec, 0, nullptr);
            for (int m = 2; m >= 0; --m) {
                struct { uint32_t mip, maxMiss; } decPc{uint32_t(m), MAX_MISS_PER_MIP};
                vkCmdPushConstants(cmd, plDec, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(decPc), &decPc);
                vkCmdDispatchIndirect(cmd, bufIndirect.buf, VkDeviceSize(m) * 16);
                VkContext::compute_barrier(cmd);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 4);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeShade1);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plShade1, 0, 1, &dsShade1, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeShadeE);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plShadeE, 0, 1, &dsShadeE, 0, nullptr);
            vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 5);
            vk.end_submit_wait(cmd);

            uint64_t ts[6]{};
            vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 6, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            LruStateReadback st{};
            vk.download_buf(bufLruState, &st, sizeof(st));
            FrameMetrics fm{};
            fm.vis_ms      = double(ts[1] - ts[0]) * tsPeriodMs;
            fm.discover_ms = double(ts[2] - ts[1]) * tsPeriodMs;
            fm.lru_alloc_ms= double(ts[3] - ts[2]) * tsPeriodMs;
            fm.decode_ms   = double(ts[4] - ts[3]) * tsPeriodMs;
            fm.shade_ms    = double(ts[5] - ts[4]) * tsPeriodMs;
            fm.total_ms    = double(ts[5] - ts[0]) * tsPeriodMs;
            fm.misses_m2 = st.frameMissesM2; fm.misses_m1 = st.frameMissesM1; fm.misses_m0 = st.frameMissesM0;
            fm.evictions = st.frameEvictions; fm.resident = st.residentCount;
            fms[fi] = fm;
            fly_csv << fi << "," << fm.vis_ms << "," << fm.discover_ms << "," << fm.lru_alloc_ms << ","
                    << fm.decode_ms << "," << fm.shade_ms << "," << fm.total_ms << ","
                    << fm.misses_m2 << "," << fm.misses_m1 << "," << fm.misses_m0 << ","
                    << fm.evictions << "," << fm.resident << "\n";

            for (int si = 0; si < 3; ++si) {
                if (fi == snapIdx[si]) {
                    jtcFrames[si].resize(SW * SH * 4);
                    vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, jtcFrames[si].data(), jtcFrames[si].size());
                    if (si == 1) save_rgba_as_ppm("results/render_" + scene_name + "_4k_msaa4_jtc8.ppm", SW, SH, jtcFrames[si]);
                }
            }
        }
        fly_csv.close();

        auto med_f = [&](auto fn) {
            std::vector<double> v;
            for (int i = 1; i < num_frames; ++i) v.push_back(fn(fms[i]));
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        double avgM = 0; uint32_t maxR = 0;
        for (int i = 1; i < num_frames; ++i) {
            avgM += double(fms[i].misses_m2 + fms[i].misses_m1 + fms[i].misses_m0);
            maxR = std::max(maxR, fms[i].resident);
        }
        avgM /= double(std::max(1, num_frames - 1));
        uint64_t compBytes = bundle.total_payload_bytes + bundle.total_dir_bytes + bundle.total_base_bytes
                           + bundle.total_meta_bytes + bundle.total_alpha_mask_bytes;
        double lruMb = double(size_t(LRU_ATLAS_W) * LRU_ATLAS_H * 4 * 2) / 1e6;

        rowJtc.scene = scene_name; rowJtc.device = devName; rowJtc.mode = "JTC-8ch-FullRes-4xMSAA";
        rowJtc.vram_tex_mb = double(compBytes) / 1e6; rowJtc.vram_lru_mb = lruMb; rowJtc.vram_total_mb = rowJtc.vram_tex_mb + lruMb;
        rowJtc.eff_bpp = bundle.avg_bpp_compressed_only();
        rowJtc.cold_frame_ms = fms[0].total_ms;
        rowJtc.steady_vis_ms = med_f([](const FrameMetrics& m) { return m.vis_ms; });
        rowJtc.steady_discover_ms = med_f([](const FrameMetrics& m) { return m.discover_ms + m.lru_alloc_ms; });
        rowJtc.steady_decode_ms = med_f([](const FrameMetrics& m) { return m.decode_ms; });
        rowJtc.steady_shade_ms = med_f([](const FrameMetrics& m) { return m.shade_ms; });
        rowJtc.steady_total_ms = med_f([](const FrameMetrics& m) { return m.total_ms; });
        rowJtc.avg_misses_per_frame = avgM; rowJtc.max_resident_tiles = double(maxR);

        std::printf("\n  [JTC-8ch Full-Res 4xMSAA] VRAM: %.1f MB (%.2f bpp) + %.1f MB LRU = %.1f MB total\n",
                    rowJtc.vram_tex_mb, rowJtc.eff_bpp, rowJtc.vram_lru_mb, rowJtc.vram_total_mb);
        std::printf("                            Cold f0: %.2f ms (dec %.2f ms) | Steady: %.2f ms (Vis %.2f + Disc %.2f + Dec %.2f + Shade %.2f) | Misses/f: %.1f\n",
                    rowJtc.cold_frame_ms, fms[0].decode_ms, rowJtc.steady_total_ms, rowJtc.steady_vis_ms,
                    rowJtc.steady_discover_ms, rowJtc.steady_decode_ms, rowJtc.steady_shade_ms, avgM);

        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDisc1);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDiscE);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsAlloc);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDec);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsShade1);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsShadeE);
        vkDestroyPipeline(vk.device, pipeDisc1, nullptr); vkDestroyPipelineLayout(vk.device, plDisc1, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslDisc1, nullptr);
        vkDestroyPipeline(vk.device, pipeDiscE, nullptr); vkDestroyPipelineLayout(vk.device, plDiscE, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslDiscE, nullptr);
        vkDestroyPipeline(vk.device, pipeAlloc, nullptr); vkDestroyPipelineLayout(vk.device, plAlloc, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslAlloc, nullptr);
        vkDestroyPipeline(vk.device, pipeDec, nullptr); vkDestroyPipelineLayout(vk.device, plDec, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslDec, nullptr);
        vkDestroyPipeline(vk.device, pipeShade1, nullptr); vkDestroyPipelineLayout(vk.device, plShade1, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslShade1, nullptr);
        vkDestroyPipeline(vk.device, pipeShadeE, nullptr); vkDestroyPipelineLayout(vk.device, plShadeE, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslShadeE, nullptr);
        vk.destroy_buf(bufMeta); vk.destroy_buf(bufVTileInfo); vk.destroy_buf(bufDir); vk.destroy_buf(bufPay);
        vk.destroy_buf(bufPageTbl); vk.destroy_buf(bufLastUsed); vk.destroy_buf(bufQueued); vk.destroy_buf(bufMissCnt);
        vk.destroy_buf(bufMissQ); vk.destroy_buf(bufSlotOwn); vk.destroy_buf(bufLruState); vk.destroy_buf(bufJobs); vk.destroy_buf(bufIndirect);
        vk.destroy_img(imgLru0); vk.destroy_img(imgLru1);
        for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(base0[i]); vk.destroy_img(base1[i]); }
    }

    // =========================================================================
    // MODE B: Uncompressed Half-Resolution (0.5x linear, max 2048, 4x MSAA)
    // =========================================================================
    {
        std::cout << "\n  Uploading Uncompressed Half-Resolution (0.5x linear) textures for " << numMats << " materials...\n";
        auto t0 = std::chrono::steady_clock::now();
        std::vector<VkSceneCtx::Img> imAlb(numMats), imNrm(numMats), imOrm(numMats);
        uint64_t halfBytes = alpha_mask_bytes;
        uint64_t halfMip0Px = 0;
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            const auto& lm = scene.materials[mi];
            GpuJtc8Encoder::MatSourceDesc d;
            d.alb_path = lm.dds_albedo_path; d.nrm_path = lm.dds_normal_path; d.orm_path = lm.dds_spec_path;
            d.is_spec_gloss = lm.is_spec_gloss; d.is_alpha_masked = lm.is_alpha_masked;
            for (int i = 0; i < 4; ++i) d.baseF[i] = lm.baseF[i];
            d.roughF = lm.roughF; d.metalF = lm.metalF; d.glossF = lm.glossF;

            int w = 64, h = 64;
            std::vector<uint8_t> alb, nrm, orm;
            gpuEnc.unpack_material_uncomp_gpu(d, 2048, 0.5f, w, h, alb, nrm, orm);
            uint32_t mips = 1u + uint32_t(std::floor(std::log2(double(std::max(w, h)))));
            imAlb[mi] = vk.create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, mips);
            imNrm[mi] = vk.create_img(w, h, VK_FORMAT_R8G8_UNORM,     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, mips);
            imOrm[mi] = vk.create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, mips);
            vk.upload_img_gpu_mips(imAlb[mi], alb.data(), alb.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_gpu_mips(imNrm[mi], nrm.data(), nrm.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_gpu_mips(imOrm[mi], orm.data(), orm.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            halfMip0Px += uint64_t(w) * uint64_t(h);
            halfBytes += uint64_t(double(uint64_t(w) * h * 10ull) * (4.0 / 3.0));
        }
        double upSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "    Uploaded " << std::fixed << std::setprecision(1) << (halfBytes / 1e6) << " MB ("
                  << (halfMip0Px / 1e6) << " Mpx mip0) in " << upSec << " s\n";

        VkDescriptorSetLayout dslHw1, dslHwE; VkPipelineLayout plHw1, plHwE; VkPipeline pipeHw1, pipeHwE;
        make_comp(build_shader_shade_hw_pbr(1), "shade_hw_1x.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslHw1, plHw1, pipeHw1);
        make_comp(build_shader_shade_hw_pbr(2), "shade_hw_edges.comp", {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0, dslHwE, plHwE, pipeHwE);

        VkDescriptorSet dsHw1, dsHwE;
        {
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1;
            ai.pSetLayouts = &dslHw1; VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsHw1));
            ai.pSetLayouts = &dslHwE; VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsHwE));
        }
        std::vector<VkDescriptorImageInfo> iA(numMats), iN(numMats), iO(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            iA[i] = {sampAniso16, imAlb[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iN[i] = {sampAniso16, imNrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iO[i] = {sampAniso16, imOrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iVis1x{VK_NULL_HANDLE, imgVis1x.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE}, bI{bufInds.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE}, bU{bufFrameU.buf, 0, sizeof(FrameUniformsGPU)};
        VkDescriptorBufferInfo bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE}, bTS{bufTriSurf.buf, 0, VK_WHOLE_SIZE};
        {
            VkWriteDescriptorSet w[10] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iVis1x, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 7, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iN.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw1, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iO.data(), nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 10, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[13] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 7, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iN.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iO.data(), nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEM, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bEP, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwE, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTS, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 13, w, 0, nullptr);
        }

        for (int ww = 0; ww < 20; ++ww) {
            auto fu = make_frame_u(0); vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            record_vis_ms(cmd, fu); VkContext::compute_barrier(cmd);
            record_classify(cmd, 0u);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHw1);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHw1, 0, 1, &dsHw1, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHwE);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHwE, 0, 1, &dsHwE, 0, nullptr);
            vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            vk.end_submit_wait(cmd);
        }

        std::vector<double> visMs, shadeMs, totMs;
        for (int fi = 0; fi < num_frames; ++fi) {
            auto fu = make_frame_u(fi); vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            vkCmdResetQueryPool(cmd, vk.queryPool, 0, 4);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);
            record_vis_ms(cmd, fu);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);
            VkContext::compute_barrier(cmd);
            record_classify(cmd, 0u);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHw1);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHw1, 0, 1, &dsHw1, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHwE);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHwE, 0, 1, &dsHwE, 0, nullptr);
            vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 2);
            vk.end_submit_wait(cmd);

            uint64_t ts[3]{};
            vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 3, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            visMs.push_back(double(ts[1] - ts[0]) * tsPeriodMs);
            shadeMs.push_back(double(ts[2] - ts[1]) * tsPeriodMs);
            totMs.push_back(double(ts[2] - ts[0]) * tsPeriodMs);

            for (int si = 0; si < 3; ++si) {
                if (fi == snapIdx[si]) {
                    halfFrames[si].resize(SW * SH * 4);
                    vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, halfFrames[si].data(), halfFrames[si].size());
                    if (si == 1) save_rgba_as_ppm("results/render_" + scene_name + "_half_msaa4_uncomp.ppm", SW, SH, halfFrames[si]);
                }
            }
        }

        auto med = [](std::vector<double> v) { if (v.size() > 1) v.erase(v.begin()); std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        rowHalf.scene = scene_name; rowHalf.device = devName; rowHalf.mode = "Uncomp-HalfRes-4xMSAA";
        rowHalf.vram_tex_mb = double(halfBytes) / 1e6; rowHalf.vram_total_mb = rowHalf.vram_tex_mb;
        rowHalf.eff_bpp = double(halfBytes * 8ull) / double(full_mip0_px); // bits per FULL-RES pixel!
        rowHalf.cold_frame_ms = totMs[0];
        rowHalf.steady_vis_ms = med(visMs); rowHalf.steady_shade_ms = med(shadeMs); rowHalf.steady_total_ms = med(totMs);

        std::printf("  [Uncomp Half-Res 4xMSAA]  VRAM: %.1f MB (%.2f bpp/full-px) | Frame0: %.2f ms | Steady: %.2f ms (Vis %.2f + Shade %.2f)\n",
                    rowHalf.vram_total_mb, rowHalf.eff_bpp, rowHalf.cold_frame_ms,
                    rowHalf.steady_total_ms, rowHalf.steady_vis_ms, rowHalf.steady_shade_ms);

        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsHw1);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsHwE);
        vkDestroyPipeline(vk.device, pipeHw1, nullptr); vkDestroyPipelineLayout(vk.device, plHw1, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslHw1, nullptr);
        vkDestroyPipeline(vk.device, pipeHwE, nullptr); vkDestroyPipelineLayout(vk.device, plHwE, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslHwE, nullptr);
        for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(imAlb[i]); vk.destroy_img(imNrm[i]); vk.destroy_img(imOrm[i]); }
    }

    // =========================================================================
    // MODE C: Exact Chunked Full-4K Uncompressed 4x MSAA Ground Truth (<= 900 MB/batch!)
    // =========================================================================
    {
        std::cout << "\n  Rendering exact Full-4K Uncompressed 4x MSAA Ground Truth (chunked <= 900 MB/batch)...\n";
        VkSceneCtx::Img imgHdr[3];
        for (int si = 0; si < 3; ++si) {
            imgHdr[si] = vk.create_img(SW, SH, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, 1);
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgHdr[si].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        VkDescriptorSetLayout dslChunk, dslTM;
        VkPipelineLayout plChunk, plTM;
        VkPipeline pipeChunk, pipeTM;
        make_comp(build_shader_shade_hw_chunk_msaa4(), "shade_chunk_msaa4.comp", {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16, dslChunk, plChunk, pipeChunk);
        make_comp(build_shader_tonemap_hdr(), "tonemap_hdr.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8, dslTM, plTM, pipeTM);

        // Tiny 2x2 dummy image for non-active materials in each chunk
        std::vector<uint8_t> d4(16, 128), d2(8, 128);
        auto dummy4 = vk.create_img(2, 2, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
        auto dummy2 = vk.create_img(2, 2, VK_FORMAT_R8G8_UNORM,     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
        vk.upload_img_mips(dummy4, {d4}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vk.upload_img_mips(dummy2, {d2}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        uint32_t mStart = 0;
        int batchIdx = 0;
        while (mStart < numMats) {
            uint64_t batchBytes = 0;
            uint32_t mEnd = mStart;
            std::vector<VkSceneCtx::Img> bAlb, bNrm, bOrm;
            while (mEnd < numMats) {
                const auto& lm = scene.materials[mEnd];
                uint64_t estBytes = uint64_t(double(uint64_t(lm.pbr.width) * lm.pbr.height * 10ull) * (4.0 / 3.0));
                if (mEnd > mStart && batchBytes + estBytes > 900ull * 1024ull * 1024ull) break;

                GpuJtc8Encoder::MatSourceDesc d;
                d.alb_path = lm.dds_albedo_path; d.nrm_path = lm.dds_normal_path; d.orm_path = lm.dds_spec_path;
                d.is_spec_gloss = lm.is_spec_gloss; d.is_alpha_masked = lm.is_alpha_masked;
                for (int i = 0; i < 4; ++i) d.baseF[i] = lm.baseF[i];
                d.roughF = lm.roughF; d.metalF = lm.metalF; d.glossF = lm.glossF;

                int w = 64, h = 64;
                std::vector<uint8_t> alb, nrm, orm;
                gpuEnc.unpack_material_uncomp_gpu(d, 4096, 1.0f, w, h, alb, nrm, orm);
                uint32_t mips = 1u + uint32_t(std::floor(std::log2(double(std::max(w, h)))));
                auto ia = vk.create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, mips);
                auto in = vk.create_img(w, h, VK_FORMAT_R8G8_UNORM,     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, mips);
                auto io = vk.create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, mips);
                vk.upload_img_gpu_mips(ia, alb.data(), alb.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_img_gpu_mips(in, nrm.data(), nrm.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_img_gpu_mips(io, orm.data(), orm.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                bAlb.push_back(ia); bNrm.push_back(in); bOrm.push_back(io);
                batchBytes += estBytes;
                mEnd++;
            }

            // Shade all 3 snapshot frames for material range [mStart, mEnd)
            std::vector<VkDescriptorImageInfo> iA(numMats, {sampAniso16, dummy4.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            std::vector<VkDescriptorImageInfo> iN(numMats, {sampAniso16, dummy2.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            std::vector<VkDescriptorImageInfo> iO(numMats, {sampAniso16, dummy4.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            for (uint32_t mi = mStart; mi < mEnd; ++mi) {
                iA[mi] = {sampAniso16, bAlb[mi - mStart].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                iN[mi] = {sampAniso16, bNrm[mi - mStart].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                iO[mi] = {sampAniso16, bOrm[mi - mStart].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            }
            VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE}, bI{bufInds.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE}, bU{bufFrameU.buf, 0, sizeof(FrameUniformsGPU)};

            for (int si = 0; si < 3; ++si) {
                VkDescriptorSet dsChunk;
                VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslChunk;
                VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsChunk));
                VkDescriptorImageInfo iHdr{VK_NULL_HANDLE, imgHdr[si].view, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet w[10] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iHdr, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 7, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iN.data(), nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsChunk, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iO.data(), nullptr, nullptr},
                };
                vkUpdateDescriptorSets(vk.device, 10, w, 0, nullptr);

                auto fu = make_frame_u(snapIdx[si]);
                vk.upload_buf(bufFrameU, &fu, sizeof(fu));
                VkCommandBuffer cmd = vk.begin_cmd();
                record_vis_ms(cmd, fu);
                VkContext::compute_barrier(cmd);
                struct { uint32_t s, e, sky, fin; } pc{mStart, mEnd, (batchIdx == 0) ? 1u : 0u, 0u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeChunk);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plChunk, 0, 1, &dsChunk, 0, nullptr);
                vkCmdPushConstants(cmd, plChunk, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
                vk.end_submit_wait(cmd);
                vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsChunk);
            }

            for (size_t k = 0; k < bAlb.size(); ++k) { vk.destroy_img(bAlb[k]); vk.destroy_img(bNrm[k]); vk.destroy_img(bOrm[k]); }
            batchIdx++;
            std::cout << "    Ground-truth batch " << batchIdx << " (" << mEnd << "/" << numMats << " mats)...\r" << std::flush;
            mStart = mEnd;
        }
        std::cout << "    Completed exact Full-4K 4x MSAA Ground Truth in " << batchIdx << " VRAM-safe batches!       \n";

        // Tonemap imgHdr[0..2] -> gtFrames[0..2]
        for (int si = 0; si < 3; ++si) {
            VkDescriptorSet dsTM;
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslTM;
            VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsTM));
            VkDescriptorImageInfo iH{VK_NULL_HANDLE, imgHdr[si].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iO{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[2] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsTM, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iH, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsTM, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iO, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 2, w, 0, nullptr);
            VkCommandBuffer cmd = vk.begin_cmd();
            struct { uint32_t w, h; } pc{uint32_t(SW), uint32_t(SH)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTM);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plTM, 0, 1, &dsTM, 0, nullptr);
            vkCmdPushConstants(cmd, plTM, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            vk.end_submit_wait(cmd);
            vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsTM);

            gtFrames[si].resize(SW * SH * 4);
            vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, gtFrames[si].data(), gtFrames[si].size());
            if (si == 1) save_rgba_as_ppm("results/render_" + scene_name + "_4k_msaa4_gt.ppm", SW, SH, gtFrames[si]);
        }

        double maeHalfSum = 0.0, maeJtcSum = 0.0;
        double psnrHalf[3]{}, psnrJtc[3]{};
        for (int si = 0; si < 3; ++si) {
            double mh = 0, mj = 0;
            std::string dh = (si == 1) ? ("results/diff_" + scene_name + "_half_msaa4_uncomp.ppm") : "";
            std::string dj = (si == 1) ? ("results/diff_" + scene_name + "_4k_msaa4_jtc8.ppm") : "";
            psnrHalf[si] = compute_frame_psnr_and_diff(gtFrames[si], halfFrames[si], SW, SH, dh, mh);
            psnrJtc[si]  = compute_frame_psnr_and_diff(gtFrames[si], jtcFrames[si],  SW, SH, dj, mj);
            maeHalfSum += mh; maeJtcSum += mj;
        }
        rowHalf.render_psnr_f0 = psnrHalf[0]; rowHalf.render_psnr_f30 = psnrHalf[1]; rowHalf.render_psnr_f59 = psnrHalf[2];
        rowHalf.render_mae_avg = maeHalfSum / 3.0;
        rowJtc.render_psnr_f0  = psnrJtc[0];  rowJtc.render_psnr_f30  = psnrJtc[1];  rowJtc.render_psnr_f59  = psnrJtc[2];
        rowJtc.render_mae_avg  = maeJtcSum / 3.0;

        std::printf("\n  === Quality vs. Exact Full-4K Uncompressed 4x MSAA Ground Truth ===\n");
        std::printf("    Uncomp Half-Res (%.0f MB VRAM):   f0=%.2f dB | f30=%.2f dB | f59=%.2f dB | Avg MAE=%.2f/255\n",
                    rowHalf.vram_total_mb, psnrHalf[0], psnrHalf[1], psnrHalf[2], rowHalf.render_mae_avg);
        std::printf("    JTC-8ch Full-4K (%.0f MB VRAM):    f0=%.2f dB | f30=%.2f dB | f59=%.2f dB | Avg MAE=%.2f/255\n",
                    rowJtc.vram_total_mb, psnrJtc[0], psnrJtc[1], psnrJtc[2], rowJtc.render_mae_avg);

        vkDestroyPipeline(vk.device, pipeChunk, nullptr); vkDestroyPipelineLayout(vk.device, plChunk, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslChunk, nullptr);
        vkDestroyPipeline(vk.device, pipeTM, nullptr); vkDestroyPipelineLayout(vk.device, plTM, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslTM, nullptr);
        vk.destroy_img(dummy4); vk.destroy_img(dummy2);
        for (int si = 0; si < 3; ++si) vk.destroy_img(imgHdr[si]);
    }

    // Cleanup shared
    vkDestroyPipeline(vk.device, pipeShadow, nullptr); vkDestroyPipelineLayout(vk.device, plShadow, nullptr);
    vkDestroyPipeline(vk.device, pipeVisMS, nullptr); vkDestroyPipelineLayout(vk.device, plVisMS, nullptr);
    vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsAlpha);
    vkDestroyDescriptorSetLayout(vk.device, dslAlpha, nullptr);
    vkDestroyFramebuffer(vk.device, fbShadow, nullptr); vkDestroyRenderPass(vk.device, rpShadow, nullptr);
    vkDestroyFramebuffer(vk.device, fbVisMS, nullptr); vkDestroyRenderPass(vk.device, rpVisMS, nullptr);
    vkDestroySampler(vk.device, sampLinear, nullptr); vkDestroySampler(vk.device, sampAniso16, nullptr);
    vkDestroySampler(vk.device, sampAniso8Clamp, nullptr); vkDestroySampler(vk.device, sampShadow, nullptr);
    vk.destroy_img(imgShadow); vk.destroy_img(imgVisMS); vk.destroy_img(imgDepthMS); vk.destroy_img(imgOut);
    for (uint32_t i = 0; i < numMats; ++i) vk.destroy_img(alphaImgs[i]);
    vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsCls);
    vkDestroyPipeline(vk.device, pipeCls, nullptr); vkDestroyPipelineLayout(vk.device, plCls, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslCls, nullptr);
    vk.destroy_img(imgVis1x); vk.destroy_buf(bufEdgeMeta); vk.destroy_buf(bufEdgePx); vk.destroy_buf(bufTriSurf);
    vk.destroy_buf(bufVerts); vk.destroy_buf(bufInds); vk.destroy_buf(bufTriMat); vk.destroy_buf(bufFrameU);

    return {rowHalf, rowJtc};
}

int main(int argc, char** argv) {
    float q_base = 0.045f;
    int num_frames = 60;
    bool run_sponza = true, run_bistro = true;
    bool compare_4k_msaa = false;
    int max_dim = 1024;
    std::string csv_path;
    RunModeFlags flags{};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--sponza-only") run_bistro = false;
        if (a == "--bistro-only") run_sponza = false;
        if (a == "--msaa4")       { flags.msaa4 = true; }
        if (a == "--jtc-only")    { flags.run_uncomp = false; flags.run_bcn = false; flags.run_direct = false; flags.run_nntc = false; flags.run_jtc = true; }
        if (a == "--bcn-only")    { flags.run_uncomp = false; flags.run_bcn = true;  flags.run_direct = false; flags.run_nntc = false; flags.run_jtc = false; }
        if (a == "--direct-only") { flags.run_uncomp = true;  flags.run_bcn = false; flags.run_direct = true;  flags.run_nntc = false; flags.run_jtc = false; }
        if (a == "--cpu-direct")  { flags.gpu_direct_enc = false; }
        if (a == "--direct-quarter") { flags.direct_quarter = true; }
        if (a == "--direct-adaptive") { flags.direct_adaptive = true; }
        if (a == "--adaptive-lambda" && i + 1 < argc) { flags.adaptive_lambda = std::stod(argv[++i]); flags.direct_adaptive = true; }
        if (a == "--nntc-default"){ flags.nntc_default = true; }
        if (a == "--nntc-only")   { flags.run_uncomp = true;  flags.run_bcn = false; flags.run_direct = false; flags.run_nntc = true;  flags.run_jtc = false; }
        if (a == "--no-direct")   { flags.run_direct = false; }
        if (a == "--no-nntc")     { flags.run_nntc = false; }
        if (a == "--no-jtc")      { flags.run_jtc = false; }
        if (a == "--skip-uncomp") { flags.run_uncomp = false; }
        if (a == "--compare-4k-msaa") { compare_4k_msaa = true; }
        if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        if (a == "--q" && i + 1 < argc) q_base = std::stof(argv[++i]);
        if (a == "--frames" && i + 1 < argc) num_frames = std::stoi(argv[++i]);
        if (a == "--max-dim" && i + 1 < argc) max_dim = std::stoi(argv[++i]);
    }
    if (csv_path.empty())
        csv_path = flags.msaa4 ? "results/scene_summary_msaa4.csv" : "results/scene_summary.csv";

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "JTC 3D Scene Bench";
    appInfo.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pdCount = 0;
    vkEnumeratePhysicalDevices(inst, &pdCount, nullptr);
    std::vector<VkPhysicalDevice> pds(pdCount);
    vkEnumeratePhysicalDevices(inst, &pdCount, pds.data());

    // Pick Discrete GPU first (GTX 1650)
    VkPhysicalDevice chosen = pds[0];
    for (auto pd : pds) {
        VkPhysicalDeviceProperties pr{};
        vkGetPhysicalDeviceProperties(pd, &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { chosen = pd; break; }
    }

    std::filesystem::create_directories("results");

    const std::string sponza_gltf = "assets/sponza/Sponza.gltf";
    const std::string bistro_gltf = "assets/bistro/bistro.gltf";
    if (run_sponza && !std::filesystem::exists(sponza_gltf)) {
        std::cout << "Skipping 'sponza' (" << sponza_gltf << " not found). "
                  << "Download with: python3 scripts/download_assets.py --sponza\n";
        run_sponza = false;
    }
    if (run_bistro && !std::filesystem::exists(bistro_gltf)) {
        std::cout << "Skipping 'bistro' (" << bistro_gltf << " not found). "
                  << "Download with: python3 scripts/download_assets.py --bistro\n";
        run_bistro = false;
    }
    if (!run_sponza && !run_bistro) {
        std::cerr << "\nNo 3D scene assets found under assets/.\n"
                  << "Optional 3D scene assets are excluded from git; fetch them with:\n"
                  << "  python3 scripts/download_assets.py --sponza   # ~51 MB\n"
                  << "  python3 scripts/download_assets.py --bistro   # ~2.1 GB\n"
                  << "  python3 scripts/download_assets.py --all      # both scenes\n"
                  << "(For asset-free synthetic PBR benchmarks, run ./jtc_bench instead.)\n";
        vkDestroyInstance(inst, nullptr);
        return 1;
    }

    std::vector<SceneSummaryRow> all_rows;
    if (compare_4k_msaa) {
        if (run_sponza) {
            auto r = run_compare_4k_msaa4(inst, chosen, "sponza", sponza_gltf, q_base, num_frames);
            all_rows.insert(all_rows.end(), r.begin(), r.end());
        }
        if (run_bistro) {
            auto r = run_compare_4k_msaa4(inst, chosen, "bistro", bistro_gltf, q_base, num_frames);
            all_rows.insert(all_rows.end(), r.begin(), r.end());
        }
        std::ofstream csv("results/msaa4_compare_summary.csv");
        csv << "scene,device,mode,vram_tex_mb,vram_lru_mb,vram_total_mb,eff_bpp,cold_frame_ms,steady_total_ms,"
            << "steady_vis_ms,steady_discover_ms,steady_decode_ms,steady_shade_ms,avg_misses_per_frame,"
            << "max_resident_tiles,render_psnr_f0,render_psnr_f30,render_psnr_f59,render_mae_avg\n";
        for (const auto& r : all_rows) {
            csv << r.scene << ",\"" << r.device << "\"," << r.mode << ","
                << r.vram_tex_mb << "," << r.vram_lru_mb << "," << r.vram_total_mb << "," << r.eff_bpp << ","
                << r.cold_frame_ms << "," << r.steady_total_ms << "," << r.steady_vis_ms << ","
                << r.steady_discover_ms << "," << r.steady_decode_ms << "," << r.steady_shade_ms << ","
                << r.avg_misses_per_frame << "," << r.max_resident_tiles << ","
                << r.render_psnr_f0 << "," << r.render_psnr_f30 << "," << r.render_psnr_f59 << "," << r.render_mae_avg << "\n";
        }
        csv.close();
        vkDestroyInstance(inst, nullptr);
        std::cout << "\nSaved results/msaa4_compare_summary.csv!\n";
        return 0;
    }

    if (run_sponza) {
        auto r = run_scene_benchmark(inst, chosen, "sponza", sponza_gltf, max_dim, q_base, num_frames, true, flags);
        all_rows.insert(all_rows.end(), r.begin(), r.end());
    }
    if (run_bistro) {
        auto r = run_scene_benchmark(inst, chosen, "bistro", bistro_gltf, max_dim, q_base, num_frames, true, flags);
        all_rows.insert(all_rows.end(), r.begin(), r.end());
    }

    std::ofstream csv(csv_path);
    csv << "scene,device,mode,vram_tex_mb,vram_lru_mb,vram_total_mb,eff_bpp,cold_frame_ms,steady_total_ms,"
        << "steady_vis_ms,steady_discover_ms,steady_decode_ms,steady_shade_ms,avg_misses_per_frame,"
        << "max_resident_tiles,render_psnr_f0,render_psnr_f30,render_psnr_f59,render_mae_avg\n";
    for (const auto& r : all_rows) {
        csv << r.scene << ",\"" << r.device << "\"," << r.mode << ","
            << r.vram_tex_mb << "," << r.vram_lru_mb << "," << r.vram_total_mb << "," << r.eff_bpp << ","
            << r.cold_frame_ms << "," << r.steady_total_ms << "," << r.steady_vis_ms << ","
            << r.steady_discover_ms << "," << r.steady_decode_ms << "," << r.steady_shade_ms << ","
            << r.avg_misses_per_frame << "," << r.max_resident_tiles << ","
            << r.render_psnr_f0 << "," << r.render_psnr_f30 << "," << r.render_psnr_f59 << "," << r.render_mae_avg << "\n";
    }
    csv.close();

    vkDestroyInstance(inst, nullptr);
    std::cout << "\nSaved " << csv_path << " and flythrough CSVs!\n";
    return 0;
}
