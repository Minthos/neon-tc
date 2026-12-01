#pragma once

#include "bcn_ref.hpp"
#include "jtc_cpu.hpp"
#include "pbr_gen.hpp"
#include "shaders.hpp"
#include "vk_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace jtc {

struct GpuBenchResults {
    std::string device_name;
    std::string device_type;
    double timestamp_period_ns = 0.0;

    double enc_cov_ms = 0.0, enc_klt_ms = 0.0, enc_mip_ms = 0.0;
    double enc_dct_pack_m2_ms = 0.0, enc_dct_pack_m1_ms = 0.0, enc_dct_pack_m0_ms = 0.0;
    double enc_total_1k_ms = 0.0, enc_total_2k_ms = 0.0;

    double gpu_enc_bpp = 0.0;
    double gpu_roundtrip_lit_psnr = 0.0, gpu_roundtrip_albedo_psnr = 0.0, gpu_roundtrip_normal_deg = 0.0;

    double dec_256_blk_ms = 0.0, dec_1024_blk_ms = 0.0, dec_4096_blk_ms = 0.0;
    double dec_16384_blk_ms = 0.0, dec_65536_blk_ms = 0.0;

    double shade_frag_direct_1tap_ms = 0.0, shade_frag_direct_4tap_ms = 0.0;
    double shade_compute_aniso4_ms = 0.0, shade_compute_aniso8_ms = 0.0, shade_compute_aniso16_ms = 0.0;
    double shade_hw_latent_16x_ms = 0.0, shade_hw_bcn_16x_ms = 0.0, shade_hw_rgba8_16x_ms = 0.0;
};

inline uint16_t float_to_f16(float value) {
    uint32_t x; std::memcpy(&x, &value, 4);
    uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x007FFFFFu;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 112;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x00001000u) >> 13));
    }
    return (exp >= 31) ? uint16_t(sign | 0x7BFFu) : uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

inline float f16_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu, out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            out = sign | ((exp + 112) << 23) | ((mant & 0x03FFu) << 13);
        }
    } else out = sign | ((exp == 31 ? 0xFFu : (exp + 112)) << 23) | (mant << 13);
    float f; std::memcpy(&f, &out, 4); return f;
}

class VkContext {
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

    struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkDeviceSize size = 0; };
    struct Img {
        VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE;
        uint32_t w = 0, h = 0, mips = 1; VkFormat fmt = VK_FORMAT_UNDEFINED;
    };
    struct Pipe { VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VkPipelineLayout layout = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE; };

    std::vector<Buf> bufs;
    std::vector<Img> imgs;
    std::vector<VkSampler> samplers;
    std::vector<Pipe> pipes;

    void init(VkInstance inst, VkPhysicalDevice pd) {
        instance = inst; phys = pd;
        vkGetPhysicalDeviceProperties(phys, &props);
        vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
        queueFamily = 0;
        for (uint32_t i = 0; i < qfCount; ++i)
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queueFamily = i; break; }

        VkPhysicalDeviceFeatures avail{}, enabled{};
        vkGetPhysicalDeviceFeatures(phys, &avail);
        enabled.samplerAnisotropy = avail.samplerAnisotropy;
        enabled.textureCompressionBC = avail.textureCompressionBC;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queueFamily; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.pEnabledFeatures = &enabled;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpci.queueFamilyIndex = queueFamily;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 64;
        VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &queryPool));

        VkDescriptorPoolSize ps[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128},  {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 128},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 128; dpci.poolSizeCount = 4; dpci.pPoolSizes = ps;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));
    }

    ~VkContext() {
        if (!device) return;
        vkDeviceWaitIdle(device);
        for (auto& p : pipes) {
            if (p.pipe) vkDestroyPipeline(device, p.pipe, nullptr);
            if (p.layout) vkDestroyPipelineLayout(device, p.layout, nullptr);
            if (p.dsl) vkDestroyDescriptorSetLayout(device, p.dsl, nullptr);
        }
        for (auto s : samplers) vkDestroySampler(device, s, nullptr);
        for (auto& im : imgs) {
            if (im.view) vkDestroyImageView(device, im.view, nullptr);
            if (im.img) vkDestroyImage(device, im.img, nullptr);
            if (im.mem) vkFreeMemory(device, im.mem, nullptr);
        }
        for (auto& b : bufs) {
            if (b.buf) vkDestroyBuffer(device, b.buf, nullptr);
            if (b.mem) vkFreeMemory(device, b.mem, nullptr);
        }
        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        if (queryPool) vkDestroyQueryPool(device, queryPool, nullptr);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        vkDestroyDevice(device, nullptr);
    }

    uint32_t find_mem(uint32_t typeBits, VkMemoryPropertyFlags req) {
        return vku::find_mem(phys, typeBits, req);
    }

    Buf create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memFlags) {
        vku::Buf vb = vku::create_buf(phys, device, size, usage, memFlags);
        Buf b{vb.buf, vb.mem, vb.size};
        bufs.push_back(b);
        return b;
    }

    Img create_image(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, uint32_t mips = 1) {
        vku::Img vi = vku::create_img(phys, device, w, h, fmt, usage, mips, VK_IMAGE_ASPECT_COLOR_BIT);
        Img im{vi.img, vi.mem, vi.view, vi.w, vi.h, vi.mips, vi.fmt};
        imgs.push_back(im);
        return im;
    }

    VkSampler create_sampler(bool aniso, float maxAniso = 16.0f) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
        sci.maxAnisotropy = aniso ? std::min(maxAniso, props.limits.maxSamplerAnisotropy) : 1.0f;
        sci.maxLod = 16.0f;
        VkSampler s; VK_CHECK(vkCreateSampler(device, &sci, nullptr, &s));
        samplers.push_back(s);
        return s;
    }

    Pipe create_compute_pipeline(const char* glslSrc,
                                 const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                 uint32_t pushConstBytes = 0) {
        vku::CompPipe cp = vku::create_compute_pipe(device, glslSrc, "shader.comp", bindings, pushConstBytes);
        Pipe p{cp.dsl, cp.pl, cp.pipe};
        pipes.push_back(p);
        return p;
    }

    VkDescriptorSet alloc_ds(VkDescriptorSetLayout dsl) { return vku::alloc_ds(device, descPool, dsl); }

    VkCommandBuffer begin_cmd() {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cmdPool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cmd; VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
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

    static void img_barrier(VkCommandBuffer cmd, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                            VkAccessFlags srcA, VkAccessFlags dstA, uint32_t mips = 1) {
        vku::barrier_img(cmd, img, oldL, newL, srcA, dstA,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, mips);
    }

    static void compute_barrier(VkCommandBuffer cmd) {
        vku::barrier_comp(cmd, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }

    void upload_buffer(const Buf& dst, const void* data, VkDeviceSize size) {
        Buf stg = create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vku::upload_host_buf(device, {stg.buf, stg.mem, stg.size}, data, size);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy cp{0, 0, size};
        vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &cp);
        end_submit_wait(cmd);
    }

    void download_buffer(const Buf& src, void* dst, VkDeviceSize size) {
        Buf stg = create_buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy cp{0, 0, size};
        vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &cp);
        end_submit_wait(cmd);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, size, 0, &p));
        std::memcpy(dst, p, size);
        vkUnmapMemory(device, stg.mem);
    }

    void upload_image_mip(const Img& im, uint32_t mip, uint32_t w, uint32_t h,
                          const void* data, VkDeviceSize bytes, VkImageLayout finalLayout) {
        Buf stg = create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vku::upload_host_buf(device, {stg.buf, stg.mem, stg.size}, data, bytes);
        VkCommandBuffer cmd = begin_cmd();
        vku::barrier_img(cmd, im.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, 1, mip);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
        reg.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cmd, stg.buf, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        vku::barrier_img(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, 1, mip);
        end_submit_wait(cmd);
    }

    void download_image(const Img& im, VkImageLayout curLayout, void* dst, VkDeviceSize bytes) {
        Buf stg = create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer cmd = begin_cmd();
        img_barrier(cmd, im.img, curLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, 1);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {im.w, im.h, 1};
        vkCmdCopyImageToBuffer(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.buf, 1, &reg);
        img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curLayout,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, 1);
        end_submit_wait(cmd);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, bytes, 0, &p));
        std::memcpy(dst, p, bytes);
        vkUnmapMemory(device, stg.mem);
    }

    template <typename Fn>
    double time_gpu_ms(int warmup, int iters, Fn&& record) {
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < warmup + iters; ++i) {
            VkCommandBuffer cmd = begin_cmd();
            vkCmdResetQueryPool(cmd, queryPool, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
            record(cmd);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);
            end_submit_wait(cmd);
            if (i >= warmup) {
                uint64_t ts[2] = {};
                VK_CHECK(vkGetQueryPoolResults(device, queryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                samples.push_back(double(ts[1] - ts[0]) * double(props.limits.timestampPeriod) * 1e-6);
            }
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }
};

struct KLTUniformGPU {
    float meanLo[4], meanHi[4], weightLo[4], weightHi[4], fwdLo[8][4], fwdHi[8][4];
    int width, height, numLatents, pad;
};
struct ShadeUniformGPU {
    float meanLo[4], meanHi[4], invWeightLo[4], invWeightHi[4], invMat[8][4];
    int screenW, screenH, texW, texH;
    float qBase, qSlope;
    int tapsMode, pad;
};
struct AnisoUniformGPU {
    float meanLo[4], meanHi[4], invWeightLo[4], invWeightHi[4], invMat[8][4];
    int screenW, screenH, texW, texH, maxAniso, usePageTbl, pad0, pad1;
};

inline std::vector<GpuBenchResults> run_vulkan_benchmarks(const PBRTexture& pbr1k,
                                                          const PBRTexture& pbr2k,
                                                          float q_base, float q_slope,
                                                          bool save_1080p_previews) {
    std::vector<GpuBenchResults> all_results;
    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "JTC Bench"; appInfo.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pdCount = 0;
    vkEnumeratePhysicalDevices(inst, &pdCount, nullptr);
    std::vector<VkPhysicalDevice> pds(pdCount), targets;
    vkEnumeratePhysicalDevices(inst, &pdCount, pds.data());
    for (auto pd : pds) {
        VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(pd, &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) targets.push_back(pd);
    }
    if (targets.empty() && !pds.empty()) targets.push_back(pds[0]);

    KLTTransform klt = fit_klt(pbr1k, 4, true);
    BCnEncoded bcn = compress_bcn_baselines(pbr1k);
    bool saved_preview_once = false;

    auto mkB = [](std::initializer_list<VkDescriptorType> ts) {
        std::vector<VkDescriptorSetLayoutBinding> v;
        uint32_t b = 0;
        for (auto t : ts) v.push_back({b++, t, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        return v;
    };
    constexpr auto SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    constexpr auto CS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    constexpr auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr auto UB = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;

    for (auto pd : targets) {
        VkContext vk;
        vk.init(inst, pd);

        GpuBenchResults res;
        res.device_name = vk.props.deviceName;
        res.device_type = (vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? "Discrete GPU" :
                          (vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? "Integrated GPU" : "CPU";
        res.timestamp_period_ns = vk.props.limits.timestampPeriod;
        std::cout << "\n=== Running Vulkan GPU Benchmark on: " << res.device_name << " (" << res.device_type << ") ===\n";

        auto pCov         = vk.create_compute_pipeline(SHADER_COV_REDUCE,        mkB({SI, SI, SB}), 16);
        auto pKlt         = vk.create_compute_pipeline(SHADER_KLT_PROJECT,       mkB({SI, SI, SI, SI, UB}), 0);
        auto pDown        = vk.create_compute_pipeline(SHADER_DOWNSAMPLE,        mkB({SI, SI}), 8);
        auto pEnc         = vk.create_compute_pipeline(SHADER_JTC_ENCODE,        mkB({SI, CS, SI, SB, SB, SB}), 20);
        auto pDec         = vk.create_compute_pipeline(SHADER_JTC_DECODE_BLOCK,  mkB({CS, SI, SB, SB, SB}), 28);
        auto pFragDirect  = vk.create_compute_pipeline(SHADER_FRAG_DIRECT_SHADE, mkB({CS, SB, SB, SI, UB}), 0);
        auto pAnisoLatent = vk.create_compute_pipeline(SHADER_ANISO_LATENT_SHADE,mkB({SI, CS, SB, SI, UB, CS}), 0);
        auto pHwTmu       = vk.create_compute_pipeline(SHADER_HW_TMU_SHADE,      mkB({CS, CS, CS, SI}), 8);

        VkSampler sampLinear = vk.create_sampler(false), sampAniso16 = vk.create_sampler(true, 16.0f);
        VkContext::Img dummyLat = vk.create_image(8, 8, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        VkContext::Img latCache = vk.create_image(1024, 1024, VK_FORMAT_R16G16B16A16_SFLOAT,
                                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, dummyLat.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            VkContext::img_barrier(cmd, latCache.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        auto upload_pbr_f16 = [&](const PBRTexture& tex, VkContext::Img& imLo, VkContext::Img& imHi) {
            size_t n = size_t(tex.width) * tex.height;
            std::vector<uint16_t> lo(n * 4), hi(n * 4);
            for (size_t i = 0; i < n; ++i)
                for (int c = 0; c < 4; ++c) {
                    lo[i * 4 + c] = float_to_f16(tex.ch[c][i]);
                    hi[i * 4 + c] = float_to_f16(tex.ch[c + 4][i]);
                }
            auto u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            imLo = vk.create_image(tex.width, tex.height, VK_FORMAT_R16G16B16A16_SFLOAT, u);
            imHi = vk.create_image(tex.width, tex.height, VK_FORMAT_R16G16B16A16_SFLOAT, u);
            vk.upload_image_mip(imLo, 0, tex.width, tex.height, lo.data(), lo.size() * 2, VK_IMAGE_LAYOUT_GENERAL);
            vk.upload_image_mip(imHi, 0, tex.width, tex.height, hi.data(), hi.size() * 2, VK_IMAGE_LAYOUT_GENERAL);
        };

        auto fillInvKlt = [&](auto& u, int sw, int sh) {
            for (int i = 0; i < 4; ++i) {
                u.meanLo[i] = klt.mean[i]; u.meanHi[i] = klt.mean[i + 4];
                u.invWeightLo[i] = 1.0f / klt.weights[i]; u.invWeightHi[i] = 1.0f / klt.weights[i + 4];
            }
            for (int c = 0; c < 8; ++c) for (int k = 0; k < 4; ++k) u.invMat[c][k] = klt.inv[c][k];
            u.screenW = sw; u.screenH = sh; u.texW = 1024; u.texH = 1024;
        };

        KLTUniformGPU kltU{};
        for (int i = 0; i < 4; ++i) {
            kltU.meanLo[i] = klt.mean[i]; kltU.meanHi[i] = klt.mean[i + 4];
            kltU.weightLo[i] = klt.weights[i]; kltU.weightHi[i] = klt.weights[i + 4];
        }
        for (int k = 0; k < 8; ++k)
            for (int c = 0; c < 4; ++c) { kltU.fwdLo[k][c] = klt.fwd[k][c]; kltU.fwdHi[k][c] = klt.fwd[k][c + 4]; }
        kltU.numLatents = 4;

        // Shared 1k / 2k full GPU encode pipeline runner
        struct EncOut {
            VkContext::Img latRec[4];
            VkContext::Buf dirBuf[3], payBuf[3];
            uint32_t mipWords[3] = {};
            double covMs = 0, kltMs = 0, mipMs = 0, encMipMs[3] = {};
        };
        auto runEncode = [&](const PBRTexture& tex, int warm, int iters, bool readbackWords) -> EncOut {
            EncOut out{};
            uint32_t dim = tex.width;
            VkContext::Img pLo, pHi, latGt[4];
            upload_pbr_f16(tex, pLo, pHi);
            VkImageUsageFlags imgU = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | (readbackWords ? uint32_t(VK_IMAGE_USAGE_TRANSFER_SRC_BIT) : 0u);
            for (int L = 0; L < 4; ++L) {
                latGt[L]      = vk.create_image(dim >> L, dim >> L, VK_FORMAT_R16G16B16A16_SFLOAT, imgU);
                out.latRec[L] = vk.create_image(dim >> L, dim >> L, VK_FORMAT_R16G16B16A16_SFLOAT, imgU);
            }
            {
                VkCommandBuffer cmd = vk.begin_cmd();
                for (int L = 0; L < 4; ++L) {
                    VkContext::img_barrier(cmd, latGt[L].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
                    VkContext::img_barrier(cmd, out.latRec[L].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
                }
                vk.end_submit_wait(cmd);
            }

            uint32_t covG = dim / 32;
            auto covPartials = vk.create_buffer(size_t(covG) * covG * 44 * sizeof(float),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkDescriptorSet dsCov = vk.alloc_ds(pCov.dsl);
            {
                VkDescriptorImageInfo i0{VK_NULL_HANDLE, pLo.view, VK_IMAGE_LAYOUT_GENERAL}, i1{VK_NULL_HANDLE, pHi.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo b2{covPartials.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w[] = {vku::w_img(dsCov, 0, SI, &i0), vku::w_img(dsCov, 1, SI, &i1), vku::w_buf(dsCov, 2, SB, &b2)};
                vkUpdateDescriptorSets(vk.device, 3, w, 0, nullptr);
            }
            out.covMs = vk.time_gpu_ms(warm, iters, [&](VkCommandBuffer c) {
                struct { int w, h, s, p; } pc{int(dim), int(dim), 4, 0};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pCov.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pCov.layout, 0, 1, &dsCov, 0, nullptr);
                vkCmdPushConstants(c, pCov.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, covG, covG, 1);
            });

            KLTUniformGPU ku = kltU; ku.width = int(dim); ku.height = int(dim);
            auto bufKU = vk.create_buffer(sizeof(ku), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_buffer(bufKU, &ku, sizeof(ku));
            VkDescriptorSet dsKlt = vk.alloc_ds(pKlt.dsl);
            {
                VkDescriptorImageInfo i0{VK_NULL_HANDLE, pLo.view, VK_IMAGE_LAYOUT_GENERAL}, i1{VK_NULL_HANDLE, pHi.view, VK_IMAGE_LAYOUT_GENERAL},
                                      i2{VK_NULL_HANDLE, latGt[0].view, VK_IMAGE_LAYOUT_GENERAL}, i3{VK_NULL_HANDLE, dummyLat.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo b4{bufKU.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w[] = {vku::w_img(dsKlt, 0, SI, &i0), vku::w_img(dsKlt, 1, SI, &i1),
                                            vku::w_img(dsKlt, 2, SI, &i2), vku::w_img(dsKlt, 3, SI, &i3), vku::w_buf(dsKlt, 4, UB, &b4)};
                vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
            }
            out.kltMs = vk.time_gpu_ms(warm, iters, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pKlt.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pKlt.layout, 0, 1, &dsKlt, 0, nullptr);
                vkCmdDispatch(c, dim / 16, dim / 16, 1);
            });

            VkDescriptorSet dsDown[3];
            for (int L = 0; L < 3; ++L) {
                dsDown[L] = vk.alloc_ds(pDown.dsl);
                VkDescriptorImageInfo i0{VK_NULL_HANDLE, latGt[L].view, VK_IMAGE_LAYOUT_GENERAL},
                                      i1{VK_NULL_HANDLE, (L == 2) ? out.latRec[3].view : latGt[L + 1].view, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet w[] = {vku::w_img(dsDown[L], 0, SI, &i0), vku::w_img(dsDown[L], 1, SI, &i1)};
                vkUpdateDescriptorSets(vk.device, 2, w, 0, nullptr);
            }
            out.mipMs = vk.time_gpu_ms(warm, iters, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDown.pipe);
                for (int L = 0; L < 3; ++L) {
                    int dw = int(dim >> (L + 1));
                    struct { int w, h; } pc{dw, dw};
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDown.layout, 0, 1, &dsDown[L], 0, nullptr);
                    vkCmdPushConstants(c, pDown.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(c, (dw + 15) / 16, (dw + 15) / 16, 1);
                    VkContext::compute_barrier(c);
                }
            });

            for (int L = 2; L >= 0; --L) {
                uint32_t w = dim >> L, bx = w / 8;
                VkBufferUsageFlags bufU = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | (readbackWords ? uint32_t(VK_BUFFER_USAGE_TRANSFER_SRC_BIT) : 0u);
                out.dirBuf[L] = vk.create_buffer(size_t(bx) * bx * 4, bufU, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                out.payBuf[L] = vk.create_buffer(size_t(bx) * bx * 64 * 4, bufU, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                auto curBuf   = vk.create_buffer(4, bufU | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                VkDescriptorSet dsE = vk.alloc_ds(pEnc.dsl);
                VkDescriptorImageInfo i0{VK_NULL_HANDLE, latGt[L].view, VK_IMAGE_LAYOUT_GENERAL},
                                      i1{sampLinear, out.latRec[L + 1].view, VK_IMAGE_LAYOUT_GENERAL},
                                      i2{VK_NULL_HANDLE, out.latRec[L].view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo b3{out.dirBuf[L].buf, 0, VK_WHOLE_SIZE}, b4{out.payBuf[L].buf, 0, VK_WHOLE_SIZE}, b5{curBuf.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet wds[] = {vku::w_img(dsE, 0, SI, &i0), vku::w_img(dsE, 1, CS, &i1), vku::w_img(dsE, 2, SI, &i2),
                                              vku::w_buf(dsE, 3, SB, &b3), vku::w_buf(dsE, 4, SB, &b4), vku::w_buf(dsE, 5, SB, &b5)};
                vkUpdateDescriptorSets(vk.device, 6, wds, 0, nullptr);
                float mipQ = q_base * (L == 0 ? 1.0f : (L == 1 ? 0.85f : 0.72f));
                out.encMipMs[L] = vk.time_gpu_ms(warm > 2 ? 3 : warm, iters > 10 ? 15 : iters, [&](VkCommandBuffer c) {
                    vkCmdFillBuffer(c, curBuf.buf, 0, 4, 0u);
                    VkContext::compute_barrier(c);
                    struct { int w, h, lap; float qb, qs; } pc{int(w), int(w), 1, mipQ, q_slope};
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pEnc.pipe);
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pEnc.layout, 0, 1, &dsE, 0, nullptr);
                    vkCmdPushConstants(c, pEnc.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(c, bx, bx, 1);
                });
                if (readbackWords) vk.download_buffer(curBuf, &out.mipWords[L], 4);
            }
            return out;
        };

        // A. 1024x1024 Encode
        EncOut e1k = runEncode(pbr1k, 4, 20, true);
        res.enc_cov_ms = e1k.covMs; res.enc_klt_ms = e1k.kltMs; res.enc_mip_ms = e1k.mipMs;
        res.enc_dct_pack_m2_ms = e1k.encMipMs[2]; res.enc_dct_pack_m1_ms = e1k.encMipMs[1]; res.enc_dct_pack_m0_ms = e1k.encMipMs[0];
        res.enc_total_1k_ms = e1k.covMs + e1k.kltMs + e1k.mipMs + e1k.encMipMs[2] + e1k.encMipMs[1] + e1k.encMipMs[0];

        uint64_t total_pay_bits = (uint64_t(e1k.mipWords[0]) + e1k.mipWords[1] + e1k.mipWords[2]) * 32ull;
        uint64_t total_dir_bits = (128ull * 128 + 64ull * 64 + 32ull * 32) * 32ull;
        res.gpu_enc_bpp = (double(total_pay_bits + total_dir_bits) + double(128ull * 128 * 4 * 8) * (4.0 / 3.0) + 4096.0) / (1024.0 * 1024.0);

        // B. Decode Pass 1 Benchmark
        std::vector<uint32_t> activeList(16384);
        for (uint32_t i = 0; i < 16384; ++i) activeList[i] = ((i >> 7u) << 16u) | (i & 127u);
        auto bufActive = vk.create_buffer(activeList.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buffer(bufActive, activeList.data(), activeList.size() * 4);

        auto bindDec = [&](VkImageView parentV, VkImageView dstV, VkBuffer dirB, VkBuffer payB) {
            VkDescriptorSet ds = vk.alloc_ds(pDec.dsl);
            VkDescriptorImageInfo i0{sampLinear, parentV, VK_IMAGE_LAYOUT_GENERAL}, i1{VK_NULL_HANDLE, dstV, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b2{dirB, 0, VK_WHOLE_SIZE}, b3{payB, 0, VK_WHOLE_SIZE}, b4{bufActive.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[] = {vku::w_img(ds, 0, CS, &i0), vku::w_img(ds, 1, SI, &i1),
                                        vku::w_buf(ds, 2, SB, &b2), vku::w_buf(ds, 3, SB, &b3), vku::w_buf(ds, 4, SB, &b4)};
            vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
            return ds;
        };
        VkDescriptorSet dsDec0 = bindDec(e1k.latRec[1].view, latCache.view, e1k.dirBuf[0].buf, e1k.payBuf[0].buf);
        auto bench_dec_n = [&](uint32_t nBlocks) {
            return vk.time_gpu_ms(4, 25, [&](VkCommandBuffer c) {
                struct { int w, h, bx, lap; float qb, qs; int useList; } pc{1024, 1024, 128, 1, q_base, q_slope, 1};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.layout, 0, 1, &dsDec0, 0, nullptr);
                vkCmdPushConstants(c, pDec.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, nBlocks, 1, 1);
            });
        };
        res.dec_256_blk_ms = bench_dec_n(256); res.dec_1024_blk_ms = bench_dec_n(1024);
        res.dec_4096_blk_ms = bench_dec_n(4096); res.dec_16384_blk_ms = bench_dec_n(16384);

        {
            std::vector<uint16_t> raw(1024 * 1024 * 4);
            vk.download_image(latCache, VK_IMAGE_LAYOUT_GENERAL, raw.data(), raw.size() * 2);
            LatentImage gpuLat; gpuLat.resize(1024, 1024, 4);
            for (size_t i = 0; i < 1024 * 1024; ++i)
                for (int c = 0; c < 4; ++c) gpuLat.ch[c][i] = f16_to_float(raw[i * 4 + c]);
            QualityMetrics qm = evaluate_quality(pbr1k, expand_from_latent(gpuLat, klt, "gpu_roundtrip"));
            res.gpu_roundtrip_lit_psnr = qm.lit_pbr_psnr;
            res.gpu_roundtrip_albedo_psnr = qm.albedo_psnr;
            res.gpu_roundtrip_normal_deg = qm.normal_deg_mean;
        }

        // C. 2048x2048 Encode + Full Decode Scaling
        {
            EncOut e2k = runEncode(pbr2k, 2, 10, false);
            res.enc_total_2k_ms = e2k.covMs + e2k.kltMs + e2k.mipMs + e2k.encMipMs[2] + e2k.encMipMs[1] + e2k.encMipMs[0];
            VkDescriptorSet dsDec2k = bindDec(e2k.latRec[1].view, e2k.latRec[0].view, e2k.dirBuf[0].buf, e2k.payBuf[0].buf);
            res.dec_65536_blk_ms = vk.time_gpu_ms(2, 10, [&](VkCommandBuffer c) {
                struct { int w, h, bx, lap; float qb, qs; int useList; } pc{2048, 2048, 256, 1, q_base, q_slope, 0};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.layout, 0, 1, &dsDec2k, 0, nullptr);
                vkCmdPushConstants(c, pDec.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, 256, 256, 1);
            });
        }

        // D. 1920x1080 Screen-Space Shading & Filtering Benchmarks
        const int SW = 1920, SH = 1080;
        VkContext::Img imgScreen = vk.create_image(SW, SH, VK_FORMAT_R8G8B8A8_UNORM,
                                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgScreen.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }
        auto saveScreen = [&](const char* path) {
            std::vector<uint8_t> rgba(SW * SH * 4);
            vk.download_image(imgScreen, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
            vku::write_ppm_rgba(path, SW, SH, rgba);
        };

        ShadeUniformGPU spU{}; fillInvKlt(spU, SW, SH); spU.qBase = q_base; spU.qSlope = q_slope; spU.tapsMode = 1;
        auto bufSpU = vk.create_buffer(sizeof(spU), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buffer(bufSpU, &spU, sizeof(spU));
        VkDescriptorSet dsFrag = vk.alloc_ds(pFragDirect.dsl);
        {
            VkDescriptorImageInfo i0{sampLinear, e1k.latRec[1].view, VK_IMAGE_LAYOUT_GENERAL}, i3{VK_NULL_HANDLE, imgScreen.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b1{e1k.dirBuf[0].buf, 0, VK_WHOLE_SIZE}, b2{e1k.payBuf[0].buf, 0, VK_WHOLE_SIZE}, b4{bufSpU.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[] = {vku::w_img(dsFrag, 0, CS, &i0), vku::w_buf(dsFrag, 1, SB, &b1),
                                        vku::w_buf(dsFrag, 2, SB, &b2), vku::w_img(dsFrag, 3, SI, &i3), vku::w_buf(dsFrag, 4, UB, &b4)};
            vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
        }
        auto runFrag = [&](int taps, int iters) {
            spU.tapsMode = taps; vk.upload_buffer(bufSpU, &spU, sizeof(spU));
            return vk.time_gpu_ms(2, iters, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pFragDirect.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pFragDirect.layout, 0, 1, &dsFrag, 0, nullptr);
                vkCmdDispatch(c, (SW + 15) / 16, (SH + 15) / 16, 1);
            });
        };
        res.shade_frag_direct_1tap_ms = runFrag(1, 10);
        res.shade_frag_direct_4tap_ms = runFrag(4, 8);

        std::vector<uint32_t> pageTbl(128 * 128);
        for (uint32_t by = 0; by < 128; ++by) for (uint32_t bx = 0; bx < 128; ++bx) pageTbl[by * 128 + bx] = (by << 16u) | bx;
        auto bufPT = vk.create_buffer(pageTbl.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buffer(bufPT, pageTbl.data(), pageTbl.size() * 4);

        VkContext::Img latHwMip = vk.create_image(1024, 1024, VK_FORMAT_R16G16B16A16_SFLOAT,
                                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 10);
        {
            LatentImage cur = project_to_latent(pbr1k, klt);
            for (uint32_t m = 0; m < 10; ++m) {
                size_t n = size_t(cur.width) * cur.height;
                std::vector<uint16_t> f16(n * 4);
                for (size_t i = 0; i < n; ++i) for (int c = 0; c < 4; ++c) f16[i * 4 + c] = float_to_f16(cur.ch[c][i]);
                vk.upload_image_mip(latHwMip, m, cur.width, cur.height, f16.data(), f16.size() * 2, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                if (m + 1 < 10) cur = downsample_latent(cur);
            }
        }

        AnisoUniformGPU apU{}; fillInvKlt(apU, SW, SH); apU.maxAniso = 16; apU.usePageTbl = 1;
        auto bufApU = vk.create_buffer(sizeof(apU), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDescriptorSet dsAniso = vk.alloc_ds(pAnisoLatent.dsl);
        {
            VkDescriptorImageInfo i0{VK_NULL_HANDLE, latCache.view, VK_IMAGE_LAYOUT_GENERAL},
                                  i1{sampAniso16, e1k.latRec[3].view, VK_IMAGE_LAYOUT_GENERAL},
                                  i3{VK_NULL_HANDLE, imgScreen.view, VK_IMAGE_LAYOUT_GENERAL},
                                  i5{sampAniso16, latHwMip.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo b2{bufPT.buf, 0, VK_WHOLE_SIZE}, b4{bufApU.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[] = {vku::w_img(dsAniso, 0, SI, &i0), vku::w_img(dsAniso, 1, CS, &i1),
                                        vku::w_buf(dsAniso, 2, SB, &b2), vku::w_img(dsAniso, 3, SI, &i3),
                                        vku::w_buf(dsAniso, 4, UB, &b4), vku::w_img(dsAniso, 5, CS, &i5)};
            vkUpdateDescriptorSets(vk.device, 6, w, 0, nullptr);
        }
        auto bench_aniso = [&](int maxA, int mode) {
            apU.maxAniso = maxA; apU.usePageTbl = mode;
            vk.upload_buffer(bufApU, &apU, sizeof(apU));
            return vk.time_gpu_ms(3, 15, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pAnisoLatent.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pAnisoLatent.layout, 0, 1, &dsAniso, 0, nullptr);
                vkCmdDispatch(c, (SW + 15) / 16, (SH + 15) / 16, 1);
            });
        };
        res.shade_compute_aniso4_ms = bench_aniso(4, 1);
        res.shade_compute_aniso8_ms = bench_aniso(8, 1);
        res.shade_compute_aniso16_ms = bench_aniso(16, 1);
        if (save_1080p_previews && !saved_preview_once) saveScreen("results/plane_jtc_aniso16.ppm");
        res.shade_hw_latent_16x_ms = bench_aniso(16, 2);

        auto benchHwTmu = [&](VkImageView v0, VkImageView v1, VkImageView v2) {
            VkDescriptorSet ds = vk.alloc_ds(pHwTmu.dsl);
            VkDescriptorImageInfo i0{sampAniso16, v0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                  i1{sampAniso16, v1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                  i2{sampAniso16, v2, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                  i3{VK_NULL_HANDLE, imgScreen.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[] = {vku::w_img(ds, 0, CS, &i0), vku::w_img(ds, 1, CS, &i1),
                                        vku::w_img(ds, 2, CS, &i2), vku::w_img(ds, 3, SI, &i3)};
            vkUpdateDescriptorSets(vk.device, 4, w, 0, nullptr);
            return vk.time_gpu_ms(3, 15, [&](VkCommandBuffer c) {
                struct { int w, h; } pc{SW, SH};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pHwTmu.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pHwTmu.layout, 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(c, pHwTmu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, (SW + 15) / 16, (SH + 15) / 16, 1);
            });
        };

        // 3. Hardware TMU Baseline: RGBA8/RG8/RGBA8
        auto sampU = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkContext::Img hwAlb = vk.create_image(1024, 1024, VK_FORMAT_R8G8B8A8_UNORM, sampU, 10);
        VkContext::Img hwNrm = vk.create_image(1024, 1024, VK_FORMAT_R8G8_UNORM, sampU, 10);
        VkContext::Img hwOrm = vk.create_image(1024, 1024, VK_FORMAT_R8G8B8A8_UNORM, sampU, 10);
        {
            PBRTexture cur = pbr1k;
            auto u8 = [](float x) { return uint8_t(clampf(x, 0, 1) * 255.0f + 0.5f); };
            for (uint32_t m = 0; m < 10; ++m) {
                size_t n = size_t(cur.width) * cur.height;
                std::vector<uint8_t> a(n * 4), nr(n * 2), o(n * 4);
                for (size_t i = 0; i < n; ++i) {
                    a[i*4+0] = u8(cur.ch[0][i]); a[i*4+1] = u8(cur.ch[1][i]); a[i*4+2] = u8(cur.ch[2][i]); a[i*4+3] = 255;
                    nr[i*2+0] = u8(cur.ch[3][i]*0.5f+0.5f); nr[i*2+1] = u8(cur.ch[4][i]*0.5f+0.5f);
                    o[i*4+0] = u8(cur.ch[7][i]); o[i*4+1] = u8(cur.ch[5][i]); o[i*4+2] = u8(cur.ch[6][i]); o[i*4+3] = 255;
                }
                vk.upload_image_mip(hwAlb, m, cur.width, cur.height, a.data(), a.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_image_mip(hwNrm, m, cur.width, cur.height, nr.data(), nr.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_image_mip(hwOrm, m, cur.width, cur.height, o.data(), o.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                if (m + 1 < 10) cur = downsample_pbr(cur);
            }
        }
        res.shade_hw_rgba8_16x_ms = benchHwTmu(hwAlb.view, hwNrm.view, hwOrm.view);
        if (save_1080p_previews && !saved_preview_once) { saveScreen("results/plane_hw_rgba8_aniso16.ppm"); saved_preview_once = true; }

        // 4. Hardware TMU Baseline: BC1 + BC5 + BC1
        VkContext::Img bcAlb = vk.create_image(1024, 1024, VK_FORMAT_BC1_RGB_UNORM_BLOCK, sampU, 9);
        VkContext::Img bcNrm = vk.create_image(1024, 1024, VK_FORMAT_BC5_UNORM_BLOCK, sampU, 9);
        VkContext::Img bcOrm = vk.create_image(1024, 1024, VK_FORMAT_BC1_RGB_UNORM_BLOCK, sampU, 9);
        {
            PBRTexture cur = pbr1k;
            for (uint32_t m = 0; m < 9; ++m) {
                BCnEncoded bm = (m == 0) ? bcn : compress_bcn_baselines(cur);
                vk.upload_image_mip(bcAlb, m, cur.width, cur.height, bm.albedo_bc1.data(), bm.albedo_bc1.size() * sizeof(BC1Block), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_image_mip(bcNrm, m, cur.width, cur.height, bm.normal_bc5.data(), bm.normal_bc5.size() * sizeof(BC4Block), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_image_mip(bcOrm, m, cur.width, cur.height, bm.orm_bc1.data(),    bm.orm_bc1.size() * sizeof(BC1Block), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                if (m + 1 < 9) cur = downsample_pbr(cur);
            }
        }
        res.shade_hw_bcn_16x_ms = benchHwTmu(bcAlb.view, bcNrm.view, bcOrm.view);
        all_results.push_back(res);
    }

    vkDestroyInstance(inst, nullptr);
    return all_results;
}

} // namespace jtc
