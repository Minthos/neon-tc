#pragma once

#include "bcn_ref.hpp"
#include "jtc_cpu.hpp"
#include "pbr_gen.hpp"
#include "shaders.hpp"

#include <shaderc/shaderc.hpp>
#include <vulkan/vulkan.h>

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

#define VK_CHECK(call)                                                                 \
    do {                                                                               \
        VkResult _r = (call);                                                          \
        if (_r != VK_SUCCESS) {                                                        \
            throw std::runtime_error(std::string("Vulkan error ") + std::to_string(_r) \
                                     + " at " #call);                                  \
        }                                                                              \
    } while (0)

struct GpuBenchResults {
    std::string device_name;
    std::string device_type;
    double timestamp_period_ns = 0.0;

    // Encode breakdown (1024x1024x8ch -> 4ch latent, full mip chain)
    double enc_cov_ms = 0.0;
    double enc_klt_ms = 0.0;
    double enc_mip_ms = 0.0;
    double enc_dct_pack_m2_ms = 0.0;
    double enc_dct_pack_m1_ms = 0.0;
    double enc_dct_pack_m0_ms = 0.0;
    double enc_total_1k_ms = 0.0;
    double enc_total_2k_ms = 0.0;

    // Verified GPU-encoded bpp & roundtrip PSNR
    double gpu_enc_bpp = 0.0;
    double gpu_roundtrip_lit_psnr = 0.0;
    double gpu_roundtrip_albedo_psnr = 0.0;
    double gpu_roundtrip_normal_deg = 0.0;

    // Decode Pass 1 (Variable-rate block decode -> latent tile cache)
    double dec_256_blk_ms = 0.0;   // LRU steady-state (~1.5% misses)
    double dec_1024_blk_ms = 0.0;  // Heavy pan (~6% misses)
    double dec_4096_blk_ms = 0.0;  // Per-frame scratch (25% of 1024^2)
    double dec_16384_blk_ms = 0.0; // Full 1024x1024 mip 0 (16,384 blocks)
    double dec_65536_blk_ms = 0.0; // Full 2048x2048 mip 0 (65,536 blocks)

    // 1920x1080 Shading & Filtering Pass 2 comparisons (grazed perspective plane)
    double shade_frag_direct_1tap_ms = 0.0;
    double shade_frag_direct_4tap_ms = 0.0;
    double shade_compute_aniso4_ms = 0.0;
    double shade_compute_aniso8_ms = 0.0;
    double shade_compute_aniso16_ms = 0.0;
    double shade_hw_latent_16x_ms = 0.0;
    double shade_hw_bcn_16x_ms = 0.0;
    double shade_hw_rgba8_16x_ms = 0.0;
};

// Simple IEEE float -> fp16 converter for uploading RGBA16F images
inline uint16_t float_to_f16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return uint16_t(sign | 0x7BFFu);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

inline float f16_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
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
    struct Pipe {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
    };

    std::vector<Buf> bufs;
    std::vector<Img> imgs;
    std::vector<VkSampler> samplers;
    std::vector<Pipe> pipes;

    void init(VkInstance inst, VkPhysicalDevice pd) {
        instance = inst;
        phys = pd;
        vkGetPhysicalDeviceProperties(phys, &props);
        vkGetPhysicalDeviceMemoryProperties(phys, &memProps);

        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
        queueFamily = 0;
        for (uint32_t i = 0; i < qfCount; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queueFamily = i;
                break;
            }
        }

        VkPhysicalDeviceFeatures availFeats{};
        vkGetPhysicalDeviceFeatures(phys, &availFeats);
        VkPhysicalDeviceFeatures enabledFeats{};
        enabledFeats.samplerAnisotropy = availFeats.samplerAnisotropy;
        enabledFeats.textureCompressionBC = availFeats.textureCompressionBC;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &enabledFeats;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queueFamily;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 64;
        VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &queryPool));

        VkDescriptorPoolSize poolSizes[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 128},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 128;
        dpci.poolSizeCount = 4;
        dpci.pPoolSizes = poolSizes;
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
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & req) == req))
                return i;
        }
        throw std::runtime_error("No matching Vulkan memory type");
    }

    Buf create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memFlags) {
        Buf b{};
        b.size = size;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &b.buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, b.buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, memFlags);
        VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(device, b.buf, b.mem, 0));
        bufs.push_back(b);
        return b;
    }

    Img create_image(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, uint32_t mips = 1) {
        Img im{};
        im.w = w; im.h = h; im.mips = mips; im.fmt = fmt;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1};
        ici.mipLevels = mips;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(device, &ici, nullptr, &im.img));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device, im.img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &im.mem));
        VK_CHECK(vkBindImageMemory(device, im.img, im.mem, 0));

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = im.img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        VK_CHECK(vkCreateImageView(device, &ivci, nullptr, &im.view));
        imgs.push_back(im);
        return im;
    }

    VkSampler create_sampler(bool aniso, float maxAniso = 16.0f) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
        sci.maxAnisotropy = aniso ? std::min(maxAniso, props.limits.maxSamplerAnisotropy) : 1.0f;
        sci.maxLod = 16.0f;
        VkSampler s;
        VK_CHECK(vkCreateSampler(device, &sci, nullptr, &s));
        samplers.push_back(s);
        return s;
    }

    Pipe create_compute_pipeline(const char* glslSrc,
                                 const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                 uint32_t pushConstBytes = 0) {
        shaderc::Compiler compiler;
        shaderc::CompileOptions opts;
        opts.SetOptimizationLevel(shaderc_optimization_level_performance);
        opts.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
        auto res = compiler.CompileGlslToSpv(glslSrc, shaderc_glsl_compute_shader, "shader.comp", opts);
        if (res.GetCompilationStatus() != shaderc_compilation_status_success) {
            throw std::runtime_error(std::string("Shader compile error:\n") + res.GetErrorMessage());
        }
        std::vector<uint32_t> spv(res.cbegin(), res.cend());

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4;
        smci.pCode = spv.data();
        VkShaderModule mod;
        VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &mod));

        Pipe p{};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = uint32_t(bindings.size());
        dslci.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &p.dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstBytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.dsl;
        if (pushConstBytes > 0) {
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges = &pcr;
        }
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &p.layout));

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = p.layout;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));

        vkDestroyShaderModule(device, mod, nullptr);
        pipes.push_back(p);
        return p;
    }

    VkDescriptorSet alloc_ds(VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet ds;
        VK_CHECK(vkAllocateDescriptorSets(device, &ai, &ds));
        return ds;
    }

    VkCommandBuffer begin_cmd() {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cmdPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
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
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
    }

    static void img_barrier(VkCommandBuffer cmd, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                            VkAccessFlags srcA, VkAccessFlags dstA, uint32_t mips = 1) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = oldL;
        b.newLayout = newL;
        b.srcAccessMask = srcA;
        b.dstAccessMask = dstA;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
    }

    static void compute_barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 1, &b, 0, nullptr, 0, nullptr);
    }

    void upload_buffer(const Buf& dst, const void* data, VkDeviceSize size) {
        Buf stg = create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, size, 0, &p));
        std::memcpy(p, data, size);
        vkUnmapMemory(device, stg.mem);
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
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, stg.mem, 0, bytes, 0, &p));
        std::memcpy(p, data, bytes);
        vkUnmapMemory(device, stg.mem);

        VkCommandBuffer cmd = begin_cmd();
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = im.img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);

        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
        reg.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cmd, stg.buf, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = finalLayout;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        end_submit_wait(cmd);
    }

    void download_image(const Img& im, VkImageLayout curLayout, void* dst, VkDeviceSize bytes) {
        Buf stg = create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer cmd = begin_cmd();
        img_barrier(cmd, im.img, curLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, 1);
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

    // Time a command recording lambda over N runs (after warmup) and return median ms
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
                VK_CHECK(vkGetQueryPoolResults(device, queryPool, 0, 2, sizeof(ts), ts,
                                               sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                double ms = double(ts[1] - ts[0]) * double(props.limits.timestampPeriod) * 1e-6;
                samples.push_back(ms);
            }
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }
};

// Uniform block structs matching GLSL std140
struct KLTUniformGPU {
    float meanLo[4], meanHi[4];
    float weightLo[4], weightHi[4];
    float fwdLo[8][4], fwdHi[8][4];
    int width, height, numLatents, pad;
};

struct ShadeUniformGPU {
    float meanLo[4], meanHi[4];
    float invWeightLo[4], invWeightHi[4];
    float invMat[8][4];
    int screenW, screenH, texW, texH;
    float qBase, qSlope;
    int tapsMode, pad;
};

struct AnisoUniformGPU {
    float meanLo[4], meanHi[4];
    float invWeightLo[4], invWeightHi[4];
    float invMat[8][4];
    int screenW, screenH, texW, texH;
    int maxAniso, usePageTbl, pad0, pad1;
};

inline std::vector<GpuBenchResults> run_vulkan_benchmarks(const PBRTexture& pbr1k,
                                                          const PBRTexture& pbr2k,
                                                          float q_base, float q_slope,
                                                          bool save_1080p_previews) {
    std::vector<GpuBenchResults> all_results;

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "JTC Bench";
    appInfo.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pdCount = 0;
    vkEnumeratePhysicalDevices(inst, &pdCount, nullptr);
    std::vector<VkPhysicalDevice> pds(pdCount);
    vkEnumeratePhysicalDevices(inst, &pdCount, pds.data());

    // Filter hardware GPUs (fallback to CPU if none)
    std::vector<VkPhysicalDevice> targets;
    for (auto pd : pds) {
        VkPhysicalDeviceProperties pr{};
        vkGetPhysicalDeviceProperties(pd, &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            targets.push_back(pd);
        }
    }
    if (targets.empty() && !pds.empty()) targets.push_back(pds[0]);

    // Precompute KLT and BCn baselines for 1k texture
    KLTTransform klt = fit_klt(pbr1k, 4, true);
    BCnEncoded bcn = compress_bcn_baselines(pbr1k);

    bool saved_preview_once = false;

    for (auto pd : targets) {
        VkContext vk;
        vk.init(inst, pd);

        GpuBenchResults res;
        res.device_name = vk.props.deviceName;
        res.device_type = (vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? "Discrete GPU" :
                          (vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? "Integrated GPU" : "CPU";
        res.timestamp_period_ns = vk.props.limits.timestampPeriod;

        std::cout << "\n=== Running Vulkan GPU Benchmark on: " << res.device_name
                  << " (" << res.device_type << ") ===\n";

        // Build all compute pipelines
        auto pCov = vk.create_compute_pipeline(SHADER_COV_REDUCE, {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16);

        auto pKlt = vk.create_compute_pipeline(SHADER_KLT_PROJECT, {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0);

        auto pDown = vk.create_compute_pipeline(SHADER_DOWNSAMPLE, {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8);

        auto pEnc = vk.create_compute_pipeline(SHADER_JTC_ENCODE, {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 20);

        auto pDec = vk.create_compute_pipeline(SHADER_JTC_DECODE_BLOCK, {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 28);

        auto pFragDirect = vk.create_compute_pipeline(SHADER_FRAG_DIRECT_SHADE, {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0);

        auto pAnisoLatent = vk.create_compute_pipeline(SHADER_ANISO_LATENT_SHADE, {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0);

        auto pHwTmu = vk.create_compute_pipeline(SHADER_HW_TMU_SHADE, {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8);

        VkSampler sampLinear = vk.create_sampler(false);
        VkSampler sampAniso16 = vk.create_sampler(true, 16.0f);

        // Helper lambda to upload 8-ch PBR as two RGBA16F images
        auto upload_pbr_f16 = [&](const PBRTexture& tex, VkContext::Img& imLo, VkContext::Img& imHi) {
            size_t n = size_t(tex.width) * tex.height;
            std::vector<uint16_t> lo(n * 4), hi(n * 4);
            for (size_t i = 0; i < n; ++i) {
                lo[i * 4 + 0] = float_to_f16(tex.ch[0][i]);
                lo[i * 4 + 1] = float_to_f16(tex.ch[1][i]);
                lo[i * 4 + 2] = float_to_f16(tex.ch[2][i]);
                lo[i * 4 + 3] = float_to_f16(tex.ch[3][i]);
                hi[i * 4 + 0] = float_to_f16(tex.ch[4][i]);
                hi[i * 4 + 1] = float_to_f16(tex.ch[5][i]);
                hi[i * 4 + 2] = float_to_f16(tex.ch[6][i]);
                hi[i * 4 + 3] = float_to_f16(tex.ch[7][i]);
            }
            imLo = vk.create_image(tex.width, tex.height, VK_FORMAT_R16G16B16A16_SFLOAT,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            imHi = vk.create_image(tex.width, tex.height, VK_FORMAT_R16G16B16A16_SFLOAT,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            vk.upload_image_mip(imLo, 0, tex.width, tex.height, lo.data(), lo.size() * 2, VK_IMAGE_LAYOUT_GENERAL);
            vk.upload_image_mip(imHi, 0, tex.width, tex.height, hi.data(), hi.size() * 2, VK_IMAGE_LAYOUT_GENERAL);
        };

        // -------------------------------------------------------------------
        // A. 1024x1024 In-Game Procedural Encode + Decode Benchmark
        // -------------------------------------------------------------------
        VkContext::Img pbr1kLo, pbr1kHi;
        upload_pbr_f16(pbr1k, pbr1kLo, pbr1kHi);

        // Latent pyramid images (ground truth & closed-loop reconstructed)
        VkContext::Img latGt[4], latRec[4];
        for (int L = 0; L < 4; ++L) {
            uint32_t w = 1024u >> L;
            latGt[L] = vk.create_image(w, w, VK_FORMAT_R16G16B16A16_SFLOAT,
                                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
            latRec[L] = vk.create_image(w, w, VK_FORMAT_R16G16B16A16_SFLOAT,
                                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        }
        // Dummy latent1 for K=4
        VkContext::Img dummyLat = vk.create_image(8, 8, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        // Decoded tile cache image (1024x1024 RGBA16F)
        VkContext::Img latCache = vk.create_image(1024, 1024, VK_FORMAT_R16G16B16A16_SFLOAT,
                                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        {
            VkCommandBuffer cmd = vk.begin_cmd();
            for (int L = 0; L < 4; ++L) {
                VkContext::img_barrier(cmd, latGt[L].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
                VkContext::img_barrier(cmd, latRec[L].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            }
            VkContext::img_barrier(cmd, dummyLat.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            VkContext::img_barrier(cmd, latCache.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        // 1. Covariance reduction
        auto covPartials = vk.create_buffer(32 * 32 * 44 * sizeof(float),
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDescriptorSet dsCov = vk.alloc_ds(pCov.dsl);
        {
            VkDescriptorImageInfo i0{VK_NULL_HANDLE, pbr1kLo.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i1{VK_NULL_HANDLE, pbr1kHi.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b2{covPartials.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[3] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCov, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCov, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCov, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b2, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 3, w, 0, nullptr);
        }
        res.enc_cov_ms = vk.time_gpu_ms(4, 20, [&](VkCommandBuffer cmd) {
            struct { int w, h, s, p; } pc{1024, 1024, 4, 0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pCov.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pCov.layout, 0, 1, &dsCov, 0, nullptr);
            vkCmdPushConstants(cmd, pCov.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, 32, 32, 1);
        });

        // 2. KLT projection
        KLTUniformGPU kltU{};
        for (int i = 0; i < 4; ++i) {
            kltU.meanLo[i] = klt.mean[i]; kltU.meanHi[i] = klt.mean[i + 4];
            kltU.weightLo[i] = klt.weights[i]; kltU.weightHi[i] = klt.weights[i + 4];
        }
        for (int k = 0; k < 8; ++k) {
            for (int c = 0; c < 4; ++c) {
                kltU.fwdLo[k][c] = klt.fwd[k][c];
                kltU.fwdHi[k][c] = klt.fwd[k][c + 4];
            }
        }
        kltU.width = 1024; kltU.height = 1024; kltU.numLatents = 4;
        auto bufKltU = vk.create_buffer(sizeof(kltU), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buffer(bufKltU, &kltU, sizeof(kltU));

        VkDescriptorSet dsKlt = vk.alloc_ds(pKlt.dsl);
        {
            VkDescriptorImageInfo i0{VK_NULL_HANDLE, pbr1kLo.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i1{VK_NULL_HANDLE, pbr1kHi.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i2{VK_NULL_HANDLE, latGt[0].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i3{VK_NULL_HANDLE, dummyLat.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b4{bufKltU.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[5] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i2, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i3, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b4, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
        }
        res.enc_klt_ms = vk.time_gpu_ms(4, 20, [&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pKlt.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pKlt.layout, 0, 1, &dsKlt, 0, nullptr);
            vkCmdDispatch(cmd, 64, 64, 1);
        });

        // 3. Mip downsampling 0->1->2->3
        VkDescriptorSet dsDown[3];
        for (int L = 0; L < 3; ++L) {
            dsDown[L] = vk.alloc_ds(pDown.dsl);
            VkDescriptorImageInfo i0{VK_NULL_HANDLE, latGt[L].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i1{VK_NULL_HANDLE, (L == 2) ? latRec[3].view : latGt[L + 1].view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[2] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDown[L], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDown[L], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 2, w, 0, nullptr);
        }
        res.enc_mip_ms = vk.time_gpu_ms(4, 20, [&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDown.pipe);
            for (int L = 0; L < 3; ++L) {
                int dw = 512 >> L;
                struct { int w, h; } pc{dw, dw};
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDown.layout, 0, 1, &dsDown[L], 0, nullptr);
                vkCmdPushConstants(cmd, pDown.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (dw + 15) / 16, (dw + 15) / 16, 1);
                VkContext::compute_barrier(cmd);
            }
        });

        // 4. Closed-loop JTC Encode for mips 2, 1, 0
        VkContext::Buf dirBuf[3], payBuf[3], curBuf[3];
        VkDescriptorSet dsEnc[3];
        uint32_t mipWords[3] = {};
        double encMipMs[3] = {};
        for (int L = 2; L >= 0; --L) {
            uint32_t w = 1024u >> L;
            uint32_t bx = w / 8;
            dirBuf[L] = vk.create_buffer(size_t(bx) * bx * 4,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            payBuf[L] = vk.create_buffer(size_t(bx) * bx * 64 * 4, // generous upper bound
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            curBuf[L] = vk.create_buffer(4,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

            dsEnc[L] = vk.alloc_ds(pEnc.dsl);
            VkDescriptorImageInfo i0{VK_NULL_HANDLE, latGt[L].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i1{sampLinear, latRec[L + 1].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i2{VK_NULL_HANDLE, latRec[L].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b3{dirBuf[L].buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b4{payBuf[L].buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b5{curBuf[L].buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet wds[6] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsEnc[L], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsEnc[L], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsEnc[L], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i2, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsEnc[L], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b3, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsEnc[L], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b4, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsEnc[L], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b5, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 6, wds, 0, nullptr);

            float mipQ = q_base * (L == 0 ? 1.0f : (L == 1 ? 0.85f : 0.72f));
            encMipMs[L] = vk.time_gpu_ms(3, 15, [&](VkCommandBuffer cmd) {
                vkCmdFillBuffer(cmd, curBuf[L].buf, 0, 4, 0u);
                VkContext::compute_barrier(cmd);
                struct { int w, h, lap; float qb, qs; } pc{int(w), int(w), 1, mipQ, q_slope};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pEnc.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pEnc.layout, 0, 1, &dsEnc[L], 0, nullptr);
                vkCmdPushConstants(cmd, pEnc.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, bx, bx, 1);
            });
            vk.download_buffer(curBuf[L], &mipWords[L], 4);
        }

        res.enc_dct_pack_m2_ms = encMipMs[2];
        res.enc_dct_pack_m1_ms = encMipMs[1];
        res.enc_dct_pack_m0_ms = encMipMs[0];
        res.enc_total_1k_ms = res.enc_cov_ms + res.enc_klt_ms + res.enc_mip_ms + encMipMs[2] + encMipMs[1] + encMipMs[0];

        // Compute exact GPU-encoded total bpp (payload + dir + base_mip_u8*1.333 + header)
        uint64_t total_pay_bits = (uint64_t(mipWords[0]) + mipWords[1] + mipWords[2]) * 32ull;
        uint64_t total_dir_bits = (128ull * 128 + 64ull * 64 + 32ull * 32) * 32ull;
        double base_bits = double(128ull * 128 * 4 * 8) * (4.0 / 3.0);
        res.gpu_enc_bpp = (double(total_pay_bits + total_dir_bits) + base_bits + 4096.0) / (1024.0 * 1024.0);

        // -------------------------------------------------------------------
        // B. Decode Pass 1 Benchmark (Active-list Visibility Buffer decode)
        // -------------------------------------------------------------------
        std::vector<uint32_t> activeList(16384);
        // Realistic spatial working set (coherent blocks as seen on screen)
        for (uint32_t i = 0; i < 16384; ++i) {
            uint32_t bx = i & 127u;
            uint32_t by = i >> 7u;
            activeList[i] = (by << 16u) | bx;
        }
        auto bufActive = vk.create_buffer(activeList.size() * 4,
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buffer(bufActive, activeList.data(), activeList.size() * 4);

        VkDescriptorSet dsDec0 = vk.alloc_ds(pDec.dsl);
        {
            VkDescriptorImageInfo i0{sampLinear, latRec[1].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i1{VK_NULL_HANDLE, latCache.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b2{dirBuf[0].buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b3{payBuf[0].buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b4{bufActive.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[5] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec0, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec0, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec0, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b2, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec0, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b3, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec0, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b4, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
        }

        auto bench_dec_n = [&](uint32_t nBlocks) {
            return vk.time_gpu_ms(4, 25, [&](VkCommandBuffer cmd) {
                struct { int w, h, bx, lap; float qb, qs; int useList; } pc{1024, 1024, 128, 1, q_base, q_slope, 1};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.layout, 0, 1, &dsDec0, 0, nullptr);
                vkCmdPushConstants(cmd, pDec.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, nBlocks, 1, 1);
            });
        };
        res.dec_256_blk_ms = bench_dec_n(256);
        res.dec_1024_blk_ms = bench_dec_n(1024);
        res.dec_4096_blk_ms = bench_dec_n(4096);
        res.dec_16384_blk_ms = bench_dec_n(16384);

        // Verify GPU encode -> GPU decode roundtrip quality!
        {
            std::vector<uint16_t> raw(1024 * 1024 * 4);
            vk.download_image(latCache, VK_IMAGE_LAYOUT_GENERAL, raw.data(), raw.size() * 2);
            LatentImage gpuLat;
            gpuLat.resize(1024, 1024, 4);
            for (size_t i = 0; i < 1024 * 1024; ++i) {
                for (int c = 0; c < 4; ++c) gpuLat.ch[c][i] = f16_to_float(raw[i * 4 + c]);
            }
            PBRTexture gpuDec = expand_from_latent(gpuLat, klt, "gpu_roundtrip");
            QualityMetrics qm = evaluate_quality(pbr1k, gpuDec);
            res.gpu_roundtrip_lit_psnr = qm.lit_pbr_psnr;
            res.gpu_roundtrip_albedo_psnr = qm.albedo_psnr;
            res.gpu_roundtrip_normal_deg = qm.normal_deg_mean;
        }

        // -------------------------------------------------------------------
        // C. 2048x2048 Encode + Full Decode Scaling Test
        // -------------------------------------------------------------------
        {
            VkContext::Img pbr2kLo, pbr2kHi;
            upload_pbr_f16(pbr2k, pbr2kLo, pbr2kHi);
            VkContext::Img lat2kGt[4], lat2kRec[4];
            for (int L = 0; L < 4; ++L) {
                uint32_t w = 2048u >> L;
                lat2kGt[L] = vk.create_image(w, w, VK_FORMAT_R16G16B16A16_SFLOAT,
                                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
                lat2kRec[L] = vk.create_image(w, w, VK_FORMAT_R16G16B16A16_SFLOAT,
                                              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            }
            VkCommandBuffer cmd = vk.begin_cmd();
            for (int L = 0; L < 4; ++L) {
                VkContext::img_barrier(cmd, lat2kGt[L].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
                VkContext::img_barrier(cmd, lat2kRec[L].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            }
            vk.end_submit_wait(cmd);

            auto cov2k = vk.create_buffer(64 * 64 * 44 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkDescriptorSet dsCov2k = vk.alloc_ds(pCov.dsl);
            {
                VkDescriptorImageInfo i0{VK_NULL_HANDLE, pbr2kLo.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo i1{VK_NULL_HANDLE, pbr2kHi.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo b2{cov2k.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w[3] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCov2k, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCov2k, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsCov2k, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b2, nullptr},
                };
                vkUpdateDescriptorSets(vk.device, 3, w, 0, nullptr);
            }
            double tCov2k = vk.time_gpu_ms(2, 10, [&](VkCommandBuffer c) {
                struct { int w, h, s, p; } pc{2048, 2048, 4, 0};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pCov.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pCov.layout, 0, 1, &dsCov2k, 0, nullptr);
                vkCmdPushConstants(c, pCov.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, 64, 64, 1);
            });

            KLTUniformGPU klt2kU = kltU;
            klt2kU.width = 2048; klt2kU.height = 2048;
            auto bufKlt2kU = vk.create_buffer(sizeof(klt2kU), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_buffer(bufKlt2kU, &klt2kU, sizeof(klt2kU));
            VkDescriptorSet dsKlt2k = vk.alloc_ds(pKlt.dsl);
            {
                VkDescriptorImageInfo i0{VK_NULL_HANDLE, pbr2kLo.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo i1{VK_NULL_HANDLE, pbr2kHi.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo i2{VK_NULL_HANDLE, lat2kGt[0].view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo i3{VK_NULL_HANDLE, dummyLat.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo b4{bufKlt2kU.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w[5] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt2k, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt2k, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt2k, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i2, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt2k, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i3, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt2k, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b4, nullptr},
                };
                vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
            }
            double tKlt2k = vk.time_gpu_ms(2, 10, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pKlt.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pKlt.layout, 0, 1, &dsKlt2k, 0, nullptr);
                vkCmdDispatch(c, 128, 128, 1);
            });

            VkDescriptorSet dsDown2k[3];
            for (int L = 0; L < 3; ++L) {
                dsDown2k[L] = vk.alloc_ds(pDown.dsl);
                VkDescriptorImageInfo i0{VK_NULL_HANDLE, lat2kGt[L].view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo i1{VK_NULL_HANDLE, (L == 2) ? lat2kRec[3].view : lat2kGt[L + 1].view, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet w[2] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDown2k[L], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDown2k[L], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
                };
                vkUpdateDescriptorSets(vk.device, 2, w, 0, nullptr);
            }
            double tMip2k = vk.time_gpu_ms(2, 10, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDown.pipe);
                for (int L = 0; L < 3; ++L) {
                    int dw = 1024 >> L;
                    struct { int w, h; } pc{dw, dw};
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDown.layout, 0, 1, &dsDown2k[L], 0, nullptr);
                    vkCmdPushConstants(c, pDown.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(c, (dw + 15) / 16, (dw + 15) / 16, 1);
                    VkContext::compute_barrier(c);
                }
            });

            VkContext::Buf dir2k[3], pay2k[3], cur2k[3];
            double tEnc2k = 0.0;
            for (int L = 2; L >= 0; --L) {
                uint32_t w = 2048u >> L;
                uint32_t bx = w / 8;
                dir2k[L] = vk.create_buffer(size_t(bx) * bx * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                pay2k[L] = vk.create_buffer(size_t(bx) * bx * 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                cur2k[L] = vk.create_buffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                VkDescriptorSet dsE = vk.alloc_ds(pEnc.dsl);
                VkDescriptorImageInfo i0{VK_NULL_HANDLE, lat2kGt[L].view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo i1{sampLinear, lat2kRec[L + 1].view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo i2{VK_NULL_HANDLE, lat2kRec[L].view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo b3{dir2k[L].buf, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo b4{pay2k[L].buf, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo b5{cur2k[L].buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet wds[6] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsE, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i2, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b3, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b4, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsE, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b5, nullptr},
                };
                vkUpdateDescriptorSets(vk.device, 6, wds, 0, nullptr);
                float mipQ = q_base * (L == 0 ? 1.0f : (L == 1 ? 0.85f : 0.72f));
                tEnc2k += vk.time_gpu_ms(2, 10, [&](VkCommandBuffer c) {
                    vkCmdFillBuffer(c, cur2k[L].buf, 0, 4, 0u);
                    VkContext::compute_barrier(c);
                    struct { int w, h, lap; float qb, qs; } pc{int(w), int(w), 1, mipQ, q_slope};
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pEnc.pipe);
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pEnc.layout, 0, 1, &dsE, 0, nullptr);
                    vkCmdPushConstants(c, pEnc.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(c, bx, bx, 1);
                });
            }
            res.enc_total_2k_ms = tCov2k + tKlt2k + tMip2k + tEnc2k;

            // Full 2048x2048 mip-0 decode (65,536 blocks)
            VkDescriptorSet dsDec2k = vk.alloc_ds(pDec.dsl);
            {
                VkDescriptorImageInfo i0{sampLinear, lat2kRec[1].view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo i1{VK_NULL_HANDLE, lat2kRec[0].view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo b2{dir2k[0].buf, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo b3{pay2k[0].buf, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo b4{bufActive.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w[5] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec2k, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec2k, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec2k, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b2, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec2k, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b3, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDec2k, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b4, nullptr},
                };
                vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
            }
            res.dec_65536_blk_ms = vk.time_gpu_ms(2, 10, [&](VkCommandBuffer c) {
                struct { int w, h, bx, lap; float qb, qs; int useList; } pc{2048, 2048, 256, 1, q_base, q_slope, 0};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.layout, 0, 1, &dsDec2k, 0, nullptr);
                vkCmdPushConstants(c, pDec.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, 256, 256, 1);
            });
        }

        // -------------------------------------------------------------------
        // D. 1920x1080 Screen-Space Shading & Filtering Benchmarks
        // -------------------------------------------------------------------
        const int SW = 1920, SH = 1080;
        VkContext::Img imgScreen = vk.create_image(SW, SH, VK_FORMAT_R8G8B8A8_UNORM,
                                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgScreen.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        // 1. Direct fragment-shader single-pixel DCT (1-tap & 4-tap)
        ShadeUniformGPU spU{};
        for (int i = 0; i < 4; ++i) {
            spU.meanLo[i] = klt.mean[i]; spU.meanHi[i] = klt.mean[i + 4];
            spU.invWeightLo[i] = 1.0f / klt.weights[i]; spU.invWeightHi[i] = 1.0f / klt.weights[i + 4];
        }
        for (int c = 0; c < 8; ++c)
            for (int k = 0; k < 4; ++k) spU.invMat[c][k] = klt.inv[c][k];
        spU.screenW = SW; spU.screenH = SH; spU.texW = 1024; spU.texH = 1024;
        spU.qBase = q_base; spU.qSlope = q_slope; spU.tapsMode = 1;

        auto bufSpU = vk.create_buffer(sizeof(spU), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buffer(bufSpU, &spU, sizeof(spU));

        VkDescriptorSet dsFrag = vk.alloc_ds(pFragDirect.dsl);
        {
            VkDescriptorImageInfo i0{sampLinear, latRec[1].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b1{dirBuf[0].buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b2{payBuf[0].buf, 0, VK_WHOLE_SIZE};
            VkDescriptorImageInfo i3{VK_NULL_HANDLE, imgScreen.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b4{bufSpU.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[5] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFrag, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFrag, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b1, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFrag, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b2, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFrag, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i3, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFrag, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b4, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
        }

        res.shade_frag_direct_1tap_ms = vk.time_gpu_ms(2, 10, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pFragDirect.pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pFragDirect.layout, 0, 1, &dsFrag, 0, nullptr);
            vkCmdDispatch(c, (SW + 15) / 16, (SH + 15) / 16, 1);
        });

        spU.tapsMode = 4;
        vk.upload_buffer(bufSpU, &spU, sizeof(spU));
        res.shade_frag_direct_4tap_ms = vk.time_gpu_ms(2, 8, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pFragDirect.pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pFragDirect.layout, 0, 1, &dsFrag, 0, nullptr);
            vkCmdDispatch(c, (SW + 15) / 16, (SH + 15) / 16, 1);
        });

        // 2. Compute Pass 2: Borderless Page-Table Anisotropic Filter (4x, 8x, 16x) + HW 16x Latent TMU
        // Build realistic identity/permuted page table for 128x128 blocks
        std::vector<uint32_t> pageTbl(128 * 128);
        for (uint32_t by = 0; by < 128; ++by)
            for (uint32_t bx = 0; bx < 128; ++bx)
                pageTbl[by * 128 + bx] = (by << 16u) | bx;
        auto bufPT = vk.create_buffer(pageTbl.size() * 4,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buffer(bufPT, pageTbl.data(), pageTbl.size() * 4);

        // Also create a full-mip RGBA16F latent texture for HW 16x TMU comparison
        VkContext::Img latHwMip = vk.create_image(1024, 1024, VK_FORMAT_R16G16B16A16_SFLOAT,
                                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 10);
        {
            LatentImage cur = project_to_latent(pbr1k, klt);
            for (uint32_t m = 0; m < 10; ++m) {
                size_t n = size_t(cur.width) * cur.height;
                std::vector<uint16_t> f16(n * 4);
                for (size_t i = 0; i < n; ++i)
                    for (int c = 0; c < 4; ++c) f16[i * 4 + c] = float_to_f16(cur.ch[c][i]);
                vk.upload_image_mip(latHwMip, m, cur.width, cur.height, f16.data(), f16.size() * 2,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                if (m + 1 < 10) cur = downsample_latent(cur);
            }
        }

        AnisoUniformGPU apU{};
        for (int i = 0; i < 4; ++i) {
            apU.meanLo[i] = klt.mean[i]; apU.meanHi[i] = klt.mean[i + 4];
            apU.invWeightLo[i] = 1.0f / klt.weights[i]; apU.invWeightHi[i] = 1.0f / klt.weights[i + 4];
        }
        for (int c = 0; c < 8; ++c)
            for (int k = 0; k < 4; ++k) apU.invMat[c][k] = klt.inv[c][k];
        apU.screenW = SW; apU.screenH = SH; apU.texW = 1024; apU.texH = 1024;
        apU.maxAniso = 16; apU.usePageTbl = 1;
        auto bufApU = vk.create_buffer(sizeof(apU), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        VkDescriptorSet dsAniso = vk.alloc_ds(pAnisoLatent.dsl);
        {
            VkDescriptorImageInfo i0{VK_NULL_HANDLE, latCache.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo i1{sampAniso16, latRec[3].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b2{bufPT.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorImageInfo i3{VK_NULL_HANDLE, imgScreen.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo b4{bufApU.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorImageInfo i5{sampAniso16, latHwMip.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet w[6] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAniso, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAniso, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAniso, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b2, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAniso, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i3, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAniso, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b4, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAniso, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i5, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 6, w, 0, nullptr);
        }

        auto bench_aniso = [&](int maxA, int mode) {
            apU.maxAniso = maxA;
            apU.usePageTbl = mode;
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

        if (save_1080p_previews && !saved_preview_once) {
            std::vector<uint8_t> rgba(SW * SH * 4), rgb(SW * SH * 3);
            vk.download_image(imgScreen, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
            for (size_t i = 0; i < size_t(SW) * SH; ++i) {
                rgb[i * 3 + 0] = rgba[i * 4 + 0];
                rgb[i * 3 + 1] = rgba[i * 4 + 1];
                rgb[i * 3 + 2] = rgba[i * 4 + 2];
            }
            save_ppm("results/plane_jtc_aniso16.ppm", SW, SH, rgb);
        }

        res.shade_hw_latent_16x_ms = bench_aniso(16, 2);

        // 3. Hardware TMU Baseline: 3 separate RGBA8/RG8/RGBA8 textures + full mip chain
        VkContext::Img hwAlb = vk.create_image(1024, 1024, VK_FORMAT_R8G8B8A8_UNORM,
                                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 10);
        VkContext::Img hwNrm = vk.create_image(1024, 1024, VK_FORMAT_R8G8_UNORM,
                                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 10);
        VkContext::Img hwOrm = vk.create_image(1024, 1024, VK_FORMAT_R8G8B8A8_UNORM,
                                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 10);
        {
            PBRTexture cur = pbr1k;
            for (uint32_t m = 0; m < 10; ++m) {
                size_t n = size_t(cur.width) * cur.height;
                std::vector<uint8_t> a(n * 4), nr(n * 2), o(n * 4);
                for (size_t i = 0; i < n; ++i) {
                    a[i * 4 + 0] = uint8_t(clampf(cur.ch[0][i], 0, 1) * 255.0f + 0.5f);
                    a[i * 4 + 1] = uint8_t(clampf(cur.ch[1][i], 0, 1) * 255.0f + 0.5f);
                    a[i * 4 + 2] = uint8_t(clampf(cur.ch[2][i], 0, 1) * 255.0f + 0.5f);
                    a[i * 4 + 3] = 255;
                    nr[i * 2 + 0] = uint8_t(clampf(cur.ch[3][i] * 0.5f + 0.5f, 0, 1) * 255.0f + 0.5f);
                    nr[i * 2 + 1] = uint8_t(clampf(cur.ch[4][i] * 0.5f + 0.5f, 0, 1) * 255.0f + 0.5f);
                    o[i * 4 + 0] = uint8_t(clampf(cur.ch[7][i], 0, 1) * 255.0f + 0.5f);
                    o[i * 4 + 1] = uint8_t(clampf(cur.ch[5][i], 0, 1) * 255.0f + 0.5f);
                    o[i * 4 + 2] = uint8_t(clampf(cur.ch[6][i], 0, 1) * 255.0f + 0.5f);
                    o[i * 4 + 3] = 255;
                }
                vk.upload_image_mip(hwAlb, m, cur.width, cur.height, a.data(), a.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_image_mip(hwNrm, m, cur.width, cur.height, nr.data(), nr.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_image_mip(hwOrm, m, cur.width, cur.height, o.data(), o.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                if (m + 1 < 10) cur = downsample_pbr(cur);
            }
        }
        VkDescriptorSet dsHwRgba = vk.alloc_ds(pHwTmu.dsl);
        {
            VkDescriptorImageInfo i0{sampAniso16, hwAlb.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i1{sampAniso16, hwNrm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i2{sampAniso16, hwOrm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i3{VK_NULL_HANDLE, imgScreen.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwRgba, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwRgba, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwRgba, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i2, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwRgba, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i3, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 4, w, 0, nullptr);
        }
        res.shade_hw_rgba8_16x_ms = vk.time_gpu_ms(3, 15, [&](VkCommandBuffer c) {
            struct { int w, h; } pc{SW, SH};
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pHwTmu.pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pHwTmu.layout, 0, 1, &dsHwRgba, 0, nullptr);
            vkCmdPushConstants(c, pHwTmu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(c, (SW + 15) / 16, (SH + 15) / 16, 1);
        });

        if (save_1080p_previews && !saved_preview_once) {
            std::vector<uint8_t> rgba(SW * SH * 4), rgb(SW * SH * 3);
            vk.download_image(imgScreen, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
            for (size_t i = 0; i < size_t(SW) * SH; ++i) {
                rgb[i * 3 + 0] = rgba[i * 4 + 0];
                rgb[i * 3 + 1] = rgba[i * 4 + 1];
                rgb[i * 3 + 2] = rgba[i * 4 + 2];
            }
            save_ppm("results/plane_hw_rgba8_aniso16.ppm", SW, SH, rgb);
            saved_preview_once = true;
        }

        // 4. Hardware TMU Baseline: Real BC1 + BC5 + BC1 (with full mip chain down to 4x4)
        VkContext::Img bcAlb = vk.create_image(1024, 1024, VK_FORMAT_BC1_RGB_UNORM_BLOCK,
                                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 9);
        VkContext::Img bcNrm = vk.create_image(1024, 1024, VK_FORMAT_BC5_UNORM_BLOCK,
                                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 9);
        VkContext::Img bcOrm = vk.create_image(1024, 1024, VK_FORMAT_BC1_RGB_UNORM_BLOCK,
                                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 9);
        {
            PBRTexture cur = pbr1k;
            for (uint32_t m = 0; m < 9; ++m) {
                BCnEncoded bm = (m == 0) ? bcn : compress_bcn_baselines(cur);
                vk.upload_image_mip(bcAlb, m, cur.width, cur.height, bm.albedo_bc1.data(),
                                    bm.albedo_bc1.size() * sizeof(BC1Block), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_image_mip(bcNrm, m, cur.width, cur.height, bm.normal_bc5.data(),
                                    bm.normal_bc5.size() * sizeof(BC4Block), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_image_mip(bcOrm, m, cur.width, cur.height, bm.orm_bc1.data(),
                                    bm.orm_bc1.size() * sizeof(BC1Block), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                if (m + 1 < 9) cur = downsample_pbr(cur);
            }
        }
        VkDescriptorSet dsHwBcn = vk.alloc_ds(pHwTmu.dsl);
        {
            VkDescriptorImageInfo i0{sampAniso16, bcAlb.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i1{sampAniso16, bcNrm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i2{sampAniso16, bcOrm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i3{VK_NULL_HANDLE, imgScreen.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwBcn, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwBcn, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwBcn, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i2, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHwBcn, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i3, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 4, w, 0, nullptr);
        }
        res.shade_hw_bcn_16x_ms = vk.time_gpu_ms(3, 15, [&](VkCommandBuffer c) {
            struct { int w, h; } pc{SW, SH};
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pHwTmu.pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pHwTmu.layout, 0, 1, &dsHwBcn, 0, nullptr);
            vkCmdPushConstants(c, pHwTmu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(c, (SW + 15) / 16, (SH + 15) / 16, 1);
        });

        all_results.push_back(res);
    }

    vkDestroyInstance(inst, nullptr);
    return all_results;
}

} // namespace jtc
