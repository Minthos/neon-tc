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
#include "vk_utils.hpp"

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
using vku::Mat4; using vku::mat4_mul; using vku::mat4_lookat;
using vku::mat4_persp_vk; using vku::mat4_ortho_vk;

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
    uint32_t clockHand, frameMissesM2, frameMissesM1, frameMissesM0;
    uint32_t frameEvictions, residentCount, pad0, pad1;
};

// ---------------------------------------------------------------------------
// Extended Vulkan 1.2 Context with Graphics + Descriptor Indexing
// ---------------------------------------------------------------------------
class VkSceneCtx {
public:
    using Buf = vku::Buf;
    using Img = vku::Img;
    using Pipe = vku::CompPipe;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;

    void init(VkInstance inst, VkPhysicalDevice pd) {
        instance = inst; phys = pd;
        vkGetPhysicalDeviceProperties(phys, &props);
        uint32_t qfCount = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
        for (uint32_t i = 0; i < qfCount; ++i)
            if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) { queueFamily = i; break; }

        VkPhysicalDeviceVulkan12Features vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        vk12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        vk12.runtimeDescriptorArray = VK_TRUE;
        vk12.descriptorBindingPartiallyBound = VK_TRUE;
        vk12.descriptorBindingVariableDescriptorCount = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &vk12; f2.features.samplerAnisotropy = VK_TRUE; f2.features.textureCompressionBC = VK_TRUE;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queueFamily; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpci.queueFamilyIndex = queueFamily;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 32;
        VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &queryPool));

        VkDescriptorPoolSize poolSizes[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128},  {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8192},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets = 256; dpci.poolSizeCount = 4; dpci.pPoolSizes = poolSizes;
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

    Buf create_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags memFlags) {
        return vku::create_buf(phys, device, sz, usage, memFlags);
    }
    void destroy_buf(Buf& b) { vku::destroy_buf(device, b); }

    Img create_img(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                   uint32_t mips = 1, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                   VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT) {
        return vku::create_img(phys, device, w, h, fmt, usage, mips, aspect, samples);
    }
    void destroy_img(Img& im) { vku::destroy_img(device, im); }

    VkDescriptorSet alloc_ds(VkDescriptorSetLayout dsl) { return vku::alloc_ds(device, descPool, dsl); }
    void destroy_pipe(Pipe& p) { vku::destroy_pipe(device, p); }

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
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
    }

    void upload_buf(const Buf& dst, const void* data, VkDeviceSize sz) {
        Buf stg = create_buf(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vku::upload_host_buf(device, stg, data, sz);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy cp{0, 0, sz}; vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &cp);
        end_submit_wait(cmd); destroy_buf(stg);
    }
    void download_buf(const Buf& src, void* dst, VkDeviceSize sz) {
        Buf stg = create_buf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy cp{0, 0, sz}; vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &cp);
        end_submit_wait(cmd);
        void* p = nullptr; VK_CHECK(vkMapMemory(device, stg.mem, 0, sz, 0, &p));
        std::memcpy(dst, p, sz); vkUnmapMemory(device, stg.mem); destroy_buf(stg);
    }

    void upload_img_mips(const Img& im, const std::vector<std::vector<uint8_t>>& mips_data, VkImageLayout finalLayout) {
        VkDeviceSize total = 0; for (const auto& m : mips_data) total += m.size();
        Buf stg = create_buf(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        uint8_t* p = nullptr; VK_CHECK(vkMapMemory(device, stg.mem, 0, total, 0, reinterpret_cast<void**>(&p)));
        std::vector<VkBufferImageCopy> copies; VkDeviceSize off = 0; uint32_t mw = im.w, mh = im.h;
        for (uint32_t L = 0; L < uint32_t(mips_data.size()); ++L) {
            std::memcpy(p + off, mips_data[L].data(), mips_data[L].size());
            copies.push_back({off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, L, 0, 1}, {0, 0, 0}, {mw, mh, 1}});
            off += mips_data[L].size(); mw = std::max(1u, mw / 2u); mh = std::max(1u, mh / 2u);
        }
        vkUnmapMemory(device, stg.mem);
        VkCommandBuffer cmd = begin_cmd();
        VkContext::img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               0, VK_ACCESS_TRANSFER_WRITE_BIT, uint32_t(mips_data.size()));
        vkCmdCopyBufferToImage(cmd, stg.buf, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(copies.size()), copies.data());
        VkContext::img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, uint32_t(mips_data.size()));
        end_submit_wait(cmd); destroy_buf(stg);
    }

    void upload_img_gpu_mips(const Img& im, const void* mip0_data, size_t mip0_bytes, VkImageLayout finalLayout) {
        Buf stg = create_buf(mip0_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vku::upload_host_buf(device, stg, mip0_data, mip0_bytes);
        VkCommandBuffer cmd = begin_cmd();
        VkContext::img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               0, VK_ACCESS_TRANSFER_WRITE_BIT, im.mips);
        VkBufferImageCopy reg{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {im.w, im.h, 1}};
        vkCmdCopyBufferToImage(cmd, stg.buf, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        int32_t mw = int32_t(im.w), mh = int32_t(im.h);
        for (uint32_t L = 1; L < im.mips; ++L) {
            vku::barrier_img(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, L - 1, 1,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            int32_t nw = std::max(1, mw / 2), nh = std::max(1, mh / 2);
            VkImageBlit bl{};
            bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, L - 1, 0, 1}; bl.srcOffsets[1] = {mw, mh, 1};
            bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, L, 0, 1};     bl.dstOffsets[1] = {nw, nh, 1};
            vkCmdBlitImage(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);
            vku::barrier_img(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, finalLayout,
                             VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, L - 1, 1,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            mw = nw; mh = nh;
        }
        vku::barrier_img(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, im.mips - 1, 1,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        end_submit_wait(cmd); destroy_buf(stg);
    }

    void download_img(const Img& im, VkImageLayout curLayout, void* dst, VkDeviceSize sz) {
        Buf stg = create_buf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer cmd = begin_cmd();
        VkContext::img_barrier(cmd, im.img, curLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, 1);
        VkBufferImageCopy reg{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {im.w, im.h, 1}};
        vkCmdCopyImageToBuffer(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.buf, 1, &reg);
        VkContext::img_barrier(cmd, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curLayout,
                               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, 1);
        end_submit_wait(cmd);
        void* p = nullptr; VK_CHECK(vkMapMemory(device, stg.mem, 0, sz, 0, &p));
        std::memcpy(dst, p, sz); vkUnmapMemory(device, stg.mem); destroy_buf(stg);
    }

    VkShaderModule compile_shader(const std::string& src, shaderc_shader_kind kind, const char* name) {
        auto spv = vku::compile_glsl(src.c_str(), kind, name);
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = spv.size() * 4; ci.pCode = spv.data();
        VkShaderModule mod; VK_CHECK(vkCreateShaderModule(device, &ci, nullptr, &mod));
        return mod;
    }

    Pipe make_comp(const std::string& src, const char* name,
                   const std::vector<VkDescriptorSetLayoutBinding>& bnds, uint32_t pcBytes = 0) {
        Pipe p{};
        std::vector<VkDescriptorBindingFlags> fl(bnds.size(), 0u);
        for (size_t i = 0; i < bnds.size(); ++i)
            if (bnds[i].descriptorCount > 1) fl[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        bfci.bindingCount = uint32_t(fl.size()); bfci.pBindingFlags = fl.data();
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.pNext = &bfci; dci.bindingCount = uint32_t(bnds.size()); dci.pBindings = bnds.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dci, nullptr, &p.dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &p.dsl;
        if (pcBytes > 0) { plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr; }
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &p.pl));
        VkShaderModule mod = compile_shader(src, shaderc_glsl_compute_shader, name);
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
        cpci.layout = p.pl;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));
        vkDestroyShaderModule(device, mod, nullptr);
        return p;
    }

    VkSampler create_sampler(bool aniso, float maxAniso = 16.0f, bool clampEdge = false, bool shadowCmp = false, float mipLodBias = 0.0f) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW =
            clampEdge ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.mipLodBias = mipLodBias;
        sci.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
        sci.maxAnisotropy = aniso ? std::min(maxAniso, props.limits.maxSamplerAnisotropy) : 1.0f;
        sci.maxLod = 16.0f;
        if (shadowCmp) { sci.compareEnable = VK_TRUE; sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL; }
        VkSampler s; VK_CHECK(vkCreateSampler(device, &sci, nullptr, &s));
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
    vku::write_ppm_rgba(path, w, h, rgba);
}

inline double med_steady(std::vector<double> v) {
    if (v.size() > 1) v.erase(v.begin());
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

inline GpuJtc8Encoder::MatSourceDesc make_mat_desc(const LoadedMaterial& lm) {
    GpuJtc8Encoder::MatSourceDesc d;
    d.alb_path = lm.dds_albedo_path; d.nrm_path = lm.dds_normal_path; d.orm_path = lm.dds_spec_path;
    d.is_spec_gloss = lm.is_spec_gloss; d.is_alpha_masked = lm.is_alpha_masked;
    for (int i = 0; i < 4; ++i) d.baseF[i] = lm.baseF[i];
    d.roughF = lm.roughF; d.metalF = lm.metalF; d.glossF = lm.glossF;
    return d;
}

inline std::vector<VkDescriptorSetLayoutBinding> make_comp_bindings(std::initializer_list<std::pair<VkDescriptorType, uint32_t>> spec) {
    std::vector<VkDescriptorSetLayoutBinding> b;
    b.reserve(spec.size());
    uint32_t idx = 0;
    for (auto [t, c] : spec) b.push_back({idx++, t, c, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    return b;
}

struct SceneSummaryRow {
    std::string scene, device, mode;
    double vram_tex_mb = 0, vram_lru_mb = 0, vram_total_mb = 0, eff_bpp = 0;
    double cold_frame_ms = 0, steady_total_ms = 0, steady_vis_ms = 0;
    double steady_discover_ms = 0, steady_decode_ms = 0, steady_shade_ms = 0;
    double avg_misses_per_frame = 0, max_resident_tiles = 0;
    double render_psnr_f0 = 0, render_psnr_f30 = 0, render_psnr_f59 = 0, render_mae_avg = 0;
};

inline void write_summary_csv(const std::string& path, const std::vector<SceneSummaryRow>& rows) {
    std::ofstream csv(path);
    csv << "scene,device,mode,vram_tex_mb,vram_lru_mb,vram_total_mb,eff_bpp,cold_frame_ms,steady_total_ms,"
        << "steady_vis_ms,steady_discover_ms,steady_decode_ms,steady_shade_ms,avg_misses_per_frame,"
        << "max_resident_tiles,render_psnr_f0,render_psnr_f30,render_psnr_f59,render_mae_avg\n";
    for (const auto& r : rows) {
        csv << r.scene << ",\"" << r.device << "\"," << r.mode << ","
            << r.vram_tex_mb << "," << r.vram_lru_mb << "," << r.vram_total_mb << "," << r.eff_bpp << ","
            << r.cold_frame_ms << "," << r.steady_total_ms << "," << r.steady_vis_ms << ","
            << r.steady_discover_ms << "," << r.steady_decode_ms << "," << r.steady_shade_ms << ","
            << r.avg_misses_per_frame << "," << r.max_resident_tiles << ","
            << r.render_psnr_f0 << "," << r.render_psnr_f30 << "," << r.render_psnr_f59 << "," << r.render_mae_avg << "\n";
    }
}

inline std::vector<uint32_t> build_coplanar_surface_ids(const LoadedScene& scene, float cosThresh);

struct RunModeFlags {
    bool run_uncomp = true, run_bcn = true, run_nntc = true, run_direct = true, run_jtc = true;
    bool msaa4 = false, gpu_direct_enc = true, nntc_default = false, direct_quarter = false, direct_adaptive = true;
    double adaptive_lambda = 1.5e-5;
};

// ---------------------------------------------------------------------------
// Shared Vulkan Scene Harness (geometry, shadow, vis-buffer, MSAA4 classify,
// timed shade flythrough, and JTC-8ch + Persistent LRU flythrough)
// ---------------------------------------------------------------------------
struct SceneGpuHarness {
    static constexpr int SW = 1920, SH = 1080, SHADOW_DIM = 2048;
    static constexpr uint32_t MAX_MISS_PER_MIP = 8192;

    VkSceneCtx vk;
    const LoadedScene* scene = nullptr;
    std::string sceneName, devName;
    uint32_t numMats = 0;
    int numFrames = 60, snapIdx[3]{0, 30, 59};
    bool useMsaa4 = false, compare4kLighting = false;
    double tsPeriodMs = 0.0;
    uint64_t alphaMaskBytes = 0;

    VkSceneCtx::Buf bufVerts{}, bufInds{}, bufTriMat{}, bufFrameU{}, bufEdgeMeta{}, bufEdgePx{}, bufTriSurf{};
    VkSceneCtx::Img imgShadow{}, imgVis{}, imgDepth{}, imgVisMS{}, imgDepthMS{}, imgOut{};
    std::vector<VkSceneCtx::Img> alphaImgs;
    VkSampler sampLinear = VK_NULL_HANDLE, sampAniso16 = VK_NULL_HANDLE, sampAniso16Bias2 = VK_NULL_HANDLE;
    VkSampler sampAniso8Clamp = VK_NULL_HANDLE, sampShadow = VK_NULL_HANDLE;
    VkRenderPass rpShadow = VK_NULL_HANDLE, rpVis = VK_NULL_HANDLE;
    VkFramebuffer fbShadow = VK_NULL_HANDLE, fbVis = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslAlpha = VK_NULL_HANDLE;
    VkDescriptorSet dsAlpha = VK_NULL_HANDLE;
    VkPipelineLayout plShadow = VK_NULL_HANDLE, plVis = VK_NULL_HANDLE;
    VkPipeline pipeShadow = VK_NULL_HANDLE, pipeVis = VK_NULL_HANDLE;
    VkSceneCtx::Pipe clsPipe{};
    VkDescriptorSet dsCls = VK_NULL_HANDLE;

    Vec3 sunDir{};
    Mat4 lightVP{}, proj{};
    std::vector<CameraPose> camPath;

    void init(VkInstance inst, VkPhysicalDevice pd, const LoadedScene& sc,
              const std::string& name, int nFrames, bool msaa4, bool cmp4kMode) {
        scene = &sc; sceneName = name; numMats = uint32_t(sc.materials.size());
        numFrames = nFrames; useMsaa4 = msaa4; compare4kLighting = cmp4kMode;
        snapIdx[0] = 0; snapIdx[1] = nFrames / 2; snapIdx[2] = nFrames - 1;

        vk.init(inst, pd);
        devName = vk.props.deviceName;
        tsPeriodMs = double(vk.props.limits.timestampPeriod) * 1e-6;

        bufVerts = vk.create_buf(sc.vertices.size() * sizeof(SceneVertex),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufInds = vk.create_buf(sc.indices.size() * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufTriMat = vk.create_buf(sc.tri_mat_id.size() * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufFrameU = vk.create_buf(sizeof(FrameUniformsGPU),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buf(bufVerts, sc.vertices.data(), bufVerts.size);
        vk.upload_buf(bufInds, sc.indices.data(), bufInds.size);
        vk.upload_buf(bufTriMat, sc.tri_mat_id.data(), bufTriMat.size);

        sampLinear = vk.create_sampler(false);
        sampAniso16 = vk.create_sampler(true, 16.0f);
        sampAniso16Bias2 = vk.create_sampler(true, 16.0f, false, false, 2.0f);
        sampAniso8Clamp = vk.create_sampler(true, 8.0f, true);
        sampShadow = vk.create_sampler(false, 1.0f, true, true);

        alphaImgs.resize(numMats);
        std::vector<uint8_t> white4(4, 255);
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            const auto& m = sc.materials[mi];
            if (m.is_alpha_masked && (!m.alpha_mask_r8.empty() || !cmp4kMode)) {
                int w = m.pbr.width, h = m.pbr.height;
                std::vector<uint8_t> a = m.alpha_mask_r8;
                if (a.empty()) {
                    a.resize(size_t(w) * h);
                    for (size_t i = 0; i < a.size(); ++i) a[i] = uint8_t(clampf(m.pbr.ch[7][i], 0, 1) * 255.0f + 0.5f);
                }
                alphaImgs[mi] = vk.create_img(w, h, VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
                vk.upload_img_mips(alphaImgs[mi], {a}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                alphaMaskBytes += a.size();
            } else {
                alphaImgs[mi] = vk.create_img(2, 2, VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
                vk.upload_img_mips(alphaImgs[mi], {white4}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
        }

        imgShadow = vk.create_img(SHADOW_DIM, SHADOW_DIM, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
        imgVis = vk.create_img(SW, SH, VK_FORMAT_R32_UINT,
            (useMsaa4 ? VK_IMAGE_USAGE_STORAGE_BIT : (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT)), 1);
        if (!useMsaa4)
            imgDepth = vk.create_img(SW, SH, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
        else {
            imgVisMS = vk.create_img(SW, SH, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_4_BIT);
            imgDepthMS = vk.create_img(SW, SH, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | (cmp4kMode ? VkImageUsageFlags(VK_IMAGE_USAGE_SAMPLED_BIT) : VkImageUsageFlags(0)), 1, VK_IMAGE_ASPECT_DEPTH_BIT, VK_SAMPLE_COUNT_4_BIT);
            bufEdgeMeta = vk.create_buf(32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            bufEdgePx = vk.create_buf(size_t(SW) * SH * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            auto triSurfIds = build_coplanar_surface_ids(sc, 0.998f);
            bufTriSurf = vk.create_buf(triSurfIds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_buf(bufTriSurf, triSurfIds.data(), bufTriSurf.size);
        }
        imgOut = vk.create_img(SW, SH, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgOut.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            if (useMsaa4) VkContext::img_barrier(cmd, imgVis.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        // Shadow & Vis render passes
        {
            VkAttachmentDescription ad{0, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            VkAttachmentReference dref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sp{}; sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; sp.pDepthStencilAttachment = &dref;
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &ad, 1, &sp, 0, nullptr};
            VK_CHECK(vkCreateRenderPass(vk.device, &rpci, nullptr, &rpShadow));
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rpShadow, 1, &imgShadow.view, SHADOW_DIM, SHADOW_DIM, 1};
            VK_CHECK(vkCreateFramebuffer(vk.device, &fbci, nullptr, &fbShadow));
        }
        {
            VkSampleCountFlagBits sm = useMsaa4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
            VkAttachmentDescription ads[2] = {
                {0, VK_FORMAT_R32_UINT, sm, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_UNDEFINED, useMsaa4 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL},
                {0, VK_FORMAT_D32_SFLOAT, sm, VK_ATTACHMENT_LOAD_OP_CLEAR, cmp4kMode ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
                 cmp4kMode ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
            };
            VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sp{}; sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sp.colorAttachmentCount = 1; sp.pColorAttachments = &cref; sp.pDepthStencilAttachment = &dref;
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, ads, 1, &sp, 0, nullptr};
            VK_CHECK(vkCreateRenderPass(vk.device, &rpci, nullptr, &rpVis));
            VkImageView views[2] = {useMsaa4 ? imgVisMS.view : imgVis.view, useMsaa4 ? imgDepthMS.view : imgDepth.view};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rpVis, 2, views, SW, SH, 1};
            VK_CHECK(vkCreateFramebuffer(vk.device, &fbci, nullptr, &fbVis));
        }

        // Alpha descriptor set
        {
            VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorBindingFlags bf = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
            VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, nullptr, 1, &bf};
            VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &bfci, 0, 1, &b};
            VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &ci, nullptr, &dslAlpha));
            dsAlpha = vk.alloc_ds(dslAlpha);
            std::vector<VkDescriptorImageInfo> infos(numMats);
            for (uint32_t i = 0; i < numMats; ++i) infos[i] = {sampLinear, alphaImgs[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet w = vku::w_img(dsAlpha, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, infos.data(), numMats);
            vkUpdateDescriptorSets(vk.device, 1, &w, 0, nullptr);
        }

        auto build_gfx = [&](const char* vs, const char* fs, VkRenderPass rp, uint32_t pcBytes, bool hasColor,
                             uint32_t vw, uint32_t vh, VkSampleCountFlagBits samples, VkPipelineLayout& outPl, VkPipeline& outPipe) {
            VkShaderModule vm = vk.compile_shader(vs, shaderc_glsl_vertex_shader, "gfx.vert");
            VkShaderModule fm = vk.compile_shader(fs, shaderc_glsl_fragment_shader, "gfx.frag");
            VkPipelineShaderStageCreateInfo stages[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr},
            };
            VkVertexInputBindingDescription vbd{0, sizeof(SceneVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription vad[3] = {{0,0,VK_FORMAT_R32G32B32A32_SFLOAT,0}, {1,0,VK_FORMAT_R32G32B32A32_SFLOAT,16}, {2,0,VK_FORMAT_R32G32B32A32_SFLOAT,32}};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbd, 3, vad};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkViewport vp{0, 0, float(vw), float(vh), 0.0f, 1.0f}; VkRect2D scR{{0, 0}, {vw, vh}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &scR};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
            if (!hasColor) { rs.depthBiasEnable = VK_TRUE; rs.depthBiasConstantFactor = 1.5f; rs.depthBiasSlopeFactor = 1.75f; }
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples = samples;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = ds.depthWriteEnable = VK_TRUE;
            ds.depthCompareOp = cmp4kMode ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_LESS;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = hasColor ? 1u : 0u; cb.pAttachments = hasColor ? &cba : nullptr;
            VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, pcBytes};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dslAlpha, 1, &pcr};
            VK_CHECK(vkCreatePipelineLayout(vk.device, &plci, nullptr, &outPl));
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = stages; gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = outPl; gpci.renderPass = rp;
            VK_CHECK(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &outPipe));
            vkDestroyShaderModule(vk.device, vm, nullptr); vkDestroyShaderModule(vk.device, fm, nullptr);
        };
        build_gfx(SHADER_SHADOW_VERT, SHADER_SHADOW_FRAG, rpShadow, 72, false, SHADOW_DIM, SHADOW_DIM, VK_SAMPLE_COUNT_1_BIT, plShadow, pipeShadow);
        build_gfx(SHADER_VIS_VERT, SHADER_VIS_FRAG, rpVis, 76, true, SW, SH, useMsaa4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT, plVis, pipeVis);

        if (cmp4kMode) {
            sunDir = (name == "sponza") ? norm3({0.35f, 0.88f, 0.30f}) : norm3({0.48f, 0.78f, -0.40f});
            Vec3 ctr = (name == "sponza") ? Vec3{0.0f, 4.0f, 0.0f} : Vec3{-8.0f, 4.0f, 12.0f};
            float rad = (name == "sponza") ? 18.0f : 38.0f;
            lightVP = mat4_mul(mat4_ortho_vk(-rad, rad, -rad, rad, 1.0f, rad * 4.0f), mat4_lookat(ctr + sunDir * (rad * 1.5f), ctr, {0, 1, 0}));
        } else {
            sunDir = (name == "sponza") ? norm3({0.32f, 0.88f, 0.35f}) : norm3({-0.55f, 0.72f, -0.42f});
            Vec3 ctr = (name == "sponza") ? Vec3{0.0f, 3.0f, 0.0f} : Vec3{-10.0f, 3.0f, 12.0f};
            float rad = (name == "sponza") ? 18.0f : 36.0f;
            lightVP = mat4_mul(mat4_ortho_vk(-rad, rad, -rad, rad, 1.0f, rad * 4.0f), mat4_lookat(ctr + sunDir * (rad * 2.0f), ctr, {0, 1, 0}));
        }
        for (int w = 0; w < 3; ++w) { VkCommandBuffer cmd = vk.begin_cmd(); record_shadow(cmd); vk.end_submit_wait(cmd); }
        camPath = build_camera_path(name, nFrames);
        proj = mat4_persp_vk(55.0f, float(SW) / float(SH), 0.15f, 250.0f);

        if (useMsaa4) {
            clsPipe = vk.make_comp(build_shader_msaa4_classify(), "msaa4_classify.comp", make_comp_bindings({
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            }), 16);
            dsCls = vk.alloc_ds(clsPipe.dsl);
            VkDescriptorImageInfo iV{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iV1{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo bS{bufTriSurf.buf, 0, VK_WHOLE_SIZE}, bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[5] = {
                vku::w_img(dsCls, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iV), vku::w_buf(dsCls, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bS),
                vku::w_img(dsCls, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iV1), vku::w_buf(dsCls, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bEM),
                vku::w_buf(dsCls, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bEP),
            };
            vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);
        }
    }

    ~SceneGpuHarness() {
        if (!vk.device) return;
        vkDeviceWaitIdle(vk.device);
        if (useMsaa4) {
            if (dsCls) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsCls);
            vk.destroy_pipe(clsPipe);
            vk.destroy_img(imgVisMS); vk.destroy_img(imgDepthMS);
            vk.destroy_buf(bufEdgeMeta); vk.destroy_buf(bufEdgePx); vk.destroy_buf(bufTriSurf);
        }
        if (pipeShadow) vkDestroyPipeline(vk.device, pipeShadow, nullptr);
        if (plShadow) vkDestroyPipelineLayout(vk.device, plShadow, nullptr);
        if (pipeVis) vkDestroyPipeline(vk.device, pipeVis, nullptr);
        if (plVis) vkDestroyPipelineLayout(vk.device, plVis, nullptr);
        if (dsAlpha) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsAlpha);
        if (dslAlpha) vkDestroyDescriptorSetLayout(vk.device, dslAlpha, nullptr);
        if (fbShadow) vkDestroyFramebuffer(vk.device, fbShadow, nullptr);
        if (rpShadow) vkDestroyRenderPass(vk.device, rpShadow, nullptr);
        if (fbVis) vkDestroyFramebuffer(vk.device, fbVis, nullptr);
        if (rpVis) vkDestroyRenderPass(vk.device, rpVis, nullptr);
        for (auto s : {sampLinear, sampAniso16, sampAniso16Bias2, sampAniso8Clamp, sampShadow})
            if (s) vkDestroySampler(vk.device, s, nullptr);
        vk.destroy_img(imgShadow); vk.destroy_img(imgVis); vk.destroy_img(imgDepth); vk.destroy_img(imgOut);
        for (auto& im : alphaImgs) vk.destroy_img(im);
        vk.destroy_buf(bufVerts); vk.destroy_buf(bufInds); vk.destroy_buf(bufTriMat); vk.destroy_buf(bufFrameU);
    }

    FrameUniformsGPU make_frame_u(int fi) const {
        FrameUniformsGPU fu{};
        Mat4 vp = mat4_mul(proj, mat4_lookat(camPath[fi].eye, camPath[fi].target, {0, 1, 0}));
        std::memcpy(fu.viewProj, vp.m, 64); std::memcpy(fu.lightVP, lightVP.m, 64);
        fu.camPos[0] = camPath[fi].eye.x; fu.camPos[1] = camPath[fi].eye.y; fu.camPos[2] = camPath[fi].eye.z; fu.camPos[3] = 1.0f;
        fu.sunDir[0] = sunDir.x; fu.sunDir[1] = sunDir.y; fu.sunDir[2] = sunDir.z;
        if (compare4kLighting) {
            fu.sunColor[0] = 3.2f; fu.sunColor[1] = 2.95f; fu.sunColor[2] = 2.65f;
            fu.skyColor[0] = 0.55f; fu.skyColor[1] = 0.72f; fu.skyColor[2] = 0.98f;
            fu.groundColor[0] = 0.30f; fu.groundColor[1] = 0.25f; fu.groundColor[2] = 0.20f;
        } else {
            fu.sunColor[0] = 3.2f; fu.sunColor[1] = 2.95f; fu.sunColor[2] = 2.55f; fu.sunColor[3] = 1.0f;
            fu.skyColor[0] = 0.36f; fu.skyColor[1] = 0.48f; fu.skyColor[2] = 0.72f; fu.skyColor[3] = 1.0f;
            fu.groundColor[0] = 0.24f; fu.groundColor[1] = 0.20f; fu.groundColor[2] = 0.16f; fu.groundColor[3] = 1.0f;
        }
        fu.screenW = SW; fu.screenH = SH; fu.frameIdx = uint32_t(fi + 1); fu.maxMissPerMip = MAX_MISS_PER_MIP;
        return fu;
    }

    void record_shadow(VkCommandBuffer cmd) const {
        VkClearValue cv{}; cv.depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rpShadow, fbShadow, {{0, 0}, {SHADOW_DIM, SHADOW_DIM}}, 1, &cv};
        vkCmdBeginRenderPass(cmd, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeShadow);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plShadow, 0, 1, &dsAlpha, 0, nullptr);
        VkDeviceSize off = 0; vkCmdBindVertexBuffers(cmd, 0, 1, &bufVerts.buf, &off);
        vkCmdBindIndexBuffer(cmd, bufInds.buf, 0, VK_INDEX_TYPE_UINT32);
        struct { float m[16]; uint32_t matId, masked; } pc{}; std::memcpy(pc.m, lightVP.m, 64);
        for (const auto& dr : scene->draws) {
            pc.matId = dr.matId; pc.masked = dr.isAlphaMasked ? 1u : 0u;
            vkCmdPushConstants(cmd, plShadow, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            vkCmdDrawIndexed(cmd, dr.indexCount, 1, dr.firstIndex, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
    }

    void record_vis(VkCommandBuffer cmd, const FrameUniformsGPU& fu) const {
        VkClearValue cvs[2]{}; cvs[0].color.uint32[0] = 0u; cvs[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rpVis, fbVis, {{0, 0}, {SW, SH}}, 2, cvs};
        vkCmdBeginRenderPass(cmd, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeVis);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plVis, 0, 1, &dsAlpha, 0, nullptr);
        VkDeviceSize off = 0; vkCmdBindVertexBuffers(cmd, 0, 1, &bufVerts.buf, &off);
        vkCmdBindIndexBuffer(cmd, bufInds.buf, 0, VK_INDEX_TYPE_UINT32);
        struct { float m[16]; uint32_t firstTri, matId, masked; } pc{}; std::memcpy(pc.m, fu.viewProj, 64);
        for (const auto& dr : scene->draws) {
            pc.firstTri = dr.firstIndex / 3u; pc.matId = dr.matId; pc.masked = dr.isAlphaMasked ? 1u : 0u;
            vkCmdPushConstants(cmd, plVis, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            vkCmdDrawIndexed(cmd, dr.indexCount, 1, dr.firstIndex, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
    }

    void record_classify(VkCommandBuffer cmd, uint32_t collectStats = 0u) const {
        uint32_t initMeta[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
        vkCmdUpdateBuffer(cmd, bufEdgeMeta.buf, 0, sizeof(initMeta), initMeta);
        VkMemoryBarrier ub{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &ub, 0, nullptr, 0, nullptr);
        struct { uint32_t w, h, stats, pad; } pc{uint32_t(SW), uint32_t(SH), collectStats, 0u};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, clsPipe.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, clsPipe.pl, 0, 1, &dsCls, 0, nullptr);
        vkCmdPushConstants(cmd, clsPipe.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
        vku::barrier_comp(cmd, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
    }

    void record_vis_and_classify(VkCommandBuffer cmd, const FrameUniformsGPU& fu) const {
        record_vis(cmd, fu);
        if (useMsaa4) { VkContext::compute_barrier(cmd); record_classify(cmd, 0u); }
    }

    // Build 1x + optional 4x MSAA shade descriptor layout bindings for modes with bindings 0..9 (+ 10..12 for MSAA4)
    std::vector<VkDescriptorSetLayoutBinding> shade_bindings(int msaa, VkDescriptorType b7, uint32_t c7, uint32_t c8, uint32_t c9) const {
        auto b = make_comp_bindings({
            {msaa == 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
            {b7, c7}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, c8}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, c9},
        });
        if (msaa != 1)
            for (uint32_t k = 10; k <= 12; ++k) b.push_back({k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        return b;
    }

    // Write bindings 0..6 (+ optional 10..12 for MSAA4) and caller-supplied 7..9 onto ds
    void update_shade_ds(VkDescriptorSet ds, int msaa, const VkWriteDescriptorSet& w7,
                         const VkDescriptorImageInfo* i8, const VkDescriptorImageInfo* i9) const {
        VkDescriptorImageInfo iV1{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iVms{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE}, bI{bufInds.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE}, bU{bufFrameU.buf, 0, sizeof(FrameUniformsGPU)};
        VkDescriptorBufferInfo bEM{bufEdgeMeta.buf, 0, 32}, bEP{bufEdgePx.buf, 0, VK_WHOLE_SIZE}, bTS{bufTriSurf.buf, 0, VK_WHOLE_SIZE};
        std::vector<VkWriteDescriptorSet> ws = {
            msaa == 1 ? vku::w_img(ds, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iV1)
                      : vku::w_img(ds, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVms),
            vku::w_buf(ds, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bV), vku::w_buf(ds, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bI),
            vku::w_buf(ds, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bM), vku::w_buf(ds, 4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bU),
            vku::w_img(ds, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh), vku::w_img(ds, 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut),
            w7, vku::w_img(ds, 8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i8, numMats),
            vku::w_img(ds, 9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, i9, numMats),
        };
        if (msaa != 1) {
            ws.push_back(vku::w_buf(ds, 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bEM));
            ws.push_back(vku::w_buf(ds, 11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bEP));
            ws.push_back(vku::w_buf(ds, 12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bTS));
        }
        vkUpdateDescriptorSets(vk.device, uint32_t(ws.size()), ws.data(), 0, nullptr);
    }

    // Run 20-frame warmup + N-frame timed vis+shade flythrough, capturing snapshots & PSNR
    SceneSummaryRow run_shade_flythrough(const VkSceneCtx::Pipe& p1, VkDescriptorSet ds1,
                                         const VkSceneCtx::Pipe& pMS, VkDescriptorSet dsMS,
                                         const std::string& modeName, uint64_t texBytes, uint64_t refMip0Px,
                                         bool classifyInsideShade, bool storeRef,
                                         std::array<std::vector<uint8_t>, 3>* refFrames,
                                         std::array<std::vector<uint8_t>, 3>* outSnaps,
                                         const std::string& renderPpm, const std::string& diffPpm) {
        auto dispatchShade = [&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pl, 0, 1, &ds1, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMS.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMS.pl, 0, 1, &dsMS, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
        };
        for (int wm = 0; wm < 20; ++wm) {
            auto fu = make_frame_u(0); vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            record_vis_and_classify(cmd, fu);
            if (!useMsaa4) VkContext::compute_barrier(cmd);
            dispatchShade(cmd);
            vk.end_submit_wait(cmd);
        }
        std::vector<double> visMs, shadeMs, totMs;
        double psnrs[3] = {storeRef ? 99.0 : 0.0, storeRef ? 99.0 : 0.0, storeRef ? 99.0 : 0.0};
        double mae_sum = 0.0;
        for (int fi = 0; fi < numFrames; ++fi) {
            auto fu = make_frame_u(fi); vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            vkCmdResetQueryPool(cmd, vk.queryPool, 0, 4);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);
            if (classifyInsideShade) record_vis(cmd, fu);
            else                     record_vis_and_classify(cmd, fu);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);
            if (classifyInsideShade) { VkContext::compute_barrier(cmd); if (useMsaa4) record_classify(cmd, 0u); }
            else if (!useMsaa4)      VkContext::compute_barrier(cmd);
            dispatchShade(cmd);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 2);
            vk.end_submit_wait(cmd);

            uint64_t ts[3]{};
            vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 3, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            double vms = double(ts[1] - ts[0]) * tsPeriodMs, sms = double(ts[2] - ts[1]) * tsPeriodMs;
            visMs.push_back(vms); shadeMs.push_back(sms); totMs.push_back(vms + sms);

            for (int si = 0; si < 3; ++si) {
                if (fi != snapIdx[si]) continue;
                std::vector<uint8_t> rgba(SW * SH * 4);
                vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
                if (outSnaps) (*outSnaps)[si] = rgba;
                if (storeRef && refFrames) (*refFrames)[si] = rgba;
                else if (refFrames && !(*refFrames)[si].empty()) {
                    double mae = 0;
                    psnrs[si] = compute_frame_psnr_and_diff((*refFrames)[si], rgba, SW, SH, si == 1 ? diffPpm : "", mae);
                    mae_sum += mae;
                }
                if (si == 1 && !renderPpm.empty()) save_rgba_as_ppm(renderPpm, SW, SH, rgba);
            }
        }
        SceneSummaryRow row{};
        row.scene = sceneName; row.device = devName; row.mode = modeName;
        row.vram_tex_mb = row.vram_total_mb = double(texBytes) / 1e6;
        row.eff_bpp = double(texBytes * 8ull) / double(refMip0Px);
        row.cold_frame_ms = totMs[0];
        row.steady_vis_ms = med_steady(visMs); row.steady_shade_ms = med_steady(shadeMs); row.steady_total_ms = med_steady(totMs);
        row.render_psnr_f0 = psnrs[0]; row.render_psnr_f30 = psnrs[1]; row.render_psnr_f59 = psnrs[2];
        row.render_mae_avg = mae_sum / 3.0;
        return row;
    }

    // Run JTC-8ch + Persistent GPU LRU flythrough (shared between 1x/4x benchmark & 4K MSAA4 comparison)
    SceneSummaryRow run_jtc8_lru_flythrough(std::vector<JTC8MaterialEncoded>& jtcMats, const std::string& modeName,
                                            const std::string& csvPath, bool gpuBaseMips, bool freeHostAfterUpload,
                                            bool classifyInsideDiscover,
                                            const std::array<std::vector<uint8_t>, 3>* refFrames,
                                            std::array<std::vector<uint8_t>, 3>* outSnaps,
                                            const std::string& renderPpm, const std::string& diffPpm,
                                            double* outColdDecMs = nullptr, uint32_t outColdMiss[3] = nullptr) {
        JTC8SceneBundle bundle = build_jtc8_scene_bundle(jtcMats, alphaMaskBytes);
        auto make_ssbo = [&](const void* data, size_t bytes) {
            auto b = vk.create_buf(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (data) vk.upload_buf(b, data, bytes);
            return b;
        };
        auto bufMeta = make_ssbo(bundle.metas.data(), bundle.metas.size() * sizeof(JTC8MatMetaGPU));
        auto bufVTileInfo = make_ssbo(bundle.vtile_info.data(), bundle.vtile_info.size() * sizeof(JTC8SceneBundle::VTileInfoGPU));
        auto bufDir = make_ssbo(bundle.global_dir.data(), bundle.global_dir.size() * 4);
        auto bufPay = make_ssbo(bundle.global_payload.data(), bundle.global_payload.size() * 4);

        std::vector<VkSceneCtx::Img> base0(numMats), base1(numMats);
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            const auto& jm = jtcMats[mi];
            if (gpuBaseMips) {
                uint32_t bmips = 1u + uint32_t(std::floor(std::log2(double(std::max(jm.base_w, jm.base_h)))));
                VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                base0[mi] = vk.create_img(jm.base_w, jm.base_h, VK_FORMAT_R8G8B8A8_UNORM, u, bmips);
                base1[mi] = vk.create_img(jm.base_w, jm.base_h, VK_FORMAT_R8G8B8A8_UNORM, u, bmips);
                vk.upload_img_gpu_mips(base0[mi], jm.base_rgba0.data(), jm.base_rgba0.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_img_gpu_mips(base1[mi], jm.base_rgba1.data(), jm.base_rgba1.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            } else {
                auto build_u8_mips = [](const std::vector<uint8_t>& m0, int w, int h) {
                    std::vector<std::vector<uint8_t>> chain{m0};
                    for (int cw = w, ch = h; cw > 1 || ch > 1; ) {
                        int nw = std::max(1, cw / 2), nh = std::max(1, ch / 2);
                        std::vector<uint8_t> nxt(size_t(nw) * nh * 4);
                        resample_rgba8(chain.back().data(), cw, ch, nxt.data(), nw, nh);
                        chain.push_back(std::move(nxt)); cw = nw; ch = nh;
                    }
                    return chain;
                };
                auto c0 = build_u8_mips(jm.base_rgba0, jm.base_w, jm.base_h);
                auto c1 = build_u8_mips(jm.base_rgba1, jm.base_w, jm.base_h);
                base0[mi] = vk.create_img(jm.base_w, jm.base_h, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(c0.size()));
                base1[mi] = vk.create_img(jm.base_w, jm.base_h, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(c1.size()));
                vk.upload_img_mips(base0[mi], c0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_img_mips(base1[mi], c1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
        }
        if (freeHostAfterUpload) { jtcMats.clear(); jtcMats.shrink_to_fit(); }

        auto imgLru0 = vk.create_img(LRU_ATLAS_W, LRU_ATLAS_H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        auto imgLru1 = vk.create_img(LRU_ATLAS_W, LRU_ATLAS_H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgLru0.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            VkContext::img_barrier(cmd, imgLru1.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        uint32_t vtN = std::max(1u, bundle.total_vtiles);
        std::vector<uint32_t> invVT(vtN, INVALID_SLOT), zeroVT(vtN, 0u), invSlots(LRU_NUM_SLOTS, INVALID_SLOT);
        uint32_t zero4[4]{}; LruStateReadback zState{};
        auto bufPageTbl  = make_ssbo(invVT.data(), vtN * 4);
        auto bufLastUsed = make_ssbo(zeroVT.data(), vtN * 4);
        auto bufQueued   = make_ssbo(zeroVT.data(), vtN * 4);
        auto bufMissCnt  = make_ssbo(zero4, 16);
        auto bufMissQ    = vk.create_buf(3 * MAX_MISS_PER_MIP * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufSlotOwn  = make_ssbo(invSlots.data(), LRU_NUM_SLOTS * 4);
        auto bufLruState = vk.create_buf(sizeof(LruStateReadback), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buf(bufLruState, &zState, sizeof(zState));
        auto bufJobs     = vk.create_buf(3 * MAX_MISS_PER_MIP * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto bufIndirect = vk.create_buf(3 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        auto discBnds = [&](int msaa) {
            auto b = make_comp_bindings({
                {msaa == 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            });
            if (msaa != 1) for (uint32_t k = 11; k <= 13; ++k) b.push_back({k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            return b;
        };
        auto shadeBnds = [&](int msaa) {
            auto b = make_comp_bindings({
                {msaa == 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats},
            });
            if (msaa != 1) for (uint32_t k = 13; k <= 15; ++k) b.push_back({k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            return b;
        };
        auto pDisc  = vk.make_comp(build_shader_lru_discover(1), "lru_disc_1x.comp", discBnds(1));
        auto pDiscE = useMsaa4 ? vk.make_comp(build_shader_lru_discover(2), "lru_disc_ms4.comp", discBnds(2)) : VkSceneCtx::Pipe{};
        auto pAlloc = vk.make_comp(SHADER_LRU_ALLOC, "lru_alloc.comp", make_comp_bindings({
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
        }), 16);
        auto pDec   = vk.make_comp(build_shader_jtc8_decode_tile(), "jtc8_dec.comp", make_comp_bindings({
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},  {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats},
        }), 8);
        auto pShade  = vk.make_comp(build_shader_shade_jtc8_lru(1), "shade_jtc8_1x.comp", shadeBnds(1));
        auto pShadeE = useMsaa4 ? vk.make_comp(build_shader_shade_jtc8_lru(2), "shade_jtc8_ms4.comp", shadeBnds(2)) : VkSceneCtx::Pipe{};

        VkDescriptorSet dsDisc = vk.alloc_ds(pDisc.dsl), dsAlloc = vk.alloc_ds(pAlloc.dsl);
        VkDescriptorSet dsDec = vk.alloc_ds(pDec.dsl), dsShade = vk.alloc_ds(pShade.dsl);
        VkDescriptorSet dsDiscE = useMsaa4 ? vk.alloc_ds(pDiscE.dsl) : VK_NULL_HANDLE;
        VkDescriptorSet dsShadeE = useMsaa4 ? vk.alloc_ds(pShadeE.dsl) : VK_NULL_HANDLE;

        VkDescriptorImageInfo iVis{VK_NULL_HANDLE, imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iL0i{VK_NULL_HANDLE, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL}, iL1i{VK_NULL_HANDLE, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iL0l{sampLinear, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL}, iL1l{sampLinear, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iL0a{sampAniso8Clamp, imgLru0.view, VK_IMAGE_LAYOUT_GENERAL}, iL1a{sampAniso8Clamp, imgLru1.view, VK_IMAGE_LAYOUT_GENERAL};
        std::vector<VkDescriptorImageInfo> iB0L(numMats), iB1L(numMats), iB0A(numMats), iB1A(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            iB0L[i] = {sampLinear, base0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB1L[i] = {sampLinear, base1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB0A[i] = {sampAniso16, base0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iB1A[i] = {sampAniso16, base1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkDescriptorBufferInfo bV{bufVerts.buf,0,VK_WHOLE_SIZE}, bI{bufInds.buf,0,VK_WHOLE_SIZE}, bM{bufTriMat.buf,0,VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bMeta{bufMeta.buf,0,VK_WHOLE_SIZE}, bVti{bufVTileInfo.buf,0,VK_WHOLE_SIZE}, bDir{bufDir.buf,0,VK_WHOLE_SIZE}, bPay{bufPay.buf,0,VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bU{bufFrameU.buf,0,sizeof(FrameUniformsGPU)}, bPT{bufPageTbl.buf,0,VK_WHOLE_SIZE}, bLU{bufLastUsed.buf,0,VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bQ{bufQueued.buf,0,VK_WHOLE_SIZE}, bMC{bufMissCnt.buf,0,VK_WHOLE_SIZE}, bMQ{bufMissQ.buf,0,VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bSO{bufSlotOwn.buf,0,VK_WHOLE_SIZE}, bLS{bufLruState.buf,0,VK_WHOLE_SIZE}, bDJ{bufJobs.buf,0,VK_WHOLE_SIZE}, bIC{bufIndirect.buf,0,VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bEM{bufEdgeMeta.buf,0,32}, bEP{bufEdgePx.buf,0,VK_WHOLE_SIZE}, bTS{bufTriSurf.buf,0,VK_WHOLE_SIZE};

        auto writeDisc = [&](VkDescriptorSet ds, int msaa) {
            std::vector<VkWriteDescriptorSet> w = {
                msaa == 1 ? vku::w_img(ds,0,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,&iVis) : vku::w_img(ds,0,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,&iVisMS),
                vku::w_buf(ds,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bV), vku::w_buf(ds,2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bI),
                vku::w_buf(ds,3,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bM), vku::w_buf(ds,4,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bMeta),
                vku::w_buf(ds,5,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,&bU), vku::w_buf(ds,6,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bPT),
                vku::w_buf(ds,7,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bLU), vku::w_buf(ds,8,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bQ),
                vku::w_buf(ds,9,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bMC), vku::w_buf(ds,10,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bMQ),
            };
            if (msaa != 1) { w.push_back(vku::w_buf(ds,11,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bEM)); w.push_back(vku::w_buf(ds,12,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bEP)); w.push_back(vku::w_buf(ds,13,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bTS)); }
            vkUpdateDescriptorSets(vk.device, uint32_t(w.size()), w.data(), 0, nullptr);
        };
        auto writeShade = [&](VkDescriptorSet ds, int msaa) {
            std::vector<VkWriteDescriptorSet> w = {
                msaa == 1 ? vku::w_img(ds,0,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,&iVis) : vku::w_img(ds,0,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,&iVisMS),
                vku::w_buf(ds,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bV), vku::w_buf(ds,2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bI),
                vku::w_buf(ds,3,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bM), vku::w_buf(ds,4,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bMeta),
                vku::w_buf(ds,5,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,&bU), vku::w_buf(ds,6,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bPT),
                vku::w_img(ds,7,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,&iL0a), vku::w_img(ds,8,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,&iL1a),
                vku::w_img(ds,9,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,&iSh), vku::w_img(ds,10,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,&iOut),
                vku::w_img(ds,11,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,iB0A.data(),numMats), vku::w_img(ds,12,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,iB1A.data(),numMats),
            };
            if (msaa != 1) { w.push_back(vku::w_buf(ds,13,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bEM)); w.push_back(vku::w_buf(ds,14,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bEP)); w.push_back(vku::w_buf(ds,15,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bTS)); }
            vkUpdateDescriptorSets(vk.device, uint32_t(w.size()), w.data(), 0, nullptr);
        };
        writeDisc(dsDisc, 1); writeShade(dsShade, 1);
        if (useMsaa4) { writeDisc(dsDiscE, 2); writeShade(dsShadeE, 2); }
        {
            VkWriteDescriptorSet wa[9] = {
                vku::w_buf(dsAlloc,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bPT), vku::w_buf(dsAlloc,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bLU),
                vku::w_buf(dsAlloc,2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bQ),  vku::w_buf(dsAlloc,3,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bMC),
                vku::w_buf(dsAlloc,4,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bMQ), vku::w_buf(dsAlloc,5,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bSO),
                vku::w_buf(dsAlloc,6,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bLS), vku::w_buf(dsAlloc,7,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bDJ),
                vku::w_buf(dsAlloc,8,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bIC),
            };
            vkUpdateDescriptorSets(vk.device, 9, wa, 0, nullptr);
            VkWriteDescriptorSet wd[12] = {
                vku::w_buf(dsDec,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bMeta), vku::w_buf(dsDec,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bVti),
                vku::w_buf(dsDec,2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bDir),  vku::w_buf(dsDec,3,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bPay),
                vku::w_buf(dsDec,4,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bPT),   vku::w_buf(dsDec,5,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,&bDJ),
                vku::w_img(dsDec,6,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,&iL0i),   vku::w_img(dsDec,7,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,&iL1i),
                vku::w_img(dsDec,8,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,&iL0l), vku::w_img(dsDec,9,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,&iL1l),
                vku::w_img(dsDec,10,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,iB0L.data(),numMats), vku::w_img(dsDec,11,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,iB1L.data(),numMats),
            };
            vkUpdateDescriptorSets(vk.device, 12, wd, 0, nullptr);
        }

        // Wake GPU out of idle P8 clock state before timing cold Frame 0
        {
            auto fu0 = make_frame_u(0); vk.upload_buf(bufFrameU, &fu0, sizeof(fu0));
            for (int w = 0; w < (classifyInsideDiscover ? 30 : 40); ++w) {
                VkCommandBuffer cmd = vk.begin_cmd();
                if (classifyInsideDiscover) record_vis(cmd, fu0);
                else { record_vis_and_classify(cmd, fu0); record_shadow(cmd); }
                vk.end_submit_wait(cmd);
            }
        }

        std::ofstream fly_csv(csvPath);
        fly_csv << "frame,vis_ms,discover_ms,alloc_ms,decode_ms,shade_ms,total_ms,miss_m2,miss_m1,miss_m0,evictions,resident\n";
        std::vector<FrameMetrics> fms(numFrames);
        double psnrs[3]{}, mae_sum = 0.0;

        for (int fi = 0; fi < numFrames; ++fi) {
            auto fu = make_frame_u(fi); vk.upload_buf(bufFrameU, &fu, sizeof(fu));
            VkCommandBuffer cmd = vk.begin_cmd();
            vkCmdResetQueryPool(cmd, vk.queryPool, 0, 8);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);
            if (classifyInsideDiscover) record_vis(cmd, fu);
            else                        record_vis_and_classify(cmd, fu);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);
            if (classifyInsideDiscover) { VkContext::compute_barrier(cmd); if (useMsaa4) record_classify(cmd, 0u); }

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDisc.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDisc.pl, 0, 1, &dsDisc, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDiscE.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDiscE.pl, 0, 1, &dsDiscE, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 2);
            VkContext::compute_barrier(cmd);

            struct { uint32_t fi, maxM, nSlots, pad; } allocPc{fu.frameIdx, MAX_MISS_PER_MIP, uint32_t(LRU_NUM_SLOTS), 0u};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pAlloc.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pAlloc.pl, 0, 1, &dsAlloc, 0, nullptr);
            vkCmdPushConstants(cmd, pAlloc.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(allocPc), &allocPc);
            vkCmdDispatch(cmd, 1, 1, 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 3);

            vku::barrier_comp(cmd, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDec.pl, 0, 1, &dsDec, 0, nullptr);
            for (int m = 2; m >= 0; --m) {
                struct { uint32_t mip, maxM; } decPc{uint32_t(m), MAX_MISS_PER_MIP};
                vkCmdPushConstants(cmd, pDec.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(decPc), &decPc);
                vkCmdDispatchIndirect(cmd, bufIndirect.buf, VkDeviceSize(m) * 16u);
                VkContext::compute_barrier(cmd);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 4);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pShade.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pShade.pl, 0, 1, &dsShade, 0, nullptr);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            if (useMsaa4) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pShadeE.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pShadeE.pl, 0, 1, &dsShadeE, 0, nullptr);
                vkCmdDispatchIndirect(cmd, bufEdgeMeta.buf, 0);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 5);
            vk.end_submit_wait(cmd);

            uint64_t ts[6]{}; vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 6, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            LruStateReadback st{}; vk.download_buf(bufLruState, &st, sizeof(st));
            FrameMetrics fm{0.0, double(ts[1]-ts[0])*tsPeriodMs, double(ts[2]-ts[1])*tsPeriodMs, double(ts[3]-ts[2])*tsPeriodMs,
                            double(ts[4]-ts[3])*tsPeriodMs, double(ts[5]-ts[4])*tsPeriodMs, double(ts[5]-ts[0])*tsPeriodMs,
                            st.frameMissesM2, st.frameMissesM1, st.frameMissesM0, st.frameEvictions, st.residentCount};
            fms[fi] = fm;
            fly_csv << fi << "," << fm.vis_ms << "," << fm.discover_ms << "," << fm.lru_alloc_ms << "," << fm.decode_ms << ","
                    << fm.shade_ms << "," << fm.total_ms << "," << fm.misses_m2 << "," << fm.misses_m1 << "," << fm.misses_m0 << ","
                    << fm.evictions << "," << fm.resident << "\n";

            for (int si = 0; si < 3; ++si) {
                if (fi != snapIdx[si]) continue;
                std::vector<uint8_t> rgba(SW * SH * 4);
                vk.download_img(imgOut, VK_IMAGE_LAYOUT_GENERAL, rgba.data(), rgba.size());
                if (outSnaps) (*outSnaps)[si] = rgba;
                if (refFrames && !(*refFrames)[si].empty()) {
                    double mae = 0;
                    psnrs[si] = compute_frame_psnr_and_diff((*refFrames)[si], rgba, SW, SH, si == 1 ? diffPpm : "", mae);
                    mae_sum += mae;
                }
                if (si == 1 && !renderPpm.empty()) save_rgba_as_ppm(renderPpm, SW, SH, rgba);
            }
        }
        fly_csv.close();

        auto med_f = [&](auto fn) { std::vector<double> v; for (int i = 1; i < numFrames; ++i) v.push_back(fn(fms[i])); std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        double avgM = 0; uint32_t maxR = 0;
        for (int i = 1; i < numFrames; ++i) { avgM += double(fms[i].misses_m2 + fms[i].misses_m1 + fms[i].misses_m0); maxR = std::max(maxR, fms[i].resident); }
        avgM /= double(std::max(1, numFrames - 1));
        uint64_t compBytes = bundle.total_payload_bytes + bundle.total_dir_bytes + bundle.total_base_bytes + bundle.total_meta_bytes + bundle.total_alpha_mask_bytes;
        double lruMb = double(size_t(LRU_ATLAS_W) * LRU_ATLAS_H * 4 * 2) / 1e6;

        if (outColdDecMs) *outColdDecMs = fms[0].decode_ms;
        if (outColdMiss) { outColdMiss[0] = fms[0].misses_m2; outColdMiss[1] = fms[0].misses_m1; outColdMiss[2] = fms[0].misses_m0; }

        SceneSummaryRow row{};
        row.scene = sceneName; row.device = devName; row.mode = modeName;
        row.vram_tex_mb = double(compBytes) / 1e6; row.vram_lru_mb = lruMb; row.vram_total_mb = row.vram_tex_mb + lruMb;
        row.eff_bpp = bundle.avg_bpp_compressed_only();
        row.cold_frame_ms = fms[0].total_ms;
        row.steady_vis_ms = med_f([](const FrameMetrics& m) { return m.vis_ms; });
        row.steady_discover_ms = med_f([](const FrameMetrics& m) { return m.discover_ms + m.lru_alloc_ms; });
        row.steady_decode_ms = med_f([](const FrameMetrics& m) { return m.decode_ms; });
        row.steady_shade_ms = med_f([](const FrameMetrics& m) { return m.shade_ms; });
        row.steady_total_ms = med_f([](const FrameMetrics& m) { return m.total_ms; });
        row.avg_misses_per_frame = avgM; row.max_resident_tiles = double(maxR);
        row.render_psnr_f0 = psnrs[0]; row.render_psnr_f30 = psnrs[1]; row.render_psnr_f59 = psnrs[2]; row.render_mae_avg = mae_sum / 3.0;

        for (auto ds : {dsDisc, dsAlloc, dsDec, dsShade, dsDiscE, dsShadeE})
            if (ds) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &ds);
        for (auto* p : {&pDisc, &pAlloc, &pDec, &pShade, &pDiscE, &pShadeE}) vk.destroy_pipe(*p);
        for (auto* b : {&bufMeta, &bufVTileInfo, &bufDir, &bufPay, &bufPageTbl, &bufLastUsed, &bufQueued, &bufMissCnt, &bufMissQ, &bufSlotOwn, &bufLruState, &bufJobs, &bufIndirect})
            vk.destroy_buf(*b);
        vk.destroy_img(imgLru0); vk.destroy_img(imgLru1);
        for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(base0[i]); vk.destroy_img(base1[i]); }
        return row;
    }
};

// ---------------------------------------------------------------------------
// Run benchmark (Uncompressed, HW BC1+BC5+BC1, NNTC, JTC-Direct-BC7, and/or JTC-8ch + LRU)
// Supports both 1x and 4x MSAA (2-pass compacted surface-merged visibility buffer)!
// ---------------------------------------------------------------------------
inline std::vector<SceneSummaryRow> run_scene_benchmark(VkInstance inst, VkPhysicalDevice pd,
                                                        const std::string& scene_name, const std::string& gltf_path,
                                                        int max_tex_dim, float jtc_q_base, int num_frames,
                                                        bool save_previews, RunModeFlags flags = {}) {
    const int SW = SceneGpuHarness::SW, SH = SceneGpuHarness::SH;
    const bool useMsaa4 = flags.msaa4;
    const std::string msTag = useMsaa4 ? "msaa4_" : "";
    const bool stream_jtc_encode = (!flags.run_uncomp && !flags.run_bcn && !flags.run_nntc && !flags.run_direct && flags.run_jtc);
    std::vector<JTC8MaterialEncoded> streamedJtcMats;
    double streamedEncodeSec = 0.0;

    LoadedScene scene;
    {
        VkContext tmpVk; tmpVk.init(inst, pd);
        GpuDdsDecoder ddsDec; ddsDec.init(&tmpVk);
        if (stream_jtc_encode) {
            std::cout << "  GPU-accelerated 8-channel JTC encode (max_dim=" << max_tex_dim
                      << ", q=" << std::fixed << std::setprecision(3) << jtc_q_base << ")...\n";
            auto t0 = std::chrono::steady_clock::now();
            scene = load_gltf_scene(scene_name, gltf_path, max_tex_dim, ddsDec, nullptr, false, /*load_pixels=*/false);
            GpuJtc8Encoder gpuEnc; gpuEnc.init(&tmpVk);
            streamedJtcMats.resize(scene.materials.size());
            for (size_t mi = 0; mi < scene.materials.size(); ++mi) {
                auto& lm = scene.materials[mi];
                int nw = 64, nh = 64;
                streamedJtcMats[mi] = gpuEnc.encode_material_gpu(make_mat_desc(lm), max_tex_dim, 1.0f, jtc_q_base, 0.14f, lm.alpha_mask_r8, nw, nh);
                lm.native_w = nw; lm.native_h = nh;
                lm.pbr.width = streamedJtcMats[mi].width; lm.pbr.height = streamedJtcMats[mi].height;
                scene.native_mip0_pixels += uint64_t(nw) * uint64_t(nh);
                if ((mi + 1) % 25 == 0) std::cout << "    GPU-encoded " << (mi + 1) << "/" << scene.materials.size() << " materials...\r" << std::flush;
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

    SceneGpuHarness H;
    H.init(inst, pd, scene, scene_name, num_frames, useMsaa4, /*cmp4kMode=*/false);
    auto& vk = H.vk;

    std::cout << "\n====================================================================\n";
    std::cout << "  Scene: " << scene_name << " | GPU: " << H.devName << "\n";
    std::cout << "  Tris: " << (scene.indices.size() / 3) << " | Unique Mats: " << numMats
              << " | Mip0 Mpx: " << std::fixed << std::setprecision(1) << (total_mip0_px / 1e6) << "\n";
    std::cout << "====================================================================\n";

    std::vector<SceneSummaryRow> summaries;
    std::array<std::vector<uint8_t>, 3> refFrames;

    std::vector<uint8_t> visibleMats(numMats, 1);
    if (flags.run_nntc) {
        auto pMark = vk.make_comp(useMsaa4 ? SHADER_MARK_VISIBLE_MATS_MS4 : SHADER_MARK_VISIBLE_MATS_1X, "mark_vis.comp", make_comp_bindings({
            {useMsaa4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
        }), 8);
        auto bufUsed = vk.create_buf(numMats * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        std::vector<uint32_t> zeros(numMats, 0); vk.upload_buf(bufUsed, zeros.data(), bufUsed.size);
        VkDescriptorSet dsMark = vk.alloc_ds(pMark.dsl);
        VkDescriptorImageInfo iV = useMsaa4
            ? VkDescriptorImageInfo{H.sampLinear, H.imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
            : VkDescriptorImageInfo{VK_NULL_HANDLE, H.imgVis.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bM{H.bufTriMat.buf, 0, VK_WHOLE_SIZE}, bU{bufUsed.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[3] = {
            vku::w_img(dsMark, 0, useMsaa4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iV),
            vku::w_buf(dsMark, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bM), vku::w_buf(dsMark, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bU),
        };
        vkUpdateDescriptorSets(vk.device, 3, w, 0, nullptr);
        for (int fi = 0; fi < num_frames; ++fi) {
            auto fu = H.make_frame_u(fi);
            VkCommandBuffer cmd = vk.begin_cmd();
            H.record_vis(cmd, fu);
            VkContext::compute_barrier(cmd);
            struct { uint32_t w, h; } pc{uint32_t(SW), uint32_t(SH)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMark.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pMark.pl, 0, 1, &dsMark, 0, nullptr);
            vkCmdPushConstants(cmd, pMark.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            vk.end_submit_wait(cmd);
        }
        vk.download_buf(bufUsed, zeros.data(), bufUsed.size);
        uint32_t visCnt = 0;
        for (uint32_t i = 0; i < numMats; ++i) { visibleMats[i] = zeros[i] ? 1 : 0; visCnt += visibleMats[i]; }
        std::cout << "  [Visible Material Scan] " << visCnt << " / " << numMats << " materials visible across " << num_frames << " flythrough frames\n" << std::flush;
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsMark);
        vk.destroy_pipe(pMark); vk.destroy_buf(bufUsed);
    }

    // =======================================================================
    // MODE 1 & MODE 2: Hardware PBR Pipeline (Uncompressed RGBA8, then HW BC1+BC5+BC1)
    // =======================================================================
    auto pHw   = vk.make_comp(build_shader_shade_hw_pbr(1), "shade_hw_pbr.comp", H.shade_bindings(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, numMats, numMats));
    auto pHwMS = useMsaa4 ? vk.make_comp(build_shader_shade_hw_pbr(2), "shade_hw_pbr_ms4.comp", H.shade_bindings(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, numMats, numMats)) : VkSceneCtx::Pipe{};

    auto run_hw_mode = [&](bool use_bcn) {
        std::string modeName = use_bcn ? "HW-BC1+BC5+BC1" : "Uncompressed-RGBA8";
        std::cout << "\n  Uploading " << modeName << " textures for " << numMats << " materials...\n";
        auto t0 = std::chrono::steady_clock::now();
        std::vector<VkSceneCtx::Img> imAlb(numMats), imNrm(numMats), imOrm(numMats);
        uint64_t texBytes = H.alphaMaskBytes;

        struct MatUpload { uint32_t w, h; std::vector<std::vector<uint8_t>> alb, nrm, orm; };
        std::vector<MatUpload> ups(numMats);
        std::atomic<uint32_t> nextM{0};
        int nThreads = std::max(1, int(std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int t = 0; t < nThreads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    uint32_t mi = nextM.fetch_add(1);
                    if (mi >= numMats) break;
                    PBRTexture cur = scene.materials[mi].pbr;
                    ups[mi].w = uint32_t(cur.width); ups[mi].h = uint32_t(cur.height);
                    while (true) {
                        int w = cur.width, h = cur.height;
                        if (use_bcn) {
                            if (w < 4 || h < 4) break;
                            BCnEncoded b = compress_bcn_baselines(cur);
                            auto cpv = [](const auto& v) { std::vector<uint8_t> r(v.size() * sizeof(v[0])); std::memcpy(r.data(), v.data(), r.size()); return r; };
                            ups[mi].alb.push_back(cpv(b.albedo_bc1)); ups[mi].nrm.push_back(cpv(b.normal_bc5)); ups[mi].orm.push_back(cpv(b.orm_bc1));
                            if (w == 4 || h == 4) break;
                        } else {
                            size_t n = size_t(w) * h;
                            std::vector<uint8_t> a(n * 4), nr(n * 2), o(n * 4);
                            auto q8 = [](float x) { return uint8_t(clampf(x, 0, 1) * 255.0f + 0.5f); };
                            for (size_t i = 0; i < n; ++i) {
                                a[i*4+0] = q8(cur.ch[0][i]); a[i*4+1] = q8(cur.ch[1][i]); a[i*4+2] = q8(cur.ch[2][i]); a[i*4+3] = 255;
                                nr[i*2+0] = q8(cur.ch[3][i] * 0.5f + 0.5f); nr[i*2+1] = q8(cur.ch[4][i] * 0.5f + 0.5f);
                                o[i*4+0] = 255; o[i*4+1] = q8(cur.ch[5][i]); o[i*4+2] = q8(cur.ch[6][i]); o[i*4+3] = 255;
                            }
                            ups[mi].alb.push_back(std::move(a)); ups[mi].nrm.push_back(std::move(nr)); ups[mi].orm.push_back(std::move(o));
                            if (w == 1 && h == 1) break;
                        }
                        cur = downsample_pbr(cur);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        VkFormat fA = use_bcn ? VK_FORMAT_BC1_RGB_UNORM_BLOCK : VK_FORMAT_R8G8B8A8_UNORM;
        VkFormat fN = use_bcn ? VK_FORMAT_BC5_UNORM_BLOCK     : VK_FORMAT_R8G8_UNORM;
        VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            uint32_t mips = uint32_t(ups[mi].alb.size());
            imAlb[mi] = vk.create_img(ups[mi].w, ups[mi].h, fA, u, mips);
            imNrm[mi] = vk.create_img(ups[mi].w, ups[mi].h, fN, u, mips);
            imOrm[mi] = vk.create_img(ups[mi].w, ups[mi].h, fA, u, mips);
            vk.upload_img_mips(imAlb[mi], ups[mi].alb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_mips(imNrm[mi], ups[mi].nrm, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_mips(imOrm[mi], ups[mi].orm, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            for (const auto& v : ups[mi].alb) texBytes += v.size();
            for (const auto& v : ups[mi].nrm) texBytes += v.size();
            for (const auto& v : ups[mi].orm) texBytes += v.size();
            ups[mi] = {};
        }
        std::cout << "    Prepared & uploaded " << (texBytes / 1e6) << " MB in "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";

        std::vector<VkDescriptorImageInfo> iA(numMats), iN(numMats), iO(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            iA[i] = {H.sampAniso16, imAlb[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iN[i] = {H.sampAniso16, imNrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iO[i] = {H.sampAniso16, imOrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkDescriptorSet dsHw = vk.alloc_ds(pHw.dsl), dsHwMS = useMsaa4 ? vk.alloc_ds(pHwMS.dsl) : VK_NULL_HANDLE;
        H.update_shade_ds(dsHw, 1, vku::w_img(dsHw, 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), numMats), iN.data(), iO.data());
        if (useMsaa4) H.update_shade_ds(dsHwMS, 2, vku::w_img(dsHwMS, 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), numMats), iN.data(), iO.data());

        std::string rPpm = save_previews ? ("results/render_" + scene_name + "_" + msTag + (use_bcn ? "bcn.ppm" : "uncomp.ppm")) : "";
        std::string dPpm = (save_previews && use_bcn) ? ("results/diff_" + scene_name + "_" + msTag + "bcn.ppm") : "";
        auto row = H.run_shade_flythrough(pHw, dsHw, pHwMS, dsHwMS, modeName, texBytes, total_mip0_px,
                                          false, !use_bcn, &refFrames, nullptr, rPpm, dPpm);
        summaries.push_back(row);
        std::printf("  [%s] VRAM: %.1f MB (%.2f bpp) | Frame0: %.2f ms | Steady: %.2f ms (Vis %.2f + Shade %.2f) | Render PSNR: %.2f dB\n",
                    modeName.c_str(), row.vram_total_mb, row.eff_bpp, row.cold_frame_ms,
                    row.steady_total_ms, row.steady_vis_ms, row.steady_shade_ms, row.render_psnr_f30);

        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsHw);
        if (useMsaa4) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsHwMS);
        for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(imAlb[i]); vk.destroy_img(imNrm[i]); vk.destroy_img(imOrm[i]); }
    };

    if (flags.run_uncomp) run_hw_mode(false);
    if (flags.run_bcn)    run_hw_mode(true);
    vk.destroy_pipe(pHw); vk.destroy_pipe(pHwMS);

    // =======================================================================
    // MODE 2b: JTC-Direct-BC7 (Zero-Cache 2-Tap Linear KLT in Pure HW BC7)
    // =======================================================================
    if (flags.run_direct) {
        auto pDir   = vk.make_comp(build_shader_shade_direct_bc7(1), "shade_direct_bc7.comp", H.shade_bindings(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, numMats, numMats));
        auto pDirMS = useMsaa4 ? vk.make_comp(build_shader_shade_direct_bc7(2), "shade_direct_bc7_ms4.comp", H.shade_bindings(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, numMats, numMats)) : VkSceneCtx::Pipe{};
        struct alignas(16) DirectBC7MatGPU { float M0[8][4], M1[8][4], biasLo[4], biasHi[4]; uint32_t meta[4]; };

        JtcDirectBC7GpuEncoder gpuDirEnc;
        if (flags.gpu_direct_enc) gpuDirEnc.init(vk.phys, vk.device, vk.queueFamily, vk.queue, std::max<uint32_t>(1024u, uint32_t(max_tex_dim)));

        auto run_direct_bc7_mode = [&](int plane1_div, const std::string& modeName, const std::string& tag) {
            std::cout << "\n  Encoding & uploading " << modeName << " for " << numMats << " materials ("
                      << (flags.gpu_direct_enc ? "Vulkan GPU Compute" : "CPU") << ")...\n";
            auto t0 = std::chrono::steady_clock::now();
            if (flags.gpu_direct_enc) gpuDirEnc.reset_prof();

            JtcDirectBC7Config cfg; cfg.name = modeName; cfg.plane1_div = plane1_div; cfg.plane1_bc7 = true; cfg.plane0_bc5_pair = false;
            std::vector<VkSceneCtx::Img> imP0(numMats), imP1(numMats);
            std::vector<DirectBC7MatGPU> matBufData(numMats);
            uint64_t texBytes = H.alphaMaskBytes + sizeof(DirectBC7MatGPU) * numMats;
            int adapHist[4]{};
            VkImageUsageFlags bc7U = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

            auto copyMat = [](DirectBC7MatGPU& dst, const float M0[8][4], const float M1[8][4], const float bias[8], uint32_t cflag) {
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 4; ++c) { dst.M0[r][c] = M0[r][c]; dst.M1[r][c] = M1[r][c]; }
                    (r < 4 ? dst.biasLo[r] : dst.biasHi[r - 4]) = bias[r];
                }
                dst.meta[0] = cflag;
            };

            for (uint32_t mi = 0; mi < numMats; ++mi) {
                if (flags.gpu_direct_enc) {
                    const auto& pbr = scene.materials[mi].pbr;
                    const PBRTexture* nextPbr = (mi + 1 < numMats) ? &scene.materials[mi + 1].pbr : nullptr;
                    float M0[8][4]{}, M1[8][4]{}, bias[8]{};
                    uint32_t p1ConstFlag = 0u;
                    if (plane1_div == 0) {
                        int chosenDiv = 2;
                        auto allocDst = [&](int, int nm0, int w1, int h1, int nm1, VkImage& p0, VkImageView& v0, VkImage& p1, VkImageView& v1) {
                            imP0[mi] = vk.create_img(uint32_t(pbr.width), uint32_t(pbr.height), VK_FORMAT_BC7_UNORM_BLOCK, bc7U, uint32_t(nm0));
                            imP1[mi] = vk.create_img(uint32_t(w1), uint32_t(h1), VK_FORMAT_BC7_UNORM_BLOCK, bc7U, uint32_t(nm1));
                            p0 = imP0[mi].img; v0 = imP0[mi].view; p1 = imP1[mi].img; v1 = imP1[mi].view;
                        };
                        texBytes += gpuDirEnc.encode_to_gpu_images_adaptive(pbr, false, flags.adaptive_lambda, allocDst, M0, M1, bias, &chosenDiv, nullptr, nextPbr);
                        if (chosenDiv == 0) { adapHist[0]++; p1ConstFlag = 1u; }
                        else if (chosenDiv == 4) adapHist[1]++;
                        else if (chosenDiv == 2) adapHist[2]++;
                        else adapHist[3]++;
                    } else {
                        int numMips = JtcDirectBC7GpuEncoder::compute_num_mips(pbr.width, pbr.height, plane1_div);
                        imP0[mi] = vk.create_img(uint32_t(pbr.width), uint32_t(pbr.height), VK_FORMAT_BC7_UNORM_BLOCK, bc7U, uint32_t(numMips));
                        imP1[mi] = vk.create_img(uint32_t(std::max(1, pbr.width / plane1_div)), uint32_t(std::max(1, pbr.height / plane1_div)), VK_FORMAT_BC7_UNORM_BLOCK, bc7U, uint32_t(numMips));
                        texBytes += gpuDirEnc.encode_to_gpu_images(pbr, false, plane1_div, imP0[mi].img, imP0[mi].view, imP1[mi].img, imP1[mi].view, M0, M1, bias, nullptr, nextPbr);
                    }
                    copyMat(matBufData[mi], M0, M1, bias, p1ConstFlag);
                } else {
                    JtcDirectBC7Config cpuCfg = cfg; if (cpuCfg.plane1_div == 0) cpuCfg.plane1_div = 2;
                    JtcDirectBC7Asset a = encode_jtc_direct_bc7(scene.materials[mi].pbr, false, cpuCfg);
                    copyMat(matBufData[mi], a.M0, a.M1, a.bias, 0u);
                    std::vector<std::vector<uint8_t>> m0, m1; m0.reserve(a.num_mips); m1.reserve(a.num_mips);
                    for (int L = 0; L < a.num_mips; ++L) {
                        texBytes += a.mips[L].tex0.size() + a.mips[L].tex1.size();
                        m0.push_back(std::move(a.mips[L].tex0)); m1.push_back(std::move(a.mips[L].tex1));
                    }
                    imP0[mi] = vk.create_img(a.mips[0].w0, a.mips[0].h0, VK_FORMAT_BC7_UNORM_BLOCK, bc7U, uint32_t(m0.size()));
                    imP1[mi] = vk.create_img(a.mips[0].w1, a.mips[0].h1, VK_FORMAT_BC7_UNORM_BLOCK, bc7U, uint32_t(m1.size()));
                    vk.upload_img_mips(imP0[mi], m0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    vk.upload_img_mips(imP1[mi], m1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                }
            }

            auto bufDirMats = vk.create_buf(sizeof(DirectBC7MatGPU) * numMats, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_buf(bufDirMats, matBufData.data(), sizeof(DirectBC7MatGPU) * numMats);

            std::cout << "    Encoded & uploaded " << std::fixed << std::setprecision(1) << (texBytes / 1e6)
                      << " MB in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s";
            if (flags.gpu_direct_enc) {
                std::printf("  [pack %.0fms | sub1 %.0fms | sub2 %.0fms | sub3 %.0fms (dn %.0f + bc7 %.0f + cp %.0f + rdg %.0f) | cpu %.0fms]",
                            gpuDirEnc.prof_pack_ms, gpuDirEnc.prof_sub1_ms, gpuDirEnc.prof_sub2_ms,
                            gpuDirEnc.prof_sub3_ms, gpuDirEnc.prof_s3_down_ms, gpuDirEnc.prof_s3_bc7_ms,
                            gpuDirEnc.prof_s3_cpy_ms, gpuDirEnc.prof_s3_rdg_ms, gpuDirEnc.prof_cpu_ms);
                if (plane1_div == 0)
                    std::printf("  | Adaptive split(lam=%.1e): 1x1=%d, 1/4x=%d, 1/2x=%d, 1x=%d",
                                flags.adaptive_lambda, adapHist[0], adapHist[1], adapHist[2], adapHist[3]);
            }
            std::cout << "\n";

            std::vector<VkDescriptorImageInfo> i0(numMats), i1(numMats);
            for (uint32_t i = 0; i < numMats; ++i) {
                i0[i] = {H.sampAniso16, imP0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                i1[i] = {H.sampAniso16, imP1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            }
            VkDescriptorBufferInfo bDM{bufDirMats.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorSet dsDir = vk.alloc_ds(pDir.dsl), dsDirMS = useMsaa4 ? vk.alloc_ds(pDirMS.dsl) : VK_NULL_HANDLE;
            H.update_shade_ds(dsDir, 1, vku::w_buf(dsDir, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bDM), i0.data(), i1.data());
            if (useMsaa4) H.update_shade_ds(dsDirMS, 2, vku::w_buf(dsDirMS, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bDM), i0.data(), i1.data());

            std::string rPpm = save_previews ? ("results/render_" + scene_name + "_" + msTag + tag + ".ppm") : "";
            std::string dPpm = save_previews ? ("results/diff_"   + scene_name + "_" + msTag + tag + ".ppm") : "";
            auto row = H.run_shade_flythrough(pDir, dsDir, pDirMS, dsDirMS, modeName, texBytes, total_mip0_px,
                                              false, false, &refFrames, nullptr, rPpm, dPpm);
            summaries.push_back(row);
            std::printf("  [%s] VRAM: %.1f MB (%.2f bpp) | Frame0: %.2f ms | Steady: %.2f ms (Vis %.2f + Shade %.2f) | Render PSNR: f0=%.2f f30=%.2f f59=%.2f dB (MAE=%.2f)\n",
                        modeName.c_str(), row.vram_total_mb, row.eff_bpp, row.cold_frame_ms,
                        row.steady_total_ms, row.steady_vis_ms, row.steady_shade_ms,
                        row.render_psnr_f0, row.render_psnr_f30, row.render_psnr_f59, row.render_mae_avg);

            vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDir);
            if (useMsaa4) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsDirMS);
            vk.destroy_buf(bufDirMats);
            for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(imP0[i]); vk.destroy_img(imP1[i]); }
        };

        if (flags.direct_adaptive) run_direct_bc7_mode(0, "JTC-Direct-BC7(Adaptive)", "direct_adaptive");
        if (flags.direct_quarter)  run_direct_bc7_mode(4, "JTC-Direct-BC7(1x+1/4x)", "direct_quarter");
        run_direct_bc7_mode(2, "JTC-Direct-BC7(1x+1/2x)", "direct_half");
        run_direct_bc7_mode(1, "JTC-Direct-BC7(1x+1x)",   "direct_full");
        if (flags.gpu_direct_enc) gpuDirEnc.destroy();
        vk.destroy_pipe(pDir); vk.destroy_pipe(pDirMS);
    }

    // =======================================================================
    // MODE 2c: NNTC (richgel999/nntc, c0=2 BC5 + c1=4 1/4x RGBA8, fast vec4)
    // =======================================================================
    if (flags.run_nntc) {
        auto pNntc   = vk.make_comp(build_shader_shade_nntc(1), "shade_nntc.comp", H.shade_bindings(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, numMats, numMats));
        auto pNntcMS = useMsaa4 ? vk.make_comp(build_shader_shade_nntc(2), "shade_nntc_ms4.comp", H.shade_bindings(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, numMats, numMats)) : VkSceneCtx::Pipe{};

        std::cout << "\n  Encoding/loading NNTC" << (flags.nntc_default ? "-Default" : "")
                  << " (c0=2,c1=4) for " << numMats << " materials...\n" << std::flush;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<const PBRTexture*> pbrPtrs(numMats);
        for (uint32_t i = 0; i < numMats; ++i) pbrPtrs[i] = &scene.materials[i].pbr;
        auto nntcMats = encode_scene_nntc(scene_name, pbrPtrs, visibleMats, flags.nntc_default);

        std::vector<VkSceneCtx::Img> imL0(numMats), imL1(numMats);
        std::vector<NntcMatGPU> matBufData(numMats);
        uint64_t texBytes = H.alphaMaskBytes;
        VkImageUsageFlags tu = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            matBufData[mi] = nntcMats[mi].gpu; texBytes += nntcMats[mi].total_bytes;
            imL0[mi] = vk.create_img(nntcMats[mi].w0, nntcMats[mi].h0, nntcMats[mi].fmt0, tu, uint32_t(nntcMats[mi].mips0.size()));
            imL1[mi] = vk.create_img(nntcMats[mi].w1, nntcMats[mi].h1, nntcMats[mi].fmt1, tu, uint32_t(nntcMats[mi].mips1.size()));
            vk.upload_img_mips(imL0[mi], nntcMats[mi].mips0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_mips(imL1[mi], nntcMats[mi].mips1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            nntcMats[mi].mips0.clear(); nntcMats[mi].mips1.clear();
        }
        auto bufNntcMats = vk.create_buf(sizeof(NntcMatGPU) * numMats, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.upload_buf(bufNntcMats, matBufData.data(), sizeof(NntcMatGPU) * numMats);
        std::cout << "    Prepared & uploaded " << std::fixed << std::setprecision(1) << (texBytes / 1e6)
                  << " MB in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n" << std::flush;

        std::vector<VkDescriptorImageInfo> i0(numMats), i1(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            i0[i] = {H.sampAniso16,      imL0[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            i1[i] = {H.sampAniso16Bias2, imL1[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        VkDescriptorBufferInfo bNM{bufNntcMats.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorSet dsNntc = vk.alloc_ds(pNntc.dsl), dsNntcMS = useMsaa4 ? vk.alloc_ds(pNntcMS.dsl) : VK_NULL_HANDLE;
        H.update_shade_ds(dsNntc, 1, vku::w_buf(dsNntc, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bNM), i0.data(), i1.data());
        if (useMsaa4) H.update_shade_ds(dsNntcMS, 2, vku::w_buf(dsNntcMS, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bNM), i0.data(), i1.data());

        std::string ntag = flags.nntc_default ? "nntc_default" : "nntc";
        std::string modeName = flags.nntc_default ? "NNTC-Default(c0=2 c1=4)" : "NNTC(c0=2 c1=4)";
        std::string rPpm = save_previews ? ("results/render_" + scene_name + "_" + msTag + ntag + ".ppm") : "";
        std::string dPpm = save_previews ? ("results/diff_"   + scene_name + "_" + msTag + ntag + ".ppm") : "";
        auto row = H.run_shade_flythrough(pNntc, dsNntc, pNntcMS, dsNntcMS, modeName, texBytes, total_mip0_px,
                                          false, false, &refFrames, nullptr, rPpm, dPpm);
        summaries.push_back(row);
        std::printf("  [%s] VRAM: %.1f MB (%.2f bpp) | Frame0: %.2f ms | Steady: %.2f ms (Vis %.2f + Shade %.2f) | Render PSNR: f0=%.2f f30=%.2f f59=%.2f dB (MAE=%.2f)\n",
                    row.mode.c_str(), row.vram_total_mb, row.eff_bpp, row.cold_frame_ms,
                    row.steady_total_ms, row.steady_vis_ms, row.steady_shade_ms,
                    row.render_psnr_f0, row.render_psnr_f30, row.render_psnr_f59, row.render_mae_avg);

        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsNntc);
        if (useMsaa4) vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsNntcMS);
        vk.destroy_buf(bufNntcMats);
        for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(imL0[i]); vk.destroy_img(imL1[i]); }
        vk.destroy_pipe(pNntc); vk.destroy_pipe(pNntcMS);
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
                        jtcMats[mi] = encode_material_jtc8(scene.materials[mi].pbr, scene.materials[mi].is_alpha_masked, jtc_q_base, 0.14f);
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
        double encSec = stream_jtc_encode ? streamedEncodeSec
                                          : std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        JTC8SceneBundle bInfo = build_jtc8_scene_bundle(jtcMats, H.alphaMaskBytes);
        std::cout << "    Encoded in " << std::fixed << std::setprecision(1) << encSec << " s | "
                  << "Payload: " << (bInfo.total_payload_bytes / 1e6) << " MB, Dir: " << (bInfo.total_dir_bytes / 1e6)
                  << " MB, BaseMip3: " << (bInfo.total_base_bytes / 1e6) << " MB | "
                  << "Avg: " << std::fixed << std::setprecision(2) << bInfo.avg_bpp_compressed_only() << " bpp | "
                  << "Virtual tiles: " << bInfo.total_vtiles << "\n";

        double coldDecMs = 0.0; uint32_t coldMiss[3]{};
        std::string rPpm = save_previews ? ("results/render_" + scene_name + "_" + msTag + "jtc8.ppm") : "";
        std::string dPpm = save_previews ? ("results/diff_"   + scene_name + "_" + msTag + "jtc8.ppm") : "";
        auto row = H.run_jtc8_lru_flythrough(jtcMats, "JTC-8ch+LRU", "results/flythrough_" + scene_name + "_" + msTag + "jtc8.csv",
                                             false, false, false, &refFrames, nullptr, rPpm, dPpm, &coldDecMs, coldMiss);
        summaries.push_back(row);

        std::printf("  [JTC-8ch+LRU] VRAM: %.1f MB compressed (%.2f bpp) + %.1f MB LRU = %.1f MB total\n",
                    row.vram_tex_mb, row.eff_bpp, row.vram_lru_mb, row.vram_total_mb);
        std::printf("                Cold Frame 0: %.2f ms (misses: %u m2, %u m1, %u m0 | decode %.2f ms)\n",
                    row.cold_frame_ms, coldMiss[0], coldMiss[1], coldMiss[2], coldDecMs);
        std::printf("                Steady (f1..59): %.2f ms (Vis %.2f + Disc %.2f + Dec %.2f + Shade %.2f) | Avg misses/f: %.1f | Resident: %u/%d\n",
                    row.steady_total_ms, row.steady_vis_ms, row.steady_discover_ms, row.steady_decode_ms,
                    row.steady_shade_ms, row.avg_misses_per_frame, uint32_t(row.max_resident_tiles), LRU_NUM_SLOTS);
        std::printf("                1080p Render PSNR vs Uncompressed: f0=%.2f dB, f30=%.2f dB, f59=%.2f dB (MAE=%.2f/255)\n",
                    row.render_psnr_f0, row.render_psnr_f30, row.render_psnr_f59, row.render_mae_avg);
    }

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
                                                         const std::string& scene_name, const std::string& gltf_path,
                                                         float jtc_q_base, int num_frames) {
    const int SW = SceneGpuHarness::SW, SH = SceneGpuHarness::SH;

    LoadedScene scene;
    std::vector<JTC8MaterialEncoded> jtcMats;
    VkContext encVk; encVk.init(inst, pd);
    GpuDdsDecoder ddsDec; ddsDec.init(&encVk);
    GpuJtc8Encoder gpuEnc; gpuEnc.init(&encVk);
    {
        auto t0 = std::chrono::steady_clock::now();
        scene = load_gltf_scene(scene_name, gltf_path, 4096, ddsDec, nullptr, false, /*load_pixels=*/false);
        std::cout << "\n  [GPU Encoder] Encoding all " << scene.materials.size()
                  << " full-resolution (up to 4096x4096) materials on GPU (q="
                  << std::fixed << std::setprecision(3) << jtc_q_base << ")...\n";
        jtcMats.resize(scene.materials.size());
        for (size_t mi = 0; mi < scene.materials.size(); ++mi) {
            auto& lm = scene.materials[mi];
            int nw = 64, nh = 64;
            jtcMats[mi] = gpuEnc.encode_material_gpu(make_mat_desc(lm), 4096, 1.0f, jtc_q_base, 0.14f, lm.alpha_mask_r8, nw, nh);
            lm.native_w = nw; lm.native_h = nh;
            lm.pbr.width = jtcMats[mi].width; lm.pbr.height = jtcMats[mi].height;
            scene.native_mip0_pixels += uint64_t(nw) * uint64_t(nh);
            if ((mi + 1) % 25 == 0 || mi + 1 == scene.materials.size())
                std::cout << "    GPU-encoded " << (mi + 1) << "/" << scene.materials.size() << " materials...\r" << std::flush;
        }
        double gpuEncWallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "    GPU-encoded " << jtcMats.size() << " full-res materials in "
                  << std::fixed << std::setprecision(2) << gpuEncWallSec << " s wall ("
                  << gpuEnc.total_gpu_enc_ms << " ms pure GPU DCT/entropy compute)!   \n";
    }

    uint32_t numMats = uint32_t(scene.materials.size());
    uint64_t full_mip0_px = 0;
    for (const auto& m : scene.materials) full_mip0_px += uint64_t(m.pbr.width) * m.pbr.height;

    SceneGpuHarness H;
    H.init(inst, pd, scene, scene_name, num_frames, /*msaa4=*/true, /*cmp4kMode=*/true);
    auto& vk = H.vk;

    std::cout << "\n========================================================================\n";
    std::cout << "  4x MSAA Comparison: " << scene_name << " | GPU: " << H.devName << "\n";
    std::cout << "  Tris: " << (scene.indices.size() / 3) << " | Unique Mats: " << numMats
              << " | Full-Res Mip0 Mpx: " << std::fixed << std::setprecision(1) << (full_mip0_px / 1e6) << "\n";
    std::cout << "========================================================================\n";

    std::array<std::vector<uint8_t>, 3> jtcFrames, halfFrames, gtFrames;
    SceneSummaryRow rowJtc{}, rowHalf{};

    // 1-frame exact edge-classification diagnostic on f30
    {
        auto fu30 = H.make_frame_u(H.snapIdx[1]);
        vk.upload_buf(H.bufFrameU, &fu30, sizeof(fu30));
        VkCommandBuffer cmd = vk.begin_cmd();
        H.record_vis(cmd, fu30); VkContext::compute_barrier(cmd); H.record_classify(cmd, 1u);
        vk.end_submit_wait(cmd);
        uint32_t st[8]{}; vk.download_buf(H.bufEdgeMeta, st, sizeof(st));
        double tot = double(SW) * double(SH);
        std::printf("  [4x MSAA Exact Surface Classification f30]\n");
        std::printf("    Pure 1-tri interior:          %6.2f%% (%u px)\n", 100.0 * st[4] / tot, st[4]);
        std::printf("    Same-surface internal edges:  %6.2f%% (%u px) -> merged to 1x (zero UV/seam/mullion loss!)\n", 100.0 * st[5] / tot, st[5]);
        std::printf("    True silhouette/mat/creases:  %6.2f%% (%u px) -> compacted indirect 4x MSAA (%u wgs)\n", 100.0 * st[3] / tot, st[3], st[0]);
        std::printf("    Avg shade evals/pixel:        %.3fx (per-tri) -> %.3fx (surface-merged, %.1f%% fewer extra evals)\n",
                    double(st[6]) / tot, double(st[7]) / tot,
                    100.0 * (1.0 - double(st[7] - uint32_t(tot)) / std::max(1.0, double(st[6] - uint32_t(tot)))));
    }

    // MODE A: Full-Res 4K Compressed (JTC-8ch + Persistent LRU, 4x MSAA)
    {
        double coldDecMs = 0.0;
        rowJtc = H.run_jtc8_lru_flythrough(jtcMats, "JTC-8ch-FullRes-4xMSAA", "results/flythrough_" + scene_name + "_4k_msaa4.csv",
                                           true, true, true, nullptr, &jtcFrames,
                                           "results/render_" + scene_name + "_4k_msaa4_jtc8.ppm", "", &coldDecMs);
        std::printf("\n  [JTC-8ch Full-Res 4xMSAA] VRAM: %.1f MB (%.2f bpp) + %.1f MB LRU = %.1f MB total\n",
                    rowJtc.vram_tex_mb, rowJtc.eff_bpp, rowJtc.vram_lru_mb, rowJtc.vram_total_mb);
        std::printf("                            Cold f0: %.2f ms (dec %.2f ms) | Steady: %.2f ms (Vis %.2f + Disc %.2f + Dec %.2f + Shade %.2f) | Misses/f: %.1f\n",
                    rowJtc.cold_frame_ms, coldDecMs, rowJtc.steady_total_ms, rowJtc.steady_vis_ms,
                    rowJtc.steady_discover_ms, rowJtc.steady_decode_ms, rowJtc.steady_shade_ms, rowJtc.avg_misses_per_frame);
    }

    // MODE B: Uncompressed Half-Resolution (0.5x linear, max 2048, 4x MSAA)
    {
        std::cout << "\n  Uploading Uncompressed Half-Resolution (0.5x linear) textures for " << numMats << " materials...\n";
        auto t0 = std::chrono::steady_clock::now();
        std::vector<VkSceneCtx::Img> imAlb(numMats), imNrm(numMats), imOrm(numMats);
        uint64_t halfBytes = H.alphaMaskBytes, halfMip0Px = 0;
        VkImageUsageFlags mu = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        for (uint32_t mi = 0; mi < numMats; ++mi) {
            int w = 64, h = 64;
            std::vector<uint8_t> alb, nrm, orm;
            gpuEnc.unpack_material_uncomp_gpu(make_mat_desc(scene.materials[mi]), 2048, 0.5f, w, h, alb, nrm, orm);
            uint32_t mips = 1u + uint32_t(std::floor(std::log2(double(std::max(w, h)))));
            imAlb[mi] = vk.create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM, mu, mips);
            imNrm[mi] = vk.create_img(w, h, VK_FORMAT_R8G8_UNORM,     mu, mips);
            imOrm[mi] = vk.create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM, mu, mips);
            vk.upload_img_gpu_mips(imAlb[mi], alb.data(), alb.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_gpu_mips(imNrm[mi], nrm.data(), nrm.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            vk.upload_img_gpu_mips(imOrm[mi], orm.data(), orm.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            halfMip0Px += uint64_t(w) * uint64_t(h);
            halfBytes += uint64_t(double(uint64_t(w) * h * 10ull) * (4.0 / 3.0));
        }
        std::cout << "    Uploaded " << std::fixed << std::setprecision(1) << (halfBytes / 1e6) << " MB ("
                  << (halfMip0Px / 1e6) << " Mpx mip0) in "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";

        auto pHw1 = vk.make_comp(build_shader_shade_hw_pbr(1), "shade_hw_1x.comp", H.shade_bindings(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, numMats, numMats));
        auto pHwE = vk.make_comp(build_shader_shade_hw_pbr(2), "shade_hw_edges.comp", H.shade_bindings(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, numMats, numMats));
        VkDescriptorSet dsHw1 = vk.alloc_ds(pHw1.dsl), dsHwE = vk.alloc_ds(pHwE.dsl);
        std::vector<VkDescriptorImageInfo> iA(numMats), iN(numMats), iO(numMats);
        for (uint32_t i = 0; i < numMats; ++i) {
            iA[i] = {H.sampAniso16, imAlb[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iN[i] = {H.sampAniso16, imNrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            iO[i] = {H.sampAniso16, imOrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        }
        H.update_shade_ds(dsHw1, 1, vku::w_img(dsHw1, 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), numMats), iN.data(), iO.data());
        H.update_shade_ds(dsHwE, 2, vku::w_img(dsHwE, 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), numMats), iN.data(), iO.data());

        rowHalf = H.run_shade_flythrough(pHw1, dsHw1, pHwE, dsHwE, "Uncomp-HalfRes-4xMSAA", halfBytes, full_mip0_px,
                                         true, false, nullptr, &halfFrames, "results/render_" + scene_name + "_half_msaa4_uncomp.ppm", "");
        std::printf("  [Uncomp Half-Res 4xMSAA]  VRAM: %.1f MB (%.2f bpp/full-px) | Frame0: %.2f ms | Steady: %.2f ms (Vis %.2f + Shade %.2f)\n",
                    rowHalf.vram_total_mb, rowHalf.eff_bpp, rowHalf.cold_frame_ms,
                    rowHalf.steady_total_ms, rowHalf.steady_vis_ms, rowHalf.steady_shade_ms);

        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsHw1);
        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsHwE);
        vk.destroy_pipe(pHw1); vk.destroy_pipe(pHwE);
        for (uint32_t i = 0; i < numMats; ++i) { vk.destroy_img(imAlb[i]); vk.destroy_img(imNrm[i]); vk.destroy_img(imOrm[i]); }
    }

    // MODE C: Exact Chunked Full-4K Uncompressed 4x MSAA Ground Truth (<= 900 MB/batch!)
    {
        std::cout << "\n  Rendering exact Full-4K Uncompressed 4x MSAA Ground Truth (chunked <= 900 MB/batch)...\n";
        VkSceneCtx::Img imgHdr[3];
        for (int si = 0; si < 3; ++si) {
            imgHdr[si] = vk.create_img(SW, SH, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, 1);
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgHdr[si].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        auto pChunk = vk.make_comp(build_shader_shade_hw_chunk_msaa4(), "shade_chunk_msaa4.comp", make_comp_bindings({
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats}}), 16);
        auto pTM = vk.make_comp(build_shader_tonemap_hdr(), "tonemap_hdr.comp",
            make_comp_bindings({{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}}), 8);

        std::vector<uint8_t> d4(16, 128), d2(8, 128);
        auto dummy4 = vk.create_img(2, 2, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
        auto dummy2 = vk.create_img(2, 2, VK_FORMAT_R8G8_UNORM,     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
        vk.upload_img_mips(dummy4, {d4}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vk.upload_img_mips(dummy2, {d2}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        VkImageUsageFlags mu = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        uint32_t mStart = 0; int batchIdx = 0;
        while (mStart < numMats) {
            uint64_t batchBytes = 0; uint32_t mEnd = mStart;
            std::vector<VkSceneCtx::Img> bAlb, bNrm, bOrm;
            while (mEnd < numMats) {
                const auto& lm = scene.materials[mEnd];
                uint64_t estBytes = uint64_t(double(uint64_t(lm.pbr.width) * lm.pbr.height * 10ull) * (4.0 / 3.0));
                if (mEnd > mStart && batchBytes + estBytes > 900ull * 1024ull * 1024ull) break;
                int w = 64, h = 64; std::vector<uint8_t> alb, nrm, orm;
                gpuEnc.unpack_material_uncomp_gpu(make_mat_desc(lm), 4096, 1.0f, w, h, alb, nrm, orm);
                uint32_t mips = 1u + uint32_t(std::floor(std::log2(double(std::max(w, h)))));
                auto ia = vk.create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM, mu, mips);
                auto in = vk.create_img(w, h, VK_FORMAT_R8G8_UNORM,     mu, mips);
                auto io = vk.create_img(w, h, VK_FORMAT_R8G8B8A8_UNORM, mu, mips);
                vk.upload_img_gpu_mips(ia, alb.data(), alb.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_img_gpu_mips(in, nrm.data(), nrm.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                vk.upload_img_gpu_mips(io, orm.data(), orm.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                bAlb.push_back(ia); bNrm.push_back(in); bOrm.push_back(io);
                batchBytes += estBytes; mEnd++;
            }

            std::vector<VkDescriptorImageInfo> iA(numMats, {H.sampAniso16, dummy4.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            std::vector<VkDescriptorImageInfo> iN(numMats, {H.sampAniso16, dummy2.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            std::vector<VkDescriptorImageInfo> iO(numMats, {H.sampAniso16, dummy4.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            for (uint32_t mi = mStart; mi < mEnd; ++mi) {
                iA[mi].imageView = bAlb[mi - mStart].view;
                iN[mi].imageView = bNrm[mi - mStart].view;
                iO[mi].imageView = bOrm[mi - mStart].view;
            }
            VkDescriptorImageInfo iVisMS{H.sampLinear, H.imgVis.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iSh{H.sampShadow, H.imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo bV{H.bufVerts.buf, 0, VK_WHOLE_SIZE}, bI{H.bufInds.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bM{H.bufTriMat.buf, 0, VK_WHOLE_SIZE}, bU{H.bufFrameU.buf, 0, sizeof(FrameUniformsGPU)};

            for (int si = 0; si < 3; ++si) {
                VkDescriptorSet dsChunk = vk.alloc_ds(pChunk.dsl);
                VkDescriptorImageInfo iHdr{VK_NULL_HANDLE, imgHdr[si].view, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet w[10] = {
                    vku::w_img(dsChunk, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS),
                    vku::w_buf(dsChunk, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bV),
                    vku::w_buf(dsChunk, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bI),
                    vku::w_buf(dsChunk, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bM),
                    vku::w_buf(dsChunk, 4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bU),
                    vku::w_img(dsChunk, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh),
                    vku::w_img(dsChunk, 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iHdr),
                    vku::w_img(dsChunk, 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), numMats),
                    vku::w_img(dsChunk, 8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iN.data(), numMats),
                    vku::w_img(dsChunk, 9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iO.data(), numMats),
                };
                vkUpdateDescriptorSets(vk.device, 10, w, 0, nullptr);

                auto fu = H.make_frame_u(H.snapIdx[si]);
                vk.upload_buf(H.bufFrameU, &fu, sizeof(fu));
                VkCommandBuffer cmd = vk.begin_cmd();
                H.record_vis(cmd, fu); VkContext::compute_barrier(cmd);
                struct { uint32_t s, e, sky, fin; } pc{mStart, mEnd, (batchIdx == 0) ? 1u : 0u, 0u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pChunk.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pChunk.pl, 0, 1, &dsChunk, 0, nullptr);
                vkCmdPushConstants(cmd, pChunk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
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

        for (int si = 0; si < 3; ++si) {
            VkDescriptorSet dsTM = vk.alloc_ds(pTM.dsl);
            VkDescriptorImageInfo iH{VK_NULL_HANDLE, imgHdr[si].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iO{VK_NULL_HANDLE, H.imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[2] = {
                vku::w_img(dsTM, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iH),
                vku::w_img(dsTM, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iO),
            };
            vkUpdateDescriptorSets(vk.device, 2, w, 0, nullptr);
            VkCommandBuffer cmd = vk.begin_cmd();
            struct { uint32_t w, h; } pc{uint32_t(SW), uint32_t(SH)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pTM.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pTM.pl, 0, 1, &dsTM, 0, nullptr);
            vkCmdPushConstants(cmd, pTM.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
            vk.end_submit_wait(cmd);
            vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsTM);

            gtFrames[si].resize(SW * SH * 4);
            vk.download_img(H.imgOut, VK_IMAGE_LAYOUT_GENERAL, gtFrames[si].data(), gtFrames[si].size());
            if (si == 1) save_rgba_as_ppm("results/render_" + scene_name + "_4k_msaa4_gt.ppm", SW, SH, gtFrames[si]);
        }

        double maeHalfSum = 0.0, maeJtcSum = 0.0, psnrHalf[3]{}, psnrJtc[3]{};
        for (int si = 0; si < 3; ++si) {
            double mh = 0, mj = 0;
            psnrHalf[si] = compute_frame_psnr_and_diff(gtFrames[si], halfFrames[si], SW, SH, si == 1 ? ("results/diff_" + scene_name + "_half_msaa4_uncomp.ppm") : "", mh);
            psnrJtc[si]  = compute_frame_psnr_and_diff(gtFrames[si], jtcFrames[si],  SW, SH, si == 1 ? ("results/diff_" + scene_name + "_4k_msaa4_jtc8.ppm") : "", mj);
            maeHalfSum += mh; maeJtcSum += mj;
        }
        rowHalf.render_psnr_f0 = psnrHalf[0]; rowHalf.render_psnr_f30 = psnrHalf[1]; rowHalf.render_psnr_f59 = psnrHalf[2]; rowHalf.render_mae_avg = maeHalfSum / 3.0;
        rowJtc.render_psnr_f0  = psnrJtc[0];  rowJtc.render_psnr_f30  = psnrJtc[1];  rowJtc.render_psnr_f59  = psnrJtc[2];  rowJtc.render_mae_avg  = maeJtcSum / 3.0;

        std::printf("\n  === Quality vs. Exact Full-4K Uncompressed 4x MSAA Ground Truth ===\n");
        std::printf("    Uncomp Half-Res (%.0f MB VRAM):   f0=%.2f dB | f30=%.2f dB | f59=%.2f dB | Avg MAE=%.2f/255\n",
                    rowHalf.vram_total_mb, psnrHalf[0], psnrHalf[1], psnrHalf[2], rowHalf.render_mae_avg);
        std::printf("    JTC-8ch Full-4K (%.0f MB VRAM):    f0=%.2f dB | f30=%.2f dB | f59=%.2f dB | Avg MAE=%.2f/255\n",
                    rowJtc.vram_total_mb, psnrJtc[0], psnrJtc[1], psnrJtc[2], rowJtc.render_mae_avg);

        vk.destroy_pipe(pChunk); vk.destroy_pipe(pTM);
        vk.destroy_img(dummy4); vk.destroy_img(dummy2);
        for (int si = 0; si < 3; ++si) vk.destroy_img(imgHdr[si]);
    }
    return {rowHalf, rowJtc};
}

int main(int argc, char** argv) {
    float q_base = 0.045f;
    int num_frames = 60, max_dim = 1024;
    bool run_sponza = true, run_bistro = true, compare_4k_msaa = false;
    std::string csv_path;
    RunModeFlags flags{};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--sponza-only") run_bistro = false;
        if (a == "--bistro-only") run_sponza = false;
        if (a == "--msaa4")       flags.msaa4 = true;
        if (a == "--jtc-only")    { flags.run_uncomp = flags.run_bcn = flags.run_direct = flags.run_nntc = false; flags.run_jtc = true; }
        if (a == "--bcn-only")    { flags.run_uncomp = flags.run_direct = flags.run_nntc = flags.run_jtc = false; flags.run_bcn = true; }
        if (a == "--direct-only") { flags.run_uncomp = flags.run_direct = true; flags.run_bcn = flags.run_nntc = flags.run_jtc = false; }
        if (a == "--cpu-direct")  flags.gpu_direct_enc = false;
        if (a == "--direct-quarter") flags.direct_quarter = true;
        if (a == "--direct-adaptive") flags.direct_adaptive = true;
        if (a == "--adaptive-lambda" && i + 1 < argc) { flags.adaptive_lambda = std::stod(argv[++i]); flags.direct_adaptive = true; }
        if (a == "--nntc-default") flags.nntc_default = true;
        if (a == "--nntc-only")   { flags.run_uncomp = flags.run_nntc = true; flags.run_bcn = flags.run_direct = flags.run_jtc = false; }
        if (a == "--no-direct")   flags.run_direct = false;
        if (a == "--no-nntc")     flags.run_nntc = false;
        if (a == "--no-jtc")      flags.run_jtc = false;
        if (a == "--skip-uncomp") flags.run_uncomp = false;
        if (a == "--compare-4k-msaa") compare_4k_msaa = true;
        if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        if (a == "--q" && i + 1 < argc) q_base = std::stof(argv[++i]);
        if (a == "--frames" && i + 1 < argc) num_frames = std::stoi(argv[++i]);
        if (a == "--max-dim" && i + 1 < argc) max_dim = std::stoi(argv[++i]);
    }
    if (csv_path.empty()) csv_path = flags.msaa4 ? "results/scene_summary_msaa4.csv" : "results/scene_summary.csv";

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "JTC 3D Scene Bench"; appInfo.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &appInfo;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t pdCount = 0; vkEnumeratePhysicalDevices(inst, &pdCount, nullptr);
    std::vector<VkPhysicalDevice> pds(pdCount); vkEnumeratePhysicalDevices(inst, &pdCount, pds.data());
    VkPhysicalDevice chosen = pds[0];
    for (auto pd : pds) {
        VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(pd, &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { chosen = pd; break; }
    }

    std::filesystem::create_directories("results");
    const std::string sponza_gltf = "assets/sponza/Sponza.gltf", bistro_gltf = "assets/bistro/bistro.gltf";
    if (run_sponza && !std::filesystem::exists(sponza_gltf)) {
        std::cout << "Skipping 'sponza' (" << sponza_gltf << " not found). Download with: python3 scripts/download_assets.py --sponza\n";
        run_sponza = false;
    }
    if (run_bistro && !std::filesystem::exists(bistro_gltf)) {
        std::cout << "Skipping 'bistro' (" << bistro_gltf << " not found). Download with: python3 scripts/download_assets.py --bistro\n";
        run_bistro = false;
    }
    if (!run_sponza && !run_bistro) {
        std::cerr << "\nNo 3D scene assets found under assets/.\nOptional 3D scene assets are excluded from git; fetch them with:\n"
                  << "  python3 scripts/download_assets.py --sponza   # ~51 MB\n  python3 scripts/download_assets.py --bistro   # ~2.1 GB\n"
                  << "  python3 scripts/download_assets.py --all      # both scenes\n(For asset-free synthetic PBR benchmarks, run ./jtc_bench instead.)\n";
        vkDestroyInstance(inst, nullptr);
        return 1;
    }

    std::vector<SceneSummaryRow> all_rows;
    auto run_one = [&](const std::string& name, const std::string& path) {
        auto r = compare_4k_msaa ? run_compare_4k_msaa4(inst, chosen, name, path, q_base, num_frames)
                                 : run_scene_benchmark(inst, chosen, name, path, max_dim, q_base, num_frames, true, flags);
        all_rows.insert(all_rows.end(), r.begin(), r.end());
    };
    if (run_sponza) run_one("sponza", sponza_gltf);
    if (run_bistro) run_one("bistro", bistro_gltf);

    const std::string out_csv = compare_4k_msaa ? "results/msaa4_compare_summary.csv" : csv_path;
    write_summary_csv(out_csv, all_rows);
    vkDestroyInstance(inst, nullptr);
    std::cout << "\nSaved " << out_csv << (compare_4k_msaa ? "!\n" : " and flythrough CSVs!\n");
    return 0;
}
