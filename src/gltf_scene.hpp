#pragma once

#include "pbr_gen.hpp"
#include "vk_bench.hpp"

#define CGLTF_IMPLEMENTATION
#include "../third_party/cgltf.h"
#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace jtc {

// ---------------------------------------------------------------------------
// Real glTF 2.0 + DX10 BC7 DDS / PNG / JPG 3D Scene Loader
// Supports Khronos Sponza (pbrMetallicRoughness) AND Lumberyard Bistro (SpecGloss + DDS BC7)
// ---------------------------------------------------------------------------

struct alignas(16) SceneVertex {
    float px, py, pz, u;
    float nx, ny, nz, v;
    float tx, ty, tz, tw; // tangent xyz + bitangent sign
};

struct DrawRange {
    uint32_t firstIndex;
    uint32_t indexCount;
    uint32_t matId;
    bool isAlphaMasked;
};

struct RawDDS {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipCount = 1;
    uint32_t dxgiFormat = 0; // 98 = BC7_UNORM, 99 = BC7_SRGB
    bool isSrgb = false;
    std::vector<uint8_t> data; // raw mip chain bytes
};

inline bool load_dds_file(const std::string& path, RawDDS& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint8_t hdr[148];
    f.read(reinterpret_cast<char*>(hdr), 128);
    if (f.gcount() < 128 || std::memcmp(hdr, "DDS ", 4) != 0) return false;
    std::memcpy(&out.height, hdr + 12, 4);
    std::memcpy(&out.width, hdr + 16, 4);
    std::memcpy(&out.mipCount, hdr + 28, 4);
    if (out.mipCount == 0) out.mipCount = 1;
    if (std::memcmp(hdr + 84, "DX10", 4) != 0) return false;
    f.read(reinterpret_cast<char*>(hdr + 128), 20);
    if (f.gcount() < 20) return false;
    std::memcpy(&out.dxgiFormat, hdr + 128, 4);
    out.isSrgb = (out.dxgiFormat == 99u);
    f.seekg(0, std::ios::end);
    size_t total = size_t(f.tellg());
    if (total <= 148) return false;
    out.data.resize(total - 148);
    f.seekg(148, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data.data()), std::streamsize(out.data.size()));
    return true;
}

// Fast GPU BC7 DDS -> RGBA8 decoder/resizer using Vulkan (handles Bistro's 343 BC7 DDS files cleanly!)
inline const char* SHADER_DDS_TO_RGBA8 = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) uniform sampler2D texSrc;
layout(set = 0, binding = 1, rgba8) writeonly uniform image2D imgDst;
layout(push_constant) uniform PC { int w; int h; int isSrgbOut; } pc;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= pc.w || p.y >= pc.h) return;
    vec2 uv = (vec2(p) + 0.5) / vec2(pc.w, pc.h);
    vec4 c = textureLod(texSrc, uv, 0.0);
    imageStore(imgDst, p, clamp(c, 0.0, 1.0));
}
)GLSL";

struct DecodedImageRGBA8 {
    int width = 0;
    int height = 0;
    int native_w = 0;
    int native_h = 0;
    std::vector<uint8_t> rgba;
    // If loaded from native BC7 DDS, keep mip-0..N for native BC7 hardware benchmark!
    bool has_native_bc7 = false;
    RawDDS native_dds;
};

struct LoadedMaterial {
    std::string name;
    bool is_alpha_masked = false;
    bool is_spec_gloss = false;
    float baseF[4] = {0.75f, 0.75f, 0.75f, 1.0f};
    float roughF = 0.65f, metalF = 0.0f, glossF = 0.5f;
    int native_w = 0, native_h = 0;
    PBRTexture pbr; // 8 channels at standardized resolution (<= max_tex_dim); empty if load_pixels==false
    std::vector<uint8_t> alpha_mask_r8; // 1-ch alpha cutout mask (populated only when is_alpha_masked)
    // Source texture paths (DDS or PNG/JPG) for GPU encoding / GPU upload
    std::string dds_albedo_path;
    std::string dds_normal_path;
    std::string dds_spec_path;
};

struct LoadedScene {
    std::string name;
    std::vector<SceneVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> tri_mat_id; // material ID per triangle (for Visibility Buffer!)
    std::vector<DrawRange> draws;
    std::vector<LoadedMaterial> materials;
    float bbox_min[3]{1e9f, 1e9f, 1e9f};
    float bbox_max[3]{-1e9f, -1e9f, -1e9f};
    uint64_t native_mip0_pixels = 0;
};

inline int nearest_pow2_capped(int v, int max_dim) {
    int p = 64;
    while (p * 2 <= v && p * 2 <= max_dim) p *= 2;
    return std::min(p, max_dim);
}

inline void resample_rgba8(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, size_t(dw) * dh * 4);
        return;
    }
    // Box average when downscaling by integer factor, bilinear otherwise
    if (sw >= dw && sh >= dh && (sw % dw == 0) && (sh % dh == 0)) {
        int fx = sw / dw, fy = sh / dh;
        float inv = 1.0f / float(fx * fy);
        for (int y = 0; y < dh; ++y) {
            for (int x = 0; x < dw; ++x) {
                float r = 0, g = 0, b = 0, a = 0;
                for (int dy = 0; dy < fy; ++dy) {
                    for (int dx = 0; dx < fx; ++dx) {
                        size_t si = (size_t(y * fy + dy) * sw + (x * fx + dx)) * 4;
                        r += src[si + 0]; g += src[si + 1]; b += src[si + 2]; a += src[si + 3];
                    }
                }
                size_t di = (size_t(y) * dw + x) * 4;
                dst[di + 0] = uint8_t(std::clamp(int(std::lround(r * inv)), 0, 255));
                dst[di + 1] = uint8_t(std::clamp(int(std::lround(g * inv)), 0, 255));
                dst[di + 2] = uint8_t(std::clamp(int(std::lround(b * inv)), 0, 255));
                dst[di + 3] = uint8_t(std::clamp(int(std::lround(a * inv)), 0, 255));
            }
        }
        return;
    }
    for (int y = 0; y < dh; ++y) {
        float fy = (float(y) + 0.5f) * float(sh) / float(dh) - 0.5f;
        int y0 = std::clamp(int(std::floor(fy)), 0, sh - 1);
        int y1 = std::clamp(y0 + 1, 0, sh - 1);
        float ty = clampf(fy - float(y0), 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            float fx = (float(x) + 0.5f) * float(sw) / float(dw) - 0.5f;
            int x0 = std::clamp(int(std::floor(fx)), 0, sw - 1);
            int x1 = std::clamp(x0 + 1, 0, sw - 1);
            float tx = clampf(fx - float(x0), 0.0f, 1.0f);
            size_t i00 = (size_t(y0) * sw + x0) * 4;
            size_t i10 = (size_t(y0) * sw + x1) * 4;
            size_t i01 = (size_t(y1) * sw + x0) * 4;
            size_t i11 = (size_t(y1) * sw + x1) * 4;
            size_t di = (size_t(y) * dw + x) * 4;
            for (int c = 0; c < 4; ++c) {
                float v = lerpf(lerpf(src[i00 + c], src[i10 + c], tx),
                                lerpf(src[i01 + c], src[i11 + c], tx), ty);
                dst[di + c] = uint8_t(std::clamp(int(std::lround(v)), 0, 255));
            }
        }
    }
}

// Helper to decode a BC7 DDS file into RGBA8 at capped resolution using Vulkan
class GpuDdsDecoder {
public:
    VkContext* vk = nullptr;
    VkContext::Pipe pipe{};
    VkSampler samp = VK_NULL_HANDLE;

    void init(VkContext* ctx) {
        vk = ctx;
        pipe = vk->create_compute_pipeline(SHADER_DDS_TO_RGBA8, {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 12);
        samp = vk->create_sampler(false);
    }

    bool decode_dds_to_rgba8(const std::string& path, int max_dim, DecodedImageRGBA8& out) {
        RawDDS dds;
        if (!load_dds_file(path, dds)) return false;
        out.native_w = int(dds.width);
        out.native_h = int(dds.height);

        // Pick finest mip <= max_dim if available, otherwise mip 0 and GPU-downscale
        uint32_t chosenMip = 0;
        uint32_t mw = dds.width, mh = dds.height;
        size_t mipOffset = 0;
        auto bc7_mip_bytes = [](uint32_t w, uint32_t h) {
            return size_t(std::max(1u, (w + 3u) / 4u)) * size_t(std::max(1u, (h + 3u) / 4u)) * 16ull;
        };
        while (chosenMip + 1 < dds.mipCount && (int(mw) > max_dim || int(mh) > max_dim)) {
            size_t b = bc7_mip_bytes(mw, mh);
            if (mipOffset + b >= dds.data.size()) break;
            mipOffset += b;
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
            chosenMip++;
        }
        size_t mipBytes = bc7_mip_bytes(mw, mh);
        if (mipOffset + mipBytes > dds.data.size()) return false;

        int dw = nearest_pow2_capped(int(mw), max_dim);
        int dh = nearest_pow2_capped(int(mh), max_dim);
        out.width = dw;
        out.height = dh;

        // Decode as UNORM so sRGB bit values pass straight through without double gamma!
        VkFormat fmt = VK_FORMAT_BC7_UNORM_BLOCK;
        // Create temporary image, decode, and destroy immediately so we don't leak VRAM across 343 textures!
        VkImage srcImg = VK_NULL_HANDLE, dstImg = VK_NULL_HANDLE;
        VkDeviceMemory srcMem = VK_NULL_HANDLE, dstMem = VK_NULL_HANDLE;
        VkImageView srcView = VK_NULL_HANDLE, dstView = VK_NULL_HANDLE;

        auto make_tmp_img = [&](uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags u,
                                VkImage& im, VkDeviceMemory& mem, VkImageView& view) {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = f;
            ici.extent = {w, h, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = u;
            VK_CHECK(vkCreateImage(vk->device, &ici, nullptr, &im));
            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(vk->device, im, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = vk->find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(vk->device, &mai, nullptr, &mem));
            VK_CHECK(vkBindImageMemory(vk->device, im, mem, 0));
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = im;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = f;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(vk->device, &ivci, nullptr, &view));
        };

        make_tmp_img(mw, mh, fmt, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, srcImg, srcMem, srcView);
        make_tmp_img(uint32_t(dw), uint32_t(dh), VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, dstImg, dstMem, dstView);

        // Staging buffers (temporary, destroyed right after!)
        auto make_stg = [&](VkDeviceSize sz, VkBufferUsageFlags u, VkBuffer& b, VkDeviceMemory& m) {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VK_CHECK(vkCreateBuffer(vk->device, &bci, nullptr, &b));
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(vk->device, b, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = vk->find_mem(mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VK_CHECK(vkAllocateMemory(vk->device, &mai, nullptr, &m));
            VK_CHECK(vkBindBufferMemory(vk->device, b, m, 0));
        };

        VkBuffer upBuf, dnBuf;
        VkDeviceMemory upMem, dnMem;
        make_stg(mipBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, upBuf, upMem);
        size_t outBytes = size_t(dw) * dh * 4;
        make_stg(outBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, dnBuf, dnMem);

        void* p = nullptr;
        VK_CHECK(vkMapMemory(vk->device, upMem, 0, mipBytes, 0, &p));
        std::memcpy(p, dds.data.data() + mipOffset, mipBytes);
        vkUnmapMemory(vk->device, upMem);

        // Descriptor set (reusable pool? create tiny temporary pool or reset!)
        VkDescriptorPoolSize ps[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 2; dpci.pPoolSizes = ps;
        VkDescriptorPool tmpPool;
        VK_CHECK(vkCreateDescriptorPool(vk->device, &dpci, nullptr, &tmpPool));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = tmpPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &pipe.dsl;
        VkDescriptorSet ds;
        VK_CHECK(vkAllocateDescriptorSets(vk->device, &dsai, &ds));
        VkDescriptorImageInfo i0{samp, srcView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo i1{VK_NULL_HANDLE, dstView, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wds[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
        };
        vkUpdateDescriptorSets(vk->device, 2, wds, 0, nullptr);

        VkCommandBuffer cmd = vk->begin_cmd();
        VkContext::img_barrier(cmd, srcImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkContext::img_barrier(cmd, dstImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        VkBufferImageCopy rUp{};
        rUp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rUp.imageExtent = {mw, mh, 1};
        vkCmdCopyBufferToImage(cmd, upBuf, srcImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rUp);
        VkContext::img_barrier(cmd, srcImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        struct { int w, h, srgb; } pc{dw, dh, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (dw + 15) / 16, (dh + 15) / 16, 1);

        VkContext::img_barrier(cmd, dstImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy rDn{};
        rDn.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rDn.imageExtent = {uint32_t(dw), uint32_t(dh), 1};
        vkCmdCopyImageToBuffer(cmd, dstImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dnBuf, 1, &rDn);
        vk->end_submit_wait(cmd);

        out.rgba.resize(outBytes);
        VK_CHECK(vkMapMemory(vk->device, dnMem, 0, outBytes, 0, &p));
        std::memcpy(out.rgba.data(), p, outBytes);
        vkUnmapMemory(vk->device, dnMem);

        vkDestroyDescriptorPool(vk->device, tmpPool, nullptr);
        vkDestroyBuffer(vk->device, upBuf, nullptr); vkFreeMemory(vk->device, upMem, nullptr);
        vkDestroyBuffer(vk->device, dnBuf, nullptr); vkFreeMemory(vk->device, dnMem, nullptr);
        vkDestroyImageView(vk->device, srcView, nullptr); vkDestroyImage(vk->device, srcImg, nullptr); vkFreeMemory(vk->device, srcMem, nullptr);
        vkDestroyImageView(vk->device, dstView, nullptr); vkDestroyImage(vk->device, dstImg, nullptr); vkFreeMemory(vk->device, dstMem, nullptr);
        return true;
    }
};

inline std::string resolve_tex_uri(const cgltf_texture* tex, const std::string& base_dir) {
    if (!tex) return "";
    const cgltf_image* img = tex->image;
    // Check MSFT_texture_dds extension (used in NVIDIA RTXDI Bistro!)
    for (cgltf_size i = 0; i < tex->extensions_count; ++i) {
        if (tex->extensions[i].name && std::strcmp(tex->extensions[i].name, "MSFT_texture_dds") == 0) {
            // Find source index in extension data JSON: {"source":N}
            if (tex->extensions[i].data) {
                const char* s = std::strstr(tex->extensions[i].data, "source");
                if (s) {
                    const char* col = std::strchr(s, ':');
                    if (col) {
                        int idx = std::atoi(col + 1);
                        // We'll resolve via parent cgltf_data in caller if needed; fallback below
                        (void)idx;
                    }
                }
            }
        }
    }
    if (!img || !img->uri) return "";
    std::string p = base_dir + "/" + img->uri;
    if (std::filesystem::exists(p)) return p;
    // Try swapping .png -> .dds if MSFT_texture_dds is present
    if (p.size() > 4 && p.substr(p.size() - 4) == ".png") {
        std::string pdds = p.substr(0, p.size() - 4) + ".dds";
        if (std::filesystem::exists(pdds)) return pdds;
    }
    return "";
}

inline LoadedScene load_gltf_scene(const std::string& name,
                                   const std::string& gltf_path,
                                   int max_tex_dim,
                                   GpuDdsDecoder& dds_dec,
                                   std::function<void(uint32_t, LoadedMaterial&)> on_material_built = nullptr,
                                   bool keep_img_cache = true,
                                   bool load_pixels = true) {
    LoadedScene scene;
    scene.name = name;
    std::string base_dir = std::filesystem::path(gltf_path).parent_path().string();

    cgltf_options opts{};
    cgltf_data* data = nullptr;
    if (cgltf_parse_file(&opts, gltf_path.c_str(), &data) != cgltf_result_success) {
        throw std::runtime_error("Failed to parse glTF: " + gltf_path);
    }
    if (cgltf_load_buffers(&opts, data, gltf_path.c_str()) != cgltf_result_success) {
        cgltf_free(data);
        throw std::runtime_error("Failed to load glTF buffers: " + gltf_path);
    }

    // Cache decoded images by file path (or decode transiently in streaming mode to keep RAM < 2 GB at 4K!)
    std::map<std::string, DecodedImageRGBA8> img_cache;
    auto load_one_image = [&](const std::string& path, DecodedImageRGBA8& dec) -> bool {
        if (path.empty()) return false;
        if (path.size() > 4 && path.substr(path.size() - 4) == ".dds") {
            return dds_dec.decode_dds_to_rgba8(path, max_tex_dim, dec);
        } else {
            int w, h, comp;
            uint8_t* px = stbi_load(path.c_str(), &w, &h, &comp, 4);
            if (!px) return false;
            dec.native_w = w; dec.native_h = h;
            dec.width = nearest_pow2_capped(w, max_tex_dim);
            dec.height = nearest_pow2_capped(h, max_tex_dim);
            dec.rgba.resize(size_t(dec.width) * dec.height * 4);
            resample_rgba8(px, w, h, dec.rgba.data(), dec.width, dec.height);
            stbi_image_free(px);
            return true;
        }
    };
    auto get_image = [&](const std::string& path, DecodedImageRGBA8& tmp_storage) -> const DecodedImageRGBA8* {
        if (path.empty()) return nullptr;
        if (!keep_img_cache) {
            return load_one_image(path, tmp_storage) ? &tmp_storage : nullptr;
        }
        auto it = img_cache.find(path);
        if (it != img_cache.end()) return &it->second;
        DecodedImageRGBA8 dec;
        if (!load_one_image(path, dec)) return nullptr;
        auto [ins, _] = img_cache.emplace(path, std::move(dec));
        return &ins->second;
    };

    // Deduplicate materials by (albedo_path, normal_path, orm_path, baseColorFactor_q, alphaMasked)
    std::map<std::string, uint32_t> mat_dedup;
    std::vector<uint32_t> gltf_mat_to_id(data->materials_count + 1, 0u);

    auto build_mat = [&](const cgltf_material* m, uint32_t gltf_idx) -> uint32_t {
        std::string alb_p, nrm_p, orm_p;
        bool is_spec_gloss = (m && m->has_pbr_specular_glossiness);
        bool is_masked = (m && m->alpha_mode == cgltf_alpha_mode_mask);
        float baseF[4] = {0.75f, 0.75f, 0.75f, 1.0f};
        float roughF = 0.65f, metalF = 0.0f, glossF = 0.5f;

        if (m) {
            if (m->normal_texture.texture) nrm_p = resolve_tex_uri(m->normal_texture.texture, base_dir);
            if (is_spec_gloss) {
                const auto& sg = m->pbr_specular_glossiness;
                if (sg.diffuse_texture.texture) alb_p = resolve_tex_uri(sg.diffuse_texture.texture, base_dir);
                if (sg.specular_glossiness_texture.texture) orm_p = resolve_tex_uri(sg.specular_glossiness_texture.texture, base_dir);
                for (int i = 0; i < 4; ++i) baseF[i] = sg.diffuse_factor[i];
                glossF = sg.glossiness_factor;
            } else if (m->has_pbr_metallic_roughness) {
                const auto& mr = m->pbr_metallic_roughness;
                if (mr.base_color_texture.texture) alb_p = resolve_tex_uri(mr.base_color_texture.texture, base_dir);
                if (mr.metallic_roughness_texture.texture) orm_p = resolve_tex_uri(mr.metallic_roughness_texture.texture, base_dir);
                for (int i = 0; i < 4; ++i) baseF[i] = mr.base_color_factor[i];
                roughF = mr.roughness_factor;
                metalF = mr.metallic_factor;
            }
        }

        // Dedup key
        char keyBuf[128];
        std::snprintf(keyBuf, sizeof(keyBuf), "|%d|%d|%.2f,%.2f,%.2f|%.2f,%.2f",
                      int(is_spec_gloss), int(is_masked), baseF[0], baseF[1], baseF[2], roughF, metalF);
        std::string key = alb_p + "|" + nrm_p + "|" + orm_p + keyBuf;
        auto it = mat_dedup.find(key);
        if (it != mat_dedup.end()) return it->second;

        uint32_t id = uint32_t(scene.materials.size());
        mat_dedup[key] = id;

        LoadedMaterial lm;
        lm.name = (m && m->name) ? m->name : ("mat_" + std::to_string(gltf_idx));
        lm.is_alpha_masked = is_masked;
        lm.is_spec_gloss = is_spec_gloss;
        for (int i = 0; i < 4; ++i) lm.baseF[i] = baseF[i];
        lm.roughF = roughF; lm.metalF = metalF; lm.glossF = glossF;
        lm.dds_albedo_path = alb_p;
        lm.dds_normal_path = nrm_p;
        lm.dds_spec_path = orm_p;
        lm.pbr.name = lm.name;

        if (!load_pixels) {
            scene.materials.push_back(std::move(lm));
            return id;
        }

        DecodedImageRGBA8 tmpAlb, tmpNrm, tmpOrm;
        const DecodedImageRGBA8* imAlb = get_image(alb_p, tmpAlb);
        const DecodedImageRGBA8* imNrm = get_image(nrm_p, tmpNrm);
        const DecodedImageRGBA8* imOrm = get_image(orm_p, tmpOrm);

        int w = 64, h = 64, nw = 64, nh = 64;
        if (imAlb) { w = imAlb->width; h = imAlb->height; nw = imAlb->native_w; nh = imAlb->native_h; }
        else if (imNrm) { w = imNrm->width; h = imNrm->height; nw = imNrm->native_w; nh = imNrm->native_h; }
        else if (imOrm) { w = imOrm->width; h = imOrm->height; nw = imOrm->native_w; nh = imOrm->native_h; }
        w = std::max(64, w);
        h = std::max(64, h);

        lm.native_w = nw;
        lm.native_h = nh;
        lm.pbr.resize(w, h);

        // Resample auxiliary maps if they differ in size from albedo
        std::vector<uint8_t> albBuf, nrmBuf, ormBuf;
        const uint8_t* pAlb = nullptr;
        const uint8_t* pNrm = nullptr;
        const uint8_t* pOrm = nullptr;
        if (imAlb) {
            if (imAlb->width == w && imAlb->height == h) pAlb = imAlb->rgba.data();
            else { albBuf.resize(size_t(w) * h * 4); resample_rgba8(imAlb->rgba.data(), imAlb->width, imAlb->height, albBuf.data(), w, h); pAlb = albBuf.data(); }
        }
        if (imNrm) {
            if (imNrm->width == w && imNrm->height == h) pNrm = imNrm->rgba.data();
            else { nrmBuf.resize(size_t(w) * h * 4); resample_rgba8(imNrm->rgba.data(), imNrm->width, imNrm->height, nrmBuf.data(), w, h); pNrm = nrmBuf.data(); }
        }
        if (imOrm) {
            if (imOrm->width == w && imOrm->height == h) pOrm = imOrm->rgba.data();
            else { ormBuf.resize(size_t(w) * h * 4); resample_rgba8(imOrm->rgba.data(), imOrm->width, imOrm->height, ormBuf.data(), w, h); pOrm = ormBuf.data(); }
        }

        size_t n = size_t(w) * h;
        for (size_t i = 0; i < n; ++i) {
            float r = pAlb ? (pAlb[i * 4 + 0] / 255.0f) * baseF[0] : baseF[0];
            float g = pAlb ? (pAlb[i * 4 + 1] / 255.0f) * baseF[1] : baseF[1];
            float b = pAlb ? (pAlb[i * 4 + 2] / 255.0f) * baseF[2] : baseF[2];
            float a = pAlb ? (pAlb[i * 4 + 3] / 255.0f) * baseF[3] : baseF[3];

            float nx = 0.0f, ny = 0.0f;
            if (pNrm) {
                nx = (pNrm[i * 4 + 0] / 255.0f) * 2.0f - 1.0f;
                ny = (pNrm[i * 4 + 1] / 255.0f) * 2.0f - 1.0f;
                float len2 = nx * nx + ny * ny;
                if (len2 > 0.99f) { float sc = 0.995f / std::sqrt(len2); nx *= sc; ny *= sc; }
            }

            float rough = roughF, metal = metalF;
            if (is_spec_gloss) {
                if (pOrm) {
                    float sr = pOrm[i * 4 + 0] / 255.0f;
                    float sg = pOrm[i * 4 + 1] / 255.0f;
                    float sb = pOrm[i * 4 + 2] / 255.0f;
                    float gl = (pOrm[i * 4 + 3] / 255.0f) * glossF;
                    rough = clampf(1.0f - gl, 0.06f, 1.0f);
                    float specMax = std::max({sr, sg, sb});
                    metal = smoothstep(0.28f, 0.55f, specMax);
                } else {
                    rough = clampf(1.0f - glossF, 0.06f, 1.0f);
                    metal = 0.0f;
                }
            } else {
                if (pOrm) {
                    rough = clampf((pOrm[i * 4 + 1] / 255.0f) * roughF, 0.06f, 1.0f);
                    metal = clampf((pOrm[i * 4 + 2] / 255.0f) * metalF, 0.0f, 1.0f);
                }
            }

            lm.pbr.ch[0][i] = clampf(r, 0.0f, 1.0f);
            lm.pbr.ch[1][i] = clampf(g, 0.0f, 1.0f);
            lm.pbr.ch[2][i] = clampf(b, 0.0f, 1.0f);
            lm.pbr.ch[3][i] = clampf(nx, -1.0f, 1.0f);
            lm.pbr.ch[4][i] = clampf(ny, -1.0f, 1.0f);
            lm.pbr.ch[5][i] = rough;
            lm.pbr.ch[6][i] = metal;
            lm.pbr.ch[7][i] = is_masked ? clampf(a, 0.0f, 1.0f) : 1.0f;
        }

        if (is_masked) {
            lm.alpha_mask_r8.resize(n);
            for (size_t i = 0; i < n; ++i)
                lm.alpha_mask_r8[i] = uint8_t(clampf(lm.pbr.ch[7][i], 0.0f, 1.0f) * 255.0f + 0.5f);
        }

        scene.native_mip0_pixels += uint64_t(nw) * uint64_t(nh);
        if (on_material_built) {
            on_material_built(id, lm);
        }
        scene.materials.push_back(std::move(lm));
        return id;
    };

    for (cgltf_size i = 0; i < data->materials_count; ++i) {
        gltf_mat_to_id[i] = build_mat(&data->materials[i], uint32_t(i));
    }
    uint32_t default_mat = build_mat(nullptr, uint32_t(data->materials_count));
    gltf_mat_to_id[data->materials_count] = default_mat;

    // Traverse scene graph and flatten all instanced meshes into world space (grouped by material for fast draw calls!)
    struct Bucket {
        std::vector<SceneVertex> verts;
        std::vector<uint32_t> inds;
    };
    std::vector<Bucket> buckets(scene.materials.size());

    auto mat4_mul = [](const float A[16], const float B[16], float out[16]) {
        float R[16];
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                R[c * 4 + r] = A[0 * 4 + r] * B[c * 4 + 0] + A[1 * 4 + r] * B[c * 4 + 1]
                             + A[2 * 4 + r] * B[c * 4 + 2] + A[3 * 4 + r] * B[c * 4 + 3];
        std::memcpy(out, R, 64);
    };

    std::function<void(const cgltf_node*, const float[16])> visit_node;
    visit_node = [&](const cgltf_node* node, const float parentM[16]) {
        float localM[16], worldM[16];
        cgltf_node_transform_local(node, localM);
        mat4_mul(parentM, localM, worldM);

        // Normal matrix (upper 3x3, assuming uniform/orthogonal scale; normalize per vertex)
        if (node->mesh) {
            const cgltf_mesh* mesh = node->mesh;
            for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi) {
                const cgltf_primitive& prim = mesh->primitives[pi];
                if (prim.type != cgltf_primitive_type_triangles) continue;

                const cgltf_accessor* accPos = nullptr;
                const cgltf_accessor* accNrm = nullptr;
                const cgltf_accessor* accTan = nullptr;
                const cgltf_accessor* accUv = nullptr;
                for (cgltf_size ai = 0; ai < prim.attributes_count; ++ai) {
                    const auto& attr = prim.attributes[ai];
                    if (attr.type == cgltf_attribute_type_position) accPos = attr.data;
                    else if (attr.type == cgltf_attribute_type_normal) accNrm = attr.data;
                    else if (attr.type == cgltf_attribute_type_tangent) accTan = attr.data;
                    else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) accUv = attr.data;
                }
                if (!accPos) continue;

                uint32_t gMatIdx = prim.material ? uint32_t(prim.material - data->materials) : uint32_t(data->materials_count);
                uint32_t matId = gltf_mat_to_id[gMatIdx];
                auto& bkt = buckets[matId];
                uint32_t baseV = uint32_t(bkt.verts.size());

                size_t vc = accPos->count;
                bkt.verts.resize(baseV + vc);
                for (size_t vi = 0; vi < vc; ++vi) {
                    float p[3] = {0, 0, 0}, n[3] = {0, 1, 0}, t[4] = {1, 0, 0, 1}, uv[2] = {0, 0};
                    cgltf_accessor_read_float(accPos, vi, p, 3);
                    if (accNrm) cgltf_accessor_read_float(accNrm, vi, n, 3);
                    if (accTan) cgltf_accessor_read_float(accTan, vi, t, 4);
                    if (accUv) cgltf_accessor_read_float(accUv, vi, uv, 2);

                    float wx = worldM[0] * p[0] + worldM[4] * p[1] + worldM[8]  * p[2] + worldM[12];
                    float wy = worldM[1] * p[0] + worldM[5] * p[1] + worldM[9]  * p[2] + worldM[13];
                    float wz = worldM[2] * p[0] + worldM[6] * p[1] + worldM[10] * p[2] + worldM[14];

                    float wnx = worldM[0] * n[0] + worldM[4] * n[1] + worldM[8]  * n[2];
                    float wny = worldM[1] * n[0] + worldM[5] * n[1] + worldM[9]  * n[2];
                    float wnz = worldM[2] * n[0] + worldM[6] * n[1] + worldM[10] * n[2];
                    Vec3 wn = norm3({wnx, wny, wnz});

                    Vec3 wt{1, 0, 0};
                    float tw = 1.0f;
                    if (accTan) {
                        float wtx = worldM[0] * t[0] + worldM[4] * t[1] + worldM[8]  * t[2];
                        float wty = worldM[1] * t[0] + worldM[5] * t[1] + worldM[9]  * t[2];
                        float wtz = worldM[2] * t[0] + worldM[6] * t[1] + worldM[10] * t[2];
                        wt = norm3({wtx, wty, wtz});
                        tw = (t[3] < 0.0f) ? -1.0f : 1.0f;
                    } else {
                        // Clean orthogonal tangent fallback
                        Vec3 up = (std::abs(wn.y) < 0.99f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
                        wt = norm3({up.y * wn.z - up.z * wn.y, up.z * wn.x - up.x * wn.z, up.x * wn.y - up.y * wn.x});
                    }

                    bkt.verts[baseV + vi] = {wx, wy, wz, uv[0], wn.x, wn.y, wn.z, uv[1], wt.x, wt.y, wt.z, tw};
                    scene.bbox_min[0] = std::min(scene.bbox_min[0], wx); scene.bbox_max[0] = std::max(scene.bbox_max[0], wx);
                    scene.bbox_min[1] = std::min(scene.bbox_min[1], wy); scene.bbox_max[1] = std::max(scene.bbox_max[1], wy);
                    scene.bbox_min[2] = std::min(scene.bbox_min[2], wz); scene.bbox_max[2] = std::max(scene.bbox_max[2], wz);
                }

                if (prim.indices) {
                    size_t ic = prim.indices->count;
                    size_t oldI = bkt.inds.size();
                    bkt.inds.resize(oldI + ic);
                    for (size_t ii = 0; ii < ic; ++ii) {
                        bkt.inds[oldI + ii] = baseV + uint32_t(cgltf_accessor_read_index(prim.indices, ii));
                    }
                } else {
                    for (size_t vi = 0; vi < vc; ++vi) bkt.inds.push_back(baseV + uint32_t(vi));
                }
            }
        }

        for (cgltf_size ci = 0; ci < node->children_count; ++ci) {
            visit_node(node->children[ci], worldM);
        }
    };

    float ident[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    const cgltf_scene* sc = data->scene ? data->scene : &data->scenes[0];
    for (cgltf_size ri = 0; ri < sc->nodes_count; ++ri) {
        visit_node(sc->nodes[ri], ident);
    }

    // Merge buckets into single contiguous vertex/index buffer + per-triangle matID
    for (uint32_t m = 0; m < uint32_t(buckets.size()); ++m) {
        auto& bkt = buckets[m];
        if (bkt.inds.empty()) continue;
        uint32_t vOff = uint32_t(scene.vertices.size());
        uint32_t iOff = uint32_t(scene.indices.size());
        scene.vertices.insert(scene.vertices.end(), bkt.verts.begin(), bkt.verts.end());
        for (uint32_t idx : bkt.inds) scene.indices.push_back(vOff + idx);
        uint32_t triCnt = uint32_t(bkt.inds.size() / 3);
        scene.tri_mat_id.insert(scene.tri_mat_id.end(), triCnt, m);
        scene.draws.push_back({iOff, uint32_t(bkt.inds.size()), m, scene.materials[m].is_alpha_masked});
    }

    cgltf_free(data);
    std::cout << "Loaded scene '" << name << "': " << (scene.indices.size() / 3)
              << " tris, " << scene.vertices.size() << " verts, "
              << scene.materials.size() << " unique PBR materials (" << img_cache.size() << " unique textures)\n";
    return scene;
}

} // namespace jtc
