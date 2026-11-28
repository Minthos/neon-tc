// ---------------------------------------------------------------------------
// JTC-Direct Benchmark: Zero-Cache Multi-Scale Linear KLT in Pure HW BC7/BC5
// Tests:
//   0. Hardware VK_FORMAT_BC7_UNORM_BLOCK bit-exactness self-test on GTX 1650
//   1. Rate-Distortion across m1_m4 (512), PavingStones141 (1K), Sponza mat_17 (1K)
//   2. Real GTX 1650 1920x1080 8x Aniso Perspective PBR Runtime Timing & Quality
// ---------------------------------------------------------------------------

#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb_image.h"

#include "jtc_direct.hpp"
#include "vk_bench.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace jtc;

static std::vector<uint8_t> load_rgb8_file(const std::string& path, int& w, int& h) {
    int comp = 0;
    unsigned char* p = stbi_load(path.c_str(), &w, &h, &comp, 3);
    if (!p) throw std::runtime_error("Failed to load: " + path);
    std::vector<uint8_t> out(p, p + size_t(w) * h * 3);
    stbi_image_free(p);
    return out;
}

static void save_ppm_rgb(const std::string& path, int w, int h, const std::vector<uint8_t>& rgb) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
}

static void save_ppm_rgba(const std::string& path, int w, int h, const std::vector<uint8_t>& rgba) {
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    save_ppm_rgb(path, w, h, rgb);
}

static inline uint8_t f01_to_u8(float v) { return uint8_t(std::clamp(int(std::lround(v * 255.0f)), 0, 255)); }
static inline uint8_t nrm_to_u8(float v) { return uint8_t(std::clamp(int(std::lround((v * 0.5f + 0.5f) * 255.0f)), 0, 255)); }

static double psnr_u8(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double mse = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { double d = double(a[i]) - double(b[i]); mse += d * d; }
    mse /= std::max<size_t>(1, a.size());
    return (mse < 1e-12) ? 99.99 : 10.0 * std::log10((255.0 * 255.0) / mse);
}

struct EvalMetrics {
    double alb_psnr = 0, nrm_rgb_psnr = 0, nrm_xy_psnr = 0, nrm_ang_deg = 0;
    double ch5_psnr = 0, ch6_psnr = 0, ch7_psnr = 0, avg8_psnr = 0;
};

static EvalMetrics eval_pbr(const PBRTexture& ref, const PBRTexture& rec,
                            const std::vector<uint8_t>& refNrmRgb, bool hasCh7) {
    const size_t n = size_t(ref.width) * ref.height;
    double mseAlb = 0, mseNrmRgb = 0, mseNrmXY = 0, mse5 = 0, mse6 = 0, mse7 = 0, angSum = 0;
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            double d = double(f01_to_u8(ref.ch[c][i])) - double(f01_to_u8(rec.ch[c][i]));
            mseAlb += d * d;
        }
        float rnx = clampf(rec.ch[3][i], -1.0f, 1.0f);
        float rny = clampf(rec.ch[4][i], -1.0f, 1.0f);
        float rnz = std::sqrt(std::max(0.0f, 1.0f - rnx * rnx - rny * rny));
        uint8_t rnx8 = nrm_to_u8(rnx), rny8 = nrm_to_u8(rny), rnz8 = nrm_to_u8(rnz);
        uint8_t onx8 = refNrmRgb[i * 3 + 0], ony8 = refNrmRgb[i * 3 + 1], onz8 = refNrmRgb[i * 3 + 2];
        double dx = double(onx8) - double(rnx8), dy = double(ony8) - double(rny8), dz = double(onz8) - double(rnz8);
        mseNrmXY += dx * dx + dy * dy;
        mseNrmRgb += dx * dx + dy * dy + dz * dz;

        float ax = (onx8 / 255.0f) * 2.0f - 1.0f, ay = (ony8 / 255.0f) * 2.0f - 1.0f, az = (onz8 / 255.0f) * 2.0f - 1.0f;
        float al = std::sqrt(ax * ax + ay * ay + az * az); if (al > 1e-6f) { ax /= al; ay /= al; az /= al; }
        float bx = (rnx8 / 255.0f) * 2.0f - 1.0f, by = (rny8 / 255.0f) * 2.0f - 1.0f, bz = (rnz8 / 255.0f) * 2.0f - 1.0f;
        float bl = std::sqrt(bx * bx + by * by + bz * bz); if (bl > 1e-6f) { bx /= bl; by /= bl; bz /= bl; }
        angSum += std::acos(double(clampf(ax * bx + ay * by + az * bz, -1.0f, 1.0f))) * (180.0 / 3.14159265358979323846);

        double d5 = double(f01_to_u8(ref.ch[5][i])) - double(f01_to_u8(rec.ch[5][i]));
        double d6 = double(f01_to_u8(ref.ch[6][i])) - double(f01_to_u8(rec.ch[6][i]));
        double d7 = double(f01_to_u8(ref.ch[7][i])) - double(f01_to_u8(rec.ch[7][i]));
        mse5 += d5 * d5; mse6 += d6 * d6; mse7 += d7 * d7;
    }
    auto toP = [](double m) { return (m < 1e-12) ? 99.99 : 10.0 * std::log10((255.0 * 255.0) / m); };
    EvalMetrics m{};
    m.alb_psnr = toP(mseAlb / (3.0 * n));
    m.nrm_rgb_psnr = toP(mseNrmRgb / (3.0 * n));
    m.nrm_xy_psnr = toP(mseNrmXY / (2.0 * n));
    m.nrm_ang_deg = angSum / double(n);
    m.ch5_psnr = toP(mse5 / double(n));
    m.ch6_psnr = toP(mse6 / double(n));
    m.ch7_psnr = hasCh7 ? toP(mse7 / double(n)) : 99.99;
    double ac = hasCh7 ? 8.0 : 7.0;
    m.avg8_psnr = toP((mseAlb + mseNrmXY + mse5 + mse6 + (hasCh7 ? mse7 : 0.0)) / (ac * double(n)));
    return m;
}

static PBRTexture downsample_pbr_box(const PBRTexture& src) {
    PBRTexture dst;
    int nw = std::max(1, src.width / 2), nh = std::max(1, src.height / 2);
    dst.resize(nw, nh);
    for (int y = 0; y < nh; ++y)
        for (int x = 0; x < nw; ++x) {
            size_t i00 = size_t(y * 2) * src.width + x * 2;
            size_t i10 = size_t(y * 2) * src.width + std::min(src.width - 1, x * 2 + 1);
            size_t i01 = size_t(std::min(src.height - 1, y * 2 + 1)) * src.width + x * 2;
            size_t i11 = size_t(std::min(src.height - 1, y * 2 + 1)) * src.width + std::min(src.width - 1, x * 2 + 1);
            size_t di = size_t(y) * nw + x;
            for (int c = 0; c < 8; ++c) dst.ch[c][di] = 0.25f * (src.ch[c][i00] + src.ch[c][i10] + src.ch[c][i01] + src.ch[c][i11]);
        }
    return dst;
}

static double avg8_psnr_simple(const PBRTexture& a, const PBRTexture& b, bool hasCh7) {
    const size_t n = size_t(a.width) * a.height;
    int nc = hasCh7 ? 8 : 7;
    double mse = 0.0;
    for (int c = 0; c < nc; ++c) {
        bool isNrm = (c == 3 || c == 4);
        for (size_t i = 0; i < n; ++i) {
            double d = double(isNrm ? nrm_to_u8(a.ch[c][i]) : f01_to_u8(a.ch[c][i]))
                     - double(isNrm ? nrm_to_u8(b.ch[c][i]) : f01_to_u8(b.ch[c][i]));
            mse += d * d;
        }
    }
    mse /= (double(nc) * double(n));
    return (mse < 1e-12) ? 99.99 : 10.0 * std::log10((255.0 * 255.0) / mse);
}

// ---------------------------------------------------------------------------
// Identical 1920x1080 Perspective PBR Plane Shaders
// ---------------------------------------------------------------------------
static const char* GLSL_PLANE_COMMON = R"GLSL(
struct PlaneHit { vec2 uv, dUVdx, dUVdy; vec3 worldPos, viewDir; bool hit; };
PlaneHit evalPerspectivePlane(vec2 px, vec2 res) {
    vec2 ndc = (px / res) * 2.0 - 1.0; ndc.y = -ndc.y;
    float aspect = res.x / res.y;
    vec3 fwd = normalize(vec3(0.0, -0.46, 1.0));
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);
    float tanHalf = 0.58;
    vec3 rd = normalize(fwd + right * (ndc.x * aspect * tanHalf) + up * (ndc.y * tanHalf));
    PlaneHit h;
    if (rd.y >= -0.04) { h.hit = false; h.uv = h.dUVdx = h.dUVdy = vec2(0.0); h.worldPos = vec3(0.0); h.viewDir = -rd; return h; }
    vec3 wp = vec3(0.0, 1.35, 0.0) + rd * (-1.35 / rd.y);
    vec2 uv = wp.xz * 0.42;
    vec2 ndcX = ((px + vec2(1.0, 0.0)) / res) * 2.0 - 1.0; ndcX.y = -ndcX.y;
    vec3 rdX = normalize(fwd + right * (ndcX.x * aspect * tanHalf) + up * (ndcX.y * tanHalf));
    vec3 wpX = vec3(0.0, 1.35, 0.0) + rdX * (-1.35 / min(rdX.y, -0.02));
    vec2 ndcY = ((px + vec2(0.0, 1.0)) / res) * 2.0 - 1.0; ndcY.y = -ndcY.y;
    vec3 rdY = normalize(fwd + right * (ndcY.x * aspect * tanHalf) + up * (ndcY.y * tanHalf));
    vec3 wpY = vec3(0.0, 1.35, 0.0) + rdY * (-1.35 / min(rdY.y, -0.02));
    h.hit = true; h.uv = uv; h.dUVdx = wpX.xz * 0.42 - uv; h.dUVdy = wpY.xz * 0.42 - uv;
    h.worldPos = wp; h.viewDir = -rd;
    return h;
}
vec3 shadePBR(vec3 albSrgb, vec2 nxy, float rough, float ao, vec3 V) {
    vec3 alb = pow(clamp(albSrgb, 0.0, 1.0), vec3(2.2));
    float nz = sqrt(max(0.001, 1.0 - dot(nxy, nxy)));
    vec3 N = normalize(vec3(nxy.x, nz, nxy.y));
    vec3 L = normalize(vec3(0.55, 0.72, -0.42));
    vec3 H = normalize(L + V);
    float NdotL = max(dot(N, L), 0.0), NdotV = max(dot(N, V), 0.001);
    float NdotH = max(dot(N, H), 0.0), VdotH = max(dot(V, H), 0.0);
    float r = clamp(rough, 0.06, 1.0), a = r * r, a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-5);
    float k = (r + 1.0) * (r + 1.0) * 0.125;
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    vec3 F = vec3(0.04) + vec3(0.96) * pow(1.0 - VdotH, 5.0);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 diff = (1.0 - F) * alb / 3.14159265;
    vec3 col = (diff + spec) * vec3(2.8, 2.65, 2.4) * NdotL + alb * vec3(0.18, 0.21, 0.26) * ao;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    return clamp(pow(max(col, vec3(0.0)), vec3(1.0 / 2.2)), 0.0, 1.0);
}
)GLSL";

static std::string build_shader_uncomp() {
    return std::string("#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n") + GLSL_PLANE_COMMON + R"GLSL(
layout(set = 0, binding = 0) uniform sampler2D texAlb;
layout(set = 0, binding = 1) uniform sampler2D texNrm;
layout(set = 0, binding = 2) uniform sampler2D texRad;
layout(set = 0, binding = 3, rgba8) writeonly uniform image2D imgOut;
layout(push_constant) uniform PC { uint w, h, p0, p1; } pc;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    PlaneHit ph = evalPerspectivePlane(vec2(px) + 0.5, vec2(pc.w, pc.h));
    if (!ph.hit) { imageStore(imgOut, px, vec4(0.32, 0.48, 0.72, 1.0)); return; }
    vec3 alb = textureGrad(texAlb, ph.uv, ph.dUVdx, ph.dUVdy).rgb;
    vec2 nxy = textureGrad(texNrm, ph.uv, ph.dUVdx, ph.dUVdy).rg * 2.0 - 1.0;
    vec3 rad = textureGrad(texRad, ph.uv, ph.dUVdx, ph.dUVdy).rgb;
    imageStore(imgOut, px, vec4(shadePBR(alb, nxy, rad.r, rad.g, ph.viewDir), 1.0));
}
)GLSL";
}

// 2-TAP (or 3-TAP if plane0_bc5_pair) JTC-Direct-BC7 Shader!
// ONLY 2 hardware textureGrad calls + 14 dot4 FMAs, ZERO dequant, ZERO cross-products, ZERO LRU!
static std::string build_shader_direct_bc7(bool plane0_bc5_pair) {
    std::string s = std::string("#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n") + GLSL_PLANE_COMMON + R"GLSL(
layout(std140, set = 0, binding = 0) uniform DirectBC7U {
    vec4 M0[8];
    vec4 M1[8];
    vec4 biasLo;
    vec4 biasHi;
} cb;
layout(set = 0, binding = 1) uniform sampler2D tex0;
layout(set = 0, binding = 2) uniform sampler2D tex0b;
layout(set = 0, binding = 3) uniform sampler2D tex1;
layout(set = 0, binding = 4, rgba8) writeonly uniform image2D imgOut;
layout(push_constant) uniform PC { uint w, h, p0, p1; } pc;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    PlaneHit ph = evalPerspectivePlane(vec2(px) + 0.5, vec2(pc.w, pc.h));
    if (!ph.hit) { imageStore(imgOut, px, vec4(0.32, 0.48, 0.72, 1.0)); return; }
)GLSL";
    if (plane0_bc5_pair) {
        s += "    vec4 s0 = vec4(textureGrad(tex0, ph.uv, ph.dUVdx, ph.dUVdy).rg, textureGrad(tex0b, ph.uv, ph.dUVdx, ph.dUVdy).rg);\n";
    } else {
        s += "    vec4 s0 = textureGrad(tex0, ph.uv, ph.dUVdx, ph.dUVdy);\n";
    }
    s += R"GLSL(
    vec4 s1 = textureGrad(tex1, ph.uv, ph.dUVdx, ph.dUVdy);
    #define ROW(R) (dot(cb.M0[R], s0) + dot(cb.M1[R], s1))
    vec3 alb = vec3(ROW(0), ROW(1), ROW(2)) + cb.biasLo.rgb;
    vec2 nxy = (vec2(ROW(3), ROW(4)) + vec2(cb.biasLo.a, cb.biasHi.r)) * 2.0 - 1.0;
    float rough = ROW(5) + cb.biasHi.g;
    float ao    = ROW(6) + cb.biasHi.b;
    imageStore(imgOut, px, vec4(shadePBR(alb, nxy, rough, ao, ph.viewDir), 1.0));
}
)GLSL";
    return s;
}

static VkSampler create_aniso_sampler(VkContext& vk, float maxAniso, float mipLodBias) {
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.mipLodBias = mipLodBias;
    sci.anisotropyEnable = (maxAniso > 1.0f) ? VK_TRUE : VK_FALSE;
    sci.maxAnisotropy = std::min(maxAniso, vk.props.limits.maxSamplerAnisotropy);
    sci.maxLod = 16.0f;
    VkSampler s;
    VK_CHECK(vkCreateSampler(vk.device, &sci, nullptr, &s));
    vk.samplers.push_back(s);
    return s;
}

static VkContext::Img upload_mips_vk(VkContext& vk, int w0, int h0, VkFormat fmt,
                                     const std::vector<std::vector<uint8_t>>& mips) {
    auto img = vk.create_image(w0, h0, fmt,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               uint32_t(mips.size()));
    size_t total = 0;
    for (auto& m : mips) total += (m.size() + 15) & ~size_t(15);
    auto stg = vk.create_buffer(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* ptr = nullptr;
    VK_CHECK(vkMapMemory(vk.device, stg.mem, 0, total, 0, &ptr));
    std::vector<VkBufferImageCopy> copies;
    size_t off = 0;
    int cw = w0, ch = h0;
    for (size_t m = 0; m < mips.size(); ++m) {
        std::memcpy(static_cast<uint8_t*>(ptr) + off, mips[m].data(), mips[m].size());
        VkBufferImageCopy c{};
        c.bufferOffset = off;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
        c.imageExtent = {uint32_t(cw), uint32_t(ch), 1};
        copies.push_back(c);
        off += (mips[m].size() + 15) & ~size_t(15);
        cw = std::max(1, cw >> 1);
        ch = std::max(1, ch >> 1);
    }
    vkUnmapMemory(vk.device, stg.mem);

    VkCommandBuffer cmd = vk.begin_cmd();
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, uint32_t(mips.size()), 0, 1};
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    vkCmdCopyBufferToImage(cmd, stg.buf, img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(copies.size()), copies.data());
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    vk.end_submit_wait(cmd);
    return img;
}

// Hardware bit-exactness self-test for BC7 Modes 4, 5, 6 against real GPU VK_FORMAT_BC7_UNORM_BLOCK!
static void verify_bc7_hardware(VkContext& vk) {
    const int W = 64, H = 64;
    std::vector<float> c0(W * H), c1(W * H), c2(W * H), c3(W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = size_t(y) * W + x;
            c0[i] = std::fmod(0.13f * x + 0.07f * y + 0.5f * std::sin(x * 0.4f), 1.0f);
            if (c0[i] < 0) c0[i] += 1.0f;
            c1[i] = float((x * 17 ^ y * 29) & 255) / 255.0f;
            c2[i] = 0.5f + 0.48f * std::cos(y * 0.5f - x * 0.2f);
            c3[i] = float((x + y * 3) & 63) / 63.0f;
        }
    float wt[4] = {4.0f, 2.0f, 1.5f, 1.0f};
    auto bc7 = encode_bc7_plane(c0.data(), c1.data(), c2.data(), c3.data(), W, H, wt);

    std::vector<float> d0(W * H), d1(W * H), d2(W * H), d3(W * H);
    decode_bc7_plane(bc7.data(), W, H, d0.data(), d1.data(), d2.data(), d3.data());

    auto imBc7 = upload_mips_vk(vk, W, H, VK_FORMAT_BC7_UNORM_BLOCK, {bc7});
    auto imOut = vk.create_image(W, H, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
    {
        VkCommandBuffer cmd = vk.begin_cmd();
        VkContext::img_barrier(cmd, imOut.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        vk.end_submit_wait(cmd);
    }
    const char* sh = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D texIn;
layout(set = 0, binding = 1, rgba8) writeonly uniform image2D imgOut;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    vec4 v = texelFetch(texIn, p, 0);
    imageStore(imgOut, p, v);
}
)GLSL";
    auto pipe = vk.create_compute_pipeline(sh, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, 0);
    VkSampler s = create_aniso_sampler(vk, 1.0f, 0.0f);
    VkDescriptorSet ds = vk.alloc_ds(pipe.dsl);
    VkDescriptorImageInfo i0{s, imBc7.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo i1{VK_NULL_HANDLE, imOut.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i1, nullptr, nullptr},
    };
    vkUpdateDescriptorSets(vk.device, 2, w, 0, nullptr);
    VkCommandBuffer cmd = vk.begin_cmd();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
    vkCmdDispatch(cmd, W / 8, H / 8, 1);
    vk.end_submit_wait(cmd);
    std::vector<uint8_t> gpu(W * H * 4);
    vk.download_image(imOut, VK_IMAGE_LAYOUT_GENERAL, gpu.data(), gpu.size());

    int maxDiff = 0;
    int m4 = 0, m5 = 0, m6 = 0, m7 = 0;
    for (int b = 0; b < (W / 4) * (H / 4); ++b) {
        uint8_t b0 = bc7[b * 16];
        if (b0 & (1 << 4)) ++m4; else if (b0 & (1 << 5)) ++m5; else if (b0 & (1 << 6)) ++m6; else if (b0 & (1 << 7)) ++m7;
    }
    for (size_t i = 0; i < size_t(W) * H; ++i) {
        int r0 = int(std::lround(d0[i] * 255.0f)), r1 = int(std::lround(d1[i] * 255.0f));
        int r2 = int(std::lround(d2[i] * 255.0f)), r3 = int(std::lround(d3[i] * 255.0f));
        maxDiff = std::max(maxDiff, std::abs(r0 - int(gpu[i * 4 + 0])));
        maxDiff = std::max(maxDiff, std::abs(r1 - int(gpu[i * 4 + 1])));
        maxDiff = std::max(maxDiff, std::abs(r2 - int(gpu[i * 4 + 2])));
        maxDiff = std::max(maxDiff, std::abs(r3 - int(gpu[i * 4 + 3])));
    }
    std::printf("  [HW BC7 Self-Test on %s] Modes used: M4=%d M5=%d M6=%d M7=%d | Max GPU vs CPU diff: %d / 255 -> %s\n",
                vk.props.deviceName, m4, m5, m6, m7, maxDiff, (maxDiff == 0 ? "BIT-EXACT PASS!" : "MISMATCH!"));
    if (maxDiff > 0) throw std::runtime_error("BC7 hardware bit-exactness check failed!");
}

struct BenchMaterial {
    std::string name;
    PBRTexture pbr;
    std::vector<uint8_t> refNrmRgb;
    bool hasCh7 = true;
};

static BenchMaterial load_pavingstones() {
    BenchMaterial bm; bm.name = "PavingStones141_1K"; bm.hasCh7 = true;
    int w = 0, h = 0, nw = 0, nh = 0;
    auto col = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_Color.png", w, h);
    bm.refNrmRgb = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_NormalDX.png", nw, nh);
    auto rgh = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_Roughness.png", nw, nh);
    auto ao  = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_AmbientOcclusion.png", nw, nh);
    auto dsp = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_Displacement.png", nw, nh);
    bm.pbr.resize(w, h);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        bm.pbr.ch[0][i] = col[i * 3 + 0] / 255.0f; bm.pbr.ch[1][i] = col[i * 3 + 1] / 255.0f; bm.pbr.ch[2][i] = col[i * 3 + 2] / 255.0f;
        bm.pbr.ch[3][i] = (bm.refNrmRgb[i * 3 + 0] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[4][i] = (bm.refNrmRgb[i * 3 + 1] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[5][i] = rgh[i * 3 + 0] / 255.0f; bm.pbr.ch[6][i] = ao[i * 3 + 0] / 255.0f; bm.pbr.ch[7][i] = dsp[i * 3 + 0] / 255.0f;
    }
    return bm;
}

static BenchMaterial load_m1_m4() {
    BenchMaterial bm; bm.name = "m1_m4_512"; bm.hasCh7 = false;
    int w = 0, h = 0, nw = 0, nh = 0;
    auto col = load_rgb8_file("/tmp/nntc/examples/m3.png", w, h);
    bm.refNrmRgb = load_rgb8_file("/tmp/nntc/examples/m1.png", nw, nh);
    auto m2 = load_rgb8_file("/tmp/nntc/examples/m2.png", nw, nh);
    auto m4 = load_rgb8_file("/tmp/nntc/examples/m4.png", nw, nh);
    bm.pbr.resize(w, h);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        bm.pbr.ch[0][i] = col[i * 3 + 0] / 255.0f; bm.pbr.ch[1][i] = col[i * 3 + 1] / 255.0f; bm.pbr.ch[2][i] = col[i * 3 + 2] / 255.0f;
        bm.pbr.ch[3][i] = (bm.refNrmRgb[i * 3 + 0] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[4][i] = (bm.refNrmRgb[i * 3 + 1] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[5][i] = m2[i * 3 + 0] / 255.0f; bm.pbr.ch[6][i] = m4[i * 3 + 0] / 255.0f; bm.pbr.ch[7][i] = 1.0f;
    }
    return bm;
}

static BenchMaterial load_sponza17() {
    BenchMaterial bm; bm.name = "Sponza_mat17_1K"; bm.hasCh7 = false;
    int w = 0, h = 0, nw = 0, nh = 0;
    auto col = load_rgb8_file("/tmp/nntc_bench_src/sponza17_alb.png", w, h);
    bm.refNrmRgb = load_rgb8_file("/tmp/nntc_bench_src/sponza17_nrm.png", nw, nh);
    auto orm = load_rgb8_file("/tmp/nntc_bench_src/sponza17_orm.png", nw, nh);
    bm.pbr.resize(w, h);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        bm.pbr.ch[0][i] = col[i * 3 + 0] / 255.0f; bm.pbr.ch[1][i] = col[i * 3 + 1] / 255.0f; bm.pbr.ch[2][i] = col[i * 3 + 2] / 255.0f;
        bm.pbr.ch[3][i] = (bm.refNrmRgb[i * 3 + 0] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[4][i] = (bm.refNrmRgb[i * 3 + 1] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[5][i] = orm[i * 3 + 1] / 255.0f; bm.pbr.ch[6][i] = orm[i * 3 + 2] / 255.0f; bm.pbr.ch[7][i] = 1.0f;
    }
    return bm;
}

int main() {
    try {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "jtc_direct_bench";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t cnt = 0;
        vkEnumeratePhysicalDevices(inst, &cnt, nullptr);
        std::vector<VkPhysicalDevice> pds(cnt);
        vkEnumeratePhysicalDevices(inst, &cnt, pds.data());
        VkPhysicalDevice chosen = pds[0];
        for (auto pd : pds) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(pd, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { chosen = pd; break; }
        }
        VkContext vk;
        vk.init(inst, chosen);

        std::cout << "============================================================================\n";
        std::cout << "  JTC-Direct-BC7 (Zero-Cache 2-Tap Linear KLT in HW BC7) Benchmark\n";
        std::cout << "  GPU: " << vk.props.deviceName << "\n";
        std::cout << "============================================================================\n";

        verify_bc7_hardware(vk);

        std::vector<JtcDirectBC7Config> bc7Cfgs = {
            {"BC7(1x)+BC7(1/4x)",   4, true,  false, 2}, //  8.5 bpp base / 11.33 bpp w/ mips (2 taps!)
            {"BC7(1x)+BC7(1/2x)",   2, true,  false, 2}, // 10.0 bpp base / 13.33 bpp w/ mips (2 taps! Exact NNTC default!)
            {"BC7(1x)+RGBA8(1/4x)", 4, false, false, 2}, // 10.0 bpp base / 13.33 bpp w/ mips (2 taps! Exact NNTC default!)
            {"BC7(1x)+BC7(1x)",     1, true,  false, 2}, // 16.0 bpp base / 21.33 bpp w/ mips (2 taps! Full 8-ch 1x!)
            {"2xBC5(1x)+BC7(1/2x)", 2, true,  true,  2}, // 18.0 bpp base / 24.00 bpp w/ mips (3 taps! Exact NNTC max!)
        };

        std::vector<JtcDirectConfig> bc5Cfgs = {
            {"BC5 1+2+2",   1, 2, 2, true,  6},  //  6.5 bpp base /  8.67 bpp w/ mips (3 taps!)
            {"BC5 1+4+4",   1, 4, 4, false, 6},  // 10.0 bpp base / 13.33 bpp w/ mips (4 taps!)
        };

        std::vector<BenchMaterial> mats = {load_m1_m4(), load_pavingstones(), load_sponza17()};
        std::ofstream csv("results/jtc_direct_rd.csv");
        csv << "material,codec,config,width,height,total_bpp,enc_cpu_s,"
               "alb_psnr,nrm_rgb_psnr,nrm_xy_psnr,nrm_ang_deg,ch5_psnr,ch6_psnr,ch7_psnr,avg8_psnr,"
               "mip1_psnr,mip2_psnr,mip3_psnr\n";

        std::vector<JtcDirectBC7Asset> pavingBC7;

        for (auto& bm : mats) {
            std::cout << "\n--- Material: " << bm.name << " (" << bm.pbr.width << "x" << bm.pbr.height << ") ---\n";
            std::array<PBRTexture, 4> gtMips;
            gtMips[0] = bm.pbr;
            for (int L = 1; L < 4; ++L) gtMips[L] = downsample_pbr_box(gtMips[L - 1]);

            for (const auto& cfg : bc5Cfgs) {
                auto t0 = std::chrono::steady_clock::now();
                JtcDirectAsset asset = encode_jtc_direct(bm.pbr, bm.hasCh7, cfg);
                double encS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                PBRTexture rec0 = decode_jtc_direct_mip(asset, 0);
                EvalMetrics em = eval_pbr(bm.pbr, rec0, bm.refNrmRgb, bm.hasCh7);
                double m1 = avg8_psnr_simple(gtMips[1], decode_jtc_direct_mip(asset, 1), bm.hasCh7);
                double m2 = avg8_psnr_simple(gtMips[2], decode_jtc_direct_mip(asset, 2), bm.hasCh7);
                double m3 = avg8_psnr_simple(gtMips[3], decode_jtc_direct_mip(asset, 3), bm.hasCh7);
                std::printf("  JTC-Direct %-19s | %5.2f bpp (%4.2fs) | Alb %5.2f | NrmXY %5.2f (%4.2f deg) | Ch5 %5.2f | Ch6 %5.2f | Ch7 %5.2f | Avg %5.2f dB | M1-3: %.1f/%.1f/%.1f\n",
                            cfg.name.c_str(), asset.total_bpp, encS, em.alb_psnr, em.nrm_xy_psnr, em.nrm_ang_deg,
                            em.ch5_psnr, em.ch6_psnr, em.ch7_psnr, em.avg8_psnr, m1, m2, m3);
                csv << bm.name << ",JTC-Direct-BC5," << cfg.name << "," << bm.pbr.width << "," << bm.pbr.height << ","
                    << std::fixed << std::setprecision(3) << asset.total_bpp << "," << encS << ","
                    << em.alb_psnr << "," << em.nrm_rgb_psnr << "," << em.nrm_xy_psnr << "," << em.nrm_ang_deg << ","
                    << em.ch5_psnr << "," << em.ch6_psnr << "," << em.ch7_psnr << "," << em.avg8_psnr << ","
                    << m1 << "," << m2 << "," << m3 << "\n";
            }

            for (const auto& cfg : bc7Cfgs) {
                auto t0 = std::chrono::steady_clock::now();
                JtcDirectBC7Asset asset = encode_jtc_direct_bc7(bm.pbr, bm.hasCh7, cfg);
                double encS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                PBRTexture rec0 = decode_jtc_direct_bc7_mip(asset, 0);
                EvalMetrics em = eval_pbr(bm.pbr, rec0, bm.refNrmRgb, bm.hasCh7);
                double m1 = avg8_psnr_simple(gtMips[1], decode_jtc_direct_bc7_mip(asset, 1), bm.hasCh7);
                double m2 = avg8_psnr_simple(gtMips[2], decode_jtc_direct_bc7_mip(asset, 2), bm.hasCh7);
                double m3 = avg8_psnr_simple(gtMips[3], decode_jtc_direct_bc7_mip(asset, 3), bm.hasCh7);
                std::printf("  JTC-Direct %-19s | %5.2f bpp (%4.2fs) | Alb %5.2f | NrmXY %5.2f (%4.2f deg) | Ch5 %5.2f | Ch6 %5.2f | Ch7 %5.2f | Avg %5.2f dB | M1-3: %.1f/%.1f/%.1f\n",
                            cfg.name.c_str(), asset.total_bpp, encS, em.alb_psnr, em.nrm_xy_psnr, em.nrm_ang_deg,
                            em.ch5_psnr, em.ch6_psnr, em.ch7_psnr, em.avg8_psnr, m1, m2, m3);
                csv << bm.name << ",JTC-Direct-BC7," << cfg.name << "," << bm.pbr.width << "," << bm.pbr.height << ","
                    << std::fixed << std::setprecision(3) << asset.total_bpp << "," << encS << ","
                    << em.alb_psnr << "," << em.nrm_rgb_psnr << "," << em.nrm_xy_psnr << "," << em.nrm_ang_deg << ","
                    << em.ch5_psnr << "," << em.ch6_psnr << "," << em.ch7_psnr << "," << em.avg8_psnr << ","
                    << m1 << "," << m2 << "," << m3 << "\n";

                if (bm.name == "PavingStones141_1K") {
                    if (cfg.name == "BC7(1x)+BC7(1/2x)" || cfg.name == "BC7(1x)+BC7(1x)") {
                        std::string tag = (cfg.name == "BC7(1x)+BC7(1/2x)") ? "bc7_half" : "bc7_full";
                        size_t n = size_t(bm.pbr.width) * bm.pbr.height;
                        std::vector<uint8_t> cRgb(n * 3), nRgb(n * 3), rRgb(n * 3);
                        for (size_t i = 0; i < n; ++i) {
                            cRgb[i * 3 + 0] = f01_to_u8(rec0.ch[0][i]);
                            cRgb[i * 3 + 1] = f01_to_u8(rec0.ch[1][i]);
                            cRgb[i * 3 + 2] = f01_to_u8(rec0.ch[2][i]);
                            float nx = clampf(rec0.ch[3][i], -1.0f, 1.0f), ny = clampf(rec0.ch[4][i], -1.0f, 1.0f);
                            float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
                            nRgb[i * 3 + 0] = nrm_to_u8(nx); nRgb[i * 3 + 1] = nrm_to_u8(ny); nRgb[i * 3 + 2] = nrm_to_u8(nz);
                            uint8_t rv = f01_to_u8(rec0.ch[5][i]);
                            rRgb[i * 3 + 0] = rRgb[i * 3 + 1] = rRgb[i * 3 + 2] = rv;
                        }
                        save_ppm_rgb("results/paving_jtcdirect_" + tag + "_color.ppm", bm.pbr.width, bm.pbr.height, cRgb);
                        save_ppm_rgb("results/paving_jtcdirect_" + tag + "_normal.ppm", bm.pbr.width, bm.pbr.height, nRgb);
                        save_ppm_rgb("results/paving_jtcdirect_" + tag + "_rough.ppm", bm.pbr.width, bm.pbr.height, rRgb);
                    }
                    pavingBC7.push_back(std::move(asset));
                }
            }
        }
        csv.close();

        // --------------------------------------------------------------------
        // PART 2: Real GTX 1650 1920x1080 8x Aniso Perspective PBR Runtime!
        // --------------------------------------------------------------------
        std::cout << "\n============================================================================\n";
        std::cout << "  GPU Runtime Decode & Anisotropic Filtering (1920x1080, 8x Aniso, GTX 1650)\n";
        std::cout << "  Material: PavingStones141 (1024x1024) | 2-TAP ZERO-CACHE LINEAR BC7\n";
        std::cout << "============================================================================\n";

        const int SW = 1920, SH = 1080;
        auto imgOut = vk.create_image(SW, SH, VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgOut.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        VkSampler samp0 = create_aniso_sampler(vk, 8.0f, 0.0f);
        VkSampler samp1 = create_aniso_sampler(vk, 8.0f, 1.0f);
        VkSampler samp2 = create_aniso_sampler(vk, 8.0f, 2.0f);
        double tsPeriodMs = double(vk.props.limits.timestampPeriod) * 1e-6;
        double gpx = double(SW) * SH / 1e9;

        auto run_timed = [&](const VkContext::Pipe& p, VkDescriptorSet ds, std::vector<uint8_t>& outRgba) {
            struct { uint32_t w, h, p0, p1; } pc{uint32_t(SW), uint32_t(SH), 0, 0};
            for (int w = 0; w < 20; ++w) {
                VkCommandBuffer cmd = vk.begin_cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
                vk.end_submit_wait(cmd);
            }
            std::vector<double> ms; ms.reserve(80);
            for (int i = 0; i < 80; ++i) {
                VkCommandBuffer cmd = vk.begin_cmd();
                vkCmdResetQueryPool(cmd, vk.queryPool, 0, 2);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.queryPool, 0);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.queryPool, 1);
                vk.end_submit_wait(cmd);
                uint64_t ts[2]{};
                vkGetQueryPoolResults(vk.device, vk.queryPool, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                ms.push_back(double(ts[1] - ts[0]) * tsPeriodMs);
            }
            std::sort(ms.begin(), ms.end());
            outRgba.resize(size_t(SW) * SH * 4);
            vk.download_image(imgOut, VK_IMAGE_LAYOUT_GENERAL, outRgba.data(), outRgba.size());
            return ms[ms.size() / 2];
        };

        auto build_rgba_chain = [](int w, int h, const std::vector<uint8_t>& base) {
            std::vector<std::vector<uint8_t>> mips; mips.push_back(base);
            int cw = w, ch = h;
            while (cw > 1 || ch > 1) {
                int nw = std::max(1, cw >> 1), nh = std::max(1, ch >> 1);
                const auto& prev = mips.back();
                std::vector<uint8_t> nxt(size_t(nw) * nh * 4);
                for (int y = 0; y < nh; ++y) for (int x = 0; x < nw; ++x) {
                    int x0 = x * 2, x1 = std::min(cw - 1, x * 2 + 1), y0 = y * 2, y1 = std::min(ch - 1, y * 2 + 1);
                    for (int c = 0; c < 4; ++c) {
                        int s = prev[(size_t(y0) * cw + x0) * 4 + c] + prev[(size_t(y0) * cw + x1) * 4 + c]
                              + prev[(size_t(y1) * cw + x0) * 4 + c] + prev[(size_t(y1) * cw + x1) * 4 + c];
                        nxt[(size_t(y) * nw + x) * 4 + c] = uint8_t((s + 2) >> 2);
                    }
                }
                mips.push_back(std::move(nxt)); cw = nw; ch = nh;
            }
            return mips;
        };

        const auto& pav = mats[1];
        const int PW = pav.pbr.width, PH = pav.pbr.height;
        std::vector<uint8_t> uAlb(size_t(PW) * PH * 4), uNrm(size_t(PW) * PH * 4), uRad(size_t(PW) * PH * 4);
        for (size_t i = 0; i < size_t(PW) * PH; ++i) {
            uAlb[i * 4 + 0] = f01_to_u8(pav.pbr.ch[0][i]); uAlb[i * 4 + 1] = f01_to_u8(pav.pbr.ch[1][i]);
            uAlb[i * 4 + 2] = f01_to_u8(pav.pbr.ch[2][i]); uAlb[i * 4 + 3] = 255;
            uNrm[i * 4 + 0] = pav.refNrmRgb[i * 3 + 0]; uNrm[i * 4 + 1] = pav.refNrmRgb[i * 3 + 1];
            uNrm[i * 4 + 2] = pav.refNrmRgb[i * 3 + 2]; uNrm[i * 4 + 3] = 255;
            uRad[i * 4 + 0] = f01_to_u8(pav.pbr.ch[5][i]); uRad[i * 4 + 1] = f01_to_u8(pav.pbr.ch[6][i]);
            uRad[i * 4 + 2] = f01_to_u8(pav.pbr.ch[7][i]); uRad[i * 4 + 3] = 255;
        }
        auto imUAlb = upload_mips_vk(vk, PW, PH, VK_FORMAT_R8G8B8A8_UNORM, build_rgba_chain(PW, PH, uAlb));
        auto imUNrm = upload_mips_vk(vk, PW, PH, VK_FORMAT_R8G8B8A8_UNORM, build_rgba_chain(PW, PH, uNrm));
        auto imURad = upload_mips_vk(vk, PW, PH, VK_FORMAT_R8G8B8A8_UNORM, build_rgba_chain(PW, PH, uRad));

        auto pipeUncomp = vk.create_compute_pipeline(build_shader_uncomp().c_str(), {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16);
        VkDescriptorSet dsU = vk.alloc_ds(pipeUncomp.dsl);
        {
            VkDescriptorImageInfo i0{samp0, imUAlb.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i1{samp0, imUNrm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i2{samp0, imURad.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i3{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsU, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsU, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsU, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i2, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsU, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i3, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 4, w, 0, nullptr);
        }
        std::vector<uint8_t> gtPlane;
        double uncompMs = run_timed(pipeUncomp, dsU, gtPlane);
        save_ppm_rgba("results/plane_gt.ppm", SW, SH, gtPlane);
        std::printf("  %-46s | %6.3f ms (%5.2f Gpx/s) | Aniso PBR PSNR: GT (ref)\n",
                    "HW Uncompressed (3x RGBA8, 8x Aniso)", uncompMs, gpx / (uncompMs * 1e-3));

        std::ofstream rtCsv("results/jtc_direct_runtime.csv");
        rtCsv << "mode,total_bpp,shader_ms,gpx_per_sec,aniso_psnr_db\n";

        std::vector<VkDescriptorSetLayoutBinding> bBind = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        auto pipe2Tap = vk.create_compute_pipeline(build_shader_direct_bc7(false).c_str(), bBind, 16);
        auto pipe3Tap = vk.create_compute_pipeline(build_shader_direct_bc7(true).c_str(),  bBind, 16);

        for (const auto& a : pavingBC7) {
            auto collect = [&](auto fn) {
                std::vector<std::vector<uint8_t>> m;
                for (int i = 0; i < a.num_mips; ++i) m.push_back(fn(a.mips[i]));
                return m;
            };
            VkFormat f0 = a.cfg.plane0_bc5_pair ? VK_FORMAT_BC5_UNORM_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
            VkFormat f1 = a.cfg.plane1_bc7 ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_R8G8B8A8_UNORM;
            auto im0  = upload_mips_vk(vk, a.mips[0].w0, a.mips[0].h0, f0, collect([](const JtcDirectBC7Mip& d){ return d.tex0; }));
            auto im0b = a.cfg.plane0_bc5_pair ? upload_mips_vk(vk, a.mips[0].w0, a.mips[0].h0, VK_FORMAT_BC5_UNORM_BLOCK, collect([](const JtcDirectBC7Mip& d){ return d.tex0b; })) : im0;
            auto im1  = upload_mips_vk(vk, a.mips[0].w1, a.mips[0].h1, f1, collect([](const JtcDirectBC7Mip& d){ return d.tex1; }));

            struct alignas(16) DirectBC7U { float M0[8][4], M1[8][4], biasLo[4], biasHi[4]; } du{};
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 4; ++c) { du.M0[r][c] = a.M0[r][c]; du.M1[r][c] = a.M1[r][c]; }
                if (r < 4) du.biasLo[r] = a.bias[r]; else du.biasHi[r - 4] = a.bias[r];
            }
            auto bufU = vk.create_buffer(sizeof(du), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_buffer(bufU, &du, sizeof(du));

            const auto& pipe = a.cfg.plane0_bc5_pair ? pipe3Tap : pipe2Tap;
            // Single shared standard 8x aniso sampler (mipLodBias = 0.0f)!
            // Because tex1 is already 1/div resolution, Vulkan textureGrad automatically maps:
            //   mip 0 -> tex0[0] (1x) + tex1[0] (1/div x, fast bilinear mag!)
            //   mip m>=1 -> tex0[m] (1/2^m) + tex1[max(0, m-log2(div))] (FULL 1x res for mips >= 1!)
            VkSampler s1 = samp0;
            VkDescriptorSet ds = vk.alloc_ds(pipe.dsl);
            VkDescriptorBufferInfo bU{bufU.buf, 0, sizeof(du)};
            VkDescriptorImageInfo i0{samp0, im0.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i0b{samp0, im0b.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i1{s1, im1.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iO{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[5] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0b, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iO, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);

            std::vector<uint8_t> outPlane;
            double ms = run_timed(pipe, ds, outPlane);
            double psnr = psnr_u8(gtPlane, outPlane);
            int taps = a.cfg.plane0_bc5_pair ? 3 : 2;
            char lbl[72];
            std::snprintf(lbl, sizeof(lbl), "JTC-Direct %-19s (%5.2f bpp, %d tap)", a.cfg.name.c_str(), a.total_bpp, taps);
            std::printf("  %-46s | %6.3f ms (%5.2f Gpx/s) | Aniso PBR PSNR: %5.2f dB\n", lbl, ms, gpx / (ms * 1e-3), psnr);
            rtCsv << "JTC-Direct " << a.cfg.name << "," << a.total_bpp << "," << ms << "," << (gpx / (ms * 1e-3)) << "," << psnr << "\n";

            if (a.cfg.name == "BC7(1x)+BC7(1/2x)") save_ppm_rgba("results/plane_jtcdirect_bc7_half.ppm", SW, SH, outPlane);
            if (a.cfg.name == "BC7(1x)+BC7(1x)")   save_ppm_rgba("results/plane_jtcdirect_bc7_full.ppm", SW, SH, outPlane);
        }
        rtCsv.close();
        std::cout << "\nSaved results/jtc_direct_rd.csv and results/jtc_direct_runtime.csv!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
