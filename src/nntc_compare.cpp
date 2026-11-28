// ---------------------------------------------------------------------------
// Head-to-Head Benchmark: JTC-8ch (GPU Vulkan) vs. NNTC (richgel999/nntc) vs. HW BCn
// Measures:
//   1. Rate-Distortion (Mip-0 per-map PSNR, Normal Angular Error, Combined 8-ch PSNR,
//      and Mip 0..3 chain PSNR vs. exact total mip-chain bpp)
//   2. GPU JTC-8ch Encoder Throughput on GTX 1650 (wall ms & pure GPU compute Mpx/s)
//   3. Real GTX 1650 Vulkan Runtime Shader Throughput & Anisotropic Filtering Quality
//      (1920x1080 perspective-tilted PBR plane: Uncomp GT vs. NNTC c0=2/4 vs. JTC-8ch)
// ---------------------------------------------------------------------------

#include "bcn_ref.hpp"
#include "gpu_jtc8_enc.hpp"
#include "jtc8_codec.hpp"
#include "jtc_cpu.hpp"
#include "pbr_gen.hpp"
#include "vk_bench.hpp"

#include "/tmp/nntc/shared/dds.h"
#include "/tmp/nntc/shared/nntc_json.h"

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

// ---------------------------------------------------------------------------
// Helpers: Load RGB / Grey PNGs, Save PPM, Exact 8-bit PSNR & Normal Angular Error
// ---------------------------------------------------------------------------
static std::vector<uint8_t> load_rgb8_file(const std::string& path, int& w, int& h) {
    int comp = 0;
    unsigned char* p = stbi_load(path.c_str(), &w, &h, &comp, 3);
    if (!p) throw std::runtime_error("Failed to load image: " + path);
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

static inline uint8_t f01_to_u8(float v) {
    return uint8_t(std::clamp(int(std::lround(v * 255.0f)), 0, 255));
}

static inline uint8_t nrm_to_u8(float v) {
    return uint8_t(std::clamp(int(std::lround((v * 0.5f + 0.5f) * 255.0f)), 0, 255));
}

static double psnr_u8(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double mse = 0.0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        double d = double(a[i]) - double(b[i]);
        mse += d * d;
    }
    mse /= std::max<size_t>(1, n);
    return (mse < 1e-12) ? 99.99 : 10.0 * std::log10((255.0 * 255.0) / mse);
}

// Bit-exact JTC-8ch decode matching GPU LRU 8-bit UNORM quantization at every mip level
static std::array<PBRTexture, 4> decode_jtc8_all_mips(const JTC8MaterialEncoded& enc) {
    // Reconstruct mip 3 from 2 x RGBA8_UNORM base
    std::array<LatentImage, 4> rec;
    rec[3].resize(enc.base_w, enc.base_h, 8);
    const size_t bn = size_t(enc.base_w) * enc.base_h;
    for (int c = 0; c < 8; ++c) {
        float mn = enc.lat_min[c], span = enc.lat_max[c] - mn;
        for (size_t i = 0; i < bn; ++i) {
            uint8_t q = (c < 4) ? enc.base_rgba0[i * 4 + c] : enc.base_rgba1[i * 4 + (c - 4)];
            rec[3].ch[c][i] = mn + (float(q) / 255.0f) * span;
        }
    }

    // Closed-loop Laplacian decode mip 2 -> 1 -> 0 with exact 8-bit UNORM clamping
    for (int L = 2; L >= 0; --L) {
        LatentImage pred = upsample_latent_bilinear(rec[L + 1], enc.mips[L].width, enc.mips[L].height);
        LatentImage cur = decode_mip_level_cpu(enc.mips[L], &pred, 8, enc.q_mip[L], enc.q_slope);
        const size_t n = size_t(cur.width) * cur.height;
        for (int c = 0; c < 8; ++c) {
            float mn = enc.lat_min[c], span = enc.lat_max[c] - mn;
            float inv_span = 1.0f / span;
            for (size_t i = 0; i < n; ++i) {
                float u01 = clampf((cur.ch[c][i] - mn) * inv_span, 0.0f, 1.0f);
                float q8 = std::round(u01 * 255.0f) / 255.0f;
                cur.ch[c][i] = mn + q8 * span;
            }
        }
        rec[L] = std::move(cur);
    }

    std::array<PBRTexture, 4> out;
    for (int L = 0; L < 4; ++L) out[L] = expand_from_latent(rec[L], enc.klt, "jtc8");
    return out;
}

static std::array<LatentImage, 4> decode_jtc8_latents(const JTC8MaterialEncoded& enc) {
    std::array<LatentImage, 4> rec;
    rec[3].resize(enc.base_w, enc.base_h, 8);
    const size_t bn = size_t(enc.base_w) * enc.base_h;
    for (int c = 0; c < 8; ++c) {
        float mn = enc.lat_min[c], span = enc.lat_max[c] - mn;
        for (size_t i = 0; i < bn; ++i) {
            uint8_t q = (c < 4) ? enc.base_rgba0[i * 4 + c] : enc.base_rgba1[i * 4 + (c - 4)];
            rec[3].ch[c][i] = mn + (float(q) / 255.0f) * span;
        }
    }
    for (int L = 2; L >= 0; --L) {
        LatentImage pred = upsample_latent_bilinear(rec[L + 1], enc.mips[L].width, enc.mips[L].height);
        LatentImage cur = decode_mip_level_cpu(enc.mips[L], &pred, 8, enc.q_mip[L], enc.q_slope);
        const size_t n = size_t(cur.width) * cur.height;
        for (int c = 0; c < 8; ++c) {
            float mn = enc.lat_min[c], span = enc.lat_max[c] - mn;
            float inv_span = 1.0f / span;
            for (size_t i = 0; i < n; ++i) {
                float u01 = clampf((cur.ch[c][i] - mn) * inv_span, 0.0f, 1.0f);
                float q8 = std::round(u01 * 255.0f) / 255.0f;
                cur.ch[c][i] = mn + q8 * span;
            }
        }
        rec[L] = std::move(cur);
    }
    return rec;
}

struct EvalMetrics {
    double alb_psnr = 0.0;
    double nrm_rgb_psnr = 0.0;
    double nrm_xy_psnr = 0.0;
    double nrm_ang_deg = 0.0;
    double ch5_psnr = 0.0;
    double ch6_psnr = 0.0;
    double ch7_psnr = 0.0;
    double avg8_psnr = 0.0;
};

static EvalMetrics eval_pbr_vs_ref(const PBRTexture& ref, const PBRTexture& rec,
                                   const std::vector<uint8_t>& refNrmRgb, bool hasCh7) {
    const size_t n = size_t(ref.width) * ref.height;
    double mseAlb = 0.0, mseNrmRgb = 0.0, mseNrmXY = 0.0, mse5 = 0.0, mse6 = 0.0, mse7 = 0.0;
    double angSum = 0.0;

    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            double d = double(f01_to_u8(ref.ch[c][i])) - double(f01_to_u8(rec.ch[c][i]));
            mseAlb += d * d;
        }
        // Normal XY & reconstructed Z vs source 8-bit RGB normal map
        float rnx = clampf(rec.ch[3][i], -1.0f, 1.0f);
        float rny = clampf(rec.ch[4][i], -1.0f, 1.0f);
        float rnz = std::sqrt(std::max(0.0f, 1.0f - rnx * rnx - rny * rny));

        uint8_t rnx8 = nrm_to_u8(rnx), rny8 = nrm_to_u8(rny), rnz8 = nrm_to_u8(rnz);
        uint8_t onx8 = refNrmRgb[i * 3 + 0], ony8 = refNrmRgb[i * 3 + 1], onz8 = refNrmRgb[i * 3 + 2];
        double dx = double(onx8) - double(rnx8);
        double dy = double(ony8) - double(rny8);
        double dz = double(onz8) - double(rnz8);
        mseNrmXY += dx * dx + dy * dy;
        mseNrmRgb += dx * dx + dy * dy + dz * dz;

        // Angular error on unit-normalized vectors
        float ax = (float(onx8) / 255.0f) * 2.0f - 1.0f;
        float ay = (float(ony8) / 255.0f) * 2.0f - 1.0f;
        float az = (float(onz8) / 255.0f) * 2.0f - 1.0f;
        float al = std::sqrt(ax * ax + ay * ay + az * az);
        if (al > 1e-6f) { ax /= al; ay /= al; az /= al; }
        float bx = (float(rnx8) / 255.0f) * 2.0f - 1.0f;
        float by = (float(rny8) / 255.0f) * 2.0f - 1.0f;
        float bz = (float(rnz8) / 255.0f) * 2.0f - 1.0f;
        float bl = std::sqrt(bx * bx + by * by + bz * bz);
        if (bl > 1e-6f) { bx /= bl; by /= bl; bz /= bl; }
        float dp = clampf(ax * bx + ay * by + az * bz, -1.0f, 1.0f);
        angSum += std::acos(double(dp)) * (180.0 / 3.14159265358979323846);

        double d5 = double(f01_to_u8(ref.ch[5][i])) - double(f01_to_u8(rec.ch[5][i]));
        double d6 = double(f01_to_u8(ref.ch[6][i])) - double(f01_to_u8(rec.ch[6][i]));
        double d7 = double(f01_to_u8(ref.ch[7][i])) - double(f01_to_u8(rec.ch[7][i]));
        mse5 += d5 * d5;
        mse6 += d6 * d6;
        mse7 += d7 * d7;
    }

    auto to_psnr = [](double mse) { return (mse < 1e-12) ? 99.99 : 10.0 * std::log10((255.0 * 255.0) / mse); };
    EvalMetrics m{};
    m.alb_psnr     = to_psnr(mseAlb / (3.0 * n));
    m.nrm_rgb_psnr = to_psnr(mseNrmRgb / (3.0 * n));
    m.nrm_xy_psnr  = to_psnr(mseNrmXY / (2.0 * n));
    m.nrm_ang_deg  = angSum / double(n);
    m.ch5_psnr     = to_psnr(mse5 / double(n));
    m.ch6_psnr     = to_psnr(mse6 / double(n));
    m.ch7_psnr     = hasCh7 ? to_psnr(mse7 / double(n)) : 99.99;
    double activeCh = hasCh7 ? 8.0 : 7.0;
    double mseAll = (mseAlb + mseNrmXY + mse5 + mse6 + (hasCh7 ? mse7 : 0.0)) / (activeCh * double(n));
    m.avg8_psnr = to_psnr(mseAll);
    return m;
}

static PBRTexture downsample_pbr_box(const PBRTexture& src) {
    PBRTexture dst;
    int nw = std::max(1, src.width / 2), nh = std::max(1, src.height / 2);
    dst.resize(nw, nh);
    for (int y = 0; y < nh; ++y) {
        for (int x = 0; x < nw; ++x) {
            size_t i00 = size_t(y * 2) * src.width + (x * 2);
            size_t i10 = size_t(y * 2) * src.width + std::min(src.width - 1, x * 2 + 1);
            size_t i01 = size_t(std::min(src.height - 1, y * 2 + 1)) * src.width + (x * 2);
            size_t i11 = size_t(std::min(src.height - 1, y * 2 + 1)) * src.width + std::min(src.width - 1, x * 2 + 1);
            size_t di = size_t(y) * nw + x;
            for (int c = 0; c < 8; ++c) {
                dst.ch[c][di] = 0.25f * (src.ch[c][i00] + src.ch[c][i10] + src.ch[c][i01] + src.ch[c][i11]);
            }
        }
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
            uint8_t ua = isNrm ? nrm_to_u8(a.ch[c][i]) : f01_to_u8(a.ch[c][i]);
            uint8_t ub = isNrm ? nrm_to_u8(b.ch[c][i]) : f01_to_u8(b.ch[c][i]);
            double d = double(ua) - double(ub);
            mse += d * d;
        }
    }
    mse /= (double(nc) * double(n));
    return (mse < 1e-12) ? 99.99 : 10.0 * std::log10((255.0 * 255.0) / mse);
}

// ---------------------------------------------------------------------------
// Vulkan Runtime Shader Benchmark (1920x1080 Perspective-Tilted PBR Plane)
// Exact same PBR GGX lighting + analytical UV gradients across:
//   - Uncompressed Full-Res Ground Truth (3x hardware textureGrad)
//   - NNTC (exact decode_nntc from viewer_vk/bin/view.frag: scaled grads OR sampler lodBias)
//   - JTC-8ch (2x RGBA8 latent textureGrad + 8x8 linear inverse KLT/PCA)
// ---------------------------------------------------------------------------
static const char* GLSL_PERSPECTIVE_COMMON = R"GLSL(
struct PlaneHit {
    vec2 uv;
    vec2 dUVdx;
    vec2 dUVdy;
    vec3 worldPos;
    vec3 viewDir;
    bool hit;
};

PlaneHit evalPerspectivePlane(vec2 px, vec2 res) {
    // Camera at (0, 1.35, 0), looking down at -28 deg over an infinite tiled floor at y=0
    vec2 ndc = (px / res) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float aspect = res.x / res.y;
    vec3 fwd = normalize(vec3(0.0, -0.46, 1.0));
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);
    float tanHalf = 0.58;
    vec3 rd = normalize(fwd + right * (ndc.x * aspect * tanHalf) + up * (ndc.y * tanHalf));
    PlaneHit h;
    if (rd.y >= -0.04) {
        h.hit = false;
        h.uv = vec2(0.0); h.dUVdx = vec2(0.0); h.dUVdy = vec2(0.0);
        h.worldPos = vec3(0.0); h.viewDir = -rd;
        return h;
    }
    float t = -1.35 / rd.y;
    vec3 wp = vec3(0.0, 1.35, 0.0) + rd * t;
    vec2 uv = wp.xz * 0.42;

    // Exact screen-space partial derivatives via +/-0.5px finite rays
    vec2 ndcX = ((px + vec2(1.0, 0.0)) / res) * 2.0 - 1.0; ndcX.y = -ndcX.y;
    vec3 rdX = normalize(fwd + right * (ndcX.x * aspect * tanHalf) + up * (ndcX.y * tanHalf));
    vec3 wpX = vec3(0.0, 1.35, 0.0) + rdX * (-1.35 / min(rdX.y, -0.02));

    vec2 ndcY = ((px + vec2(0.0, 1.0)) / res) * 2.0 - 1.0; ndcY.y = -ndcY.y;
    vec3 rdY = normalize(fwd + right * (ndcY.x * aspect * tanHalf) + up * (ndcY.y * tanHalf));
    vec3 wpY = vec3(0.0, 1.35, 0.0) + rdY * (-1.35 / min(rdY.y, -0.02));

    h.hit = true;
    h.uv = uv;
    h.dUVdx = wpX.xz * 0.42 - uv;
    h.dUVdy = wpY.xz * 0.42 - uv;
    h.worldPos = wp;
    h.viewDir = -rd;
    return h;
}

vec3 shadePBR(vec3 albSrgb, vec2 nxy, float rough, float ao, vec3 V) {
    vec3 alb = pow(clamp(albSrgb, 0.0, 1.0), vec3(2.2));
    float nz = sqrt(max(0.001, 1.0 - dot(nxy, nxy)));
    // Tangent frame on y=0 floor: T=(1,0,0), B=(0,0,1), N=(0,1,0)
    vec3 N = normalize(vec3(nxy.x, nz, nxy.y));
    vec3 L = normalize(vec3(0.55, 0.72, -0.42));
    vec3 H = normalize(L + V);
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);
    float r = clamp(rough, 0.06, 1.0);
    float a = r * r;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-5);
    float k = (r + 1.0) * (r + 1.0) * 0.125;
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    vec3 F0 = vec3(0.04);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 diff = (1.0 - F) * alb / 3.14159265;
    vec3 col = (diff + spec) * vec3(2.8, 2.65, 2.4) * NdotL + alb * vec3(0.18, 0.21, 0.26) * ao;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    return clamp(pow(max(col, vec3(0.0)), vec3(1.0 / 2.2)), 0.0, 1.0);
}
)GLSL";

static std::string build_shader_plane_uncomp() {
    return std::string("#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n")
        + GLSL_PERSPECTIVE_COMMON + R"GLSL(
layout(set = 0, binding = 0) uniform sampler2D texAlb;
layout(set = 0, binding = 1) uniform sampler2D texNrm;
layout(set = 0, binding = 2) uniform sampler2D texRad;
layout(set = 0, binding = 3, rgba8) writeonly uniform image2D imgOut;
layout(push_constant) uniform PC { uint w, h, pad0, pad1; } pc;

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    PlaneHit ph = evalPerspectivePlane(vec2(px) + 0.5, vec2(pc.w, pc.h));
    if (!ph.hit) { imageStore(imgOut, px, vec4(0.32, 0.48, 0.72, 1.0)); return; }
    vec3 alb = textureGrad(texAlb, ph.uv, ph.dUVdx, ph.dUVdy).rgb;
    vec2 nxy = textureGrad(texNrm, ph.uv, ph.dUVdx, ph.dUVdy).rg * 2.0 - 1.0;
    vec3 rad = textureGrad(texRad, ph.uv, ph.dUVdx, ph.dUVdy).rgb;
    vec3 col = shadePBR(alb, nxy, rad.r, rad.g, ph.viewDir);
    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL";
}

static std::string build_shader_plane_nntc() {
    return std::string("#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n")
        + GLSL_PERSPECTIVE_COMMON + R"GLSL(
layout(std140, set = 0, binding = 0) uniform NntcU {
    vec4 lo0, hi0;
    vec4 lo1, hi1;
    ivec4 dims;     // C0, C1, nin, nout
    ivec4 sel;      // termMask, hasLat0b (1 or 2), isPacked3 (0=5tex, 1=3tex), useGradScale (0=lodBias, 1=scaledGrad)
    vec4 W[108];    // up to 18 outputs x 6 vec4s
    vec4 bias_[5];
} cb;
layout(set = 0, binding = 1) uniform sampler2D texLat0;
layout(set = 0, binding = 2) uniform sampler2D texLat0b;
layout(set = 0, binding = 3) uniform sampler2D texLat1;
layout(set = 0, binding = 4, rgba8) writeonly uniform image2D imgOut;
layout(push_constant) uniform PC { uint w, h, pad0, pad1; } pc;

void decode_nntc(vec4 z0, vec4 z1, out float outv[18]) {
    const int C0 = cb.dims.x, C1 = cb.dims.y, nin = cb.dims.z, nout = cb.dims.w;
    float phi[24];
    for (int i = 0; i < 24; ++i) phi[i] = 0.0;
    int k = 0;
    if ((cb.sel.x & 1) != 0) { for (int j = 0; j < 4; ++j) if (j < C1) phi[k++] = z1[j]; }
    if ((cb.sel.x & 2) != 0) { for (int i = 0; i < 4; ++i) if (i < C0) phi[k++] = z0[i]; }
    if ((cb.sel.x & 4) != 0) { for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) if (i < C0 && j < C1) phi[k++] = z0[i] * z1[j]; }
    for (int r = 0; r < nout; ++r) {
        float acc = cb.bias_[r >> 2][r & 3];
        for (int c = 0; c < nin; ++c) acc += cb.W[r * 6 + (c >> 2)][c & 3] * phi[c];
        outv[r] = acc;
    }
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    PlaneHit ph = evalPerspectivePlane(vec2(px) + 0.5, vec2(pc.w, pc.h));
    if (!ph.hit) { imageStore(imgOut, px, vec4(0.32, 0.48, 0.72, 1.0)); return; }

    vec4 s0 = textureGrad(texLat0, ph.uv, ph.dUVdx, ph.dUVdy);
    if (cb.sel.y == 2) s0.zw = textureGrad(texLat0b, ph.uv, ph.dUVdx, ph.dUVdy).rg;
    float gScale = (cb.sel.w != 0) ? 4.0 : 1.0;
    vec4 s1 = textureGrad(texLat1, ph.uv, ph.dUVdx * gScale, ph.dUVdy * gScale);

    vec4 z0 = cb.lo0 + s0 * (cb.hi0 - cb.lo0);
    vec4 z1 = cb.lo1 + s1 * (cb.hi1 - cb.lo1);
    float outv[18];
    decode_nntc(z0, z1, outv);

    vec3 alb = clamp(vec3(outv[0], outv[1], outv[2]), 0.0, 1.0);
    vec3 nrm = clamp(vec3(outv[3], outv[4], outv[5]), 0.0, 1.0) * 2.0 - 1.0;
    float nlen = length(nrm);
    if (nlen > 0.2) nrm /= nlen;
    float rough, ao;
    if (cb.sel.z != 0) {
        // Packed 3-tex: outv[6]=R, outv[7]=AO, outv[8]=Disp
        rough = clamp(outv[6], 0.0, 1.0);
        ao    = clamp(outv[7], 0.0, 1.0);
    } else {
        // Official 5-tex: t2=outv[6..8] (Rough), t3=outv[9..11] (AO)
        rough = clamp(outv[6], 0.0, 1.0);
        ao    = clamp(outv[9], 0.0, 1.0);
    }
    vec3 col = shadePBR(alb, nrm.xy, rough, ao, ph.viewDir);
    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL";
}

// Hand-specialized register-only vec4 dot-product NNTC shader (zero dynamic indexing / zero local spill!)
static std::string build_shader_plane_nntc_fast(int C0, int isPacked3) {
    // Only need the 8 PBR outputs used by shadePBR:
    //   albedo RGB = rows 0,1,2; normal RGB = rows 3,4,5; rough = row 6; ao = (isPacked3 ? row 7 : row 9)
    // Using exact vec4 dot products over phi0..phi5 (nin=14 -> 4 vec4s for C0=2; nin=24 -> 6 vec4s for C0=4)
    std::string s = std::string("#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n")
        + GLSL_PERSPECTIVE_COMMON + R"GLSL(
layout(std140, set = 0, binding = 0) uniform NntcU {
    vec4 lo0, hi0;
    vec4 lo1, hi1;
    ivec4 dims;
    ivec4 sel;
    vec4 W[108];
    vec4 bias_[5];
} cb;
layout(set = 0, binding = 1) uniform sampler2D texLat0;
layout(set = 0, binding = 2) uniform sampler2D texLat0b;
layout(set = 0, binding = 3) uniform sampler2D texLat1;
layout(set = 0, binding = 4, rgba8) writeonly uniform image2D imgOut;
layout(push_constant) uniform PC { uint w, h, pad0, pad1; } pc;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    PlaneHit ph = evalPerspectivePlane(vec2(px) + 0.5, vec2(pc.w, pc.h));
    if (!ph.hit) { imageStore(imgOut, px, vec4(0.32, 0.48, 0.72, 1.0)); return; }
)GLSL";

    if (C0 == 2) {
        s += R"GLSL(
    vec2 s0 = textureGrad(texLat0, ph.uv, ph.dUVdx, ph.dUVdy).rg;
    float gScale = (cb.sel.w != 0) ? 4.0 : 1.0;
    vec4 s1 = textureGrad(texLat1, ph.uv, ph.dUVdx * gScale, ph.dUVdy * gScale);
    vec2 z0 = cb.lo0.xy + s0 * (cb.hi0.xy - cb.lo0.xy);
    vec4 z1 = cb.lo1 + s1 * (cb.hi1 - cb.lo1);
    // phi = [z1.xyzw, z0.x, z0.y, z0.x*z1.x, z0.x*z1.y, z0.x*z1.z, z0.x*z1.w, z0.y*z1.x, z0.y*z1.y, z0.y*z1.z, z0.y*z1.w]
    vec4 p0 = z1;
    vec4 p1 = vec4(z0.x, z0.y, z0.x * z1.x, z0.x * z1.y);
    vec4 p2 = vec4(z0.x * z1.z, z0.x * z1.w, z0.y * z1.x, z0.y * z1.y);
    vec2 p3 = vec2(z0.y * z1.z, z0.y * z1.w);
    #define EVAL_ROW(R) (cb.bias_[(R)>>2][(R)&3] + dot(cb.W[(R)*6+0], p0) + dot(cb.W[(R)*6+1], p1) + dot(cb.W[(R)*6+2], p2) + dot(cb.W[(R)*6+3].xy, p3))
)GLSL";
    } else {
        s += R"GLSL(
    vec4 s0;
    s0.xy = textureGrad(texLat0, ph.uv, ph.dUVdx, ph.dUVdy).rg;
    s0.zw = textureGrad(texLat0b, ph.uv, ph.dUVdx, ph.dUVdy).rg;
    float gScale = (cb.sel.w != 0) ? 4.0 : 1.0;
    vec4 s1 = textureGrad(texLat1, ph.uv, ph.dUVdx * gScale, ph.dUVdy * gScale);
    vec4 z0 = cb.lo0 + s0 * (cb.hi0 - cb.lo0);
    vec4 z1 = cb.lo1 + s1 * (cb.hi1 - cb.lo1);
    // phi (24) = [z1, z0, z0.x*z1, z0.y*z1, z0.z*z1, z0.w*z1]
    vec4 p0 = z1;
    vec4 p1 = z0;
    vec4 p2 = z0.x * z1;
    vec4 p3 = z0.y * z1;
    vec4 p4 = z0.z * z1;
    vec4 p5 = z0.w * z1;
    #define EVAL_ROW(R) (cb.bias_[(R)>>2][(R)&3] + dot(cb.W[(R)*6+0], p0) + dot(cb.W[(R)*6+1], p1) + dot(cb.W[(R)*6+2], p2) + dot(cb.W[(R)*6+3], p3) + dot(cb.W[(R)*6+4], p4) + dot(cb.W[(R)*6+5], p5))
)GLSL";
    }
    s += isPacked3 ? R"GLSL(
    vec3 alb = clamp(vec3(EVAL_ROW(0), EVAL_ROW(1), EVAL_ROW(2)), 0.0, 1.0);
    vec3 nrm = clamp(vec3(EVAL_ROW(3), EVAL_ROW(4), EVAL_ROW(5)), 0.0, 1.0) * 2.0 - 1.0;
    float nlen = length(nrm); if (nlen > 0.2) nrm /= nlen;
    float rough = clamp(EVAL_ROW(6), 0.0, 1.0);
    float ao    = clamp(EVAL_ROW(7), 0.0, 1.0);
    vec3 col = shadePBR(alb, nrm.xy, rough, ao, ph.viewDir);
    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL" : R"GLSL(
    vec3 alb = clamp(vec3(EVAL_ROW(0), EVAL_ROW(1), EVAL_ROW(2)), 0.0, 1.0);
    vec3 nrm = clamp(vec3(EVAL_ROW(3), EVAL_ROW(4), EVAL_ROW(5)), 0.0, 1.0) * 2.0 - 1.0;
    float nlen = length(nrm); if (nlen > 0.2) nrm /= nlen;
    float rough = clamp(EVAL_ROW(6), 0.0, 1.0);
    float ao    = clamp(EVAL_ROW(9), 0.0, 1.0);
    vec3 col = shadePBR(alb, nrm.xy, rough, ao, ph.viewDir);
    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL";
    return s;
}

static std::string build_shader_plane_jtc8() {
    return std::string("#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n")
        + GLSL_PERSPECTIVE_COMMON + R"GLSL(
layout(std140, set = 0, binding = 0) uniform JtcU {
    vec4 meanLo, meanHi;
    vec4 invWeightLo, invWeightHi;
    vec4 invLo[8];
    vec4 invHi[8];
    vec4 latMinLo, latMaxLo;
    vec4 latMinHi, latMaxHi;
} jm;
layout(set = 0, binding = 1) uniform sampler2D texLat0;
layout(set = 0, binding = 2) uniform sampler2D texLat1;
layout(set = 0, binding = 3, rgba8) writeonly uniform image2D imgOut;
layout(push_constant) uniform PC { uint w, h, pad0, pad1; } pc;

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    PlaneHit ph = evalPerspectivePlane(vec2(px) + 0.5, vec2(pc.w, pc.h));
    if (!ph.hit) { imageStore(imgOut, px, vec4(0.32, 0.48, 0.72, 1.0)); return; }

    vec4 u0 = textureGrad(texLat0, ph.uv, ph.dUVdx, ph.dUVdy);
    vec4 u1 = textureGrad(texLat1, ph.uv, ph.dUVdx, ph.dUVdy);
    vec4 lat0 = mix(jm.latMinLo, jm.latMaxLo, u0);
    vec4 lat1 = mix(jm.latMinHi, jm.latMaxHi, u1);

    vec4 pbrLo = vec4(
        dot(jm.invLo[0], lat0) + dot(jm.invHi[0], lat1),
        dot(jm.invLo[1], lat0) + dot(jm.invHi[1], lat1),
        dot(jm.invLo[2], lat0) + dot(jm.invHi[2], lat1),
        dot(jm.invLo[3], lat0) + dot(jm.invHi[3], lat1)
    ) * jm.invWeightLo + jm.meanLo;

    vec4 pbrHi = vec4(
        dot(jm.invLo[4], lat0) + dot(jm.invHi[4], lat1),
        dot(jm.invLo[5], lat0) + dot(jm.invHi[5], lat1),
        dot(jm.invLo[6], lat0) + dot(jm.invHi[6], lat1),
        dot(jm.invLo[7], lat0) + dot(jm.invHi[7], lat1)
    ) * jm.invWeightHi + jm.meanHi;

    vec3 col = shadePBR(pbrLo.rgb, vec2(pbrLo.a, pbrHi.r), pbrHi.g, pbrHi.b, ph.viewDir);
    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL";
}

// ---------------------------------------------------------------------------
// NNTC Asset Loader -> Vulkan BC4/BC5/RGBA8 Mipmapped Images + Uniforms
// ---------------------------------------------------------------------------
struct alignas(16) NntcUniformGPU {
    float lo0[4], hi0[4];
    float lo1[4], hi1[4];
    int32_t dims[4];
    int32_t sel[4];
    float W[108 * 4];
    float bias[20];
};

static VkFormat dxgi_to_vk(int dxgi) {
    switch (dxgi) {
        case 61: return VK_FORMAT_R8_UNORM;
        case 49: return VK_FORMAT_R8G8_UNORM;
        case 28: return VK_FORMAT_R8G8B8A8_UNORM;
        case 80: return VK_FORMAT_BC4_UNORM_BLOCK;
        case 83: return VK_FORMAT_BC5_UNORM_BLOCK;
        default: throw std::runtime_error("Unsupported DXGI format in NNTC DDS: " + std::to_string(dxgi));
    }
}

static VkContext::Img upload_dds_to_vk(VkContext& vk, const DdsImage& dds) {
    VkFormat fmt = dxgi_to_vk(dds.dxgi);
    auto img = vk.create_image(dds.W, dds.H, fmt,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               uint32_t(dds.mips));
    size_t total = 0;
    for (auto& lv : dds.levels) total += (lv.size + 15) & ~size_t(15);
    auto stg = vk.create_buffer(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* ptr = nullptr;
    VK_CHECK(vkMapMemory(vk.device, stg.mem, 0, total, 0, &ptr));
    std::vector<VkBufferImageCopy> copies;
    size_t off = 0;
    for (int m = 0; m < dds.mips; ++m) {
        std::memcpy(static_cast<uint8_t*>(ptr) + off, dds.bytes.data() + dds.levels[m].offset, dds.levels[m].size);
        VkBufferImageCopy c{};
        c.bufferOffset = off;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
        c.imageExtent = {uint32_t(dds.levels[m].w), uint32_t(dds.levels[m].h), 1};
        copies.push_back(c);
        off += (dds.levels[m].size + 15) & ~size_t(15);
    }
    vkUnmapMemory(vk.device, stg.mem);

    VkCommandBuffer cmd = vk.begin_cmd();
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, uint32_t(dds.mips), 0, 1};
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

static VkContext::Img upload_rgba_mips_to_vk(VkContext& vk, int w, int h, const std::vector<std::vector<uint8_t>>& mips) {
    auto img = vk.create_image(w, h, VK_FORMAT_R8G8B8A8_UNORM,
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
    int mw = w, mh = h;
    for (size_t m = 0; m < mips.size(); ++m) {
        std::memcpy(static_cast<uint8_t*>(ptr) + off, mips[m].data(), mips[m].size());
        VkBufferImageCopy c{};
        c.bufferOffset = off;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
        c.imageExtent = {uint32_t(mw), uint32_t(mh), 1};
        copies.push_back(c);
        off += (mips[m].size() + 15) & ~size_t(15);
        mw = std::max(1, mw >> 1);
        mh = std::max(1, mh >> 1);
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

static VkSampler create_aniso_sampler(VkContext& vk, float maxAniso, float mipLodBias, bool clamp) {
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    VkSamplerAddressMode am = clamp ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeU = am;
    sci.addressModeV = am;
    sci.addressModeW = am;
    sci.mipLodBias = mipLodBias;
    sci.anisotropyEnable = (maxAniso > 1.0f) ? VK_TRUE : VK_FALSE;
    sci.maxAnisotropy = std::min(maxAniso, vk.props.limits.maxSamplerAnisotropy);
    sci.maxLod = 16.0f;
    VkSampler s;
    VK_CHECK(vkCreateSampler(vk.device, &sci, nullptr, &s));
    vk.samplers.push_back(s);
    return s;
}

static bool load_nntc_asset(const std::string& jsonPath, NntcUniformGPU& u,
                            DdsImage& dds0, DdsImage& dds0b, DdsImage& dds1, bool& has0b) {
    std::string txt = dds_read_file(jsonPath);
    if (txt.empty()) return false;
    JParser parser(txt);
    JVal root = parser.parse();
    if (!parser.ok) return false;

    std::string dir = ".";
    auto sl = jsonPath.find_last_of("/\\");
    if (sl != std::string::npos) dir = jsonPath.substr(0, sl);

    const JVal* texs = root.get("textures");
    const JVal* dec = root.get("decoder");
    if (!texs || texs->arr.size() < 2 || !dec) return false;
    const JVal* lv0 = &texs->arr[0];
    const JVal* lv1 = &texs->arr[1];

    int C0 = int(dec->number("C0"));
    int C1 = int(dec->number("C1"));
    int nin = int(dec->number("nin"));
    int nout = int(dec->number("nout"));

    std::memset(&u, 0, sizeof(u));
    u.dims[0] = C0; u.dims[1] = C1; u.dims[2] = nin; u.dims[3] = nout;

    int mask = 0;
    std::string terms = dec->string("terms");
    if (terms.find("a") != std::string::npos) mask |= 1;
    if (terms.find("b") != std::string::npos) mask |= 2;
    if (terms.find("sc") != std::string::npos) mask |= 4;
    if (mask == 0) mask = 7;
    u.sel[0] = mask;

    auto readArr4 = [](const JVal* a, float dst[4]) {
        if (!a) return;
        for (size_t i = 0; i < std::min<size_t>(4, a->arr.size()); ++i) dst[i] = float(a->arr[i].num);
    };
    if (const JVal* dq0 = lv0->get("dequantise")) {
        readArr4(dq0->get("lo"), u.lo0);
        readArr4(dq0->get("hi"), u.hi0);
    }
    if (const JVal* dq1 = lv1->get("dequantise")) {
        readArr4(dq1->get("lo"), u.lo1);
        readArr4(dq1->get("hi"), u.hi1);
    }

    if (const JVal* layers = dec->get("layers")) {
        if (!layers->arr.empty()) {
            const JVal& L0 = layers->arr[0];
            int rows = int(L0.number("rows"));
            int cols = int(L0.number("cols"));
            if (const JVal* W = L0.get("weights")) {
                for (int r = 0; r < std::min(18, rows); ++r) {
                    for (int c = 0; c < std::min(24, cols); ++c) {
                        size_t idx = size_t(r) * cols + c;
                        if (idx < W->arr.size()) u.W[r * 24 + c] = float(W->arr[idx].num);
                    }
                }
            }
            if (const JVal* B = L0.get("bias")) {
                for (int r = 0; r < std::min<int>(18, int(B->arr.size())); ++r) {
                    u.bias[r] = float(B->arr[r].num);
                }
            }
        }
    }

    has0b = false;
    std::string f0, f0b, f1;
    if (const JVal* files = lv0->get("files")) {
        if (files->arr.size() >= 1) f0 = dir + "/" + files->arr[0].string("file");
        if (files->arr.size() >= 2) { f0b = dir + "/" + files->arr[1].string("file"); has0b = true; }
    } else {
        f0 = dir + "/" + lv0->string("file");
    }
    f1 = dir + "/" + lv1->string("file");
    u.sel[1] = has0b ? 2 : 1;

    if (!dds_read(f0, dds0)) return false;
    if (has0b && !dds_read(f0b, dds0b)) return false;
    if (!dds_read(f1, dds1)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Material Set Definitions
// ---------------------------------------------------------------------------
struct BenchMaterial {
    std::string name;
    PBRTexture pbr;
    std::vector<uint8_t> refNrmRgb;
    bool hasCh7 = true;
    // Disk paths for GPU JTC-8ch encoder timing
    std::string gpuAlbPath, gpuNrmPath, gpuOrmPath;
};

static BenchMaterial load_pavingstones() {
    BenchMaterial bm;
    bm.name = "PavingStones141_1K";
    bm.hasCh7 = true;
    int w = 0, h = 0;
    auto col = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_Color.png", w, h);
    int nw = 0, nh = 0;
    bm.refNrmRgb = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_NormalDX.png", nw, nh);
    auto rgh = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_Roughness.png", nw, nh);
    auto ao  = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_AmbientOcclusion.png", nw, nh);
    auto dsp = load_rgb8_file("/tmp/nntc/examples/PavingStones141_1K-PNG_Displacement.png", nw, nh);
    bm.pbr.resize(w, h);
    bm.pbr.name = bm.name;
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        bm.pbr.ch[0][i] = col[i * 3 + 0] / 255.0f;
        bm.pbr.ch[1][i] = col[i * 3 + 1] / 255.0f;
        bm.pbr.ch[2][i] = col[i * 3 + 2] / 255.0f;
        bm.pbr.ch[3][i] = (bm.refNrmRgb[i * 3 + 0] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[4][i] = (bm.refNrmRgb[i * 3 + 1] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[5][i] = rgh[i * 3 + 0] / 255.0f;
        bm.pbr.ch[6][i] = ao[i * 3 + 0] / 255.0f;
        bm.pbr.ch[7][i] = dsp[i * 3 + 0] / 255.0f;
    }
    bm.gpuAlbPath = "/tmp/nntc/examples/PavingStones141_1K-PNG_Color.png";
    bm.gpuNrmPath = "/tmp/nntc/examples/PavingStones141_1K-PNG_NormalDX.png";
    bm.gpuOrmPath = "/tmp/nntc_bench_src/paving_rad.png";
    return bm;
}

static BenchMaterial load_m1_m4() {
    BenchMaterial bm;
    bm.name = "m1_m4_512";
    bm.hasCh7 = false;
    int w = 0, h = 0;
    auto col = load_rgb8_file("/tmp/nntc/examples/m3.png", w, h);
    int nw = 0, nh = 0;
    bm.refNrmRgb = load_rgb8_file("/tmp/nntc/examples/m1.png", nw, nh);
    auto m2 = load_rgb8_file("/tmp/nntc/examples/m2.png", nw, nh);
    auto m4 = load_rgb8_file("/tmp/nntc/examples/m4.png", nw, nh);
    bm.pbr.resize(w, h);
    bm.pbr.name = bm.name;
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        bm.pbr.ch[0][i] = col[i * 3 + 0] / 255.0f;
        bm.pbr.ch[1][i] = col[i * 3 + 1] / 255.0f;
        bm.pbr.ch[2][i] = col[i * 3 + 2] / 255.0f;
        bm.pbr.ch[3][i] = (bm.refNrmRgb[i * 3 + 0] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[4][i] = (bm.refNrmRgb[i * 3 + 1] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[5][i] = m2[i * 3 + 0] / 255.0f;
        bm.pbr.ch[6][i] = m4[i * 3 + 0] / 255.0f;
        bm.pbr.ch[7][i] = 1.0f;
    }
    bm.gpuAlbPath = "/tmp/nntc/examples/m3.png";
    bm.gpuNrmPath = "/tmp/nntc/examples/m1.png";
    bm.gpuOrmPath = "/tmp/nntc/examples/m2.png";
    return bm;
}

static BenchMaterial load_sponza17() {
    BenchMaterial bm;
    bm.name = "Sponza_mat17_1K";
    bm.hasCh7 = false;
    int w = 0, h = 0;
    auto col = load_rgb8_file("/tmp/nntc_bench_src/sponza17_alb.png", w, h);
    int nw = 0, nh = 0;
    bm.refNrmRgb = load_rgb8_file("/tmp/nntc_bench_src/sponza17_nrm.png", nw, nh);
    auto orm = load_rgb8_file("/tmp/nntc_bench_src/sponza17_orm.png", nw, nh);
    bm.pbr.resize(w, h);
    bm.pbr.name = bm.name;
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        bm.pbr.ch[0][i] = col[i * 3 + 0] / 255.0f;
        bm.pbr.ch[1][i] = col[i * 3 + 1] / 255.0f;
        bm.pbr.ch[2][i] = col[i * 3 + 2] / 255.0f;
        bm.pbr.ch[3][i] = (bm.refNrmRgb[i * 3 + 0] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[4][i] = (bm.refNrmRgb[i * 3 + 1] / 255.0f) * 2.0f - 1.0f;
        bm.pbr.ch[5][i] = orm[i * 3 + 1] / 255.0f; // G = Roughness
        bm.pbr.ch[6][i] = orm[i * 3 + 2] / 255.0f; // B = Metalness
        bm.pbr.ch[7][i] = 1.0f;
    }
    bm.gpuAlbPath = "/tmp/nntc_bench_src/sponza17_alb.png";
    bm.gpuNrmPath = "/tmp/nntc_bench_src/sponza17_nrm.png";
    bm.gpuOrmPath = "/tmp/nntc_bench_src/sponza17_orm.png";
    return bm;
}

int main() {
    try {
        // Init Vulkan on GTX 1650
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "nntc_compare";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t devCnt = 0;
        vkEnumeratePhysicalDevices(inst, &devCnt, nullptr);
        std::vector<VkPhysicalDevice> pds(devCnt);
        vkEnumeratePhysicalDevices(inst, &devCnt, pds.data());
        VkPhysicalDevice chosen = pds[0];
        for (auto pd : pds) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(pd, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { chosen = pd; break; }
        }

        VkContext vk;
        vk.init(inst, chosen);
        std::cout << "============================================================================\n";
        std::cout << "  JTC-8ch vs. NNTC (richgel999/nntc) vs. HW BCn Benchmark\n";
        std::cout << "  GPU: " << vk.props.deviceName << "\n";
        std::cout << "============================================================================\n";

        GpuJtc8Encoder gpuEnc;
        gpuEnc.init(&vk);

        std::vector<BenchMaterial> mats = {load_m1_m4(), load_pavingstones(), load_sponza17()};
        std::ofstream csv("results/nntc_vs_jtc_jtc_rd.csv");
        csv << "material,codec,config,width,height,total_bpp,gpu_enc_wall_ms,gpu_enc_compute_ms,"
               "alb_psnr,nrm_rgb_psnr,nrm_xy_psnr,nrm_ang_deg,ch5_psnr,ch6_psnr,ch7_psnr,avg8_psnr,"
               "mip1_psnr,mip2_psnr,mip3_psnr\n";

        JTC8MaterialEncoded pavingEncDefault, pavingEncLow;
        BenchMaterial* pavingPtr = &mats[1];

        // --------------------------------------------------------------------
        // PART 1 & 2: JTC-8ch Rate-Distortion Sweep + GPU Encoder Timing + HW BCn
        // --------------------------------------------------------------------
        std::vector<float> qList = {0.140f, 0.115f, 0.090f, 0.065f, 0.045f, 0.032f, 0.022f, 0.014f};

        for (auto& bm : mats) {
            std::cout << "\n--- Material: " << bm.name << " (" << bm.pbr.width << "x" << bm.pbr.height << ") ---\n";
            // Build ground-truth mip chain 0..3 for multi-mip scoring
            std::array<PBRTexture, 4> gtMips;
            gtMips[0] = bm.pbr;
            for (int L = 1; L < 4; ++L) gtMips[L] = downsample_pbr_box(gtMips[L - 1]);

            // Measure GPU JTC-8ch encoder speed on this material (warm + timed)
            GpuJtc8Encoder::MatSourceDesc sd{};
            sd.alb_path = bm.gpuAlbPath;
            sd.nrm_path = bm.gpuNrmPath;
            sd.orm_path = bm.gpuOrmPath;
            sd.baseF[0] = sd.baseF[1] = sd.baseF[2] = sd.baseF[3] = 1.0f;
            sd.roughF = 1.0f; sd.metalF = 1.0f;
            std::vector<uint8_t> tmpMask;
            int nw = 0, nh = 0;
            // Warmup GPU encoder once
            (void)gpuEnc.encode_material_gpu(sd, 4096, 1.0f, 0.045f, 0.14f, tmpMask, nw, nh);
            gpuEnc.total_gpu_enc_ms = 0.0;
            auto gt0 = std::chrono::steady_clock::now();
            const int N_REP = 5;
            for (int r = 0; r < N_REP; ++r) {
                (void)gpuEnc.encode_material_gpu(sd, 4096, 1.0f, 0.045f, 0.14f, tmpMask, nw, nh);
            }
            double gpuWallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count() / N_REP;
            double gpuCompMs = gpuEnc.total_gpu_enc_ms / N_REP;
            double mpx = double(bm.pbr.width) * bm.pbr.height / 1e6;
            std::printf("  [GPU JTC-8ch Encoder on %s] Wall: %.2f ms (%.1f Mpx/s) | Pure GPU compute: %.2f ms (%.1f Mpx/s)\n",
                        vk.props.deviceName, gpuWallMs, mpx / (gpuWallMs * 1e-3), gpuCompMs, mpx / (gpuCompMs * 1e-3));

            // HW BCn baselines: BC1+BC5+BC1 (21.33 bpp w/ mips) & BC7+BC5+BC7 proxy (32.0 bpp w/ mips)
            BCnEncoded bcn = compress_bcn_baselines(bm.pbr);
            EvalMetrics bcnLow = eval_pbr_vs_ref(bm.pbr, bcn.decoded_bc1_bc5_bc1, bm.refNrmRgb, bm.hasCh7);
            EvalMetrics bcnHi  = eval_pbr_vs_ref(bm.pbr, bcn.decoded_bc4_all, bm.refNrmRgb, bm.hasCh7);
            std::printf("  HW BC1+BC5+BC1   | %5.2f bpp | Alb %5.2f | NrmRGB %5.2f (XY %5.2f, %.2f deg) | Ch5 %5.2f | Ch6 %5.2f | Ch7 %5.2f | Avg %5.2f dB\n",
                        21.333, bcnLow.alb_psnr, bcnLow.nrm_rgb_psnr, bcnLow.nrm_xy_psnr, bcnLow.nrm_ang_deg,
                        bcnLow.ch5_psnr, bcnLow.ch6_psnr, bcnLow.ch7_psnr, bcnLow.avg8_psnr);
            csv << bm.name << ",HW-BCn,BC1+BC5+BC1," << bm.pbr.width << "," << bm.pbr.height << ","
                << std::fixed << std::setprecision(3) << 21.333 << ",0,0,"
                << bcnLow.alb_psnr << "," << bcnLow.nrm_rgb_psnr << "," << bcnLow.nrm_xy_psnr << "," << bcnLow.nrm_ang_deg << ","
                << bcnLow.ch5_psnr << "," << bcnLow.ch6_psnr << "," << bcnLow.ch7_psnr << "," << bcnLow.avg8_psnr
                << ",0,0,0\n";
            std::printf("  HW BC7+BC5+BC7*  | %5.2f bpp | Alb %5.2f | NrmRGB %5.2f (XY %5.2f, %.2f deg) | Ch5 %5.2f | Ch6 %5.2f | Ch7 %5.2f | Avg %5.2f dB\n",
                        32.000, bcnHi.alb_psnr, bcnHi.nrm_rgb_psnr, bcnHi.nrm_xy_psnr, bcnHi.nrm_ang_deg,
                        bcnHi.ch5_psnr, bcnHi.ch6_psnr, bcnHi.ch7_psnr, bcnHi.avg8_psnr);
            csv << bm.name << ",HW-BCn,BC7+BC5+BC7," << bm.pbr.width << "," << bm.pbr.height << ","
                << std::fixed << std::setprecision(3) << 32.000 << ",0,0,"
                << bcnHi.alb_psnr << "," << bcnHi.nrm_rgb_psnr << "," << bcnHi.nrm_xy_psnr << "," << bcnHi.nrm_ang_deg << ","
                << bcnHi.ch5_psnr << "," << bcnHi.ch6_psnr << "," << bcnHi.ch7_psnr << "," << bcnHi.avg8_psnr
                << ",0,0,0\n";

            // JTC-8ch sweep across q
            for (float q : qList) {
                JTC8MaterialEncoded enc = encode_material_jtc8(bm.pbr, bm.hasCh7, q, 0.14f);
                uint64_t totalBits = enc.payload_bits + enc.dir_bits + enc.base_bits + uint64_t(sizeof(JTC8MatMetaGPU)) * 8ull;
                double totalBpp = double(totalBits) / double(size_t(bm.pbr.width) * bm.pbr.height);

                auto recMips = decode_jtc8_all_mips(enc);
                EvalMetrics em = eval_pbr_vs_ref(bm.pbr, recMips[0], bm.refNrmRgb, bm.hasCh7);
                double m1 = avg8_psnr_simple(gtMips[1], recMips[1], bm.hasCh7);
                double m2 = avg8_psnr_simple(gtMips[2], recMips[2], bm.hasCh7);
                double m3 = avg8_psnr_simple(gtMips[3], recMips[3], bm.hasCh7);

                std::printf("  JTC-8ch q=%.3f | %5.2f bpp | Alb %5.2f | NrmRGB %5.2f (XY %5.2f, %.2f deg) | Ch5 %5.2f | Ch6 %5.2f | Ch7 %5.2f | Avg %5.2f dB | M1-3: %.1f/%.1f/%.1f\n",
                            q, totalBpp, em.alb_psnr, em.nrm_rgb_psnr, em.nrm_xy_psnr, em.nrm_ang_deg,
                            em.ch5_psnr, em.ch6_psnr, em.ch7_psnr, em.avg8_psnr, m1, m2, m3);

                char cfg[32];
                std::snprintf(cfg, sizeof(cfg), "q=%.3f", q);
                csv << bm.name << ",JTC-8ch," << cfg << "," << bm.pbr.width << "," << bm.pbr.height << ","
                    << totalBpp << "," << gpuWallMs << "," << gpuCompMs << ","
                    << em.alb_psnr << "," << em.nrm_rgb_psnr << "," << em.nrm_xy_psnr << "," << em.nrm_ang_deg << ","
                    << em.ch5_psnr << "," << em.ch6_psnr << "," << em.ch7_psnr << "," << em.avg8_psnr << ","
                    << m1 << "," << m2 << "," << m3 << "\n";

                if (bm.name == "PavingStones141_1K" && (std::abs(q - 0.045f) < 1e-4f || std::abs(q - 0.090f) < 1e-4f)) {
                    if (std::abs(q - 0.045f) < 1e-4f) pavingEncDefault = enc;
                    else pavingEncLow = enc;
                    std::string tag = (std::abs(q - 0.045f) < 1e-4f) ? "q045" : "q090";
                    size_t n = size_t(bm.pbr.width) * bm.pbr.height;
                    std::vector<uint8_t> cRgb(n * 3), nRgb(n * 3), rRgb(n * 3);
                    for (size_t i = 0; i < n; ++i) {
                        cRgb[i * 3 + 0] = f01_to_u8(recMips[0].ch[0][i]);
                        cRgb[i * 3 + 1] = f01_to_u8(recMips[0].ch[1][i]);
                        cRgb[i * 3 + 2] = f01_to_u8(recMips[0].ch[2][i]);
                        float nx = clampf(recMips[0].ch[3][i], -1.0f, 1.0f);
                        float ny = clampf(recMips[0].ch[4][i], -1.0f, 1.0f);
                        float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
                        nRgb[i * 3 + 0] = nrm_to_u8(nx);
                        nRgb[i * 3 + 1] = nrm_to_u8(ny);
                        nRgb[i * 3 + 2] = nrm_to_u8(nz);
                        uint8_t rv = f01_to_u8(recMips[0].ch[5][i]);
                        rRgb[i * 3 + 0] = rRgb[i * 3 + 1] = rRgb[i * 3 + 2] = rv;
                    }
                    save_ppm_rgb("results/paving_jtc8_" + tag + "_color.ppm", bm.pbr.width, bm.pbr.height, cRgb);
                    save_ppm_rgb("results/paving_jtc8_" + tag + "_normal.ppm", bm.pbr.width, bm.pbr.height, nRgb);
                    save_ppm_rgb("results/paving_jtc8_" + tag + "_rough.ppm", bm.pbr.width, bm.pbr.height, rRgb);
                }
            }
        }
        csv.close();

        // --------------------------------------------------------------------
        // PART 3: Real GTX 1650 1920x1080 Anisotropic Perspective Shader Benchmark
        //         Uncompressed GT vs. NNTC (c0=2, c0=4; gradScale vs. lodBias) vs. JTC-8ch
        // --------------------------------------------------------------------
        std::cout << "\n============================================================================\n";
        std::cout << "  GPU Runtime Decode & Anisotropic Filtering Benchmark (1920x1080, 8x Aniso)\n";
        std::cout << "  Material: PavingStones141 (1024x1024) | GPU: " << vk.props.deviceName << "\n";
        std::cout << "============================================================================\n";

        const int SW = 1920, SH = 1080;
        auto imgOut = vk.create_image(SW, SH, VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
        {
            VkCommandBuffer cmd = vk.begin_cmd();
            VkContext::img_barrier(cmd, imgOut.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk.end_submit_wait(cmd);
        }

        VkSampler sampAniso8 = create_aniso_sampler(vk, 8.0f, 0.0f, false);
        VkSampler sampAniso8Bias2 = create_aniso_sampler(vk, 8.0f, 2.0f, false);
        double tsPeriodMs = double(vk.props.limits.timestampPeriod) * 1e-6;

        // Helper to build full RGBA mip chain on CPU (box filter) for Uncomp & JTC-8ch latents
        auto build_rgba_chain = [](int w, int h, const std::vector<uint8_t>& base) {
            std::vector<std::vector<uint8_t>> mips;
            mips.push_back(base);
            int cw = w, ch = h;
            while (cw > 1 || ch > 1) {
                int nw = std::max(1, cw >> 1), nh = std::max(1, ch >> 1);
                const auto& prev = mips.back();
                std::vector<uint8_t> nxt(size_t(nw) * nh * 4);
                for (int y = 0; y < nh; ++y) {
                    for (int x = 0; x < nw; ++x) {
                        int x0 = x * 2, x1 = std::min(cw - 1, x * 2 + 1);
                        int y0 = y * 2, y1 = std::min(ch - 1, y * 2 + 1);
                        for (int c = 0; c < 4; ++c) {
                            int s = prev[(size_t(y0) * cw + x0) * 4 + c]
                                  + prev[(size_t(y0) * cw + x1) * 4 + c]
                                  + prev[(size_t(y1) * cw + x0) * 4 + c]
                                  + prev[(size_t(y1) * cw + x1) * 4 + c];
                            nxt[(size_t(y) * nw + x) * 4 + c] = uint8_t((s + 2) >> 2);
                        }
                    }
                }
                mips.push_back(std::move(nxt));
                cw = nw; ch = nh;
            }
            return mips;
        };

        // 3A. Uncompressed Full-Res Ground Truth
        const int PW = pavingPtr->pbr.width, PH = pavingPtr->pbr.height;
        std::vector<uint8_t> uAlb(size_t(PW) * PH * 4), uNrm(size_t(PW) * PH * 4), uRad(size_t(PW) * PH * 4);
        for (size_t i = 0; i < size_t(PW) * PH; ++i) {
            uAlb[i * 4 + 0] = f01_to_u8(pavingPtr->pbr.ch[0][i]);
            uAlb[i * 4 + 1] = f01_to_u8(pavingPtr->pbr.ch[1][i]);
            uAlb[i * 4 + 2] = f01_to_u8(pavingPtr->pbr.ch[2][i]);
            uAlb[i * 4 + 3] = 255;
            uNrm[i * 4 + 0] = pavingPtr->refNrmRgb[i * 3 + 0];
            uNrm[i * 4 + 1] = pavingPtr->refNrmRgb[i * 3 + 1];
            uNrm[i * 4 + 2] = pavingPtr->refNrmRgb[i * 3 + 2];
            uNrm[i * 4 + 3] = 255;
            uRad[i * 4 + 0] = f01_to_u8(pavingPtr->pbr.ch[5][i]);
            uRad[i * 4 + 1] = f01_to_u8(pavingPtr->pbr.ch[6][i]);
            uRad[i * 4 + 2] = f01_to_u8(pavingPtr->pbr.ch[7][i]);
            uRad[i * 4 + 3] = 255;
        }
        auto imUAlb = upload_rgba_mips_to_vk(vk, PW, PH, build_rgba_chain(PW, PH, uAlb));
        auto imUNrm = upload_rgba_mips_to_vk(vk, PW, PH, build_rgba_chain(PW, PH, uNrm));
        auto imURad = upload_rgba_mips_to_vk(vk, PW, PH, build_rgba_chain(PW, PH, uRad));

        auto pipeUncomp = vk.create_compute_pipeline(build_shader_plane_uncomp().c_str(), {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16);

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
            std::vector<double> ms;
            ms.reserve(80);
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

        VkDescriptorSet dsUncomp = vk.alloc_ds(pipeUncomp.dsl);
        {
            VkDescriptorImageInfo i0{sampAniso8, imUAlb.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i1{sampAniso8, imUNrm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i2{sampAniso8, imURad.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i3{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsUncomp, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsUncomp, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsUncomp, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i2, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsUncomp, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i3, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 4, w, 0, nullptr);
        }
        std::vector<uint8_t> gtPlane;
        double uncompMs = run_timed(pipeUncomp, dsUncomp, gtPlane);
        save_ppm_rgba("results/plane_uncomp_gt.ppm", SW, SH, gtPlane);

        std::ofstream rtCsv("results/nntc_vs_jtc_runtime.csv");
        rtCsv << "mode,shader_ms,gpx_per_sec,aniso_psnr_db\n";
        double gpx = double(SW) * SH / 1e9;
        std::printf("  %-44s | %6.3f ms (%5.2f Gpx/s) | Aniso PBR PSNR: GT (ref)\n",
                    "HW Uncompressed (3x RGBA8, 8x Aniso)", uncompMs, gpx / (uncompMs * 1e-3));
        rtCsv << "HW-Uncompressed," << uncompMs << "," << (gpx / (uncompMs * 1e-3)) << ",99.99\n";

        // 3B. JTC-8ch Steady-State LRU Hit Shader (2x RGBA8 latent + 8x8 linear inverse PCA)
        auto pipeJtc = vk.create_compute_pipeline(build_shader_plane_jtc8().c_str(), {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16);

        auto bench_jtc_plane = [&](const JTC8MaterialEncoded& jenc, const std::string& label, const std::string& ppmPath) {
            auto latMips = decode_jtc8_latents(jenc);
            std::vector<std::vector<uint8_t>> l0Mips, l1Mips;
            for (int L = 0; L < 4; ++L) {
                size_t n = size_t(latMips[L].width) * latMips[L].height;
                std::vector<uint8_t> b0(n * 4), b1(n * 4);
                for (int c = 0; c < 8; ++c) {
                    float mn = jenc.lat_min[c], invS = 1.0f / (jenc.lat_max[c] - mn);
                    for (size_t i = 0; i < n; ++i) {
                        uint8_t q = f01_to_u8(clampf((latMips[L].ch[c][i] - mn) * invS, 0.0f, 1.0f));
                        if (c < 4) b0[i * 4 + c] = q; else b1[i * 4 + (c - 4)] = q;
                    }
                }
                l0Mips.push_back(std::move(b0));
                l1Mips.push_back(std::move(b1));
            }
            auto tail0 = build_rgba_chain(latMips[3].width, latMips[3].height, l0Mips[3]);
            auto tail1 = build_rgba_chain(latMips[3].width, latMips[3].height, l1Mips[3]);
            for (size_t t = 1; t < tail0.size(); ++t) { l0Mips.push_back(tail0[t]); l1Mips.push_back(tail1[t]); }

            auto imJL0 = upload_rgba_mips_to_vk(vk, PW, PH, l0Mips);
            auto imJL1 = upload_rgba_mips_to_vk(vk, PW, PH, l1Mips);

            struct alignas(16) JtcPlaneU {
                float meanLo[4], meanHi[4];
                float invWeightLo[4], invWeightHi[4];
                float invLo[8][4], invHi[8][4];
                float latMinLo[4], latMaxLo[4], latMinHi[4], latMaxHi[4];
            } ju{};
            for (int c = 0; c < 4; ++c) {
                ju.meanLo[c] = jenc.klt.mean[c]; ju.meanHi[c] = jenc.klt.mean[c + 4];
                ju.invWeightLo[c] = 1.0f / jenc.klt.weights[c]; ju.invWeightHi[c] = 1.0f / jenc.klt.weights[c + 4];
                ju.latMinLo[c] = jenc.lat_min[c]; ju.latMaxLo[c] = jenc.lat_max[c];
                ju.latMinHi[c] = jenc.lat_min[c + 4]; ju.latMaxHi[c] = jenc.lat_max[c + 4];
            }
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < 4; ++c) {
                    ju.invLo[r][c] = jenc.klt.inv[r][c];
                    ju.invHi[r][c] = jenc.klt.inv[r][c + 4];
                }
            auto bufJU = vk.create_buffer(sizeof(ju), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_buffer(bufJU, &ju, sizeof(ju));

            VkDescriptorSet dsJtc = vk.alloc_ds(pipeJtc.dsl);
            VkDescriptorBufferInfo bU{bufJU.buf, 0, sizeof(ju)};
            VkDescriptorImageInfo i0{sampAniso8, imJL0.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i1{sampAniso8, imJL1.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iO{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsJtc, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsJtc, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsJtc, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsJtc, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iO, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 4, w, 0, nullptr);

            std::vector<uint8_t> jtcPlane;
            double jtcMs = run_timed(pipeJtc, dsJtc, jtcPlane);
            double jtcPsnr = psnr_u8(gtPlane, jtcPlane);
            save_ppm_rgba(ppmPath, SW, SH, jtcPlane);
            std::printf("  %-44s | %6.3f ms (%5.2f Gpx/s) | Aniso PBR PSNR: %5.2f dB\n",
                        label.c_str(), jtcMs, gpx / (jtcMs * 1e-3), jtcPsnr);
            rtCsv << label << "," << jtcMs << "," << (gpx / (jtcMs * 1e-3)) << "," << jtcPsnr << "\n";
        };
        bench_jtc_plane(pavingEncLow,     "JTC-8ch q=0.090 (8.7 bpp, LRU Hit)",  "results/plane_jtc8_q090.ppm");
        bench_jtc_plane(pavingEncDefault, "JTC-8ch q=0.045 (14.2 bpp, LRU Hit)", "results/plane_jtc8_q045.ppm");

        // 3C. NNTC Assets: both official generic shader AND hand-specialized zero-spill vec4 shader!
        std::vector<VkDescriptorSetLayoutBinding> nntcBindings = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        auto pipeNntc = vk.create_compute_pipeline(build_shader_plane_nntc().c_str(), nntcBindings, 16);
        auto pipeNntcFastC2_3 = vk.create_compute_pipeline(build_shader_plane_nntc_fast(2, 1).c_str(), nntcBindings, 16);
        auto pipeNntcFastC2_5 = vk.create_compute_pipeline(build_shader_plane_nntc_fast(2, 0).c_str(), nntcBindings, 16);
        auto pipeNntcFastC4_5 = vk.create_compute_pipeline(build_shader_plane_nntc_fast(4, 0).c_str(), nntcBindings, 16);

        struct NntcCase { std::string label, json, savePpm; int isPacked3; int useGradScale; const VkContext::Pipe* pipe; };
        std::vector<NntcCase> nntcCases = {
            {"NNTC c0=1 c1=4 (8.0 bpp, ref shader)",        "/tmp/nntc_bench_out/paving_c1c4.json",                 "results/plane_nntc_c1c4_grad.ppm",   0, 1, &pipeNntc},
            {"NNTC c0=2 c1=4 (13.3 bpp, ref shader)",       "/tmp/nntc_bench_out/paving_c2c4.json",                 "results/plane_nntc_c2c4_grad.ppm",   0, 1, &pipeNntc},
            {"NNTC c0=2 c1=4 (13.3 bpp, fast vec4, bias+2)","/tmp/nntc_bench_out/paving_c2c4.json",                 "results/plane_nntc_c2c4_bias.ppm",   0, 0, &pipeNntcFastC2_5},
            {"NNTC c0=2 c1=4 (3-tex, fast vec4, bias+2)",   "/tmp/nntc_bench_out/paving_packed_c2c4.json",          "results/plane_nntc_c2c4_packed.ppm", 1, 0, &pipeNntcFastC2_3},
            {"NNTC c0=3 c1=4 (18.7 bpp, ref shader)",       "/tmp/nntc_bench_out/paving_c3c4.json",                 "results/plane_nntc_c3c4_grad.ppm",   0, 1, &pipeNntc},
            {"NNTC c0=4 c1=4 (24.0 bpp, ref shader)",       "/tmp/nntc/examples/pavingstones141_1k_c0_4_nntc.json", "results/plane_nntc_c4c4_grad.ppm",   0, 1, &pipeNntc},
            {"NNTC c0=4 c1=4 (24.0 bpp, fast vec4, bias+2)","/tmp/nntc/examples/pavingstones141_1k_c0_4_nntc.json", "results/plane_nntc_c4c4_bias.ppm",   0, 0, &pipeNntcFastC4_5},
        };

        for (auto& nc : nntcCases) {
            NntcUniformGPU nu{};
            DdsImage d0, d0b, d1;
            bool has0b = false;
            if (!load_nntc_asset(nc.json, nu, d0, d0b, d1, has0b)) {
                std::printf("  [SKIP] %s (file not ready: %s)\n", nc.label.c_str(), nc.json.c_str());
                continue;
            }
            nu.sel[2] = nc.isPacked3;
            nu.sel[3] = nc.useGradScale;
            auto im0 = upload_dds_to_vk(vk, d0);
            auto im0b = has0b ? upload_dds_to_vk(vk, d0b) : im0;
            auto im1 = upload_dds_to_vk(vk, d1);
            auto bufNU = vk.create_buffer(sizeof(nu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_buffer(bufNU, &nu, sizeof(nu));

            VkDescriptorSet dsN = vk.alloc_ds(nc.pipe->dsl);
            VkDescriptorBufferInfo bU{bufNU.buf, 0, sizeof(nu)};
            VkDescriptorImageInfo i0{sampAniso8, im0.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i0b{sampAniso8, im0b.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo i1{nc.useGradScale ? sampAniso8 : sampAniso8Bias2, im1.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iO{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[5] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsN, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsN, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsN, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0b, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsN, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsN, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iO, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk.device, 5, w, 0, nullptr);

            std::vector<uint8_t> nntcPlane;
            double nMs = run_timed(*nc.pipe, dsN, nntcPlane);
            double nPsnr = psnr_u8(gtPlane, nntcPlane);
            save_ppm_rgba(nc.savePpm, SW, SH, nntcPlane);
            std::printf("  %-44s | %6.3f ms (%5.2f Gpx/s) | Aniso PBR PSNR: %5.2f dB\n",
                        nc.label.c_str(), nMs, gpx / (nMs * 1e-3), nPsnr);
            rtCsv << nc.label << "," << nMs << "," << (gpx / (nMs * 1e-3)) << "," << nPsnr << "\n";
        }
        rtCsv.close();

        // Scope cleanup: vk destroys device before vkDestroyInstance
        std::cout << "\nSaved results/nntc_vs_jtc_jtc_rd.csv and results/nntc_vs_jtc_runtime.csv!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
