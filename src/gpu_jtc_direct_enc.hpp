#pragma once

// ---------------------------------------------------------------------------
// Vulkan Compute GPU Encoder for JTC-Direct-BC7
//   - Pass 1: Parallel 8-ch Mean & Covariance stats (16x16 workgroup reduction)
//   - Pass 2: Weighted Full-Rank 8x8 KLT Projection + Strided Percentile Sampling
//   - Pass 3: Full GPU Mip Chain Box-Downsampling (1x + 1/div x planes shared!)
//   - Pass 4: Hardware-Exact Weighted BC7 Compute Encoder (Modes 4, 5, 6, 7)
//             with lossless Mode-6 early-out, direct error scoring, 64-partition
//             variance screening for Mode 7, and direct Buffer->BC7 Image copy!
//   - Pass 5: Hardware-BC7 9x9 Ridge Regression Refit directly through GPU TMU!
// ---------------------------------------------------------------------------

#include "jtc_direct.hpp"
#include "vk_bench.hpp"

#include <shaderc/shaderc.hpp>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace jtc {

// ---------------------------------------------------------------------------
// Pass 1: 8-channel Mean & Upper-Triangular Outer-Product Stats (44 floats/WG)
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_STATS = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16) readonly uniform image2D imgY0;
layout(set = 0, binding = 1, rgba16) readonly uniform image2D imgY1;
layout(std430, set = 0, binding = 2) writeonly buffer StatsOut { float outStats[]; };

layout(push_constant) uniform PC { int W, H; } pc;

shared vec4 s_red[256];

void reduce4(uint tid, vec4 v, uint baseSlot, uint idx4) {
    s_red[tid] = v;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        barrier();
    }
    if (tid == 0u) {
        vec4 r = s_red[0];
        uint o = baseSlot + idx4 * 4u;
        outStats[o + 0u] = r.x;
        outStats[o + 1u] = r.y;
        outStats[o + 2u] = r.z;
        outStats[o + 3u] = r.w;
    }
    barrier();
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    uint tid = gl_LocalInvocationIndex;
    float y[8];
    if (px.x < pc.W && px.y < pc.H) {
        vec4 a = imageLoad(imgY0, px);
        vec4 b = imageLoad(imgY1, px);
        y[0] = a.x; y[1] = a.y; y[2] = a.z; y[3] = a.w;
        y[4] = b.x; y[5] = b.y; y[6] = b.z; y[7] = b.w;
    } else {
        for (int i = 0; i < 8; ++i) y[i] = 0.0;
    }

    uint wgId = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint base = wgId * 44u;

    // 8 mean sums (slots 0..7)
    reduce4(tid, vec4(y[0], y[1], y[2], y[3]), base, 0u);
    reduce4(tid, vec4(y[4], y[5], y[6], y[7]), base, 1u);

    // 36 upper-triangle outer products y[r]*y[c] packed into 9 vec4s (slots 8..43)
    float u[36];
    int k = 0;
    for (int r = 0; r < 8; ++r)
        for (int c = r; c < 8; ++c)
            u[k++] = y[r] * y[c];

    for (uint g = 0u; g < 9u; ++g) {
        uint j = g * 4u;
        reduce4(tid, vec4(u[j], u[j + 1u], u[j + 2u], u[j + 3u]), base, 2u + g);
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 2: Full-Rank 8x8 KLT Projection + Strided Sample Export for [lo, hi]
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_PROJECT = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16) readonly uniform image2D imgY0;
layout(set = 0, binding = 1, rgba16) readonly uniform image2D imgY1;
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D imgLat0;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D imgLat1;
layout(std140, set = 0, binding = 4) uniform ProjU {
    vec4 mean0;
    vec4 mean1;
    vec4 F0[8]; // F[k][0..3]
    vec4 F1[8]; // F[k][4..7]
};
layout(std430, set = 0, binding = 5) writeonly buffer QuantSamples {
    vec4 qSamples[]; // 2 vec4s per sampled pixel: [2*i] = z0..3, [2*i+1] = z4..7
};

layout(push_constant) uniform PC { int W, H, stride, sampW; } pc;

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;

    vec4 c0 = imageLoad(imgY0, px) - mean0;
    vec4 c1 = imageLoad(imgY1, px) - mean1;

    vec4 z0 = vec4(
        dot(F0[0], c0) + dot(F1[0], c1),
        dot(F0[1], c0) + dot(F1[1], c1),
        dot(F0[2], c0) + dot(F1[2], c1),
        dot(F0[3], c0) + dot(F1[3], c1)
    );
    vec4 z1 = vec4(
        dot(F0[4], c0) + dot(F1[4], c1),
        dot(F0[5], c0) + dot(F1[5], c1),
        dot(F0[6], c0) + dot(F1[6], c1),
        dot(F0[7], c0) + dot(F1[7], c1)
    );

    imageStore(imgLat0, px, z0);
    imageStore(imgLat1, px, z1);

    if ((px.x % pc.stride) == 0 && (px.y % pc.stride) == 0) {
        int sx = px.x / pc.stride;
        int sy = px.y / pc.stride;
        uint si = uint(sy * pc.sampW + sx);
        qSamples[si * 2u + 0u] = z0;
        qSamples[si * 2u + 1u] = z1;
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 3: Exact 2x2 Box Downsample for Both 4-ch Latent Planes
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_DOWNSAMPLE = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D srcLat0;
layout(set = 0, binding = 1, rgba16f) readonly uniform image2D srcLat1;
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D dstLat0;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D dstLat1;

layout(push_constant) uniform PC { int srcW, srcH, dstW, dstH; } pc;

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.dstW || px.y >= pc.dstH) return;

    ivec2 p00 = min(px * 2, ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p10 = min(px * 2 + ivec2(1, 0), ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p01 = min(px * 2 + ivec2(0, 1), ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p11 = min(px * 2 + ivec2(1, 1), ivec2(pc.srcW - 1, pc.srcH - 1));

    vec4 a0 = 0.25 * (imageLoad(srcLat0, p00) + imageLoad(srcLat0, p10) + imageLoad(srcLat0, p01) + imageLoad(srcLat0, p11));
    vec4 a1 = 0.25 * (imageLoad(srcLat1, p00) + imageLoad(srcLat1, p10) + imageLoad(srcLat1, p01) + imageLoad(srcLat1, p11));
    imageStore(dstLat0, px, a0);
    imageStore(dstLat1, px, a1);
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 4: Hardware-Exact Weighted BC7 Modes 4, 5, 6, 7 Compute Encoder
//   - 1 thread = 1 4x4 block -> 128-bit uvec4 written straight to SSBO!
//   - Exact integer BC7 interpolation scoring (zero decode overhead!)
//   - Matches src/bc7_fast.hpp Modes 6, 5(x4 rot), 4(x4 rot x2 idxMode), 7(top-4/64)!
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_BC7 = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D srcLat;
layout(std430, set = 0, binding = 1) writeonly buffer Bc7Out { uvec4 outBlocks[]; };

layout(push_constant) uniform PC {
    int W, H;
    uint outBlockOffset;
    uint pad0;
    vec4 lo;
    vec4 invSpan;
    vec4 wch;
} pc;

const int BC7_W2[4]  = int[4](0, 21, 43, 64);
const int BC7_W3[8]  = int[8](0, 9, 18, 27, 37, 46, 55, 64);
const int BC7_W4[16] = int[16](0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64);

const uint BC7_PART2[64] = uint[64](
    0xCCCCu, 0x8888u, 0xEEEEu, 0xECC8u, 0xC880u, 0xFEECu, 0xFEC8u, 0xEC80u,
    0xC800u, 0xFFECu, 0xFE80u, 0xE800u, 0xFFE8u, 0xFF00u, 0xFFF0u, 0xF000u,
    0xF710u, 0x008Eu, 0x7100u, 0x08CEu, 0x008Cu, 0x7310u, 0x3100u, 0x8CCEu,
    0x088Cu, 0x3110u, 0x6666u, 0x366Cu, 0x17E8u, 0x0FF0u, 0x718Eu, 0x399Cu,
    0xAAAAu, 0xF0F0u, 0x5A5Au, 0x33CCu, 0x3C3Cu, 0x55AAu, 0x9696u, 0xA55Au,
    0x73CEu, 0x13C8u, 0x324Cu, 0x3BDCu, 0x6996u, 0xC33Cu, 0x9966u, 0x0660u,
    0x0272u, 0x04E4u, 0x4E40u, 0x2720u, 0xC936u, 0x936Cu, 0x39C6u, 0x639Cu,
    0x9336u, 0x9CC6u, 0x817Eu, 0xE718u, 0xCCF0u, 0x0FCCu, 0x7744u, 0xEE22u
);

const int BC7_ANCHOR2[64] = int[64](
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15,  2,  8,  2,  2,  8,  8, 15,  2,  8,  2,  2,  8,  8,  2,  2,
    15, 15,  6,  8,  2,  8, 15, 15,  2,  8,  2,  2,  2, 15, 15,  6,
     6,  2,  6,  8, 15, 15,  2,  2, 15, 15, 15, 15, 15,  2,  2, 15
);

struct BW128 { uvec4 d; uint pos; };

void bwPut(inout BW128 bw, uint val, uint nbits) {
    uint v = val & ((1u << nbits) - 1u);
    uint w = bw.pos >> 5u;
    uint b = bw.pos & 31u;
    bw.d[w] |= (v << b);
    if (b + nbits > 32u) {
        bw.d[w + 1u] |= (v >> (32u - b));
    }
    bw.pos += nbits;
}

ivec4 bc7Interp4(ivec4 e0, ivec4 e1, int w) { return ((64 - w) * e0 + w * e1 + 32) >> 6; }
ivec3 bc7Interp3(ivec3 e0, ivec3 e1, int w) { return ((64 - w) * e0 + w * e1 + 32) >> 6; }
int   bc7Interp1(int   e0, int   e1, int w) { return ((64 - w) * e0 + w * e1 + 32) >> 6; }

int roundClamp(float v, int hi) { return clamp(int(floor(v + 0.5)), 0, hi); }
ivec3 roundClamp3(vec3 v, int hi) { return clamp(ivec3(floor(v + 0.5)), ivec3(0), ivec3(hi)); }
ivec4 roundClamp4(vec4 v, int hi) { return clamp(ivec4(floor(v + 0.5)), ivec4(0), ivec4(hi)); }

vec4 rotatePx(vec4 p, int rot) {
    if (rot == 1) return vec4(p.w, p.y, p.z, p.x);
    if (rot == 2) return vec4(p.x, p.w, p.z, p.y);
    if (rot == 3) return vec4(p.x, p.y, p.w, p.z);
    return p;
}

// Fit 4D weighted PCA line + 2-step LS refinement over 16 pixels (for Mode 6)
void fitLine4D(vec4 pts[16], vec4 wch, out vec4 e0, out vec4 e1) {
    vec4 sqrtW = sqrt(max(wch, vec4(0.0)));
    vec4 invS = vec4(
        wch.x > 1e-8 ? 1.0 / sqrtW.x : 0.0,
        wch.y > 1e-8 ? 1.0 / sqrtW.y : 0.0,
        wch.z > 1e-8 ? 1.0 / sqrtW.z : 0.0,
        wch.w > 1e-8 ? 1.0 / sqrtW.w : 0.0
    );
    vec4 mean = vec4(0.0);
    for (int i = 0; i < 16; ++i) mean += pts[i];
    mean *= (1.0 / 16.0);

    mat4 cov = mat4(0.0);
    for (int i = 0; i < 16; ++i) {
        vec4 d = (pts[i] - mean) * sqrtW;
        cov[0] += d * d.x;
        cov[1] += d * d.y;
        cov[2] += d * d.z;
        cov[3] += d * d.w;
    }
    int bc = 0;
    float bv = cov[0][0];
    if (cov[1][1] > bv) { bv = cov[1][1]; bc = 1; }
    if (cov[2][2] > bv) { bv = cov[2][2]; bc = 2; }
    if (cov[3][3] > bv) { bc = 3; }
    vec4 axis = vec4(0.0); axis[bc] = 1.0;
    for (int it = 0; it < 6; ++it) {
        vec4 nxt = cov * axis;
        float len = length(nxt);
        if (len < 1e-6) break;
        axis = nxt / len;
    }
    float tMin = 1e30, tMax = -1e30;
    for (int i = 0; i < 16; ++i) {
        float t = dot((pts[i] - mean) * sqrtW, axis);
        tMin = min(tMin, t); tMax = max(tMax, t);
    }
    e0 = clamp(mean + tMin * axis * invS, 0.0, 255.0);
    e1 = clamp(mean + tMax * axis * invS, 0.0, 255.0);

    for (int it = 0; it < 2; ++it) {
        vec4 dir = e1 - e0;
        float den = dot(dir * dir, wch);
        float invD = (den > 1e-6) ? (64.0 / den) : 0.0;
        float a00 = 0.0, a01 = 0.0, a11 = 0.0;
        vec4 b0 = vec4(0.0), b1 = vec4(0.0);
        for (int i = 0; i < 16; ++i) {
            int bk = 0;
            if (invD > 0.0) {
                float pr = clamp(dot((pts[i] - e0) * dir, wch) * invD, 0.0, 64.0);
                float bd = 1e30;
                for (int k = 0; k < 16; ++k) {
                    float d = abs(pr - float(BC7_W4[k]));
                    if (d < bd) { bd = d; bk = k; }
                }
            }
            float w1 = float(BC7_W4[bk]) * (1.0 / 64.0);
            float w0 = 1.0 - w1;
            a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
            b0 += w0 * pts[i]; b1 += w1 * pts[i];
        }
        float det = a00 * a11 - a01 * a01;
        if (det > 1e-5) {
            float invDet = 1.0 / det;
            e0 = clamp((a11 * b0 - a01 * b1) * invDet, 0.0, 255.0);
            e1 = clamp((a00 * b1 - a01 * b0) * invDet, 0.0, 255.0);
        }
    }
}

// Fit 3D weighted PCA line + 2-step LS refinement (for Modes 4 & 5 RGB)
void fitLine3D(vec3 pts[16], vec3 wch, int nLev, out vec3 e0, out vec3 e1) {
    vec3 sqrtW = sqrt(max(wch, vec3(0.0)));
    vec3 invS = vec3(
        wch.x > 1e-8 ? 1.0 / sqrtW.x : 0.0,
        wch.y > 1e-8 ? 1.0 / sqrtW.y : 0.0,
        wch.z > 1e-8 ? 1.0 / sqrtW.z : 0.0
    );
    vec3 mean = vec3(0.0);
    for (int i = 0; i < 16; ++i) mean += pts[i];
    mean *= (1.0 / 16.0);

    mat3 cov = mat3(0.0);
    for (int i = 0; i < 16; ++i) {
        vec3 d = (pts[i] - mean) * sqrtW;
        cov[0] += d * d.x;
        cov[1] += d * d.y;
        cov[2] += d * d.z;
    }
    int bc = 0;
    float bv = cov[0][0];
    if (cov[1][1] > bv) { bv = cov[1][1]; bc = 1; }
    if (cov[2][2] > bv) { bc = 2; }
    vec3 axis = vec3(0.0); axis[bc] = 1.0;
    for (int it = 0; it < 6; ++it) {
        vec3 nxt = cov * axis;
        float len = length(nxt);
        if (len < 1e-6) break;
        axis = nxt / len;
    }
    float tMin = 1e30, tMax = -1e30;
    for (int i = 0; i < 16; ++i) {
        float t = dot((pts[i] - mean) * sqrtW, axis);
        tMin = min(tMin, t); tMax = max(tMax, t);
    }
    e0 = clamp(mean + tMin * axis * invS, 0.0, 255.0);
    e1 = clamp(mean + tMax * axis * invS, 0.0, 255.0);

    for (int it = 0; it < 2; ++it) {
        vec3 dir = e1 - e0;
        float den = dot(dir * dir, wch);
        float invD = (den > 1e-6) ? (64.0 / den) : 0.0;
        float a00 = 0.0, a01 = 0.0, a11 = 0.0;
        vec3 b0 = vec3(0.0), b1 = vec3(0.0);
        for (int i = 0; i < 16; ++i) {
            int bk = 0;
            if (invD > 0.0) {
                float pr = clamp(dot((pts[i] - e0) * dir, wch) * invD, 0.0, 64.0);
                float bd = 1e30;
                for (int k = 0; k < nLev; ++k) {
                    int wk = (nLev == 4) ? BC7_W2[k] : BC7_W3[k];
                    float d = abs(pr - float(wk));
                    if (d < bd) { bd = d; bk = k; }
                }
            }
            int wbk = (nLev == 4) ? BC7_W2[bk] : BC7_W3[bk];
            float w1 = float(wbk) * (1.0 / 64.0);
            float w0 = 1.0 - w1;
            a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
            b0 += w0 * pts[i]; b1 += w1 * pts[i];
        }
        float det = a00 * a11 - a01 * a01;
        if (det > 1e-5) {
            float invDet = 1.0 / det;
            e0 = clamp((a11 * b0 - a01 * b1) * invDet, 0.0, 255.0);
            e1 = clamp((a00 * b1 - a01 * b0) * invDet, 0.0, 255.0);
        }
    }
}

// Fit 1D alpha endpoints + 2-step LS refinement (for Modes 4 & 5 Alpha)
void fitLine1D(float pts[16], int nLev, out float e0, out float e1) {
    e0 = pts[0]; e1 = pts[0];
    for (int i = 1; i < 16; ++i) { e0 = min(e0, pts[i]); e1 = max(e1, pts[i]); }
    for (int it = 0; it < 2; ++it) {
        float dir = e1 - e0;
        float invD = (dir > 1e-4) ? (64.0 / dir) : 0.0;
        float a00 = 0.0, a01 = 0.0, a11 = 0.0, b0 = 0.0, b1 = 0.0;
        for (int i = 0; i < 16; ++i) {
            int bk = 0;
            if (invD > 0.0) {
                float pr = clamp((pts[i] - e0) * invD, 0.0, 64.0);
                float bd = 1e30;
                for (int k = 0; k < nLev; ++k) {
                    int wk = (nLev == 4) ? BC7_W2[k] : BC7_W3[k];
                    float d = abs(pr - float(wk));
                    if (d < bd) { bd = d; bk = k; }
                }
            }
            int wbk = (nLev == 4) ? BC7_W2[bk] : BC7_W3[bk];
            float w1 = float(wbk) * (1.0 / 64.0);
            float w0 = 1.0 - w1;
            a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
            b0 += w0 * pts[i]; b1 += w1 * pts[i];
        }
        float det = a00 * a11 - a01 * a01;
        if (det > 1e-5) {
            float invDet = 1.0 / det;
            e0 = clamp((a11 * b0 - a01 * b1) * invDet, 0.0, 255.0);
            e1 = clamp((a00 * b1 - a01 * b0) * invDet, 0.0, 255.0);
        }
    }
}

void main() {
    int bxCount = (pc.W + 3) >> 2;
    int byCount = (pc.H + 3) >> 2;
    ivec2 bid = ivec2(gl_GlobalInvocationID.xy);
    if (bid.x >= bxCount || bid.y >= byCount) return;

    uint outIdx = pc.outBlockOffset + uint(bid.y * bxCount + bid.x);

    vec4 pts[16];
    for (int ly = 0; ly < 4; ++ly) {
        int py = min(pc.H - 1, bid.y * 4 + ly);
        for (int lx = 0; lx < 4; ++lx) {
            int px = min(pc.W - 1, bid.x * 4 + lx);
            vec4 z = imageLoad(srcLat, ivec2(px, py));
            pts[ly * 4 + lx] = clamp((z - pc.lo) * pc.invSpan, 0.0, 1.0) * 255.0;
        }
    }

    vec4 wch = pc.wch;
    float bestErr = 1e30;
    uvec4 bestBlk = uvec4(0u);

    // =========================================================================
    // Candidate 1: Mode 6 (1-subset 4D line, 7+p endpoints, 4-bit indices)
    // =========================================================================
    {
        vec4 f0, f1;
        fitLine4D(pts, wch, f0, f1);
        int p0 = 0, p1 = 0;
        float b0 = 1e30, b1 = 1e30;
        for (int p = 0; p < 2; ++p) {
            ivec4 v0 = roundClamp4((f0 - float(p)) * 0.5, 127);
            vec4 d0 = vec4((v0 << 1) | p) - f0;
            float e = dot(wch, d0 * d0);
            if (e < b0) { b0 = e; p0 = p; }
            ivec4 v1 = roundClamp4((f1 - float(p)) * 0.5, 127);
            vec4 d1 = vec4((v1 << 1) | p) - f1;
            e = dot(wch, d1 * d1);
            if (e < b1) { b1 = e; p1 = p; }
        }
        ivec4 q0 = roundClamp4((f0 - float(p0)) * 0.5, 127);
        ivec4 q1 = roundClamp4((f1 - float(p1)) * 0.5, 127);
        ivec4 e0 = (q0 << 1) | p0;
        ivec4 e1 = (q1 << 1) | p1;

        int idx[16];
        float err6 = 0.0;
        for (int i = 0; i < 16; ++i) {
            int bk = 0; float be = 1e30;
            for (int k = 0; k < 16; ++k) {
                vec4 d = pts[i] - vec4(bc7Interp4(e0, e1, BC7_W4[k]));
                float e = dot(wch, d * d);
                if (e < be) { be = e; bk = k; }
            }
            idx[i] = bk;
            err6 += be;
        }
        if (idx[0] >= 8) {
            ivec4 tq = q0; q0 = q1; q1 = tq;
            int tp = p0; p0 = p1; p1 = tp;
            for (int i = 0; i < 16; ++i) idx[i] = 15 - idx[i];
        }
        BW128 bw = BW128(uvec4(0u), 0u);
        bwPut(bw, 1u << 6u, 7u);
        for (int c = 0; c < 4; ++c) { bwPut(bw, uint(q0[c]), 7u); bwPut(bw, uint(q1[c]), 7u); }
        bwPut(bw, uint(p0), 1u); bwPut(bw, uint(p1), 1u);
        for (int i = 0; i < 16; ++i) bwPut(bw, uint(idx[i]), i == 0 ? 3u : 4u);
        bestErr = err6;
        bestBlk = bw.d;
        if (bestErr < 1e-4) {
            outBlocks[outIdx] = bestBlk;
            return;
        }
    }

    // =========================================================================
    // Candidates 2..13: Mode 5 (4 rot) & Mode 4 (4 rot x 2 idxMode)
    // =========================================================================
    for (int rot = 0; rot < 4; ++rot) {
        vec4 rw = rotatePx(wch, rot);
        vec3 wRgb = rw.xyz;
        float wA = rw.w;
        vec3 rRgb[16];
        float rA[16];
        for (int i = 0; i < 16; ++i) {
            vec4 rp = rotatePx(pts[i], rot);
            rRgb[i] = rp.xyz;
            rA[i] = rp.w;
        }

        // Mode 5 & Mode 4 share the exact same 2-bit RGB line (Mode 5 & Mode 4 idxMode=0)
        // and 2-bit Alpha line (Mode 5 & Mode 4 idxMode=1) — fit each ONCE per rotation!
        vec3 ce0_2, ce1_2, ce0_3, ce1_3;
        float ae0_2, ae1_2, ae0_3, ae1_3;
        fitLine3D(rRgb, wRgb, 4, ce0_2, ce1_2);
        fitLine1D(rA, 4, ae0_2, ae1_2);

        // Mode 5: 2-bit RGB (7-bit ep) + 2-bit A (8-bit ep)
        {
            ivec3 qr0 = roundClamp3(ce0_2 * (127.0 / 255.0), 127);
            ivec3 qr1 = roundClamp3(ce1_2 * (127.0 / 255.0), 127);
            ivec3 er0 = (qr0 << 1) | (qr0 >> 6);
            ivec3 er1 = (qr1 << 1) | (qr1 >> 6);
            int qa0 = roundClamp(ae0_2, 255);
            int qa1 = roundClamp(ae1_2, 255);

            int cIdx[16], aIdx[16];
            float err5 = 0.0;
            for (int i = 0; i < 16; ++i) {
                int bk = 0; float be = 1e30;
                for (int k = 0; k < 4; ++k) {
                    vec3 d = rRgb[i] - vec3(bc7Interp3(er0, er1, BC7_W2[k]));
                    float e = dot(wRgb, d * d);
                    if (e < be) { be = e; bk = k; }
                }
                cIdx[i] = bk; err5 += be;
                bk = 0; be = 1e30;
                for (int k = 0; k < 4; ++k) {
                    float d = rA[i] - float(bc7Interp1(qa0, qa1, BC7_W2[k]));
                    float e = wA * d * d;
                    if (e < be) { be = e; bk = k; }
                }
                aIdx[i] = bk; err5 += be;
            }
            if (err5 < bestErr) {
                if (cIdx[0] >= 2) { ivec3 t = qr0; qr0 = qr1; qr1 = t; for (int i = 0; i < 16; ++i) cIdx[i] = 3 - cIdx[i]; }
                if (aIdx[0] >= 2) { int t = qa0; qa0 = qa1; qa1 = t; for (int i = 0; i < 16; ++i) aIdx[i] = 3 - aIdx[i]; }
                BW128 bw = BW128(uvec4(0u), 0u);
                bwPut(bw, 1u << 5u, 6u);
                bwPut(bw, uint(rot), 2u);
                for (int c = 0; c < 3; ++c) { bwPut(bw, uint(qr0[c]), 7u); bwPut(bw, uint(qr1[c]), 7u); }
                bwPut(bw, uint(qa0), 8u); bwPut(bw, uint(qa1), 8u);
                for (int i = 0; i < 16; ++i) bwPut(bw, uint(cIdx[i]), i == 0 ? 1u : 2u);
                for (int i = 0; i < 16; ++i) bwPut(bw, uint(aIdx[i]), i == 0 ? 1u : 2u);
                bestErr = err5;
                bestBlk = bw.d;
            }
        }

        // Mode 4: idxMode=0 (2-bit RGB, 3-bit A) & idxMode=1 (3-bit RGB, 2-bit A)
        fitLine3D(rRgb, wRgb, 8, ce0_3, ce1_3);
        fitLine1D(rA, 8, ae0_3, ae1_3);
        for (int idxMode = 0; idxMode < 2; ++idxMode) {
            int cLev = (idxMode != 0) ? 8 : 4;
            int aLev = (idxMode != 0) ? 4 : 8;
            vec3 ce0 = (idxMode != 0) ? ce0_3 : ce0_2;
            vec3 ce1 = (idxMode != 0) ? ce1_3 : ce1_2;
            float ae0 = (idxMode != 0) ? ae0_2 : ae0_3;
            float ae1 = (idxMode != 0) ? ae1_2 : ae1_3;
            ivec3 qr0 = roundClamp3(ce0 * (31.0 / 255.0), 31);
            ivec3 qr1 = roundClamp3(ce1 * (31.0 / 255.0), 31);
            ivec3 er0 = (qr0 << 3) | (qr0 >> 2);
            ivec3 er1 = (qr1 << 3) | (qr1 >> 2);
            int qa0 = roundClamp(ae0 * (63.0 / 255.0), 63);
            int qa1 = roundClamp(ae1 * (63.0 / 255.0), 63);
            int ea0 = (qa0 << 2) | (qa0 >> 4);
            int ea1 = (qa1 << 2) | (qa1 >> 4);

            int cIdx[16], aIdx[16];
            float err4 = 0.0;
            for (int i = 0; i < 16; ++i) {
                int bk = 0; float be = 1e30;
                for (int k = 0; k < cLev; ++k) {
                    int wk = (cLev == 4) ? BC7_W2[k] : BC7_W3[k];
                    vec3 d = rRgb[i] - vec3(bc7Interp3(er0, er1, wk));
                    float e = dot(wRgb, d * d);
                    if (e < be) { be = e; bk = k; }
                }
                cIdx[i] = bk; err4 += be;
                bk = 0; be = 1e30;
                for (int k = 0; k < aLev; ++k) {
                    int wk = (aLev == 4) ? BC7_W2[k] : BC7_W3[k];
                    float d = rA[i] - float(bc7Interp1(ea0, ea1, wk));
                    float e = wA * d * d;
                    if (e < be) { be = e; bk = k; }
                }
                aIdx[i] = bk; err4 += be;
            }
            if (err4 < bestErr) {
                if (cIdx[0] >= (cLev >> 1)) { ivec3 t = qr0; qr0 = qr1; qr1 = t; for (int i = 0; i < 16; ++i) cIdx[i] = (cLev - 1) - cIdx[i]; }
                if (aIdx[0] >= (aLev >> 1)) { int t = qa0; qa0 = qa1; qa1 = t; for (int i = 0; i < 16; ++i) aIdx[i] = (aLev - 1) - aIdx[i]; }
                BW128 bw = BW128(uvec4(0u), 0u);
                bwPut(bw, 1u << 4u, 5u);
                bwPut(bw, uint(rot), 2u);
                bwPut(bw, uint(idxMode), 1u);
                for (int c = 0; c < 3; ++c) { bwPut(bw, uint(qr0[c]), 5u); bwPut(bw, uint(qr1[c]), 5u); }
                bwPut(bw, uint(qa0), 6u); bwPut(bw, uint(qa1), 6u);
                if (idxMode != 0) {
                    for (int i = 0; i < 16; ++i) bwPut(bw, uint(aIdx[i]), i == 0 ? 1u : 2u);
                    for (int i = 0; i < 16; ++i) bwPut(bw, uint(cIdx[i]), i == 0 ? 2u : 3u);
                } else {
                    for (int i = 0; i < 16; ++i) bwPut(bw, uint(cIdx[i]), i == 0 ? 1u : 2u);
                    for (int i = 0; i < 16; ++i) bwPut(bw, uint(aIdx[i]), i == 0 ? 2u : 3u);
                }
                bestErr = err4;
                bestBlk = bw.d;
            }
        }
    }

    // =========================================================================
    // Candidate 14: Mode 7 (2-subset 64-partition RGBA, 5+p ep, 2-bit indices)
    //   Algebraically exact variance screening: maximize ||s0||_w^2/n0 + ||s1||_w^2/n1
    // =========================================================================
    {
        vec4 totSum = vec4(0.0);
        for (int i = 0; i < 16; ++i) totSum += pts[i];

        int topP[4] = int[4](0, 1, 2, 3);
        float topS[4] = float[4](-1.0, -1.0, -1.0, -1.0);
        for (int p = 0; p < 64; ++p) {
            uint m = BC7_PART2[p];
            vec4 s1 = vec4(0.0);
            int n1 = 0;
            for (int i = 0; i < 16; ++i) {
                if (((m >> uint(i)) & 1u) != 0u) {
                    s1 += pts[i];
                    ++n1;
                }
            }
            vec4 s0 = totSum - s1;
            int n0 = 16 - n1;
            float sc = dot(wch, s0 * s0) / float(max(1, n0)) + dot(wch, s1 * s1) / float(max(1, n1));
            if (sc > topS[3]) {
                int pos = 3;
                while (pos > 0 && sc > topS[pos - 1]) {
                    topS[pos] = topS[pos - 1];
                    topP[pos] = topP[pos - 1];
                    --pos;
                }
                topS[pos] = sc;
                topP[pos] = p;
            }
        }

        vec4 sqrtW = sqrt(max(wch, vec4(0.0)));
        vec4 invS = vec4(
            wch.x > 1e-8 ? 1.0 / sqrtW.x : 0.0,
            wch.y > 1e-8 ? 1.0 / sqrtW.y : 0.0,
            wch.z > 1e-8 ? 1.0 / sqrtW.z : 0.0,
            wch.w > 1e-8 ? 1.0 / sqrtW.w : 0.0
        );

        for (int ti = 0; ti < 4; ++ti) {
            int part = topP[ti];
            uint mask = BC7_PART2[part];
            int anc1 = BC7_ANCHOR2[part];

            ivec4 qSub[4]; // [0]=s0_e0, [1]=s0_e1, [2]=s1_e0, [3]=s1_e1
            int pbit[4];
            int idx[16];
            float err7 = 0.0;

            for (int sub = 0; sub < 2; ++sub) {
                vec4 mean = vec4(0.0);
                int cnt = 0;
                for (int i = 0; i < 16; ++i) {
                    if (int((mask >> uint(i)) & 1u) == sub) {
                        mean += pts[i];
                        ++cnt;
                    }
                }
                mean /= float(max(1, cnt));

                mat4 cov = mat4(0.0);
                for (int i = 0; i < 16; ++i) {
                    if (int((mask >> uint(i)) & 1u) == sub) {
                        vec4 d = (pts[i] - mean) * sqrtW;
                        cov[0] += d * d.x;
                        cov[1] += d * d.y;
                        cov[2] += d * d.z;
                        cov[3] += d * d.w;
                    }
                }
                int bc = 0; float bv = cov[0][0];
                if (cov[1][1] > bv) { bv = cov[1][1]; bc = 1; }
                if (cov[2][2] > bv) { bv = cov[2][2]; bc = 2; }
                if (cov[3][3] > bv) { bc = 3; }
                vec4 axis = vec4(0.0); axis[bc] = 1.0;
                for (int it = 0; it < 5; ++it) {
                    vec4 nxt = cov * axis;
                    float len = length(nxt);
                    if (len < 1e-6) break;
                    axis = nxt / len;
                }
                float tMin = 1e30, tMax = -1e30;
                for (int i = 0; i < 16; ++i) {
                    if (int((mask >> uint(i)) & 1u) == sub) {
                        float t = dot((pts[i] - mean) * sqrtW, axis);
                        tMin = min(tMin, t); tMax = max(tMax, t);
                    }
                }
                vec4 f0 = clamp(mean + tMin * axis * invS, 0.0, 255.0);
                vec4 f1 = clamp(mean + tMax * axis * invS, 0.0, 255.0);

                // 1-step LS endpoint refinement
                {
                    vec4 dir = f1 - f0;
                    float den = dot(dir * dir, wch);
                    float invD = (den > 1e-6) ? (64.0 / den) : 0.0;
                    float a00 = 0.0, a01 = 0.0, a11 = 0.0;
                    vec4 b0 = vec4(0.0), b1 = vec4(0.0);
                    for (int i = 0; i < 16; ++i) {
                        if (int((mask >> uint(i)) & 1u) != sub) continue;
                        int bk = 0;
                        if (invD > 0.0) {
                            float pr = clamp(dot((pts[i] - f0) * dir, wch) * invD, 0.0, 64.0);
                            float bd = 1e30;
                            for (int l = 0; l < 4; ++l) {
                                float d = abs(pr - float(BC7_W2[l]));
                                if (d < bd) { bd = d; bk = l; }
                            }
                        }
                        float w1 = float(BC7_W2[bk]) * (1.0 / 64.0);
                        float w0 = 1.0 - w1;
                        a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
                        b0 += w0 * pts[i]; b1 += w1 * pts[i];
                    }
                    float det = a00 * a11 - a01 * a01;
                    if (det > 1e-5) {
                        float invDet = 1.0 / det;
                        f0 = clamp((a11 * b0 - a01 * b1) * invDet, 0.0, 255.0);
                        f1 = clamp((a00 * b1 - a01 * b0) * invDet, 0.0, 255.0);
                    }
                }

                // Quantize f0 and f1 to 5+p bits
                ivec4 q0b = ivec4(0), e0b = ivec4(0), q1b = ivec4(0), e1b = ivec4(0);
                int pb0 = 0, pb1 = 0;
                float be0 = 1e30, be1 = 1e30;
                for (int pb = 0; pb < 2; ++pb) {
                    ivec4 v6 = roundClamp4(f0 * (63.0 / 255.0), 63);
                    ivec4 q5 = clamp((v6 - pb + 1) >> 1, ivec4(0), ivec4(31));
                    ivec4 r6 = (q5 << 1) | pb;
                    ivec4 r8 = (r6 << 2) | (r6 >> 4);
                    vec4 d = vec4(r8) - f0;
                    float e = dot(wch, d * d);
                    if (e < be0) { be0 = e; pb0 = pb; q0b = q5; e0b = r8; }

                    v6 = roundClamp4(f1 * (63.0 / 255.0), 63);
                    q5 = clamp((v6 - pb + 1) >> 1, ivec4(0), ivec4(31));
                    r6 = (q5 << 1) | pb;
                    r8 = (r6 << 2) | (r6 >> 4);
                    d = vec4(r8) - f1;
                    e = dot(wch, d * d);
                    if (e < be1) { be1 = e; pb1 = pb; q1b = q5; e1b = r8; }
                }

                for (int i = 0; i < 16; ++i) {
                    if (int((mask >> uint(i)) & 1u) != sub) continue;
                    int bk = 0; float be = 1e30;
                    for (int l = 0; l < 4; ++l) {
                        vec4 d = pts[i] - vec4(bc7Interp4(e0b, e1b, BC7_W2[l]));
                        float e = dot(wch, d * d);
                        if (e < be) { be = e; bk = l; }
                    }
                    idx[i] = bk;
                    err7 += be;
                }

                int anc = (sub == 0) ? 0 : anc1;
                if (idx[anc] >= 2) {
                    ivec4 tq = q0b; q0b = q1b; q1b = tq;
                    int tp = pb0; pb0 = pb1; pb1 = tp;
                    for (int i = 0; i < 16; ++i)
                        if (int((mask >> uint(i)) & 1u) == sub) idx[i] = 3 - idx[i];
                }
                qSub[sub * 2 + 0] = q0b;
                qSub[sub * 2 + 1] = q1b;
                pbit[sub * 2 + 0] = pb0;
                pbit[sub * 2 + 1] = pb1;
            }

            if (err7 < bestErr) {
                BW128 bw = BW128(uvec4(0u), 0u);
                bwPut(bw, 1u << 7u, 8u);
                bwPut(bw, uint(part), 6u);
                for (int c = 0; c < 4; ++c)
                    for (int e = 0; e < 4; ++e) bwPut(bw, uint(qSub[e][c]), 5u);
                for (int e = 0; e < 4; ++e) bwPut(bw, uint(pbit[e]), 1u);
                for (int i = 0; i < 16; ++i) bwPut(bw, uint(idx[i]), (i == 0 || i == anc1) ? 1u : 2u);
                bestErr = err7;
                bestBlk = bw.d;
            }
        }
    }

    outBlocks[outIdx] = bestBlk;
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 5: Hardware-BC7 9x9 Ridge Refit Normal Equations (120 floats/WG = 30 vec4)
//   Reads ACTUAL hardware-decoded BC7 textures (texP0, texP1) through TMU!
//   Layout per WG (120 floats):
//     [0..44]   = 45 upper-triangle entries of G = sum(f * f^T)
//     [45..116] = 72 entries of H[8][9] = sum(y[r] * f[c])
//     [117..119] = pad
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_RIDGE = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16) readonly uniform image2D imgY0;
layout(set = 0, binding = 1, rgba16) readonly uniform image2D imgY1;
layout(set = 0, binding = 2) uniform sampler2D texP0;
layout(set = 0, binding = 3) uniform sampler2D texP1;
layout(std430, set = 0, binding = 4) writeonly buffer RidgeOut { vec4 outRidge[]; };

layout(push_constant) uniform PC { int W, H; } pc;

shared vec4 s_red[256];

void red4(uint tid, vec4 v, uint baseV4, uint slot) {
    s_red[tid] = v;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        barrier();
    }
    if (tid == 0u) outRidge[baseV4 + slot] = s_red[0];
    barrier();
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    uint tid = gl_LocalInvocationIndex;

    float f[9];
    float y[8];
    if (px.x < pc.W && px.y < pc.H) {
        vec2 uv = (vec2(px) + 0.5) / vec2(pc.W, pc.H);
        vec4 s0 = textureLod(texP0, uv, 0.0);
        vec4 s1 = textureLod(texP1, uv, 0.0);
        f[0] = s0.x; f[1] = s0.y; f[2] = s0.z; f[3] = s0.w;
        f[4] = s1.x; f[5] = s1.y; f[6] = s1.z; f[7] = s1.w;
        f[8] = 1.0;

        vec4 a = imageLoad(imgY0, px);
        vec4 b = imageLoad(imgY1, px);
        y[0] = a.x; y[1] = a.y; y[2] = a.z; y[3] = a.w;
        y[4] = b.x; y[5] = b.y; y[6] = b.z; y[7] = b.w;
    } else {
        for (int i = 0; i < 9; ++i) f[i] = 0.0;
        for (int i = 0; i < 8; ++i) y[i] = 0.0;
    }

    float buf[120];
    int k = 0;
    for (int i = 0; i < 9; ++i)
        for (int j = i; j < 9; ++j)
            buf[k++] = f[i] * f[j]; // 45 floats
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 9; ++c)
            buf[k++] = y[r] * f[c]; // 72 floats
    buf[117] = 0.0; buf[118] = 0.0; buf[119] = 0.0;

    uint wgId = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint baseV4 = wgId * 30u;
    for (uint g = 0u; g < 30u; ++g) {
        uint j = g * 4u;
        red4(tid, vec4(buf[j], buf[j + 1u], buf[j + 2u], buf[j + 3u]), baseV4, g);
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Persistent Vulkan Compute Encoder for JTC-Direct-BC7
// ---------------------------------------------------------------------------
class JtcDirectBC7GpuEncoder {
public:
    static constexpr int MAX_MIPS = 12;

    void init(VkPhysicalDevice physDev, VkDevice dev, uint32_t queueFam, VkQueue q, uint32_t maxDim = 2048) {
        pd = physDev;
        device = dev;
        qFamily = queueFam;
        queue = q;
        capDim = maxDim;

        // Command pool
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qFamily;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

        // Descriptor pool
        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 64;
        dpci.poolSizeCount = 4;
        dpci.pPoolSizes = sizes;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));

        // Linear clamp-to-edge sampler for Pass 5 hardware BC7 ridge refit
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 16.0f;
        VK_CHECK(vkCreateSampler(device, &sci, nullptr, &sampLinearClamp));

        // Create scratch images: imgY0, imgY1 (R16G16B16A16_UNORM, 1 mip)
        imgY0 = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_UNORM,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
        imgY1 = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_UNORM,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);

        // Scratch latent mip pyramids: imgLat0, imgLat1 (R16G16B16A16_SFLOAT, MAX_MIPS mips)
        capMips = 1;
        while ((capDim >> capMips) >= 1 && capMips < MAX_MIPS) ++capMips;
        imgLat0 = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_IMAGE_USAGE_STORAGE_BIT, capMips);
        imgLat1 = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_IMAGE_USAGE_STORAGE_BIT, capMips);
        lat0Views.resize(capMips);
        lat1Views.resize(capMips);
        for (uint32_t m = 0; m < capMips; ++m) {
            lat0Views[m] = create_mip_view(imgLat0.img, VK_FORMAT_R16G16B16A16_SFLOAT, m);
            lat1Views[m] = create_mip_view(imgLat1.img, VK_FORMAT_R16G16B16A16_SFLOAT, m);
        }

        // Transition scratch images once to GENERAL
        {
            VkCommandBuffer cmd = begin_cmd();
            barrier_img(cmd, imgY0.img, 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier_img(cmd, imgY1.img, 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier_img(cmd, imgLat0.img, capMips, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            barrier_img(cmd, imgLat1.img, capMips, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            end_submit_wait(cmd);
        }

        // Scratch buffers
        uint32_t maxWG = ((capDim + 15) / 16) * ((capDim + 15) / 16);
        bufStats = create_buf(size_t(maxWG) * 44 * sizeof(float),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufRidge = create_buf(size_t(maxWG) * 120 * sizeof(float),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        // Up to 16384 strided samples x 2 vec4s (512 KB)
        bufQuant = create_buf(16384ull * 2 * 16,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        // ProjU uniform buffer (host coherent for 0-copy update)
        bufProjU = create_buf(sizeof(ProjUData),
                              VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkMapMemory(device, bufProjU.mem, 0, sizeof(ProjUData), 0, &projUPtr));

        // Output BC7 block buffer: holds BOTH Plane 0 + Plane 1 full mip chains!
        // For capDim=2048: 1x full mip = (512*512*1.35) blocks * 16B = ~5.6 MB x 2 -> allocate generous 16 MB
        size_t maxBlkBytes = (size_t((capDim + 3) / 4) * ((capDim + 3) / 4) * 16) * 3;
        bufBc7Out = create_buf(maxBlkBytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        // Persistently mapped host staging buffer (write-combined upload) + HOST_CACHED readback buffer!
        size_t stgBytes = std::max<size_t>(size_t(capDim) * capDim * 8 * 2, bufBc7Out.size);
        bufStage = create_buf(stgBytes,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkMapMemory(device, bufStage.mem, 0, stgBytes, 0, &stagePtr));

        size_t rbBytes = std::max<size_t>(bufRidge.size + bufBc7Out.size + 64, size_t(1024 * 1024));
        bufReadback = create_buf(rbBytes,
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        VK_CHECK(vkMapMemory(device, bufReadback.mem, 0, rbBytes, 0, &readbackPtr));

        // Build the 5 compute pipelines
        make_pipe(SHADER_DIR_ENC_STATS, "dir_enc_stats.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8, dslStats, plStats, pipeStats);

        make_pipe(SHADER_DIR_ENC_PROJECT, "dir_enc_project.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16, dslProj, plProj, pipeProj);

        make_pipe(SHADER_DIR_ENC_DOWNSAMPLE, "dir_enc_down.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16, dslDown, plDown, pipeDown);

        make_pipe(SHADER_DIR_ENC_BC7, "dir_enc_bc7.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 64, dslBc7, plBc7, pipeBc7);

        make_pipe(SHADER_DIR_ENC_RIDGE, "dir_enc_ridge.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8, dslRidge, plRidge, pipeRidge);

        // Pre-allocate and permanently bind all static descriptor sets!
        dsStats = alloc_ds(dslStats);
        dsProj  = alloc_ds(dslProj);
        dsRidge = alloc_ds(dslRidge);

        VkDescriptorImageInfo iY0{VK_NULL_HANDLE, imgY0.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iY1{VK_NULL_HANDLE, imgY1.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iL00{VK_NULL_HANDLE, lat0Views[0], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iL10{VK_NULL_HANDLE, lat1Views[0], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bSt{bufStats.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bPU{bufProjU.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bQ{bufQuant.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bBc{bufBc7Out.buf, 0, VK_WHOLE_SIZE};

        {
            VkWriteDescriptorSet w[3] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsStats, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsStats, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsStats, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bSt, nullptr},
            };
            vkUpdateDescriptorSets(device, 3, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[6] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iL00, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iL10, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bPU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},
            };
            vkUpdateDescriptorSets(device, 6, w, 0, nullptr);
        }

        dsDown.resize(capMips - 1);
        for (uint32_t m = 0; m + 1 < capMips; ++m) {
            dsDown[m] = alloc_ds(dslDown);
            VkDescriptorImageInfo s0{VK_NULL_HANDLE, lat0Views[m], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo s1{VK_NULL_HANDLE, lat1Views[m], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo d0{VK_NULL_HANDLE, lat0Views[m + 1], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo d1{VK_NULL_HANDLE, lat1Views[m + 1], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDown[m], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &s0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDown[m], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &s1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDown[m], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &d0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDown[m], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &d1, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(device, 4, w, 0, nullptr);
        }

        dsBc7P0.resize(capMips);
        dsBc7P1.resize(capMips);
        for (uint32_t m = 0; m < capMips; ++m) {
            dsBc7P0[m] = alloc_ds(dslBc7);
            dsBc7P1[m] = alloc_ds(dslBc7);
            VkDescriptorImageInfo l0{VK_NULL_HANDLE, lat0Views[m], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo l1{VK_NULL_HANDLE, lat1Views[m], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w0[2] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsBc7P0[m], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &l0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsBc7P0[m], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bBc, nullptr},
            };
            VkWriteDescriptorSet w1[2] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsBc7P1[m], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &l1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsBc7P1[m], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bBc, nullptr},
            };
            vkUpdateDescriptorSets(device, 2, w0, 0, nullptr);
            vkUpdateDescriptorSets(device, 2, w1, 0, nullptr);
        }
        initialized = true;
    }

    void destroy() {
        if (!initialized) return;
        vkDeviceWaitIdle(device);
        if (projUPtr) { vkUnmapMemory(device, bufProjU.mem); projUPtr = nullptr; }
        if (stagePtr) { vkUnmapMemory(device, bufStage.mem); stagePtr = nullptr; }
        if (readbackPtr) { vkUnmapMemory(device, bufReadback.mem); readbackPtr = nullptr; }

        auto kill_pipe = [&](VkPipeline& p, VkPipelineLayout& pl, VkDescriptorSetLayout& dsl) {
            if (p) vkDestroyPipeline(device, p, nullptr);
            if (pl) vkDestroyPipelineLayout(device, pl, nullptr);
            if (dsl) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
            p = VK_NULL_HANDLE; pl = VK_NULL_HANDLE; dsl = VK_NULL_HANDLE;
        };
        kill_pipe(pipeStats, plStats, dslStats);
        kill_pipe(pipeProj, plProj, dslProj);
        kill_pipe(pipeDown, plDown, dslDown);
        kill_pipe(pipeBc7, plBc7, dslBc7);
        kill_pipe(pipeRidge, plRidge, dslRidge);

        for (auto v : lat0Views) if (v) vkDestroyImageView(device, v, nullptr);
        for (auto v : lat1Views) if (v) vkDestroyImageView(device, v, nullptr);
        lat0Views.clear(); lat1Views.clear();

        destroy_img(imgY0); destroy_img(imgY1);
        destroy_img(imgLat0); destroy_img(imgLat1);
        destroy_buf(bufStats); destroy_buf(bufRidge); destroy_buf(bufQuant);
        destroy_buf(bufProjU); destroy_buf(bufBc7Out); destroy_buf(bufStage); destroy_buf(bufReadback);

        if (sampLinearClamp) vkDestroySampler(device, sampLinearClamp, nullptr);
        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        initialized = false;
    }

    double prof_pack_ms = 0.0, prof_sub1_ms = 0.0, prof_sub2_ms = 0.0, prof_sub3_ms = 0.0, prof_cpu_ms = 0.0;
    void reset_prof() { prof_pack_ms = prof_sub1_ms = prof_sub2_ms = prof_sub3_ms = prof_cpu_ms = 0.0; }

    static int compute_num_mips(int w0, int h0, int plane1_div) {
        int maxMips = 1;
        int w1 = std::max(1, w0 / plane1_div);
        int h1 = std::max(1, h0 / plane1_div);
        while ((w0 >> maxMips) >= 4 && (h0 >> maxMips) >= 4 &&
               (w1 >> maxMips) >= 1 && (h1 >> maxMips) >= 1 &&
               ((w1 >> (maxMips - 1)) > 1 || (h1 >> (maxMips - 1)) > 1)) {
            ++maxMips;
        }
        return maxMips;
    }

    // Encode PBRTexture directly into caller's VK_FORMAT_BC7_UNORM_BLOCK images (dstP0, dstP1)
    // and transition both to VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL!
    // Optionally copies encoded BC7 mip payloads into outAsset if non-null.
    uint64_t encode_to_gpu_images(const PBRTexture& src, bool hasCh7, int plane1_div,
                                  VkImage dstP0, VkImageView dstP0View,
                                  VkImage dstP1, VkImageView dstP1View,
                                  float outM0[8][4], float outM1[8][4], float outBias[8],
                                  JtcDirectBC7Asset* outAsset = nullptr) {
        const int W0 = src.width, H0 = src.height;
        const int numMips = compute_num_mips(W0, H0, plane1_div);
        const int divShift = (plane1_div == 4) ? 2 : ((plane1_div == 2) ? 1 : 0);

        // Tiny / oversized fallback to CPU (e.g., 1x1 or 4x4 uniform materials take < 0.05 ms on CPU!)
        if (W0 < 16 || H0 < 16 || uint32_t(W0) > capDim || uint32_t(H0) > capDim ||
            uint32_t(numMips + divShift) > capMips) {
            JtcDirectBC7Config cfg;
            cfg.name = "JTC-Direct-BC7";
            cfg.plane1_div = plane1_div;
            cfg.plane1_bc7 = true;
            cfg.plane0_bc5_pair = false;
            JtcDirectBC7Asset a = encode_jtc_direct_bc7(src, hasCh7, cfg);
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 4; ++c) { outM0[r][c] = a.M0[r][c]; outM1[r][c] = a.M1[r][c]; }
                outBias[r] = a.bias[r];
            }
            // Upload CPU-encoded mips to dstP0/dstP1
            uint64_t totalBytes = 0;
            size_t off = 0;
            std::vector<VkBufferImageCopy> cp0, cp1;
            for (int m = 0; m < a.num_mips; ++m) {
                auto& md = a.mips[m];
                std::memcpy(static_cast<uint8_t*>(stagePtr) + off, md.tex0.data(), md.tex0.size());
                VkBufferImageCopy c0{};
                c0.bufferOffset = off;
                c0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
                c0.imageExtent = {uint32_t(md.w0), uint32_t(md.h0), 1};
                cp0.push_back(c0);
                off += (md.tex0.size() + 15) & ~size_t(15);
                totalBytes += md.tex0.size();

                std::memcpy(static_cast<uint8_t*>(stagePtr) + off, md.tex1.data(), md.tex1.size());
                VkBufferImageCopy c1{};
                c1.bufferOffset = off;
                c1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
                c1.imageExtent = {uint32_t(md.w1), uint32_t(md.h1), 1};
                cp1.push_back(c1);
                off += (md.tex1.size() + 15) & ~size_t(15);
                totalBytes += md.tex1.size();
            }
            VkCommandBuffer cmd = begin_cmd();
            barrier_img(cmd, dstP0, uint32_t(a.num_mips), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier_img(cmd, dstP1, uint32_t(a.num_mips), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdCopyBufferToImage(cmd, bufStage.buf, dstP0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cp0.size()), cp0.data());
            vkCmdCopyBufferToImage(cmd, bufStage.buf, dstP1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cp1.size()), cp1.data());
            barrier_img(cmd, dstP0, uint32_t(a.num_mips), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            barrier_img(cmd, dstP1, uint32_t(a.num_mips), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            end_submit_wait(cmd);
            if (outAsset) *outAsset = std::move(a);
            return totalBytes;
        }

        const size_t n0 = size_t(W0) * H0;
        const std::array<float, 8> chW = {1.15f, 1.15f, 1.15f, 1.35f, 1.35f, 1.0f, 1.0f, hasCh7 ? 1.0f : 0.0f};

        // -------------------------------------------------------------------
        // Submit 1: Pack PBRTexture -> 2 x RGBA16_UNORM & Run Pass 1 (STATS)
        // -------------------------------------------------------------------
        auto tp0 = std::chrono::steady_clock::now();
        {
            uint16_t* p0 = static_cast<uint16_t*>(stagePtr);
            uint16_t* p1 = p0 + n0 * 4;
            const float* c0 = src.ch[0].data(), *c1 = src.ch[1].data(), *c2 = src.ch[2].data(), *c3 = src.ch[3].data();
            const float* c4 = src.ch[4].data(), *c5 = src.ch[5].data(), *c6 = src.ch[6].data(), *c7 = src.ch[7].data();
            auto pack_range = [&](size_t i0, size_t i1) {
                auto q16 = [](float v) -> uint16_t {
                    float cl = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                    return uint16_t(cl * 65535.0f + 0.5f);
                };
                for (size_t i = i0; i < i1; ++i) {
                    p0[i * 4 + 0] = q16(c0[i]);
                    p0[i * 4 + 1] = q16(c1[i]);
                    p0[i * 4 + 2] = q16(c2[i]);
                    p0[i * 4 + 3] = q16(c3[i] * 0.5f + 0.5f);
                    p1[i * 4 + 0] = q16(c4[i] * 0.5f + 0.5f);
                    p1[i * 4 + 1] = q16(c5[i]);
                    p1[i * 4 + 2] = q16(c6[i]);
                    p1[i * 4 + 3] = q16(c7[i]);
                }
            };
            if (n0 >= 262144) {
                std::thread th[4];
                for (int t = 0; t < 4; ++t) th[t] = std::thread(pack_range, (n0 * t) / 4, (n0 * (t + 1)) / 4);
                for (int t = 0; t < 4; ++t) th[t].join();
            } else {
                pack_range(0, n0);
            }
        }
        auto tp1 = std::chrono::steady_clock::now();
        prof_pack_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        const uint32_t gx = uint32_t((W0 + 15) / 16);
        const uint32_t gy = uint32_t((H0 + 15) / 16);
        const uint32_t numWG = gx * gy;
        const size_t statsBytes = size_t(numWG) * 44 * sizeof(float);

        {
            VkCommandBuffer cmd = begin_cmd();
            barrier_img(cmd, imgY0.img, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier_img(cmd, imgY1.img, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

            VkBufferImageCopy r0{};
            r0.bufferOffset = 0;
            r0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r0.imageExtent = {uint32_t(W0), uint32_t(H0), 1};
            VkBufferImageCopy r1 = r0;
            r1.bufferOffset = n0 * 8;
            vkCmdCopyBufferToImage(cmd, bufStage.buf, imgY0.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r0);
            vkCmdCopyBufferToImage(cmd, bufStage.buf, imgY1.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r1);

            barrier_img(cmd, imgY0.img, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            barrier_img(cmd, imgY1.img, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

            int pc1[2] = {W0, H0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeStats);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plStats, 0, 1, &dsStats, 0, nullptr);
            vkCmdPushConstants(cmd, plStats, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
            vkCmdDispatch(cmd, gx, gy, 1);

            barrier_comp_to_xfer(cmd);
            VkBufferCopy cpy{0, 0, statsBytes};
            vkCmdCopyBuffer(cmd, bufStats.buf, bufReadback.buf, 1, &cpy);
            end_submit_wait(cmd);
        }
        auto tp2 = std::chrono::steady_clock::now();
        prof_sub1_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();

        // Exact fp64 mean, covariance, and 8x8 Jacobi KLT on host (< 0.1 ms!)
        double sumY[8]{}, sumYY[36]{};
        {
            const float* st = static_cast<const float*>(readbackPtr);
            for (uint32_t w = 0; w < numWG; ++w) {
                const float* row = st + size_t(w) * 44;
                for (int i = 0; i < 8; ++i) sumY[i] += double(row[i]);
                for (int i = 0; i < 36; ++i) sumYY[i] += double(row[8 + i]);
            }
        }
        double mean[8]{}, cov[8][8]{};
        for (int i = 0; i < 8; ++i) mean[i] = sumY[i] / double(n0);
        {
            int k = 0;
            for (int r = 0; r < 8; ++r) {
                for (int c = r; c < 8; ++c, ++k) {
                    double cv = (sumYY[k] / double(n0)) - mean[r] * mean[c];
                    cov[r][c] = cov[c][r] = cv * double(chW[r]) * double(chW[c]);
                }
            }
        }

        double V[8][8]{};
        for (int i = 0; i < 8; ++i) V[i][i] = 1.0;
        for (int sweep = 0; sweep < 50; ++sweep) {
            int p = 0, q = 1;
            double maxOff = 0.0;
            for (int r = 0; r < 8; ++r)
                for (int c = r + 1; c < 8; ++c)
                    if (std::abs(cov[r][c]) > maxOff) { maxOff = std::abs(cov[r][c]); p = r; q = c; }
            if (maxOff < 1e-12) break;
            double tau = (cov[q][q] - cov[p][p]) / (2.0 * cov[p][q]);
            double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
            double cs = 1.0 / std::sqrt(1.0 + t * t), sn = t * cs;
            double app = cov[p][p], aqq = cov[q][q], apq = cov[p][q];
            cov[p][p] = app - t * apq;
            cov[q][q] = aqq + t * apq;
            cov[p][q] = cov[q][p] = 0.0;
            for (int r = 0; r < 8; ++r) {
                if (r == p || r == q) continue;
                double arp = cov[r][p], arq = cov[r][q];
                cov[r][p] = cov[p][r] = cs * arp - sn * arq;
                cov[r][q] = cov[q][r] = sn * arp + cs * arq;
            }
            for (int r = 0; r < 8; ++r) {
                double vrp = V[r][p], vrq = V[r][q];
                V[r][p] = cs * vrp - sn * vrq;
                V[r][q] = sn * vrp + cs * vrq;
            }
        }

        std::array<int, 8> eigOrd = {0, 1, 2, 3, 4, 5, 6, 7};
        std::sort(eigOrd.begin(), eigOrd.end(), [&](int a, int b) { return cov[a][a] > cov[b][b]; });
        const std::array<int, 8> perm = (plane1_div == 1)
            ? std::array<int, 8>{0, 2, 4, 6, 1, 3, 5, 7}
            : std::array<int, 8>{0, 1, 2, 3, 4, 5, 6, 7};

        double Wmat[8][8]{}, Fmat[8][8]{};
        for (int k = 0; k < 8; ++k) {
            int col = eigOrd[perm[k]];
            for (int r = 0; r < 8; ++r) {
                double b = (chW[r] > 1e-6f) ? (V[r][col] / double(chW[r])) : 0.0;
                Wmat[r][k] = b;
                Fmat[k][r] = b * double(chW[r] * chW[r]);
            }
        }

        // -------------------------------------------------------------------
        // Submit 2: Pass 2 (PROJECT Mip 0 -> imgLat0/1 + Strided Quant Samples)
        // -------------------------------------------------------------------
        ProjUData pu{};
        for (int i = 0; i < 4; ++i) { pu.mean0[i] = float(mean[i]); pu.mean1[i] = float(mean[4 + i]); }
        for (int k = 0; k < 8; ++k) {
            for (int i = 0; i < 4; ++i) {
                pu.F0[k][i] = float(Fmat[k][i]);
                pu.F1[k][i] = float(Fmat[k][4 + i]);
            }
        }
        std::memcpy(projUPtr, &pu, sizeof(pu));

        int stride = 1;
        while (((W0 + stride - 1) / stride) * ((H0 + stride - 1) / stride) > 16384) stride <<= 1;
        int sampW = (W0 + stride - 1) / stride;
        int sampH = (H0 + stride - 1) / stride;
        size_t nSamp = size_t(sampW) * sampH;
        size_t qBytes = nSamp * 2 * 16;

        auto tp3 = std::chrono::steady_clock::now();
        prof_cpu_ms += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
        {
            VkCommandBuffer cmd = begin_cmd();
            int pc2[4] = {W0, H0, stride, sampW};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeProj);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plProj, 0, 1, &dsProj, 0, nullptr);
            vkCmdPushConstants(cmd, plProj, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), pc2);
            vkCmdDispatch(cmd, gx, gy, 1);

            barrier_comp_to_xfer(cmd);
            VkBufferCopy cpy{0, 0, qBytes};
            vkCmdCopyBuffer(cmd, bufQuant.buf, bufReadback.buf, 1, &cpy);
            end_submit_wait(cmd);
        }
        auto tp4 = std::chrono::steady_clock::now();
        prof_sub2_ms += std::chrono::duration<double, std::milli>(tp4 - tp3).count();

        // Compute robust 0.05% .. 99.95% percentiles [lo, hi] & exact BC7 channel weights
        float lo[8]{}, hi[8]{}, invSpan[8]{};
        {
            const float* qs = static_cast<const float*>(readbackPtr);
            std::vector<float> tmp(nSamp);
            for (int k = 0; k < 8; ++k) {
                for (size_t i = 0; i < nSamp; ++i) tmp[i] = qs[i * 8 + k];
                std::sort(tmp.begin(), tmp.end());
                lo[k] = tmp[size_t(double(nSamp - 1) * 0.0005)];
                hi[k] = tmp[size_t(double(nSamp - 1) * 0.9995)];
                if (hi[k] - lo[k] < 1e-4f) { lo[k] -= 0.01f; hi[k] += 0.01f; }
                invSpan[k] = 1.0f / (hi[k] - lo[k]);
            }
        }
        float bcW0[4]{}, bcW1[4]{};
        for (int k = 0; k < 8; ++k) {
            double colNorm2 = 0.0;
            for (int r = 0; r < 8; ++r) colNorm2 += double(chW[r] * chW[r]) * Wmat[r][k] * Wmat[r][k];
            double span = double(hi[k] - lo[k]);
            float wt = float(std::max(1e-6, colNorm2 * span * span));
            if (k < 4) bcW0[k] = wt; else bcW1[k - 4] = wt;
        }

        // -------------------------------------------------------------------
        // Submit 3 (SINGLE SUBMIT!):
        //   Pass 3 (Full GPU Mip Chain Downsample)
        //   + Pass 4 (All Mips BC7 Modes 4/5/6/7 Encode for P0 & P1)
        //   + CopyBufferToImage (All Mips -> dstP0 & dstP1)
        //   + Pass 5 (Hardware-BC7 9x9 Ridge Refit on Mip 0!)
        // -------------------------------------------------------------------
        // Pre-bind dsRidge to caller's dstP0View & dstP1View
        {
            VkDescriptorImageInfo iY0{VK_NULL_HANDLE, imgY0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iY1{VK_NULL_HANDLE, imgY1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iP0{sampLinearClamp, dstP0View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iP1{sampLinearClamp, dstP1View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo bR{bufRidge.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[5] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRidge, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRidge, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRidge, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iP0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRidge, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iP1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRidge, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bR, nullptr},
            };
            vkUpdateDescriptorSets(device, 5, w, 0, nullptr);
        }

        // Compute mip block layout in bufBc7Out
        struct MipSpan { int w0, h0, w1, h1; uint32_t blkOff0, blkCnt0, blkOff1, blkCnt1; };
        std::vector<MipSpan> spans(numMips);
        uint32_t curBlk = 0;
        for (int m = 0; m < numMips; ++m) {
            int mw0 = std::max(1, W0 >> m);
            int mh0 = std::max(1, H0 >> m);
            int mw1 = std::max(1, (W0 >> (m + divShift)));
            int mh1 = std::max(1, (H0 >> (m + divShift)));
            uint32_t c0 = uint32_t(((mw0 + 3) / 4) * ((mh0 + 3) / 4));
            uint32_t c1 = uint32_t(((mw1 + 3) / 4) * ((mh1 + 3) / 4));
            spans[m] = {mw0, mh0, mw1, mh1, curBlk, c0, curBlk + c0, c1};
            curBlk += c0 + c1;
        }
        const uint64_t totalBc7Bytes = uint64_t(curBlk) * 16ull;
        const size_t ridgeBytes = size_t(numWG) * 120 * sizeof(float);

        auto tp5 = std::chrono::steady_clock::now();
        prof_cpu_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
        {
            VkCommandBuffer cmd = begin_cmd();

            // Pass 3: Downsample imgLat0 & imgLat1 down to mip (numMips - 1 + divShift)
            int totalDownSteps = numMips - 1 + divShift;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDown);
            for (int m = 0; m < totalDownSteps; ++m) {
                int sw = std::max(1, W0 >> m);
                int sh = std::max(1, H0 >> m);
                int dw = std::max(1, W0 >> (m + 1));
                int dh = std::max(1, H0 >> (m + 1));
                int pc3[4] = {sw, sh, dw, dh};
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDown, 0, 1, &dsDown[m], 0, nullptr);
                vkCmdPushConstants(cmd, plDown, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3), pc3);
                vkCmdDispatch(cmd, uint32_t((dw + 15) / 16), uint32_t((dh + 15) / 16), 1);
                barrier_comp(cmd);
            }

            // Pass 4: Encode ALL mips of Plane 0 and Plane 1 to BC7!
            struct Bc7PC {
                int W, H;
                uint32_t outBlockOffset, pad0;
                float lo[4], invSpan[4], wch[4];
            };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeBc7);
            for (int m = 0; m < numMips; ++m) {
                const auto& sp = spans[m];
                // Plane 0 (mip m)
                {
                    Bc7PC pc{};
                    pc.W = sp.w0; pc.H = sp.h0; pc.outBlockOffset = sp.blkOff0;
                    for (int c = 0; c < 4; ++c) { pc.lo[c] = lo[c]; pc.invSpan[c] = invSpan[c]; pc.wch[c] = bcW0[c]; }
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plBc7, 0, 1, &dsBc7P0[m], 0, nullptr);
                    vkCmdPushConstants(cmd, plBc7, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    uint32_t bx = uint32_t((sp.w0 + 3) / 4), by = uint32_t((sp.h0 + 3) / 4);
                    vkCmdDispatch(cmd, (bx + 7) / 8, (by + 7) / 8, 1);
                }
                // Plane 1 (lat1 mip m + divShift)
                {
                    Bc7PC pc{};
                    pc.W = sp.w1; pc.H = sp.h1; pc.outBlockOffset = sp.blkOff1;
                    for (int c = 0; c < 4; ++c) { pc.lo[c] = lo[4 + c]; pc.invSpan[c] = invSpan[4 + c]; pc.wch[c] = bcW1[c]; }
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plBc7, 0, 1, &dsBc7P1[m + divShift], 0, nullptr);
                    vkCmdPushConstants(cmd, plBc7, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    uint32_t bx = uint32_t((sp.w1 + 3) / 4), by = uint32_t((sp.h1 + 3) / 4);
                    vkCmdDispatch(cmd, (bx + 7) / 8, (by + 7) / 8, 1);
                }
            }

            // Copy all encoded BC7 mips directly into dstP0 and dstP1!
            barrier_comp_to_xfer(cmd);
            barrier_img(cmd, dstP0, uint32_t(numMips), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier_img(cmd, dstP1, uint32_t(numMips), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);

            std::vector<VkBufferImageCopy> cp0(numMips), cp1(numMips);
            for (int m = 0; m < numMips; ++m) {
                cp0[m] = {};
                cp0[m].bufferOffset = VkDeviceSize(spans[m].blkOff0) * 16ull;
                cp0[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
                cp0[m].imageExtent = {uint32_t(spans[m].w0), uint32_t(spans[m].h0), 1};

                cp1[m] = {};
                cp1[m].bufferOffset = VkDeviceSize(spans[m].blkOff1) * 16ull;
                cp1[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
                cp1[m].imageExtent = {uint32_t(spans[m].w1), uint32_t(spans[m].h1), 1};
            }
            vkCmdCopyBufferToImage(cmd, bufBc7Out.buf, dstP0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cp0.size()), cp0.data());
            vkCmdCopyBufferToImage(cmd, bufBc7Out.buf, dstP1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cp1.size()), cp1.data());

            barrier_img(cmd, dstP0, uint32_t(numMips), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            barrier_img(cmd, dstP1, uint32_t(numMips), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

            // Pass 5: Hardware-BC7 9x9 Ridge Regression Refit directly on dstP0 & dstP1!
            int pc5[2] = {W0, H0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeRidge);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plRidge, 0, 1, &dsRidge, 0, nullptr);
            vkCmdPushConstants(cmd, plRidge, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc5), pc5);
            vkCmdDispatch(cmd, gx, gy, 1);

            barrier_comp_to_xfer(cmd);
            VkBufferCopy cpyR{0, 0, ridgeBytes};
            vkCmdCopyBuffer(cmd, bufRidge.buf, bufReadback.buf, 1, &cpyR);
            if (outAsset) {
                VkBufferCopy cpyB{0, (ridgeBytes + 15) & ~size_t(15), totalBc7Bytes};
                vkCmdCopyBuffer(cmd, bufBc7Out.buf, bufReadback.buf, 1, &cpyB);
            }
            end_submit_wait(cmd);
        }
        auto tp6 = std::chrono::steady_clock::now();
        prof_sub3_ms += std::chrono::duration<double, std::milli>(tp6 - tp5).count();

        // Solve exact fp64 9x9 ridge linear system on host (< 0.15 ms!)
        const int K = 9;
        std::vector<double> G(K * K, 0.0);
        std::vector<std::vector<double>> H(8, std::vector<double>(K, 0.0));
        {
            const float* rd = static_cast<const float*>(readbackPtr);
            double sumG[45]{}, sumH[72]{};
            for (uint32_t w = 0; w < numWG; ++w) {
                const float* row = rd + size_t(w) * 120;
                for (int i = 0; i < 45; ++i) sumG[i] += double(row[i]);
                for (int i = 0; i < 72; ++i) sumH[i] += double(row[45 + i]);
            }
            int k = 0;
            for (int i = 0; i < K; ++i)
                for (int j = i; j < K; ++j, ++k)
                    G[i * K + j] = G[j * K + i] = sumG[k] / double(n0);
            for (int i = 0; i < K; ++i) G[i * K + i] += 1e-6;
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < K; ++c)
                    H[r][c] = sumH[r * K + c] / double(n0);
        }
        for (int r = 0; r < 8; ++r) {
            std::vector<double> sol;
            if (solve_linear_system(K, G, H[r], sol)) {
                for (int c = 0; c < 4; ++c) { outM0[r][c] = float(sol[c]); outM1[r][c] = float(sol[4 + c]); }
                outBias[r] = float(sol[8]);
            } else {
                double br = mean[r];
                for (int c = 0; c < 8; ++c) {
                    double span = double(hi[c] - lo[c]);
                    br += Wmat[r][c] * double(lo[c]);
                    if (c < 4) outM0[r][c] = float(Wmat[r][c] * span);
                    else outM1[r][c - 4] = float(Wmat[r][c] * span);
                }
                outBias[r] = float(br);
            }
        }

        // Optional CPU asset export
        if (outAsset) {
            JtcDirectBC7Asset& a = *outAsset;
            a = {};
            a.cfg.name = (plane1_div == 1) ? "JTC-Direct-BC7(1x+1x)" :
                         (plane1_div == 2) ? "JTC-Direct-BC7(1x+1/2x)" : "JTC-Direct-BC7(1x+1/4x)";
            a.cfg.plane1_div = plane1_div;
            a.cfg.plane1_bc7 = true;
            a.cfg.plane0_bc5_pair = false;
            a.width = W0; a.height = H0;
            a.num_mips = numMips;
            std::memcpy(a.M0, outM0, sizeof(a.M0));
            std::memcpy(a.M1, outM1, sizeof(a.M1));
            std::memcpy(a.bias, outBias, sizeof(a.bias));
            a.mips.resize(numMips);
            const uint8_t* bcBase = static_cast<const uint8_t*>(readbackPtr) + ((ridgeBytes + 15) & ~size_t(15));
            for (int m = 0; m < numMips; ++m) {
                auto& md = a.mips[m];
                md.w0 = spans[m].w0; md.h0 = spans[m].h0;
                md.w1 = spans[m].w1; md.h1 = spans[m].h1;
                size_t sz0 = size_t(spans[m].blkCnt0) * 16;
                size_t sz1 = size_t(spans[m].blkCnt1) * 16;
                md.tex0.assign(bcBase + size_t(spans[m].blkOff0) * 16, bcBase + size_t(spans[m].blkOff0) * 16 + sz0);
                md.tex1.assign(bcBase + size_t(spans[m].blkOff1) * 16, bcBase + size_t(spans[m].blkOff1) * 16 + sz1);
            }
            a.total_vram_bytes = totalBc7Bytes + 512;
            a.total_bpp = double(a.total_vram_bytes * 8ull) / double(n0);
        }

        return totalBc7Bytes;
    }

    // Convenience helper: encode PBRTexture on GPU and return a full CPU JtcDirectBC7Asset!
    JtcDirectBC7Asset encode_to_asset(const PBRTexture& src, bool hasCh7, int plane1_div) {
        const int numMips = compute_num_mips(src.width, src.height, plane1_div);
        const int w1 = std::max(1, src.width / plane1_div);
        const int h1 = std::max(1, src.height / plane1_div);
        Img tmpP0 = create_img(uint32_t(src.width), uint32_t(src.height), VK_FORMAT_BC7_UNORM_BLOCK,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(numMips));
        Img tmpP1 = create_img(uint32_t(w1), uint32_t(h1), VK_FORMAT_BC7_UNORM_BLOCK,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(numMips));
        float M0[8][4], M1[8][4], bias[8];
        JtcDirectBC7Asset asset;
        encode_to_gpu_images(src, hasCh7, plane1_div, tmpP0.img, tmpP0.view, tmpP1.img, tmpP1.view, M0, M1, bias, &asset);
        destroy_img(tmpP0);
        destroy_img(tmpP1);
        return asset;
    }

private:
    struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; size_t size = 0; };
    struct Img { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; };
    struct alignas(16) ProjUData { float mean0[4], mean1[4], F0[8][4], F1[8][4]; };

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t qFamily = 0;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t capDim = 0, capMips = 0;
    bool initialized = false;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkSampler sampLinearClamp = VK_NULL_HANDLE;

    Img imgY0, imgY1, imgLat0, imgLat1;
    std::vector<VkImageView> lat0Views, lat1Views;
    Buf bufStats, bufRidge, bufQuant, bufProjU, bufBc7Out, bufStage, bufReadback;
    void* projUPtr = nullptr;
    void* stagePtr = nullptr;
    void* readbackPtr = nullptr;

    VkDescriptorSetLayout dslStats = VK_NULL_HANDLE, dslProj = VK_NULL_HANDLE, dslDown = VK_NULL_HANDLE, dslBc7 = VK_NULL_HANDLE, dslRidge = VK_NULL_HANDLE;
    VkPipelineLayout plStats = VK_NULL_HANDLE, plProj = VK_NULL_HANDLE, plDown = VK_NULL_HANDLE, plBc7 = VK_NULL_HANDLE, plRidge = VK_NULL_HANDLE;
    VkPipeline pipeStats = VK_NULL_HANDLE, pipeProj = VK_NULL_HANDLE, pipeDown = VK_NULL_HANDLE, pipeBc7 = VK_NULL_HANDLE, pipeRidge = VK_NULL_HANDLE;

    VkDescriptorSet dsStats = VK_NULL_HANDLE, dsProj = VK_NULL_HANDLE, dsRidge = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> dsDown, dsBc7P0, dsBc7P1;

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
        if (props & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
            VkMemoryPropertyFlags fb = props & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
                if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & fb) == fb) return i;
        }
        throw std::runtime_error("JtcDirectBC7GpuEncoder: no matching Vulkan memory type");
    }

    Buf create_buf(size_t sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) const {
        Buf b{}; b.size = sz;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = sz; ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &ci, nullptr, &b.buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, b.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, props);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(device, b.buf, b.mem, 0));
        return b;
    }

    void destroy_buf(Buf& b) const {
        if (b.buf) vkDestroyBuffer(device, b.buf, nullptr);
        if (b.mem) vkFreeMemory(device, b.mem, nullptr);
        b = {};
    }

    Img create_img(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, uint32_t mips) const {
        Img im{};
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = mips;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(device, &ci, nullptr, &im.img));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device, im.img, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &im.mem));
        VK_CHECK(vkBindImageMemory(device, im.img, im.mem, 0));

        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = im.img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &im.view));
        return im;
    }

    VkImageView create_mip_view(VkImage img, VkFormat fmt, uint32_t mip) const {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1};
        VkImageView v = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &v));
        return v;
    }

    void destroy_img(Img& im) const {
        if (im.view) vkDestroyImageView(device, im.view, nullptr);
        if (im.img) vkDestroyImage(device, im.img, nullptr);
        if (im.mem) vkFreeMemory(device, im.mem, nullptr);
        im = {};
    }

    VkCommandBuffer begin_cmd() const {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cmdPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        return cmd;
    }

    void end_submit_wait(VkCommandBuffer cmd) const {
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
    }

    static void barrier_img(VkCommandBuffer cmd, VkImage img, uint32_t mips,
                            VkImageLayout oldL, VkImageLayout newL,
                            VkAccessFlags srcA, VkAccessFlags dstA) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        b.srcAccessMask = srcA; b.dstAccessMask = dstA;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
    }

    static void barrier_comp(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    static void barrier_comp_to_xfer(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    VkDescriptorSet alloc_ds(VkDescriptorSetLayout dsl) const {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(device, &ai, &ds));
        return ds;
    }

    void make_pipe(const char* glsl, const char* name,
                   const std::vector<VkDescriptorSetLayoutBinding>& bnds,
                   uint32_t pcBytes,
                   VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) const {
        shaderc::Compiler comp;
        shaderc::CompileOptions opt;
        opt.SetOptimizationLevel(shaderc_optimization_level_performance);
        opt.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
        auto res = comp.CompileGlslToSpv(glsl, shaderc_glsl_compute_shader, name, opt);
        if (res.GetCompilationStatus() != shaderc_compilation_status_success) {
            throw std::runtime_error(std::string("GLSL compile error in ") + name + ":\n" + res.GetErrorMessage());
        }
        std::vector<uint32_t> spv(res.cbegin(), res.cend());

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4;
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &sm));

        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = uint32_t(bnds.size());
        dci.pBindings = bnds.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dci, nullptr, &dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        if (pcBytes > 0) { plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr; }
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pl));

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
        vkDestroyShaderModule(device, sm, nullptr);
    }
};

} // namespace jtc
