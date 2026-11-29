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
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace jtc {

// ---------------------------------------------------------------------------
// Pass 1: 8-channel Mean, Total Covariance & Multi-Scale High-Freq Covariances
//   statMode:
//     0 = covTot only                       (stride = 44  floats/WG)
//     1 = covTot + covHi2 (2x2 box resid)   (stride = 80  floats/WG)
//     2 = covTot + covHi4 (4x4 box resid)   (stride = 80  floats/WG)
//     3 = covTot + covHi2 + covHi4          (stride = 116 floats/WG, Adaptive RD)
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_STATS = R"GLSL(
#version 460
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba8) readonly uniform image2D imgY0;
layout(set = 0, binding = 1, rgba8) readonly uniform image2D imgY1;
layout(std430, set = 0, binding = 2) writeonly buffer StatsOut { vec4 outStats[]; };

layout(push_constant) uniform PC { int W, H, statMode, wgStrideV4, wgStep; } pc;

shared vec4 s_y0[256];
shared vec4 s_y1[256];
shared vec4 s_w[16][11];
shared vec4 s_b0[64];
shared vec4 s_b1[64];

void computeBox2Resid(bool inB, vec4 a, vec4 b, ivec2 tileOrig, out float yh[8]) {
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    if ((lx & 1u) == 0u && (ly & 1u) == 0u) {
        vec4 avg0 = vec4(0.0), avg1 = vec4(0.0);
        float cnt = 0.0;
        for (uint dy = 0u; dy < 2u; ++dy) {
            if (tileOrig.y + int(ly + dy) >= pc.H) continue;
            for (uint dx = 0u; dx < 2u; ++dx) {
                if (tileOrig.x + int(lx + dx) >= pc.W) continue;
                uint id = (ly + dy) * 16u + (lx + dx);
                avg0 += s_y0[id]; avg1 += s_y1[id]; cnt += 1.0;
            }
        }
        float invC = 1.0 / max(cnt, 1.0);
        uint bi = (ly >> 1u) * 8u + (lx >> 1u);
        s_b0[bi] = avg0 * invC;
        s_b1[bi] = avg1 * invC;
    }
    barrier();
    if (!inB) { for (int i = 0; i < 8; ++i) yh[i] = 0.0; return; }
    uint bi = (ly >> 1u) * 8u + (lx >> 1u);
    vec4 h0 = a - s_b0[bi];
    vec4 h1 = b - s_b1[bi];
    yh[0] = h0.x; yh[1] = h0.y; yh[2] = h0.z; yh[3] = h0.w;
    yh[4] = h1.x; yh[5] = h1.y; yh[6] = h1.z; yh[7] = h1.w;
}

void computeBox4Resid(bool inB, vec4 a, vec4 b, ivec2 tileOrig, out float yh[8]) {
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    if ((lx & 3u) == 0u && (ly & 3u) == 0u) {
        vec4 avg0 = vec4(0.0), avg1 = vec4(0.0);
        float cnt = 0.0;
        for (uint dy = 0u; dy < 4u; ++dy) {
            if (tileOrig.y + int(ly + dy) >= pc.H) continue;
            for (uint dx = 0u; dx < 4u; ++dx) {
                if (tileOrig.x + int(lx + dx) >= pc.W) continue;
                uint id = (ly + dy) * 16u + (lx + dx);
                avg0 += s_y0[id]; avg1 += s_y1[id]; cnt += 1.0;
            }
        }
        float invC = 1.0 / max(cnt, 1.0);
        uint bi = (ly >> 2u) * 4u + (lx >> 2u);
        s_b0[bi] = avg0 * invC;
        s_b1[bi] = avg1 * invC;
    }
    barrier();
    if (!inB) { for (int i = 0; i < 8; ++i) yh[i] = 0.0; return; }
    uint bi = (ly >> 2u) * 4u + (lx >> 2u);
    vec4 h0 = a - s_b0[bi];
    vec4 h1 = b - s_b1[bi];
    yh[0] = h0.x; yh[1] = h0.y; yh[2] = h0.z; yh[3] = h0.w;
    yh[4] = h1.x; yh[5] = h1.y; yh[6] = h1.z; yh[7] = h1.w;
}

void storeOuter9(float v[8], uint sg, uint tid, uint baseV4, uint offV4) {
    vec4 q0 = subgroupAdd(vec4(v[0]*v[0], v[0]*v[1], v[0]*v[2], v[0]*v[3]));
    vec4 q1 = subgroupAdd(vec4(v[0]*v[4], v[0]*v[5], v[0]*v[6], v[0]*v[7]));
    vec4 q2 = subgroupAdd(vec4(v[1]*v[1], v[1]*v[2], v[1]*v[3], v[1]*v[4]));
    vec4 q3 = subgroupAdd(vec4(v[1]*v[5], v[1]*v[6], v[1]*v[7], v[2]*v[2]));
    vec4 q4 = subgroupAdd(vec4(v[2]*v[3], v[2]*v[4], v[2]*v[5], v[2]*v[6]));
    vec4 q5 = subgroupAdd(vec4(v[2]*v[7], v[3]*v[3], v[3]*v[4], v[3]*v[5]));
    vec4 q6 = subgroupAdd(vec4(v[3]*v[6], v[3]*v[7], v[4]*v[4], v[4]*v[5]));
    vec4 q7 = subgroupAdd(vec4(v[4]*v[6], v[4]*v[7], v[5]*v[5], v[5]*v[6]));
    vec4 q8 = subgroupAdd(vec4(v[5]*v[7], v[6]*v[6], v[6]*v[7], v[7]*v[7]));
    if (subgroupElect()) {
        s_w[sg][0] = q0; s_w[sg][1] = q1; s_w[sg][2] = q2;
        s_w[sg][3] = q3; s_w[sg][4] = q4; s_w[sg][5] = q5;
        s_w[sg][6] = q6; s_w[sg][7] = q7; s_w[sg][8] = q8;
    }
    barrier();
    if (tid < 9u) {
        vec4 tot = vec4(0.0);
        for (uint s = 0u; s < gl_NumSubgroups; ++s) tot += s_w[s][tid];
        outStats[baseV4 + offV4 + tid] = tot;
    }
    barrier();
}

void main() {
    uint stepU = uint(pc.wgStep);
    uint h = gl_WorkGroupID.x * 374761393u ^ gl_WorkGroupID.y * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    uint bxLim = uint((pc.W + 15) >> 4);
    uint byLim = uint((pc.H + 15) >> 4);
    uint tx0 = gl_WorkGroupID.x * stepU;
    uint ty0 = gl_WorkGroupID.y * stepU;
    uint tx = tx0 + (h % min(stepU, bxLim - tx0));
    uint ty = ty0 + ((h >> 16u) % min(stepU, byLim - ty0));
    ivec2 tileOrig = ivec2(tx * 16u, ty * 16u);
    ivec2 px = tileOrig + ivec2(gl_LocalInvocationID.xy);
    uint tid = gl_LocalInvocationIndex;
    uint sg = gl_SubgroupID;
    bool inB = (px.x < pc.W && px.y < pc.H);
    vec4 a = inB ? imageLoad(imgY0, px) : vec4(0.0);
    vec4 b = inB ? imageLoad(imgY1, px) : vec4(0.0);
    s_y0[tid] = a;
    s_y1[tid] = b;
    barrier();

    float y[8];
    y[0] = a.x; y[1] = a.y; y[2] = a.z; y[3] = a.w;
    y[4] = b.x; y[5] = b.y; y[6] = b.z; y[7] = b.w;

    uint wgId = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint baseV4 = wgId * uint(pc.wgStrideV4);

    // 8 mean sums + 36 upper-triangle outer products in ONE barrier!
    vec4 m0 = subgroupAdd(a);
    vec4 m1 = subgroupAdd(b);
    vec4 q0 = subgroupAdd(vec4(y[0]*y[0], y[0]*y[1], y[0]*y[2], y[0]*y[3]));
    vec4 q1 = subgroupAdd(vec4(y[0]*y[4], y[0]*y[5], y[0]*y[6], y[0]*y[7]));
    vec4 q2 = subgroupAdd(vec4(y[1]*y[1], y[1]*y[2], y[1]*y[3], y[1]*y[4]));
    vec4 q3 = subgroupAdd(vec4(y[1]*y[5], y[1]*y[6], y[1]*y[7], y[2]*y[2]));
    vec4 q4 = subgroupAdd(vec4(y[2]*y[3], y[2]*y[4], y[2]*y[5], y[2]*y[6]));
    vec4 q5 = subgroupAdd(vec4(y[2]*y[7], y[3]*y[3], y[3]*y[4], y[3]*y[5]));
    vec4 q6 = subgroupAdd(vec4(y[3]*y[6], y[3]*y[7], y[4]*y[4], y[4]*y[5]));
    vec4 q7 = subgroupAdd(vec4(y[4]*y[6], y[4]*y[7], y[5]*y[5], y[5]*y[6]));
    vec4 q8 = subgroupAdd(vec4(y[5]*y[7], y[6]*y[6], y[6]*y[7], y[7]*y[7]));
    if (subgroupElect()) {
        s_w[sg][0] = m0; s_w[sg][1] = m1;
        s_w[sg][2] = q0; s_w[sg][3] = q1; s_w[sg][4] = q2;
        s_w[sg][5] = q3; s_w[sg][6] = q4; s_w[sg][7] = q5;
        s_w[sg][8] = q6; s_w[sg][9] = q7; s_w[sg][10] = q8;
    }
    barrier();
    if (tid < 11u) {
        vec4 tot = vec4(0.0);
        for (uint s = 0u; s < gl_NumSubgroups; ++s) tot += s_w[s][tid];
        outStats[baseV4 + tid] = tot;
    }
    barrier();

    uint nextV4 = 11u;
    if (pc.statMode == 1 || pc.statMode == 3) {
        float yh2[8];
        computeBox2Resid(inB, a, b, tileOrig, yh2);
        storeOuter9(yh2, sg, tid, baseV4, nextV4);
        nextV4 += 9u;
    }
    if (pc.statMode == 2 || pc.statMode == 3) {
        float yh4[8];
        computeBox4Resid(inB, a, b, tileOrig, yh4);
        storeOuter9(yh4, sg, tid, baseV4, nextV4);
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Utility Pass: Column-Parallel Kahan-Compensated GPU Reduction (numRows x strideV4 -> 1 x strideV4)
//   Replaces multi-MB PCIe readback + single-threaded CPU summation with < 480B GPU output!
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_REDUCE = R"GLSL(
#version 460
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly  buffer InBuf  { vec4 inData[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBuf { vec4 outData[]; };

layout(push_constant) uniform PC { uint numRows; uint strideV4; } pc;

shared vec4 s_w[16];

void main() {
    uint col = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationIndex;
    vec4 acc = vec4(0.0);
    vec4 comp = vec4(0.0);
    for (uint r = tid; r < pc.numRows; r += 256u) {
        vec4 y = inData[r * pc.strideV4 + col] - comp;
        vec4 t = acc + y;
        comp = (t - acc) - y;
        acc = t;
    }
    vec4 sgSum = subgroupAdd(acc);
    if (subgroupElect()) s_w[gl_SubgroupID] = sgSum;
    barrier();
    if (tid == 0u) {
        vec4 tot = vec4(0.0);
        for (uint s = 0u; s < gl_NumSubgroups; ++s) tot += s_w[s];
        outData[col] = tot;
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 1b (1x+1x only): 100% GPU Compute Exact 35-Partition Solver
//   256 threads in 1 workgroup (1 thread = 1 stratified jittered 4x4 block).
//   Reads imgY0/imgY1 directly in VRAM, computes exact 8x8 within-block
//   covariances, caches all C(8,3)=56 triple eigenvalues, scores all
//   C(8,4)=70 4-subsets in parallel, and writes the winning 4+4 channel
//   permutation (32 bytes) straight to GPU SSBO for Pass 2 (ZERO extra submit!).
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_PART35 = R"GLSL(
#version 460
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, rgba8) readonly uniform image2D imgY0;
layout(set = 0, binding = 1, rgba8) readonly uniform image2D imgY1;
layout(std140, set = 0, binding = 2) uniform ProjU {
    vec4 mean0;
    vec4 mean1;
    vec4 F0[8];
    vec4 F1[8];
    vec4 eigVar0;
    vec4 eigVar1;
};
layout(std430, set = 0, binding = 3) writeonly buffer PartOut {
    ivec4 perm0;
    ivec4 perm1;
};

layout(push_constant) uniform PC { int W, H, gxB, gyB; } pc;

const uint PART_SUB_IDX[70] = uint[70](
    0x3210u, 0x4210u, 0x4310u, 0x4320u, 0x4321u, 0x5210u, 0x5310u, 0x5320u,
    0x5321u, 0x5410u, 0x5420u, 0x5421u, 0x5430u, 0x5431u, 0x5432u, 0x6210u,
    0x6310u, 0x6320u, 0x6321u, 0x6410u, 0x6420u, 0x6421u, 0x6430u, 0x6431u,
    0x6432u, 0x6510u, 0x6520u, 0x6521u, 0x6530u, 0x6531u, 0x6532u, 0x6540u,
    0x6541u, 0x6542u, 0x6543u, 0x7210u, 0x7310u, 0x7320u, 0x7321u, 0x7410u,
    0x7420u, 0x7421u, 0x7430u, 0x7431u, 0x7432u, 0x7510u, 0x7520u, 0x7521u,
    0x7530u, 0x7531u, 0x7532u, 0x7540u, 0x7541u, 0x7542u, 0x7543u, 0x7610u,
    0x7620u, 0x7621u, 0x7630u, 0x7631u, 0x7632u, 0x7640u, 0x7641u, 0x7642u,
    0x7643u, 0x7650u, 0x7651u, 0x7652u, 0x7653u, 0x7654u
);
const uint PART_TRI_IDX[56] = uint[56](
    0x0210u, 0x0310u, 0x0320u, 0x0321u, 0x0410u, 0x0420u, 0x0421u, 0x0430u,
    0x0431u, 0x0432u, 0x0510u, 0x0520u, 0x0521u, 0x0530u, 0x0531u, 0x0532u,
    0x0540u, 0x0541u, 0x0542u, 0x0543u, 0x0610u, 0x0620u, 0x0621u, 0x0630u,
    0x0631u, 0x0632u, 0x0640u, 0x0641u, 0x0642u, 0x0643u, 0x0650u, 0x0651u,
    0x0652u, 0x0653u, 0x0654u, 0x0710u, 0x0720u, 0x0721u, 0x0730u, 0x0731u,
    0x0732u, 0x0740u, 0x0741u, 0x0742u, 0x0743u, 0x0750u, 0x0751u, 0x0752u,
    0x0753u, 0x0754u, 0x0760u, 0x0761u, 0x0762u, 0x0763u, 0x0764u, 0x0765u
);
const uint PART_SUB_TRIS[70] = uint[70](
    0x00010203u, 0x00040506u, 0x01040708u, 0x02050709u, 0x03060809u, 0x000A0B0Cu, 0x010A0D0Eu, 0x020B0D0Fu,
    0x030C0E0Fu, 0x040A1011u, 0x050B1012u, 0x060C1112u, 0x070D1013u, 0x080E1113u, 0x090F1213u, 0x00141516u,
    0x01141718u, 0x02151719u, 0x03161819u, 0x04141A1Bu, 0x05151A1Cu, 0x06161B1Cu, 0x07171A1Du, 0x08181B1Du,
    0x09191C1Du, 0x0A141E1Fu, 0x0B151E20u, 0x0C161F20u, 0x0D171E21u, 0x0E181F21u, 0x0F192021u, 0x101A1E22u,
    0x111B1F22u, 0x121C2022u, 0x131D2122u, 0x00232425u, 0x01232627u, 0x02242628u, 0x03252728u, 0x0423292Au,
    0x0524292Bu, 0x06252A2Bu, 0x0726292Cu, 0x08272A2Cu, 0x09282B2Cu, 0x0A232D2Eu, 0x0B242D2Fu, 0x0C252E2Fu,
    0x0D262D30u, 0x0E272E30u, 0x0F282F30u, 0x10292D31u, 0x112A2E31u, 0x122B2F31u, 0x132C3031u, 0x14233233u,
    0x15243234u, 0x16253334u, 0x17263235u, 0x18273335u, 0x19283435u, 0x1A293236u, 0x1B2A3336u, 0x1C2B3436u,
    0x1D2C3536u, 0x1E2D3237u, 0x1F2E3337u, 0x202F3437u, 0x21303537u, 0x22313637u
);

shared float s_red[256];
shared float s_span2[8];
shared float s_subSc[70];

float lmax4(mat4 C) {
    float tr = C[0][0] + C[1][1] + C[2][2] + C[3][3];
    if (tr <= 1e-12) return 0.0;
    int bc = 0; float bv = C[0][0];
    if (C[1][1] > bv) { bv = C[1][1]; bc = 1; }
    if (C[2][2] > bv) { bv = C[2][2]; bc = 2; }
    if (C[3][3] > bv) { bc = 3; }
    vec4 v = vec4(0.0); v[bc] = 1.0;
    for (int it = 0; it < 5; ++it) {
        vec4 w = C * v;
        float n2 = dot(w, w);
        if (n2 <= 1e-24) break;
        v = w * inversesqrt(n2);
    }
    return clamp(dot(v, C * v), 0.0, tr);
}

float lmax3(mat3 C) {
    float tr = C[0][0] + C[1][1] + C[2][2];
    if (tr <= 1e-12) return 0.0;
    int bc = 0; float bv = C[0][0];
    if (C[1][1] > bv) { bv = C[1][1]; bc = 1; }
    if (C[2][2] > bv) { bc = 2; }
    vec3 v = vec3(0.0); v[bc] = 1.0;
    for (int it = 0; it < 4; ++it) {
        vec3 w = C * v;
        float n2 = dot(w, w);
        if (n2 <= 1e-24) break;
        v = w * inversesqrt(n2);
    }
    return clamp(dot(v, C * v), 0.0, tr);
}

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint nBlks = uint(pc.gxB * pc.gyB);
    bool activeT = (tid < nBlks);

    float lo[8], hi[8];
    float C[8][8];
    for (int k = 0; k < 8; ++k) {
        lo[k] = 1e30; hi[k] = -1e30;
        for (int c = 0; c < 8; ++c) C[k][c] = 0.0;
    }

    if (activeT) {
        int gxi = int(tid % uint(pc.gxB));
        int gyi = int(tid / uint(pc.gxB));
        int bxN = pc.W >> 2;
        int byN = pc.H >> 2;
        int bx0 = (gxi * bxN) / pc.gxB;
        int bx1 = max(bx0 + 1, ((gxi + 1) * bxN) / pc.gxB);
        int by0 = (gyi * byN) / pc.gyB;
        int by1 = max(by0 + 1, ((gyi + 1) * byN) / pc.gyB);
        uint h = uint(gxi) * 374761393u ^ uint(gyi) * 668265263u;
        h = (h ^ (h >> 13u)) * 1274126177u;
        int bx = bx0 + int(h % uint(bx1 - bx0));
        int by = by0 + int((h >> 16u) % uint(by1 - by0));

        float bz[16][8];
        float bm[8];
        for (int k = 0; k < 8; ++k) bm[k] = 0.0;
        for (int dy = 0; dy < 4; ++dy) {
            for (int dx = 0; dx < 4; ++dx) {
                ivec2 px = ivec2(bx * 4 + dx, by * 4 + dy);
                vec4 c0 = imageLoad(imgY0, px) - mean0;
                vec4 c1 = imageLoad(imgY1, px) - mean1;
                int ti = dy * 4 + dx;
                for (int k = 0; k < 8; ++k) {
                    float s = dot(F0[k], c0) + dot(F1[k], c1);
                    bz[ti][k] = s;
                    bm[k] += s;
                    lo[k] = min(lo[k], s);
                    hi[k] = max(hi[k], s);
                }
            }
        }
        for (int k = 0; k < 8; ++k) bm[k] *= (1.0 / 16.0);
        for (int ti = 0; ti < 16; ++ti) {
            float d[8];
            for (int k = 0; k < 8; ++k) d[k] = bz[ti][k] - bm[k];
            for (int r = 0; r < 8; ++r)
                for (int c = r; c < 8; ++c) C[r][c] += d[r] * d[c];
        }
        for (int r = 0; r < 8; ++r)
            for (int c = r; c < 8; ++c) {
                float v = C[r][c] * (1.0 / 16.0);
                C[r][c] = v; C[c][r] = v;
            }
    }

    // Reduce global min/max span across all active blocks -> s_span2[8]
    float eigV[8] = float[8](eigVar0.x, eigVar0.y, eigVar0.z, eigVar0.w,
                             eigVar1.x, eigVar1.y, eigVar1.z, eigVar1.w);
    for (int k = 0; k < 8; ++k) {
        s_red[tid] = lo[k];
        barrier();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] = min(s_red[tid], s_red[tid + s]);
            barrier();
        }
        float gLo = s_red[0];
        barrier();
        s_red[tid] = hi[k];
        barrier();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] = max(s_red[tid], s_red[tid + s]);
            barrier();
        }
        if (tid == 0u) {
            float sp = s_red[0] - gLo;
            s_span2[k] = (eigV[k] <= 1e-12) ? 0.0 : max(sp * sp, 16.0 * eigV[k]);
        }
        barrier();
    }

    // Cache all C(8,3)=56 triple eigenvalues for this thread's block
    float triLm3[56], triRes3[56];
    if (activeT) {
        for (int ti = 0; ti < 56; ++ti) {
            uint pk = PART_TRI_IDX[ti];
            int i0 = int(pk & 15u);
            int i1 = int((pk >> 4u) & 15u);
            int i2 = int((pk >> 8u) & 15u);
            mat3 C3 = mat3(
                C[i0][i0], C[i1][i0], C[i2][i0],
                C[i0][i1], C[i1][i1], C[i2][i1],
                C[i0][i2], C[i1][i2], C[i2][i2]
            );
            float tr3 = C3[0][0] + C3[1][1] + C3[2][2];
            float lm3 = lmax3(C3);
            triLm3[ti] = lm3;
            triRes3[ti] = max(0.0, tr3 - lm3);
        }
    }

    // Score all C(8,4)=70 subsets in parallel across 256 threads + tree-reduce to s_subSc[70]
    for (int si = 0; si < 70; ++si) {
        float val = 0.0;
        if (activeT) {
            uint pk = PART_SUB_IDX[si];
            int i0 = int(pk & 15u);
            int i1 = int((pk >> 4u) & 15u);
            int i2 = int((pk >> 8u) & 15u);
            int i3 = int((pk >> 12u) & 15u);
            float s2sum = s_span2[i0] + s_span2[i1] + s_span2[i2] + s_span2[i3];
            bool subRgbOnly = (s_span2[i3] <= 1e-12);
            float eq6 = 1.5e-5 * s2sum;
            float eq5 = 1.5e-5 * s2sum;
            float eq4 = 2.0e-4 * s2sum;
            float eq7 = (subRgbOnly ? 2.0e-5 : 1.0e-4) * s2sum;
            float m7Idx = subRgbOnly ? 0.015 : 0.045;

            mat4 C4 = mat4(
                C[i0][i0], C[i1][i0], C[i2][i0], C[i3][i0],
                C[i0][i1], C[i1][i1], C[i2][i1], C[i3][i1],
                C[i0][i2], C[i1][i2], C[i2][i2], C[i3][i2],
                C[i0][i3], C[i1][i3], C[i2][i3], C[i3][i3]
            );
            float tr4 = C4[0][0] + C4[1][1] + C4[2][2] + C4[3][3];
            float lm4 = lmax4(C4);
            float res4 = max(0.0, tr4 - lm4);
            float eBest = min(res4 + 0.003 * lm4 + eq6, 0.45 * res4 + m7Idx * lm4 + eq7);

            uint tp = PART_SUB_TRIS[si];
            for (int rot = 0; rot < 4; ++rot) {
                uint ti = (tp >> uint(rot * 8)) & 255u;
                float lm3 = triLm3[ti];
                float res3 = triRes3[ti];
                float vA = C4[rot][rot];
                float e5 = res3 + 0.045 * (lm3 + vA) + eq5;
                float e4 = res3 + min(0.045 * lm3 + 0.012 * vA, 0.012 * lm3 + 0.045 * vA) + eq4;
                eBest = min(eBest, min(e5, e4));
            }
            val = eBest;
        }
        s_red[tid] = val;
        barrier();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            barrier();
        }
        if (tid == 0u) s_subSc[si] = s_red[0];
        barrier();
    }

    // Thread 0 picks best of all 35 palindromic complementary pairs (si, 69 - si)
    if (tid == 0u) {
        int bestSi = 0;
        float bestSc = 1e30;
        for (int si = 0; si < 35; ++si) {
            float sc = s_subSc[si] + s_subSc[69 - si];
            if (sc < bestSc) { bestSc = sc; bestSi = si; }
        }
        uint pk0 = PART_SUB_IDX[bestSi];
        uint pk1 = PART_SUB_IDX[69 - bestSi];
        perm0 = ivec4(int(pk0 & 15u), int((pk0 >> 4u) & 15u), int((pk0 >> 8u) & 15u), int((pk0 >> 12u) & 15u));
        perm1 = ivec4(int(pk1 & 15u), int((pk1 >> 4u) & 15u), int((pk1 >> 8u) & 15u), int((pk1 >> 12u) & 15u));
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 2: Full-Rank 8x8 KLT Projection + Strided Sample Export for [lo, hi]
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_PROJECT = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba8) readonly uniform image2D imgY0;
layout(set = 0, binding = 1, rgba8) readonly uniform image2D imgY1;
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D imgLat0;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D imgLat1;
layout(std140, set = 0, binding = 4) uniform ProjU {
    vec4 mean0;
    vec4 mean1;
    vec4 F0[8]; // F[k][0..3]
    vec4 F1[8]; // F[k][4..7]
    vec4 eigVar0;
    vec4 eigVar1;
};
layout(std430, set = 0, binding = 5) writeonly buffer QuantSamples {
    vec4 qSamples[]; // 2 vec4s per sampled pixel: [2*i] = z0..3, [2*i+1] = z4..7
};
layout(std430, set = 0, binding = 6) readonly buffer PartIn {
    ivec4 perm0;
    ivec4 perm1;
};

layout(push_constant) uniform PC { int W, H, stride, sampW, usePart; } pc;

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;

    vec4 c0 = imageLoad(imgY0, px) - mean0;
    vec4 c1 = imageLoad(imgY1, px) - mean1;

    float z[8];
    for (int k = 0; k < 8; ++k) z[k] = dot(F0[k], c0) + dot(F1[k], c1);

    vec4 z0 = (pc.usePart != 0)
        ? vec4(z[perm0.x], z[perm0.y], z[perm0.z], z[perm0.w])
        : vec4(z[0], z[1], z[2], z[3]);
    vec4 z1 = (pc.usePart != 0)
        ? vec4(z[perm1.x], z[perm1.y], z[perm1.z], z[perm1.w])
        : vec4(z[4], z[5], z[6], z[7]);

    imageStore(imgLat0, px, z0);
    imageStore(imgLat1, px, z1);

    int sx = px.x / pc.stride;
    int sy = px.y / pc.stride;
    uint h = uint(sx) * 73856093u ^ uint(sy) * 19349663u ^ 0x9e3779b9u;
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
    int cellW = min(pc.stride, pc.W - sx * pc.stride);
    int cellH = min(pc.stride, pc.H - sy * pc.stride);
    int ox = int(h % uint(cellW));
    int oy = int((h >> 16) % uint(cellH));
    if (px.x == sx * pc.stride + ox && px.y == sy * pc.stride + oy) {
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

layout(push_constant) uniform PC { int srcW, srcH, dstW, dstH, skipP1; } pc;

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.dstW || px.y >= pc.dstH) return;

    ivec2 p00 = min(px * 2, ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p10 = min(px * 2 + ivec2(1, 0), ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p01 = min(px * 2 + ivec2(0, 1), ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p11 = min(px * 2 + ivec2(1, 1), ivec2(pc.srcW - 1, pc.srcH - 1));

    vec4 a0 = 0.25 * (imageLoad(srcLat0, p00) + imageLoad(srcLat0, p10) + imageLoad(srcLat0, p01) + imageLoad(srcLat0, p11));
    imageStore(dstLat0, px, a0);
    if (pc.skipP1 == 0) {
        vec4 a1 = 0.25 * (imageLoad(srcLat1, p00) + imageLoad(srcLat1, p10) + imageLoad(srcLat1, p01) + imageLoad(srcLat1, p11));
        imageStore(dstLat1, px, a1);
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 3-Toksvig Init & Downsample: Exact Telescoping Normal-Variance-to-Roughness
//   Mip Filtering in Latent Space (prevents distant specular collapse on micro-grain!)
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_TOK_INIT = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba8) readonly uniform image2D imgY0;
layout(set = 0, binding = 1, rgba8) readonly uniform image2D imgY1;
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D dstTok0;

layout(push_constant) uniform PC { int W, H; } pc;

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;
    vec4 y0 = imageLoad(imgY0, px);
    vec4 y1 = imageLoad(imgY1, px);
    float nx = y0.a * 2.0 - 1.0;
    float ny = y1.r * 2.0 - 1.0;
    float nz = sqrt(max(0.0, 1.0 - nx * nx - ny * ny));
    imageStore(dstTok0, px, vec4(nx, ny, nz, y1.g));
}
)GLSL";

inline const char* SHADER_DIR_ENC_DOWNSAMPLE_TOK = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D srcLat0;
layout(set = 0, binding = 1, rgba16f) readonly uniform image2D srcLat1;
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D dstLat0;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D dstLat1;
layout(set = 0, binding = 4, rgba16f) readonly uniform image2D srcTok;
layout(set = 0, binding = 5, rgba16f) writeonly uniform image2D dstTok;

layout(push_constant) uniform PC {
    int srcW, srcH, dstW, dstH;
    int skipP1, pad0, pad1, pad2;
    vec4 fCol5P0;
    vec4 fCol5P1;
} pc;

float tokRough(vec4 t) {
    float L = clamp(length(t.xyz), 0.05, 1.0);
    float varN = clamp((1.0 - L) / max(L, 0.25), 0.0, 1.0);
    return clamp(sqrt(t.w * t.w + 0.55 * varN), 0.0, 1.0);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.dstW || px.y >= pc.dstH) return;

    ivec2 p00 = min(px * 2, ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p10 = min(px * 2 + ivec2(1, 0), ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p01 = min(px * 2 + ivec2(0, 1), ivec2(pc.srcW - 1, pc.srcH - 1));
    ivec2 p11 = min(px * 2 + ivec2(1, 1), ivec2(pc.srcW - 1, pc.srcH - 1));

    vec4 t00 = imageLoad(srcTok, p00);
    vec4 t10 = imageLoad(srcTok, p10);
    vec4 t01 = imageLoad(srcTok, p01);
    vec4 t11 = imageLoad(srcTok, p11);
    vec4 tAvg = 0.25 * (t00 + t10 + t01 + t11);
    imageStore(dstTok, px, tAvg);

    float prevR = 0.25 * (tokRough(t00) + tokRough(t10) + tokRough(t01) + tokRough(t11));
    float newR  = tokRough(tAvg);
    float dR    = newR - prevR;

    vec4 a0 = 0.25 * (imageLoad(srcLat0, p00) + imageLoad(srcLat0, p10) + imageLoad(srcLat0, p01) + imageLoad(srcLat0, p11));
    imageStore(dstLat0, px, a0 + pc.fCol5P0 * dR);
    if (pc.skipP1 == 0) {
        vec4 a1 = 0.25 * (imageLoad(srcLat1, p00) + imageLoad(srcLat1, p10) + imageLoad(srcLat1, p01) + imageLoad(srcLat1, p11));
        imageStore(dstLat1, px, a1 + pc.fCol5P1 * dR);
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 4: Hardware-Exact Weighted BC7 Modes 1, 3, 4, 5, 6, 7 Compute Encoder
//   - Zero-spill register layout: packHalf2x16 ptsH[16] + bit-packed indices!
//   - Instant fast-path for constant/flat blocks, Mode 6 residual rotation pruning,
//     smart Mode 4 gating, bit-scan (findLSB) 64-partition Mode 7 / Mode 1 / Mode 3!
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

const float INV_N[17] = float[17](
    1.0, 1.0, 0.5, 1.0/3.0, 0.25, 0.2, 1.0/6.0, 1.0/7.0, 0.125,
    1.0/9.0, 0.1, 1.0/11.0, 1.0/12.0, 1.0/13.0, 1.0/14.0, 1.0/15.0, 0.0625
);
const float INV_N0N1[17] = float[17](
    0.0, 16.0/15.0, 16.0/28.0, 16.0/39.0, 16.0/48.0, 16.0/55.0, 16.0/60.0, 16.0/63.0, 16.0/64.0,
    16.0/63.0, 16.0/60.0, 16.0/55.0, 16.0/48.0, 16.0/39.0, 16.0/28.0, 16.0/15.0, 0.0
);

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

const float BC7_W2F[4]  = float[4](0.0, 21.0/64.0, 43.0/64.0, 1.0);
const float BC7_W3F[8]  = float[8](0.0, 9.0/64.0, 18.0/64.0, 27.0/64.0, 37.0/64.0, 46.0/64.0, 55.0/64.0, 1.0);
const float BC7_W4F[16] = float[16](
    0.0, 4.0/64.0, 9.0/64.0, 13.0/64.0, 17.0/64.0, 21.0/64.0, 26.0/64.0, 30.0/64.0,
    34.0/64.0, 38.0/64.0, 43.0/64.0, 47.0/64.0, 51.0/64.0, 55.0/64.0, 60.0/64.0, 1.0
);

ivec4 bc7Interp4(ivec4 e0, ivec4 e1, int w) { return ((64 - w) * e0 + w * e1 + 32) >> 6; }
ivec3 bc7Interp3(ivec3 e0, ivec3 e1, int w) { return ((64 - w) * e0 + w * e1 + 32) >> 6; }
int   bc7Interp1(int   e0, int   e1, int w) { return ((64 - w) * e0 + w * e1 + 32) >> 6; }

int   roundClamp(float v, int hi)  { return clamp(int(floor(v + 0.5)), 0, hi); }
ivec3 roundClamp3(vec3 v, int hi)  { return clamp(ivec3(floor(v + 0.5)), ivec3(0), ivec3(hi)); }
ivec4 roundClamp4(vec4 v, int hi)  { return clamp(ivec4(floor(v + 0.5)), ivec4(0), ivec4(hi)); }

vec4 rotatePx(vec4 p, int rot) {
    if (rot == 1) return vec4(p.w, p.y, p.z, p.x);
    if (rot == 2) return vec4(p.x, p.w, p.z, p.y);
    if (rot == 3) return vec4(p.x, p.y, p.w, p.z);
    return p;
}

// Minimum Hamming-distance Hamiltonian walk over the 32 primary 2-subset partitions (72 flips vs 466 naive = 6.5x fewer ops!)
// Packed: bits 0..15 = subset mask (exact or complement of BC7_PART2[p]), bits 16..21 = part p, bits 24..28 = popcount(mask)
const uint BC7_P2_WALK32[32] = uint[32](
    0x04021111u, 0x04050113u, 0x03090013u, 0x040C0017u, 0x06060137u, 0x08031337u, 0x08003333u, 0x08177331u,
    0x06157310u, 0x04193110u, 0x03163100u, 0x04127100u, 0x040FF000u, 0x040BE800u, 0x0308C800u, 0x0404C880u,
    0x0607EC80u, 0x080AFE80u, 0x080DFF00u, 0x0810F710u, 0x0A13F731u, 0x0C017777u, 0x0C18F773u, 0x0D14FF73u,
    0x0C11FF71u, 0x0C0EFFF0u, 0x081D0FF0u, 0x081C17E8u, 0x081B366Cu, 0x081A6666u, 0x081FC663u, 0x081E8E71u
);

// Zero-spill, zero-bank-conflict shared memory storage for 16 FP16x4 texels per thread (8 KB total!)
shared uint s_ptLo[16][64];
shared uint s_ptHi[16][64];

vec4 loadPt(uint i, uint tid) { return vec4(unpackHalf2x16(s_ptLo[i][tid]), unpackHalf2x16(s_ptHi[i][tid])); }

uint getIdx4(uvec2 pk, uint i) { return (pk[i >> 3u] >> ((i & 7u) * 4u)) & 15u; }
uint getIdx3(uvec2 pk, uint i) { return (i < 10u) ? ((pk.x >> (i * 3u)) & 7u) : ((pk.y >> ((i - 10u) * 3u)) & 7u); }
void setIdx3(inout uvec2 pk, uint i, uint v) {
    if (i < 10u) pk.x = (pk.x & ~(7u << (i * 3u))) | (v << (i * 3u));
    else         pk.y = (pk.y & ~(7u << ((i - 10u) * 3u))) | (v << ((i - 10u) * 3u));
}

void main() {
    int bxCount = (pc.W + 3) >> 2;
    int byCount = (pc.H + 3) >> 2;
    ivec2 bid = ivec2(gl_GlobalInvocationID.xy);
    if (bid.x >= bxCount || bid.y >= byCount) return;

    uint tid = gl_LocalInvocationIndex;
    uint outIdx = pc.outBlockOffset + uint(bid.y * bxCount + bid.x);

    vec4 pMin = vec4(1e30), pMax = vec4(-1e30), totSum = vec4(0.0);
    vec4 pt0 = vec4(0.0);
    mat4 blkCov = mat4(0.0);
    for (int ly = 0; ly < 4; ++ly) {
        int py = min(pc.H - 1, bid.y * 4 + ly);
        for (int lx = 0; lx < 4; ++lx) {
            int px = min(pc.W - 1, bid.x * 4 + lx);
            vec4 z = imageLoad(srcLat, ivec2(px, py));
            vec4 pt = clamp((z - pc.lo) * pc.invSpan, 0.0, 1.0) * 255.0;
            uint idx = uint(ly * 4 + lx);
            s_ptLo[idx][tid] = packHalf2x16(pt.xy);
            s_ptHi[idx][tid] = packHalf2x16(pt.zw);
            if (idx == 0u) pt0 = pt;
            vec4 d0 = pt - pt0;
            blkCov[0] += d0 * d0.x; blkCov[1] += d0 * d0.y;
            blkCov[2] += d0 * d0.z; blkCov[3] += d0 * d0.w;
            pMin = min(pMin, pt);
            pMax = max(pMax, pt);
            totSum += pt;
        }
    }

    // Scale-invariant channel weight normalization (sum(wch) == 4.0) so error gates are
    // strictly calibrated in dB across all materials (e.g. bestErr=8 -> 57.2 dB, 24 -> 52.4 dB)!
    vec4 wch = pc.wch;
    float wSum = wch.x + wch.y + wch.z + wch.w;
    wch *= (wSum > 1e-12) ? (4.0 / wSum) : 1.0;
    vec4 rng4 = pMax - pMin;

    // Instant fast-path for constant/flat blocks (zero covariance, zero LS, zero mode search!)
    if (dot(wch, rng4 * rng4) <= 1e-4) {
        vec4 avg = totSum * 0.0625;
        ivec4 q0c0 = roundClamp4(avg * 0.5, 127);
        ivec4 q0c1 = roundClamp4((avg - 1.0) * 0.5, 127);
        vec4 d0 = vec4((q0c0 << 1)) - avg;
        vec4 d1 = vec4((q0c1 << 1) | 1) - avg;
        int p = (dot(wch, d1 * d1) < dot(wch, d0 * d0)) ? 1 : 0;
        ivec4 q = (p != 0) ? q0c1 : q0c0;
        BW128 bw = BW128(uvec4(0u), 0u);
        bwPut(bw, 1u << 6u, 7u);
        for (int c = 0; c < 4; ++c) { bwPut(bw, uint(q[c]), 7u); bwPut(bw, uint(q[c]), 7u); }
        bwPut(bw, uint(p), 1u); bwPut(bw, uint(p), 1u);
        outBlocks[outIdx] = bw.d;
        return;
    }

    vec4 sqrtW = sqrt(max(wch, vec4(0.0)));
    vec4 invS = vec4(
        wch.x > 1e-8 ? 1.0 / sqrtW.x : 0.0,
        wch.y > 1e-8 ? 1.0 / sqrtW.y : 0.0,
        wch.z > 1e-8 ? 1.0 / sqrtW.z : 0.0,
        wch.w > 1e-8 ? 1.0 / sqrtW.w : 0.0
    );

    float bestErr = 1e30;
    uvec4 bestBlk = uvec4(0u);
    vec4 blkMean = totSum * 0.0625;
    // Exact centered & weighted 4x4 covariance in-place (ZERO extra mat4 registers, ZERO loadPt loop!)
    vec4 dm0 = blkMean - pt0;
    blkCov[0] = (blkCov[0] - 16.0 * dm0 * dm0.x) * (sqrtW * sqrtW.x);
    blkCov[1] = (blkCov[1] - 16.0 * dm0 * dm0.y) * (sqrtW * sqrtW.y);
    blkCov[2] = (blkCov[2] - 16.0 * dm0 * dm0.z) * (sqrtW * sqrtW.z);
    blkCov[3] = (blkCov[3] - 16.0 * dm0 * dm0.w) * (sqrtW * sqrtW.w);

    // =========================================================================
    // Candidate 1: Mode 6 (1-subset 4D line, 7+p endpoints, 4-bit indices)
    //   Fused 0-load blkCov, 1-step LS, 2-neighbor index search, early p-bit exit!
    // =========================================================================
    {
        int bc = 0; float bv = blkCov[0][0];
        if (blkCov[1][1] > bv) { bv = blkCov[1][1]; bc = 1; }
        if (blkCov[2][2] > bv) { bv = blkCov[2][2]; bc = 2; }
        if (blkCov[3][3] > bv) { bc = 3; }
        vec4 axis = vec4(0.0); axis[bc] = 1.0;
        for (int it = 0; it < 3; ++it) {
            vec4 nxt = blkCov * axis;
            float n2 = dot(nxt, nxt);
            if (n2 < 1e-12) break;
            axis = nxt * inversesqrt(n2);
        }
        float tMin = 1e30, tMax = -1e30;
        for (uint i = 0u; i < 16u; ++i) {
            float t = dot((loadPt(i, tid) - blkMean) * sqrtW, axis);
            tMin = min(tMin, t); tMax = max(tMax, t);
        }
        vec4 f0 = clamp(blkMean + tMin * axis * invS, 0.0, 255.0);
        vec4 f1 = clamp(blkMean + tMax * axis * invS, 0.0, 255.0);

        {
            vec4 dir = f1 - f0;
            float den = dot(dir * dir, wch);
            float invD = (den > 1e-6) ? (15.0 / den) : 0.0;
            float a00 = 0.0, a01 = 0.0, a11 = 0.0;
            vec4 b0 = vec4(0.0), b1 = vec4(0.0);
            for (uint i = 0u; i < 16u; ++i) {
                vec4 pt = loadPt(i, tid);
                int bk = (invD > 0.0) ? clamp(int(round(dot((pt - f0) * dir, wch) * invD)), 0, 15) : 0;
                float w1 = BC7_W4F[bk];
                float w0 = 1.0 - w1;
                a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
                b0 += w0 * pt; b1 += w1 * pt;
            }
            float det = a00 * a11 - a01 * a01;
            if (det > 1e-5) {
                float invDet = 1.0 / det;
                f0 = clamp((a11 * b0 - a01 * b1) * invDet, 0.0, 255.0);
                f1 = clamp((a00 * b1 - a01 * b0) * invDet, 0.0, 255.0);
            }
        }

        // Direct nearest p-bit selection + bit-exact FP32 FMA interp (ZERO I2F conversions, ZERO 4-way search!)
        ivec4 q0_0 = roundClamp4(f0 * 0.5, 127), q0_1 = roundClamp4((f0 - 1.0) * 0.5, 127);
        ivec4 q1_0 = roundClamp4(f1 * 0.5, 127), q1_1 = roundClamp4((f1 - 1.0) * 0.5, 127);
        vec4 d00 = vec4(q0_0 << 1) - f0, d01 = vec4((q0_1 << 1) | 1) - f0;
        vec4 d10 = vec4(q1_0 << 1) - f1, d11 = vec4((q1_1 << 1) | 1) - f1;
        int p0 = (dot(wch, d01 * d01) < dot(wch, d00 * d00)) ? 1 : 0;
        int p1 = (dot(wch, d11 * d11) < dot(wch, d10 * d10)) ? 1 : 0;
        ivec4 q0 = (p0 != 0) ? q0_1 : q0_0;
        ivec4 q1 = (p1 != 0) ? q1_1 : q1_0;
        vec4 fe0 = vec4((q0 << 1) | p0);
        vec4 dir = vec4((q1 << 1) | p1) - fe0;
        float den = dot(dir * dir, wch);
        float invD = (den > 1e-6) ? (15.0 / den) : 0.0;
        float err6 = 0.0;
        uvec2 bestIdx = uvec2(0u);
        for (uint i = 0u; i < 16u; ++i) {
            vec4 pt = loadPt(i, tid);
            float ft = (invD > 0.0) ? (dot((pt - fe0) * dir, wch) * invD) : 0.0;
            int k0 = clamp(int(round(ft)), 0, 15);
            vec4 d0 = pt - floor(fe0 + dir * BC7_W4F[k0] + 0.5);
            float be = dot(wch, d0 * d0);
            int bk = k0;
            int k1 = clamp(k0 + ((ft >= float(k0)) ? 1 : -1), 0, 15);
            if (k1 != k0) {
                vec4 d1 = pt - floor(fe0 + dir * BC7_W4F[k1] + 0.5);
                float e1 = dot(wch, d1 * d1);
                if (e1 < be) { be = e1; bk = k1; }
            }
            bestIdx[i >> 3u] |= uint(bk) << ((i & 7u) * 4u);
            err6 += be;
        }
        bool flip = (getIdx4(bestIdx, 0u) >= 8u);
        if (flip) { ivec4 tq = q0; q0 = q1; q1 = tq; int tp = p0; p0 = p1; p1 = tp; }
        BW128 bw = BW128(uvec4(0u), 0u);
        bwPut(bw, 1u << 6u, 7u);
        for (int c = 0; c < 4; ++c) { bwPut(bw, uint(q0[c]), 7u); bwPut(bw, uint(q1[c]), 7u); }
        bwPut(bw, uint(p0), 1u); bwPut(bw, uint(p1), 1u);
        for (uint i = 0u; i < 16u; ++i) {
            uint id = getIdx4(bestIdx, i);
            if (flip) id = 15u - id;
            bwPut(bw, id, i == 0u ? 3u : 4u);
        }
        bestErr = err6;
        bestBlk = bw.d;
        if (bestErr < 8.0) {
            outBlocks[outIdx] = bestBlk;
            return;
        }
    }

    float maxRgbW = max(max(wch.x, wch.y), wch.z);
    bool rgbOnly = (wch.w <= 1e-6 * max(maxRgbW, 1e-8));

    // =========================================================================
    // Candidates 2..13: Mode 5 & Mode 4
    //   - On 4-ch blocks (!rgbOnly), always rank rotations via exact Eckart-Young
    //     lower bound; on 3-ch rgbOnly blocks, only run Mode 5/4 when bestErr>=40!
    // =========================================================================
    if (!rgbOnly || bestErr >= 40.0) {
    int rotCand0 = -1, rotCand1 = -1;
    float rotRes0 = 1e30, rotRes1 = 1e30;
    vec3 rotAx0 = vec3(1.0, 0.0, 0.0), rotAx1 = vec3(1.0, 0.0, 0.0);
    for (int rot = 0; rot < 4; ++rot) {
        int aCh = (rot == 0) ? 3 : (rot - 1);
        float aRng = rng4[aCh];
        float wA = (rot == 0) ? wch.w : ((rot == 1) ? wch.x : ((rot == 2) ? wch.y : wch.z));
        if (4.0 * wA * aRng * aRng <= 0.05 * bestErr) continue;

        int r0 = (rot == 1) ? 3 : 0;
        int r1 = (rot == 2) ? 3 : 1;
        int r2 = (rot == 3) ? 3 : 2;
        mat3 cov3 = mat3(
            blkCov[r0][r0], blkCov[r0][r1], blkCov[r0][r2],
            blkCov[r1][r0], blkCov[r1][r1], blkCov[r1][r2],
            blkCov[r2][r0], blkCov[r2][r1], blkCov[r2][r2]
        );
        int bc = 0; float bv = cov3[0][0];
        if (cov3[1][1] > bv) { bv = cov3[1][1]; bc = 1; }
        if (cov3[2][2] > bv) { bc = 2; }
        vec3 ax3 = vec3(0.0); ax3[bc] = 1.0;
        for (int it = 0; it < 3; ++it) {
            vec3 nxt = cov3 * ax3;
            float n2 = dot(nxt, nxt);
            if (n2 < 1e-12) break;
            ax3 = nxt * inversesqrt(n2);
        }
        float tr3 = cov3[0][0] + cov3[1][1] + cov3[2][2];
        float lam3 = clamp(dot(ax3, cov3 * ax3), 0.0, tr3);
        float res3 = tr3 - lam3;
        if (res3 >= bestErr) continue;
        if (res3 < rotRes0) {
            rotRes1 = rotRes0; rotCand1 = rotCand0; rotAx1 = rotAx0;
            rotRes0 = res3;    rotCand0 = rot;      rotAx0 = ax3;
        } else if (res3 < rotRes1) {
            rotRes1 = res3;    rotCand1 = rot;      rotAx1 = ax3;
        }
    }

    int numRotCands = (rotCand0 < 0) ? 0 : ((rotCand1 >= 0 && bestErr >= 60.0 && rotRes1 < 1.15 * rotRes0) ? 2 : 1);
    for (int rc = 0; rc < numRotCands; ++rc) {
        int rot = (rc == 0) ? rotCand0 : rotCand1;
        float res3 = (rc == 0) ? rotRes0 : rotRes1;
        if (res3 >= bestErr) break;
        vec3 ax3 = (rc == 0) ? rotAx0 : rotAx1;
        int aCh = (rot == 0) ? 3 : (rot - 1);
        vec4 rw = rotatePx(wch, rot);
        vec3 wRgb = rw.xyz;
        float wA = rw.w;

        vec3 sqrtW3 = rotatePx(sqrtW, rot).xyz;
        vec3 invS3 = rotatePx(invS, rot).xyz;
        vec3 mean3 = rotatePx(blkMean, rot).xyz;
        float tMin = 1e30, tMax = -1e30;
        for (uint i = 0u; i < 16u; ++i) {
            float t = dot((rotatePx(loadPt(i, tid), rot).xyz - mean3) * sqrtW3, ax3);
            tMin = min(tMin, t); tMax = max(tMax, t);
        }
        vec3 p0 = clamp(mean3 + tMin * ax3 * invS3, 0.0, 255.0);
        vec3 p1 = clamp(mean3 + tMax * ax3 * invS3, 0.0, 255.0);

        // 1-step 4-level LS for RGB + 1-step 4-level LS for Alpha
        vec3 ce0_2 = p0, ce1_2 = p1;
        float ae0_2 = pMin[aCh], ae1_2 = pMax[aCh];
        {
            vec3 dir = ce1_2 - ce0_2;
            float den = dot(dir * dir, wRgb);
            float invD = (den > 1e-6) ? (3.0 / den) : 0.0;
            float aDir = ae1_2 - ae0_2;
            float invA = (aDir > 1e-4) ? (3.0 / aDir) : 0.0;
            float c00 = 0.0, c01 = 0.0, c11 = 0.0, a00 = 0.0, a01 = 0.0, a11 = 0.0;
            vec3 cb0 = vec3(0.0), cb1 = vec3(0.0);
            float ab0 = 0.0, ab1 = 0.0;
            for (uint i = 0u; i < 16u; ++i) {
                vec4 rp = rotatePx(loadPt(i, tid), rot);
                int bk = (invD > 0.0) ? clamp(int(round(dot((rp.xyz - ce0_2) * dir, wRgb) * invD)), 0, 3) : 0;
                float w1 = float(BC7_W2[bk]) * (1.0 / 64.0), w0 = 1.0 - w1;
                c00 += w0 * w0; c01 += w0 * w1; c11 += w1 * w1;
                cb0 += w0 * rp.xyz; cb1 += w1 * rp.xyz;

                int ak = (invA > 0.0) ? clamp(int(round((rp.w - ae0_2) * invA)), 0, 3) : 0;
                float aw1 = float(BC7_W2[ak]) * (1.0 / 64.0), aw0 = 1.0 - aw1;
                a00 += aw0 * aw0; a01 += aw0 * aw1; a11 += aw1 * aw1;
                ab0 += aw0 * rp.w; ab1 += aw1 * rp.w;
            }
            float det = c00 * c11 - c01 * c01;
            if (det > 1e-5) {
                float invDet = 1.0 / det;
                ce0_2 = clamp((c11 * cb0 - c01 * cb1) * invDet, 0.0, 255.0);
                ce1_2 = clamp((c00 * cb1 - c01 * cb0) * invDet, 0.0, 255.0);
            }
            float adet = a00 * a11 - a01 * a01;
            if (adet > 1e-5) {
                float invDet = 1.0 / adet;
                ae0_2 = clamp((a11 * ab0 - a01 * ab1) * invDet, 0.0, 255.0);
                ae1_2 = clamp((a00 * ab1 - a01 * ab0) * invDet, 0.0, 255.0);
            }
        }

        // Mode 5: 2-bit RGB (7-bit ep) + 2-bit A (8-bit ep)
        float m5RgbErr = 0.0, m5AErr = 0.0;
        {
            ivec3 qr0 = roundClamp3(ce0_2 * (127.0 / 255.0), 127);
            ivec3 qr1 = roundClamp3(ce1_2 * (127.0 / 255.0), 127);
            ivec3 er0 = (qr0 << 1) | (qr0 >> 6);
            ivec3 er1 = (qr1 << 1) | (qr1 >> 6);
            int qa0 = roundClamp(ae0_2, 255);
            int qa1 = roundClamp(ae1_2, 255);

            vec3 cPal[4];
            for (int k = 0; k < 4; ++k) cPal[k] = vec3(bc7Interp3(er0, er1, BC7_W2[k]));
            float a0 = float(qa0);
            float a1 = float(bc7Interp1(qa0, qa1, 21));
            float a2 = float(bc7Interp1(qa0, qa1, 43));
            float a3 = float(qa1);

            uint cIdx = 0u, aIdx = 0u;
            for (uint i = 0u; i < 16u; ++i) {
                vec4 rp = rotatePx(loadPt(i, tid), rot);
                int bk = 0; float be = 1e30;
                for (int k = 0; k < 4; ++k) {
                    vec3 d = rp.xyz - cPal[k];
                    float e = dot(wRgb, d * d);
                    if (e < be) { be = e; bk = k; }
                }
                cIdx |= uint(bk) << (i * 2u);
                m5RgbErr += be;

                float d0 = abs(rp.w - a0), d1 = abs(rp.w - a1), d2 = abs(rp.w - a2), d3 = abs(rp.w - a3);
                float bd = d0; uint ak = 0u;
                if (d1 < bd) { bd = d1; ak = 1u; }
                if (d2 < bd) { bd = d2; ak = 2u; }
                if (d3 < bd) { bd = d3; ak = 3u; }
                aIdx |= ak << (i * 2u);
                m5AErr += wA * bd * bd;
            }
            float err5 = m5RgbErr + m5AErr;
            if (err5 < bestErr) {
                bool flipC = ((cIdx & 3u) >= 2u);
                bool flipA = ((aIdx & 3u) >= 2u);
                if (flipC) { ivec3 t = qr0; qr0 = qr1; qr1 = t; cIdx = ~cIdx; }
                if (flipA) { int t = qa0; qa0 = qa1; qa1 = t; aIdx = ~aIdx; }
                BW128 bw = BW128(uvec4(0u), 0u);
                bwPut(bw, 1u << 5u, 6u);
                bwPut(bw, uint(rot), 2u);
                for (int c = 0; c < 3; ++c) { bwPut(bw, uint(qr0[c]), 7u); bwPut(bw, uint(qr1[c]), 7u); }
                bwPut(bw, uint(qa0), 8u); bwPut(bw, uint(qa1), 8u);
                for (uint i = 0u; i < 16u; ++i) bwPut(bw, (cIdx >> (i * 2u)) & 3u, i == 0u ? 1u : 2u);
                for (uint i = 0u; i < 16u; ++i) bwPut(bw, (aIdx >> (i * 2u)) & 3u, i == 0u ? 1u : 2u);
                bestErr = err5;
                bestBlk = bw.d;
            }
        }

        // Smart Mode 4 Gate: only test idxMode=0 if 2-bit A had significant error,
        // and only test idxMode=1 if 2-bit RGB had significant error!
        bool tryM4_0 = (m5AErr > 0.15 * bestErr && m5RgbErr < bestErr);
        bool tryM4_1 = (m5RgbErr > 0.20 * bestErr && m5AErr < bestErr);
        if (tryM4_0 || tryM4_1) {
            for (int idxMode = 0; idxMode < 2; ++idxMode) {
                if (idxMode == 0 && !tryM4_0) continue;
                if (idxMode == 1 && !tryM4_1) continue;

                vec3 ce0 = (idxMode != 0) ? p0 : ce0_2;
                vec3 ce1 = (idxMode != 0) ? p1 : ce1_2;
                float ae0 = (idxMode != 0) ? ae0_2 : pMin[aCh];
                float ae1 = (idxMode != 0) ? ae1_2 : pMax[aCh];

                ivec3 qr0 = roundClamp3(ce0 * (31.0 / 255.0), 31);
                ivec3 qr1 = roundClamp3(ce1 * (31.0 / 255.0), 31);
                int qa0 = roundClamp(ae0 * (63.0 / 255.0), 63);
                int qa1 = roundClamp(ae1 * (63.0 / 255.0), 63);

                ivec3 er0 = (qr0 << 3) | (qr0 >> 2);
                ivec3 er1 = (qr1 << 3) | (qr1 >> 2);
                int ea0 = (qa0 << 2) | (qa0 >> 4);
                int ea1 = (qa1 << 2) | (qa1 >> 4);

                int cLev = (idxMode != 0) ? 8 : 4;
                int aLev = (idxMode != 0) ? 4 : 8;
                vec3 fc0 = vec3(er0), cDir = vec3(er1 - er0);
                float cDen = dot(cDir * cDir, wRgb);
                float invCD = (cDen > 1e-6) ? (float(cLev - 1) / cDen) : 0.0;
                float fa0 = float(ea0), aDir = float(ea1 - ea0);
                float invAD = (abs(aDir) > 1e-4) ? (float(aLev - 1) / aDir) : 0.0;

                uvec2 cIdx3 = uvec2(0u), aIdx3 = uvec2(0u);
                uint cIdx2 = 0u, aIdx2 = 0u;
                float err4 = 0.0;
                for (uint i = 0u; i < 16u; ++i) {
                    vec4 rp = rotatePx(loadPt(i, tid), rot);
                    float ft = (invCD > 0.0) ? (dot((rp.xyz - fc0) * cDir, wRgb) * invCD) : 0.0;
                    int k0 = clamp(int(round(ft)), 0, cLev - 1);
                    float wf0 = (cLev == 4) ? BC7_W2F[k0] : BC7_W3F[k0];
                    vec3 d0 = rp.xyz - floor(fc0 + cDir * wf0 + 0.5);
                    float be = dot(wRgb, d0 * d0);
                    int bk = k0;
                    int k1 = clamp(k0 + ((ft >= float(k0)) ? 1 : -1), 0, cLev - 1);
                    if (k1 != k0) {
                        float wf1 = (cLev == 4) ? BC7_W2F[k1] : BC7_W3F[k1];
                        vec3 d1 = rp.xyz - floor(fc0 + cDir * wf1 + 0.5);
                        float e1 = dot(wRgb, d1 * d1);
                        if (e1 < be) { be = e1; bk = k1; }
                    }
                    if (cLev == 4) cIdx2 |= uint(bk) << (i * 2u);
                    else           setIdx3(cIdx3, i, uint(bk));
                    err4 += be;

                    float aft = (invAD != 0.0) ? ((rp.w - fa0) * invAD) : 0.0;
                    int ak0 = clamp(int(round(aft)), 0, aLev - 1);
                    float awf0 = (aLev == 4) ? BC7_W2F[ak0] : BC7_W3F[ak0];
                    float ad0 = rp.w - floor(fa0 + aDir * awf0 + 0.5);
                    float abe = wA * ad0 * ad0;
                    int abk = ak0;
                    int ak1 = clamp(ak0 + ((aft >= float(ak0)) ? 1 : -1), 0, aLev - 1);
                    if (ak1 != ak0) {
                        float awf1 = (aLev == 4) ? BC7_W2F[ak1] : BC7_W3F[ak1];
                        float ad1 = rp.w - floor(fa0 + aDir * awf1 + 0.5);
                        float ae1 = wA * ad1 * ad1;
                        if (ae1 < abe) { abe = ae1; abk = ak1; }
                    }
                    if (aLev == 4) aIdx2 |= uint(abk) << (i * 2u);
                    else           setIdx3(aIdx3, i, uint(abk));
                    err4 += abe;
                    if (err4 >= bestErr) break;
                }
                if (err4 < bestErr) {
                    bool flipC = (cLev == 4) ? ((cIdx2 & 3u) >= 2u) : (getIdx3(cIdx3, 0u) >= 4u);
                    bool flipA = (aLev == 4) ? ((aIdx2 & 3u) >= 2u) : (getIdx3(aIdx3, 0u) >= 4u);
                    if (flipC) { ivec3 t = qr0; qr0 = qr1; qr1 = t; }
                    if (flipA) { int t = qa0; qa0 = qa1; qa1 = t; }
                    BW128 bw = BW128(uvec4(0u), 0u);
                    bwPut(bw, 1u << 4u, 5u);
                    bwPut(bw, uint(rot), 2u);
                    bwPut(bw, uint(idxMode), 1u);
                    for (int c = 0; c < 3; ++c) { bwPut(bw, uint(qr0[c]), 5u); bwPut(bw, uint(qr1[c]), 5u); }
                    bwPut(bw, uint(qa0), 6u); bwPut(bw, uint(qa1), 6u);
                    if (idxMode != 0) {
                        for (uint i = 0u; i < 16u; ++i) {
                            uint v = (aIdx2 >> (i * 2u)) & 3u;
                            bwPut(bw, flipA ? (3u - v) : v, i == 0u ? 1u : 2u);
                        }
                        for (uint i = 0u; i < 16u; ++i) {
                            uint v = getIdx3(cIdx3, i);
                            bwPut(bw, flipC ? (7u - v) : v, i == 0u ? 2u : 3u);
                        }
                    } else {
                        for (uint i = 0u; i < 16u; ++i) {
                            uint v = (cIdx2 >> (i * 2u)) & 3u;
                            bwPut(bw, flipC ? (3u - v) : v, i == 0u ? 1u : 2u);
                        }
                        for (uint i = 0u; i < 16u; ++i) {
                            uint v = getIdx3(aIdx3, i);
                            bwPut(bw, flipA ? (7u - v) : v, i == 0u ? 2u : 3u);
                        }
                    }
                    bestErr = err4;
                    bestBlk = bw.d;
                }
            }
        }
    }
    } // end Mode 5 & Mode 4

    // =========================================================================
    // Candidate 14: 2-subset 32-partition modes (72-flip Hamiltonian walk +
    //   zero-mat4 Sign-Aligned Bounding Box + 1-Step LS!)
    //   wch is normalized to sum==4.0 -> bestErr < 24.0 guarantees > 52.4 dB!
    // =========================================================================
    if (bestErr >= 24.0) {
        int topP0 = 0, topP1 = 1;
        float topS0 = -1.0, topS1 = -1.0;
        uint curM = 0u;
        vec4 s1 = vec4(0.0);
        for (int step = 0; step < 32; ++step) {
            uint w = BC7_P2_WALK32[step];
            uint nextM = w & 0xFFFFu;
            uint diff = curM ^ nextM;
            uint addM = diff & nextM;
            uint subM = diff & curM;
            while (addM != 0u) { s1 += loadPt(uint(findLSB(addM)), tid); addM &= addM - 1u; }
            while (subM != 0u) { s1 -= loadPt(uint(findLSB(subM)), tid); subM &= subM - 1u; }
            curM = nextM;
            int n1 = int(w >> 24u);
            vec4 df = s1 - float(n1) * blkMean;
            float sc = dot(wch, df * df) * INV_N0N1[n1];
            if (sc > topS1) {
                int p = int((w >> 16u) & 63u);
                if (sc > topS0) {
                    topS1 = topS0; topP1 = topP0;
                    topS0 = sc;    topP0 = p;
                } else {
                    topS1 = sc;    topP1 = p;
                }
            }
        }

        int nTry = (topS1 >= 0.88 * topS0 && bestErr >= 40.0) ? 2 : 1;
        for (int ti = 0; ti < nTry; ++ti) {
            if (ti > 0 && bestErr < 20.0) break;
            int part = (ti == 0) ? topP0 : topP1;
            uint mask = BC7_PART2[part];
            int anc1 = BC7_ANCHOR2[part];

            vec4 subF0[2], subF1[2];
            for (int sub = 0; sub < 2; ++sub) {
                uint sm0 = (sub == 0) ? (~mask & 0xFFFFu) : mask;
                uint i0 = uint(findLSB(sm0));
                vec4 a = loadPt(i0, tid);
                uint smRem = sm0 & (sm0 - 1u);
                if (smRem == 0u) { subF0[sub] = a; subF1[sub] = a; continue; }
                uint smRem2 = smRem & (smRem - 1u);
                if (smRem2 == 0u) { subF0[sub] = a; subF1[sub] = loadPt(uint(findLSB(smRem)), tid); continue; }

                // Zero-mat4 Sign-Aligned Bounding Box + 1-Step LS (saves 16 regs + boosts occupancy!)
                vec4 sMin = a, sMax = a;
                for (uint sm = smRem; sm != 0u; sm &= sm - 1u) {
                    vec4 pt = loadPt(uint(findLSB(sm)), tid);
                    sMin = min(sMin, pt);
                    sMax = max(sMax, pt);
                }
                vec4 sRng = sMax - sMin;
                vec4 wR2 = wch * sRng * sRng;
                int dom = 0; float bv = wR2.x;
                if (wR2.y > bv) { bv = wR2.y; dom = 1; }
                if (wR2.z > bv) { bv = wR2.z; dom = 2; }
                if (wR2.w > bv) { dom = 3; }
                vec4 mid = 0.5 * (sMin + sMax);
                vec4 sDir = vec4(0.0);
                for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                    vec4 d = loadPt(uint(findLSB(sm)), tid) - mid;
                    sDir += (d[dom] >= 0.0) ? d : -d;
                }
                vec4 f0 = vec4(
                    sDir.x >= 0.0 ? sMin.x : sMax.x,
                    sDir.y >= 0.0 ? sMin.y : sMax.y,
                    sDir.z >= 0.0 ? sMin.z : sMax.z,
                    sDir.w >= 0.0 ? sMin.w : sMax.w
                );
                vec4 f1 = (sMin + sMax) - f0;

                // 1-step O(1) LS refinement snaps sign-aligned diagonal onto exact weighted 4D line!
                vec4 dir = f1 - f0;
                float den = dot(dir * dir, wch);
                float invD = (den > 1e-6) ? (3.0 / den) : 0.0;
                float a00 = 0.0, a01 = 0.0, a11 = 0.0;
                vec4 b0 = vec4(0.0), b1 = vec4(0.0);
                for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                    vec4 pt = loadPt(uint(findLSB(sm)), tid);
                    int bk = (invD > 0.0) ? clamp(int(round(dot((pt - f0) * dir, wch) * invD)), 0, 3) : 0;
                    float w1 = float(BC7_W2[bk]) * (1.0 / 64.0), w0 = 1.0 - w1;
                    a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
                    b0 += w0 * pt; b1 += w1 * pt;
                }
                float det = a00 * a11 - a01 * a01;
                if (det > 1e-5) {
                    float invDet = 1.0 / det;
                    f0 = clamp((a11 * b0 - a01 * b1) * invDet, 0.0, 255.0);
                    f1 = clamp((a00 * b1 - a01 * b0) * invDet, 0.0, 255.0);
                }
                subF0[sub] = f0;
                subF1[sub] = f1;
            }

            if (!rgbOnly) {
                ivec4 qSub[4];
                int pbit[4];
                uint idx2 = 0u;
                float err7 = 0.0;
                for (int sub = 0; sub < 2; ++sub) {
                    uint sm0 = (sub == 0) ? (~mask & 0xFFFFu) : mask;
                    vec4 f0 = subF0[sub], f1 = subF1[sub];
                    ivec4 q0c[2], e0c[2], q1c[2], e1c[2];
                    int pb0 = 0, pb1 = 0;
                    float be0 = 1e30, be1 = 1e30;
                    for (int pb = 0; pb < 2; ++pb) {
                        q0c[pb] = roundClamp4((f0 * (63.0 / 255.0) - float(pb)) * 0.5, 31);
                        ivec4 r60 = (q0c[pb] << 1) | pb;
                        e0c[pb] = (r60 << 2) | (r60 >> 4);
                        vec4 d0 = vec4(e0c[pb]) - f0;
                        float e0 = dot(wch, d0 * d0);
                        if (e0 < be0) { be0 = e0; pb0 = pb; }

                        q1c[pb] = roundClamp4((f1 * (63.0 / 255.0) - float(pb)) * 0.5, 31);
                        ivec4 r61 = (q1c[pb] << 1) | pb;
                        e1c[pb] = (r61 << 2) | (r61 >> 4);
                        vec4 d1 = vec4(e1c[pb]) - f1;
                        float e1 = dot(wch, d1 * d1);
                        if (e1 < be1) { be1 = e1; pb1 = pb; }
                    }

                    uint subIdx2 = 0u;
                    float bestSubE = 1e30;
                    if (ti == 0) {
                        int pref0 = pb0, pref1 = pb1;
                        for (int ia = 0; ia < 2; ++ia) {
                            int p0 = pref0 ^ ia;
                            for (int ib = 0; ib < 2; ++ib) {
                                if ((ia | ib) != 0 && bestSubE < 10.0) break;
                                int p1 = pref1 ^ ib;
                                vec4 pal7[4];
                                for (int l = 0; l < 4; ++l) pal7[l] = vec4(bc7Interp4(e0c[p0], e1c[p1], BC7_W2[l]));
                                float se = 0.0;
                                uint curI = 0u;
                                for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                                    uint i = uint(findLSB(sm));
                                    vec4 pt = loadPt(i, tid);
                                    int bk = 0; float be = 1e30;
                                    for (int l = 0; l < 4; ++l) {
                                        vec4 d = pt - pal7[l];
                                        float e = dot(wch, d * d);
                                        if (e < be) { be = e; bk = l; }
                                    }
                                    curI |= uint(bk) << (i * 2u);
                                    se += be;
                                    if (se >= bestSubE || err7 + se >= bestErr) break;
                                }
                                if (se < bestSubE) { bestSubE = se; pb0 = p0; pb1 = p1; subIdx2 = curI; }
                            }
                        }
                    } else {
                        vec4 pal7[4];
                        for (int l = 0; l < 4; ++l) pal7[l] = vec4(bc7Interp4(e0c[pb0], e1c[pb1], BC7_W2[l]));
                        bestSubE = 0.0;
                        for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                            uint i = uint(findLSB(sm));
                            vec4 pt = loadPt(i, tid);
                            int bk = 0; float be = 1e30;
                            for (int l = 0; l < 4; ++l) {
                                vec4 d = pt - pal7[l];
                                float e = dot(wch, d * d);
                                if (e < be) { be = e; bk = l; }
                            }
                            subIdx2 |= uint(bk) << (i * 2u);
                            bestSubE += be;
                            if (err7 + bestSubE >= bestErr) break;
                        }
                    }
                    ivec4 q0b = q0c[pb0], q1b = q1c[pb1];
                    uint anc = uint((sub == 0) ? 0 : anc1);
                    if (((subIdx2 >> (anc * 2u)) & 3u) >= 2u) {
                        ivec4 tq = q0b; q0b = q1b; q1b = tq;
                        int tp = pb0; pb0 = pb1; pb1 = tp;
                        for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                            uint i = uint(findLSB(sm));
                            uint sh = i * 2u;
                            uint nv = 3u - ((subIdx2 >> sh) & 3u);
                            subIdx2 = (subIdx2 & ~(3u << sh)) | (nv << sh);
                        }
                    }
                    idx2 |= subIdx2;
                    qSub[sub * 2 + 0] = q0b; qSub[sub * 2 + 1] = q1b;
                    pbit[sub * 2 + 0] = pb0; pbit[sub * 2 + 1] = pb1;
                    err7 += bestSubE;
                    if (err7 >= bestErr) break;
                }

                if (err7 < bestErr) {
                    BW128 bw = BW128(uvec4(0u), 0u);
                    bwPut(bw, 1u << 7u, 8u);
                    bwPut(bw, uint(part), 6u);
                    for (int c = 0; c < 4; ++c)
                        for (int e = 0; e < 4; ++e) bwPut(bw, uint(qSub[e][c]), 5u);
                    for (int e = 0; e < 4; ++e) bwPut(bw, uint(pbit[e]), 1u);
                    for (uint i = 0u; i < 16u; ++i)
                        bwPut(bw, (idx2 >> (i * 2u)) & 3u, (i == 0u || int(i) == anc1) ? 1u : 2u);
                    bestErr = err7;
                    bestBlk = bw.d;
                }
            } else {
                // RGB-only Mode 1 (6+shared-p, 3-bit idx) FIRST (tighter bestErr -> faster Mode 3 early-out!),
                // then Mode 3 (7+p, 2-bit idx)!
                vec3 wRgb = wch.xyz;
                {
                    ivec3 qSub[4];
                    int spbit[2];
                    uvec2 idx3 = uvec2(0u);
                    float err1 = 0.0;
                    for (int sub = 0; sub < 2; ++sub) {
                        uint sm0 = (sub == 0) ? (~mask & 0xFFFFu) : mask;
                        vec3 f0 = subF0[sub].xyz, f1 = subF1[sub].xyz;
                        ivec3 q0b = ivec3(0), q1b = ivec3(0);
                        int pbb = 0;
                        float bestSubE = 1e30;
                        uvec2 subIdx3 = uvec2(0u);
                        for (int pb = 0; pb < 2; ++pb) {
                            ivec3 q0 = roundClamp3((f0 * (127.0 / 255.0) - float(pb)) * 0.5, 63);
                            ivec3 q1 = roundClamp3((f1 * (127.0 / 255.0) - float(pb)) * 0.5, 63);
                            ivec3 r70 = (q0 << 1) | pb;
                            ivec3 r71 = (q1 << 1) | pb;
                            ivec3 e0 = (r70 << 1) | (r70 >> 6);
                            ivec3 e1 = (r71 << 1) | (r71 >> 6);
                            vec3 fe0 = vec3(e0), cDir = vec3(e1 - e0);
                            float cDen = dot(cDir * cDir, wRgb);
                            float invCD = (cDen > 1e-6) ? (7.0 / cDen) : 0.0;
                            float se = 0.0;
                            uvec2 tmpI = uvec2(0u);
                            for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                                uint i = uint(findLSB(sm));
                                vec3 pt = loadPt(i, tid).xyz;
                                float ft = (invCD > 0.0) ? (dot((pt - fe0) * cDir, wRgb) * invCD) : 0.0;
                                int k0 = clamp(int(round(ft)), 0, 7);
                                vec3 d0 = pt - floor(fe0 + cDir * BC7_W3F[k0] + 0.5);
                                float be = dot(wRgb, d0 * d0);
                                int bk = k0;
                                int k1 = clamp(k0 + ((ft >= float(k0)) ? 1 : -1), 0, 7);
                                if (k1 != k0) {
                                    vec3 d1 = pt - floor(fe0 + cDir * BC7_W3F[k1] + 0.5);
                                    float e1v = dot(wRgb, d1 * d1);
                                    if (e1v < be) { be = e1v; bk = k1; }
                                }
                                setIdx3(tmpI, i, uint(bk));
                                se += be;
                                if (se >= bestSubE || err1 + se >= bestErr) break;
                            }
                            if (se < bestSubE) { bestSubE = se; pbb = pb; q0b = q0; q1b = q1; subIdx3 = tmpI; }
                        }
                        if (err1 + bestSubE >= bestErr) { err1 = 1e30; break; }
                        uint anc = uint((sub == 0) ? 0 : anc1);
                        bool flip = (getIdx3(subIdx3, anc) >= 4u);
                        if (flip) { ivec3 tq = q0b; q0b = q1b; q1b = tq; }
                        for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                            uint i = uint(findLSB(sm));
                            uint v = getIdx3(subIdx3, i);
                            setIdx3(idx3, i, flip ? (7u - v) : v);
                        }
                        qSub[sub * 2 + 0] = q0b; qSub[sub * 2 + 1] = q1b;
                        spbit[sub] = pbb;
                        err1 += bestSubE;
                    }
                    if (err1 < bestErr) {
                        BW128 bw = BW128(uvec4(0u), 0u);
                        bwPut(bw, 1u << 1u, 2u);
                        bwPut(bw, uint(part), 6u);
                        for (int c = 0; c < 3; ++c)
                            for (int e = 0; e < 4; ++e) bwPut(bw, uint(qSub[e][c]), 6u);
                        bwPut(bw, uint(spbit[0]), 1u);
                        bwPut(bw, uint(spbit[1]), 1u);
                        for (uint i = 0u; i < 16u; ++i)
                            bwPut(bw, getIdx3(idx3, i), (i == 0u || int(i) == anc1) ? 2u : 3u);
                        bestErr = err1;
                        bestBlk = bw.d;
                    }
                }
                if (bestErr >= 36.0) {
                    ivec3 qSub[4];
                    int pbit[4];
                    uint idx2 = 0u;
                    float err3 = 0.0;
                    for (int sub = 0; sub < 2; ++sub) {
                        uint sm0 = (sub == 0) ? (~mask & 0xFFFFu) : mask;
                        vec3 f0 = subF0[sub].xyz, f1 = subF1[sub].xyz;
                        ivec3 q0b = ivec3(0), e0b = ivec3(0), q1b = ivec3(0), e1b = ivec3(0);
                        int pb0 = 0, pb1 = 0;
                        float be0 = 1e30, be1 = 1e30;
                        for (int pb = 0; pb < 2; ++pb) {
                            ivec3 q7 = roundClamp3((f0 - float(pb)) * 0.5, 127);
                            ivec3 r8 = (q7 << 1) | pb;
                            vec3 d = vec3(r8) - f0;
                            float e = dot(wRgb, d * d);
                            if (e < be0) { be0 = e; pb0 = pb; q0b = q7; e0b = r8; }

                            q7 = roundClamp3((f1 - float(pb)) * 0.5, 127);
                            r8 = (q7 << 1) | pb;
                            d = vec3(r8) - f1;
                            e = dot(wRgb, d * d);
                            if (e < be1) { be1 = e; pb1 = pb; q1b = q7; e1b = r8; }
                        }
                        vec3 pal3[4];
                        for (int l = 0; l < 4; ++l) pal3[l] = vec3(bc7Interp3(e0b, e1b, BC7_W2[l]));
                        uint subIdx2 = 0u;
                        for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                            uint i = uint(findLSB(sm));
                            vec3 pt = loadPt(i, tid).xyz;
                            int bk = 0; float be = 1e30;
                            for (int l = 0; l < 4; ++l) {
                                vec3 d = pt - pal3[l];
                                float e = dot(wRgb, d * d);
                                if (e < be) { be = e; bk = l; }
                            }
                            subIdx2 |= uint(bk) << (i * 2u);
                            err3 += be;
                            if (err3 >= bestErr) break;
                        }
                        if (err3 >= bestErr) break;
                        uint anc = uint((sub == 0) ? 0 : anc1);
                        if (((subIdx2 >> (anc * 2u)) & 3u) >= 2u) {
                            ivec3 tq = q0b; q0b = q1b; q1b = tq;
                            int tp = pb0; pb0 = pb1; pb1 = tp;
                            for (uint sm = sm0; sm != 0u; sm &= sm - 1u) {
                                uint i = uint(findLSB(sm));
                                uint sh = i * 2u;
                                uint nv = 3u - ((subIdx2 >> sh) & 3u);
                                subIdx2 = (subIdx2 & ~(3u << sh)) | (nv << sh);
                            }
                        }
                        idx2 |= subIdx2;
                        qSub[sub * 2 + 0] = q0b; qSub[sub * 2 + 1] = q1b;
                        pbit[sub * 2 + 0] = pb0; pbit[sub * 2 + 1] = pb1;
                    }
                    if (err3 < bestErr) {
                        BW128 bw = BW128(uvec4(0u), 0u);
                        bwPut(bw, 1u << 3u, 4u);
                        bwPut(bw, uint(part), 6u);
                        for (int c = 0; c < 3; ++c)
                            for (int e = 0; e < 4; ++e) bwPut(bw, uint(qSub[e][c]), 7u);
                        for (int e = 0; e < 4; ++e) bwPut(bw, uint(pbit[e]), 1u);
                        for (uint i = 0u; i < 16u; ++i)
                            bwPut(bw, (idx2 >> (i * 2u)) & 3u, (i == 0u || int(i) == anc1) ? 1u : 2u);
                        bestErr = err3;
                        bestBlk = bw.d;
                    }
                }
            }
        }
    }

    outBlocks[outIdx] = bestBlk;
}
)GLSL";

// ---------------------------------------------------------------------------
// Pass 5: Multi-Mip Hardware-BC7 9x9 Ridge Refit Normal Equations (120 floats/WG)
//   Jointly accumulates Mip 0, Mip 1, and Mip 2 directly against hardware-decoded
//   BC7 textures (texP0, texP1) through the GPU TMU! Exact box-filtered Mip 1/2
//   ground truth is computed in shared memory with zero extra passes or images.
//   Layout per WG (120 floats = 30 vec4s):
//     [0..44]   = 45 upper-triangle entries of G = sum(w * f * f^T)  ([44] = sum w)
//     [45..116] = 72 entries of H[8][9] = sum(w * y[r] * f[c])
//     [117..119] = pad
// ---------------------------------------------------------------------------
inline const char* SHADER_DIR_ENC_RIDGE = R"GLSL(
#version 460
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_KHR_shader_subgroup_vote : enable
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba8) readonly uniform image2D imgY0;
layout(set = 0, binding = 1, rgba8) readonly uniform image2D imgY1;
layout(set = 0, binding = 2) uniform sampler2D texP0;
layout(set = 0, binding = 3) uniform sampler2D texP1;
layout(std430, set = 0, binding = 4) writeonly buffer RidgeOut { vec4 outRidge[]; };

layout(push_constant) uniform PC { int W, H, numMips, p1Shift, wgStep; } pc;

shared vec4 s_y0[256];
shared vec4 s_y1[256];
shared vec4 s_w[16][30];

// Zero-spill subgroup streaming accumulator for 45 G + 72 H normal equation terms (= 30 vec4s)
void emitSlot(uint sg, uint slot, vec4 v, bool addTo) {
    vec4 s = subgroupAdd(v);
    if (subgroupElect()) {
        if (addTo) s_w[sg][slot] += s;
        else       s_w[sg][slot]  = s;
    }
}

void accumStream(uint sg, bool addTo, vec4 s0, vec4 s1, vec4 y0, vec4 y1, float w) {
    vec4 ws0 = w * s0;
    vec4 ws1 = w * s1;
    vec4 wy0 = w * y0;
    vec4 wy1 = w * y1;

    // 45 upper-triangle entries of G = sum(w * f * f^T), f = (s0.xyzw, s1.xyzw, 1.0)
    // Packed identically into floats [0..44] + H[0][0..2] in slot 11!
    emitSlot(sg,  0u, ws0.x * s0, addTo);
    emitSlot(sg,  1u, ws0.x * s1, addTo);
    emitSlot(sg,  2u, vec4(ws0.x, ws0.y * s0.y, ws0.y * s0.z, ws0.y * s0.w), addTo);
    emitSlot(sg,  3u, ws0.y * s1, addTo);
    emitSlot(sg,  4u, vec4(ws0.y, ws0.z * s0.z, ws0.z * s0.w, ws0.z * s1.x), addTo);
    emitSlot(sg,  5u, vec4(ws0.z * s1.y, ws0.z * s1.z, ws0.z * s1.w, ws0.z), addTo);
    emitSlot(sg,  6u, vec4(ws0.w * s0.w, ws0.w * s1.x, ws0.w * s1.y, ws0.w * s1.z), addTo);
    emitSlot(sg,  7u, vec4(ws0.w * s1.w, ws0.w, ws1.x * s1.x, ws1.x * s1.y), addTo);
    emitSlot(sg,  8u, vec4(ws1.x * s1.z, ws1.x * s1.w, ws1.x, ws1.y * s1.y), addTo);
    emitSlot(sg,  9u, vec4(ws1.y * s1.z, ws1.y * s1.w, ws1.y, ws1.z * s1.z), addTo);
    emitSlot(sg, 10u, vec4(ws1.z * s1.w, ws1.z, ws1.w * s1.w, ws1.w), addTo);

    // Float 44 = w (G[8][8]); Floats 45..116 = H[8][9] = sum(w * y[r] * f[c])
    emitSlot(sg, 11u, vec4(w, wy0.x * s0.x, wy0.x * s0.y, wy0.x * s0.z), addTo);
    emitSlot(sg, 12u, vec4(wy0.x * s0.w, wy0.x * s1.x, wy0.x * s1.y, wy0.x * s1.z), addTo);
    emitSlot(sg, 13u, vec4(wy0.x * s1.w, wy0.x, wy0.y * s0.x, wy0.y * s0.y), addTo);
    emitSlot(sg, 14u, vec4(wy0.y * s0.z, wy0.y * s0.w, wy0.y * s1.x, wy0.y * s1.y), addTo);
    emitSlot(sg, 15u, vec4(wy0.y * s1.z, wy0.y * s1.w, wy0.y, wy0.z * s0.x), addTo);
    emitSlot(sg, 16u, vec4(wy0.z * s0.y, wy0.z * s0.z, wy0.z * s0.w, wy0.z * s1.x), addTo);
    emitSlot(sg, 17u, vec4(wy0.z * s1.y, wy0.z * s1.z, wy0.z * s1.w, wy0.z), addTo);
    emitSlot(sg, 18u, wy0.w * s0, addTo);
    emitSlot(sg, 19u, wy0.w * s1, addTo);
    emitSlot(sg, 20u, vec4(wy0.w, wy1.x * s0.x, wy1.x * s0.y, wy1.x * s0.z), addTo);
    emitSlot(sg, 21u, vec4(wy1.x * s0.w, wy1.x * s1.x, wy1.x * s1.y, wy1.x * s1.z), addTo);
    emitSlot(sg, 22u, vec4(wy1.x * s1.w, wy1.x, wy1.y * s0.x, wy1.y * s0.y), addTo);
    emitSlot(sg, 23u, vec4(wy1.y * s0.z, wy1.y * s0.w, wy1.y * s1.x, wy1.y * s1.y), addTo);
    emitSlot(sg, 24u, vec4(wy1.y * s1.z, wy1.y * s1.w, wy1.y, wy1.z * s0.x), addTo);
    emitSlot(sg, 25u, vec4(wy1.z * s0.y, wy1.z * s0.z, wy1.z * s0.w, wy1.z * s1.x), addTo);
    emitSlot(sg, 26u, vec4(wy1.z * s1.y, wy1.z * s1.z, wy1.z * s1.w, wy1.z), addTo);
    emitSlot(sg, 27u, wy1.w * s0, addTo);
    emitSlot(sg, 28u, wy1.w * s1, addTo);
    emitSlot(sg, 29u, vec4(wy1.w, 0.0, 0.0, 0.0), addTo);
}

void main() {
    uint stepU = uint(pc.wgStep);
    uint h = gl_WorkGroupID.x * 374761393u ^ gl_WorkGroupID.y * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    uint bxLim = uint((pc.W + 15) >> 4);
    uint byLim = uint((pc.H + 15) >> 4);
    uint tx0 = gl_WorkGroupID.x * stepU;
    uint ty0 = gl_WorkGroupID.y * stepU;
    uint tx = tx0 + (h % min(stepU, bxLim - tx0));
    uint ty = ty0 + ((h >> 16u) % min(stepU, byLim - ty0));
    ivec2 px = ivec2(tx * 16u, ty * 16u) + ivec2(gl_LocalInvocationID.xy);
    uint tid = gl_LocalInvocationIndex;
    uint sg = gl_SubgroupID;
    bool inB = (px.x < pc.W && px.y < pc.H);

    vec4 a = inB ? imageLoad(imgY0, px) : vec4(0.0);
    vec4 b = inB ? imageLoad(imgY1, px) : vec4(0.0);
    s_y0[tid] = a;
    s_y1[tid] = b;
    barrier();

    // Mip 0 (weight = 1.0 per mip0 texel)
    vec4 s0 = vec4(0.0), s1 = vec4(0.0);
    if (inB) {
        vec2 uv = (vec2(px) + 0.5) / vec2(pc.W, pc.H);
        s0 = textureLod(texP0, uv, 0.0);
        s1 = (pc.p1Shift < 0) ? vec4(0.0) : textureLod(texP1, uv, 0.0);
    }
    accumStream(sg, false, s0, s1, a, b, inB ? 1.0 : 0.0);

    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;

    // Mip 1 (exact 2x2 box GT in shared mem; weight = 1.0 per mip1 texel)
    if (pc.numMips >= 2) {
        bool act1 = ((lx & 1u) == 0u && (ly & 1u) == 0u && (px.x + 1 < pc.W) && (px.y + 1 < pc.H));
        vec4 y0m1 = vec4(0.0), y1m1 = vec4(0.0);
        vec4 t0 = vec4(0.0), t1 = vec4(0.0);
        if (act1) {
            uint i00 = ly * 16u + lx;
            y0m1 = 0.25 * (s_y0[i00] + s_y0[i00 + 1u] + s_y0[i00 + 16u] + s_y0[i00 + 17u]);
            y1m1 = 0.25 * (s_y1[i00] + s_y1[i00 + 1u] + s_y1[i00 + 16u] + s_y1[i00 + 17u]);
            vec2 uv1 = (vec2(px >> 1) + 0.5) / vec2(max(1, pc.W >> 1), max(1, pc.H >> 1));
            t0 = textureLod(texP0, uv1, 1.0);
            t1 = (pc.p1Shift < 0) ? vec4(0.0) : textureLod(texP1, uv1, max(0.0, 1.0 - float(pc.p1Shift)));
        }
        if (subgroupAny(act1)) accumStream(sg, true, t0, t1, y0m1, y1m1, act1 ? 1.0 : 0.0);
    }

    // Mip 2 (exact 4x4 box GT in shared mem; weight = 1.0 per mip2 texel)
    if (pc.numMips >= 3) {
        bool act2 = ((lx & 3u) == 0u && (ly & 3u) == 0u && (px.x + 3 < pc.W) && (px.y + 3 < pc.H));
        vec4 y0m2 = vec4(0.0), y1m2 = vec4(0.0);
        vec4 t0 = vec4(0.0), t1 = vec4(0.0);
        if (act2) {
            for (uint dy = 0u; dy < 4u; ++dy) {
                for (uint dx = 0u; dx < 4u; ++dx) {
                    uint id = (ly + dy) * 16u + (lx + dx);
                    y0m2 += s_y0[id];
                    y1m2 += s_y1[id];
                }
            }
            y0m2 *= (1.0 / 16.0);
            y1m2 *= (1.0 / 16.0);
            vec2 uv2 = (vec2(px >> 2) + 0.5) / vec2(max(1, pc.W >> 2), max(1, pc.H >> 2));
            t0 = textureLod(texP0, uv2, 2.0);
            t1 = (pc.p1Shift < 0) ? vec4(0.0) : textureLod(texP1, uv2, max(0.0, 2.0 - float(pc.p1Shift)));
        }
        if (subgroupAny(act2)) accumStream(sg, true, t0, t1, y0m2, y1m2, act2 ? 1.0 : 0.0);
    }

    barrier();
    if (tid < 30u) {
        vec4 tot = vec4(0.0);
        for (uint s = 0u; s < gl_NumSubgroups; ++s) tot += s_w[s][tid];
        uint wgId = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
        outRidge[wgId * 30u + tid] = tot;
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

        // Command pool + persistent reusable command buffer & fence (zero per-submit alloc/free!)
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qFamily;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));
        {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = cmdPool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmdBuf));
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VK_CHECK(vkCreateFence(device, &fci, nullptr, &cmdFence));

            VkPhysicalDeviceProperties pdp{};
            vkGetPhysicalDeviceProperties(pd, &pdp);
            tsPeriodNs = double(pdp.limits.timestampPeriod);
            VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qci.queryCount = 5;
            VK_CHECK(vkCreateQueryPool(device, &qci, nullptr, &tsPool));
        }

        // Start persistent worker pool for zero-overhead parallel AVX2 staging pack
        poolStop = false;
        poolGen = 0;
        poolN = std::max(1, std::min(8, int(std::thread::hardware_concurrency())));
        poolWorkers.clear();
        poolWorkers.reserve(size_t(poolN - 1));
        for (int t = 1; t < poolN; ++t) {
            poolWorkers.emplace_back([this, t]() {
                uint64_t myGen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(poolMtx);
                    poolCv.wait(lk, [&]() { return poolStop || poolGen != myGen; });
                    if (poolStop) return;
                    myGen = poolGen;
                    auto fn = poolTask;
                    lk.unlock();
                    fn(t, poolN);
                    if (poolDone.fetch_add(1, std::memory_order_release) + 1 == poolN - 1) {
                        std::lock_guard<std::mutex> dlk(poolMtx);
                        poolDoneCv.notify_one();
                    }
                }
            });
        }

        // Descriptor pool
        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 128;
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

        // Create scratch images: imgY0, imgY1 (R8G8B8A8_UNORM, 1 mip -> 2x faster upload & VRAM reads!)
        imgY0 = create_img(capDim, capDim, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
        imgY1 = create_img(capDim, capDim, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);

        // Scratch latent mip pyramids: imgLat0, imgLat1, imgTokMip (R16G16B16A16_SFLOAT, MAX_MIPS mips)
        capMips = 1;
        while ((capDim >> capMips) >= 1 && capMips < MAX_MIPS) ++capMips;
        imgLat0 = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_IMAGE_USAGE_STORAGE_BIT, capMips);
        imgLat1 = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_IMAGE_USAGE_STORAGE_BIT, capMips);
        imgTokMip = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_SFLOAT,
                               VK_IMAGE_USAGE_STORAGE_BIT, capMips);
        lat0Views.resize(capMips);
        lat1Views.resize(capMips);
        tokViews.resize(capMips);
        for (uint32_t m = 0; m < capMips; ++m) {
            lat0Views[m] = create_mip_view(imgLat0.img, VK_FORMAT_R16G16B16A16_SFLOAT, m);
            lat1Views[m] = create_mip_view(imgLat1.img, VK_FORMAT_R16G16B16A16_SFLOAT, m);
            tokViews[m]  = create_mip_view(imgTokMip.img, VK_FORMAT_R16G16B16A16_SFLOAT, m);
        }

        // Transition scratch images once to GENERAL
        {
            VkCommandBuffer cmd = begin_cmd();
            barrier_img(cmd, imgY0.img, 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier_img(cmd, imgY1.img, 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier_img(cmd, imgLat0.img, capMips, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            barrier_img(cmd, imgLat1.img, capMips, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            barrier_img(cmd, imgTokMip.img, capMips, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            end_submit_wait(cmd);
        }

        // Scratch buffers
        uint32_t maxWG = ((capDim + 15) / 16) * ((capDim + 15) / 16);
        bufStats = create_buf(size_t(maxWG) * 116 * sizeof(float),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufRidge = create_buf(size_t(maxWG) * 120 * sizeof(float),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        // Up to 16384 strided samples x 2 vec4s (512 KB) + 32B GPU 35-partition output
        bufQuant = create_buf(16384ull * 2 * 16,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufPartOut = create_buf(32,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufReduceOut = create_buf(30 * 16,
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

        // Persistently mapped double-buffered host staging buffer (2x slots for async CPU pack overlapped with GPU sub3!)
        stageSlotBytes = std::max<size_t>((size_t(capDim) * capDim * 4 + 31) * 2 + 64, bufBc7Out.size);
        stageSlotBytes = (stageSlotBytes + 255) & ~size_t(255);
        size_t stgBytes = stageSlotBytes * 2;
        bufStage = create_buf(stgBytes,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkMapMemory(device, bufStage.mem, 0, stgBytes, 0, &stagePtr));

        size_t rbBytes = std::max<size_t>(bufRidge.size + bufBc7Out.size + 64, size_t(1024 * 1024));
        bufReadback = create_buf(rbBytes,
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        VK_CHECK(vkMapMemory(device, bufReadback.mem, 0, rbBytes, 0, &readbackPtr));

        // Build the 7 compute pipelines
        make_pipe(SHADER_DIR_ENC_STATS, "dir_enc_stats.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 20, dslStats, plStats, pipeStats);

        make_pipe(SHADER_DIR_ENC_REDUCE, "dir_enc_reduce.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8, dslReduce, plReduce, pipeReduce);

        make_pipe(SHADER_DIR_ENC_PART35, "dir_enc_part35.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 16, dslPart35, plPart35, pipePart35);

        make_pipe(SHADER_DIR_ENC_PROJECT, "dir_enc_project.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 20, dslProj, plProj, pipeProj);

        make_pipe(SHADER_DIR_ENC_DOWNSAMPLE, "dir_enc_down.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 20, dslDown, plDown, pipeDown);

        make_pipe(SHADER_DIR_ENC_TOK_INIT, "dir_enc_tok_init.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 8, dslTokInit, plTokInit, pipeTokInit);

        make_pipe(SHADER_DIR_ENC_DOWNSAMPLE_TOK, "dir_enc_down_tok.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 64, dslDownTok, plDownTok, pipeDownTok);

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
        }, 20, dslRidge, plRidge, pipeRidge);

        // Pre-allocate and permanently bind all static descriptor sets!
        dsStats    = alloc_ds(dslStats);
        dsRedStats = alloc_ds(dslReduce);
        dsRedRidge = alloc_ds(dslReduce);
        dsPart35   = alloc_ds(dslPart35);
        dsProj     = alloc_ds(dslProj);
        dsRidge    = alloc_ds(dslRidge);
        dsTokInit  = alloc_ds(dslTokInit);

        VkDescriptorImageInfo iY0{VK_NULL_HANDLE, imgY0.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iY1{VK_NULL_HANDLE, imgY1.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iL00{VK_NULL_HANDLE, lat0Views[0], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iL10{VK_NULL_HANDLE, lat1Views[0], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bSt{bufStats.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bRd{bufRidge.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bRedOut{bufReduceOut.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bPU{bufProjU.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bQ{bufQuant.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bPart{bufPartOut.buf, 0, VK_WHOLE_SIZE};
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
            VkWriteDescriptorSet w[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRedStats, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bSt, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRedStats, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bRedOut, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRedRidge, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bRd, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsRedRidge, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bRedOut, nullptr},
            };
            vkUpdateDescriptorSets(device, 4, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[4] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPart35, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPart35, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPart35, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bPU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPart35, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPart, nullptr},
            };
            vkUpdateDescriptorSets(device, 4, w, 0, nullptr);
        }
        {
            VkWriteDescriptorSet w[7] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iL00, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iL10, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bPU, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsProj, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPart, nullptr},
            };
            vkUpdateDescriptorSets(device, 7, w, 0, nullptr);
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
        {
            VkDescriptorImageInfo iT0{VK_NULL_HANDLE, tokViews[0], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wt[3] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsTokInit, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsTokInit, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsTokInit, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iT0, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(device, 3, wt, 0, nullptr);
        }
        dsDownTok.resize(capMips > 1 ? capMips - 1 : 0);
        for (uint32_t m = 0; m + 1 < capMips; ++m) {
            dsDownTok[m] = alloc_ds(dslDownTok);
            VkDescriptorImageInfo s0{VK_NULL_HANDLE, lat0Views[m], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo s1{VK_NULL_HANDLE, lat1Views[m], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo d0{VK_NULL_HANDLE, lat0Views[m + 1], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo d1{VK_NULL_HANDLE, lat1Views[m + 1], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo st{VK_NULL_HANDLE, tokViews[m], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo dt{VK_NULL_HANDLE, tokViews[m + 1], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wt[6] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDownTok[m], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &s0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDownTok[m], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &s1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDownTok[m], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &d0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDownTok[m], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &d1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDownTok[m], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &st, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDownTok[m], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dt, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(device, 6, wt, 0, nullptr);
        }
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
        kill_pipe(pipeReduce, plReduce, dslReduce);
        kill_pipe(pipePart35, plPart35, dslPart35);
        kill_pipe(pipeProj, plProj, dslProj);
        kill_pipe(pipeDown, plDown, dslDown);
        kill_pipe(pipeTokInit, plTokInit, dslTokInit);
        kill_pipe(pipeDownTok, plDownTok, dslDownTok);
        kill_pipe(pipeBc7, plBc7, dslBc7);
        kill_pipe(pipeRidge, plRidge, dslRidge);

        for (auto v : lat0Views) if (v) vkDestroyImageView(device, v, nullptr);
        for (auto v : lat1Views) if (v) vkDestroyImageView(device, v, nullptr);
        for (auto v : tokViews) if (v) vkDestroyImageView(device, v, nullptr);
        lat0Views.clear(); lat1Views.clear(); tokViews.clear();

        destroy_img(imgY0); destroy_img(imgY1);
        destroy_img(imgLat0); destroy_img(imgLat1); destroy_img(imgTokMip);
        destroy_buf(bufStats); destroy_buf(bufRidge); destroy_buf(bufQuant); destroy_buf(bufPartOut); destroy_buf(bufReduceOut);
        destroy_buf(bufProjU); destroy_buf(bufBc7Out); destroy_buf(bufStage); destroy_buf(bufReadback);

        if (sampLinearClamp) vkDestroySampler(device, sampLinearClamp, nullptr);
        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        if (tsPool) { vkDestroyQueryPool(device, tsPool, nullptr); tsPool = VK_NULL_HANDLE; }
        if (cmdFence) { vkDestroyFence(device, cmdFence, nullptr); cmdFence = VK_NULL_HANDLE; }
        cmdBuf = VK_NULL_HANDLE;
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        {
            std::lock_guard<std::mutex> lk(poolMtx);
            poolStop = true;
        }
        poolCv.notify_all();
        for (auto& w : poolWorkers) if (w.joinable()) w.join();
        poolWorkers.clear();
        initialized = false;
    }

    double prof_pack_ms = 0.0, prof_sub1_ms = 0.0, prof_sub2_ms = 0.0, prof_sub3_ms = 0.0, prof_cpu_ms = 0.0;
    double prof_s3_down_ms = 0.0, prof_s3_bc7_ms = 0.0, prof_s3_cpy_ms = 0.0, prof_s3_rdg_ms = 0.0;
    void reset_prof() {
        prof_pack_ms = prof_sub1_ms = prof_sub2_ms = prof_sub3_ms = prof_cpu_ms = 0.0;
        prof_s3_down_ms = prof_s3_bc7_ms = prof_s3_cpy_ms = prof_s3_rdg_ms = 0.0;
        prefetchedSrc = nullptr;
    }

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

    // Zero-copy GPU synthesis scratch targets (RGBA8_UNORM, permanently in VK_IMAGE_LAYOUT_GENERAL):
    //   imgY0 = (albedoR, albedoG, albedoB, nx*0.5+0.5)
    //   imgY1 = (ny*0.5+0.5, roughness, metallic, ch7)
    // Callers can write procedurally synthesized PBR maps directly into scratch_y0_view()/scratch_y1_view()
    // via a compute shader and immediately invoke encode_from_gpu_images_adaptive() with zero CPU/PCIe round-trip!
    VkImage scratch_y0_image() const { return imgY0.img; }
    VkImage scratch_y1_image() const { return imgY1.img; }
    VkImageView scratch_y0_view() const { return imgY0.view; }
    VkImageView scratch_y1_view() const { return imgY1.view; }

    // Fixed-ratio encode directly into caller's pre-allocated BC7 images (dstP0, dstP1).
    uint64_t encode_to_gpu_images(const PBRTexture& src, bool hasCh7, int plane1_div,
                                  VkImage dstP0, VkImageView dstP0View,
                                  VkImage dstP1, VkImageView dstP1View,
                                  float outM0[8][4], float outM1[8][4], float outBias[8],
                                  JtcDirectBC7Asset* outAsset = nullptr,
                                  const PBRTexture* nextSrc = nullptr,
                                  bool toksvigNormals = false,
                                  float* outLatMean0 = nullptr,
                                  float* outLatMean1 = nullptr) {
        auto allocFixed = [&](int, int, int, int, int,
                              VkImage& p0, VkImageView& v0, VkImage& p1, VkImageView& v1) {
            p0 = dstP0; v0 = dstP0View; p1 = dstP1; v1 = dstP1View;
        };
        return encode_core(&src, src.width, src.height, hasCh7, plane1_div, 0.0, allocFixed,
                           outM0, outM1, outBias, nullptr, outAsset, nextSrc,
                           toksvigNormals, outLatMean0, outLatMean1, VK_NULL_HANDLE, VK_NULL_HANDLE);
    }

    // Per-material Rate-Distortion Adaptive encode:
    //   Pass 1 computes exact covTot, covHi2 (2x2), and covHi4 (4x4) in one dispatch.
    //   The host Eckart-Young-Mirsky oracle picks chosenDiv in {0 (1x1 const, 8.0 bpp),
    //   4 (1/4x, 8.5 bpp), 2 (1/2x, 10.0 bpp), 1 (1x, 16.0 bpp)} minimizing:
    //       D_tail(div) / sum(chW^2) + rdLambda * R_plane1(div)
    //   then invokes allocDst(chosenDiv, numMips0, w1, h1, numMips1, dstP0, v0, dstP1, v1)
    //   so the caller allocates Plane 1 at the exact chosen resolution!
    using AllocDstFn = std::function<void(int chosenDiv, int numMips0, int w1, int h1, int numMips1,
                                          VkImage& dstP0, VkImageView& dstP0View,
                                          VkImage& dstP1, VkImageView& dstP1View)>;

    uint64_t encode_to_gpu_images_adaptive(const PBRTexture& src, bool hasCh7, double rdLambda,
                                           const AllocDstFn& allocDst,
                                           float outM0[8][4], float outM1[8][4], float outBias[8],
                                           int* outChosenDiv = nullptr,
                                           JtcDirectBC7Asset* outAsset = nullptr,
                                           const PBRTexture* nextSrc = nullptr,
                                           bool toksvigNormals = false,
                                           float* outLatMean0 = nullptr,
                                           float* outLatMean1 = nullptr) {
        return encode_core(&src, src.width, src.height, hasCh7, /*req_plane1_div=*/0, rdLambda, allocDst,
                           outM0, outM1, outBias, outChosenDiv, outAsset, nextSrc,
                           toksvigNormals, outLatMean0, outLatMean1, VK_NULL_HANDLE, VK_NULL_HANDLE);
    }

    // Zero-copy GPU-resident image encode (fixed plane1_div):
    //   If gpuSrcY0 == VK_NULL_HANDLE, reads directly from scratch_y0_image()/scratch_y1_image().
    //   Otherwise copies on-GPU from gpuSrcY0/gpuSrcY1 (assumed in GENERAL layout) into scratch images.
    uint64_t encode_from_gpu_images(int W0, int H0, bool hasCh7, int plane1_div,
                                    VkImage dstP0, VkImageView dstP0View,
                                    VkImage dstP1, VkImageView dstP1View,
                                    float outM0[8][4], float outM1[8][4], float outBias[8],
                                    bool toksvigNormals = false,
                                    float* outLatMean0 = nullptr,
                                    float* outLatMean1 = nullptr,
                                    VkImage gpuSrcY0 = VK_NULL_HANDLE,
                                    VkImage gpuSrcY1 = VK_NULL_HANDLE) {
        auto allocFixed = [&](int, int, int, int, int,
                              VkImage& p0, VkImageView& v0, VkImage& p1, VkImageView& v1) {
            p0 = dstP0; v0 = dstP0View; p1 = dstP1; v1 = dstP1View;
        };
        return encode_core(nullptr, W0, H0, hasCh7, plane1_div, 0.0, allocFixed,
                           outM0, outM1, outBias, nullptr, nullptr, nullptr,
                           toksvigNormals, outLatMean0, outLatMean1, gpuSrcY0, gpuSrcY1);
    }

    // Zero-copy GPU-resident image RD-Adaptive encode (with optional Toksvig normal-to-roughness mip filtering
    // and normalized latent mean export for variance-preserving hex-tiling!).
    uint64_t encode_from_gpu_images_adaptive(int W0, int H0, bool hasCh7, double rdLambda,
                                             const AllocDstFn& allocDst,
                                             float outM0[8][4], float outM1[8][4], float outBias[8],
                                             int* outChosenDiv = nullptr,
                                             bool toksvigNormals = false,
                                             float* outLatMean0 = nullptr,
                                             float* outLatMean1 = nullptr,
                                             VkImage gpuSrcY0 = VK_NULL_HANDLE,
                                             VkImage gpuSrcY1 = VK_NULL_HANDLE) {
        return encode_core(nullptr, W0, H0, hasCh7, /*req_plane1_div=*/0, rdLambda, allocDst,
                           outM0, outM1, outBias, outChosenDiv, nullptr, nullptr,
                           toksvigNormals, outLatMean0, outLatMean1, gpuSrcY0, gpuSrcY1);
    }

    void pack_pbr_to_stage(const PBRTexture& tex, size_t slotByteOff) {
        const size_t n0 = size_t(tex.width) * tex.height;
        const size_t p1Off = (n0 * 4 + 31) & ~size_t(31);
        uint8_t* p0 = static_cast<uint8_t*>(stagePtr) + slotByteOff;
        uint8_t* p1 = p0 + p1Off;
        const float* c0 = tex.ch[0].data(), *c1 = tex.ch[1].data(), *c2 = tex.ch[2].data(), *c3 = tex.ch[3].data();
        const float* c4 = tex.ch[4].data(), *c5 = tex.ch[5].data(), *c6 = tex.ch[6].data(), *c7 = tex.ch[7].data();
        auto pack_range = [&](size_t i0, size_t i1) {
            auto q8 = [](float v) -> uint8_t {
                float cl = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                return uint8_t(cl * 255.0f + 0.5f);
            };
#if defined(__AVX2__)
            const __m256 vZero = _mm256_setzero_ps();
            const __m256 vOne  = _mm256_set1_ps(1.0f);
            const __m256 vHalf = _mm256_set1_ps(0.5f);
            const __m256 vScale = _mm256_set1_ps(255.0f);
            auto cvt8 = [&](__m256 x) -> __m256i {
                __m256 cl = _mm256_min_ps(vOne, _mm256_max_ps(vZero, x));
                return _mm256_cvtps_epi32(_mm256_mul_ps(cl, vScale));
            };
            auto packPlane = [&](uint8_t* dst, const float* a, const float* b, const float* c, const float* d,
                                 bool mapA, bool mapD) {
                size_t i = i0;
                for (; i + 8 <= i1; i += 8) {
                    __m256 fa = _mm256_loadu_ps(a + i);
                    if (mapA) fa = _mm256_fmadd_ps(fa, vHalf, vHalf);
                    __m256 fb = _mm256_loadu_ps(b + i);
                    __m256 fc = _mm256_loadu_ps(c + i);
                    __m256 fd = _mm256_loadu_ps(d + i);
                    if (mapD) fd = _mm256_fmadd_ps(fd, vHalf, vHalf);
                    __m256i px = _mm256_or_si256(
                        _mm256_or_si256(cvt8(fa), _mm256_slli_epi32(cvt8(fb), 8)),
                        _mm256_or_si256(_mm256_slli_epi32(cvt8(fc), 16), _mm256_slli_epi32(cvt8(fd), 24))
                    );
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i * 4), px);
                }
                for (; i < i1; ++i) {
                    uint8_t* o = dst + i * 4;
                    o[0] = q8(mapA ? (a[i] * 0.5f + 0.5f) : a[i]);
                    o[1] = q8(b[i]);
                    o[2] = q8(c[i]);
                    o[3] = q8(mapD ? (d[i] * 0.5f + 0.5f) : d[i]);
                }
            };
            packPlane(p0, c0, c1, c2, c3, false, true);
            packPlane(p1, c4, c5, c6, c7, true, false);
#else
            for (size_t i = i0; i < i1; ++i) {
                uint8_t* d = p0 + i * 4;
                d[0] = q8(c0[i]); d[1] = q8(c1[i]); d[2] = q8(c2[i]); d[3] = q8(c3[i] * 0.5f + 0.5f);
            }
            for (size_t i = i0; i < i1; ++i) {
                uint8_t* d = p1 + i * 4;
                d[0] = q8(c4[i] * 0.5f + 0.5f); d[1] = q8(c5[i]); d[2] = q8(c6[i]); d[3] = q8(c7[i]);
            }
#endif
        };
        if (n0 >= 32768 && poolN > 1) {
            run_parallel([&](int t, int nT) {
                size_t a = ((n0 * size_t(t)) / size_t(nT)) & ~size_t(7);
                size_t b = (t + 1 == nT) ? n0 : (((n0 * size_t(t + 1)) / size_t(nT)) & ~size_t(7));
                pack_range(a, b);
            });
        } else {
            pack_range(0, n0);
        }
#if defined(__AVX2__)
        _mm_sfence();
#endif
    }

    uint64_t encode_core(const PBRTexture* cpuSrc, int W0, int H0, bool hasCh7, int req_plane1_div, double rdLambda,
                         const AllocDstFn& allocDst,
                         float outM0[8][4], float outM1[8][4], float outBias[8],
                         int* outChosenDiv = nullptr,
                         JtcDirectBC7Asset* outAsset = nullptr,
                         const PBRTexture* nextSrc = nullptr,
                         bool toksvigNormals = false,
                         float* outLatMean0 = nullptr,
                         float* outLatMean1 = nullptr,
                         VkImage gpuSrcY0 = VK_NULL_HANDLE,
                         VkImage gpuSrcY1 = VK_NULL_HANDLE) {
        const bool isAdaptive = (req_plane1_div == 0);
        const int initDiv = isAdaptive ? 2 : req_plane1_div;
        const int initMips = compute_num_mips(W0, H0, initDiv);
        const int initDivShift = (initDiv == 4) ? 2 : ((initDiv == 2) ? 1 : 0);

        // Tiny / oversized fallback to CPU (e.g., 1x1 or 4x4 uniform materials take < 0.05 ms on CPU!)
        if (cpuSrc && (W0 < 16 || H0 < 16 || uint32_t(W0) > capDim || uint32_t(H0) > capDim ||
            uint32_t(initMips + initDivShift) > capMips)) {
            prefetchedSrc = nullptr;
            int fallbackDiv = isAdaptive ? 1 : req_plane1_div;
            int fmips = compute_num_mips(W0, H0, fallbackDiv);
            int fw1 = std::max(1, W0 / fallbackDiv);
            int fh1 = std::max(1, H0 / fallbackDiv);
            VkImage dstP0 = VK_NULL_HANDLE, dstP1 = VK_NULL_HANDLE;
            VkImageView dstP0View = VK_NULL_HANDLE, dstP1View = VK_NULL_HANDLE;
            allocDst(fallbackDiv, fmips, fw1, fh1, fmips, dstP0, dstP0View, dstP1, dstP1View);
            if (outChosenDiv) *outChosenDiv = fallbackDiv;
            if (outLatMean0) for (int c = 0; c < 4; ++c) outLatMean0[c] = 0.5f;
            if (outLatMean1) for (int c = 0; c < 4; ++c) outLatMean1[c] = 0.5f;

            JtcDirectBC7Config cfg;
            cfg.name = "JTC-Direct-BC7";
            cfg.plane1_div = fallbackDiv;
            cfg.plane1_bc7 = true;
            cfg.plane0_bc5_pair = false;
            JtcDirectBC7Asset a = encode_jtc_direct_bc7(*cpuSrc, hasCh7, cfg);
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
        double sumChW2 = 0.0;
        for (int c = 0; c < 8; ++c) sumChW2 += double(chW[c]) * double(chW[c]);

        // -------------------------------------------------------------------
        // Submit 1: Pack PBRTexture -> 2 x RGBA8_UNORM (or use zero-copy GPU input!) & Run Pass 1 (STATS)
        // -------------------------------------------------------------------
        const size_t p1Off = (n0 * 4 + 31) & ~size_t(31);
        int curStageSlot = 0;
        auto tp0 = std::chrono::steady_clock::now();
        if (cpuSrc) {
            if (prefetchedSrc == cpuSrc) {
                curStageSlot = prefetchedSlot;
                prefetchedSrc = nullptr;
            } else {
                prefetchedSrc = nullptr;
                pack_pbr_to_stage(*cpuSrc, 0);
            }
        } else {
            prefetchedSrc = nullptr;
        }
        const size_t curStageOff = size_t(curStageSlot) * stageSlotBytes;
        auto tp1 = std::chrono::steady_clock::now();
        prof_pack_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        const uint32_t gx = uint32_t((W0 + 15) / 16);
        const uint32_t gy = uint32_t((H0 + 15) / 16);
        // Tile-strided sampling for STATS & RIDGE on large textures (>= 512x512):
        //   2048x2048 -> 32x32=1024 tiles = 262,144 exact pixels (344k multi-mip samples!)
        //   1024x1024 -> 32x32=1024 tiles = 262,144 exact pixels
        //    512x512  -> 16x16= 256 tiles =  65,536 exact pixels
        //   >=2048x2048 -> wgStep=8 (1/64 tiles = 65,536 hash-jittered px)
        //   >=1024x1024 -> wgStep=4 (1/16 tiles = 65,536 hash-jittered px)
        //    >=512x512  -> wgStep=2 (1/4  tiles = 65,536 hash-jittered px)
        //    <=256x256  -> wgStep=1 (100% of pixels!)
        const uint32_t minG = std::min(gx, gy);
        const uint32_t wgStep = (minG >= 128u) ? 8u : ((minG >= 64u) ? 4u : ((minG >= 32u) ? 2u : 1u));
        const uint32_t sgx = (gx + wgStep - 1u) / wgStep;
        const uint32_t sgy = (gy + wgStep - 1u) / wgStep;
        const uint32_t numStatWG = sgx * sgy;
        double sampledN = 0.0;
        for (uint32_t sy = 0; sy < sgy; ++sy) {
            uint32_t ty0 = sy * wgStep;
            uint32_t spanY = std::min(wgStep, gy - ty0);
            for (uint32_t sx = 0; sx < sgx; ++sx) {
                uint32_t tx0 = sx * wgStep;
                uint32_t spanX = std::min(wgStep, gx - tx0);
                uint32_t h = sx * 374761393u ^ sy * 668265263u;
                h = (h ^ (h >> 13u)) * 1274126177u;
                uint32_t tx = tx0 + (h % spanX);
                uint32_t ty = ty0 + ((h >> 16u) % spanY);
                int wTile = std::min(16, W0 - int(tx * 16u));
                int hTile = std::min(16, H0 - int(ty * 16u));
                if (wTile > 0 && hTile > 0) sampledN += double(wTile) * double(hTile);
            }
        }
        sampledN = std::max(1.0, sampledN);

        const int statMode = (isAdaptive || req_plane1_div == 2) ? 3 : ((req_plane1_div == 4) ? 2 : 0);
        const uint32_t wgStrideV4 = (statMode == 3) ? 29u : ((statMode == 0) ? 11u : 20u);
        const size_t statsRedBytes = size_t(wgStrideV4) * 16;

        {
            VkCommandBuffer cmd = begin_cmd();
            if (cpuSrc) {
                barrier_img(cmd, imgY0.img, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                barrier_img(cmd, imgY1.img, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

                VkBufferImageCopy r0{};
                r0.bufferOffset = curStageOff;
                r0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r0.imageExtent = {uint32_t(W0), uint32_t(H0), 1};
                VkBufferImageCopy r1 = r0;
                r1.bufferOffset = curStageOff + p1Off;
                vkCmdCopyBufferToImage(cmd, bufStage.buf, imgY0.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r0);
                vkCmdCopyBufferToImage(cmd, bufStage.buf, imgY1.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r1);

                barrier_img(cmd, imgY0.img, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                barrier_img(cmd, imgY1.img, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            } else if (gpuSrcY0 != VK_NULL_HANDLE && gpuSrcY1 != VK_NULL_HANDLE &&
                       (gpuSrcY0 != imgY0.img || gpuSrcY1 != imgY1.img)) {
                barrier_img(cmd, gpuSrcY0, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                barrier_img(cmd, gpuSrcY1, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                barrier_img(cmd, imgY0.img, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                barrier_img(cmd, imgY1.img, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                VkImageCopy ic{};
                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ic.extent = {uint32_t(W0), uint32_t(H0), 1};
                vkCmdCopyImage(cmd, gpuSrcY0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, imgY0.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                vkCmdCopyImage(cmd, gpuSrcY1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, imgY1.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                barrier_img(cmd, gpuSrcY0, 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
                barrier_img(cmd, gpuSrcY1, 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
                barrier_img(cmd, imgY0.img, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                barrier_img(cmd, imgY1.img, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            } else {
                barrier_comp(cmd);
            }

            int pc1[5] = {W0, H0, statMode, int(wgStrideV4), int(wgStep)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeStats);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plStats, 0, 1, &dsStats, 0, nullptr);
            vkCmdPushConstants(cmd, plStats, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
            vkCmdDispatch(cmd, sgx, sgy, 1);

            barrier_comp(cmd);
            uint32_t pcRed[2] = {numStatWG, wgStrideV4};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeReduce);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plReduce, 0, 1, &dsRedStats, 0, nullptr);
            vkCmdPushConstants(cmd, plReduce, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcRed), pcRed);
            vkCmdDispatch(cmd, wgStrideV4, 1, 1);

            barrier_comp_to_xfer(cmd);
            VkBufferCopy cpy{0, 0, statsRedBytes};
            vkCmdCopyBuffer(cmd, bufReduceOut.buf, bufReadback.buf, 1, &cpy);
            end_submit_wait(cmd);
        }
        auto tp2 = std::chrono::steady_clock::now();
        prof_sub1_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();

        // Read single GPU-reduced stats row (<= 464 bytes, ZERO CPU workgroup summation!)
        double sumY[8]{}, sumYY[36]{}, sumH2[36]{}, sumH4[36]{};
        {
            const float* row = static_cast<const float*>(readbackPtr);
            for (int i = 0; i < 8; ++i) sumY[i] = double(row[i]);
            for (int i = 0; i < 36; ++i) sumYY[i] = double(row[8 + i]);
            if (statMode == 1) {
                for (int i = 0; i < 36; ++i) sumH2[i] = double(row[44 + i]);
            } else if (statMode == 2) {
                for (int i = 0; i < 36; ++i) sumH4[i] = double(row[44 + i]);
            } else if (statMode == 3) {
                for (int i = 0; i < 36; ++i) sumH2[i] = double(row[44 + i]);
                for (int i = 0; i < 36; ++i) sumH4[i] = double(row[80 + i]);
            }
        }
        double mean[8]{}, covTot[8][8]{}, covHi2[8][8]{}, covHi4[8][8]{};
        for (int i = 0; i < 8; ++i) mean[i] = sumY[i] / sampledN;
        {
            int k = 0;
            for (int r = 0; r < 8; ++r) {
                for (int c = r; c < 8; ++c, ++k) {
                    double ww = double(chW[r]) * double(chW[c]);
                    double cv = (sumYY[k] / sampledN) - mean[r] * mean[c];
                    covTot[r][c] = covTot[c][r] = cv * ww;
                    covHi2[r][c] = covHi2[c][r] = (sumH2[k] / sampledN) * ww;
                    covHi4[r][c] = covHi4[c][r] = (sumH4[k] / sampledN) * ww;
                }
            }
        }

        // Helper: symmetric Jacobi eigendecomposition (returns eigenvectors in cols of V, eigenvalues on diag of A)
        auto jacobi = [](int N, double* A, double* V) {
            for (int i = 0; i < N * N; ++i) V[i] = 0.0;
            for (int i = 0; i < N; ++i) V[i * N + i] = 1.0;
            for (int sweep = 0; sweep < 60; ++sweep) {
                int p = 0, q = 1;
                double maxOff = 0.0;
                for (int r = 0; r < N; ++r)
                    for (int c = r + 1; c < N; ++c)
                        if (std::abs(A[r * N + c]) > maxOff) { maxOff = std::abs(A[r * N + c]); p = r; q = c; }
                if (maxOff < 1e-12) break;
                double tau = (A[q * N + q] - A[p * N + p]) / (2.0 * A[p * N + q]);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double cs = 1.0 / std::sqrt(1.0 + t * t), sn = t * cs;
                double app = A[p * N + p], aqq = A[q * N + q], apq = A[p * N + q];
                A[p * N + p] = app - t * apq;
                A[q * N + q] = aqq + t * apq;
                A[p * N + q] = A[q * N + p] = 0.0;
                for (int r = 0; r < N; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * N + p], arq = A[r * N + q];
                    A[r * N + p] = A[p * N + r] = cs * arp - sn * arq;
                    A[r * N + q] = A[q * N + r] = sn * arp + cs * arq;
                }
                for (int r = 0; r < N; ++r) {
                    double vrp = V[r * N + p], vrq = V[r * N + q];
                    V[r * N + p] = cs * vrp - sn * vrq;
                    V[r * N + q] = sn * vrp + cs * vrq;
                }
            }
        };

        auto sorted_eigs = [&](const double M[8][8], double ev[8]) {
            double A[64], V[64];
            for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) A[r * 8 + c] = M[r][c];
            jacobi(8, A, V);
            double invW = 1.0 / std::max(1e-9, sumChW2);
            for (int i = 0; i < 8; ++i) ev[i] = std::max(0.0, A[i * 8 + i]) * invW;
            std::sort(ev, ev + 8, std::greater<double>());
        };

        // Choose plane1_div: fixed or Lagrangian RD-optimal over {0 (1x1 const), 4 (1/4x), 2 (1/2x), 1 (1x)}
        // Models BOTH:
        //   1. Exact Eckart-Young-Mirsky tail downsampling MSE (sum of bottom-4 eigenvalues)
        //   2. Within-4x4-BC7-block cross-channel contention (evHi4[2]+evHi4[3] when modes 0..3
        //      share one 4-ch BC7 block vs evHi4[4..7] when interleaved across two 1x BC7 blocks!)
        int plane1_div = req_plane1_div;
        if (isAdaptive) {
            double evTot[8], evHi2[8], evHi4[8];
            sorted_eigs(covTot, evTot);
            sorted_eigs(covHi2, evHi2);
            sorted_eigs(covHi4, evHi4);
            // Multi-mip RD distortion model (reflects hardware mipmapped sampling across Mips 0, 1, 2+):
            //   - 1x1 const (div=0): suffers dTailConst at ALL mips (1.0x)
            //   - 1/4x (div=4):      suffers dTail4x at Mip 0 + (dTail4x - dTail2x) at Mip 1, 0 at Mip 2+
            //   - 1/2x (div=2):      suffers dTail2x at Mip 0, 0 at Mip 1+
            //   - BC7 4-ch contention occurs at ALL mips (Mip 0 ~ evHi4; Mips 1+ span 8x8..64x64 ~ evTot)
            const double dTailConst = evTot[4] + evTot[5] + evTot[6] + evTot[7];
            const double dTail4x    = evHi4[4] + evHi4[5] + evHi4[6] + evHi4[7];
            const double dTail2x    = evHi2[4] + evHi2[5] + evHi2[6] + evHi2[7];
            const double dDown4x    = 0.55 * dTail4x + 0.25 * std::max(0.0, dTail4x - dTail2x);
            const double dDown2x    = 0.55 * dTail2x;
            const double dPack1Plane = 0.08 * (evHi4[2] + evHi4[3]) + 0.04 * (evTot[2] + evTot[3]);
            const double dPack2Plane = 0.08 * (evHi4[4] + evHi4[5] + evHi4[6] + evHi4[7])
                                     + 0.04 * (evTot[4] + evTot[5] + evTot[6] + evTot[7]);

            struct Cand { int div; double dist; double bpp; };
            std::vector<Cand> cands;
            cands.push_back({0, dTailConst + dPack1Plane, 0.0});
            if (std::min(W0, H0) >= 16) cands.push_back({4, dDown4x + dPack1Plane, 0.5});
            if (std::min(W0, H0) >= 8)  cands.push_back({2, dDown2x + dPack1Plane, 2.0});
            cands.push_back({1, dPack2Plane, 8.0});

            double bestJ = 1e300;
            plane1_div = 2;
            for (const auto& ca : cands) {
                double J = ca.dist + rdLambda * ca.bpp;
                if (J < bestJ) { bestJ = J; plane1_div = ca.div; }
            }
        }
        if (outChosenDiv) *outChosenDiv = plane1_div;

        const bool p1Const = (plane1_div == 0);
        const int numMips0 = p1Const ? compute_num_mips(W0, H0, 1) : compute_num_mips(W0, H0, plane1_div);
        const int numMips1 = p1Const ? 1 : numMips0;
        const int divShift = (plane1_div == 4) ? 2 : ((plane1_div == 2) ? 1 : 0);
        const int w1Base = p1Const ? 4 : std::max(1, W0 / plane1_div);
        const int h1Base = p1Const ? 4 : std::max(1, H0 / plane1_div);

        // Allocate/bind destination BC7 images now that chosenDiv is known!
        VkImage dstP0 = VK_NULL_HANDLE, dstP1 = VK_NULL_HANDLE;
        VkImageView dstP0View = VK_NULL_HANDLE, dstP1View = VK_NULL_HANDLE;
        allocDst(plane1_div, numMips0, w1Base, h1Base, numMips1, dstP0, dstP0View, dstP1, dstP1View);

        double Vfinal[8][8]{};
        double eigVar[8]{};
        bool useGpuPart = false;
        constexpr double alphaBc7 = 0.10;
        if (plane1_div == 1) {
            // 1x+1x: diagonalize covTot (minimizes global bounding-box spans for 7/5-bit BC7
            // endpoints), then solve for the optimal 4+4 channel partition across all C(8,4)/2 = 35
            // splits 100% on GPU Compute (SHADER_DIR_ENC_PART35 inside Submit 2, zero CPU pixel reads!).
            double A[64], V[64];
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < 8; ++c)
                    A[r * 8 + c] = covTot[r][c];
            jacobi(8, A, V);
            std::array<int, 8> eigOrd = {0, 1, 2, 3, 4, 5, 6, 7};
            std::sort(eigOrd.begin(), eigOrd.end(), [&](int a, int b) { return A[a * 8 + a] > A[b * 8 + b]; });
            double Vord[8][8];
            for (int k = 0; k < 8; ++k) {
                int col = eigOrd[k];
                eigVar[k] = std::max(0.0, A[col * 8 + col]);
                for (int r = 0; r < 8; ++r) Vord[r][k] = V[r * 8 + col];
            }

            if (W0 >= 16 && H0 >= 16) {
                useGpuPart = true;
                for (int k = 0; k < 8; ++k)
                    for (int r = 0; r < 8; ++r) Vfinal[r][k] = Vord[r][k];
            } else {
                const int fallbackPerm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
                for (int k = 0; k < 8; ++k) {
                    int col = fallbackPerm[k];
                    for (int r = 0; r < 8; ++r) Vfinal[r][k] = Vord[r][col];
                }
            }
        } else if (p1Const) {
            // 1x+const (div==0): keep exact Eckart-Young-Mirsky top-4 covTot subspace in Plane 0,
            // then rotate INSIDE that 4D subspace to diagonalize within-4x4-BC7-block covariance!
            double A[64], V[64];
            for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) A[r * 8 + c] = covTot[r][c];
            jacobi(8, A, V);
            std::array<int, 8> eigOrd = {0, 1, 2, 3, 4, 5, 6, 7};
            std::sort(eigOrd.begin(), eigOrd.end(), [&](int a, int b) { return A[a * 8 + a] > A[b * 8 + b]; });
            double U[8][4]{};
            for (int k = 0; k < 4; ++k) {
                int col = eigOrd[k];
                for (int r = 0; r < 8; ++r) U[r][k] = V[r * 8 + col];
            }
            double S[16]{}, Q[16]{};
            for (int i = 0; i < 4; ++i) {
                for (int j = i; j < 4; ++j) {
                    double acc = 0.0;
                    for (int r = 0; r < 8; ++r) {
                        double uir = U[r][i];
                        for (int c = 0; c < 8; ++c)
                            acc += uir * (covHi4[r][c] + alphaBc7 * covTot[r][c]) * U[c][j];
                    }
                    S[i * 4 + j] = S[j * 4 + i] = acc;
                }
            }
            jacobi(4, S, Q);
            std::array<int, 4> ord4 = {0, 1, 2, 3};
            std::sort(ord4.begin(), ord4.end(), [&](int a, int b) { return S[a * 4 + a] > S[b * 4 + b]; });
            for (int k = 0; k < 4; ++k) {
                int qc = ord4[k];
                for (int r = 0; r < 8; ++r) {
                    double acc = 0.0;
                    for (int m = 0; m < 4; ++m) acc += U[r][m] * Q[m * 4 + qc];
                    Vfinal[r][k] = acc;
                }
            }
            for (int k = 4; k < 8; ++k) {
                int col = eigOrd[k];
                for (int r = 0; r < 8; ++r) Vfinal[r][k] = V[r * 8 + col];
            }
        } else {
            // Multi-scale (1x + 1/div x):
            //   1. Eckart-Young-Mirsky optimal 4D subspace split via Sigma_blend = Sigma_high + alpha * Sigma_tot
            //      (keeps highest spatial-frequency + quantization-critical modes in 1x Plane 0,
            //       and puts the spatially smoothest orthogonal 4D subspace in 1/div x Plane 1!)
            //   2. Inside 1x Plane 0, diagonalize within-4x4-BC7-block covariance (covHi4 + alphaBc7 * covTot)
            //      to align local variation with BC7 Mode 5/4 rotation axes; inside downsampled Plane 1,
            //      diagonalize covTot (since 4x4 BC7 blocks span 8x8/16x16 texels).
            const auto& covHiSel = (plane1_div == 4) ? covHi4 : covHi2;
            const double alpha = 0.05;
            double A[64], V[64];
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < 8; ++c)
                    A[r * 8 + c] = covHiSel[r][c] + alpha * covTot[r][c];
            jacobi(8, A, V);
            std::array<int, 8> eigOrd = {0, 1, 2, 3, 4, 5, 6, 7};
            std::sort(eigOrd.begin(), eigOrd.end(), [&](int a, int b) { return A[a * 8 + a] > A[b * 8 + b]; });

            for (int plane = 0; plane < 2; ++plane) {
                double U[8][4]{};
                for (int k = 0; k < 4; ++k) {
                    int col = eigOrd[plane * 4 + k];
                    for (int r = 0; r < 8; ++r) U[r][k] = V[r * 8 + col];
                }
                double S[16]{}, Q[16]{};
                for (int i = 0; i < 4; ++i) {
                    for (int j = i; j < 4; ++j) {
                        double acc = 0.0;
                        for (int r = 0; r < 8; ++r) {
                            double uir = U[r][i];
                            for (int c = 0; c < 8; ++c) {
                                double cv = (plane == 0)
                                    ? (covHi4[r][c] + alphaBc7 * covTot[r][c])
                                    : covTot[r][c];
                                acc += uir * cv * U[c][j];
                            }
                        }
                        S[i * 4 + j] = S[j * 4 + i] = acc;
                    }
                }
                jacobi(4, S, Q);
                std::array<int, 4> ord4 = {0, 1, 2, 3};
                std::sort(ord4.begin(), ord4.end(), [&](int a, int b) { return S[a * 4 + a] > S[b * 4 + b]; });
                for (int k = 0; k < 4; ++k) {
                    int qc = ord4[k];
                    for (int r = 0; r < 8; ++r) {
                        double acc = 0.0;
                        for (int m = 0; m < 4; ++m) acc += U[r][m] * Q[m * 4 + qc];
                        Vfinal[r][plane * 4 + k] = acc;
                    }
                }
            }
        }

        double Wmat[8][8]{}, Fmat[8][8]{};
        for (int k = 0; k < 8; ++k) {
            for (int r = 0; r < 8; ++r) {
                double b = (chW[r] > 1e-6f) ? (Vfinal[r][k] / double(chW[r])) : 0.0;
                Wmat[r][k] = b;
                Fmat[k][r] = b * double(chW[r] * chW[r]);
            }
        }

        // -------------------------------------------------------------------
        // Submit 2: Optional GPU 35-Partition Solver (Pass 1b) + Pass 2 (PROJECT Mip 0 -> imgLat0/1 + Strided Quant Samples)
        // -------------------------------------------------------------------
        ProjUData pu{};
        for (int i = 0; i < 4; ++i) {
            pu.mean0[i] = float(mean[i]);
            pu.mean1[i] = float(mean[4 + i]);
            pu.eigVar0[i] = float(eigVar[i]);
            pu.eigVar1[i] = float(eigVar[4 + i]);
        }
        for (int k = 0; k < 8; ++k) {
            for (int i = 0; i < 4; ++i) {
                pu.F0[k][i] = float(Fmat[k][i]);
                pu.F1[k][i] = float(Fmat[k][4 + i]);
            }
        }
        std::memcpy(projUPtr, &pu, sizeof(pu));

        int stride = 1;
        while (((W0 + stride - 1) / stride) * ((H0 + stride - 1) / stride) > 4096) stride <<= 1;
        int sampW = (W0 + stride - 1) / stride;
        int sampH = (H0 + stride - 1) / stride;
        size_t nSamp = size_t(sampW) * sampH;
        size_t qBytes = nSamp * 2 * 16;

        auto tp3 = std::chrono::steady_clock::now();
        prof_cpu_ms += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
        {
            VkCommandBuffer cmd = begin_cmd();
            if (useGpuPart) {
                int pcPart[4] = {W0, H0, std::min(16, W0 / 4), std::min(16, H0 / 4)};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipePart35);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plPart35, 0, 1, &dsPart35, 0, nullptr);
                vkCmdPushConstants(cmd, plPart35, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcPart), pcPart);
                vkCmdDispatch(cmd, 1, 1, 1);
                barrier_comp(cmd);
            }

            int pc2[5] = {W0, H0, stride, sampW, useGpuPart ? 1 : 0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeProj);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plProj, 0, 1, &dsProj, 0, nullptr);
            vkCmdPushConstants(cmd, plProj, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), pc2);
            vkCmdDispatch(cmd, gx, gy, 1);

            barrier_comp_to_xfer(cmd);
            VkBufferCopy cpy{0, 0, qBytes};
            vkCmdCopyBuffer(cmd, bufQuant.buf, bufReadback.buf, 1, &cpy);
            if (useGpuPart) {
                VkBufferCopy cpyPart{0, qBytes, 32};
                vkCmdCopyBuffer(cmd, bufPartOut.buf, bufReadback.buf, 1, &cpyPart);
            }
            end_submit_wait(cmd);
        }
        auto tp4 = std::chrono::steady_clock::now();
        prof_sub2_ms += std::chrono::duration<double, std::milli>(tp4 - tp3).count();

        if (useGpuPart) {
            int32_t perm[8];
            std::memcpy(perm, static_cast<const uint8_t*>(readbackPtr) + qBytes, sizeof(perm));
            double Worig[8][8];
            std::memcpy(Worig, Wmat, sizeof(Worig));
            for (int k = 0; k < 8; ++k) {
                int col = std::clamp(int(perm[k]), 0, 7);
                for (int r = 0; r < 8; ++r) Wmat[r][k] = Worig[r][col];
            }
        }

        // Compute RD-optimal [lo, hi] per latent channel:
        //   min_{a,b}  MSE_clip(a, b) + alpha_q * (b - a)^2
        // where alpha_q = 2.0e-5 models BC7's normalized 4-channel quantization variance (~47 dB).
        // Automatically preserves sparse high-contrast features (e.g. bevel normals, mortar seams)
        // while trimming negligible extreme Gaussian tails to maximize BC7 resolution.
        float lo[8]{}, hi[8]{}, invSpan[8]{};
        {
            const float* qs = static_cast<const float*>(readbackPtr);
            std::vector<float> tmp(nSamp);
            constexpr double alphaQ = 2.0e-5;
            constexpr double fracs[] = {0.0, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005};
            const double invN = 1.0 / double(std::max<size_t>(1, nSamp));
            const size_t maxTail = (nSamp > 2) ? std::min<size_t>(nSamp / 2 - 1, size_t(double(nSamp - 1) * 0.005)) : 0;
            const size_t minHiIdx = (nSamp > 1) ? ((nSamp - 1) - maxTail) : 0;
            std::vector<double> loP1(maxTail + 2, 0.0), loP2(maxTail + 2, 0.0);
            std::vector<double> hiS1(maxTail + 2, 0.0), hiS2(maxTail + 2, 0.0);
            for (int k = 0; k < 8; ++k) {
                for (size_t i = 0; i < nSamp; ++i) tmp[i] = qs[i * 8 + k];
                // Bit-exact O(N) tail-only selection: only bottom 0.5% and top 0.5% affect MSE_clip!
                if (nSamp > 2 && maxTail + 1 < minHiIdx) {
                    std::nth_element(tmp.begin(), tmp.begin() + ptrdiff_t(maxTail), tmp.end());
                    std::sort(tmp.begin(), tmp.begin() + ptrdiff_t(maxTail + 1));
                    std::nth_element(tmp.begin() + ptrdiff_t(maxTail + 1), tmp.begin() + ptrdiff_t(minHiIdx), tmp.end());
                    std::sort(tmp.begin() + ptrdiff_t(minHiIdx), tmp.end());
                } else {
                    std::sort(tmp.begin(), tmp.end());
                }
                loP1[0] = loP2[0] = 0.0;
                for (size_t i = 0; i <= maxTail; ++i) {
                    double v = double(tmp[i]);
                    loP1[i + 1] = loP1[i] + v;
                    loP2[i + 1] = loP2[i] + v * v;
                }
                hiS1[0] = hiS2[0] = 0.0;
                for (size_t t = 0; t <= maxTail; ++t) {
                    double v = double(tmp[nSamp - 1 - t]);
                    hiS1[t + 1] = hiS1[t] + v;
                    hiS2[t + 1] = hiS2[t] + v * v;
                }
                double bestCost = 1e300;
                float bestLo = tmp.front(), bestHi = tmp.back();
                for (double fLo : fracs) {
                    size_t iLo = size_t(double(nSamp - 1) * fLo);
                    double a = double(tmp[iLo]);
                    double cLo = (double(iLo) * a * a - 2.0 * a * loP1[iLo] + loP2[iLo]) * invN;
                    for (double fHi : fracs) {
                        size_t nHi = size_t(double(nSamp - 1) * fHi);
                        size_t iHi = (nSamp - 1) - nHi;
                        if (iHi <= iLo) continue;
                        double b = double(tmp[iHi]);
                        double cHi = (hiS2[nHi] - 2.0 * b * hiS1[nHi] + double(nHi) * b * b) * invN;
                        double span = b - a;
                        double cost = cLo + cHi + alphaQ * span * span;
                        if (cost < bestCost) {
                            bestCost = cost;
                            bestLo = float(a);
                            bestHi = float(b);
                        }
                    }
                }
                lo[k] = bestLo;
                hi[k] = bestHi;
                if (hi[k] - lo[k] < 1e-4f) { lo[k] -= 0.01f; hi[k] += 0.01f; }
                invSpan[k] = 1.0f / (hi[k] - lo[k]);
            }
        }

        // Exact roughness forward column Fcol5[k] (accounts for GPU PART35 permutation!)
        float fCol5[8]{};
        for (int k = 0; k < 8; ++k) fCol5[k] = float(Wmat[5][k] * double(chW[5] * chW[5]));
        if (toksvigNormals) {
            // Widen latent bounds strictly by the exact Mip-0 normal-variance Toksvig roughness delta
            // so higher roughness at coarse mips is never clipped while smooth surfaces pay zero overhead.
            double varN = std::max(0.0, (covTot[3][3] + covTot[4][4]) / double(chW[3] * chW[3]));
            double r0 = std::clamp(mean[5], 0.0, 1.0);
            double rMax = std::min(1.0, std::sqrt(r0 * r0 + 0.55 * std::min(1.0, 2.5 * varN)));
            float maxDR = float(std::clamp(rMax - r0, 0.0, 0.70));
            for (int k = 0; k < 8; ++k) {
                float shift = fCol5[k] * maxDR;
                if (shift > 0.0f) hi[k] += shift;
                else              lo[k] += shift;
                invSpan[k] = 1.0f / std::max(1e-4f, hi[k] - lo[k]);
            }
        }
        // Export exact normalized latent channel means for variance-preserving latent-space hex-tiling:
        //   Because z_k = F_k . (y - mean) has E[z_k] = 0, its normalized [0,1] BC7 value is -lo[k] / (hi[k]-lo[k]).
        if (outLatMean0) {
            for (int c = 0; c < 4; ++c) outLatMean0[c] = std::clamp(-lo[c] * invSpan[c], 0.0f, 1.0f);
        }
        if (outLatMean1) {
            for (int c = 0; c < 4; ++c) outLatMean1[c] = std::clamp(-lo[4 + c] * invSpan[4 + c], 0.0f, 1.0f);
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
        std::vector<MipSpan> spans(numMips0);
        uint32_t curBlk = 0;
        for (int m = 0; m < numMips0; ++m) {
            int mw0 = std::max(1, W0 >> m);
            int mh0 = std::max(1, H0 >> m);
            int mw1 = p1Const ? ((m == 0) ? 4 : 0) : std::max(1, (W0 >> (m + divShift)));
            int mh1 = p1Const ? ((m == 0) ? 4 : 0) : std::max(1, (H0 >> (m + divShift)));
            uint32_t c0 = uint32_t(((mw0 + 3) / 4) * ((mh0 + 3) / 4));
            uint32_t c1 = (mw1 > 0 && mh1 > 0) ? uint32_t(((mw1 + 3) / 4) * ((mh1 + 3) / 4)) : 0u;
            spans[m] = {mw0, mh0, mw1, mh1, curBlk, c0, curBlk + c0, c1};
            curBlk += c0 + c1;
        }
        const uint64_t totalBc7Bytes = uint64_t(curBlk) * 16ull;
        const size_t ridgeBytes = 30 * 16; // Single GPU-reduced row = 480 bytes!

        auto tp5 = std::chrono::steady_clock::now();
        prof_cpu_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
        {
            VkCommandBuffer cmd = begin_cmd();
            vkCmdResetQueryPool(cmd, tsPool, 0, 5);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsPool, 0);

            // Pass 3: Downsample imgLat0 (& imgLat1 unless p1Const) down to mip (numMips0 - 1 + divShift)
            int totalDownSteps = numMips0 - 1 + divShift;
            if (toksvigNormals && totalDownSteps > 0) {
                int pcTok0[2] = {W0, H0};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTokInit);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plTokInit, 0, 1, &dsTokInit, 0, nullptr);
                vkCmdPushConstants(cmd, plTokInit, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcTok0), pcTok0);
                vkCmdDispatch(cmd, gx, gy, 1);
                barrier_comp(cmd);

                struct DownTokPC {
                    int srcW, srcH, dstW, dstH;
                    int skipP1, pad0, pad1, pad2;
                    float fCol5P0[4], fCol5P1[4];
                };
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDownTok);
                for (int m = 0; m < totalDownSteps; ++m) {
                    DownTokPC pc3{};
                    pc3.srcW = std::max(1, W0 >> m);
                    pc3.srcH = std::max(1, H0 >> m);
                    pc3.dstW = std::max(1, W0 >> (m + 1));
                    pc3.dstH = std::max(1, H0 >> (m + 1));
                    pc3.skipP1 = p1Const ? 1 : 0;
                    for (int c = 0; c < 4; ++c) { pc3.fCol5P0[c] = fCol5[c]; pc3.fCol5P1[c] = fCol5[4 + c]; }
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDownTok, 0, 1, &dsDownTok[m], 0, nullptr);
                    vkCmdPushConstants(cmd, plDownTok, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3), &pc3);
                    vkCmdDispatch(cmd, uint32_t((pc3.dstW + 15) / 16), uint32_t((pc3.dstH + 15) / 16), 1);
                    barrier_comp(cmd);
                }
            } else {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDown);
                for (int m = 0; m < totalDownSteps; ++m) {
                    int sw = std::max(1, W0 >> m);
                    int sh = std::max(1, H0 >> m);
                    int dw = std::max(1, W0 >> (m + 1));
                    int dh = std::max(1, H0 >> (m + 1));
                    int pc3[5] = {sw, sh, dw, dh, p1Const ? 1 : 0};
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDown, 0, 1, &dsDown[m], 0, nullptr);
                    vkCmdPushConstants(cmd, plDown, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3), pc3);
                    vkCmdDispatch(cmd, uint32_t((dw + 15) / 16), uint32_t((dh + 15) / 16), 1);
                    barrier_comp(cmd);
                }
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tsPool, 1);

            // Pass 4: Encode ALL mips of Plane 0 and Plane 1 to BC7!
            struct Bc7PC {
                int W, H;
                uint32_t outBlockOffset, pad0;
                float lo[4], invSpan[4], wch[4];
            };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeBc7);
            for (int m = 0; m < numMips0; ++m) {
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
                // Plane 1 (for p1Const, emit 1 valid 4x4 BC7 block at m==0; otherwise mip m + divShift)
                if (sp.blkCnt1 > 0) {
                    int p1MipSrc = p1Const ? 0 : (m + divShift);
                    Bc7PC pc{};
                    pc.W = sp.w1; pc.H = sp.h1; pc.outBlockOffset = sp.blkOff1;
                    for (int c = 0; c < 4; ++c) { pc.lo[c] = lo[4 + c]; pc.invSpan[c] = invSpan[4 + c]; pc.wch[c] = bcW1[c]; }
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plBc7, 0, 1, &dsBc7P1[p1MipSrc], 0, nullptr);
                    vkCmdPushConstants(cmd, plBc7, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    uint32_t bx = uint32_t((sp.w1 + 3) / 4), by = uint32_t((sp.h1 + 3) / 4);
                    vkCmdDispatch(cmd, (bx + 7) / 8, (by + 7) / 8, 1);
                }
            }

            // Copy all encoded BC7 mips directly into dstP0 and dstP1!
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tsPool, 2);
            barrier_comp_to_xfer(cmd);
            barrier_img(cmd, dstP0, uint32_t(numMips0), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier_img(cmd, dstP1, uint32_t(numMips1), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);

            std::vector<VkBufferImageCopy> cp0(numMips0), cp1;
            cp1.reserve(numMips1);
            for (int m = 0; m < numMips0; ++m) {
                cp0[m] = {};
                cp0[m].bufferOffset = VkDeviceSize(spans[m].blkOff0) * 16ull;
                cp0[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
                cp0[m].imageExtent = {uint32_t(spans[m].w0), uint32_t(spans[m].h0), 1};

                if (m < numMips1) {
                    VkBufferImageCopy c1{};
                    c1.bufferOffset = VkDeviceSize(spans[m].blkOff1) * 16ull;
                    c1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
                    c1.imageExtent = {uint32_t(spans[m].w1), uint32_t(spans[m].h1), 1};
                    cp1.push_back(c1);
                }
            }
            vkCmdCopyBufferToImage(cmd, bufBc7Out.buf, dstP0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cp0.size()), cp0.data());
            vkCmdCopyBufferToImage(cmd, bufBc7Out.buf, dstP1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cp1.size()), cp1.data());

            barrier_img(cmd, dstP0, uint32_t(numMips0), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            barrier_img(cmd, dstP1, uint32_t(numMips1), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, tsPool, 3);

            // Pass 5: Multi-Mip Hardware-BC7 9x9 Ridge Regression Refit directly on dstP0 & dstP1!
            // When toksvigNormals is enabled, fit Ridge on Mip 0 only so box-averaged Mip 1/2 GT never undoes Toksvig roughness!
            int pc5[5] = {W0, H0, toksvigNormals ? 1 : numMips0, p1Const ? -1 : divShift, int(wgStep)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeRidge);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plRidge, 0, 1, &dsRidge, 0, nullptr);
            vkCmdPushConstants(cmd, plRidge, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc5), pc5);
            vkCmdDispatch(cmd, sgx, sgy, 1);

            barrier_comp(cmd);
            uint32_t pcRedR[2] = {numStatWG, 30u};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeReduce);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plReduce, 0, 1, &dsRedRidge, 0, nullptr);
            vkCmdPushConstants(cmd, plReduce, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcRedR), pcRedR);
            vkCmdDispatch(cmd, 30u, 1, 1);

            barrier_comp_to_xfer(cmd);
            VkBufferCopy cpyR{0, 0, ridgeBytes};
            vkCmdCopyBuffer(cmd, bufReduceOut.buf, bufReadback.buf, 1, &cpyR);
            if (outAsset) {
                VkBufferCopy cpyB{0, (ridgeBytes + 15) & ~size_t(15), totalBc7Bytes};
                vkCmdCopyBuffer(cmd, bufBc7Out.buf, bufReadback.buf, 1, &cpyB);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 4);
            // Submit non-blocking so CPU can pack nextSrc into the alternate staging slot in parallel with GPU sub3!
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkResetFences(device, 1, &cmdFence));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            VK_CHECK(vkQueueSubmit(queue, 1, &si, cmdFence));

            if (nextSrc && nextSrc->width >= 16 && nextSrc->height >= 16 &&
                uint32_t(nextSrc->width) <= capDim && uint32_t(nextSrc->height) <= capDim) {
                int nextSlot = curStageSlot ^ 1;
                pack_pbr_to_stage(*nextSrc, size_t(nextSlot) * stageSlotBytes);
                prefetchedSrc = nextSrc;
                prefetchedSlot = nextSlot;
            }
            VK_CHECK(vkWaitForFences(device, 1, &cmdFence, VK_TRUE, UINT64_MAX));
            uint64_t ts[5]{};
            if (vkGetQueryPoolResults(device, tsPool, 0, 5, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                double toMs = tsPeriodNs * 1e-6;
                prof_s3_down_ms += double(ts[1] - ts[0]) * toMs;
                prof_s3_bc7_ms  += double(ts[2] - ts[1]) * toMs;
                prof_s3_cpy_ms  += double(ts[3] - ts[2]) * toMs;
                prof_s3_rdg_ms  += double(ts[4] - ts[3]) * toMs;
            }
        }
        auto tp6 = std::chrono::steady_clock::now();
        prof_sub3_ms += std::chrono::duration<double, std::milli>(tp6 - tp5).count();

        // Solve exact fp64 9x9 ridge linear system on host from single 480-byte GPU-reduced row!
        const int K = 9;
        std::vector<double> G(K * K, 0.0);
        std::vector<std::vector<double>> H(8, std::vector<double>(K, 0.0));
        {
            const float* row = static_cast<const float*>(readbackPtr);
            const double totalW = std::max(1.0, double(row[44]));
            int k = 0;
            for (int i = 0; i < K; ++i)
                for (int j = i; j < K; ++j, ++k)
                    G[i * K + j] = G[j * K + i] = double(row[k]) / totalW;
            for (int i = 0; i < K; ++i) G[i * K + i] += 1e-6;
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < K; ++c)
                    H[r][c] = double(row[45 + r * K + c]) / totalW;
        }
        for (int r = 0; r < 8; ++r) {
            std::vector<double> sol;
            if (solve_linear_system(K, G, H[r], sol)) {
                for (int c = 0; c < 4; ++c) {
                    outM0[r][c] = float(sol[c]);
                    outM1[r][c] = p1Const ? 0.0f : float(sol[4 + c]);
                }
                outBias[r] = float(sol[8]);
            } else {
                double br = mean[r];
                for (int c = 0; c < 8; ++c) {
                    double span = double(hi[c] - lo[c]);
                    if (c < 4) {
                        br += Wmat[r][c] * double(lo[c]);
                        outM0[r][c] = float(Wmat[r][c] * span);
                    } else if (!p1Const) {
                        br += Wmat[r][c] * double(lo[c]);
                        outM1[r][c - 4] = float(Wmat[r][c] * span);
                    } else {
                        outM1[r][c - 4] = 0.0f;
                    }
                }
                outBias[r] = float(br);
            }
        }

        // Optional CPU asset export
        if (outAsset) {
            JtcDirectBC7Asset& a = *outAsset;
            a = {};
            a.cfg.name = (plane1_div == 0) ? "JTC-Direct-BC7(1x+const)" :
                         (plane1_div == 1) ? "JTC-Direct-BC7(1x+1x)" :
                         (plane1_div == 2) ? "JTC-Direct-BC7(1x+1/2x)" : "JTC-Direct-BC7(1x+1/4x)";
            a.cfg.plane1_div = p1Const ? 1 : plane1_div;
            a.cfg.plane1_bc7 = true;
            a.cfg.plane0_bc5_pair = false;
            a.width = W0; a.height = H0;
            a.num_mips = numMips0;
            std::memcpy(a.M0, outM0, sizeof(a.M0));
            std::memcpy(a.M1, outM1, sizeof(a.M1));
            std::memcpy(a.bias, outBias, sizeof(a.bias));
            a.mips.resize(numMips0);
            const uint8_t* bcBase = static_cast<const uint8_t*>(readbackPtr) + ((ridgeBytes + 15) & ~size_t(15));
            for (int m = 0; m < numMips0; ++m) {
                auto& md = a.mips[m];
                md.w0 = spans[m].w0; md.h0 = spans[m].h0;
                md.w1 = (m < numMips1) ? spans[m].w1 : spans[0].w1;
                md.h1 = (m < numMips1) ? spans[m].h1 : spans[0].h1;
                size_t sz0 = size_t(spans[m].blkCnt0) * 16;
                int m1src = (m < numMips1) ? m : 0;
                size_t sz1 = size_t(spans[m1src].blkCnt1) * 16;
                md.tex0.assign(bcBase + size_t(spans[m].blkOff0) * 16, bcBase + size_t(spans[m].blkOff0) * 16 + sz0);
                md.tex1.assign(bcBase + size_t(spans[m1src].blkOff1) * 16, bcBase + size_t(spans[m1src].blkOff1) * 16 + sz1);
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
    struct alignas(16) ProjUData { float mean0[4], mean1[4], F0[8][4], F1[8][4], eigVar0[4], eigVar1[4]; };

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t qFamily = 0;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t capDim = 0, capMips = 0;
    bool initialized = false;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence cmdFence = VK_NULL_HANDLE;
    VkQueryPool tsPool = VK_NULL_HANDLE;
    double tsPeriodNs = 1.0;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkSampler sampLinearClamp = VK_NULL_HANDLE;

    int poolN = 1;
    bool poolStop = false;
    uint64_t poolGen = 0;
    std::atomic<int> poolDone{0};
    std::mutex poolMtx;
    std::condition_variable poolCv, poolDoneCv;
    std::function<void(int, int)> poolTask;
    std::vector<std::thread> poolWorkers;

    void run_parallel(std::function<void(int, int)> fn) {
        if (poolN <= 1) { fn(0, 1); return; }
        {
            std::lock_guard<std::mutex> lk(poolMtx);
            poolTask = fn;
            poolDone.store(0, std::memory_order_relaxed);
            ++poolGen;
        }
        poolCv.notify_all();
        fn(0, poolN);
        std::unique_lock<std::mutex> lk(poolMtx);
        poolDoneCv.wait(lk, [&]() { return poolDone.load(std::memory_order_acquire) >= poolN - 1; });
    }

    Img imgY0, imgY1, imgLat0, imgLat1, imgTokMip;
    std::vector<VkImageView> lat0Views, lat1Views, tokViews;
    Buf bufStats, bufRidge, bufQuant, bufPartOut, bufReduceOut, bufProjU, bufBc7Out, bufStage, bufReadback;
    void* projUPtr = nullptr;
    void* stagePtr = nullptr;
    void* readbackPtr = nullptr;
    size_t stageSlotBytes = 0;
    const PBRTexture* prefetchedSrc = nullptr;
    int prefetchedSlot = 0;

    VkDescriptorSetLayout dslStats = VK_NULL_HANDLE, dslReduce = VK_NULL_HANDLE, dslPart35 = VK_NULL_HANDLE, dslProj = VK_NULL_HANDLE, dslDown = VK_NULL_HANDLE, dslTokInit = VK_NULL_HANDLE, dslDownTok = VK_NULL_HANDLE, dslBc7 = VK_NULL_HANDLE, dslRidge = VK_NULL_HANDLE;
    VkPipelineLayout plStats = VK_NULL_HANDLE, plReduce = VK_NULL_HANDLE, plPart35 = VK_NULL_HANDLE, plProj = VK_NULL_HANDLE, plDown = VK_NULL_HANDLE, plTokInit = VK_NULL_HANDLE, plDownTok = VK_NULL_HANDLE, plBc7 = VK_NULL_HANDLE, plRidge = VK_NULL_HANDLE;
    VkPipeline pipeStats = VK_NULL_HANDLE, pipeReduce = VK_NULL_HANDLE, pipePart35 = VK_NULL_HANDLE, pipeProj = VK_NULL_HANDLE, pipeDown = VK_NULL_HANDLE, pipeTokInit = VK_NULL_HANDLE, pipeDownTok = VK_NULL_HANDLE, pipeBc7 = VK_NULL_HANDLE, pipeRidge = VK_NULL_HANDLE;

    VkDescriptorSet dsStats = VK_NULL_HANDLE, dsRedStats = VK_NULL_HANDLE, dsRedRidge = VK_NULL_HANDLE, dsPart35 = VK_NULL_HANDLE, dsProj = VK_NULL_HANDLE, dsRidge = VK_NULL_HANDLE, dsTokInit = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> dsDown, dsDownTok, dsBc7P0, dsBc7P1;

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
        VK_CHECK(vkResetCommandBuffer(cmdBuf, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmdBuf, &bi));
        return cmdBuf;
    }

    void end_submit_wait(VkCommandBuffer cmd) const {
        VK_CHECK(vkEndCommandBuffer(cmd));
        VK_CHECK(vkResetFences(device, 1, &cmdFence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, cmdFence));
        VK_CHECK(vkWaitForFences(device, 1, &cmdFence, VK_TRUE, UINT64_MAX));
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
