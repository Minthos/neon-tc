#pragma once

#include "gltf_scene.hpp"
#include "jtc8_codec.hpp"
#include "vk_bench.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace jtc {

// ---------------------------------------------------------------------------
// GPU Pass E1: Unpack (Albedo, Normal, ORM/SpecGloss) directly from HW BC7/RGBA8
// -> 2 x RGBA16F 8-ch PBR + optional R8 alpha mask + per-workgroup KLT stats!
// ---------------------------------------------------------------------------
inline const char* SHADER_ENC_PACK_STATS = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0) uniform sampler2D texAlb;
layout(set = 0, binding = 1) uniform sampler2D texNrm;
layout(set = 0, binding = 2) uniform sampler2D texOrm;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D imgPbr0;
layout(set = 0, binding = 4, rgba16f) writeonly uniform image2D imgPbr1;
layout(set = 0, binding = 5, r8) writeonly uniform image2D imgAlpha;

// Per-workgroup partial stats: 44 floats per workgroup (8 mean sums + 36 upper-tri outer sums)
layout(std430, set = 0, binding = 6) writeonly buffer StatsBuf {
    float wgStats[];
};

layout(push_constant) uniform PC {
    uint width;
    uint height;
    uint flags; // bit0=hasAlb, bit1=hasNrm, bit2=hasOrm, bit3=isSpecGloss, bit4=isMasked
    uint statStride; // e.g. 2 or 4 (collect stats from 1/(stride^2) workgroups)
    vec4 baseF;
    float roughF;
    float metalF;
    float glossF;
    float pad;
} pc;

float smoothstep01(float e0, float e1, float x) {
    float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

shared float s_sum[8];
shared float s_cov[36];
shared float s_val[256][8];

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    uint lid = gl_LocalInvocationID.y * 16u + gl_LocalInvocationID.x;
    bool valid = (p.x < pc.width && p.y < pc.height);

    float v[8];
    for (int i = 0; i < 8; ++i) v[i] = 0.0;

    if (valid) {
        vec2 uv = (vec2(p) + 0.5) / vec2(pc.width, pc.height);
        bool hasAlb = (pc.flags & 1u) != 0u;
        bool hasNrm = (pc.flags & 2u) != 0u;
        bool hasOrm = (pc.flags & 4u) != 0u;
        bool isSpecGloss = (pc.flags & 8u) != 0u;
        bool isMasked = (pc.flags & 16u) != 0u;

        vec4 alb = hasAlb ? textureLod(texAlb, uv, 0.0) * pc.baseF : pc.baseF;
        alb = clamp(alb, 0.0, 1.0);

        float nx = 0.0, ny = 0.0;
        if (hasNrm) {
            vec2 nr = textureLod(texNrm, uv, 0.0).rg * 2.0 - 1.0;
            float len2 = dot(nr, nr);
            if (len2 > 0.99) nr *= 0.995 * inversesqrt(len2);
            nx = clamp(nr.x, -1.0, 1.0);
            ny = clamp(nr.y, -1.0, 1.0);
        }

        float rough = pc.roughF;
        float metal = pc.metalF;
        if (isSpecGloss) {
            if (hasOrm) {
                vec4 sg = textureLod(texOrm, uv, 0.0);
                float gl = sg.a * pc.glossF;
                rough = clamp(1.0 - gl, 0.06, 1.0);
                float specMax = max(sg.r, max(sg.g, sg.b));
                metal = smoothstep01(0.28, 0.55, specMax);
            } else {
                rough = clamp(1.0 - pc.glossF, 0.06, 1.0);
                metal = 0.0;
            }
        } else {
            if (hasOrm) {
                vec4 orm = textureLod(texOrm, uv, 0.0);
                rough = clamp(orm.g * pc.roughF, 0.06, 1.0);
                metal = clamp(orm.b * pc.metalF, 0.0, 1.0);
            }
        }

        float ao = isMasked ? alb.a : 1.0;
        v[0] = alb.r; v[1] = alb.g; v[2] = alb.b; v[3] = nx;
        v[4] = ny;    v[5] = rough; v[6] = metal; v[7] = ao;

        imageStore(imgPbr0, ivec2(p), vec4(v[0], v[1], v[2], v[3]));
        imageStore(imgPbr1, ivec2(p), vec4(v[4], v[5], v[6], v[7]));
        if (isMasked) {
            imageStore(imgAlpha, ivec2(p), vec4(ao, 0.0, 0.0, 1.0));
        }
    }

    // Collect exact stats from strided subset of workgroups (fast, zero float atomics!)
    if ((gl_WorkGroupID.x % pc.statStride) != 0u || (gl_WorkGroupID.y % pc.statStride) != 0u) return;

    for (int c = 0; c < 8; ++c) s_val[lid][c] = v[c];
    barrier();

    if (lid < 8u) {
        float acc = 0.0;
        for (uint i = 0u; i < 256u; ++i) acc += s_val[i][lid];
        s_sum[lid] = acc;
    } else if (lid >= 8u && lid < 44u) {
        uint pair = lid - 8u;
        // Map 0..35 -> upper triangle (r, c) with 0 <= r <= c < 8
        uint r = 0u, c = 0u, idx = 0u;
        for (uint rr = 0u; rr < 8u; ++rr) {
            uint rowLen = 8u - rr;
            if (pair < idx + rowLen) { r = rr; c = rr + (pair - idx); break; }
            idx += rowLen;
        }
        float acc = 0.0;
        for (uint i = 0u; i < 256u; ++i) acc += s_val[i][r] * s_val[i][c];
        s_cov[pair] = acc;
    }
    barrier();

    if (lid < 44u) {
        uint wgStrideX = (gl_NumWorkGroups.x + pc.statStride - 1u) / pc.statStride;
        uint wgSlot = (gl_WorkGroupID.y / pc.statStride) * wgStrideX + (gl_WorkGroupID.x / pc.statStride);
        uint base = wgSlot * 44u;
        wgStats[base + lid] = (lid < 8u) ? s_sum[lid] : s_cov[lid - 8u];
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// GPU Pass E2: Project 8-ch PBR -> 8-ch KLT Latent Mip 0 + Exact Global Min/Max
// ---------------------------------------------------------------------------
inline const char* SHADER_ENC_KLT_MINMAX = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D imgPbr0;
layout(set = 0, binding = 1, rgba16f) readonly uniform image2D imgPbr1;
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D imgLat0;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D imgLat1;

layout(std140, set = 0, binding = 4) uniform KltParams {
    vec4 meanLo;
    vec4 meanHi;
    vec4 weightLo;
    vec4 weightHi;
    vec4 fwdLo[8];
    vec4 fwdHi[8];
    uint width;
    uint height;
    uint pad0;
    uint pad1;
} kp;

layout(std430, set = 0, binding = 5) buffer MinMaxBuf {
    uint uMin[8];
    uint uMax[8];
};

uint floatToSortableUint(float f) {
    uint u = floatBitsToUint(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

shared uint s_min[8];
shared uint s_max[8];

void main() {
    uint lid = gl_LocalInvocationID.y * 16u + gl_LocalInvocationID.x;
    if (lid < 8u) {
        s_min[lid] = 0xFFFFFFFFu;
        s_max[lid] = 0u;
    }
    barrier();

    uvec2 p = gl_GlobalInvocationID.xy;
    if (p.x < kp.width && p.y < kp.height) {
        vec4 p0 = (imageLoad(imgPbr0, ivec2(p)) - kp.meanLo) * kp.weightLo;
        vec4 p1 = (imageLoad(imgPbr1, ivec2(p)) - kp.meanHi) * kp.weightHi;

        vec4 l0 = vec4(
            dot(kp.fwdLo[0], p0) + dot(kp.fwdHi[0], p1),
            dot(kp.fwdLo[1], p0) + dot(kp.fwdHi[1], p1),
            dot(kp.fwdLo[2], p0) + dot(kp.fwdHi[2], p1),
            dot(kp.fwdLo[3], p0) + dot(kp.fwdHi[3], p1)
        );
        vec4 l1 = vec4(
            dot(kp.fwdLo[4], p0) + dot(kp.fwdHi[4], p1),
            dot(kp.fwdLo[5], p0) + dot(kp.fwdHi[5], p1),
            dot(kp.fwdLo[6], p0) + dot(kp.fwdHi[6], p1),
            dot(kp.fwdLo[7], p0) + dot(kp.fwdHi[7], p1)
        );
        imageStore(imgLat0, ivec2(p), l0);
        imageStore(imgLat1, ivec2(p), l1);

        for (int c = 0; c < 4; ++c) {
            uint u = floatToSortableUint(l0[c]);
            atomicMin(s_min[c], u);
            atomicMax(s_max[c], u);
            uint v = floatToSortableUint(l1[c]);
            atomicMin(s_min[c + 4], v);
            atomicMax(s_max[c + 4], v);
        }
    }
    barrier();

    if (lid < 8u) {
        atomicMin(uMin[lid], s_min[lid]);
        atomicMax(uMax[lid], s_max[lid]);
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// GPU Pass E3: 2x2 Box Downsample for Latent Mip 1, Mip 2, and Quantized Base Mip 3
// ---------------------------------------------------------------------------
inline const char* SHADER_ENC_DOWNSAMPLE = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D src0;
layout(set = 0, binding = 1, rgba16f) readonly uniform image2D src1;
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D dstF0;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D dstF1;
layout(set = 0, binding = 4, rgba8) writeonly uniform image2D dstU0;
layout(set = 0, binding = 5, rgba8) writeonly uniform image2D dstU1;

layout(push_constant) uniform PC {
    uint dstW;
    uint dstH;
    uint quantizeToU8;
    uint pad;
    vec4 latMinLo;
    vec4 latMaxLo;
    vec4 latMinHi;
    vec4 latMaxHi;
} pc;

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    if (p.x >= pc.dstW || p.y >= pc.dstH) return;
    ivec2 s = ivec2(p * 2u);
    vec4 a0 = 0.25 * (imageLoad(src0, s) + imageLoad(src0, s + ivec2(1, 0))
                    + imageLoad(src0, s + ivec2(0, 1)) + imageLoad(src0, s + ivec2(1, 1)));
    vec4 a1 = 0.25 * (imageLoad(src1, s) + imageLoad(src1, s + ivec2(1, 0))
                    + imageLoad(src1, s + ivec2(0, 1)) + imageLoad(src1, s + ivec2(1, 1)));
    if (pc.quantizeToU8 == 0u) {
        imageStore(dstF0, ivec2(p), a0);
        imageStore(dstF1, ivec2(p), a1);
    } else {
        vec4 q0 = clamp((a0 - pc.latMinLo) / (pc.latMaxLo - pc.latMinLo), 0.0, 1.0);
        vec4 q1 = clamp((a1 - pc.latMinHi) / (pc.latMaxHi - pc.latMinHi), 0.0, 1.0);
        imageStore(dstU0, ivec2(p), q0);
        imageStore(dstU1, ivec2(p), q1);
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// GPU Pass E4: Closed-Loop 8-Channel Laplacian DCT + Variable-Rate Bitstream Encoder
// 100% bit-exact compatible with SHADER_JTC8_DECODE_TILE!
// Runs sequentially: mip 2 (predict from BaseMip3) -> mip 1 -> mip 0.
// ---------------------------------------------------------------------------
inline const char* SHADER_ENC_JTC8_MIP = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D imgGt0;
layout(set = 0, binding = 1, rgba16f) readonly uniform image2D imgGt1;
layout(set = 0, binding = 2) uniform sampler2D texParent0; // quantized 8-bit parent (mip+1)
layout(set = 0, binding = 3) uniform sampler2D texParent1;
layout(set = 0, binding = 4, rgba8) writeonly uniform image2D imgRec0;
layout(set = 0, binding = 5, rgba8) writeonly uniform image2D imgRec1;

layout(std430, set = 0, binding = 6) writeonly buffer DirBuf { uint blockDir[]; };
layout(std430, set = 0, binding = 7) writeonly buffer PayBuf { uint payload[]; };
layout(std430, set = 0, binding = 8) buffer CursorBuf { uint wordCursor; };

layout(push_constant) uniform PC {
    uint mipW;
    uint mipH;
    float qBase;
    float qSlope;
    vec4 latMinLo;
    vec4 latMaxLo;
    vec4 latMinHi;
    vec4 latMaxHi;
} pc;

const float DCT_C[64] = float[64](
     0.35355339,  0.35355339,  0.35355339,  0.35355339,  0.35355339,  0.35355339,  0.35355339,  0.35355339,
     0.49039264,  0.41573481,  0.27778512,  0.09754516, -0.09754516, -0.27778512, -0.41573481, -0.49039264,
     0.46193977,  0.19134172, -0.19134172, -0.46193977, -0.46193977, -0.19134172,  0.19134172,  0.46193977,
     0.41573481, -0.09754516, -0.49039264, -0.27778512,  0.27778512,  0.49039264,  0.09754516, -0.41573481,
     0.35355339, -0.35355339, -0.35355339,  0.35355339,  0.35355339, -0.35355339, -0.35355339,  0.35355339,
     0.27778512, -0.49039264,  0.09754516,  0.41573481, -0.41573481, -0.09754516,  0.49039264, -0.27778512,
     0.19134172, -0.46193977,  0.46193977, -0.19134172, -0.19134172,  0.46193977, -0.46193977,  0.19134172,
     0.09754516, -0.27778512,  0.41573481, -0.49039264,  0.49039264, -0.41573481,  0.27778512, -0.09754516
);

const uint ZIGZAG[64] = uint[64](
     0u,  1u,  8u, 16u,  9u,  2u,  3u, 10u,
    17u, 24u, 32u, 25u, 18u, 11u,  4u,  5u,
    12u, 19u, 26u, 33u, 40u, 48u, 41u, 34u,
    27u, 20u, 13u,  6u,  7u, 14u, 21u, 28u,
    35u, 42u, 49u, 56u, 57u, 50u, 43u, 36u,
    29u, 22u, 15u, 23u, 30u, 37u, 44u, 51u,
    58u, 59u, 52u, 45u, 38u, 31u, 39u, 46u,
    53u, 60u, 61u, 54u, 47u, 55u, 62u, 63u
);

shared vec4 s_res0[64];
shared vec4 s_res1[64];
shared vec4 s_tmp0[64];
shared vec4 s_tmp1[64];
shared int  s_q[8][64]; // quantized coeffs in raster order
shared uint s_words[256];
shared uint s_nw;
shared uint s_payOff;
shared uint s_activeMask;
shared uint s_chNnz[8];
shared uint s_chBestK[8];

uint wBitPos;
void writeBits(uint val, uint nbits) {
    if (nbits == 0u) return;
    uint wi = wBitPos >> 5u;
    uint bi = wBitPos & 31u;
    if (wi < 255u) {
        s_words[wi] |= (val << bi);
        if (bi + nbits > 32u) {
            s_words[wi + 1u] |= (val >> (32u - bi));
        }
    }
    wBitPos += nbits;
}

void writeEG0(uint val) {
    uint x = val + 1u;
    uint lead = uint(findMSB(x));
    if (lead > 0u) writeBits(0u, lead);
    writeBits(1u, 1u);
    if (lead > 0u) writeBits(x & ((1u << lead) - 1u), lead);
}

void writeRiceCapped(uint val, uint k) {
    uint q = val >> k;
    uint r = (k > 0u) ? (val & ((1u << k) - 1u)) : 0u;
    if (q < 12u) {
        if (q > 0u) writeBits((1u << q) - 1u, q);
        writeBits(0u, 1u);
    } else {
        writeBits(0xFFFu, 12u);
        writeBits(0u, 1u);
        writeEG0(q - 12u);
    }
    if (k > 0u) writeBits(r, k);
}

uint riceCost(uint mag, uint k) {
    uint q = mag >> k;
    if (q < 12u) return q + 1u + k;
    uint rem = q - 12u + 1u;
    uint lead = uint(findMSB(rem));
    return 13u + (2u * lead + 1u) + k;
}

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 8u + tx;
    uvec2 bx = gl_WorkGroupID.xy;
    ivec2 px = ivec2(bx * 8u + uvec2(tx, ty));

    // 1. Bilinear parent prediction (matches hardware decoder!)
    vec2 uv = (vec2(px) + 0.5) / vec2(pc.mipW, pc.mipH);
    vec4 u0 = textureLod(texParent0, uv, 0.0);
    vec4 u1 = textureLod(texParent1, uv, 0.0);
    vec4 pred0 = mix(pc.latMinLo, pc.latMaxLo, u0);
    vec4 pred1 = mix(pc.latMinHi, pc.latMaxHi, u1);

    // 2. Ground truth residual
    vec4 gt0 = imageLoad(imgGt0, px);
    vec4 gt1 = imageLoad(imgGt1, px);
    s_res0[tid] = gt0 - pred0;
    s_res1[tid] = gt1 - pred1;
    barrier();

    // 3. Forward 2D Orthonormal DCT: tmp = C * res, dct = tmp * C^T
    vec4 t0 = vec4(0.0), t1 = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        float c = DCT_C[ty * 8u + k];
        t0 += c * s_res0[k * 8u + tx];
        t1 += c * s_res1[k * 8u + tx];
    }
    s_tmp0[tid] = t0;
    s_tmp1[tid] = t1;
    barrier();

    vec4 d0 = vec4(0.0), d1 = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        float c = DCT_C[tx * 8u + k];
        d0 += s_tmp0[ty * 8u + k] * c;
        d1 += s_tmp1[ty * 8u + k] * c;
    }

    // 4. Quantize & dequantize (exact closed-loop)
    float qStep = pc.qBase * (1.0 + pc.qSlope * float(tx + ty));
    float invQ = 1.0 / qStep;
    ivec4 q0 = ivec4(round(d0 * invQ));
    ivec4 q1 = ivec4(round(d1 * invQ));
    q0 = clamp(q0, ivec4(-1024), ivec4(1024));
    q1 = clamp(q1, ivec4(-1024), ivec4(1024));

    for (int c = 0; c < 4; ++c) {
        s_q[c][tid] = q0[c];
        s_q[c + 4][tid] = q1[c];
    }
    // Store dequantized coeffs back into s_res0/1 for IDCT
    s_res0[tid] = vec4(q0) * qStep;
    s_res1[tid] = vec4(q1) * qStep;
    barrier();

    // 5a. Parallel zero of shared bitstream + parallel 8-channel Rice parameter search (zero local-memory spill!)
    for (uint wi = tid; wi < 256u; wi += 64u) s_words[wi] = 0u;
    if (tid < 8u) {
        uint nnz = 0u;
        uint b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        for (int zi = 0; zi < 64; ++zi) {
            int v = s_q[tid][ZIGZAG[zi]];
            if (v != 0) {
                uint mag = uint(abs(v) - 1);
                b0 += riceCost(mag, 0u);
                b1 += riceCost(mag, 1u);
                b2 += riceCost(mag, 2u);
                b3 += riceCost(mag, 3u);
                ++nnz;
            }
        }
        uint bestK = 0u; uint bestB = b0;
        if (b1 < bestB) { bestB = b1; bestK = 1u; }
        if (b2 < bestB) { bestB = b2; bestK = 2u; }
        if (b3 < bestB) { bestB = b3; bestK = 3u; }
        s_chNnz[tid] = nnz;
        s_chBestK[tid] = bestK;
    }
    barrier();

    // 5b. Thread 0 packs exact bitstream directly from shared s_q + allocates payload slice via atomicAdd
    if (tid == 0u) {
        uint activeMask = 0u;
        for (int c = 0; c < 8; ++c) {
            if (s_chNnz[c] > 0u) activeMask |= (1u << c);
        }
        s_activeMask = activeMask;
        uint blkIdx = bx.y * (pc.mipW >> 3u) + bx.x;
        if (activeMask == 0u) {
            s_nw = 0u;
            blockDir[blkIdx] = 0u;
        } else {
            wBitPos = 0u;
            writeBits(activeMask, 8u);
            for (int c = 0; c < 8; ++c) {
                uint nnz = s_chNnz[c];
                if (nnz == 0u) continue;
                uint bestK = s_chBestK[c];
                writeBits(nnz - 1u, 6u);
                writeBits(bestK, 2u);
                int prev = -1;
                for (int zi = 0; zi < 64; ++zi) {
                    int v = s_q[c][ZIGZAG[zi]];
                    if (v != 0) {
                        uint run = uint(zi - prev - 1);
                        writeEG0(run);
                        writeRiceCapped(uint(abs(v) - 1), bestK);
                        writeBits((v < 0) ? 1u : 0u, 1u);
                        prev = zi;
                    }
                }
            }
            uint nw = min((wBitPos + 31u) >> 5u, 255u);
            uint off = atomicAdd(wordCursor, nw);
            s_nw = nw;
            s_payOff = off;
            blockDir[blkIdx] = (off << 8u) | nw;
        }
    }
    barrier();

    // Coalesced parallel copy of bitstream words to global payload buffer
    uint nw = s_nw;
    if (nw > 0u) {
        uint off = s_payOff;
        for (uint wi = tid; wi < nw; wi += 64u) {
            payload[off + wi] = s_words[wi];
        }
    }

    // 6. Inverse 2D Orthonormal DCT + closed-loop 8-bit UNORM reconstruction for next mip
    vec4 ir0 = vec4(0.0), ir1 = vec4(0.0);
    if (s_activeMask != 0u) {
        vec4 is0 = vec4(0.0), is1 = vec4(0.0);
        for (uint k = 0u; k < 8u; ++k) {
            float c = DCT_C[k * 8u + tx];
            is0 += s_res0[ty * 8u + k] * c;
            is1 += s_res1[ty * 8u + k] * c;
        }
        s_tmp0[tid] = is0;
        s_tmp1[tid] = is1;
        barrier();

        for (uint k = 0u; k < 8u; ++k) {
            float c = DCT_C[k * 8u + ty];
            ir0 += c * s_tmp0[k * 8u + tx];
            ir1 += c * s_tmp1[k * 8u + tx];
        }
    }

    vec4 recLat0 = pred0 + ir0;
    vec4 recLat1 = pred1 + ir1;
    vec4 rq0 = clamp((recLat0 - pc.latMinLo) / (pc.latMaxLo - pc.latMinLo), 0.0, 1.0);
    vec4 rq1 = clamp((recLat1 - pc.latMinHi) / (pc.latMaxHi - pc.latMinHi), 0.0, 1.0);
    imageStore(imgRec0, px, rq0);
    imageStore(imgRec1, px, rq1);
}
)GLSL";

// ---------------------------------------------------------------------------
// GPU Helper: Unpack (Albedo, Normal, ORM/SpecGloss) -> RGBA8 + RG8 + RGBA8
// (Used for fast low-RAM Half-Res Uncompressed & Full-4K Ground-Truth Reference!)
// ---------------------------------------------------------------------------
inline const char* SHADER_UNCOMP_PACK = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0) uniform sampler2D texAlb;
layout(set = 0, binding = 1) uniform sampler2D texNrm;
layout(set = 0, binding = 2) uniform sampler2D texOrm;
layout(set = 0, binding = 3, rgba8) writeonly uniform image2D outAlb;
layout(set = 0, binding = 4, rgba8) writeonly uniform image2D outNrm;
layout(set = 0, binding = 5, rgba8) writeonly uniform image2D outOrm;

layout(push_constant) uniform PC {
    uint width;
    uint height;
    uint flags; // bit0=hasAlb, bit1=hasNrm, bit2=hasOrm, bit3=isSpecGloss, bit4=isMasked
    uint pad0;
    vec4 baseF;
    float roughF;
    float metalF;
    float glossF;
    float pad1;
} pc;

float smoothstep01(float e0, float e1, float x) {
    float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    if (p.x >= pc.width || p.y >= pc.height) return;
    vec2 uv = (vec2(p) + 0.5) / vec2(pc.width, pc.height);
    bool hasAlb = (pc.flags & 1u) != 0u;
    bool hasNrm = (pc.flags & 2u) != 0u;
    bool hasOrm = (pc.flags & 4u) != 0u;
    bool isSpecGloss = (pc.flags & 8u) != 0u;
    bool isMasked = (pc.flags & 16u) != 0u;

    vec4 alb = hasAlb ? textureLod(texAlb, uv, 0.0) * pc.baseF : pc.baseF;
    alb = clamp(alb, 0.0, 1.0);
    if (!isMasked) alb.a = 1.0;

    vec2 nxy = vec2(0.0);
    if (hasNrm) {
        vec2 nr = textureLod(texNrm, uv, 0.0).rg * 2.0 - 1.0;
        float len2 = dot(nr, nr);
        if (len2 > 0.99) nr *= 0.995 * inversesqrt(len2);
        nxy = clamp(nr, -1.0, 1.0);
    }

    float rough = pc.roughF, metal = pc.metalF;
    if (isSpecGloss) {
        if (hasOrm) {
            vec4 sg = textureLod(texOrm, uv, 0.0);
            rough = clamp(1.0 - sg.a * pc.glossF, 0.06, 1.0);
            metal = smoothstep01(0.28, 0.55, max(sg.r, max(sg.g, sg.b)));
        } else {
            rough = clamp(1.0 - pc.glossF, 0.06, 1.0);
            metal = 0.0;
        }
    } else if (hasOrm) {
        vec4 orm = textureLod(texOrm, uv, 0.0);
        rough = clamp(orm.g * pc.roughF, 0.06, 1.0);
        metal = clamp(orm.b * pc.metalF, 0.0, 1.0);
    }

    imageStore(outAlb, ivec2(p), alb);
    imageStore(outNrm, ivec2(p), vec4(nxy * 0.5 + 0.5, 0.0, 1.0));
    imageStore(outOrm, ivec2(p), vec4(alb.a, rough, metal, 1.0));
}
)GLSL";

// ---------------------------------------------------------------------------
// Complete GPU-Accelerated 8-Channel JTC Encoder Class
// Encodes directly from disk (.dds BC7 or .png/.jpg) on the GPU!
// Zero large host float buffers; encodes 196 native 4K/2K Bistro materials in ~3 s!
// ---------------------------------------------------------------------------
class GpuJtc8Encoder {
public:
    VkContext* vk = nullptr;
    VkContext::Pipe pipePack{}, pipeKlt{}, pipeDown{}, pipeMip{}, pipeUncomp{};
    VkSampler sampLinearRepeat = VK_NULL_HANDLE;
    VkSampler sampLinearClamp = VK_NULL_HANDLE;

    struct TmpImg {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t w = 0, h = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
    };

    TmpImg dummyTex; // 2x2 white RGBA8 for missing texture slots

    // Reusable scratch buffers (allocated once for up to 4096x4096)
    VkContext::Buf bufStats{}, bufKlt{}, bufMinMax{}, bufDir{}, bufPay{}, bufCursor{};
    VkContext::Buf stgBuf{};
    void* stgPtr = nullptr;
    double total_gpu_enc_ms = 0.0;
    static constexpr size_t STG_SIZE = 68ull * 1024ull * 1024ull; // 68 MB persistent mapped staging
    static constexpr uint32_t MAX_PAY_WORDS = 16u * 1024u * 1024u; // 64 MB scratch for single 4K mip0
    static constexpr uint32_t MAX_DIR_ENTRIES = 512u * 512u;       // 4096/8 = 512
    static constexpr uint32_t MAX_STAT_WGS = 64u * 64u;            // max strided workgroups

    void init(VkContext* ctx) {
        vk = ctx;
        sampLinearRepeat = vk->create_sampler(false);

        pipePack = vk->create_compute_pipeline(SHADER_ENC_PACK_STATS, {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 48);

        pipeKlt = vk->create_compute_pipeline(SHADER_ENC_KLT_MINMAX, {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 0);

        pipeDown = vk->create_compute_pipeline(SHADER_ENC_DOWNSAMPLE, {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 80);

        pipeMip = vk->create_compute_pipeline(SHADER_ENC_JTC8_MIP, {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 80);

        pipeUncomp = vk->create_compute_pipeline(SHADER_UNCOMP_PACK, {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 48);

        // Allocate reusable device-local scratch buffers (owned by vk->bufs, freed on ~VkContext)
        bufStats  = vk->create_buffer(MAX_STAT_WGS * 44 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufKlt    = vk->create_buffer(sizeof(KltUniformGPU), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufMinMax = vk->create_buffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufDir    = vk->create_buffer(MAX_DIR_ENTRIES * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufPay    = vk->create_buffer(size_t(MAX_PAY_WORDS) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bufCursor = vk->create_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        stgBuf    = vk->create_buffer(STG_SIZE, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkMapMemory(vk->device, stgBuf.mem, 0, STG_SIZE, 0, &stgPtr));

        uint8_t white[16];
        std::memset(white, 255, sizeof(white));
        dummyTex = upload_rgba8_img(white, 2, 2);
    }

    ~GpuJtc8Encoder() {
        if (!vk) return;
        if (stgPtr) { vkUnmapMemory(vk->device, stgBuf.mem); stgPtr = nullptr; }
        destroy_tmp(dummyTex);
    }

    struct TmpBuf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
    };

    TmpBuf make_tmp_buf(size_t sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags memFlags) {
        TmpBuf b{};
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(vk->device, &bci, nullptr, &b.buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(vk->device, b.buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = vk->find_mem(mr.memoryTypeBits, memFlags);
        VK_CHECK(vkAllocateMemory(vk->device, &mai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(vk->device, b.buf, b.mem, 0));
        return b;
    }

    void free_tmp_buf(TmpBuf& b) {
        if (!b.buf) return;
        vkDestroyBuffer(vk->device, b.buf, nullptr);
        vkFreeMemory(vk->device, b.mem, nullptr);
        b = {};
    }

    void upload_to_dev(const VkContext::Buf& dst, const void* data, size_t sz) {
        if (sz <= STG_SIZE) {
            std::memcpy(stgPtr, data, sz);
            VkCommandBuffer cmd = vk->begin_cmd();
            VkBufferCopy cpy{0, 0, sz};
            vkCmdCopyBuffer(cmd, stgBuf.buf, dst.buf, 1, &cpy);
            vk->end_submit_wait(cmd);
            return;
        }
        auto stg = make_tmp_buf(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(vk->device, stg.mem, 0, sz, 0, &p));
        std::memcpy(p, data, sz);
        vkUnmapMemory(vk->device, stg.mem);
        VkCommandBuffer cmd = vk->begin_cmd();
        VkBufferCopy cpy{0, 0, sz};
        vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &cpy);
        vk->end_submit_wait(cmd);
        free_tmp_buf(stg);
    }

    void download_from_dev(const VkContext::Buf& src, void* data, size_t sz) {
        if (sz <= STG_SIZE) {
            VkCommandBuffer cmd = vk->begin_cmd();
            VkBufferCopy cpy{0, 0, sz};
            vkCmdCopyBuffer(cmd, src.buf, stgBuf.buf, 1, &cpy);
            vk->end_submit_wait(cmd);
            std::memcpy(data, stgPtr, sz);
            return;
        }
        auto stg = make_tmp_buf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer cmd = vk->begin_cmd();
        VkBufferCopy cpy{0, 0, sz};
        vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &cpy);
        vk->end_submit_wait(cmd);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(vk->device, stg.mem, 0, sz, 0, &p));
        std::memcpy(data, p, sz);
        vkUnmapMemory(vk->device, stg.mem);
        free_tmp_buf(stg);
    }

    struct KltUniformGPU {
        float meanLo[4], meanHi[4];
        float weightLo[4], weightHi[4];
        float fwdLo[8][4], fwdHi[8][4];
        uint32_t width, height, pad0, pad1;
    };

    TmpImg create_tmp(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
        TmpImg t{};
        t.w = w; t.h = h; t.fmt = fmt;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        VK_CHECK(vkCreateImage(vk->device, &ici, nullptr, &t.img));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(vk->device, t.img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = vk->find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(vk->device, &mai, nullptr, &t.mem));
        VK_CHECK(vkBindImageMemory(vk->device, t.img, t.mem, 0));
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = t.img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(vk->device, &ivci, nullptr, &t.view));
        return t;
    }

    void destroy_tmp(TmpImg& t) {
        if (!t.img) return;
        vkDestroyImageView(vk->device, t.view, nullptr);
        vkDestroyImage(vk->device, t.img, nullptr);
        vkFreeMemory(vk->device, t.mem, nullptr);
        t = {};
    }

    TmpImg upload_rgba8_img(const uint8_t* rgba, uint32_t w, uint32_t h) {
        TmpImg t = create_tmp(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        size_t sz = size_t(w) * h * 4;
        bool usePersist = (sz <= STG_SIZE);
        TmpBuf stg{};
        VkBuffer srcBuf = stgBuf.buf;
        if (usePersist) {
            std::memcpy(stgPtr, rgba, sz);
        } else {
            stg = make_tmp_buf(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            void* p = nullptr;
            VK_CHECK(vkMapMemory(vk->device, stg.mem, 0, sz, 0, &p));
            std::memcpy(p, rgba, sz);
            vkUnmapMemory(vk->device, stg.mem);
            srcBuf = stg.buf;
        }

        VkCommandBuffer cmd = vk->begin_cmd();
        VkContext::img_barrier(cmd, t.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cmd, srcBuf, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        VkContext::img_barrier(cmd, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        vk->end_submit_wait(cmd);
        if (!usePersist) free_tmp_buf(stg);
        return t;
    }

    // Upload a texture directly from disk (.dds BC7 -> HW BC7_UNORM_BLOCK, or .png/.jpg -> RGBA8_UNORM)
    // Returns false if path empty/missing; outputs target capped (w,h) and native (nw,nh).
    bool load_source_tex_to_gpu(const std::string& path, int max_dim, float tex_scale,
                                TmpImg& outImg, int& outW, int& outH, int& outNatW, int& outNatH) {
        if (path.empty()) return false;
        if (path.size() > 4 && path.substr(path.size() - 4) == ".dds") {
            RawDDS dds;
            if (!load_dds_file(path, dds)) return false;
            outNatW = int(dds.width);
            outNatH = int(dds.height);
            int capW = std::max(64, int(std::round(dds.width * tex_scale)));
            int capH = std::max(64, int(std::round(dds.height * tex_scale)));
            capW = std::min(capW, max_dim);
            capH = std::min(capH, max_dim);

            // Always upload DDS mip 0 when target is >= 0.5x native so Half-Res is an exact 2x2
            // box-filtered downsample of mip 0 (avoiding pre-baked alpha darkening in DDS mip 1+).
            uint32_t mw = dds.width, mh = dds.height;
            size_t mipOff = 0;
            uint32_t chosenMip = 0;
            auto bc7_bytes = [](uint32_t w, uint32_t h) {
                return size_t(std::max(1u, (w + 3u) / 4u)) * size_t(std::max(1u, (h + 3u) / 4u)) * 16ull;
            };
            while (chosenMip + 1 < dds.mipCount && (int(mw) > capW * 2 || int(mh) > capH * 2)) {
                size_t b = bc7_bytes(mw, mh);
                if (mipOff + b >= dds.data.size()) break;
                mipOff += b;
                mw = std::max(1u, mw / 2u);
                mh = std::max(1u, mh / 2u);
                chosenMip++;
            }
            size_t mipBytes = bc7_bytes(mw, mh);
            if (mipOff + mipBytes > dds.data.size()) return false;

            outW = nearest_pow2_capped(capW, capW);
            outH = nearest_pow2_capped(capH, capH);

            outImg = create_tmp(mw, mh, VK_FORMAT_BC7_UNORM_BLOCK,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            bool usePersist = (mipBytes <= STG_SIZE);
            TmpBuf stg{};
            VkBuffer srcBuf = stgBuf.buf;
            if (usePersist) {
                std::memcpy(stgPtr, dds.data.data() + mipOff, mipBytes);
            } else {
                stg = make_tmp_buf(mipBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                void* p = nullptr;
                VK_CHECK(vkMapMemory(vk->device, stg.mem, 0, mipBytes, 0, &p));
                std::memcpy(p, dds.data.data() + mipOff, mipBytes);
                vkUnmapMemory(vk->device, stg.mem);
                srcBuf = stg.buf;
            }

            VkCommandBuffer cmd = vk->begin_cmd();
            VkContext::img_barrier(cmd, outImg.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {mw, mh, 1};
            vkCmdCopyBufferToImage(cmd, srcBuf, outImg.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
            VkContext::img_barrier(cmd, outImg.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            vk->end_submit_wait(cmd);
            if (!usePersist) free_tmp_buf(stg);
            return true;
        } else {
            int w, h, comp;
            uint8_t* px = stbi_load(path.c_str(), &w, &h, &comp, 4);
            if (!px) return false;
            outNatW = w; outNatH = h;
            int capW = std::min(max_dim, std::max(64, int(std::round(w * tex_scale))));
            int capH = std::min(max_dim, std::max(64, int(std::round(h * tex_scale))));
            outW = nearest_pow2_capped(w, capW);
            outH = nearest_pow2_capped(h, capH);
            outImg = upload_rgba8_img(px, uint32_t(w), uint32_t(h));
            stbi_image_free(px);
            return true;
        }
    }

    static float sortableUintToFloat(uint32_t u) {
        uint32_t bits = ((u & 0x80000000u) != 0u) ? (u & 0x7FFFFFFFu) : (~u);
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }

    void download_img_bytes(const TmpImg& img, uint32_t bpp_bytes, std::vector<uint8_t>& out) {
        size_t sz = size_t(img.w) * img.h * bpp_bytes;
        out.resize(sz);
        bool usePersist = (sz <= STG_SIZE);
        TmpBuf stg{};
        VkBuffer dstBuf = stgBuf.buf;
        if (!usePersist) {
            stg = make_tmp_buf(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            dstBuf = stg.buf;
        }
        VkCommandBuffer cmd = vk->begin_cmd();
        VkContext::img_barrier(cmd, img.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {img.w, img.h, 1};
        vkCmdCopyImageToBuffer(cmd, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstBuf, 1, &reg);
        VkContext::img_barrier(cmd, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vk->end_submit_wait(cmd);

        if (usePersist) {
            std::memcpy(out.data(), stgPtr, sz);
        } else {
            void* p = nullptr;
            VK_CHECK(vkMapMemory(vk->device, stg.mem, 0, sz, 0, &p));
            std::memcpy(out.data(), p, sz);
            vkUnmapMemory(vk->device, stg.mem);
            free_tmp_buf(stg);
        }
    }

    struct MatSourceDesc {
        std::string alb_path, nrm_path, orm_path;
        bool is_spec_gloss = false;
        bool is_alpha_masked = false;
        float baseF[4] = {0.75f, 0.75f, 0.75f, 1.0f};
        float roughF = 0.65f, metalF = 0.0f, glossF = 0.5f;
    };

    // Full GPU encode of a single PBR material straight from disk textures!
    // Outputs encoded JTC8MaterialEncoded, optional R8 alpha mask, and dimensions!
    JTC8MaterialEncoded encode_material_gpu(const MatSourceDesc& desc, int max_dim, float tex_scale,
                                            float q_base, float q_slope,
                                            std::vector<uint8_t>& outAlphaMask,
                                            int& outNatW, int& outNatH) {
        TmpImg imAlb{}, imNrm{}, imOrm{};
        int wA = 0, hA = 0, nwA = 64, nhA = 64;
        int wN = 0, hN = 0, nwN = 64, nhN = 64;
        int wO = 0, hO = 0, nwO = 64, nhO = 64;
        bool hasA = load_source_tex_to_gpu(desc.alb_path, max_dim, tex_scale, imAlb, wA, hA, nwA, nhA);
        bool hasN = load_source_tex_to_gpu(desc.nrm_path, max_dim, tex_scale, imNrm, wN, hN, nwN, nhN);
        bool hasO = load_source_tex_to_gpu(desc.orm_path, max_dim, tex_scale, imOrm, wO, hO, nwO, nhO);

        int W = 64, H = 64;
        outNatW = 64; outNatH = 64;
        if (hasA)      { W = wA; H = hA; outNatW = nwA; outNatH = nhA; }
        else if (hasN) { W = wN; H = hN; outNatW = nwN; outNatH = nhN; }
        else if (hasO) { W = wO; H = hO; outNatW = nwO; outNatH = nhO; }
        W = std::max(64, W);
        H = std::max(64, H);

        // Allocate per-material GPU work images (freed immediately at end of function!)
        TmpImg pbr0 = create_tmp(W, H, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        TmpImg pbr1 = create_tmp(W, H, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        TmpImg imgAlpha = create_tmp(desc.is_alpha_masked ? W : 2, desc.is_alpha_masked ? H : 2,
                                     VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        TmpImg lat0[3], lat1[3], rec0[3], rec1[3];
        for (int L = 0; L < 3; ++L) {
            uint32_t lw = std::max(1, W >> L), lh = std::max(1, H >> L);
            lat0[L] = create_tmp(lw, lh, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
            lat1[L] = create_tmp(lw, lh, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
            rec0[L] = create_tmp(lw, lh, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            rec1[L] = create_tmp(lw, lh, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        }
        uint32_t baseW = std::max(1, W >> 3), baseH = std::max(1, H >> 3);
        TmpImg base0 = create_tmp(baseW, baseH, VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        TmpImg base1 = create_tmp(baseW, baseH, VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        // Transition all working images to GENERAL
        {
            VkCommandBuffer cmd = vk->begin_cmd();
            auto toGen = [&](const TmpImg& t) {
                VkContext::img_barrier(cmd, t.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            };
            toGen(pbr0); toGen(pbr1); toGen(imgAlpha);
            for (int L = 0; L < 3; ++L) { toGen(lat0[L]); toGen(lat1[L]); toGen(rec0[L]); toGen(rec1[L]); }
            toGen(base0); toGen(base1);
            vk->end_submit_wait(cmd);
        }

        // Temporary descriptor pool for this material's passes (8 sets total)
        VkDescriptorPoolSize ps[3] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 20},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 40},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 20},
        };
        VkDescriptorPoolSize psU{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4};
        VkDescriptorPoolSize allPs[4] = {ps[0], ps[1], ps[2], psU};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 12; dpci.poolSizeCount = 4; dpci.pPoolSizes = allPs;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(vk->device, &dpci, nullptr, &pool));

        auto allocSet = [&](VkDescriptorSetLayout dsl) {
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
            VkDescriptorSet ds = VK_NULL_HANDLE;
            VK_CHECK(vkAllocateDescriptorSets(vk->device, &ai, &ds));
            return ds;
        };

        // --- PASS E1: Pack 8-ch PBR + Collect KLT Stats ---
        uint32_t wgx = (W + 15) / 16, wgy = (H + 15) / 16;
        uint32_t statStride = (W >= 2048 || H >= 2048) ? 4u : ((W >= 1024 || H >= 1024) ? 2u : 1u);
        uint32_t swgx = (wgx + statStride - 1u) / statStride;
        uint32_t swgy = (wgy + statStride - 1u) / statStride;
        uint32_t numStatWgs = swgx * swgy;

        VkDescriptorSet dsPack = allocSet(pipePack.dsl);
        {
            VkDescriptorImageInfo iA{sampLinearRepeat, hasA ? imAlb.view : dummyTex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iN{sampLinearRepeat, hasN ? imNrm.view : dummyTex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iO{sampLinearRepeat, hasO ? imOrm.view : dummyTex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo iP0{VK_NULL_HANDLE, pbr0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iP1{VK_NULL_HANDLE, pbr1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iAl{VK_NULL_HANDLE, imgAlpha.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo bSt{bufStats.buf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w[7] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPack, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iA, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPack, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iN, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPack, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iO, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPack, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iP0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPack, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iP1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPack, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iAl, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsPack, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bSt, nullptr},
            };
            vkUpdateDescriptorSets(vk->device, 7, w, 0, nullptr);
        }
        {
            struct PackPC {
                uint32_t w, h, flags, stride;
                float baseF[4];
                float roughF, metalF, glossF, pad;
            } pc{};
            pc.w = W; pc.h = H;
            pc.flags = (hasA ? 1u : 0u) | (hasN ? 2u : 0u) | (hasO ? 4u : 0u)
                     | (desc.is_spec_gloss ? 8u : 0u) | (desc.is_alpha_masked ? 16u : 0u);
            pc.stride = statStride;
            for (int i = 0; i < 4; ++i) pc.baseF[i] = desc.baseF[i];
            pc.roughF = desc.roughF; pc.metalF = desc.metalF; pc.glossF = desc.glossF;

            VkCommandBuffer cmd = vk->begin_cmd();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipePack.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipePack.layout, 0, 1, &dsPack, 0, nullptr);
            vkCmdPushConstants(cmd, pipePack.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, wgx, wgy, 1);
            vk->end_submit_wait(cmd);
        }

        // Source textures no longer needed!
        destroy_tmp(imAlb); destroy_tmp(imNrm); destroy_tmp(imOrm);

        if (desc.is_alpha_masked) {
            download_img_bytes(imgAlpha, 1, outAlphaMask);
        } else {
            outAlphaMask.clear();
        }
        destroy_tmp(imgAlpha);

        // --- CPU micro-step (< 0.05 ms): Solve exact 8x8 KLT from GPU stats ---
        std::vector<float> wgStats(size_t(numStatWgs) * 44);
        download_from_dev(bufStats, wgStats.data(), wgStats.size() * 4);

        double sum[8]{};
        double outer[36]{};
        double sampleCount = double(numStatWgs) * 256.0;
        for (uint32_t g = 0; g < numStatWgs; ++g) {
            const float* p = wgStats.data() + size_t(g) * 44;
            for (int c = 0; c < 8; ++c) sum[c] += double(p[c]);
            for (int k = 0; k < 36; ++k) outer[k] += double(p[8 + k]);
        }

        auto weights = DEFAULT_CH_WEIGHTS;
        weights[7] = desc.is_alpha_masked ? 1.0f : 0.65f;

        double mean[8]{};
        for (int c = 0; c < 8; ++c) mean[c] = sum[c] / sampleCount;
        double cov[8][8]{};
        int pair = 0;
        for (int r = 0; r < 8; ++r) {
            for (int c = r; c < 8; ++c) {
                double e_rc = outer[pair++] / sampleCount - mean[r] * mean[c];
                double w_rc = e_rc * double(weights[r]) * double(weights[c]);
                cov[r][c] = cov[c][r] = w_rc;
            }
        }
        KLTTransform klt = compute_klt_from_cov(mean, cov, weights, 8, false);

        // --- PASS E2: GPU KLT Forward Transform + Global Min/Max ---
        KltUniformGPU ku{};
        for (int c = 0; c < 4; ++c) {
            ku.meanLo[c] = klt.mean[c];      ku.meanHi[c] = klt.mean[c + 4];
            ku.weightLo[c] = klt.weights[c]; ku.weightHi[c] = klt.weights[c + 4];
        }
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 4; ++c) {
                ku.fwdLo[r][c] = klt.fwd[r][c];
                ku.fwdHi[r][c] = klt.fwd[r][c + 4];
            }
        }
        ku.width = W; ku.height = H;
        upload_to_dev(bufKlt, &ku, sizeof(ku));

        uint32_t initMM[16];
        for (int i = 0; i < 8; ++i) { initMM[i] = 0xFFFFFFFFu; initMM[8 + i] = 0u; }
        upload_to_dev(bufMinMax, initMM, sizeof(initMM));

        VkDescriptorSet dsKlt = allocSet(pipeKlt.dsl);
        {
            VkDescriptorImageInfo iP0{VK_NULL_HANDLE, pbr0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iP1{VK_NULL_HANDLE, pbr1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iL0{VK_NULL_HANDLE, lat0[0].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iL1{VK_NULL_HANDLE, lat1[0].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo bK{bufKlt.buf, 0, sizeof(ku)};
            VkDescriptorBufferInfo bMM{bufMinMax.buf, 0, 64};
            VkWriteDescriptorSet w[6] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iP0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iP1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iL0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iL1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bK, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsKlt, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMM, nullptr},
            };
            vkUpdateDescriptorSets(vk->device, 6, w, 0, nullptr);
        }
        {
            VkCommandBuffer cmd = vk->begin_cmd();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeKlt.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeKlt.layout, 0, 1, &dsKlt, 0, nullptr);
            vkCmdDispatch(cmd, wgx, wgy, 1);
            vk->end_submit_wait(cmd);
        }

        destroy_tmp(pbr0); destroy_tmp(pbr1);

        uint32_t rawMM[16]{};
        download_from_dev(bufMinMax, rawMM, sizeof(rawMM));
        JTC8MaterialEncoded out;
        out.width = W; out.height = H;
        out.is_alpha_masked = desc.is_alpha_masked;
        out.q_slope = q_slope;
        out.q_mip = {q_base, q_base * 0.85f, q_base * 0.72f};
        out.klt = klt;
        for (int c = 0; c < 8; ++c) {
            float mn = sortableUintToFloat(rawMM[c]);
            float mx = sortableUintToFloat(rawMM[8 + c]);
            float pad = std::max(0.02f * (mx - mn), 1e-4f);
            out.lat_min[c] = mn - pad;
            out.lat_max[c] = mx + pad;
        }

        // --- PASS E3: Build Latent Mip 1, Mip 2, and Quantized Base Mip 3 on GPU ---
        auto run_down = [&](const TmpImg& s0, const TmpImg& s1, const TmpImg& df0, const TmpImg& df1,
                            const TmpImg& du0, const TmpImg& du1, uint32_t dw, uint32_t dh, uint32_t toU8) {
            VkDescriptorSet ds = allocSet(pipeDown.dsl);
            VkDescriptorImageInfo iS0{VK_NULL_HANDLE, s0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iS1{VK_NULL_HANDLE, s1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iDF0{VK_NULL_HANDLE, df0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iDF1{VK_NULL_HANDLE, df1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iDU0{VK_NULL_HANDLE, du0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iDU1{VK_NULL_HANDLE, du1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[6] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iS0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iS1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDF0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDF1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDU0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDU1, nullptr, nullptr},
            };
            vkUpdateDescriptorSets(vk->device, 6, w, 0, nullptr);
            struct DownPC {
                uint32_t dw, dh, toU8, pad;
                float minLo[4], maxLo[4], minHi[4], maxHi[4];
            } pc{};
            pc.dw = dw; pc.dh = dh; pc.toU8 = toU8;
            for (int c = 0; c < 4; ++c) {
                pc.minLo[c] = out.lat_min[c];     pc.maxLo[c] = out.lat_max[c];
                pc.minHi[c] = out.lat_min[c + 4]; pc.maxHi[c] = out.lat_max[c + 4];
            }
            VkCommandBuffer cmd = vk->begin_cmd();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDown.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDown.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pipeDown.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (dw + 15) / 16, (dh + 15) / 16, 1);
            vk->end_submit_wait(cmd);
        };

        run_down(lat0[0], lat1[0], lat0[1], lat1[1], base0, base1, lat0[1].w, lat0[1].h, 0u);
        run_down(lat0[1], lat1[1], lat0[2], lat1[2], base0, base1, lat0[2].w, lat0[2].h, 0u);
        run_down(lat0[2], lat1[2], lat0[2], lat1[2], base0, base1, baseW, baseH, 1u);

        out.base_w = int(baseW);
        out.base_h = int(baseH);
        download_img_bytes(base0, 4, out.base_rgba0);
        download_img_bytes(base1, 4, out.base_rgba1);

        // --- PASS E4: Closed-Loop Laplacian DCT + Variable-Rate Bitstream Encode (mip 2 -> 1 -> 0) ---
        for (int L = 2; L >= 0; --L) {
            uint32_t zero = 0u;
            upload_to_dev(bufCursor, &zero, 4);

            const TmpImg& p0 = (L == 2) ? base0 : rec0[L + 1];
            const TmpImg& p1 = (L == 2) ? base1 : rec1[L + 1];

            VkDescriptorSet ds = allocSet(pipeMip.dsl);
            VkDescriptorImageInfo iGt0{VK_NULL_HANDLE, lat0[L].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iGt1{VK_NULL_HANDLE, lat1[L].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iP0{sampLinearRepeat, p0.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iP1{sampLinearRepeat, p1.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iR0{VK_NULL_HANDLE, rec0[L].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo iR1{VK_NULL_HANDLE, rec1[L].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo bD{bufDir.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bP{bufPay.buf, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo bC{bufCursor.buf, 0, 16};
            VkWriteDescriptorSet w[9] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iGt0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iGt1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iP0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iP1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iR0, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iR1, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bD, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bP, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bC, nullptr},
            };
            vkUpdateDescriptorSets(vk->device, 9, w, 0, nullptr);

            struct MipPC {
                uint32_t mw, mh;
                float qBase, qSlope;
                float minLo[4], maxLo[4], minHi[4], maxHi[4];
            } pc{};
            pc.mw = lat0[L].w; pc.mh = lat0[L].h;
            pc.qBase = out.q_mip[L]; pc.qSlope = q_slope;
            for (int c = 0; c < 4; ++c) {
                pc.minLo[c] = out.lat_min[c];     pc.maxLo[c] = out.lat_max[c];
                pc.minHi[c] = out.lat_min[c + 4]; pc.maxHi[c] = out.lat_max[c + 4];
            }

            auto tEnc0 = std::chrono::steady_clock::now();
            VkCommandBuffer cmd = vk->begin_cmd();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeMip.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeMip.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pipeMip.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, pc.mw / 8u, pc.mh / 8u, 1);
            vk->end_submit_wait(cmd);
            total_gpu_enc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tEnc0).count();

            uint32_t totalWords = 0u;
            download_from_dev(bufCursor, &totalWords, 4);
            uint32_t bxCnt = pc.mw / 8u, byCnt = pc.mh / 8u;
            auto& enc = out.mips[L];
            enc.width = int(pc.mw);
            enc.height = int(pc.mh);
            enc.blocks_x = int(bxCnt);
            enc.blocks_y = int(byCnt);
            enc.block_dir.resize(size_t(bxCnt) * byCnt);
            download_from_dev(bufDir, enc.block_dir.data(), enc.block_dir.size() * 4);
            enc.payload.resize(totalWords);
            if (totalWords > 0) {
                download_from_dev(bufPay, enc.payload.data(), size_t(totalWords) * 4);
            }
            out.dir_bits += uint64_t(enc.block_dir.size()) * 32ull;
            out.payload_bits += uint64_t(totalWords) * 32ull;
        }
        // Account for full mip>=3 base pyramid (2 x RGBA8_UNORM + mips down to 1x1 = 4/3x)
        out.base_bits = uint64_t(double(baseW) * double(baseH) * 64.0 * (4.0 / 3.0));

        vkDestroyDescriptorPool(vk->device, pool, nullptr);
        for (int L = 0; L < 3; ++L) { destroy_tmp(lat0[L]); destroy_tmp(lat1[L]); destroy_tmp(rec0[L]); destroy_tmp(rec1[L]); }
        destroy_tmp(base0); destroy_tmp(base1);
        return out;
    }

    // Fast GPU unpack of a single material into uncompressed mip-0 (Alb RGBA8, Nrm RG8, Orm RGBA8)
    void unpack_material_uncomp_gpu(const MatSourceDesc& desc, int max_dim, float tex_scale,
                                    int& outW, int& outH,
                                    std::vector<uint8_t>& outAlb,
                                    std::vector<uint8_t>& outNrmRG,
                                    std::vector<uint8_t>& outOrm) {
        TmpImg imAlb{}, imNrm{}, imOrm{};
        int wA = 0, hA = 0, nwA = 64, nhA = 64;
        int wN = 0, hN = 0, nwN = 64, nhN = 64;
        int wO = 0, hO = 0, nwO = 64, nhO = 64;
        bool hasA = load_source_tex_to_gpu(desc.alb_path, max_dim, tex_scale, imAlb, wA, hA, nwA, nhA);
        bool hasN = load_source_tex_to_gpu(desc.nrm_path, max_dim, tex_scale, imNrm, wN, hN, nwN, nhN);
        bool hasO = load_source_tex_to_gpu(desc.orm_path, max_dim, tex_scale, imOrm, wO, hO, nwO, nhO);

        int W = 64, H = 64;
        if (hasA)      { W = wA; H = hA; }
        else if (hasN) { W = wN; H = hN; }
        else if (hasO) { W = wO; H = hO; }
        W = std::max(64, W);
        H = std::max(64, H);
        outW = W; outH = H;

        TmpImg dstA = create_tmp(W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        TmpImg dstN = create_tmp(W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        TmpImg dstO = create_tmp(W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        VkDescriptorPoolSize ps[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 2; dpci.poolSizeCount = 2; dpci.pPoolSizes = ps;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(vk->device, &dpci, nullptr, &pool));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &pipeUncomp.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(vk->device, &ai, &ds));

        VkDescriptorImageInfo iA{sampLinearRepeat, hasA ? imAlb.view : dummyTex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iN{sampLinearRepeat, hasN ? imNrm.view : dummyTex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo iO{sampLinearRepeat, hasO ? imOrm.view : dummyTex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo oA{VK_NULL_HANDLE, dstA.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo oN{VK_NULL_HANDLE, dstN.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo oO{VK_NULL_HANDLE, dstO.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[6] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iN, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iO, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &oA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &oN, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &oO, nullptr, nullptr},
        };
        vkUpdateDescriptorSets(vk->device, 6, w, 0, nullptr);

        struct UncPC {
            uint32_t w, h, flags, pad0;
            float baseF[4];
            float roughF, metalF, glossF, pad1;
        } pc{};
        pc.w = W; pc.h = H;
        pc.flags = (hasA ? 1u : 0u) | (hasN ? 2u : 0u) | (hasO ? 4u : 0u)
                 | (desc.is_spec_gloss ? 8u : 0u) | (desc.is_alpha_masked ? 16u : 0u);
        for (int i = 0; i < 4; ++i) pc.baseF[i] = desc.baseF[i];
        pc.roughF = desc.roughF; pc.metalF = desc.metalF; pc.glossF = desc.glossF;

        VkCommandBuffer cmd = vk->begin_cmd();
        VkContext::img_barrier(cmd, dstA.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        VkContext::img_barrier(cmd, dstN.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        VkContext::img_barrier(cmd, dstO.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeUncomp.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeUncomp.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipeUncomp.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (W + 15) / 16, (H + 15) / 16, 1);
        vk->end_submit_wait(cmd);

        destroy_tmp(imAlb); destroy_tmp(imNrm); destroy_tmp(imOrm);

        std::vector<uint8_t> tmpNrm4;
        download_img_bytes(dstA, 4, outAlb);
        download_img_bytes(dstN, 4, tmpNrm4);
        download_img_bytes(dstO, 4, outOrm);

        size_t n = size_t(W) * H;
        outNrmRG.resize(n * 2);
        for (size_t i = 0; i < n; ++i) {
            outNrmRG[i * 2 + 0] = tmpNrm4[i * 4 + 0];
            outNrmRG[i * 2 + 1] = tmpNrm4[i * 4 + 1];
        }

        vkDestroyDescriptorPool(vk->device, pool, nullptr);
        destroy_tmp(dstA); destroy_tmp(dstN); destroy_tmp(dstO);
    }
};

} // namespace jtc
