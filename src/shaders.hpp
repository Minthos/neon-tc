#pragma once

namespace jtc {

// ---------------------------------------------------------------------------
// 1. GPU Covariance Reduction (In-game Procedural KLT Step 1)
// Computes sum of 8 channels + 36 upper-triangular weighted cross-products per 16x16 workgroup
// ---------------------------------------------------------------------------
inline const char* SHADER_COV_REDUCE = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D imgPbrLo; // R, G, B, Nx
layout(set = 0, binding = 1, rgba16f) readonly uniform image2D imgPbrHi; // Ny, Rough, Metal, AO

layout(std430, set = 0, binding = 2) writeonly buffer PartialOut {
    float partials[]; // 44 floats per workgroup: 8 sums + 36 outer sums
};

layout(push_constant) uniform PC {
    int width;
    int height;
    int stride;
    int pad;
} pc;

shared float s_acc[44][64];

void main() {
    uint tid = gl_LocalInvocationIndex;
    ivec2 coord = ivec2(gl_GlobalInvocationID.xy) * pc.stride;
    float v[8];
    if (coord.x < pc.width && coord.y < pc.height) {
        vec4 lo = imageLoad(imgPbrLo, coord);
        vec4 hi = imageLoad(imgPbrHi, coord);
        v[0] = lo.r; v[1] = lo.g; v[2] = lo.b; v[3] = lo.a;
        v[4] = hi.r; v[5] = hi.g; v[6] = hi.b; v[7] = hi.a;
    } else {
        for (int i = 0; i < 8; ++i) v[i] = 0.0;
    }

    for (int i = 0; i < 8; ++i) s_acc[i][tid] = v[i];
    int k = 8;
    for (int a = 0; a < 8; ++a) {
        for (int b = a; b < 8; ++b) {
            s_acc[k][tid] = v[a] * v[b];
            k++;
        }
    }
    barrier();

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            for (int m = 0; m < 44; ++m) {
                s_acc[m][tid] += s_acc[m][tid + s];
            }
        }
        barrier();
    }

    if (tid < 44u) {
        uint wg_id = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
        partials[wg_id * 44u + tid] = s_acc[tid][0];
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// 2. GPU KLT Projection (8 PBR channels -> 4 or 8 Latent channels)
// ---------------------------------------------------------------------------
inline const char* SHADER_KLT_PROJECT = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D imgPbrLo;
layout(set = 0, binding = 1, rgba16f) readonly uniform image2D imgPbrHi;
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D imgLatent0;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D imgLatent1;

layout(std140, set = 0, binding = 4) uniform KLTParams {
    vec4 meanLo;
    vec4 meanHi;
    vec4 weightLo;
    vec4 weightHi;
    // fwdLo[k] = fwd[k][0..3], fwdHi[k] = fwd[k][4..7]
    vec4 fwdLo[8];
    vec4 fwdHi[8];
    int width;
    int height;
    int numLatents;
    int pad;
} klt;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= klt.width || p.y >= klt.height) return;

    vec4 lo = (imageLoad(imgPbrLo, p) - klt.meanLo) * klt.weightLo;
    vec4 hi = (imageLoad(imgPbrHi, p) - klt.meanHi) * klt.weightHi;

    vec4 out0;
    out0.x = dot(klt.fwdLo[0], lo) + dot(klt.fwdHi[0], hi);
    out0.y = dot(klt.fwdLo[1], lo) + dot(klt.fwdHi[1], hi);
    out0.z = dot(klt.fwdLo[2], lo) + dot(klt.fwdHi[2], hi);
    out0.w = dot(klt.fwdLo[3], lo) + dot(klt.fwdHi[3], hi);
    imageStore(imgLatent0, p, out0);

    if (klt.numLatents > 4) {
        vec4 out1;
        out1.x = dot(klt.fwdLo[4], lo) + dot(klt.fwdHi[4], hi);
        out1.y = dot(klt.fwdLo[5], lo) + dot(klt.fwdHi[5], hi);
        out1.z = dot(klt.fwdLo[6], lo) + dot(klt.fwdHi[6], hi);
        out1.w = dot(klt.fwdLo[7], lo) + dot(klt.fwdHi[7], hi);
        imageStore(imgLatent1, p, out1);
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// 3. GPU 2x2 Box Downsample (for building latent mip pyramid)
// ---------------------------------------------------------------------------
inline const char* SHADER_DOWNSAMPLE = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D imgSrc;
layout(set = 0, binding = 1, rgba16f) writeonly uniform image2D imgDst;

layout(push_constant) uniform PC {
    int dstW;
    int dstH;
} pc;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= pc.dstW || p.y >= pc.dstH) return;
    ivec2 s = p * 2;
    vec4 v = 0.25 * (
        imageLoad(imgSrc, s) +
        imageLoad(imgSrc, s + ivec2(1, 0)) +
        imageLoad(imgSrc, s + ivec2(0, 1)) +
        imageLoad(imgSrc, s + ivec2(1, 1))
    );
    imageStore(imgDst, p, v);
}
)GLSL";

// ---------------------------------------------------------------------------
// 4. GPU JTC Block Encoder (Closed-Loop Laplacian + Separable 8x8 DCT +
//    Quantize + Variable-Rate Rice Pack + atomicAdd Alloc + IDCT Writeback)
// Works on 4 latent channels (1 RGBA16F) per pass (or 2 passes for 8 channels)
// ---------------------------------------------------------------------------
inline const char* SHADER_JTC_ENCODE = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D imgTarget;
layout(set = 0, binding = 1) uniform sampler2D texParentRecon; // bilinear repeat upsample
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D imgReconOut;

layout(std430, set = 0, binding = 3) writeonly buffer BlockDir {
    uint blockDir[];
};
layout(std430, set = 0, binding = 4) writeonly buffer PayloadBuf {
    uint payload[];
};
layout(std430, set = 0, binding = 5) buffer AllocCounter {
    uint wordCursor;
};

layout(push_constant) uniform PC {
    int width;
    int height;
    int useLaplacian;
    float qBase;
    float qSlope;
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

// Inverse zigzag: row-major index (ty*8+tx) -> zigzag position 0..63
const uint INV_ZIGZAG[64] = uint[64](
     0u,  1u,  5u,  6u, 14u, 15u, 27u, 28u,
     2u,  4u,  7u, 13u, 16u, 26u, 29u, 42u,
     3u,  8u, 12u, 17u, 25u, 30u, 41u, 43u,
     9u, 11u, 18u, 24u, 31u, 40u, 44u, 53u,
    10u, 19u, 23u, 32u, 39u, 45u, 52u, 54u,
    20u, 22u, 33u, 38u, 46u, 51u, 55u, 60u,
    21u, 34u, 37u, 47u, 50u, 56u, 59u, 61u,
    35u, 36u, 48u, 49u, 57u, 58u, 62u, 63u
);

shared vec4 s_a[64];
shared vec4 s_b[64];
shared ivec4 s_qz[64];     // stored directly in zigzag order!
shared uvec2 s_nzMask[4];  // 64-bit non-zero bitmask per channel (built in parallel!)
shared uint s_words[128];
shared uint s_outOffset;
shared uint s_outWords;

uint bitPos;
void writeBits(uint val, uint n) {
    if (n == 0u) return;
    uint w = bitPos >> 5u;
    uint b = bitPos & 31u;
    uint m = val & ((1u << n) - 1u);
    if (w < 126u) {
        s_words[w] |= (m << b);
        if (b + n > 32u) s_words[w + 1u] |= (m >> (32u - b));
    }
    bitPos += n;
}

void writeEG0(uint x) {
    uint v = x + 1u;
    uint m = uint(findMSB(v));
    writeBits(1u << m, m + 1u);
    if (m > 0u) writeBits(v - (1u << m), m);
}

void writeRiceCapped(uint mag, uint k) {
    uint q = mag >> k;
    uint r = mag & ((1u << k) - 1u);
    if (q < 12u) {
        writeBits((1u << q) - 1u, q + 1u);
    } else {
        writeBits((1u << 12u) - 1u, 13u);
        writeEG0(q - 12u);
    }
    if (k > 0u) writeBits(r, k);
}

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 8u + tx;
    ivec2 pix = ivec2(gl_WorkGroupID.xy) * 8 + ivec2(tx, ty);

    vec4 target = imageLoad(imgTarget, pix);
    vec4 pred = vec4(0.0);
    if (pc.useLaplacian != 0) {
        vec2 uv = (vec2(pix) + 0.5) / vec2(pc.width, pc.height);
        pred = textureLod(texParentRecon, uv, 0.0);
    }
    s_a[tid] = target - pred;
    barrier();

    // Forward 2D DCT (separable, all 4 channels vectorized in vec4!)
    // Row DCT: s_b[ty*8 + tx] = sum_k s_a[ty*8 + k] * DCT_C[tx*8 + k]
    vec4 sum = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        sum += s_a[ty * 8u + k] * DCT_C[tx * 8u + k];
    }
    s_b[tid] = sum;
    barrier();

    // Col DCT: dct = sum_k DCT_C[ty*8 + k] * s_b[k*8 + tx]
    vec4 dct = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        dct += DCT_C[ty * 8u + k] * s_b[k * 8u + tx];
    }

    float qs = pc.qBase * (1.0 + pc.qSlope * float(tx + ty));
    ivec4 qv = clamp(ivec4(round(dct / qs)), ivec4(-1023), ivec4(1023));
    uint zi = INV_ZIGZAG[tid];
    s_qz[zi] = qv;

    // Dequantize immediately for closed-loop inverse DCT
    s_a[tid] = vec4(qv) * qs;
    // Zero shared words & non-zero bitmasks cooperatively
    s_words[tid] = 0u;
    s_words[tid + 64u] = 0u;
    if (tid < 4u) s_nzMask[tid] = uvec2(0u);
    barrier();

    // All 64 threads build 64-bit non-zero bitmask per channel in parallel!
    uint bitWord = zi >> 5u;
    uint bitFlag = 1u << (zi & 31u);
    if (qv.x != 0) atomicOr(s_nzMask[0][bitWord], bitFlag);
    if (qv.y != 0) atomicOr(s_nzMask[1][bitWord], bitFlag);
    if (qv.z != 0) atomicOr(s_nzMask[2][bitWord], bitFlag);
    if (qv.w != 0) atomicOr(s_nzMask[3][bitWord], bitFlag);

    // Inverse 2D DCT in parallel across all 64 threads for closed-loop recon writeback
    vec4 isum = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        isum += s_a[ty * 8u + k] * DCT_C[k * 8u + tx];
    }
    s_b[tid] = isum;
    barrier();

    vec4 irecon = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        irecon += DCT_C[k * 8u + ty] * s_b[k * 8u + tx];
    }
    imageStore(imgReconOut, pix, pred + irecon);

    // Variable-rate pack on thread 0 — ONLY iterates over set bits via findLSB!
    if (tid == 0u) {
        uint activeMask = 0u;
        uint nnzCh[4];
        for (int c = 0; c < 4; ++c) {
            uvec2 m = s_nzMask[c];
            uint cnt = uint(bitCount(m.x) + bitCount(m.y));
            nnzCh[c] = cnt;
            if (cnt > 0u) activeMask |= (1u << uint(c));
        }

        if (activeMask == 0u) {
            s_outWords = 0u;
            s_outOffset = 0u;
            uint blkIdx = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
            blockDir[blkIdx] = 0u;
        } else {
            bitPos = 0u;
            writeBits(activeMask, 4u);
            for (int c = 0; c < 4; ++c) {
                if (((activeMask >> uint(c)) & 1u) == 0u) continue;
                uvec2 m = s_nzMask[c];
                // Fast optimal k selection touching ONLY non-zero coeffs
                uint cost0 = 0u, cost1 = 0u, cost2 = 0u, cost3 = 0u;
                for (uint halfIdx = 0u; halfIdx < 2u; ++halfIdx) {
                    uint w = m[halfIdx];
                    uint baseZ = halfIdx * 32u;
                    while (w != 0u) {
                        uint b = uint(findLSB(w));
                        w &= (w - 1u);
                        uint mag = uint(abs(s_qz[baseZ + b][c]) - 1);
                        cost0 += min(mag, 12u) + 1u;
                        cost1 += min(mag >> 1u, 12u) + 2u;
                        cost2 += min(mag >> 2u, 12u) + 3u;
                        cost3 += min(mag >> 3u, 12u) + 4u;
                    }
                }
                uint k = 0u; uint bc = cost0;
                if (cost1 < bc) { bc = cost1; k = 1u; }
                if (cost2 < bc) { bc = cost2; k = 2u; }
                if (cost3 < bc) { bc = cost3; k = 3u; }

                writeBits(nnzCh[c] - 1u, 6u);
                writeBits(k, 2u);
                int prev = -1;
                for (uint halfIdx = 0u; halfIdx < 2u; ++halfIdx) {
                    uint w = m[halfIdx];
                    uint baseZ = halfIdx * 32u;
                    while (w != 0u) {
                        uint b = uint(findLSB(w));
                        w &= (w - 1u);
                        uint pos = baseZ + b;
                        int v = s_qz[pos][c];
                        uint run = uint(int(pos) - prev - 1);
                        writeEG0(run);
                        writeRiceCapped(uint(abs(v) - 1), k);
                        writeBits(v < 0 ? 1u : 0u, 1u);
                        prev = int(pos);
                    }
                }
            }
            uint nw = min((bitPos + 31u) >> 5u, 126u);
            uint off = atomicAdd(wordCursor, nw);
            s_outWords = nw;
            s_outOffset = off;
            uint blkIdx = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
            blockDir[blkIdx] = (off << 8u) | nw;
        }
    }
    barrier();

    uint nw = s_outWords;
    if (nw > 0u) {
        uint off = s_outOffset;
        if (tid < nw) payload[off + tid] = s_words[tid];
        if (tid + 64u < nw) payload[off + tid + 64u] = s_words[tid + 64u];
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// 5. GPU JTC Block Decoder (Compute Pass 1: Variable-Rate -> Latent Tile Pool)
// Decodes an active list of visible 8x8 blocks (visibility buffer style!)
// ---------------------------------------------------------------------------
inline const char* SHADER_JTC_DECODE_BLOCK = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0) uniform sampler2D texParentRecon;
layout(set = 0, binding = 1, rgba16f) writeonly uniform image2D imgLatentOut;

layout(std430, set = 0, binding = 2) readonly buffer BlockDir {
    uint blockDir[];
};
layout(std430, set = 0, binding = 3) readonly buffer PayloadBuf {
    uint payload[];
};
layout(std430, set = 0, binding = 4) readonly buffer ActiveBlockList {
    uint activeBlocks[]; // packed (by << 16) | bx
};

layout(push_constant) uniform PC {
    int width;
    int height;
    int blocksX;
    int useLaplacian;
    float qBase;
    float qSlope;
    int useActiveList;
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

shared uint s_words[128];
shared vec4 s_dct[64];
shared vec4 s_tmp[64];

uint rBitPos;
uint rNumWords;

uint peek16() {
    uint w = rBitPos >> 5u;
    uint b = rBitPos & 31u;
    uint w0 = (w < rNumWords) ? s_words[w] : 0u;
    uint w1 = (w + 1u < rNumWords) ? s_words[w + 1u] : 0u;
    uint v = w0 >> b;
    if (b > 16u) v |= (w1 << (32u - b));
    return v & 0xFFFFu;
}

uint readBits(uint n) {
    if (n == 0u) return 0u;
    uint w = rBitPos >> 5u;
    uint b = rBitPos & 31u;
    uint w0 = (w < rNumWords) ? s_words[w] : 0u;
    uint w1 = (w + 1u < rNumWords) ? s_words[w + 1u] : 0u;
    uint v = w0 >> b;
    if (b + n > 32u) v |= (w1 << (32u - b));
    rBitPos += n;
    return v & ((1u << n) - 1u);
}

uint readEG0() {
    uint p = peek16();
    uint m = uint(findLSB(p | 0x8000u));
    rBitPos += m + 1u;
    uint rem = (m > 0u) ? readBits(m) : 0u;
    return ((1u << m) | rem) - 1u;
}

uint readRiceCapped(uint k) {
    uint p = peek16();
    uint q = uint(findLSB((~p) | 0x2000u));
    rBitPos += q + 1u;
    if (q >= 12u) q = 12u + readEG0();
    uint r = (k > 0u) ? readBits(k) : 0u;
    return (q << k) | r;
}

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 8u + tx;

    uint bx, by;
    if (pc.useActiveList != 0) {
        uint packed = activeBlocks[gl_WorkGroupID.x];
        bx = packed & 0xFFFFu;
        by = packed >> 16u;
    } else {
        bx = gl_WorkGroupID.x;
        by = gl_WorkGroupID.y;
    }

    ivec2 pix = ivec2(bx * 8u + tx, by * 8u + ty);
    uint blkIdx = by * uint(pc.blocksX) + bx;
    uint entry = blockDir[blkIdx];
    uint nw = entry & 0xFFu;
    uint off = entry >> 8u;

    vec4 pred = vec4(0.0);
    if (pc.useLaplacian != 0) {
        vec2 uv = (vec2(pix) + 0.5) / vec2(pc.width, pc.height);
        pred = textureLod(texParentRecon, uv, 0.0);
    }

    if (nw == 0u) {
        imageStore(imgLatentOut, pix, pred);
        return;
    }

    // Cooperative coalesced load of compressed words + zero s_dct
    s_dct[tid] = vec4(0.0);
    if (tid < nw) s_words[tid] = payload[off + tid];
    if (tid + 64u < nw) s_words[tid + 64u] = payload[off + tid + 64u];
    barrier();

    // Thread 0 unpacks loop-free variable-rate symbols directly into s_dct
    if (tid == 0u) {
        rBitPos = 0u;
        rNumWords = nw;
        uint activeMask = readBits(4u);
        for (int c = 0; c < 4; ++c) {
            if (((activeMask >> uint(c)) & 1u) == 0u) continue;
            uint nnz = readBits(6u) + 1u;
            uint k = readBits(2u);
            int zi = -1;
            for (uint i = 0u; i < nnz; ++i) {
                uint run = readEG0();
                zi += int(run) + 1;
                uint mag = readRiceCapped(k) + 1u;
                uint sign = readBits(1u);
                if (zi < 64) {
                    uint idx = ZIGZAG[zi];
                    uint u = idx & 7u;
                    uint v = idx >> 3u;
                    float fv = (sign != 0u) ? -float(mag) : float(mag);
                    s_dct[idx][c] = fv * pc.qBase * (1.0 + pc.qSlope * float(u + v));
                }
            }
        }
    }
    barrier();

    // Parallel separable 8x8 inverse DCT across all 64 threads
    vec4 isum = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        isum += s_dct[ty * 8u + k] * DCT_C[k * 8u + tx];
    }
    s_tmp[tid] = isum;
    barrier();

    vec4 irecon = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        irecon += DCT_C[k * 8u + ty] * s_tmp[k * 8u + tx];
    }

    imageStore(imgLatentOut, pix, pred + irecon);
}
)GLSL";

// ---------------------------------------------------------------------------
// 6. Direct Fragment-Shader-Style Single-Pixel Decoder (1920x1080 comparison)
// Evaluates 1 pixel directly from compressed stream (1-tap stochastic OR 4-tap bilinear)
// ---------------------------------------------------------------------------
inline const char* SHADER_FRAG_DIRECT_SHADE = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0) uniform sampler2D texParentRecon;
layout(std430, set = 0, binding = 1) readonly buffer BlockDir { uint blockDir[]; };
layout(std430, set = 0, binding = 2) readonly buffer PayloadBuf { uint payload[]; };
layout(set = 0, binding = 3, rgba8) writeonly uniform image2D imgOut;

layout(std140, set = 0, binding = 4) uniform ShadeParams {
    vec4 meanLo;
    vec4 meanHi;
    vec4 invWeightLo;
    vec4 invWeightHi;
    // invMat[c] = vec4(inv[c][0..3]) for c=0..7
    vec4 invMat[8];
    int screenW;
    int screenH;
    int texW;
    int texH;
    float qBase;
    float qSlope;
    int tapsMode; // 1 = single tap (stochastic/nearest), 4 = 4-tap bilinear
    int pad;
} sp;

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

uint gOff, gNw, gBp;
uint peek16G() {
    uint w = gBp >> 5u; uint b = gBp & 31u;
    uint w0 = (w < gNw) ? payload[gOff + w] : 0u;
    uint w1 = (w + 1u < gNw) ? payload[gOff + w + 1u] : 0u;
    uint v = w0 >> b;
    if (b > 16u) v |= (w1 << (32u - b));
    return v & 0xFFFFu;
}
uint readBitsG(uint n) {
    if (n == 0u) return 0u;
    uint w = gBp >> 5u; uint b = gBp & 31u;
    uint w0 = (w < gNw) ? payload[gOff + w] : 0u;
    uint w1 = (w + 1u < gNw) ? payload[gOff + w + 1u] : 0u;
    uint v = w0 >> b;
    if (b + n > 32u) v |= (w1 << (32u - b));
    gBp += n;
    return v & ((1u << n) - 1u);
}
uint readEG0G() {
    uint p = peek16G();
    uint m = uint(findLSB(p | 0x8000u));
    gBp += m + 1u;
    uint rem = (m > 0u) ? readBitsG(m) : 0u;
    return ((1u << m) | rem) - 1u;
}
uint readRiceG(uint k) {
    uint p = peek16G();
    uint q = uint(findLSB((~p) | 0x2000u));
    gBp += q + 1u;
    if (q >= 12u) q = 12u + readEG0G();
    uint r = (k > 0u) ? readBitsG(k) : 0u;
    return (q << k) | r;
}

vec4 decodeSingleTexel(ivec2 ip) {
    ip.x = ip.x & (sp.texW - 1);
    ip.y = ip.y & (sp.texH - 1);
    uint bx = uint(ip.x >> 3);
    uint by = uint(ip.y >> 3);
    uint tx = uint(ip.x & 7);
    uint ty = uint(ip.y & 7);

    vec2 uv = (vec2(ip) + 0.5) / vec2(sp.texW, sp.texH);
    vec4 pred = textureLod(texParentRecon, uv, 0.0);

    uint entry = blockDir[by * uint(sp.texW >> 3) + bx];
    gNw = entry & 0xFFu;
    if (gNw == 0u) return pred;
    gOff = entry >> 8u;
    gBp = 0u;

    uint activeMask = readBitsG(4u);
    vec4 res = vec4(0.0);
    for (int c = 0; c < 4; ++c) {
        if (((activeMask >> uint(c)) & 1u) == 0u) continue;
        uint nnz = readBitsG(6u) + 1u;
        uint k = readBitsG(2u);
        int zi = -1;
        float acc = 0.0;
        for (uint i = 0u; i < nnz; ++i) {
            uint run = readEG0G();
            zi += int(run) + 1;
            uint mag = readRiceG(k) + 1u;
            uint sign = readBitsG(1u);
            if (zi < 64) {
                uint idx = ZIGZAG[zi];
                uint u = idx & 7u;
                uint v = idx >> 3u;
                float fv = (sign != 0u) ? -float(mag) : float(mag);
                float coeff = fv * sp.qBase * (1.0 + sp.qSlope * float(u + v));
                acc += coeff * DCT_C[u * 8u + tx] * DCT_C[v * 8u + ty];
            }
        }
        res[c] = acc;
    }
    return pred + res;
}

vec3 shadePBR(vec4 lat) {
    vec4 pbrLo = vec4(dot(sp.invMat[0], lat), dot(sp.invMat[1], lat), dot(sp.invMat[2], lat), dot(sp.invMat[3], lat)) * sp.invWeightLo + sp.meanLo;
    vec4 pbrHi = vec4(dot(sp.invMat[4], lat), dot(sp.invMat[5], lat), dot(sp.invMat[6], lat), dot(sp.invMat[7], lat)) * sp.invWeightHi + sp.meanHi;

    vec3 alb = pow(clamp(pbrLo.rgb, 0.0, 1.0), vec3(2.2));
    vec2 nxy = clamp(vec2(pbrLo.a, pbrHi.r), -1.0, 1.0);
    vec3 N = normalize(vec3(nxy, sqrt(max(0.001, 1.0 - dot(nxy, nxy)))));
    float rough = clamp(pbrHi.g, 0.04, 1.0);
    float metal = clamp(pbrHi.b, 0.0, 1.0);
    float ao = clamp(pbrHi.a, 0.0, 1.0);

    vec3 V = normalize(vec3(0.25, 0.35, 0.90));
    vec3 L = normalize(vec3(0.60, 0.50, 0.65));
    vec3 H = normalize(V + L);
    float NdotV = max(dot(N, V), 0.001);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);
    float a = rough * rough;
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d + 1e-6);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    vec3 F0 = mix(vec3(0.04), alb, metal);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - HdotV, 5.0);
    vec3 spec = F * (D * G / (4.0 * NdotV * NdotL + 1e-5));
    vec3 diff = (1.0 - F) * (1.0 - metal) * alb / 3.14159265;
    vec3 col = (diff + spec) * vec3(2.6, 2.45, 2.2) * NdotL + (alb * (1.0 - metal) * 0.16 + F0 * 0.12 * (1.0 - rough)) * ao;
    return clamp(pow((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), vec3(1.0 / 2.2)), 0.0, 1.0);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= sp.screenW || px.y >= sp.screenH) return;

    // Perspective grazed plane UV (same across all 1080p shaders)
    vec2 ndc = (vec2(px) + 0.5) / vec2(sp.screenW, sp.screenH);
    float z = 1.0 / max(0.08, (1.0 - ndc.y) * 0.92 + 0.08);
    vec2 uv = vec2((ndc.x - 0.5) * z * 1.4, z * 0.65);

    vec2 tc = uv * vec2(sp.texW, sp.texH) - 0.5;
    ivec2 ip = ivec2(floor(tc));
    vec4 lat;
    if (sp.tapsMode == 1) {
        lat = decodeSingleTexel(ip);
    } else {
        vec2 f = fract(tc);
        vec4 v00 = decodeSingleTexel(ip);
        vec4 v10 = decodeSingleTexel(ip + ivec2(1, 0));
        vec4 v01 = decodeSingleTexel(ip + ivec2(0, 1));
        vec4 v11 = decodeSingleTexel(ip + ivec2(1, 1));
        lat = mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
    }
    imageStore(imgOut, px, vec4(shadePBR(lat), 1.0));
}
)GLSL";

// ---------------------------------------------------------------------------
// 7. Compute Pass 2: 1920x1080 Borderless Latent-Space Anisotropic Filter +
//    Single Per-Pixel KLT PBR Expand + GGX Shading
// Uses a page-table indirection into an 8x8 borderless latent tile pool (zero borders!)
// ---------------------------------------------------------------------------
inline const char* SHADER_ANISO_LATENT_SHADE = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D imgLatentPool;
layout(set = 0, binding = 1) uniform sampler2D texBaseMip; // hardware fallback for coarse mip >= 3
layout(std430, set = 0, binding = 2) readonly buffer PageTable {
    uint pageTable[]; // maps virtual (bx, by) -> physical tile (tx | (ty << 16))
};
layout(set = 0, binding = 3, rgba8) writeonly uniform image2D imgOut;
layout(set = 0, binding = 5) uniform sampler2D texLatentPoolHw; // hardware 16x aniso on 4-ch latent

layout(std140, set = 0, binding = 4) uniform AnisoParams {
    vec4 meanLo;
    vec4 meanHi;
    vec4 invWeightLo;
    vec4 invWeightHi;
    vec4 invMat[8];
    int screenW;
    int screenH;
    int texW;
    int texH;
    int maxAniso;   // 1, 4, 8, or 16
    int usePageTbl; // 0 = contiguous compute, 1 = borderless 8x8 page-table compute, 2 = HW 16x TMU on 4-ch latent
    int pad0;
    int pad1;
} ap;

vec4 fetchLatentTexel(ivec2 ip) {
    ip.x = ip.x & (ap.texW - 1);
    ip.y = ip.y & (ap.texH - 1);
    if (ap.usePageTbl != 0) {
        int bx = ip.x >> 3;
        int by = ip.y >> 3;
        uint pt = pageTable[by * (ap.texW >> 3) + bx];
        ivec2 phys = ivec2(int(pt & 0xFFFFu), int(pt >> 16u)) * 8 + (ip & 7);
        return imageLoad(imgLatentPool, phys);
    }
    return imageLoad(imgLatentPool, ip);
}

vec4 sampleLatentBilinear(vec2 uv) {
    vec2 tc = uv * vec2(ap.texW, ap.texH) - 0.5;
    ivec2 p0 = ivec2(floor(tc));
    vec2 f = fract(tc);
    vec4 v00 = fetchLatentTexel(p0);
    vec4 v10 = fetchLatentTexel(p0 + ivec2(1, 0));
    vec4 v01 = fetchLatentTexel(p0 + ivec2(0, 1));
    vec4 v11 = fetchLatentTexel(p0 + ivec2(1, 1));
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

vec2 planeUV(vec2 pix) {
    vec2 ndc = (pix + 0.5) / vec2(ap.screenW, ap.screenH);
    float z = 1.0 / max(0.08, (1.0 - ndc.y) * 0.92 + 0.08);
    return vec2((ndc.x - 0.5) * z * 1.4, z * 0.65);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= ap.screenW || px.y >= ap.screenH) return;

    vec2 uv = planeUV(vec2(px));
    vec2 dUVdx = planeUV(vec2(px) + vec2(1.0, 0.0)) - uv;
    vec2 dUVdy = planeUV(vec2(px) + vec2(0.0, 1.0)) - uv;

    // Texel-space Jacobian for elliptical anisotropic filtering
    vec2 jx = dUVdx * vec2(ap.texW, ap.texH);
    vec2 jy = dUVdy * vec2(ap.texW, ap.texH);
    float lx = length(jx);
    float ly = length(jy);
    vec2 majorDir = (lx >= ly) ? dUVdx : dUVdy;
    float majorLen = max(lx, ly);
    float minorLen = max(min(lx, ly), 1e-4);

    float ratio = clamp(majorLen / minorLen, 1.0, float(ap.maxAniso));
    int numTaps = clamp(int(ceil(ratio)), 1, ap.maxAniso);

    vec4 lat;
    if (ap.usePageTbl == 2) {
        lat = textureGrad(texLatentPoolHw, uv, dUVdx, dUVdy);
    } else if (minorLen >= 8.0) {
        // Coarse mip >= 3: 100% free hardware anisotropic sampling of tiny base mip!
        lat = textureGrad(texBaseMip, uv, dUVdx, dUVdy);
    } else if (numTaps == 1) {
        lat = sampleLatentBilinear(uv);
    } else {
        vec4 acc = vec4(0.0);
        float invN = 1.0 / float(numTaps);
        for (int i = 0; i < numTaps; ++i) {
            float t = (float(i) + 0.5) * invN - 0.5;
            acc += sampleLatentBilinear(uv + majorDir * t);
        }
        lat = acc * invN;
    }

    // Single per-pixel KLT expansion (4 latent -> 8 PBR channels, commutes with linear aniso filter!)
    vec4 pbrLo = vec4(dot(ap.invMat[0], lat), dot(ap.invMat[1], lat), dot(ap.invMat[2], lat), dot(ap.invMat[3], lat)) * ap.invWeightLo + ap.meanLo;
    vec4 pbrHi = vec4(dot(ap.invMat[4], lat), dot(ap.invMat[5], lat), dot(ap.invMat[6], lat), dot(ap.invMat[7], lat)) * ap.invWeightHi + ap.meanHi;

    vec3 alb = pow(clamp(pbrLo.rgb, 0.0, 1.0), vec3(2.2));
    vec2 nxy = clamp(vec2(pbrLo.a, pbrHi.r), -1.0, 1.0);
    float nLen = sqrt(dot(nxy, nxy) + max(0.001, 1.0 - dot(nxy, nxy)));
    vec3 N = normalize(vec3(nxy, sqrt(max(0.001, 1.0 - dot(nxy, nxy)))));
    float rough = clamp(pbrHi.g + max(0.0, 1.0 - nLen) * 0.5, 0.04, 1.0);
    float metal = clamp(pbrHi.b, 0.0, 1.0);
    float ao = clamp(pbrHi.a, 0.0, 1.0);

    vec3 V = normalize(vec3(0.25, 0.35, 0.90));
    vec3 L = normalize(vec3(0.60, 0.50, 0.65));
    vec3 H = normalize(V + L);
    float NdotV = max(dot(N, V), 0.001);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);
    float a = rough * rough;
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d + 1e-6);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    vec3 F0 = mix(vec3(0.04), alb, metal);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - HdotV, 5.0);
    vec3 spec = F * (D * G / (4.0 * NdotV * NdotL + 1e-5));
    vec3 diff = (1.0 - F) * (1.0 - metal) * alb / 3.14159265;
    vec3 col = (diff + spec) * vec3(2.6, 2.45, 2.2) * NdotL + (alb * (1.0 - metal) * 0.16 + F0 * 0.12 * (1.0 - rough)) * ao;
    col = clamp(pow((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), vec3(1.0 / 2.2)), 0.0, 1.0);

    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL";

// ---------------------------------------------------------------------------
// 8. Hardware TMU Baseline: 1920x1080 3x sampler2D (Albedo, Normal, ORM)
//    with Hardware 16x Anisotropy + Identical GGX Shading
// ---------------------------------------------------------------------------
inline const char* SHADER_HW_TMU_SHADE = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0) uniform sampler2D texAlbedo;
layout(set = 0, binding = 1) uniform sampler2D texNormal;
layout(set = 0, binding = 2) uniform sampler2D texOrm;
layout(set = 0, binding = 3, rgba8) writeonly uniform image2D imgOut;

layout(push_constant) uniform PC {
    int screenW;
    int screenH;
} pc;

vec2 planeUV(vec2 pix) {
    vec2 ndc = (pix + 0.5) / vec2(pc.screenW, pc.screenH);
    float z = 1.0 / max(0.08, (1.0 - ndc.y) * 0.92 + 0.08);
    return vec2((ndc.x - 0.5) * z * 1.4, z * 0.65);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.screenW || px.y >= pc.screenH) return;

    vec2 uv = planeUV(vec2(px));
    vec2 dUVdx = planeUV(vec2(px) + vec2(1.0, 0.0)) - uv;
    vec2 dUVdy = planeUV(vec2(px) + vec2(0.0, 1.0)) - uv;

    vec3 albSrgb = textureGrad(texAlbedo, uv, dUVdx, dUVdy).rgb;
    vec2 nrm01   = textureGrad(texNormal, uv, dUVdx, dUVdy).rg;
    vec3 orm     = textureGrad(texOrm, uv, dUVdx, dUVdy).rgb;

    vec3 alb = pow(clamp(albSrgb, 0.0, 1.0), vec3(2.2));
    vec2 nxy = nrm01 * 2.0 - 1.0;
    vec3 N = normalize(vec3(nxy, sqrt(max(0.001, 1.0 - dot(nxy, nxy)))));
    float ao = clamp(orm.r, 0.0, 1.0);
    float rough = clamp(orm.g, 0.04, 1.0);
    float metal = clamp(orm.b, 0.0, 1.0);

    vec3 V = normalize(vec3(0.25, 0.35, 0.90));
    vec3 L = normalize(vec3(0.60, 0.50, 0.65));
    vec3 H = normalize(V + L);
    float NdotV = max(dot(N, V), 0.001);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);
    float a = rough * rough;
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d + 1e-6);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    vec3 F0 = mix(vec3(0.04), alb, metal);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - HdotV, 5.0);
    vec3 spec = F * (D * G / (4.0 * NdotV * NdotL + 1e-5));
    vec3 diff = (1.0 - F) * (1.0 - metal) * alb / 3.14159265;
    vec3 col = (diff + spec) * vec3(2.6, 2.45, 2.2) * NdotL + (alb * (1.0 - metal) * 0.16 + F0 * 0.12 * (1.0 - rough)) * ao;
    col = clamp(pow((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), vec3(1.0 / 2.2)), 0.0, 1.0);

    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL";

} // namespace jtc
