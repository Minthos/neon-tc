#pragma once

// ---------------------------------------------------------------------------
// Fast Hardware-Exact BC7 Encoder & Decoder (Modes 6, 5, and 4 — 1-subset RGBA)
// Conforms bit-for-bit to Direct3D / Vulkan VK_FORMAT_BC7_UNORM_BLOCK spec.
// Designed for 4-channel decorrelated KLT latent spaces:
//   - Mode 6: 4D PCA line, 7+p (8-bit) RGBA endpoints, 4-bit (16-level) indices
//   - Mode 5: Independent 3-ch RGB (7-bit) + 1-ch A (8-bit), 2-bit rotation (all 4 swaps), 2-bit/2-bit indices
//   - Mode 4: Independent 3-ch RGB (5-bit) + 1-ch A (6-bit), 2-bit rotation + 1-bit indexMode, 2-bit/3-bit indices
// Evaluates distortion using per-channel importance weights w[4] (= ||W[:,c]||^2 in PBR space!).
// ---------------------------------------------------------------------------

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace jtc {

static constexpr int BC7_W2[4]  = {0, 21, 43, 64};
static constexpr int BC7_W3[8]  = {0, 9, 18, 27, 37, 46, 55, 64};
static constexpr int BC7_W4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

// Official D3D11 / Vulkan BC7 2-subset 64-partition bitmasks (bit i = subset of texel i in 0..15)
static constexpr uint16_t BC7_PART2[64] = {
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80,
    0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    0xAAAA, 0xF0F0, 0x5A5A, 0x33CC, 0x3C3C, 0x55AA, 0x9696, 0xA55A,
    0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C,
    0x9336, 0x9CC6, 0x817E, 0xE718, 0xCCF0, 0x0FCC, 0x7744, 0xEE22
};

// Official D3D11 / Vulkan BC7 2-subset anchor index for subset 1 (subset 0 anchor is always 0)
static constexpr uint8_t BC7_ANCHOR2[64] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15,  2,  8,  2,  2,  8,  8, 15,  2,  8,  2,  2,  8,  8,  2,  2,
    15, 15,  6,  8,  2,  8, 15, 15,  2,  8,  2,  2,  2, 15, 15,  6,
     6,  2,  6,  8, 15, 15,  2,  2, 15, 15, 15, 15, 15,  2,  2, 15
};

struct BitWriter128 {
    uint64_t lo = 0, hi = 0;
    int pos = 0;
    inline void put(uint32_t val, int bits) {
        uint64_t v = uint64_t(val) & ((1ull << bits) - 1ull);
        if (pos < 64) {
            lo |= (v << pos);
            if (pos + bits > 64) hi |= (v >> (64 - pos));
        } else {
            hi |= (v << (pos - 64));
        }
        pos += bits;
    }
    inline void store(uint8_t out[16]) const {
        std::memcpy(out, &lo, 8);
        std::memcpy(out + 8, &hi, 8);
    }
};

struct BitReader128 {
    uint64_t lo = 0, hi = 0;
    int pos = 0;
    explicit BitReader128(const uint8_t in[16]) {
        std::memcpy(&lo, in, 8);
        std::memcpy(&hi, in + 8, 8);
    }
    inline uint32_t get(int bits) {
        uint64_t mask = (1ull << bits) - 1ull;
        uint64_t res = 0;
        if (pos < 64) {
            res = (lo >> pos);
            if (pos + bits > 64) res |= (hi << (64 - pos));
        } else {
            res = (hi >> (pos - 64));
        }
        pos += bits;
        return uint32_t(res & mask);
    }
};

inline uint8_t bc7_interp(int e0, int e1, int w) {
    return uint8_t(((64 - w) * e0 + w * e1 + 32) >> 6);
}

inline void bc7_unrotate(uint8_t px[4], int rot) {
    if (rot == 1) std::swap(px[0], px[3]);
    else if (rot == 2) std::swap(px[1], px[3]);
    else if (rot == 3) std::swap(px[2], px[3]);
}

// Hardware-exact decoder for BC7 Modes 4, 5, 6 (matches VK_FORMAT_BC7_UNORM_BLOCK bit-for-bit!)
inline void decode_bc7_block(const uint8_t blk[16], uint8_t outRgba[16 * 4]) {
    BitReader128 br(blk);
    int mode = 0;
    while (mode < 8 && br.get(1) == 0) ++mode;

    if (mode == 6) {
        int r0 = br.get(7), r1 = br.get(7);
        int g0 = br.get(7), g1 = br.get(7);
        int b0 = br.get(7), b1 = br.get(7);
        int a0 = br.get(7), a1 = br.get(7);
        int p0 = br.get(1), p1 = br.get(1);
        int e0[4] = {(r0 << 1) | p0, (g0 << 1) | p0, (b0 << 1) | p0, (a0 << 1) | p0};
        int e1[4] = {(r1 << 1) | p1, (g1 << 1) | p1, (b1 << 1) | p1, (a1 << 1) | p1};
        for (int i = 0; i < 16; ++i) {
            int idx = br.get(i == 0 ? 3 : 4);
            int w = BC7_W4[idx];
            for (int c = 0; c < 4; ++c) outRgba[i * 4 + c] = bc7_interp(e0[c], e1[c], w);
        }
    } else if (mode == 5) {
        int rot = br.get(2);
        int r0 = br.get(7), r1 = br.get(7);
        int g0 = br.get(7), g1 = br.get(7);
        int b0 = br.get(7), b1 = br.get(7);
        int a0 = br.get(8), a1 = br.get(8);
        int e0[4] = {(r0 << 1) | (r0 >> 6), (g0 << 1) | (g0 >> 6), (b0 << 1) | (b0 >> 6), a0};
        int e1[4] = {(r1 << 1) | (r1 >> 6), (g1 << 1) | (g1 >> 6), (b1 << 1) | (b1 >> 6), a1};
        int cIdx[16], aIdx[16];
        for (int i = 0; i < 16; ++i) cIdx[i] = br.get(i == 0 ? 1 : 2);
        for (int i = 0; i < 16; ++i) aIdx[i] = br.get(i == 0 ? 1 : 2);
        for (int i = 0; i < 16; ++i) {
            uint8_t px[4] = {
                bc7_interp(e0[0], e1[0], BC7_W2[cIdx[i]]),
                bc7_interp(e0[1], e1[1], BC7_W2[cIdx[i]]),
                bc7_interp(e0[2], e1[2], BC7_W2[cIdx[i]]),
                bc7_interp(e0[3], e1[3], BC7_W2[aIdx[i]])
            };
            bc7_unrotate(px, rot);
            std::memcpy(outRgba + i * 4, px, 4);
        }
    } else if (mode == 4) {
        int rot = br.get(2);
        int idxMode = br.get(1);
        int r0 = br.get(5), r1 = br.get(5);
        int g0 = br.get(5), g1 = br.get(5);
        int b0 = br.get(5), b1 = br.get(5);
        int a0 = br.get(6), a1 = br.get(6);
        int e0[4] = {(r0 << 3) | (r0 >> 2), (g0 << 3) | (g0 >> 2), (b0 << 3) | (b0 >> 2), (a0 << 2) | (a0 >> 4)};
        int e1[4] = {(r1 << 3) | (r1 >> 2), (g1 << 3) | (g1 >> 2), (b1 << 3) | (b1 >> 2), (a1 << 2) | (a1 >> 4)};
        int idx2[16], idx3[16];
        for (int i = 0; i < 16; ++i) idx2[i] = br.get(i == 0 ? 1 : 2);
        for (int i = 0; i < 16; ++i) idx3[i] = br.get(i == 0 ? 2 : 3);
        for (int i = 0; i < 16; ++i) {
            int cw = idxMode ? BC7_W3[idx3[i]] : BC7_W2[idx2[i]];
            int aw = idxMode ? BC7_W2[idx2[i]] : BC7_W3[idx3[i]];
            uint8_t px[4] = {
                bc7_interp(e0[0], e1[0], cw),
                bc7_interp(e0[1], e1[1], cw),
                bc7_interp(e0[2], e1[2], cw),
                bc7_interp(e0[3], e1[3], aw)
            };
            bc7_unrotate(px, rot);
            std::memcpy(outRgba + i * 4, px, 4);
        }
    } else if (mode == 7) {
        int part = br.get(6);
        int q[4][4]; // [channel][ep 0..3]
        for (int c = 0; c < 4; ++c)
            for (int e = 0; e < 4; ++e) q[c][e] = br.get(5);
        int p[4];
        for (int e = 0; e < 4; ++e) p[e] = br.get(1);
        int ep[4][4];
        for (int c = 0; c < 4; ++c)
            for (int e = 0; e < 4; ++e) {
                int v6 = (q[c][e] << 1) | p[e];
                ep[c][e] = (v6 << 2) | (v6 >> 4);
            }
        uint16_t mask = BC7_PART2[part];
        int anc1 = BC7_ANCHOR2[part];
        for (int i = 0; i < 16; ++i) {
            int sub = (mask >> i) & 1;
            int idx = br.get((i == 0 || i == anc1) ? 1 : 2);
            int w = BC7_W2[idx];
            for (int c = 0; c < 4; ++c)
                outRgba[i * 4 + c] = bc7_interp(ep[c][sub * 2], ep[c][sub * 2 + 1], w);
        }
    } else {
        std::memset(outRgba, 0, 64);
    }
}

// Helper: fit a D-dimensional weighted PCA line + 2-step least-squares endpoint refinement
template <int D>
inline void fit_line_endpoints(const float pts[16][D], const float wch[D], const int* wtab, int nLev,
                               float e0[D], float e1[D], int idxOut[16]) {
    float mean[D]{};
    for (int i = 0; i < 16; ++i) for (int c = 0; c < D; ++c) mean[c] += pts[i][c];
    for (int c = 0; c < D; ++c) mean[c] *= (1.0f / 16.0f);

    // Weighted covariance power iteration for principal axis
    float cov[D][D]{};
    for (int i = 0; i < 16; ++i) {
        float d[D];
        for (int c = 0; c < D; ++c) d[c] = (pts[i][c] - mean[c]) * std::sqrt(wch[c]);
        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) cov[r][c] += d[r] * d[c];
    }
    float axis[D]{};
    // Init with largest-variance channel
    int bestC = 0;
    for (int c = 1; c < D; ++c) if (cov[c][c] > cov[bestC][bestC]) bestC = c;
    axis[bestC] = 1.0f;
    for (int it = 0; it < 6; ++it) {
        float nxt[D]{};
        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) nxt[r] += cov[r][c] * axis[c];
        float len = 0.0f;
        for (int c = 0; c < D; ++c) len += nxt[c] * nxt[c];
        if (len < 1e-10f) break;
        float inv = 1.0f / std::sqrt(len);
        for (int c = 0; c < D; ++c) axis[c] = nxt[c] * inv;
    }

    float tMin = 1e30f, tMax = -1e30f;
    for (int i = 0; i < 16; ++i) {
        float t = 0.0f;
        for (int c = 0; c < D; ++c) t += (pts[i][c] - mean[c]) * std::sqrt(wch[c]) * axis[c];
        tMin = std::min(tMin, t);
        tMax = std::max(tMax, t);
    }
    for (int c = 0; c < D; ++c) {
        float invS = (wch[c] > 1e-8f) ? (1.0f / std::sqrt(wch[c])) : 0.0f;
        e0[c] = std::clamp(mean[c] + tMin * axis[c] * invS, 0.0f, 255.0f);
        e1[c] = std::clamp(mean[c] + tMax * axis[c] * invS, 0.0f, 255.0f);
    }

    // 2 iterations of closed-form least-squares endpoint refinement
    for (int it = 0; it < 2; ++it) {
        double a00 = 0, a01 = 0, a11 = 0;
        double b0[D]{}, b1[D]{};
        float dir[D], denom = 0.0f;
        for (int c = 0; c < D; ++c) { dir[c] = e1[c] - e0[c]; denom += dir[c] * dir[c] * wch[c]; }
        float invDen = (denom > 1e-6f) ? (64.0f / denom) : 0.0f;

        for (int i = 0; i < 16; ++i) {
            int bestK = 0;
            if (invDen > 0.0f) {
                float num = 0.0f;
                for (int c = 0; c < D; ++c) num += (pts[i][c] - e0[c]) * dir[c] * wch[c];
                float proj = std::clamp(num * invDen, 0.0f, 64.0f);
                // Nearest weight in wtab
                float bd = 1e30f;
                for (int k = 0; k < nLev; ++k) {
                    float d = std::abs(proj - float(wtab[k]));
                    if (d < bd) { bd = d; bestK = k; }
                }
            }
            idxOut[i] = bestK;
            double w1 = double(wtab[bestK]) / 64.0;
            double w0 = 1.0 - w1;
            a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
            for (int c = 0; c < D; ++c) { b0[c] += w0 * pts[i][c]; b1[c] += w1 * pts[i][c]; }
        }
        double det = a00 * a11 - a01 * a01;
        if (det > 1e-6) {
            for (int c = 0; c < D; ++c) {
                e0[c] = std::clamp(float((a11 * b0[c] - a01 * b1[c]) / det), 0.0f, 255.0f);
                e1[c] = std::clamp(float((a00 * b1[c] - a01 * b0[c]) / det), 0.0f, 255.0f);
            }
        }
    }
}

// Fast weighted BC7 block encoder (evaluates Mode 6, Mode 5 x 4 rot, Mode 4 x 4 rot x 2 idxMode)
inline void encode_bc7_block(const float blk01[16][4], const float chWeights[4], uint8_t out[16]) {
    float pts[16][4];
    for (int i = 0; i < 16; ++i)
        for (int c = 0; c < 4; ++c)
            pts[i][c] = std::clamp(blk01[i][c], 0.0f, 1.0f) * 255.0f;

    double bestErr = 1e30;
    uint8_t bestBlk[16]{};

    auto eval_candidate = [&](const uint8_t cand[16]) {
        uint8_t dec[64];
        decode_bc7_block(cand, dec);
        double err = 0.0;
        for (int i = 0; i < 16; ++i)
            for (int c = 0; c < 4; ++c) {
                double d = double(pts[i][c]) - double(dec[i * 4 + c]);
                err += double(chWeights[c]) * d * d;
            }
        if (err < bestErr) {
            bestErr = err;
            std::memcpy(bestBlk, cand, 16);
        }
    };

    // --- Candidate 1: Mode 6 (1-subset 4D line, 7+p endpoints, 4-bit indices) ---
    {
        float f0[4], f1[4];
        int idx[16];
        fit_line_endpoints<4>(pts, chWeights, BC7_W4, 16, f0, f1, idx);
        // Try both p0/p1 parity choices via rounding
        int q0[4], q1[4], p0 = 0, p1 = 0;
        {
            // Choose p0, p1 minimizing rounding error across 4 channels
            double b0 = 1e30, b1 = 1e30;
            for (int p = 0; p < 2; ++p) {
                double e = 0.0;
                for (int c = 0; c < 4; ++c) {
                    int v = std::clamp(int(std::lround((f0[c] - p) * 0.5f)), 0, 127);
                    double d = double((v << 1) | p) - f0[c];
                    e += chWeights[c] * d * d;
                }
                if (e < b0) { b0 = e; p0 = p; }
                e = 0.0;
                for (int c = 0; c < 4; ++c) {
                    int v = std::clamp(int(std::lround((f1[c] - p) * 0.5f)), 0, 127);
                    double d = double((v << 1) | p) - f1[c];
                    e += chWeights[c] * d * d;
                }
                if (e < b1) { b1 = e; p1 = p; }
            }
            for (int c = 0; c < 4; ++c) {
                q0[c] = std::clamp(int(std::lround((f0[c] - p0) * 0.5f)), 0, 127);
                q1[c] = std::clamp(int(std::lround((f1[c] - p1) * 0.5f)), 0, 127);
            }
        }
        int e0[4], e1[4];
        for (int c = 0; c < 4; ++c) { e0[c] = (q0[c] << 1) | p0; e1[c] = (q1[c] << 1) | p1; }

        // Exact optimal 4-bit index selection against quantized endpoints
        for (int i = 0; i < 16; ++i) {
            int bk = 0; double be = 1e30;
            for (int k = 0; k < 16; ++k) {
                double e = 0.0;
                for (int c = 0; c < 4; ++c) {
                    double d = double(pts[i][c]) - double(bc7_interp(e0[c], e1[c], BC7_W4[k]));
                    e += chWeights[c] * d * d;
                }
                if (e < be) { be = e; bk = k; }
            }
            idx[i] = bk;
        }
        // Anchor bit rule: idx[0] MSB must be 0 -> flip endpoints & indices if idx[0] >= 8
        if (idx[0] >= 8) {
            for (int c = 0; c < 4; ++c) std::swap(q0[c], q1[c]);
            std::swap(p0, p1);
            for (int i = 0; i < 16; ++i) idx[i] = 15 - idx[i];
        }
        BitWriter128 bw;
        bw.put(1u << 6, 7);
        for (int c = 0; c < 4; ++c) { bw.put(q0[c], 7); bw.put(q1[c], 7); }
        bw.put(p0, 1); bw.put(p1, 1);
        for (int i = 0; i < 16; ++i) bw.put(idx[i], i == 0 ? 3 : 4);
        uint8_t cand[16]; bw.store(cand);
        eval_candidate(cand);
        if (bestErr < 1e-4) {
            std::memcpy(out, bestBlk, 16);
            return;
        }
    }

    // --- Candidates 2..13: Mode 5 (4 rot) & Mode 4 (4 rot x 2 idxMode) ---
    for (int rot = 0; rot < 4; ++rot) {
        float rRgb[16][3], rA[16][1];
        float wRgb[3], wA[1];
        int perm[4] = {0, 1, 2, 3};
        if (rot == 1) std::swap(perm[0], perm[3]);
        else if (rot == 2) std::swap(perm[1], perm[3]);
        else if (rot == 3) std::swap(perm[2], perm[3]);
        for (int c = 0; c < 3; ++c) wRgb[c] = chWeights[perm[c]];
        wA[0] = chWeights[perm[3]];
        for (int i = 0; i < 16; ++i) {
            for (int c = 0; c < 3; ++c) rRgb[i][c] = pts[i][perm[c]];
            rA[i][0] = pts[i][perm[3]];
        }

        // Mode 5: 2-bit RGB (7-bit ep) + 2-bit A (8-bit ep)
        {
            float ce0[3], ce1[3], ae0[1], ae1[1];
            int cIdx[16], aIdx[16];
            fit_line_endpoints<3>(rRgb, wRgb, BC7_W2, 4, ce0, ce1, cIdx);
            fit_line_endpoints<1>(rA,   wA,   BC7_W2, 4, ae0, ae1, aIdx);
            int qr0[3], qr1[3], qa0 = std::clamp(int(std::lround(ae0[0])), 0, 255), qa1 = std::clamp(int(std::lround(ae1[0])), 0, 255);
            int er0[3], er1[3];
            for (int c = 0; c < 3; ++c) {
                qr0[c] = std::clamp(int(std::lround(ce0[c] * (127.0f / 255.0f))), 0, 127);
                qr1[c] = std::clamp(int(std::lround(ce1[c] * (127.0f / 255.0f))), 0, 127);
                er0[c] = (qr0[c] << 1) | (qr0[c] >> 6);
                er1[c] = (qr1[c] << 1) | (qr1[c] >> 6);
            }
            for (int i = 0; i < 16; ++i) {
                int bk = 0; double be = 1e30;
                for (int k = 0; k < 4; ++k) {
                    double e = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        double d = double(rRgb[i][c]) - double(bc7_interp(er0[c], er1[c], BC7_W2[k]));
                        e += wRgb[c] * d * d;
                    }
                    if (e < be) { be = e; bk = k; }
                }
                cIdx[i] = bk;
                bk = 0; be = 1e30;
                for (int k = 0; k < 4; ++k) {
                    double d = std::abs(double(rA[i][0]) - double(bc7_interp(qa0, qa1, BC7_W2[k])));
                    if (d < be) { be = d; bk = k; }
                }
                aIdx[i] = bk;
            }
            if (cIdx[0] >= 2) { for (int c = 0; c < 3; ++c) std::swap(qr0[c], qr1[c]); for (int i = 0; i < 16; ++i) cIdx[i] = 3 - cIdx[i]; }
            if (aIdx[0] >= 2) { std::swap(qa0, qa1); for (int i = 0; i < 16; ++i) aIdx[i] = 3 - aIdx[i]; }
            BitWriter128 bw;
            bw.put(1u << 5, 6);
            bw.put(rot, 2);
            for (int c = 0; c < 3; ++c) { bw.put(qr0[c], 7); bw.put(qr1[c], 7); }
            bw.put(qa0, 8); bw.put(qa1, 8);
            for (int i = 0; i < 16; ++i) bw.put(cIdx[i], i == 0 ? 1 : 2);
            for (int i = 0; i < 16; ++i) bw.put(aIdx[i], i == 0 ? 1 : 2);
            uint8_t cand[16]; bw.store(cand);
            eval_candidate(cand);
        }

        // Mode 4: idxMode=0 (2-bit RGB, 3-bit A) and idxMode=1 (3-bit RGB, 2-bit A)
        for (int idxMode = 0; idxMode < 2; ++idxMode) {
            const int* cTab = idxMode ? BC7_W3 : BC7_W2;
            const int* aTab = idxMode ? BC7_W2 : BC7_W3;
            int cLev = idxMode ? 8 : 4;
            int aLev = idxMode ? 4 : 8;
            float ce0[3], ce1[3], ae0[1], ae1[1];
            int cIdx[16], aIdx[16];
            fit_line_endpoints<3>(rRgb, wRgb, cTab, cLev, ce0, ce1, cIdx);
            fit_line_endpoints<1>(rA,   wA,   aTab, aLev, ae0, ae1, aIdx);

            int qr0[3], qr1[3], er0[3], er1[3];
            for (int c = 0; c < 3; ++c) {
                qr0[c] = std::clamp(int(std::lround(ce0[c] * (31.0f / 255.0f))), 0, 31);
                qr1[c] = std::clamp(int(std::lround(ce1[c] * (31.0f / 255.0f))), 0, 31);
                er0[c] = (qr0[c] << 3) | (qr0[c] >> 2);
                er1[c] = (qr1[c] << 3) | (qr1[c] >> 2);
            }
            int qa0 = std::clamp(int(std::lround(ae0[0] * (63.0f / 255.0f))), 0, 63);
            int qa1 = std::clamp(int(std::lround(ae1[0] * (63.0f / 255.0f))), 0, 63);
            int ea0 = (qa0 << 2) | (qa0 >> 4), ea1 = (qa1 << 2) | (qa1 >> 4);

            for (int i = 0; i < 16; ++i) {
                int bk = 0; double be = 1e30;
                for (int k = 0; k < cLev; ++k) {
                    double e = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        double d = double(rRgb[i][c]) - double(bc7_interp(er0[c], er1[c], cTab[k]));
                        e += wRgb[c] * d * d;
                    }
                    if (e < be) { be = e; bk = k; }
                }
                cIdx[i] = bk;
                bk = 0; be = 1e30;
                for (int k = 0; k < aLev; ++k) {
                    double d = std::abs(double(rA[i][0]) - double(bc7_interp(ea0, ea1, aTab[k])));
                    if (d < be) { be = d; bk = k; }
                }
                aIdx[i] = bk;
            }
            if (cIdx[0] >= (cLev / 2)) { for (int c = 0; c < 3; ++c) std::swap(qr0[c], qr1[c]); for (int i = 0; i < 16; ++i) cIdx[i] = (cLev - 1) - cIdx[i]; }
            if (aIdx[0] >= (aLev / 2)) { std::swap(qa0, qa1); for (int i = 0; i < 16; ++i) aIdx[i] = (aLev - 1) - aIdx[i]; }

            const int* idx2 = idxMode ? aIdx : cIdx;
            const int* idx3 = idxMode ? cIdx : aIdx;
            BitWriter128 bw;
            bw.put(1u << 4, 5);
            bw.put(rot, 2);
            bw.put(idxMode, 1);
            for (int c = 0; c < 3; ++c) { bw.put(qr0[c], 5); bw.put(qr1[c], 5); }
            bw.put(qa0, 6); bw.put(qa1, 6);
            for (int i = 0; i < 16; ++i) bw.put(idx2[i], i == 0 ? 1 : 2);
            for (int i = 0; i < 16; ++i) bw.put(idx3[i], i == 0 ? 2 : 3);
            uint8_t cand[16]; bw.store(cand);
            eval_candidate(cand);
        }
    }

    // --- Candidate 14: Mode 7 (2-subset 64-partition RGBA, 5+p endpoints, 2-bit indices) ---
    // Fast partition screening: pick top-3 lowest-variance partitions out of all 64, then fit full Mode 7!
    {
        double partScore[64];
        for (int p = 0; p < 64; ++p) {
            uint16_t m = BC7_PART2[p];
            double s0[4]{}, s1[4]{}, sq0 = 0, sq1 = 0;
            int n0 = 0, n1 = 0;
            for (int i = 0; i < 16; ++i) {
                if ((m >> i) & 1) {
                    ++n1;
                    for (int c = 0; c < 4; ++c) { s1[c] += pts[i][c]; sq1 += chWeights[c] * pts[i][c] * pts[i][c]; }
                } else {
                    ++n0;
                    for (int c = 0; c < 4; ++c) { s0[c] += pts[i][c]; sq0 += chWeights[c] * pts[i][c] * pts[i][c]; }
                }
            }
            double v0 = sq0, v1 = sq1;
            if (n0 > 0) for (int c = 0; c < 4; ++c) v0 -= chWeights[c] * (s0[c] * s0[c]) / double(n0);
            if (n1 > 0) for (int c = 0; c < 4; ++c) v1 -= chWeights[c] * (s1[c] * s1[c]) / double(n1);
            partScore[p] = v0 + v1;
        }
        // Pick top-4 lowest intra-subset variance partitions
        int topP[4] = {0, 1, 2, 3};
        for (int k = 0; k < 4; ++k) {
            int bi = k;
            for (int p = 0; p < 64; ++p) {
                bool used = false;
                for (int u = 0; u < k; ++u) if (topP[u] == p) used = true;
                if (!used && (bi == k || partScore[p] < partScore[bi])) bi = p;
            }
            topP[k] = bi;
        }

        for (int ti = 0; ti < 4; ++ti) {
            int part = topP[ti];
            uint16_t mask = BC7_PART2[part];
            int anc1 = BC7_ANCHOR2[part];
            int q[4][4]{}, pbit[4]{}, ep[4][4]{};
            int idx[16]{};

            for (int sub = 0; sub < 2; ++sub) {
                // Gather subset pixels
                int cnt = 0, pix[16];
                float mean[4]{};
                for (int i = 0; i < 16; ++i) {
                    if (((mask >> i) & 1) == sub) {
                        pix[cnt++] = i;
                        for (int c = 0; c < 4; ++c) mean[c] += pts[i][c];
                    }
                }
                for (int c = 0; c < 4; ++c) mean[c] /= float(std::max(1, cnt));
                // Weighted PCA line over subset pixels
                float cov[4][4]{};
                for (int k = 0; k < cnt; ++k) {
                    float d[4];
                    for (int c = 0; c < 4; ++c) d[c] = (pts[pix[k]][c] - mean[c]) * std::sqrt(chWeights[c]);
                    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) cov[r][c] += d[r] * d[c];
                }
                int bc = 0;
                for (int c = 1; c < 4; ++c) if (cov[c][c] > cov[bc][bc]) bc = c;
                float axis[4]{}; axis[bc] = 1.0f;
                for (int it = 0; it < 5; ++it) {
                    float nxt[4]{};
                    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) nxt[r] += cov[r][c] * axis[c];
                    float len = std::sqrt(nxt[0]*nxt[0] + nxt[1]*nxt[1] + nxt[2]*nxt[2] + nxt[3]*nxt[3]);
                    if (len < 1e-8f) break;
                    for (int c = 0; c < 4; ++c) axis[c] = nxt[c] / len;
                }
                float tMin = 1e30f, tMax = -1e30f;
                for (int k = 0; k < cnt; ++k) {
                    float t = 0.0f;
                    for (int c = 0; c < 4; ++c) t += (pts[pix[k]][c] - mean[c]) * std::sqrt(chWeights[c]) * axis[c];
                    tMin = std::min(tMin, t); tMax = std::max(tMax, t);
                }
                float f0[4], f1[4];
                for (int c = 0; c < 4; ++c) {
                    float invS = (chWeights[c] > 1e-8f) ? (1.0f / std::sqrt(chWeights[c])) : 0.0f;
                    f0[c] = std::clamp(mean[c] + tMin * axis[c] * invS, 0.0f, 255.0f);
                    f1[c] = std::clamp(mean[c] + tMax * axis[c] * invS, 0.0f, 255.0f);
                }
                // 1 least-squares endpoint refinement step on 2-bit weights
                {
                    double a00 = 0, a01 = 0, a11 = 0, b0[4]{}, b1[4]{};
                    float dir[4], den = 0.0f;
                    for (int c = 0; c < 4; ++c) { dir[c] = f1[c] - f0[c]; den += dir[c] * dir[c] * chWeights[c]; }
                    float invD = (den > 1e-6f) ? (64.0f / den) : 0.0f;
                    for (int k = 0; k < cnt; ++k) {
                        int bk = 0;
                        if (invD > 0.0f) {
                            float num = 0.0f;
                            for (int c = 0; c < 4; ++c) num += (pts[pix[k]][c] - f0[c]) * dir[c] * chWeights[c];
                            float pr = std::clamp(num * invD, 0.0f, 64.0f);
                            float bd = 1e30f;
                            for (int l = 0; l < 4; ++l) if (std::abs(pr - BC7_W2[l]) < bd) { bd = std::abs(pr - BC7_W2[l]); bk = l; }
                        }
                        double w1 = BC7_W2[bk] / 64.0, w0 = 1.0 - w1;
                        a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
                        for (int c = 0; c < 4; ++c) { b0[c] += w0 * pts[pix[k]][c]; b1[c] += w1 * pts[pix[k]][c]; }
                    }
                    double det = a00 * a11 - a01 * a01;
                    if (det > 1e-6) {
                        for (int c = 0; c < 4; ++c) {
                            f0[c] = std::clamp(float((a11 * b0[c] - a01 * b1[c]) / det), 0.0f, 255.0f);
                            f1[c] = std::clamp(float((a00 * b1[c] - a01 * b0[c]) / det), 0.0f, 255.0f);
                        }
                    }
                }
                // Quantize to 5+p bits (6-bit value -> 8-bit)
                auto quant5p = [&](const float f[4], int qOut[4], int& pOut, int eOut[4]) {
                    double bestE = 1e30;
                    for (int pb = 0; pb < 2; ++pb) {
                        double e = 0.0;
                        int qt[4], et[4];
                        for (int c = 0; c < 4; ++c) {
                            int v6 = std::clamp(int(std::lround(f[c] * (63.0f / 255.0f))), 0, 63);
                            int q5 = std::clamp((v6 - pb + 1) >> 1, 0, 31);
                            int r6 = (q5 << 1) | pb;
                            int r8 = (r6 << 2) | (r6 >> 4);
                            qt[c] = q5; et[c] = r8;
                            double d = double(r8) - f[c];
                            e += chWeights[c] * d * d;
                        }
                        if (e < bestE) {
                            bestE = e; pOut = pb;
                            for (int c = 0; c < 4; ++c) { qOut[c] = qt[c]; eOut[c] = et[c]; }
                        }
                    }
                };
                int q0t[4], q1t[4], e0t[4], e1t[4];
                quant5p(f0, q0t, pbit[sub * 2],     e0t);
                quant5p(f1, q1t, pbit[sub * 2 + 1], e1t);
                for (int c = 0; c < 4; ++c) {
                    q[c][sub * 2] = q0t[c]; q[c][sub * 2 + 1] = q1t[c];
                    ep[c][sub * 2] = e0t[c]; ep[c][sub * 2 + 1] = e1t[c];
                }
                for (int k = 0; k < cnt; ++k) {
                    int i = pix[k], bk = 0; double be = 1e30;
                    for (int l = 0; l < 4; ++l) {
                        double e = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            double d = double(pts[i][c]) - double(bc7_interp(e0t[c], e1t[c], BC7_W2[l]));
                            e += chWeights[c] * d * d;
                        }
                        if (e < be) { be = e; bk = l; }
                    }
                    idx[i] = bk;
                }
                int anc = (sub == 0) ? 0 : anc1;
                if (idx[anc] >= 2) {
                    for (int c = 0; c < 4; ++c) std::swap(q[c][sub * 2], q[c][sub * 2 + 1]);
                    std::swap(pbit[sub * 2], pbit[sub * 2 + 1]);
                    for (int k = 0; k < cnt; ++k) idx[pix[k]] = 3 - idx[pix[k]];
                }
            }
            BitWriter128 bw;
            bw.put(1u << 7, 8);
            bw.put(part, 6);
            for (int c = 0; c < 4; ++c)
                for (int e = 0; e < 4; ++e) bw.put(q[c][e], 5);
            for (int e = 0; e < 4; ++e) bw.put(pbit[e], 1);
            for (int i = 0; i < 16; ++i) bw.put(idx[i], (i == 0 || i == anc1) ? 1 : 2);
            uint8_t cand[16]; bw.store(cand);
            eval_candidate(cand);
        }
    }

    std::memcpy(out, bestBlk, 16);
}

inline std::vector<uint8_t> encode_bc7_plane(const float* c0, const float* c1, const float* c2, const float* c3,
                                             int w, int h, const float chWeights[4]) {
    const int bx = (w + 3) / 4;
    const int by = (h + 3) / 4;
    std::vector<uint8_t> out(size_t(bx) * by * 16);

    int nThreads = std::max(1, std::min<int>(int(std::thread::hardware_concurrency()), by));
    if (bx * by < 256) nThreads = 1;

    auto worker = [&](int ty0, int ty1) {
        for (int ty = ty0; ty < ty1; ++ty) {
            for (int tx = 0; tx < bx; ++tx) {
                float blk[16][4];
                for (int ly = 0; ly < 4; ++ly) {
                    int py = std::min(h - 1, ty * 4 + ly);
                    for (int lx = 0; lx < 4; ++lx) {
                        int px = std::min(w - 1, tx * 4 + lx);
                        size_t idx = size_t(py) * w + px;
                        blk[ly * 4 + lx][0] = c0[idx];
                        blk[ly * 4 + lx][1] = c1[idx];
                        blk[ly * 4 + lx][2] = c2[idx];
                        blk[ly * 4 + lx][3] = c3[idx];
                    }
                }
                encode_bc7_block(blk, chWeights, out.data() + (size_t(ty) * bx + tx) * 16);
            }
        }
    };

    if (nThreads == 1) {
        worker(0, by);
    } else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nThreads; ++t) {
            int y0 = (by * t) / nThreads;
            int y1 = (by * (t + 1)) / nThreads;
            ths.emplace_back(worker, y0, y1);
        }
        for (auto& th : ths) th.join();
    }
    return out;
}

inline void decode_bc7_plane(const uint8_t* blocks, int w, int h,
                             float* o0, float* o1, float* o2, float* o3) {
    const int bx = (w + 3) / 4;
    const int by = (h + 3) / 4;
    for (int ty = 0; ty < by; ++ty) {
        for (int tx = 0; tx < bx; ++tx) {
            uint8_t dec[64];
            decode_bc7_block(blocks + (size_t(ty) * bx + tx) * 16, dec);
            for (int ly = 0; ly < 4; ++ly) {
                int py = ty * 4 + ly;
                if (py >= h) continue;
                for (int lx = 0; lx < 4; ++lx) {
                    int px = tx * 4 + lx;
                    if (px >= w) continue;
                    size_t idx = size_t(py) * w + px;
                    const uint8_t* p = dec + (ly * 4 + lx) * 4;
                    o0[idx] = p[0] / 255.0f;
                    o1[idx] = p[1] / 255.0f;
                    o2[idx] = p[2] / 255.0f;
                    o3[idx] = p[3] / 255.0f;
                }
            }
        }
    }
}

} // namespace jtc
