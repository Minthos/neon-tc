#pragma once

#include "pbr_gen.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace jtc {

// Real fast GPU-class BC1 (4 bpp RGB) and BC4/BC5 (4 bpp per channel, 8 bpp RG) codecs
// Used for honest measured hardware baseline comparison AND actual Vulkan BC1/BC5 TMU sampling!

struct BC1Block {
    uint16_t c0;
    uint16_t c1;
    uint32_t indices;
};

struct BC4Block {
    uint8_t e0;
    uint8_t e1;
    uint8_t idx[6]; // 16 x 3-bit indices = 48 bits
};

inline uint16_t pack_rgb565(float r, float g, float b) {
    int ri = std::clamp(int(std::round(clampf(r, 0.0f, 1.0f) * 31.0f)), 0, 31);
    int gi = std::clamp(int(std::round(clampf(g, 0.0f, 1.0f) * 63.0f)), 0, 63);
    int bi = std::clamp(int(std::round(clampf(b, 0.0f, 1.0f) * 31.0f)), 0, 31);
    return uint16_t((ri << 11) | (gi << 5) | bi);
}

inline Vec3 unpack_rgb565(uint16_t c) {
    float r = float((c >> 11) & 31) / 31.0f;
    float g = float((c >> 5) & 63) / 63.0f;
    float b = float(c & 31) / 31.0f;
    return {r, g, b};
}

// Fast PCA-line + bounding-box inset BC1 encoder (good quality real-time GPU style)
inline BC1Block encode_bc1_block(const Vec3 px[16]) {
    Vec3 mean{0, 0, 0};
    Vec3 lo{1, 1, 1}, hi{0, 0, 0};
    for (int i = 0; i < 16; ++i) {
        mean = mean + px[i];
        lo.x = std::min(lo.x, px[i].x); hi.x = std::max(hi.x, px[i].x);
        lo.y = std::min(lo.y, px[i].y); hi.y = std::max(hi.y, px[i].y);
        lo.z = std::min(lo.z, px[i].z); hi.z = std::max(hi.z, px[i].z);
    }
    mean = mean * (1.0f / 16.0f);

    // Power iteration for principal color axis
    float cov[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 16; ++i) {
        Vec3 d = px[i] - mean;
        cov[0] += d.x * d.x; cov[1] += d.x * d.y; cov[2] += d.x * d.z;
        cov[3] += d.y * d.y; cov[4] += d.y * d.z; cov[5] += d.z * d.z;
    }
    Vec3 axis = hi - lo;
    if (dot3(axis, axis) < 1e-8f) axis = {1.0f, 1.0f, 1.0f};
    axis = norm3(axis);
    for (int it = 0; it < 4; ++it) {
        Vec3 next{
            cov[0] * axis.x + cov[1] * axis.y + cov[2] * axis.z,
            cov[1] * axis.x + cov[3] * axis.y + cov[4] * axis.z,
            cov[2] * axis.x + cov[4] * axis.y + cov[5] * axis.z
        };
        if (dot3(next, next) > 1e-10f) axis = norm3(next);
    }

    float min_t = 1e9f, max_t = -1e9f;
    for (int i = 0; i < 16; ++i) {
        float t = dot3(px[i] - mean, axis);
        min_t = std::min(min_t, t);
        max_t = std::max(max_t, t);
    }
    Vec3 e0 = mean + axis * max_t;
    Vec3 e1 = mean + axis * min_t;
    e0 = {clampf(e0.x, 0.0f, 1.0f), clampf(e0.y, 0.0f, 1.0f), clampf(e0.z, 0.0f, 1.0f)};
    e1 = {clampf(e1.x, 0.0f, 1.0f), clampf(e1.y, 0.0f, 1.0f), clampf(e1.z, 0.0f, 1.0f)};

    uint16_t c0 = pack_rgb565(e0.x, e0.y, e0.z);
    uint16_t c1 = pack_rgb565(e1.x, e1.y, e1.z);
    if (c0 < c1) std::swap(c0, c1);
    if (c0 == c1) {
        return {c0, c1, 0u};
    }

    Vec3 pal[4];
    pal[0] = unpack_rgb565(c0);
    pal[1] = unpack_rgb565(c1);
    pal[2] = pal[0] * (2.0f / 3.0f) + pal[1] * (1.0f / 3.0f);
    pal[3] = pal[0] * (1.0f / 3.0f) + pal[1] * (2.0f / 3.0f);

    uint32_t bits = 0;
    for (int i = 0; i < 16; ++i) {
        int best = 0;
        float best_d = 1e9f;
        for (int k = 0; k < 4; ++k) {
            Vec3 d = px[i] - pal[k];
            float dd = dot3(d, d);
            if (dd < best_d) { best_d = dd; best = k; }
        }
        bits |= (uint32_t(best) << (2 * i));
    }
    return {c0, c1, bits};
}

inline void decode_bc1_block(const BC1Block& blk, Vec3 out[16]) {
    Vec3 pal[4];
    pal[0] = unpack_rgb565(blk.c0);
    pal[1] = unpack_rgb565(blk.c1);
    if (blk.c0 > blk.c1) {
        pal[2] = pal[0] * (2.0f / 3.0f) + pal[1] * (1.0f / 3.0f);
        pal[3] = pal[0] * (1.0f / 3.0f) + pal[1] * (2.0f / 3.0f);
    } else {
        pal[2] = (pal[0] + pal[1]) * 0.5f;
        pal[3] = {0.0f, 0.0f, 0.0f};
    }
    for (int i = 0; i < 16; ++i) {
        out[i] = pal[(blk.indices >> (2 * i)) & 3u];
    }
}

// BC4 (UNORM [0,1]) 8-level interpolation mode
inline BC4Block encode_bc4_block(const float v[16]) {
    float lo = 1.0f, hi = 0.0f;
    for (int i = 0; i < 16; ++i) {
        lo = std::min(lo, clampf(v[i], 0.0f, 1.0f));
        hi = std::max(hi, clampf(v[i], 0.0f, 1.0f));
    }
    uint8_t e0 = uint8_t(std::clamp(int(std::round(hi * 255.0f)), 0, 255));
    uint8_t e1 = uint8_t(std::clamp(int(std::round(lo * 255.0f)), 0, 255));
    if (e0 <= e1) {
        if (e0 < 255) e0 = e1 + 1;
        else if (e1 > 0) e1 = e0 - 1;
    }

    float pal[8];
    pal[0] = float(e0) / 255.0f;
    pal[1] = float(e1) / 255.0f;
    for (int k = 1; k <= 6; ++k) {
        pal[k + 1] = ((7 - k) * pal[0] + k * pal[1]) / 7.0f;
    }

    uint64_t packed = 0;
    for (int i = 0; i < 16; ++i) {
        float val = clampf(v[i], 0.0f, 1.0f);
        int best = 0;
        float best_d = 1e9f;
        for (int k = 0; k < 8; ++k) {
            float d = std::abs(val - pal[k]);
            if (d < best_d) { best_d = d; best = k; }
        }
        packed |= (uint64_t(best) << (3 * i));
    }
    BC4Block b{};
    b.e0 = e0;
    b.e1 = e1;
    for (int i = 0; i < 6; ++i) b.idx[i] = uint8_t((packed >> (8 * i)) & 0xFFu);
    return b;
}

inline void decode_bc4_block(const BC4Block& b, float out[16]) {
    float pal[8];
    pal[0] = float(b.e0) / 255.0f;
    pal[1] = float(b.e1) / 255.0f;
    if (b.e0 > b.e1) {
        for (int k = 1; k <= 6; ++k)
            pal[k + 1] = ((7 - k) * pal[0] + k * pal[1]) / 7.0f;
    } else {
        for (int k = 1; k <= 4; ++k)
            pal[k + 1] = ((5 - k) * pal[0] + k * pal[1]) / 5.0f;
        pal[6] = 0.0f;
        pal[7] = 1.0f;
    }
    uint64_t packed = 0;
    for (int i = 0; i < 6; ++i) packed |= (uint64_t(b.idx[i]) << (8 * i));
    for (int i = 0; i < 16; ++i) out[i] = pal[(packed >> (3 * i)) & 7u];
}

// Compress full 8-ch PBR material using standard hardware BC1(albedo) + BC5(normal) + BC1(ORM) = 16 bpp (21.33 bpp w/ mips)
// Also supports high-quality BC4x3(albedo=12bpp equiv to >BC7) or BC4(each ORM) = 24 bpp (32.0 bpp w/ mips, BC7+BC5+BC7 proxy)
struct BCnEncoded {
    std::vector<BC1Block> albedo_bc1;
    std::vector<BC4Block> normal_bc5; // 2 BC4 blocks per 4x4 block (Nx, Ny)
    std::vector<BC1Block> orm_bc1;
    PBRTexture decoded_bc1_bc5_bc1;   // 16 bpp raw -> 21.33 bpp with mips
    PBRTexture decoded_bc4_all;       // 32 bpp raw (per-ch BC4 = close upper bound for BC7+BC5+BC7 at 24 bpp raw / 32 bpp w/ mips)
};

inline BCnEncoded compress_bcn_baselines(const PBRTexture& src) {
    BCnEncoded res;
    int w = src.width, h = src.height;
    int bw = w / 4, bh = h / 4;
    res.albedo_bc1.resize(size_t(bw) * bh);
    res.normal_bc5.resize(size_t(bw) * bh * 2);
    res.orm_bc1.resize(size_t(bw) * bh);
    res.decoded_bc1_bc5_bc1.resize(w, h);
    res.decoded_bc1_bc5_bc1.name = src.name + "_bc1_bc5_bc1";
    res.decoded_bc4_all.resize(w, h);
    res.decoded_bc4_all.name = src.name + "_bc4_all";

    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            Vec3 alb[16], orm[16];
            float ch_blk[NUM_PBR_CH][16];
            for (int ty = 0; ty < 4; ++ty) {
                for (int tx = 0; tx < 4; ++tx) {
                    int idx16 = ty * 4 + tx;
                    size_t pi = size_t(by * 4 + ty) * w + (bx * 4 + tx);
                    alb[idx16] = {src.ch[0][pi], src.ch[1][pi], src.ch[2][pi]};
                    orm[idx16] = {src.ch[7][pi], src.ch[5][pi], src.ch[6][pi]};
                    for (int c = 0; c < NUM_PBR_CH; ++c) {
                        ch_blk[c][idx16] = (c == 3 || c == 4) ? (src.ch[c][pi] * 0.5f + 0.5f) : src.ch[c][pi];
                    }
                }
            }
            size_t bi = size_t(by) * bw + bx;
            res.albedo_bc1[bi] = encode_bc1_block(alb);
            res.orm_bc1[bi] = encode_bc1_block(orm);
            res.normal_bc5[bi * 2 + 0] = encode_bc4_block(ch_blk[3]);
            res.normal_bc5[bi * 2 + 1] = encode_bc4_block(ch_blk[4]);

            Vec3 dalb[16], dorm[16];
            float dnx[16], dny[16];
            decode_bc1_block(res.albedo_bc1[bi], dalb);
            decode_bc1_block(res.orm_bc1[bi], dorm);
            decode_bc4_block(res.normal_bc5[bi * 2 + 0], dnx);
            decode_bc4_block(res.normal_bc5[bi * 2 + 1], dny);

            float dch[NUM_PBR_CH][16];
            for (int c = 0; c < NUM_PBR_CH; ++c) {
                if (c == 3) { for (int i = 0; i < 16; ++i) dch[3][i] = dnx[i]; }
                else if (c == 4) { for (int i = 0; i < 16; ++i) dch[4][i] = dny[i]; }
                else {
                    BC4Block b4 = encode_bc4_block(ch_blk[c]);
                    decode_bc4_block(b4, dch[c]);
                }
            }

            for (int ty = 0; ty < 4; ++ty) {
                for (int tx = 0; tx < 4; ++tx) {
                    int idx16 = ty * 4 + tx;
                    size_t pi = size_t(by * 4 + ty) * w + (bx * 4 + tx);
                    res.decoded_bc1_bc5_bc1.ch[0][pi] = dalb[idx16].x;
                    res.decoded_bc1_bc5_bc1.ch[1][pi] = dalb[idx16].y;
                    res.decoded_bc1_bc5_bc1.ch[2][pi] = dalb[idx16].z;
                    res.decoded_bc1_bc5_bc1.ch[3][pi] = dnx[idx16] * 2.0f - 1.0f;
                    res.decoded_bc1_bc5_bc1.ch[4][pi] = dny[idx16] * 2.0f - 1.0f;
                    res.decoded_bc1_bc5_bc1.ch[5][pi] = dorm[idx16].y;
                    res.decoded_bc1_bc5_bc1.ch[6][pi] = dorm[idx16].z;
                    res.decoded_bc1_bc5_bc1.ch[7][pi] = dorm[idx16].x;

                    for (int c = 0; c < NUM_PBR_CH; ++c) {
                        res.decoded_bc4_all.ch[c][pi] = (c == 3 || c == 4) ? (dch[c][idx16] * 2.0f - 1.0f) : dch[c][idx16];
                    }
                }
            }
        }
    }
    return res;
}

} // namespace jtc
