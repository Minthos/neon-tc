#pragma once

#include "jtc_cpu.hpp"
#include "pbr_gen.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace jtc {

// ---------------------------------------------------------------------------
// 8-Channel JTC (Joint Transform Compression) Scene Bundle for GPU LRU Cache
//
// Channel layout per texel (8 PBR channels):
//   0: Albedo R (sRGB [0,1])
//   1: Albedo G (sRGB [0,1])
//   2: Albedo B (sRGB [0,1])
//   3: Normal X ([-1,1])
//   4: Normal Y ([-1,1])
//   5: Roughness ([0,1])
//   6: Metalness ([0,1])
//   7: Alpha / AO ([0,1])
//
// All 8 KLT channels are preserved (zero PCA truncation!), letting variable-rate
// Rice/Exp-Golomb coding automatically spend 0 bits on low-energy latent dims.
// ---------------------------------------------------------------------------

constexpr int LRU_TILE_CORE = 32;
constexpr int LRU_TILE_BORDER = 4;
constexpr int LRU_TILE_PHYS = LRU_TILE_CORE + 2 * LRU_TILE_BORDER; // 40x40
constexpr int LRU_GRID_X = 128;                                    // 128x64 = 8192 physical slots
constexpr int LRU_GRID_Y = 64;
constexpr int LRU_NUM_SLOTS = LRU_GRID_X * LRU_GRID_Y;             // 8192 slots
constexpr int LRU_ATLAS_W = LRU_GRID_X * LRU_TILE_PHYS;            // 5120
constexpr int LRU_ATLAS_H = LRU_GRID_Y * LRU_TILE_PHYS;            // 2560 (104.9 MB for 2x RGBA8)
constexpr uint32_t INVALID_SLOT = 0xFFFFFFFFu;

// GPU std430 material metadata (matches GLSL struct MatMeta exactly)
struct alignas(16) JTC8MatMetaGPU {
    float meanLo[4];      // mean[0..3]
    float meanHi[4];      // mean[4..7]
    float invWeightLo[4]; // 1/w[0..3]
    float invWeightHi[4]; // 1/w[4..7]
    // Inverse KLT 8x8: pbr[c] = mean[c] + (dot(invLo[c], lat0) + dot(invHi[c], lat1)) * invWeight[c]
    float invLo[8][4];
    float invHi[8][4];
    float latMinLo[4];    // 8-bit UNORM range min for latent channels 0..3
    float latMaxLo[4];    // 8-bit UNORM range max for latent channels 0..3
    float latMinHi[4];    // 8-bit UNORM range min for latent channels 4..7
    float latMaxHi[4];    // 8-bit UNORM range max for latent channels 4..7

    uint32_t width;
    uint32_t height;
    uint32_t baseW;
    uint32_t baseH;

    uint32_t dirOffset[4];      // block directory base offset for mip 0, 1, 2 (pad 3)
    uint32_t payloadOffset[4];  // payload word base offset for mip 0, 1, 2 (pad 3)
    uint32_t vtileOffset[4];    // virtual tile page-table base offset for mip 0, 1, 2 (pad 3)
    uint32_t tilesX[4];         // virtual tiles X for mip 0, 1, 2
    uint32_t tilesY[4];         // virtual tiles Y for mip 0, 1, 2
    float qMip[4];              // q_base for mip 0, 1, 2, q_slope in [3]
    uint32_t isAlphaMasked;
    uint32_t baseTexIdx;        // index in bindless base mip texture array
    uint32_t pad0;
    uint32_t pad1;
};

struct JTC8MaterialEncoded {
    int width = 0, height = 0;
    int base_w = 0, base_h = 0;
    bool is_alpha_masked = false;
    KLTTransform klt;
    std::array<float, 8> lat_min{};
    std::array<float, 8> lat_max{};
    // Base mip (mip 3) quantized to 2 x RGBA8_UNORM (using lat_min..lat_max!)
    std::vector<uint8_t> base_rgba0; // [base_w * base_h * 4] -> latents 0..3
    std::vector<uint8_t> base_rgba1; // [base_w * base_h * 4] -> latents 4..7
    // Mips 0, 1, 2 variable-rate 8-ch bitstreams
    std::array<JTCMipEncoded, 3> mips;
    std::array<float, 3> q_mip{};
    float q_slope = 0.14f;
    // Exact bit accounting
    uint64_t payload_bits = 0;
    uint64_t dir_bits = 0;
    uint64_t base_bits = 0;
};

// Encode a single 8-channel mip level (variable-rate 8-ch block bitstream)
inline void encode_mip_level_8ch(const LatentImage& target,
                                 const LatentImage* predictor,
                                 float q_base, float q_slope,
                                 const std::array<float, 8>& lat_min,
                                 const std::array<float, 8>& lat_max,
                                 JTCMipEncoded& out_enc,
                                 LatentImage& out_recon) {
    int w = target.width;
    int h = target.height;
    int bx_cnt = std::max(1, w / 8);
    int by_cnt = std::max(1, h / 8);
    out_enc.width = w;
    out_enc.height = h;
    out_enc.blocks_x = bx_cnt;
    out_enc.blocks_y = by_cnt;
    out_enc.block_dir.assign(size_t(bx_cnt) * by_cnt, 0u);
    out_enc.payload.clear();
    out_recon.resize(w, h, 8);

    for (int by = 0; by < by_cnt; ++by) {
        for (int bx = 0; bx < bx_cnt; ++bx) {
            int16_t qcoeffs[8][64]{};
            uint32_t active_mask = 0;

            for (int c = 0; c < 8; ++c) {
                float blk[64], dct[64];
                for (int ty = 0; ty < 8; ++ty) {
                    int py = std::min(by * 8 + ty, h - 1);
                    for (int tx = 0; tx < 8; ++tx) {
                        int px = std::min(bx * 8 + tx, w - 1);
                        size_t pi = size_t(py) * w + px;
                        float val = target.ch[c][pi];
                        if (predictor) val -= predictor->ch[c][pi];
                        blk[ty * 8 + tx] = val;
                    }
                }
                dct8x8_forward(blk, dct);

                int nnz = 0;
                for (int zi = 0; zi < 64; ++zi) {
                    int idx = ZIGZAG[zi];
                    int u = idx & 7, v = idx >> 3;
                    float qs = quant_step_uv(u, v, q_base, q_slope);
                    int qv = std::clamp(int(std::lround(dct[idx] / qs)), -1023, 1023);
                    qcoeffs[c][zi] = int16_t(qv);
                    if (qv != 0) ++nnz;
                }
                if (nnz > 0) active_mask |= (1u << c);

                // Closed-loop reconstruction (including 8-bit LRU cache quantization so child mips compensate for it!)
                float deq[64]{}, idct[64];
                for (int zi = 0; zi < 64; ++zi) {
                    int idx = ZIGZAG[zi];
                    int u = idx & 7, v = idx >> 3;
                    deq[idx] = float(qcoeffs[c][zi]) * quant_step_uv(u, v, q_base, q_slope);
                }
                dct8x8_inverse(deq, idct);
                float span = lat_max[c] - lat_min[c];
                float inv_span = 1.0f / span;
                for (int ty = 0; ty < 8; ++ty) {
                    int py = by * 8 + ty;
                    if (py >= h) continue;
                    for (int tx = 0; tx < 8; ++tx) {
                        int px = bx * 8 + tx;
                        if (px >= w) continue;
                        size_t pi = size_t(py) * w + px;
                        float pred = predictor ? predictor->ch[c][pi] : 0.0f;
                        float rec = pred + idct[ty * 8 + tx];
                        // Match exact 8-bit LRU UNORM storage quantization!
                        float u01 = clampf((rec - lat_min[c]) * inv_span, 0.0f, 1.0f);
                        float q8 = std::round(u01 * 255.0f) / 255.0f;
                        out_recon.ch[c][pi] = lat_min[c] + q8 * span;
                    }
                }
            }

            if (active_mask != 0) {
                BitWriter bw;
                bw.write_bits(active_mask, 8u);
                for (int c = 0; c < 8; ++c) {
                    if (((active_mask >> c) & 1u) == 0u) continue;
                    int16_t mags[64];
                    uint8_t pos[64];
                    uint8_t signs[64];
                    int nnz = 0;
                    for (int zi = 0; zi < 64; ++zi) {
                        int16_t v = qcoeffs[c][zi];
                        if (v != 0) {
                            pos[nnz] = uint8_t(zi);
                            signs[nnz] = (v < 0) ? 1u : 0u;
                            mags[nnz] = int16_t(std::abs(v) - 1);
                            ++nnz;
                        }
                    }
                    uint32_t best_k = 0;
                    uint32_t best_bits = estimate_rice_bits(mags, nnz, 0);
                    for (uint32_t k = 1; k <= 3; ++k) {
                        uint32_t b = estimate_rice_bits(mags, nnz, k);
                        if (b < best_bits) { best_bits = b; best_k = k; }
                    }
                    bw.write_bits(uint32_t(nnz - 1), 6u);
                    bw.write_bits(best_k, 2u);
                    int prev = -1;
                    for (int i = 0; i < nnz; ++i) {
                        uint32_t run = uint32_t(int(pos[i]) - prev - 1);
                        bw.write_eg0(run);
                        bw.write_rice_capped(uint32_t(mags[i]), best_k);
                        bw.write_bits(signs[i], 1u);
                        prev = pos[i];
                    }
                }
                uint32_t nw = bw.num_words();
                if (nw > MAX_BLOCK_WORDS) nw = MAX_BLOCK_WORDS;
                uint32_t off = uint32_t(out_enc.payload.size());
                out_enc.block_dir[size_t(by) * bx_cnt + bx] = (off << 8u) | nw;
                for (uint32_t wi = 0; wi < nw; ++wi) out_enc.payload.push_back(bw.words[wi]);
            }
        }
    }
}

inline JTC8MaterialEncoded encode_material_jtc8(const PBRTexture& src,
                                                bool is_alpha_masked,
                                                float q_base = 0.045f,
                                                float q_slope = 0.14f) {
    JTC8MaterialEncoded out;
    out.width = src.width;
    out.height = src.height;
    out.is_alpha_masked = is_alpha_masked;
    out.q_slope = q_slope;
    out.q_mip = {q_base, q_base * 0.85f, q_base * 0.72f};

    // Perceptual weights (boost alpha slightly if masked, otherwise ch 7 has 0 variance and costs 0 bits)
    auto weights = DEFAULT_CH_WEIGHTS;
    weights[7] = is_alpha_masked ? 1.0f : 0.65f;
    out.klt = fit_klt(src, 8, true, weights);

    // Build ground-truth latent pyramid mip 0..3
    std::array<LatentImage, 4> gt;
    gt[0] = project_to_latent(src, out.klt);
    for (int L = 1; L <= 3; ++L) gt[L] = downsample_latent(gt[L - 1]);

    // Compute per-latent-channel global [min, max] across mip 0 (with tiny 2% headroom for DCT overshoot)
    for (int c = 0; c < 8; ++c) {
        float mn = 1e9f, mx = -1e9f;
        for (float v : gt[0].ch[c]) { mn = std::min(mn, v); mx = std::max(mx, v); }
        float pad = std::max(0.02f * (mx - mn), 1e-4f);
        out.lat_min[c] = mn - pad;
        out.lat_max[c] = mx + pad;
    }

    // Quantize base mip (mip 3) into 2 x RGBA8_UNORM
    const LatentImage& bm = gt[3];
    out.base_w = bm.width;
    out.base_h = bm.height;
    size_t bn = size_t(bm.width) * bm.height;
    out.base_rgba0.resize(bn * 4);
    out.base_rgba1.resize(bn * 4);

    LatentImage recon_cur;
    recon_cur.resize(bm.width, bm.height, 8);
    for (int c = 0; c < 8; ++c) {
        float mn = out.lat_min[c], span = out.lat_max[c] - mn;
        float inv_span = 1.0f / span;
        for (size_t i = 0; i < bn; ++i) {
            uint8_t q = uint8_t(std::clamp(int(std::lround((bm.ch[c][i] - mn) * inv_span * 255.0f)), 0, 255));
            if (c < 4) out.base_rgba0[i * 4 + c] = q;
            else       out.base_rgba1[i * 4 + (c - 4)] = q;
            recon_cur.ch[c][i] = mn + (float(q) / 255.0f) * span;
        }
    }

    // Closed-loop Laplacian encode mip 2 -> mip 1 -> mip 0
    for (int L = 2; L >= 0; --L) {
        LatentImage pred = upsample_latent_bilinear(recon_cur, gt[L].width, gt[L].height);
        LatentImage recon_next;
        encode_mip_level_8ch(gt[L], &pred, out.q_mip[L], q_slope,
                             out.lat_min, out.lat_max, out.mips[L], recon_next);
        recon_cur = std::move(recon_next);
    }

    out.payload_bits = 0;
    out.dir_bits = 0;
    for (int L = 0; L < 3; ++L) {
        out.payload_bits += uint64_t(out.mips[L].payload.size()) * 32ull;
        out.dir_bits += uint64_t(out.mips[L].block_dir.size()) * 32ull;
    }
    // Base mip 3..tail (2x RGBA8 = 64 bits/base-px, x 4/3 for mip chain down to 1x1)
    out.base_bits = uint64_t(std::llround(double(bn * 64ull) * (4.0 / 3.0)));
    return out;
}

// Pack all encoded scene materials into flat GPU buffers + virtual tile page-table layout
struct JTC8SceneBundle {
    std::vector<JTC8MatMetaGPU> metas;
    std::vector<uint32_t> global_dir;
    std::vector<uint32_t> global_payload;
    uint32_t total_vtiles = 0;
    uint64_t total_payload_bytes = 0;
    uint64_t total_dir_bytes = 0;
    uint64_t total_base_bytes = 0;
    uint64_t total_meta_bytes = 0;
    uint64_t total_alpha_mask_bytes = 0;
    uint64_t total_mip0_pixels = 0;

    // Reverse lookup: vtile_id -> packed (mat_id | (mip << 16) | (tx << 18) | (ty << 25))
    // Actually store as uvec4 or 2 uints per vtile so GPU decode shader knows (mat, mip, tx, ty) in O(1)!
    struct VTileInfoGPU {
        uint32_t matId;
        uint32_t mip;
        uint32_t tx;
        uint32_t ty;
    };
    std::vector<VTileInfoGPU> vtile_info;

    double avg_bpp_compressed_only() const {
        uint64_t tot_bytes = total_payload_bytes + total_dir_bytes + total_base_bytes + total_meta_bytes + total_alpha_mask_bytes;
        return double(tot_bytes * 8ull) / double(std::max<uint64_t>(1, total_mip0_pixels));
    }
};

inline JTC8SceneBundle build_jtc8_scene_bundle(const std::vector<JTC8MaterialEncoded>& mats,
                                               uint64_t alpha_mask_bytes) {
    JTC8SceneBundle b;
    b.metas.resize(mats.size());
    b.total_alpha_mask_bytes = alpha_mask_bytes;

    for (size_t mi = 0; mi < mats.size(); ++mi) {
        const auto& m = mats[mi];
        auto& g = b.metas[mi];
        std::memset(&g, 0, sizeof(g));
        for (int i = 0; i < 4; ++i) {
            g.meanLo[i] = m.klt.mean[i];
            g.meanHi[i] = m.klt.mean[i + 4];
            g.invWeightLo[i] = 1.0f / m.klt.weights[i];
            g.invWeightHi[i] = 1.0f / m.klt.weights[i + 4];
            g.latMinLo[i] = m.lat_min[i];
            g.latMaxLo[i] = m.lat_max[i];
            g.latMinHi[i] = m.lat_min[i + 4];
            g.latMaxHi[i] = m.lat_max[i + 4];
        }
        for (int c = 0; c < 8; ++c) {
            for (int k = 0; k < 4; ++k) {
                g.invLo[c][k] = m.klt.inv[c][k];
                g.invHi[c][k] = m.klt.inv[c][k + 4];
            }
        }
        g.width = uint32_t(m.width);
        g.height = uint32_t(m.height);
        g.baseW = uint32_t(m.base_w);
        g.baseH = uint32_t(m.base_h);
        g.isAlphaMasked = m.is_alpha_masked ? 1u : 0u;
        g.baseTexIdx = uint32_t(mi);
        g.qMip[0] = m.q_mip[0];
        g.qMip[1] = m.q_mip[1];
        g.qMip[2] = m.q_mip[2];
        g.qMip[3] = m.q_slope;

        for (int L = 0; L < 3; ++L) {
            g.dirOffset[L] = uint32_t(b.global_dir.size());
            b.global_dir.insert(b.global_dir.end(), m.mips[L].block_dir.begin(), m.mips[L].block_dir.end());

            g.payloadOffset[L] = uint32_t(b.global_payload.size());
            b.global_payload.insert(b.global_payload.end(), m.mips[L].payload.begin(), m.mips[L].payload.end());

            uint32_t mw = std::max(1u, g.width >> L);
            uint32_t mh = std::max(1u, g.height >> L);
            uint32_t tx_cnt = std::max(1u, (mw + LRU_TILE_CORE - 1u) / LRU_TILE_CORE);
            uint32_t ty_cnt = std::max(1u, (mh + LRU_TILE_CORE - 1u) / LRU_TILE_CORE);
            g.tilesX[L] = tx_cnt;
            g.tilesY[L] = ty_cnt;
            g.vtileOffset[L] = b.total_vtiles;

            for (uint32_t ty = 0; ty < ty_cnt; ++ty) {
                for (uint32_t tx = 0; tx < tx_cnt; ++tx) {
                    b.vtile_info.push_back({uint32_t(mi), uint32_t(L), tx, ty});
                    b.total_vtiles++;
                }
            }
        }

        b.total_payload_bytes += m.payload_bits / 8ull;
        b.total_dir_bytes += m.dir_bits / 8ull;
        b.total_base_bytes += m.base_bits / 8ull;
        b.total_mip0_pixels += uint64_t(m.width) * uint64_t(m.height);
    }

    if (b.global_payload.empty()) b.global_payload.push_back(0u);
    b.total_meta_bytes = b.metas.size() * sizeof(JTC8MatMetaGPU) + b.total_vtiles * 4ull;
    return b;
}

} // namespace jtc
