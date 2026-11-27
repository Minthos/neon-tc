#pragma once

#include "pbr_gen.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace jtc {

constexpr int BLOCK_SIZE = 8;
constexpr int BLOCK_PIXELS = 64;
constexpr int MAX_BLOCK_WORDS = 255;

// Standard 8x8 zigzag scan order (row-major index y*8 + x)
constexpr uint8_t ZIGZAG[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

// Perceptual channel importance weights for KLT/PCA (strictly linear so latent filtering commutes)
constexpr std::array<float, NUM_PBR_CH> DEFAULT_CH_WEIGHTS = {
    1.00f, // Albedo R (sRGB)
    1.15f, // Albedo G (sRGB, higher luminance sensitivity)
    0.85f, // Albedo B (sRGB)
    0.75f, // Normal X ([-1,1] -> [-0.75,0.75], high specular sensitivity)
    0.75f, // Normal Y ([-1,1] -> [-0.75,0.75])
    0.90f, // Roughness
    0.85f, // Metalness
    0.65f  // AO
};

struct DCTTables {
    float C[8][8];  // Forward 1D DCT-II orthonormal basis: C[k][n]
    float CT[8][8]; // Transpose (inverse): CT[n][k] = C[k][n]
    DCTTables() {
        constexpr double PI = 3.14159265358979323846;
        for (int k = 0; k < 8; ++k) {
            double alpha = (k == 0) ? std::sqrt(1.0 / 8.0) : std::sqrt(2.0 / 8.0);
            for (int n = 0; n < 8; ++n) {
                float val = float(alpha * std::cos(PI * (2.0 * n + 1.0) * k / 16.0));
                C[k][n] = val;
                CT[n][k] = val;
            }
        }
    }
};

inline const DCTTables& dct_tables() {
    static DCTTables tbl;
    return tbl;
}

inline void dct8x8_forward(const float in[64], float out[64]) {
    const auto& T = dct_tables();
    float tmp[64];
    // Row transform: tmp[y][u] = sum_x in[y][x] * C[u][x]
    for (int y = 0; y < 8; ++y) {
        const float* row = in + y * 8;
        float* dst = tmp + y * 8;
        for (int u = 0; u < 8; ++u) {
            float s = 0.0f;
            for (int x = 0; x < 8; ++x) s += row[x] * T.C[u][x];
            dst[u] = s;
        }
    }
    // Column transform: out[v][u] = sum_y C[v][y] * tmp[y][u]
    for (int v = 0; v < 8; ++v) {
        for (int u = 0; u < 8; ++u) {
            float s = 0.0f;
            for (int y = 0; y < 8; ++y) s += T.C[v][y] * tmp[y * 8 + u];
            out[v * 8 + u] = s;
        }
    }
}

inline void dct8x8_inverse(const float in[64], float out[64]) {
    const auto& T = dct_tables();
    float tmp[64];
    // Row inverse: tmp[v][x] = sum_u in[v][u] * C[u][x]
    for (int v = 0; v < 8; ++v) {
        const float* row = in + v * 8;
        float* dst = tmp + v * 8;
        for (int x = 0; x < 8; ++x) {
            float s = 0.0f;
            for (int u = 0; u < 8; ++u) s += row[u] * T.C[u][x];
            dst[x] = s;
        }
    }
    // Column inverse: out[y][x] = sum_v C[v][y] * tmp[v][x]
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float s = 0.0f;
            for (int v = 0; v < 8; ++v) s += T.C[v][y] * tmp[v * 8 + x];
            out[y * 8 + x] = s;
        }
    }
}

// 8x8 symmetric Jacobi eigensolver (descending eigenvalues)
struct KLTTransform {
    int num_latents = 4;
    std::array<float, NUM_PBR_CH> mean{};
    std::array<float, NUM_PBR_CH> weights = DEFAULT_CH_WEIGHTS;
    // Rows of fwd are top-K eigenvectors: latent[k] = sum_c fwd[k][c] * ((x[c] - mean[c]) * weights[c])
    float fwd[NUM_PBR_CH][NUM_PBR_CH]{};
    // Reconstruction: x[c] = mean[c] + (1/weights[c]) * sum_k inv[c][k] * latent[k]
    // where inv[c][k] = fwd[k][c] (orthonormal)
    float inv[NUM_PBR_CH][NUM_PBR_CH]{};
    std::array<float, NUM_PBR_CH> eigenvalues{};
};

inline KLTTransform compute_klt_from_cov(const double mean[NUM_PBR_CH],
                                         const double cov[NUM_PBR_CH][NUM_PBR_CH],
                                         const std::array<float, NUM_PBR_CH>& weights,
                                         int num_latents,
                                         bool identity_mode = false) {
    KLTTransform klt;
    klt.num_latents = num_latents;
    klt.weights = weights;
    for (int c = 0; c < NUM_PBR_CH; ++c) klt.mean[c] = float(mean[c]);

    if (identity_mode) {
        for (int i = 0; i < NUM_PBR_CH; ++i) {
            for (int j = 0; j < NUM_PBR_CH; ++j) {
                klt.fwd[i][j] = (i == j) ? 1.0f : 0.0f;
                klt.inv[i][j] = (i == j) ? 1.0f : 0.0f;
            }
            klt.eigenvalues[i] = float(cov[i][i]);
        }
        return klt;
    }

    double A[NUM_PBR_CH][NUM_PBR_CH];
    double V[NUM_PBR_CH][NUM_PBR_CH];
    for (int i = 0; i < NUM_PBR_CH; ++i) {
        for (int j = 0; j < NUM_PBR_CH; ++j) {
            A[i][j] = cov[i][j];
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }

    // Classic cyclic Jacobi (converges to machine precision in ~10 sweeps for 8x8)
    for (int sweep = 0; sweep < 32; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < NUM_PBR_CH; ++p) {
            for (int q = p + 1; q < NUM_PBR_CH; ++q) {
                double apq = A[p][q];
                max_off = std::max(max_off, std::abs(apq));
                if (std::abs(apq) < 1e-14) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                double app = A[p][p] - t * apq;
                double aqq = A[q][q] + t * apq;
                A[p][p] = app;
                A[q][q] = aqq;
                A[p][q] = A[q][p] = 0.0;

                for (int r = 0; r < NUM_PBR_CH; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p];
                    double arq = A[r][q];
                    A[r][p] = A[p][r] = c * arp - s * arq;
                    A[r][q] = A[q][r] = s * arp + c * arq;
                }
                for (int r = 0; r < NUM_PBR_CH; ++r) {
                    double vrp = V[r][p];
                    double vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off < 1e-13) break;
    }

    // Sort eigenvalues descending
    std::array<int, NUM_PBR_CH> order{0, 1, 2, 3, 4, 5, 6, 7};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return A[a][a] > A[b][b];
    });

    for (int k = 0; k < NUM_PBR_CH; ++k) {
        int col = order[k];
        klt.eigenvalues[k] = float(std::max(0.0, A[col][col]));
        for (int c = 0; c < NUM_PBR_CH; ++c) {
            float v = float(V[c][col]);
            klt.fwd[k][c] = v;
            klt.inv[c][k] = v;
        }
    }
    return klt;
}

inline KLTTransform fit_klt(const PBRTexture& tex, int num_latents, bool use_klt,
                            const std::array<float, NUM_PBR_CH>& weights = DEFAULT_CH_WEIGHTS) {
    size_t n = size_t(tex.width) * size_t(tex.height);
    double mean[NUM_PBR_CH] = {};
    for (int c = 0; c < NUM_PBR_CH; ++c) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += tex.ch[c][i];
        mean[c] = s / double(n);
    }
    double cov[NUM_PBR_CH][NUM_PBR_CH] = {};
    // Stride-2 subsampling for covariance is indistinguishable and 4x faster on CPU
    size_t count = 0;
    for (int y = 0; y < tex.height; y += 2) {
        for (int x = 0; x < tex.width; x += 2) {
            size_t i = size_t(y) * tex.width + x;
            double d[NUM_PBR_CH];
            for (int c = 0; c < NUM_PBR_CH; ++c)
                d[c] = (double(tex.ch[c][i]) - mean[c]) * double(weights[c]);
            for (int a = 0; a < NUM_PBR_CH; ++a)
                for (int b = a; b < NUM_PBR_CH; ++b)
                    cov[a][b] += d[a] * d[b];
            ++count;
        }
    }
    for (int a = 0; a < NUM_PBR_CH; ++a) {
        for (int b = a; b < NUM_PBR_CH; ++b) {
            cov[a][b] /= double(count);
            cov[b][a] = cov[a][b];
        }
    }
    return compute_klt_from_cov(mean, cov, weights, use_klt ? num_latents : NUM_PBR_CH, !use_klt);
}

// LSB-first 32-bit word bit-writer/reader matching GLSL shaders bit-for-bit
struct BitWriter {
    uint32_t words[MAX_BLOCK_WORDS + 4]{};
    uint32_t bit_pos = 0;

    void write_bits(uint32_t val, uint32_t n) {
        if (n == 0) return;
        uint32_t w = bit_pos >> 5;
        uint32_t b = bit_pos & 31u;
        uint32_t masked = val & ((1u << n) - 1u);
        if (w < MAX_BLOCK_WORDS + 2) {
            words[w] |= (masked << b);
            if (b + n > 32u) words[w + 1] |= (masked >> (32u - b));
        }
        bit_pos += n;
    }

    void write_eg0(uint32_t x) {
        uint32_t v = x + 1u;
        uint32_t m = 31u - uint32_t(std::countl_zero(v));
        write_bits(1u << m, m + 1u);
        if (m > 0u) write_bits(v - (1u << m), m);
    }

    void write_rice_capped(uint32_t mag, uint32_t k) {
        uint32_t q = mag >> k;
        uint32_t r = mag & ((1u << k) - 1u);
        if (q < 12u) {
            write_bits((1u << q) - 1u, q + 1u);
        } else {
            write_bits((1u << 12u) - 1u, 13u);
            write_eg0(q - 12u);
        }
        if (k > 0u) write_bits(r, k);
    }

    uint32_t num_words() const {
        return (bit_pos + 31u) >> 5;
    }
};

struct BitReader {
    const uint32_t* words = nullptr;
    uint32_t num_words = 0;
    uint32_t bit_pos = 0;

    uint32_t peek16() const {
        uint32_t w = bit_pos >> 5;
        uint32_t b = bit_pos & 31u;
        uint32_t w0 = (w < num_words) ? words[w] : 0u;
        uint32_t w1 = (w + 1u < num_words) ? words[w + 1u] : 0u;
        uint32_t v = w0 >> b;
        if (b > 16u) v |= (w1 << (32u - b));
        return v & 0xFFFFu;
    }

    uint32_t read_bits(uint32_t n) {
        if (n == 0) return 0u;
        uint32_t w = bit_pos >> 5;
        uint32_t b = bit_pos & 31u;
        uint32_t w0 = (w < num_words) ? words[w] : 0u;
        uint32_t w1 = (w + 1u < num_words) ? words[w + 1u] : 0u;
        uint32_t v = w0 >> b;
        if (b + n > 32u) v |= (w1 << (32u - b));
        bit_pos += n;
        return v & ((1u << n) - 1u);
    }

    uint32_t read_eg0() {
        uint32_t p = peek16();
        uint32_t m = uint32_t(std::countr_zero(p | 0x8000u));
        bit_pos += m + 1u;
        uint32_t rem = (m > 0u) ? read_bits(m) : 0u;
        return ((1u << m) | rem) - 1u;
    }

    uint32_t read_rice_capped(uint32_t k) {
        uint32_t p = peek16();
        uint32_t q = uint32_t(std::countr_one(p & 0x1FFFu));
        bit_pos += q + 1u;
        if (q >= 12u) q = 12u + read_eg0();
        uint32_t r = (k > 0u) ? read_bits(k) : 0u;
        return (q << k) | r;
    }
};

inline float quant_step_uv(int u, int v, float q_base, float q_slope) {
    return q_base * (1.0f + q_slope * float(u + v));
}

inline uint32_t estimate_rice_bits(const int16_t* mags, int nnz, uint32_t k) {
    uint32_t bits = 0;
    for (int i = 0; i < nnz; ++i) {
        uint32_t q = uint32_t(mags[i]) >> k;
        if (q < 12u) bits += q + 1u + k;
        else {
            uint32_t v = (q - 12u) + 1u;
            uint32_t m = 31u - uint32_t(std::countl_zero(v));
            bits += 13u + (2u * m + 1u) + k;
        }
    }
    return bits;
}

struct JTCConfig {
    int num_latents = 4;        // 4, 6, or 8
    bool use_klt = true;        // joint multi-channel KLT vs independent 8 channels
    bool use_laplacian = true;  // closed-loop Laplacian mip residuals vs independent mips
    bool variable_rate = true;  // variable-rate Rice vs fixed-rate top-K coeffs per block
    int fixed_k_per_ch = 6;     // only used when variable_rate == false
    float q_base = 0.06f;       // base quantization step in weighted latent space
    float q_slope = 0.14f;      // high-frequency quantization ramp
    int base_mip = 3;           // mip level stored as hardware RGBA8 base texture (1/8 res)
};

struct JTCMipEncoded {
    int width = 0;
    int height = 0;
    int blocks_x = 0;
    int blocks_y = 0;
    std::vector<uint32_t> block_dir;  // (word_offset << 8) | word_count
    std::vector<uint32_t> payload;
    // For fixed-rate ablation accounting:
    uint64_t fixed_rate_bits = 0;
};

struct JTCEncoded {
    int width = 0;
    int height = 0;
    JTCConfig cfg;
    KLTTransform klt;
    // Base mip (mip `base_mip`, e.g. 128x128 for 1024x1024) quantized to 8-bit per latent ch
    int base_w = 0, base_h = 0;
    std::array<float, NUM_PBR_CH> base_min{};
    std::array<float, NUM_PBR_CH> base_max{};
    std::vector<uint8_t> base_mip_u8; // [K * base_w * base_h]
    std::vector<JTCMipEncoded> mips;  // mips[0..base_mip-1] (or 0..base_mip if !use_laplacian)

    // Accounting in bits per mip-0 pixel (including ALL 8 PBR channels + full mip chain!)
    double payload_bpp() const {
        uint64_t bits = 0;
        if (cfg.variable_rate) {
            for (const auto& m : mips) bits += uint64_t(m.payload.size()) * 32ull;
        } else {
            for (const auto& m : mips) bits += m.fixed_rate_bits;
        }
        return double(bits) / double(uint64_t(width) * uint64_t(height));
    }

    double directory_bpp() const {
        if (!cfg.variable_rate) return 0.0;
        uint64_t bits = 0;
        for (const auto& m : mips) bits += uint64_t(m.block_dir.size()) * 32ull;
        return double(bits) / double(uint64_t(width) * uint64_t(height));
    }

    double base_mip_bpp() const {
        // Include mip >= base_mip (base_mip * 1.3333 for full tail down to 1x1)
        uint64_t base_bits = uint64_t(base_mip_u8.size()) * 8ull;
        return (double(base_bits) * (4.0 / 3.0)) / double(uint64_t(width) * uint64_t(height));
    }

    double header_bpp() const {
        // KLT matrix (8*K*2B fp16) + mean/weights/minmax (~256B)
        return double(512ull * 8ull) / double(uint64_t(width) * uint64_t(height));
    }

    double total_bpp() const {
        return payload_bpp() + directory_bpp() + base_mip_bpp() + header_bpp();
    }
};

struct LatentImage {
    int width = 0;
    int height = 0;
    int K = 0;
    std::array<std::vector<float>, NUM_PBR_CH> ch;
    void resize(int w, int h, int k) {
        width = w; height = h; K = k;
        for (int c = 0; c < k; ++c) ch[c].assign(size_t(w) * h, 0.0f);
    }
};

inline LatentImage project_to_latent(const PBRTexture& tex, const KLTTransform& klt) {
    LatentImage out;
    out.resize(tex.width, tex.height, klt.num_latents);
    size_t n = size_t(tex.width) * tex.height;
    for (size_t i = 0; i < n; ++i) {
        float wv[NUM_PBR_CH];
        for (int c = 0; c < NUM_PBR_CH; ++c)
            wv[c] = (tex.ch[c][i] - klt.mean[c]) * klt.weights[c];
        for (int k = 0; k < klt.num_latents; ++k) {
            float s = 0.0f;
            for (int c = 0; c < NUM_PBR_CH; ++c) s += klt.fwd[k][c] * wv[c];
            out.ch[k][i] = s;
        }
    }
    return out;
}

inline PBRTexture expand_from_latent(const LatentImage& lat, const KLTTransform& klt, const std::string& name) {
    PBRTexture out;
    out.name = name;
    out.resize(lat.width, lat.height);
    size_t n = size_t(lat.width) * lat.height;
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < NUM_PBR_CH; ++c) {
            float s = 0.0f;
            for (int k = 0; k < lat.K; ++k) s += klt.inv[c][k] * lat.ch[k][i];
            float v = klt.mean[c] + s / klt.weights[c];
            if (c == 3 || c == 4) v = clampf(v, -1.0f, 1.0f);
            else v = clampf(v, 0.0f, 1.0f);
            out.ch[c][i] = v;
        }
    }
    return out;
}

inline LatentImage downsample_latent(const LatentImage& src) {
    LatentImage dst;
    int w = std::max(1, src.width / 2);
    int h = std::max(1, src.height / 2);
    dst.resize(w, h, src.K);
    for (int k = 0; k < src.K; ++k) {
        for (int y = 0; y < h; ++y) {
            int y0 = y * 2, y1 = std::min(y0 + 1, src.height - 1);
            for (int x = 0; x < w; ++x) {
                int x0 = x * 2, x1 = std::min(x0 + 1, src.width - 1);
                dst.ch[k][size_t(y) * w + x] = 0.25f * (
                    src.ch[k][size_t(y0) * src.width + x0] +
                    src.ch[k][size_t(y0) * src.width + x1] +
                    src.ch[k][size_t(y1) * src.width + x0] +
                    src.ch[k][size_t(y1) * src.width + x1]);
            }
        }
    }
    return dst;
}

// Tileable bilinear 2x upsample (matches GPU hardware bilinear sampler with REPEAT wrap!)
inline float sample_bilinear_repeat(const std::vector<float>& img, int w, int h, float fx, float fy) {
    float x = fx - 0.5f;
    float y = fy - 0.5f;
    int x0 = int(std::floor(x));
    int y0 = int(std::floor(y));
    float tx = x - float(x0);
    float ty = y - float(y0);
    int ix0 = ((x0 % w) + w) % w;
    int iy0 = ((y0 % h) + h) % h;
    int ix1 = (ix0 + 1) % w;
    int iy1 = (iy0 + 1) % h;
    float v00 = img[size_t(iy0) * w + ix0];
    float v10 = img[size_t(iy0) * w + ix1];
    float v01 = img[size_t(iy1) * w + ix0];
    float v11 = img[size_t(iy1) * w + ix1];
    return lerpf(lerpf(v00, v10, tx), lerpf(v01, v11, tx), ty);
}

inline LatentImage upsample_latent_bilinear(const LatentImage& src, int dst_w, int dst_h) {
    LatentImage dst;
    dst.resize(dst_w, dst_h, src.K);
    for (int k = 0; k < src.K; ++k) {
        for (int y = 0; y < dst_h; ++y) {
            float fy = (float(y) + 0.5f) * 0.5f;
            for (int x = 0; x < dst_w; ++x) {
                float fx = (float(x) + 0.5f) * 0.5f;
                dst.ch[k][size_t(y) * dst_w + x] = sample_bilinear_repeat(src.ch[k], src.width, src.height, fx, fy);
            }
        }
    }
    return dst;
}

// Encode a single mip level (either residual or direct) and simultaneously produce its exact reconstructed image
inline void encode_mip_level(const LatentImage& target,
                             const LatentImage* predictor, // nullptr if !use_laplacian
                             float q_base, float q_slope,
                             bool variable_rate, int fixed_k_per_ch,
                             JTCMipEncoded& out_enc,
                             LatentImage& out_recon) {
    int w = target.width;
    int h = target.height;
    int K = target.K;
    int bx_cnt = w / 8;
    int by_cnt = h / 8;
    out_enc.width = w;
    out_enc.height = h;
    out_enc.blocks_x = bx_cnt;
    out_enc.blocks_y = by_cnt;
    out_enc.block_dir.assign(size_t(bx_cnt) * by_cnt, 0u);
    out_enc.payload.clear();
    out_enc.fixed_rate_bits = 0;
    out_recon.resize(w, h, K);

    for (int by = 0; by < by_cnt; ++by) {
        for (int bx = 0; bx < bx_cnt; ++bx) {
            int16_t qcoeffs[NUM_PBR_CH][64]{};
            uint32_t active_mask = 0;

            for (int c = 0; c < K; ++c) {
                float blk[64], dct[64];
                for (int ty = 0; ty < 8; ++ty) {
                    for (int tx = 0; tx < 8; ++tx) {
                        size_t pi = size_t(by * 8 + ty) * w + (bx * 8 + tx);
                        float val = target.ch[c][pi];
                        if (predictor) val -= predictor->ch[c][pi];
                        blk[ty * 8 + tx] = val;
                    }
                }
                dct8x8_forward(blk, dct);

                // Quantize in zigzag order
                int nnz = 0;
                if (variable_rate) {
                    for (int zi = 0; zi < 64; ++zi) {
                        int idx = ZIGZAG[zi];
                        int u = idx & 7, v = idx >> 3;
                        float qs = quant_step_uv(u, v, q_base, q_slope);
                        int qv = std::clamp(int(std::lround(dct[idx] / qs)), -1023, 1023);
                        qcoeffs[c][zi] = int16_t(qv);
                        if (qv != 0) ++nnz;
                    }
                } else {
                    // Fixed-rate ablation: keep DC + top-(fixed_k_per_ch-1) AC coeffs by weighted magnitude
                    // Fixed bit budget per block/ch: DC (10 bits) + (fixed_k-1) * (6-bit idx + 8-bit signed val = 14 bits)
                    int max_keep = std::clamp(fixed_k_per_ch, 1, 64);
                    std::array<std::pair<float, int>, 64> ranked;
                    for (int zi = 0; zi < 64; ++zi) {
                        int idx = ZIGZAG[zi];
                        int u = idx & 7, v = idx >> 3;
                        float qs = quant_step_uv(u, v, q_base, q_slope);
                        float score = (zi == 0) ? 1e9f : std::abs(dct[idx] / qs);
                        ranked[zi] = {score, zi};
                    }
                    std::partial_sort(ranked.begin(), ranked.begin() + max_keep, ranked.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (int i = 0; i < max_keep; ++i) {
                        int zi = ranked[i].second;
                        int idx = ZIGZAG[zi];
                        int u = idx & 7, v = idx >> 3;
                        float qs = quant_step_uv(u, v, q_base, q_slope);
                        int lim = (zi == 0) ? 511 : 127;
                        int qv = std::clamp(int(std::lround(dct[idx] / qs)), -lim, lim);
                        qcoeffs[c][zi] = int16_t(qv);
                        if (qv != 0) ++nnz;
                    }
                    out_enc.fixed_rate_bits += uint64_t(10 + (max_keep - 1) * 14);
                }

                if (nnz > 0) active_mask |= (1u << c);

                // Immediate inverse DCT for closed-loop reconstruction
                float deq[64]{}, idct[64];
                for (int zi = 0; zi < 64; ++zi) {
                    int idx = ZIGZAG[zi];
                    int u = idx & 7, v = idx >> 3;
                    deq[idx] = float(qcoeffs[c][zi]) * quant_step_uv(u, v, q_base, q_slope);
                }
                dct8x8_inverse(deq, idct);
                for (int ty = 0; ty < 8; ++ty) {
                    for (int tx = 0; tx < 8; ++tx) {
                        size_t pi = size_t(by * 8 + ty) * w + (bx * 8 + tx);
                        float pred = predictor ? predictor->ch[c][pi] : 0.0f;
                        out_recon.ch[c][pi] = pred + idct[ty * 8 + tx];
                    }
                }
            }

            if (variable_rate && active_mask != 0) {
                BitWriter bw;
                bw.write_bits(active_mask, uint32_t(K));
                for (int c = 0; c < K; ++c) {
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
                    // Choose optimal Rice parameter k in {0,1,2,3}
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
                out_enc.block_dir[size_t(by) * bx_cnt + bx] = (off << 8) | nw;
                for (uint32_t wi = 0; wi < nw; ++wi) out_enc.payload.push_back(bw.words[wi]);
            }
        }
    }
}

inline LatentImage decode_mip_level_cpu(const JTCMipEncoded& enc,
                                        const LatentImage* predictor,
                                        int K, float q_base, float q_slope) {
    LatentImage out;
    out.resize(enc.width, enc.height, K);
    int bx_cnt = enc.blocks_x;
    int by_cnt = enc.blocks_y;

    for (int by = 0; by < by_cnt; ++by) {
        for (int bx = 0; bx < bx_cnt; ++bx) {
            uint32_t entry = enc.block_dir[size_t(by) * bx_cnt + bx];
            uint32_t nw = entry & 0xFFu;
            uint32_t off = entry >> 8;

            if (nw == 0) {
                for (int c = 0; c < K; ++c) {
                    for (int ty = 0; ty < 8; ++ty) {
                        for (int tx = 0; tx < 8; ++tx) {
                            size_t pi = size_t(by * 8 + ty) * enc.width + (bx * 8 + tx);
                            out.ch[c][pi] = predictor ? predictor->ch[c][pi] : 0.0f;
                        }
                    }
                }
                continue;
            }

            BitReader br{enc.payload.data() + off, nw, 0};
            uint32_t active_mask = br.read_bits(uint32_t(K));

            for (int c = 0; c < K; ++c) {
                float idct[64]{};
                if ((active_mask >> c) & 1u) {
                    float deq[64]{};
                    uint32_t nnz = br.read_bits(6u) + 1u;
                    uint32_t k = br.read_bits(2u);
                    int zi = -1;
                    for (uint32_t i = 0; i < nnz; ++i) {
                        uint32_t run = br.read_eg0();
                        zi += int(run) + 1;
                        uint32_t mag = br.read_rice_capped(k) + 1u;
                        uint32_t sign = br.read_bits(1u);
                        if (zi >= 0 && zi < 64) {
                            int idx = ZIGZAG[zi];
                            int u = idx & 7, v = idx >> 3;
                            float fv = sign ? -float(mag) : float(mag);
                            deq[idx] = fv * quant_step_uv(u, v, q_base, q_slope);
                        }
                    }
                    dct8x8_inverse(deq, idct);
                }
                for (int ty = 0; ty < 8; ++ty) {
                    for (int tx = 0; tx < 8; ++tx) {
                        size_t pi = size_t(by * 8 + ty) * enc.width + (bx * 8 + tx);
                        float pred = predictor ? predictor->ch[c][pi] : 0.0f;
                        out.ch[c][pi] = pred + idct[ty * 8 + tx];
                    }
                }
            }
        }
    }
    return out;
}

inline JTCEncoded jtc_encode_cpu(const PBRTexture& src, const JTCConfig& cfg, PBRTexture* out_decoded_mip0 = nullptr) {
    JTCEncoded enc;
    enc.width = src.width;
    enc.height = src.height;
    enc.cfg = cfg;
    enc.klt = fit_klt(src, cfg.num_latents, cfg.use_klt);
    int K = enc.klt.num_latents;

    // Build ground-truth latent mip pyramid 0..base_mip
    std::vector<LatentImage> gt_mips(cfg.base_mip + 1);
    gt_mips[0] = project_to_latent(src, enc.klt);
    for (int L = 1; L <= cfg.base_mip; ++L) {
        gt_mips[L] = downsample_latent(gt_mips[L - 1]);
    }

    // Quantize base mip (mip `base_mip`) to 8-bit UNORM per latent channel (matches hardware RGBA8 texture)
    const LatentImage& bm = gt_mips[cfg.base_mip];
    enc.base_w = bm.width;
    enc.base_h = bm.height;
    enc.base_mip_u8.resize(size_t(K) * bm.width * bm.height);
    LatentImage recon_cur;
    recon_cur.resize(bm.width, bm.height, K);

    for (int c = 0; c < K; ++c) {
        float mn = 1e9f, mx = -1e9f;
        for (float v : bm.ch[c]) { mn = std::min(mn, v); mx = std::max(mx, v); }
        if (mx - mn < 1e-6f) mx = mn + 1e-6f;
        enc.base_min[c] = mn;
        enc.base_max[c] = mx;
        float inv_span = 1.0f / (mx - mn);
        size_t n = size_t(bm.width) * bm.height;
        for (size_t i = 0; i < n; ++i) {
            uint8_t q = uint8_t(std::clamp(int(std::lround((bm.ch[c][i] - mn) * inv_span * 255.0f)), 0, 255));
            enc.base_mip_u8[size_t(c) * n + i] = q;
            recon_cur.ch[c][i] = mn + (float(q) / 255.0f) * (mx - mn);
        }
    }

    // Encode mips base_mip-1 down to 0
    enc.mips.resize(cfg.base_mip);
    for (int L = cfg.base_mip - 1; L >= 0; --L) {
        // Slightly finer quantization on coarser mips so base prediction is clean
        float mip_q = cfg.q_base * (L == 0 ? 1.0f : (L == 1 ? 0.85f : 0.72f));
        LatentImage recon_next;
        if (cfg.use_laplacian) {
            LatentImage pred = upsample_latent_bilinear(recon_cur, gt_mips[L].width, gt_mips[L].height);
            encode_mip_level(gt_mips[L], &pred, mip_q, cfg.q_slope,
                             cfg.variable_rate, cfg.fixed_k_per_ch, enc.mips[L], recon_next);
        } else {
            encode_mip_level(gt_mips[L], nullptr, mip_q, cfg.q_slope,
                             cfg.variable_rate, cfg.fixed_k_per_ch, enc.mips[L], recon_next);
        }
        recon_cur = std::move(recon_next);
    }

    if (out_decoded_mip0) {
        if (cfg.variable_rate) {
            // Decode strictly from the compressed bitstream to verify lossless bitstream roundtrip!
            LatentImage cur;
            cur.resize(enc.base_w, enc.base_h, K);
            size_t bn = size_t(enc.base_w) * enc.base_h;
            for (int c = 0; c < K; ++c) {
                float span = enc.base_max[c] - enc.base_min[c];
                for (size_t i = 0; i < bn; ++i)
                    cur.ch[c][i] = enc.base_min[c] + (float(enc.base_mip_u8[size_t(c) * bn + i]) / 255.0f) * span;
            }
            for (int L = cfg.base_mip - 1; L >= 0; --L) {
                float mip_q = cfg.q_base * (L == 0 ? 1.0f : (L == 1 ? 0.85f : 0.72f));
                if (cfg.use_laplacian) {
                    LatentImage pred = upsample_latent_bilinear(cur, enc.mips[L].width, enc.mips[L].height);
                    cur = decode_mip_level_cpu(enc.mips[L], &pred, K, mip_q, cfg.q_slope);
                } else {
                    cur = decode_mip_level_cpu(enc.mips[L], nullptr, K, mip_q, cfg.q_slope);
                }
            }
            *out_decoded_mip0 = expand_from_latent(cur, enc.klt, src.name + "_jtc");
        } else {
            *out_decoded_mip0 = expand_from_latent(recon_cur, enc.klt, src.name + "_jtc_fixed");
        }
    }
    return enc;
}

} // namespace jtc
