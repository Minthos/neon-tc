#pragma once

// ---------------------------------------------------------------------------
// JTC-Direct: Zero-Cache Multi-Scale Linear KLT in Pure Hardware BC4/BC5/RGBA8
//
// Architecture ("Best of Both Worlds" between JTC-8ch and NNTC):
//   - Zero LRU cache, zero tile-decode pass, zero page table, pure random access!
//   - Purely LINEAR/AFFINE decode: PBR = b + W0*z0(1x) + W1*U2(z1(1/2x)) + W2*U4(z2(1/4x))
//     -> Hardware 8x anisotropic filtering COMMUTES EXACTLY with decoding!
//     -> Pre-baked dequantization folded into (W, b): ~14 dot4 ops, ZERO spills!
//   - 3-tier frequency-decomposed KLT + closed-form multi-scale alternating least squares
//     with exact hardware bilinear upsampling + least-squares BC4/BC5 block encoding.
// ---------------------------------------------------------------------------

#include "bc7_fast.hpp"
#include "jtc_cpu.hpp"
#include "pbr_gen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace jtc {

// ---------------------------------------------------------------------------
// Hardware-Exact BC4 / BC5 Encoder (Least-Squares Endpoints) & Decoder
// Matches Direct3D / Vulkan VK_FORMAT_BC4_UNORM_BLOCK & BC5_UNORM_BLOCK
// ---------------------------------------------------------------------------
inline void encode_bc4_block(const float vals[16], uint8_t out[8]) {
    // vals are normalized in [0, 1]
    float mn = 1.0f, mx = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float v = clampf(vals[i], 0.0f, 1.0f) * 255.0f;
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    if (mn > mx) { mn = 0.0f; mx = 0.0f; }

    // Initial endpoints (use 8-level interpolation mode: e0 > e1)
    float f0 = mx, f1 = mn;
    if (f0 - f1 < 1.0f) {
        uint8_t c = uint8_t(std::clamp(int(std::lround(0.5f * (f0 + f1))), 0, 255));
        out[0] = c;
        out[1] = c;
        std::memset(out + 2, 0, 6);
        return;
    }

    // 3 iterations of closed-form least-squares endpoint refinement on 8-level ramp
    // Palette: p(k) = ((7 - k) * e0 + k * e1) / 7 for linear ramp index k in 0..7
    for (int iter = 0; iter < 3; ++iter) {
        float span = std::max(f0 - f1, 1e-4f);
        float invSpan = 7.0f / span;
        double a00 = 0.0, a01 = 0.0, a11 = 0.0, b0 = 0.0, b1 = 0.0;
        for (int i = 0; i < 16; ++i) {
            float v = clampf(vals[i], 0.0f, 1.0f) * 255.0f;
            int k = std::clamp(int(std::lround((f0 - v) * invSpan)), 0, 7);
            double w0 = double(7 - k) / 7.0;
            double w1 = double(k) / 7.0;
            a00 += w0 * w0;
            a01 += w0 * w1;
            a11 += w1 * w1;
            b0 += w0 * double(v);
            b1 += w1 * double(v);
        }
        double det = a00 * a11 - a01 * a01;
        if (det > 1e-6) {
            float nf0 = clampf(float((a11 * b0 - a01 * b1) / det), 0.0f, 255.0f);
            float nf1 = clampf(float((a00 * b1 - a01 * b0) / det), 0.0f, 255.0f);
            if (nf0 > nf1 + 0.5f) { f0 = nf0; f1 = nf1; }
        }
    }

    uint8_t r0 = uint8_t(std::clamp(int(std::lround(f0)), 1, 255));
    uint8_t r1 = uint8_t(std::clamp(int(std::lround(f1)), 0, int(r0) - 1));

    // Exact D3D/Vulkan BC4 8-entry palette when r0 > r1:
    // idx 0 -> r0, idx 1 -> r1, idx 2..7 -> ((8-i)*r0 + (i-1)*r1) / 7
    float pal[8];
    pal[0] = float(r0);
    pal[1] = float(r1);
    for (int i = 2; i < 8; ++i) {
        pal[i] = ((8 - i) * float(r0) + (i - 1) * float(r1)) / 7.0f;
    }

    uint64_t sel = 0;
    for (int i = 0; i < 16; ++i) {
        float v = clampf(vals[i], 0.0f, 1.0f) * 255.0f;
        int best = 0;
        float bestErr = 1e30f;
        for (int k = 0; k < 8; ++k) {
            float e = std::abs(v - pal[k]);
            if (e < bestErr) { bestErr = e; best = k; }
        }
        sel |= uint64_t(best & 7) << uint64_t(3 * i);
    }

    out[0] = r0;
    out[1] = r1;
    for (int i = 0; i < 6; ++i) out[2 + i] = uint8_t((sel >> (8 * i)) & 0xFFu);
}

inline void decode_bc4_plane(const uint8_t* blocks, int w, int h, float* out01) {
    const int bx = (w + 3) / 4;
    const int by = (h + 3) / 4;
    for (int ty = 0; ty < by; ++ty) {
        for (int tx = 0; tx < bx; ++tx) {
            const uint8_t* blk = blocks + (size_t(ty) * bx + tx) * 8;
            float r0 = float(blk[0]);
            float r1 = float(blk[1]);
            float pal[8];
            pal[0] = r0;
            pal[1] = r1;
            if (r0 > r1) {
                for (int i = 2; i < 8; ++i) pal[i] = ((8 - i) * r0 + (i - 1) * r1) / 7.0f;
            } else {
                for (int i = 2; i < 6; ++i) pal[i] = ((6 - i) * r0 + (i - 1) * r1) / 5.0f;
                pal[6] = 0.0f;
                pal[7] = 255.0f;
            }
            uint64_t sel = 0;
            for (int i = 0; i < 6; ++i) sel |= uint64_t(blk[2 + i]) << uint64_t(8 * i);
            for (int t = 0; t < 16; ++t) {
                int px = tx * 4 + (t & 3);
                int py = ty * 4 + (t >> 2);
                if (px < w && py < h) {
                    int k = int((sel >> uint64_t(3 * t)) & 7ull);
                    out01[size_t(py) * w + px] = pal[k] / 255.0f;
                }
            }
        }
    }
}

inline std::vector<uint8_t> encode_bc4_plane(const float* src01, int w, int h) {
    const int bx = (w + 3) / 4;
    const int by = (h + 3) / 4;
    std::vector<uint8_t> out(size_t(bx) * by * 8);
    for (int ty = 0; ty < by; ++ty) {
        for (int tx = 0; tx < bx; ++tx) {
            float blk[16];
            for (int ly = 0; ly < 4; ++ly) {
                int py = std::min(h - 1, ty * 4 + ly);
                for (int lx = 0; lx < 4; ++lx) {
                    int px = std::min(w - 1, tx * 4 + lx);
                    blk[ly * 4 + lx] = src01[size_t(py) * w + px];
                }
            }
            encode_bc4_block(blk, out.data() + (size_t(ty) * bx + tx) * 8);
        }
    }
    return out;
}

inline std::vector<uint8_t> encode_bc5_plane(const float* c0, const float* c1, int w, int h) {
    const int bx = (w + 3) / 4;
    const int by = (h + 3) / 4;
    std::vector<uint8_t> out(size_t(bx) * by * 16);
    for (int ty = 0; ty < by; ++ty) {
        for (int tx = 0; tx < bx; ++tx) {
            float b0[16], b1[16];
            for (int ly = 0; ly < 4; ++ly) {
                int py = std::min(h - 1, ty * 4 + ly);
                for (int lx = 0; lx < 4; ++lx) {
                    int px = std::min(w - 1, tx * 4 + lx);
                    size_t idx = size_t(py) * w + px;
                    b0[ly * 4 + lx] = c0[idx];
                    b1[ly * 4 + lx] = c1[idx];
                }
            }
            uint8_t* dst = out.data() + (size_t(ty) * bx + tx) * 16;
            encode_bc4_block(b0, dst);
            encode_bc4_block(b1, dst + 8);
        }
    }
    return out;
}

inline void decode_bc5_plane(const uint8_t* blocks, int w, int h, float* out0, float* out1) {
    const int bx = (w + 3) / 4;
    const int by = (h + 3) / 4;
    std::vector<uint8_t> p0(size_t(bx) * by * 8), p1(size_t(bx) * by * 8);
    for (size_t i = 0; i < size_t(bx) * by; ++i) {
        std::memcpy(p0.data() + i * 8, blocks + i * 16, 8);
        std::memcpy(p1.data() + i * 8, blocks + i * 16 + 8, 8);
    }
    decode_bc4_plane(p0.data(), w, h, out0);
    decode_bc4_plane(p1.data(), w, h, out1);
}

// ---------------------------------------------------------------------------
// Hardware-Exact Bilinear Upsample & Box Downsample Helpers
// ---------------------------------------------------------------------------
inline std::vector<float> bilinear_upsample_plane(const std::vector<float>& src, int sw, int sh, int dw, int dh) {
    std::vector<float> dst(size_t(dw) * dh);
    const float sxScale = float(sw) / float(dw);
    const float syScale = float(sh) / float(dh);
    for (int y = 0; y < dh; ++y) {
        float fy = (float(y) + 0.5f) * syScale - 0.5f;
        int y0 = std::clamp(int(std::floor(fy)), 0, sh - 1);
        int y1 = std::clamp(y0 + 1, 0, sh - 1);
        float wy = (fy <= 0.0f || fy >= float(sh - 1)) ? 0.0f : (fy - std::floor(fy));
        const float* row0 = src.data() + size_t(y0) * sw;
        const float* row1 = src.data() + size_t(y1) * sw;
        float* drow = dst.data() + size_t(y) * dw;
        for (int x = 0; x < dw; ++x) {
            float fx = (float(x) + 0.5f) * sxScale - 0.5f;
            int x0 = std::clamp(int(std::floor(fx)), 0, sw - 1);
            int x1 = std::clamp(x0 + 1, 0, sw - 1);
            float wx = (fx <= 0.0f || fx >= float(sw - 1)) ? 0.0f : (fx - std::floor(fx));
            float top = row0[x0] * (1.0f - wx) + row0[x1] * wx;
            float bot = row1[x0] * (1.0f - wx) + row1[x1] * wx;
            drow[x] = top * (1.0f - wy) + bot * wy;
        }
    }
    return dst;
}

inline std::vector<float> box_downsample_plane(const std::vector<float>& src, int sw, int sh, int factor) {
    int dw = std::max(1, sw / factor);
    int dh = std::max(1, sh / factor);
    std::vector<float> dst(size_t(dw) * dh, 0.0f);
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            float sum = 0.0f;
            int cnt = 0;
            for (int dy = 0; dy < factor; ++dy) {
                int sy = std::min(sh - 1, y * factor + dy);
                for (int dx = 0; dx < factor; ++dx) {
                    int sx = std::min(sw - 1, x * factor + dx);
                    sum += src[size_t(sy) * sw + sx];
                    ++cnt;
                }
            }
            dst[size_t(y) * dw + x] = sum / float(cnt);
        }
    }
    return dst;
}

// ---------------------------------------------------------------------------
// Dense Linear Algebra Helpers (Small Symmetric Eigen & Linear Solver <= 16x16)
// ---------------------------------------------------------------------------
inline bool solve_linear_system(int n, std::vector<double> A, std::vector<double> b, std::vector<double>& x) {
    // Gaussian elimination with partial pivoting
    x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double best = std::abs(A[i * n + i]);
        for (int r = i + 1; r < n; ++r) {
            double v = std::abs(A[r * n + i]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) return false;
        if (piv != i) {
            for (int c = i; c < n; ++c) std::swap(A[i * n + c], A[piv * n + c]);
            std::swap(b[i], b[piv]);
        }
        double inv = 1.0 / A[i * n + i];
        for (int r = i + 1; r < n; ++r) {
            double f = A[r * n + i] * inv;
            for (int c = i; c < n; ++c) A[r * n + c] -= f * A[i * n + c];
            b[r] -= f * b[i];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int c = i + 1; c < n; ++c) s -= A[i * n + c] * x[c];
        x[i] = s / A[i * n + i];
    }
    return true;
}

// Top-k weighted eigenvectors of 8-channel residual signal (closed-form Jacobi)
inline void compute_top_k_pca(const std::array<std::vector<float>, 8>& sig,
                              const std::array<float, 8>& weights,
                              int k,
                              std::vector<std::array<float, 8>>& basis) {
    const size_t n = sig[0].size();
    double cov[8][8]{};
    for (size_t i = 0; i < n; ++i) {
        double v[8];
        for (int c = 0; c < 8; ++c) v[c] = double(sig[c][i]) * double(weights[c]);
        for (int r = 0; r < 8; ++r)
            for (int c = r; c < 8; ++c)
                cov[r][c] += v[r] * v[c];
    }
    for (int r = 0; r < 8; ++r)
        for (int c = r; c < 8; ++c) {
            cov[r][c] /= std::max<size_t>(1, n);
            cov[c][r] = cov[r][c];
        }

    // Jacobi eigendecomposition of 8x8 symmetric matrix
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
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        double app = cov[p][p], aqq = cov[q][q], apq = cov[p][q];
        cov[p][p] = app - t * apq;
        cov[q][q] = aqq + t * apq;
        cov[p][q] = cov[q][p] = 0.0;
        for (int r = 0; r < 8; ++r) {
            if (r == p || r == q) continue;
            double arp = cov[r][p], arq = cov[r][q];
            cov[r][p] = cov[p][r] = c * arp - s * arq;
            cov[r][q] = cov[q][r] = s * arp + c * arq;
        }
        for (int r = 0; r < 8; ++r) {
            double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }

    std::array<int, 8> order = {0, 1, 2, 3, 4, 5, 6, 7};
    std::sort(order.begin(), order.end(), [&](int a, int b) { return cov[a][a] > cov[b][b]; });

    basis.resize(k);
    for (int j = 0; j < k; ++j) {
        int col = order[j];
        for (int r = 0; r < 8; ++r) {
            basis[j][r] = (weights[r] > 1e-6f) ? float(V[r][col] / double(weights[r])) : 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// JTC-Direct Asset Structure & Multi-Scale Linear Encoder
// ---------------------------------------------------------------------------
struct JtcDirectConfig {
    std::string name;
    int c0 = 2;              // Full-res (1x) channels: 1 (BC4), 2 (BC5), 3 (BC5+BC4), 4 (2xBC5)
    int c1 = 2;              // Half-res (1/2x) channels: 0, 2 (BC5), 4 (2xBC5)
    int c2 = 4;              // Quarter-res (1/4x) channels: 2 (BC5), 4 (RGBA8 or 2xBC5)
    bool c2_bc5 = false;     // true = pack c2 as BC5 (1.0 bpp for 4ch), false = RGBA8 (2.0 bpp for 4ch, 1 tap!)
    int iters = 6;           // Alternating least-squares refinement passes
};

struct JtcDirectMipData {
    int w0 = 0, h0 = 0;
    int w1 = 0, h1 = 0;
    int w2 = 0, h2 = 0;
    // Hardware-ready GPU texture payloads per mip level:
    // Tier 0: tex0a (BC4 if c0==1 else BC5), tex0b (BC4 if c0==3, BC5 if c0==4)
    std::vector<uint8_t> tex0a, tex0b;
    // Tier 1: tex1a (BC5 if c1>=2), tex1b (BC5 if c1==4)
    std::vector<uint8_t> tex1a, tex1b;
    // Tier 2: tex2a (RGBA8 if !c2_bc5, else BC5), tex2b (BC5 if c2_bc5 && c2==4)
    std::vector<uint8_t> tex2a, tex2b;
};

struct JtcDirectAsset {
    JtcDirectConfig cfg;
    int width = 0, height = 0;
    int num_mips = 0;
    int total_ch = 0; // c0 + c1 + c2 (<= 12)
    // Pre-baked linear decode matrix M[8][12] and bias[8] operating DIRECTLY on [0,1] hardware texture samples!
    // pbr[r] = bias[r] + sum_{k=0..total_ch-1} M[r][k] * sample[k]
    float M[8][12]{};
    float bias[8]{};
    // Original per-channel [lo, hi] ranges (for reference / analysis)
    float lo[12]{};
    float hi[12]{};
    std::vector<JtcDirectMipData> mips;
    uint64_t total_vram_bytes = 0;
    double total_bpp = 0.0;
};

inline void quantize_tier_channels(const std::vector<std::vector<float>>& z_in,
                                   int w, int h, int nch, bool use_bc,
                                   const float* lo, const float* hi,
                                   std::vector<std::vector<float>>& z_out,
                                   std::vector<uint8_t>& texA, std::vector<uint8_t>& texB) {
    const size_t np = size_t(w) * h;
    z_out.resize(nch);
    std::vector<std::vector<float>> u01(nch, std::vector<float>(np));
    for (int c = 0; c < nch; ++c) {
        float span = std::max(hi[c] - lo[c], 1e-6f);
        float inv = 1.0f / span;
        for (size_t i = 0; i < np; ++i) {
            u01[c][i] = clampf((z_in[c][i] - lo[c]) * inv, 0.0f, 1.0f);
        }
        z_out[c].resize(np);
    }

    if (use_bc) {
        if (nch == 1) {
            texA = encode_bc4_plane(u01[0].data(), w, h);
            texB.clear();
            decode_bc4_plane(texA.data(), w, h, z_out[0].data());
        } else if (nch == 2) {
            texA = encode_bc5_plane(u01[0].data(), u01[1].data(), w, h);
            texB.clear();
            decode_bc5_plane(texA.data(), w, h, z_out[0].data(), z_out[1].data());
        } else if (nch == 3) {
            texA = encode_bc5_plane(u01[0].data(), u01[1].data(), w, h);
            texB = encode_bc4_plane(u01[2].data(), w, h);
            decode_bc5_plane(texA.data(), w, h, z_out[0].data(), z_out[1].data());
            decode_bc4_plane(texB.data(), w, h, z_out[2].data());
        } else if (nch == 4) {
            texA = encode_bc5_plane(u01[0].data(), u01[1].data(), w, h);
            texB = encode_bc5_plane(u01[2].data(), u01[3].data(), w, h);
            decode_bc5_plane(texA.data(), w, h, z_out[0].data(), z_out[1].data());
            decode_bc5_plane(texB.data(), w, h, z_out[2].data(), z_out[3].data());
        }
    } else {
        // Uncompressed RGBA8_UNORM (4 channels in 1 texture)
        texA.assign(np * 4, 255);
        texB.clear();
        for (int c = 0; c < nch; ++c) {
            for (size_t i = 0; i < np; ++i) {
                uint8_t q = uint8_t(std::clamp(int(std::lround(u01[c][i] * 255.0f)), 0, 255));
                texA[i * 4 + c] = q;
                z_out[c][i] = float(q) / 255.0f;
            }
        }
    }

    // Dequantize back to continuous latent space
    for (int c = 0; c < nch; ++c) {
        float span = std::max(hi[c] - lo[c], 1e-6f);
        for (size_t i = 0; i < np; ++i) {
            z_out[c][i] = lo[c] + z_out[c][i] * span;
        }
    }
}

inline JtcDirectAsset encode_jtc_direct(const PBRTexture& src, bool hasCh7, const JtcDirectConfig& cfg) {
    JtcDirectAsset asset;
    asset.cfg = cfg;
    asset.width = src.width;
    asset.height = src.height;
    asset.total_ch = cfg.c0 + cfg.c1 + cfg.c2;

    // Channel importance weights (slightly prioritize Albedo & Normal XY; 0 weight if ch7 unused)
    // Note: in PBRTexture, ch[3..4] are [-1,1]; convert to [0,1] internally so all 8 channels live on [0,1] scale!
    std::array<float, 8> chW = {1.15f, 1.15f, 1.15f, 1.35f, 1.35f, 1.0f, 1.0f, hasCh7 ? 1.0f : 0.0f};
    const int activeCh = hasCh7 ? 8 : 7;

    // Build ground-truth mip chain (up to 4x4 on coarse tier, matching NNTC's 1:1 mip pairing!)
    int maxMips = 1;
    {
        int w = src.width, h = src.height;
        while ((w >> maxMips) >= 8 && (h >> maxMips) >= 8) ++maxMips;
    }
    asset.num_mips = maxMips;

    struct MipTarget {
        int w, h;
        std::array<std::vector<float>, 8> y; // all 8 channels normalized to [0, 1]
    };
    std::vector<MipTarget> gt(maxMips);
    gt[0].w = src.width;
    gt[0].h = src.height;
    const size_t n0 = size_t(src.width) * src.height;
    for (int c = 0; c < 8; ++c) {
        gt[0].y[c].resize(n0);
        bool isNrm = (c == 3 || c == 4);
        for (size_t i = 0; i < n0; ++i) {
            gt[0].y[c][i] = isNrm ? (src.ch[c][i] * 0.5f + 0.5f) : src.ch[c][i];
        }
    }
    for (int m = 1; m < maxMips; ++m) {
        gt[m].w = std::max(1, gt[m - 1].w >> 1);
        gt[m].h = std::max(1, gt[m - 1].h >> 1);
        for (int c = 0; c < 8; ++c) {
            gt[m].y[c] = box_downsample_plane(gt[m - 1].y[c], gt[m - 1].w, gt[m - 1].h, 2);
        }
    }

    // ------------------------------------------------------------------------
    // Step 1: Frequency-Decomposed Multi-Scale KLT Initialization on Mip 0
    // ------------------------------------------------------------------------
    const int C0 = cfg.c0, C1 = cfg.c1, C2 = cfg.c2, C = asset.total_ch;
    const int W0 = gt[0].w, H0 = gt[0].h;
    const int W1 = std::max(1, W0 / 2), H1 = std::max(1, H0 / 2);
    const int W2 = std::max(1, W0 / 4), H2 = std::max(1, H0 / 4);

    // Mean bias across mip 0
    double b_cur[8]{};
    for (int c = 0; c < 8; ++c) {
        double s = 0.0;
        for (float v : gt[0].y[c]) s += v;
        b_cur[c] = s / double(n0);
    }

    // Helper: project residual onto basis vectors using weighted least-squares pseudoinverse
    auto project_onto_basis = [&](const std::array<std::vector<float>, 8>& res,
                                  const std::vector<std::array<float, 8>>& B,
                                  std::vector<std::vector<float>>& z_out) {
        int K = int(B.size());
        z_out.assign(K, std::vector<float>(res[0].size(), 0.0f));
        if (K == 0) return;
        // Solve (B^T diag(w^2) B + eps I) z = B^T diag(w^2) r
        std::vector<double> G(K * K, 0.0);
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                double s = 0.0;
                for (int r = 0; r < 8; ++r) s += double(chW[r] * chW[r]) * double(B[i][r]) * double(B[j][r]);
                G[i * K + j] = s + (i == j ? 1e-6 : 0.0);
            }
        }
        // Compute P = G^{-1} * B^T * diag(w^2) (K x 8)
        double P[8][8]{};
        for (int r = 0; r < 8; ++r) {
            std::vector<double> rhs(K), sol;
            for (int i = 0; i < K; ++i) rhs[i] = double(chW[r] * chW[r]) * double(B[i][r]);
            solve_linear_system(K, G, rhs, sol);
            for (int i = 0; i < K; ++i) P[i][r] = sol[i];
        }
        const size_t np = res[0].size();
        for (size_t p = 0; p < np; ++p) {
            for (int i = 0; i < K; ++i) {
                double acc = 0.0;
                for (int r = 0; r < 8; ++r) acc += P[i][r] * double(res[r][p]);
                z_out[i][p] = float(acc);
            }
        }
    };

    // 1a. Coarse tier (1/4x): PCA of Y_coarse - mean
    std::array<std::vector<float>, 8> y2_centered;
    for (int c = 0; c < 8; ++c) {
        y2_centered[c] = box_downsample_plane(gt[0].y[c], W0, H0, 4);
        for (float& v : y2_centered[c]) v -= float(b_cur[c]);
    }
    std::vector<std::array<float, 8>> W2_mat;
    compute_top_k_pca(y2_centered, chW, C2, W2_mat);
    std::vector<std::vector<float>> z2;
    project_onto_basis(y2_centered, W2_mat, z2);

    // Reconstruct coarse contribution at 1x
    std::array<std::vector<float>, 8> rec2_1x;
    for (int r = 0; r < 8; ++r) rec2_1x[r].assign(n0, float(b_cur[r]));
    for (int j = 0; j < C2; ++j) {
        auto up = bilinear_upsample_plane(z2[j], W2, H2, W0, H0);
        for (int r = 0; r < 8; ++r) {
            float w = W2_mat[j][r];
            for (size_t p = 0; p < n0; ++p) rec2_1x[r][p] += w * up[p];
        }
    }

    // 1b. Mid tier (1/2x): PCA of BoxDown2(Y - rec2_1x)
    std::vector<std::array<float, 8>> W1_mat;
    std::vector<std::vector<float>> z1;
    std::array<std::vector<float>, 8> rec12_1x = rec2_1x;
    if (C1 > 0) {
        std::array<std::vector<float>, 8> r1_half;
        for (int c = 0; c < 8; ++c) {
            std::vector<float> diff(n0);
            for (size_t p = 0; p < n0; ++p) diff[p] = gt[0].y[c][p] - rec2_1x[c][p];
            r1_half[c] = box_downsample_plane(diff, W0, H0, 2);
        }
        compute_top_k_pca(r1_half, chW, C1, W1_mat);
        project_onto_basis(r1_half, W1_mat, z1);
        for (int j = 0; j < C1; ++j) {
            auto up = bilinear_upsample_plane(z1[j], W1, H1, W0, H0);
            for (int r = 0; r < 8; ++r) {
                float w = W1_mat[j][r];
                for (size_t p = 0; p < n0; ++p) rec12_1x[r][p] += w * up[p];
            }
        }
    }

    // 1c. Fine tier (1x): PCA of Y - rec12_1x
    std::array<std::vector<float>, 8> r0_fine;
    for (int c = 0; c < 8; ++c) {
        r0_fine[c].resize(n0);
        for (size_t p = 0; p < n0; ++p) r0_fine[c][p] = gt[0].y[c][p] - rec12_1x[c][p];
    }
    std::vector<std::array<float, 8>> W0_mat;
    compute_top_k_pca(r0_fine, chW, C0, W0_mat);
    std::vector<std::vector<float>> z0;
    project_onto_basis(r0_fine, W0_mat, z0);

    // Pack combined W_mat[8][12] (ordered [fine 0..C0-1, mid C0..C0+C1-1, coarse C0+C1..C-1])
    double W_mat[8][12]{};
    for (int j = 0; j < C0; ++j) for (int r = 0; r < 8; ++r) W_mat[r][j] = W0_mat[j][r];
    for (int j = 0; j < C1; ++j) for (int r = 0; r < 8; ++r) W_mat[r][C0 + j] = W1_mat[j][r];
    for (int j = 0; j < C2; ++j) for (int r = 0; r < 8; ++r) W_mat[r][C0 + C1 + j] = W2_mat[j][r];

    // Helper: compute robust [lo, hi] per channel (0.05%..99.95% clamp prevents single outlier texels from wasting BC4 precision!)
    auto update_ranges = [&](const std::vector<std::vector<float>>& za,
                             const std::vector<std::vector<float>>& zb,
                             const std::vector<std::vector<float>>& zc) {
        auto set_rng = [](const std::vector<float>& v, float& lo, float& hi) {
            // Subsample up to 65536 values for instant percentile computation
            size_t step = std::max<size_t>(1, v.size() / 65536);
            std::vector<float> tmp;
            tmp.reserve((v.size() + step - 1) / step);
            for (size_t i = 0; i < v.size(); i += step) tmp.push_back(v[i]);
            std::sort(tmp.begin(), tmp.end());
            size_t iLo = size_t(double(tmp.size() - 1) * 0.0005);
            size_t iHi = size_t(double(tmp.size() - 1) * 0.9995);
            lo = tmp[iLo];
            hi = tmp[iHi];
            if (hi - lo < 1e-4f) { lo -= 0.01f; hi += 0.01f; }
        };
        for (int j = 0; j < C0; ++j) set_rng(za[j], asset.lo[j], asset.hi[j]);
        for (int j = 0; j < C1; ++j) set_rng(zb[j], asset.lo[C0 + j], asset.hi[C0 + j]);
        for (int j = 0; j < C2; ++j) set_rng(zc[j], asset.lo[C0 + C1 + j], asset.hi[C0 + C1 + j]);
    };
    update_ranges(z0, z1, z2);

    // ------------------------------------------------------------------------
    // Step 2: Closed-Form Multi-Scale Alternating Least-Squares Refinement
    //         Quantization-aware (fits directly against actual BC4/BC5/RGBA8 output!)
    // ------------------------------------------------------------------------
    std::vector<std::vector<float>> z0_q, z1_q, z2_q;
    std::vector<uint8_t> d0a, d0b, d1a, d1b, d2a, d2b;

    auto extract_submatrix = [&](int startCol, int count) {
        std::vector<std::array<float, 8>> B(count);
        for (int j = 0; j < count; ++j)
            for (int r = 0; r < 8; ++r)
                B[j][r] = float(W_mat[r][startCol + j]);
        return B;
    };

    for (int iter = 0; iter < cfg.iters; ++iter) {
        // Quantize current latents via exact hardware BC4/BC5/RGBA8
        quantize_tier_channels(z0, W0, H0, C0, true,        asset.lo,           asset.hi,           z0_q, d0a, d0b);
        if (C1 > 0)
            quantize_tier_channels(z1, W1, H1, C1, true,    asset.lo + C0,      asset.hi + C0,      z1_q, d1a, d1b);
        quantize_tier_channels(z2, W2, H2, C2, cfg.c2_bc5,  asset.lo + C0 + C1, asset.hi + C0 + C1, z2_q, d2a, d2b);

        // Upsample quantized mid & coarse tiers to 1x using exact hardware bilinear filter
        std::vector<std::vector<float>> phi(C);
        for (int j = 0; j < C0; ++j) phi[j] = z0_q[j];
        for (int j = 0; j < C1; ++j) phi[C0 + j] = bilinear_upsample_plane(z1_q[j], W1, H1, W0, H0);
        for (int j = 0; j < C2; ++j) phi[C0 + C1 + j] = bilinear_upsample_plane(z2_q[j], W2, H2, W0, H0);

        // 2a. Exact Global Linear Solve for (W, b) against hardware-decoded latents!
        const int M = C + 1;
        std::vector<double> G(M * M, 0.0);
        std::vector<std::vector<double>> H(8, std::vector<double>(M, 0.0));
        for (size_t p = 0; p < n0; ++p) {
            double f[13];
            for (int j = 0; j < C; ++j) f[j] = double(phi[j][p]);
            f[C] = 1.0;
            for (int i = 0; i < M; ++i) {
                double fi = f[i];
                for (int j = i; j < M; ++j) G[i * M + j] += fi * f[j];
                for (int r = 0; r < 8; ++r) H[r][i] += fi * double(gt[0].y[r][p]);
            }
        }
        for (int i = 0; i < M; ++i) {
            for (int j = i; j < M; ++j) {
                G[i * M + j] /= double(n0);
                G[j * M + i] = G[i * M + j];
            }
            G[i * M + i] += 1e-6;
            for (int r = 0; r < 8; ++r) H[r][i] /= double(n0);
        }
        for (int r = 0; r < 8; ++r) {
            std::vector<double> sol;
            if (solve_linear_system(M, G, H[r], sol)) {
                for (int j = 0; j < C; ++j) W_mat[r][j] = sol[j];
                b_cur[r] = sol[C];
            }
        }

        if (iter == cfg.iters - 1) break;

        // 2b. Coordinate-descent updates for z2 -> z1 -> z0 (exact closed-form residual projections!)
        // Update z2 (coarse)
        {
            std::array<std::vector<float>, 8> res2_half;
            for (int r = 0; r < 8; ++r) {
                std::vector<float> rem(n0);
                for (size_t p = 0; p < n0; ++p) {
                    double acc = double(gt[0].y[r][p]) - b_cur[r];
                    for (int j = 0; j < C0 + C1; ++j) acc -= W_mat[r][j] * double(phi[j][p]);
                    rem[p] = float(acc);
                }
                res2_half[r] = box_downsample_plane(rem, W0, H0, 4);
            }
            project_onto_basis(res2_half, extract_submatrix(C0 + C1, C2), z2);
            // Re-quantize z2 & refresh phi[C0+C1..]
            update_ranges(z0, z1, z2);
            quantize_tier_channels(z2, W2, H2, C2, cfg.c2_bc5, asset.lo + C0 + C1, asset.hi + C0 + C1, z2_q, d2a, d2b);
            for (int j = 0; j < C2; ++j) phi[C0 + C1 + j] = bilinear_upsample_plane(z2_q[j], W2, H2, W0, H0);
        }

        // Update z1 (mid)
        if (C1 > 0) {
            std::array<std::vector<float>, 8> res1_half;
            for (int r = 0; r < 8; ++r) {
                std::vector<float> rem(n0);
                for (size_t p = 0; p < n0; ++p) {
                    double acc = double(gt[0].y[r][p]) - b_cur[r];
                    for (int j = 0; j < C0; ++j) acc -= W_mat[r][j] * double(phi[j][p]);
                    for (int j = C0 + C1; j < C; ++j) acc -= W_mat[r][j] * double(phi[j][p]);
                    rem[p] = float(acc);
                }
                res1_half[r] = box_downsample_plane(rem, W0, H0, 2);
            }
            project_onto_basis(res1_half, extract_submatrix(C0, C1), z1);
            update_ranges(z0, z1, z2);
            quantize_tier_channels(z1, W1, H1, C1, true, asset.lo + C0, asset.hi + C0, z1_q, d1a, d1b);
            for (int j = 0; j < C1; ++j) phi[C0 + j] = bilinear_upsample_plane(z1_q[j], W1, H1, W0, H0);
        }

        // Update z0 (fine)
        {
            std::array<std::vector<float>, 8> res0;
            for (int r = 0; r < 8; ++r) {
                res0[r].resize(n0);
                for (size_t p = 0; p < n0; ++p) {
                    double acc = double(gt[0].y[r][p]) - b_cur[r];
                    for (int j = C0; j < C; ++j) acc -= W_mat[r][j] * double(phi[j][p]);
                    res0[r][p] = float(acc);
                }
            }
            project_onto_basis(res0, extract_submatrix(0, C0), z0);
            update_ranges(z0, z1, z2);
        }
    }

    // ------------------------------------------------------------------------
    // Step 3: Encode All Mip Levels m = 0..maxMips-1 with Shared Linear Decoder (W, b)
    //         Mip 0 uses our refined (z0, z1, z2); Mips 1..M-1 fit directly to gt[m]
    //         in 2 fast closed-form passes (100% 1:1 mip lockstep via lodBias 0/+1/+2!)
    // ------------------------------------------------------------------------
    asset.mips.resize(maxMips);
    asset.total_vram_bytes = 0;

    auto B0 = extract_submatrix(0, C0);
    auto B1 = extract_submatrix(C0, C1);
    auto B2 = extract_submatrix(C0 + C1, C2);

    for (int m = 0; m < maxMips; ++m) {
        JtcDirectMipData& md = asset.mips[m];
        md.w0 = gt[m].w; md.h0 = gt[m].h;
        md.w1 = std::max(1, md.w0 / 2); md.h1 = std::max(1, md.h0 / 2);
        md.w2 = std::max(1, md.w0 / 4); md.h2 = std::max(1, md.h0 / 4);

        if (m == 0) {
            quantize_tier_channels(z0, md.w0, md.h0, C0, true,       asset.lo,           asset.hi,           z0_q, md.tex0a, md.tex0b);
            if (C1 > 0)
                quantize_tier_channels(z1, md.w1, md.h1, C1, true,   asset.lo + C0,      asset.hi + C0,      z1_q, md.tex1a, md.tex1b);
            quantize_tier_channels(z2, md.w2, md.h2, C2, cfg.c2_bc5, asset.lo + C0 + C1, asset.hi + C0 + C1, z2_q, md.tex2a, md.tex2b);
        } else {
            const size_t nm = size_t(md.w0) * md.h0;
            // Coarse -> Mid -> Fine residual fit against gt[m] using shared (W, b)
            std::array<std::vector<float>, 8> y2m;
            for (int r = 0; r < 8; ++r) {
                y2m[r] = box_downsample_plane(gt[m].y[r], md.w0, md.h0, 4);
                for (float& v : y2m[r]) v -= float(b_cur[r]);
            }
            std::vector<std::vector<float>> zm2, zm2_q, zm1, zm1_q, zm0, zm0_q;
            project_onto_basis(y2m, B2, zm2);
            quantize_tier_channels(zm2, md.w2, md.h2, C2, cfg.c2_bc5, asset.lo + C0 + C1, asset.hi + C0 + C1, zm2_q, md.tex2a, md.tex2b);

            std::array<std::vector<float>, 8> rec;
            for (int r = 0; r < 8; ++r) rec[r].assign(nm, float(b_cur[r]));
            for (int j = 0; j < C2; ++j) {
                auto up = bilinear_upsample_plane(zm2_q[j], md.w2, md.h2, md.w0, md.h0);
                for (int r = 0; r < 8; ++r) for (size_t p = 0; p < nm; ++p) rec[r][p] += float(W_mat[r][C0 + C1 + j]) * up[p];
            }

            if (C1 > 0) {
                std::array<std::vector<float>, 8> r1m;
                for (int r = 0; r < 8; ++r) {
                    std::vector<float> diff(nm);
                    for (size_t p = 0; p < nm; ++p) diff[p] = gt[m].y[r][p] - rec[r][p];
                    r1m[r] = box_downsample_plane(diff, md.w0, md.h0, 2);
                }
                project_onto_basis(r1m, B1, zm1);
                quantize_tier_channels(zm1, md.w1, md.h1, C1, true, asset.lo + C0, asset.hi + C0, zm1_q, md.tex1a, md.tex1b);
                for (int j = 0; j < C1; ++j) {
                    auto up = bilinear_upsample_plane(zm1_q[j], md.w1, md.h1, md.w0, md.h0);
                    for (int r = 0; r < 8; ++r) for (size_t p = 0; p < nm; ++p) rec[r][p] += float(W_mat[r][C0 + j]) * up[p];
                }
            }

            std::array<std::vector<float>, 8> r0m;
            for (int r = 0; r < 8; ++r) {
                r0m[r].resize(nm);
                for (size_t p = 0; p < nm; ++p) r0m[r][p] = gt[m].y[r][p] - rec[r][p];
            }
            project_onto_basis(r0m, B0, zm0);
            quantize_tier_channels(zm0, md.w0, md.h0, C0, true, asset.lo, asset.hi, zm0_q, md.tex0a, md.tex0b);
        }

        asset.total_vram_bytes += md.tex0a.size() + md.tex0b.size()
                                + md.tex1a.size() + md.tex1b.size()
                                + md.tex2a.size() + md.tex2b.size();
    }

    // Add metadata uniform struct size (512 bytes) to exact footprint
    asset.total_vram_bytes += 512;
    asset.total_bpp = double(asset.total_vram_bytes * 8ull) / double(n0);

    // ------------------------------------------------------------------------
    // Step 4: Pre-Bake Dequantization [lo, hi] DIRECTLY into (M, bias)!
    //   z_k = lo[k] + s_k * (hi[k] - lo[k])
    //   pbr[r] = (b_cur[r] + sum_k W[r][k]*lo[k]) + sum_k (W[r][k]*(hi[k]-lo[k])) * s_k
    // ------------------------------------------------------------------------
    for (int r = 0; r < 8; ++r) {
        double br = b_cur[r];
        for (int k = 0; k < C; ++k) {
            double span = std::max(double(asset.hi[k] - asset.lo[k]), 1e-6);
            br += W_mat[r][k] * double(asset.lo[k]);
            asset.M[r][k] = float(W_mat[r][k] * span);
        }
        for (int k = C; k < 12; ++k) asset.M[r][k] = 0.0f;
        asset.bias[r] = float(br);
    }

    (void)activeCh;
    return asset;
}

// Bit-exact CPU reference decoder for any mip level m (mirrors GPU hardware BC4/BC5 + bilinear + M*s+bias!)
inline PBRTexture decode_jtc_direct_mip(const JtcDirectAsset& asset, int m) {
    const auto& md = asset.mips[m];
    const int C0 = asset.cfg.c0, C1 = asset.cfg.c1, C2 = asset.cfg.c2, C = asset.total_ch;
    const size_t n0 = size_t(md.w0) * md.h0;

    auto decode_tier = [](const std::vector<uint8_t>& texA, const std::vector<uint8_t>& texB,
                          int w, int h, int nch, bool use_bc) {
        std::vector<std::vector<float>> s(nch, std::vector<float>(size_t(w) * h));
        if (use_bc) {
            if (nch == 1) decode_bc4_plane(texA.data(), w, h, s[0].data());
            else if (nch == 2) decode_bc5_plane(texA.data(), w, h, s[0].data(), s[1].data());
            else if (nch == 3) {
                decode_bc5_plane(texA.data(), w, h, s[0].data(), s[1].data());
                decode_bc4_plane(texB.data(), w, h, s[2].data());
            } else if (nch == 4) {
                decode_bc5_plane(texA.data(), w, h, s[0].data(), s[1].data());
                decode_bc5_plane(texB.data(), w, h, s[2].data(), s[3].data());
            }
        } else {
            for (int c = 0; c < nch; ++c)
                for (size_t i = 0; i < size_t(w) * h; ++i)
                    s[c][i] = float(texA[i * 4 + c]) / 255.0f;
        }
        return s;
    };

    auto s0 = decode_tier(md.tex0a, md.tex0b, md.w0, md.h0, C0, true);
    std::vector<std::vector<float>> s1;
    if (C1 > 0) s1 = decode_tier(md.tex1a, md.tex1b, md.w1, md.h1, C1, true);
    auto s2 = decode_tier(md.tex2a, md.tex2b, md.w2, md.h2, C2, asset.cfg.c2_bc5);

    std::vector<std::vector<float>> feat(C);
    for (int j = 0; j < C0; ++j) feat[j] = std::move(s0[j]);
    for (int j = 0; j < C1; ++j) feat[C0 + j] = bilinear_upsample_plane(s1[j], md.w1, md.h1, md.w0, md.h0);
    for (int j = 0; j < C2; ++j) feat[C0 + C1 + j] = bilinear_upsample_plane(s2[j], md.w2, md.h2, md.w0, md.h0);

    PBRTexture out;
    out.resize(md.w0, md.h0);
    out.name = asset.cfg.name;
    for (int r = 0; r < 8; ++r) {
        bool isNrm = (r == 3 || r == 4);
        for (size_t p = 0; p < n0; ++p) {
            float v = asset.bias[r];
            for (int k = 0; k < C; ++k) v += asset.M[r][k] * feat[k][p];
            v = clampf(v, 0.0f, 1.0f);
            out.ch[r][p] = isNrm ? (v * 2.0f - 1.0f) : v;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// JTC-Direct-BC7: 2-Texture Full-Rank 8-Channel Linear KLT in Pure HW BC7!
//   - Plane 0 (1x):         BC7_UNORM (L0, L1, L2, L3)  -> 8.0 bpp base (1 tap!)
//   - Plane 1 (1x/1/2x/1/4x): BC7_UNORM or RGBA8 (L4..L7) -> 8.0 / 2.0 / 0.5 bpp base (1 tap!)
//   - Total: ONLY 2 hardware textureGrad calls, 14 dot4 FMAs, ZERO LRU cache,
//     ZERO rank truncation (all 8 KLT channels preserved!), 100% linear aniso!
// ---------------------------------------------------------------------------
struct JtcDirectBC7Config {
    std::string name;
    int plane1_div = 2;     // 1 = full-res (21.3 bpp), 2 = half-res (13.3 bpp), 4 = quarter-res (11.3 or 13.3 bpp)
    bool plane1_bc7 = true; // true = BC7_UNORM, false = RGBA8_UNORM
    bool plane0_bc5_pair = false; // optional: use 2x BC5 instead of BC7 for plane 0 (for A/B quality comparison)
    int refine_iters = 2;
};

struct JtcDirectBC7Mip {
    int w0 = 0, h0 = 0;
    int w1 = 0, h1 = 0;
    std::vector<uint8_t> tex0;  // BC7_UNORM (or BC5_a if plane0_bc5_pair)
    std::vector<uint8_t> tex0b; // only if plane0_bc5_pair
    std::vector<uint8_t> tex1;  // BC7_UNORM or RGBA8_UNORM
};

struct JtcDirectBC7Asset {
    JtcDirectBC7Config cfg;
    int width = 0, height = 0;
    int num_mips = 0;
    // Pre-baked 8x8 affine decode operating DIRECTLY on [0,1] hardware texture samples!
    float M0[8][4]{}; // cols 0..3 (plane 0)
    float M1[8][4]{}; // cols 4..7 (plane 1)
    float bias[8]{};
    std::vector<JtcDirectBC7Mip> mips;
    uint64_t total_vram_bytes = 0;
    double total_bpp = 0.0;
};

inline JtcDirectBC7Asset encode_jtc_direct_bc7(const PBRTexture& src, bool hasCh7, const JtcDirectBC7Config& cfg) {
    JtcDirectBC7Asset asset;
    asset.cfg = cfg;
    asset.width = src.width;
    asset.height = src.height;

    // Slightly weight Normal XY & Albedo so shading error is minimized
    std::array<float, 8> chW = {1.15f, 1.15f, 1.15f, 1.35f, 1.35f, 1.0f, 1.0f, hasCh7 ? 1.0f : 0.0f};

    int maxMips = 1;
    {
        int w0 = src.width, h0 = src.height;
        int w1 = std::max(1, w0 / cfg.plane1_div);
        int h1 = std::max(1, h0 / cfg.plane1_div);
        while ((w0 >> maxMips) >= 4 && (h0 >> maxMips) >= 4 &&
               (w1 >> maxMips) >= 1 && (h1 >> maxMips) >= 1 &&
               ((w1 >> (maxMips - 1)) > 1 || (h1 >> (maxMips - 1)) > 1)) {
            ++maxMips;
        }
    }
    asset.num_mips = maxMips;

    struct MipTarget { int w, h; std::array<std::vector<float>, 8> y; };
    std::vector<MipTarget> gt(maxMips);
    gt[0].w = src.width; gt[0].h = src.height;
    const size_t n0 = size_t(src.width) * src.height;
    for (int c = 0; c < 8; ++c) {
        gt[0].y[c].resize(n0);
        bool isNrm = (c == 3 || c == 4);
        for (size_t i = 0; i < n0; ++i) gt[0].y[c][i] = isNrm ? (src.ch[c][i] * 0.5f + 0.5f) : src.ch[c][i];
    }
    for (int m = 1; m < maxMips; ++m) {
        gt[m].w = std::max(1, gt[m - 1].w >> 1);
        gt[m].h = std::max(1, gt[m - 1].h >> 1);
        for (int c = 0; c < 8; ++c) gt[m].y[c] = box_downsample_plane(gt[m - 1].y[c], gt[m - 1].w, gt[m - 1].h, 2);
    }

    // 1. Exact full-rank 8x8 weighted KLT on Mip 0 (mean-centered)
    double mean[8]{};
    std::array<std::vector<float>, 8> centered;
    for (int c = 0; c < 8; ++c) {
        double s = 0.0;
        for (float v : gt[0].y[c]) s += v;
        mean[c] = s / double(n0);
        centered[c].resize(n0);
        for (size_t i = 0; i < n0; ++i) centered[c][i] = gt[0].y[c][i] - float(mean[c]);
    }

    // Full 8 eigenvectors:
    //   - Multi-scale (plane1_div > 1): Eckart-Young-Mirsky high-frequency-optimal KLT
    //     on (Sigma_high + 0.05 * Sigma_tot), then diagonalize Sigma_tot inside each 4D plane.
    //   - Full-res (plane1_div == 1): Sigma_tot KLT interleaved [0,2,4,6] / [1,3,5,7]
    //     so top orthogonal KLT modes never compete in the same BC7 block.
    double F[8][8]{}, W[8][8]{};
    auto jacobi_sym = [](int N, double A[8][8], double V[8][8]) {
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) V[i][j] = (i == j) ? 1.0 : 0.0;
        for (int it = 0; it < 64; ++it) {
            int p = 0, q = 1; double mx = 0.0;
            for (int i = 0; i < N; ++i)
                for (int j = i + 1; j < N; ++j)
                    if (std::abs(A[i][j]) > mx) { mx = std::abs(A[i][j]); p = i; q = j; }
            if (mx < 1e-13) break;
            double tau = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
            double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            double co = 1.0 / std::sqrt(1.0 + t * t), si = t * co;
            double app = A[p][p], aqq = A[q][q], apq = A[p][q];
            A[p][p] = app - t * apq; A[q][q] = aqq + t * apq; A[p][q] = A[q][p] = 0.0;
            for (int r = 0; r < N; ++r) {
                if (r == p || r == q) continue;
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = co * arp - si * arq;
                A[r][q] = A[q][r] = si * arp + co * arq;
            }
            for (int r = 0; r < N; ++r) {
                double vrp = V[r][p], vrq = V[r][q];
                V[r][p] = co * vrp - si * vrq;
                V[r][q] = si * vrp + co * vrq;
            }
        }
    };

    if (cfg.plane1_div == 1) {
        std::vector<std::array<float, 8>> basis;
        compute_top_k_pca(centered, chW, 8, basis);
        const int perm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
        for (int k = 0; k < 8; ++k) {
            int pk = perm[k];
            for (int r = 0; r < 8; ++r) {
                W[r][k] = basis[pk][r];
                F[k][r] = basis[pk][r] * double(chW[r] * chW[r]);
            }
        }
    } else {
        const int div = cfg.plane1_div;
        const int dw = std::max(1, src.width / div);
        const int dh = std::max(1, src.height / div);
        std::array<std::vector<float>, 8> boxLo;
        for (int c = 0; c < 8; ++c) boxLo[c] = box_downsample_plane(centered[c], src.width, src.height, div);

        double covTot[8][8]{}, covHi[8][8]{};
        for (int y = 0; y < src.height; ++y) {
            int by = std::min(dh - 1, y / div);
            for (int x = 0; x < src.width; ++x) {
                int bx = std::min(dw - 1, x / div);
                size_t p = size_t(y) * src.width + x;
                size_t bp = size_t(by) * dw + bx;
                double yt[8], yh[8];
                for (int c = 0; c < 8; ++c) {
                    yt[c] = double(centered[c][p]) * double(chW[c]);
                    yh[c] = double(centered[c][p] - boxLo[c][bp]) * double(chW[c]);
                }
                for (int i = 0; i < 8; ++i)
                    for (int j = i; j < 8; ++j) {
                        covTot[i][j] += yt[i] * yt[j];
                        covHi[i][j]  += yh[i] * yh[j];
                    }
            }
        }
        double invN = 1.0 / double(std::max<size_t>(1, n0));
        double A[8][8]{}, V[8][8]{};
        for (int i = 0; i < 8; ++i)
            for (int j = i; j < 8; ++j) {
                covTot[i][j] = covTot[j][i] = covTot[i][j] * invN;
                covHi[i][j]  = covHi[j][i]  = covHi[i][j] * invN;
                A[i][j] = A[j][i] = covHi[i][j] + 0.05 * covTot[i][j];
            }
        jacobi_sym(8, A, V);
        int ord[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        std::sort(ord, ord + 8, [&](int a, int b) { return A[a][a] > A[b][b]; });

        double U[8][8]{};
        for (int k = 0; k < 8; ++k)
            for (int r = 0; r < 8; ++r) U[r][k] = V[r][ord[k]];

        for (int plane = 0; plane < 2; ++plane) {
            int off = plane * 4;
            double S[8][8]{}, Q[8][8]{};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    double s = 0.0;
                    for (int r = 0; r < 8; ++r) {
                        double t = 0.0;
                        for (int c = 0; c < 8; ++c) t += covTot[r][c] * U[c][off + j];
                        s += U[r][off + i] * t;
                    }
                    S[i][j] = s;
                }
            jacobi_sym(4, S, Q);
            int pord[4] = {0, 1, 2, 3};
            std::sort(pord, pord + 4, [&](int a, int b) { return S[a][a] > S[b][b]; });
            for (int k = 0; k < 4; ++k)
                for (int r = 0; r < 8; ++r) {
                    double s = 0.0;
                    for (int j = 0; j < 4; ++j) s += U[r][off + j] * Q[j][pord[k]];
                    double wr = double(chW[r]);
                    W[r][off + k] = (wr > 1e-9) ? (s / wr) : 0.0;
                    F[off + k][r] = s * wr;
                }
        }
    }

    // Project Mip 0 into latent space z[0..7]
    std::array<std::vector<float>, 8> z0;
    for (int k = 0; k < 8; ++k) z0[k].resize(n0);
    for (size_t i = 0; i < n0; ++i) {
        for (int k = 0; k < 8; ++k) {
            double acc = 0.0;
            for (int r = 0; r < 8; ++r) acc += F[k][r] * double(centered[r][i]);
            z0[k][i] = float(acc);
        }
    }

    // Aliasing-free stratified jittered sampling + RD-optimal [lo, hi] per latent channel
    float lo[8]{}, hi[8]{};
    {
        int stride = 1;
        while (((src.width + stride - 1) / stride) * ((src.height + stride - 1) / stride) > 65536) stride <<= 1;
        int sampW = (src.width + stride - 1) / stride;
        int sampH = (src.height + stride - 1) / stride;
        std::vector<size_t> sampIdx;
        sampIdx.reserve(size_t(sampW) * sampH);
        for (int sy = 0; sy < sampH; ++sy) {
            int cellH = std::min(stride, src.height - sy * stride);
            for (int sx = 0; sx < sampW; ++sx) {
                int cellW = std::min(stride, src.width - sx * stride);
                uint32_t h = uint32_t(sx) * 73856093u ^ uint32_t(sy) * 19349663u ^ 0x9e3779b9u;
                h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
                int x = sx * stride + int(h % uint32_t(cellW));
                int y = sy * stride + int((h >> 16) % uint32_t(cellH));
                sampIdx.push_back(size_t(y) * src.width + x);
            }
        }
        const size_t nSamp = sampIdx.size();
        const double invN = 1.0 / double(std::max<size_t>(1, nSamp));
        std::vector<float> tmp(nSamp);
        std::vector<double> p1(nSamp + 1, 0.0), p2(nSamp + 1, 0.0);
        constexpr double alphaQ = 2.0e-5;
        constexpr double fracs[] = {0.0, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005};
        for (int k = 0; k < 8; ++k) {
            for (size_t i = 0; i < nSamp; ++i) tmp[i] = z0[k][sampIdx[i]];
            std::sort(tmp.begin(), tmp.end());
            for (size_t i = 0; i < nSamp; ++i) {
                double v = double(tmp[i]);
                p1[i + 1] = p1[i] + v;
                p2[i + 1] = p2[i] + v * v;
            }
            double bestCost = 1e300;
            float bestLo = tmp.front(), bestHi = tmp.back();
            for (double fLo : fracs) {
                size_t iLo = size_t(double(nSamp - 1) * fLo);
                double a = double(tmp[iLo]);
                double cLo = (double(iLo) * a * a - 2.0 * a * p1[iLo] + p2[iLo]) * invN;
                for (double fHi : fracs) {
                    size_t iHi = (nSamp - 1) - size_t(double(nSamp - 1) * fHi);
                    if (iHi <= iLo) continue;
                    double b = double(tmp[iHi]);
                    size_t nHi = nSamp - 1 - iHi;
                    double s1Hi = p1[nSamp] - p1[iHi + 1];
                    double s2Hi = p2[nSamp] - p2[iHi + 1];
                    double cHi = (s2Hi - 2.0 * b * s1Hi + double(nHi) * b * b) * invN;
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
        }
    }

    // Exact channel importance weights for BC7 block encoder: ||W[:,k]||_w^2 * (hi[k] - lo[k])^2
    // In normalized [0,1] BC7 space, 1 unit of quantization error on channel k produces exact weighted PBR MSE:
    float bcW0[4]{}, bcW1[4]{};
    for (int k = 0; k < 8; ++k) {
        double colNorm2 = 0.0;
        for (int r = 0; r < 8; ++r) colNorm2 += double(chW[r] * chW[r]) * W[r][k] * W[r][k];
        float span = hi[k] - lo[k];
        float wt = float(std::max(1e-6, colNorm2 * double(span) * double(span)));
        if (k < 4) bcW0[k] = wt; else bcW1[k - 4] = wt;
    }

    // Helper: encode one mip level given target gt_m and current F, lo, hi
    auto encode_mip_planes = [&](int w0, int h0,
                                 const std::array<std::vector<float>, 8>& ym,
                                 const double meanCur[8],
                                 const double Fcur[8][8],
                                 std::vector<uint8_t>& tex0, std::vector<uint8_t>& tex0b, std::vector<uint8_t>& tex1,
                                 std::array<std::vector<float>, 8>& s_decoded_1x) {
        const size_t np0 = size_t(w0) * h0;
        const int w1 = std::max(1, w0 / cfg.plane1_div);
        const int h1 = std::max(1, h0 / cfg.plane1_div);
        const size_t np1 = size_t(w1) * h1;

        // Compute normalized [0,1] latent channels u[0..7] at 1x
        std::array<std::vector<float>, 8> u;
        for (int k = 0; k < 8; ++k) u[k].resize(np0);
        float invSpan[8];
        for (int k = 0; k < 8; ++k) invSpan[k] = 1.0f / std::max(hi[k] - lo[k], 1e-6f);

        for (size_t i = 0; i < np0; ++i) {
            double cval[8];
            for (int r = 0; r < 8; ++r) cval[r] = double(ym[r][i]) - meanCur[r];
            for (int k = 0; k < 8; ++k) {
                double acc = 0.0;
                for (int r = 0; r < 8; ++r) acc += Fcur[k][r] * cval[r];
                u[k][i] = clampf((float(acc) - lo[k]) * invSpan[k], 0.0f, 1.0f);
            }
        }

        // Encode Plane 1 (L4..L7 at 1/div x)
        std::array<std::vector<float>, 4> u1_sub, s1_sub;
        for (int c = 0; c < 4; ++c) {
            u1_sub[c] = (cfg.plane1_div > 1) ? box_downsample_plane(u[4 + c], w0, h0, cfg.plane1_div) : u[4 + c];
            s1_sub[c].resize(np1);
        }
        if (cfg.plane1_bc7) {
            tex1 = encode_bc7_plane(u1_sub[0].data(), u1_sub[1].data(), u1_sub[2].data(), u1_sub[3].data(), w1, h1, bcW1);
            decode_bc7_plane(tex1.data(), w1, h1, s1_sub[0].data(), s1_sub[1].data(), s1_sub[2].data(), s1_sub[3].data());
        } else {
            tex1.resize(np1 * 4);
            for (int c = 0; c < 4; ++c)
                for (size_t i = 0; i < np1; ++i) {
                    uint8_t q = uint8_t(std::clamp(int(std::lround(u1_sub[c][i] * 255.0f)), 0, 255));
                    tex1[i * 4 + c] = q;
                    s1_sub[c][i] = q / 255.0f;
                }
        }
        for (int c = 0; c < 4; ++c) {
            s_decoded_1x[4 + c] = (cfg.plane1_div > 1) ? bilinear_upsample_plane(s1_sub[c], w1, h1, w0, h0) : s1_sub[c];
        }

        // Encode Plane 0 (L0..L3 at 1x)
        for (int c = 0; c < 4; ++c) s_decoded_1x[c].resize(np0);
        if (cfg.plane0_bc5_pair) {
            tex0  = encode_bc5_plane(u[0].data(), u[1].data(), w0, h0);
            tex0b = encode_bc5_plane(u[2].data(), u[3].data(), w0, h0);
            decode_bc5_plane(tex0.data(),  w0, h0, s_decoded_1x[0].data(), s_decoded_1x[1].data());
            decode_bc5_plane(tex0b.data(), w0, h0, s_decoded_1x[2].data(), s_decoded_1x[3].data());
        } else {
            tex0 = encode_bc7_plane(u[0].data(), u[1].data(), u[2].data(), u[3].data(), w0, h0, bcW0);
            tex0b.clear();
            decode_bc7_plane(tex0.data(), w0, h0,
                             s_decoded_1x[0].data(), s_decoded_1x[1].data(),
                             s_decoded_1x[2].data(), s_decoded_1x[3].data());
        }
    };

    // 2. Encode all mips + global closed-form 9x9 ridge regression refit of pre-baked (M0, M1, bias)
    //    directly against the actual hardware-decoded BC7 texels across Mip 0!
    asset.mips.resize(maxMips);
    asset.total_vram_bytes = 0;
    std::array<std::vector<float>, 8> s0_dec;

    for (int m = 0; m < maxMips; ++m) {
        auto& md = asset.mips[m];
        md.w0 = gt[m].w; md.h0 = gt[m].h;
        md.w1 = std::max(1, md.w0 / cfg.plane1_div);
        md.h1 = std::max(1, md.h0 / cfg.plane1_div);
        std::array<std::vector<float>, 8> s_tmp;
        encode_mip_planes(md.w0, md.h0, gt[m].y, mean, F, md.tex0, md.tex0b, md.tex1, s_tmp);
        if (m == 0) s0_dec = std::move(s_tmp);
        asset.total_vram_bytes += md.tex0.size() + md.tex0b.size() + md.tex1.size();
    }
    asset.total_vram_bytes += 512;
    asset.total_bpp = double(asset.total_vram_bytes * 8ull) / double(n0);

    // Closed-form global linear refit directly on hardware [0,1] samples s0_dec[0..7] -> gt[0].y[0..7]!
    // Automatically folds [lo, hi], compensates for BC7 quantization bias, and minimizes exact L2 error!
    const int K = 9;
    std::vector<double> G(K * K, 0.0);
    std::vector<std::vector<double>> H(8, std::vector<double>(K, 0.0));
    for (size_t p = 0; p < n0; ++p) {
        double f[9];
        for (int c = 0; c < 8; ++c) f[c] = double(s0_dec[c][p]);
        f[8] = 1.0;
        for (int i = 0; i < K; ++i) {
            double fi = f[i];
            for (int j = i; j < K; ++j) G[i * K + j] += fi * f[j];
            for (int r = 0; r < 8; ++r) H[r][i] += fi * double(gt[0].y[r][p]);
        }
    }
    for (int i = 0; i < K; ++i) {
        for (int j = i; j < K; ++j) { G[i * K + j] /= double(n0); G[j * K + i] = G[i * K + j]; }
        G[i * K + i] += 1e-6;
        for (int r = 0; r < 8; ++r) H[r][i] /= double(n0);
    }
    for (int r = 0; r < 8; ++r) {
        std::vector<double> sol;
        if (solve_linear_system(K, G, H[r], sol)) {
            for (int c = 0; c < 4; ++c) { asset.M0[r][c] = float(sol[c]); asset.M1[r][c] = float(sol[4 + c]); }
            asset.bias[r] = float(sol[8]);
        } else {
            double br = mean[r];
            for (int c = 0; c < 8; ++c) {
                double span = double(hi[c] - lo[c]);
                br += W[r][c] * double(lo[c]);
                if (c < 4) asset.M0[r][c] = float(W[r][c] * span);
                else asset.M1[r][c - 4] = float(W[r][c] * span);
            }
            asset.bias[r] = float(br);
        }
    }
    return asset;
}

inline PBRTexture decode_jtc_direct_bc7_mip(const JtcDirectBC7Asset& a, int m) {
    const auto& md = a.mips[m];
    const size_t n0 = size_t(md.w0) * md.h0;
    const size_t n1 = size_t(md.w1) * md.h1;
    std::array<std::vector<float>, 8> s;
    for (int c = 0; c < 4; ++c) s[c].resize(n0);
    if (a.cfg.plane0_bc5_pair) {
        decode_bc5_plane(md.tex0.data(),  md.w0, md.h0, s[0].data(), s[1].data());
        decode_bc5_plane(md.tex0b.data(), md.w0, md.h0, s[2].data(), s[3].data());
    } else {
        decode_bc7_plane(md.tex0.data(), md.w0, md.h0, s[0].data(), s[1].data(), s[2].data(), s[3].data());
    }
    std::array<std::vector<float>, 4> s1;
    for (int c = 0; c < 4; ++c) s1[c].resize(n1);
    if (a.cfg.plane1_bc7) {
        decode_bc7_plane(md.tex1.data(), md.w1, md.h1, s1[0].data(), s1[1].data(), s1[2].data(), s1[3].data());
    } else {
        for (int c = 0; c < 4; ++c)
            for (size_t i = 0; i < n1; ++i) s1[c][i] = md.tex1[i * 4 + c] / 255.0f;
    }
    for (int c = 0; c < 4; ++c) {
        s[4 + c] = (a.cfg.plane1_div > 1) ? bilinear_upsample_plane(s1[c], md.w1, md.h1, md.w0, md.h0) : s1[c];
    }

    PBRTexture out;
    out.resize(md.w0, md.h0);
    for (int r = 0; r < 8; ++r) {
        bool isNrm = (r == 3 || r == 4);
        for (size_t i = 0; i < n0; ++i) {
            float v = a.bias[r]
                    + a.M0[r][0] * s[0][i] + a.M0[r][1] * s[1][i] + a.M0[r][2] * s[2][i] + a.M0[r][3] * s[3][i]
                    + a.M1[r][0] * s[4][i] + a.M1[r][1] * s[5][i] + a.M1[r][2] * s[6][i] + a.M1[r][3] * s[7][i];
            v = clampf(v, 0.0f, 1.0f);
            out.ch[r][i] = isNrm ? (v * 2.0f - 1.0f) : v;
        }
    }
    return out;
}

} // namespace jtc
