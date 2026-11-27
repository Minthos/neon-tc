#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace jtc {

constexpr int NUM_PBR_CH = 8;
// Channel layout per texel:
// 0: Albedo R (sRGB [0,1])
// 1: Albedo G (sRGB [0,1])
// 2: Albedo B (sRGB [0,1])
// 3: Normal X ([-1,1])
// 4: Normal Y ([-1,1])
// 5: Roughness ([0,1])
// 6: Metalness ([0,1])
// 7: AO ([0,1])

struct PBRTexture {
    int width = 0;
    int height = 0;
    std::string name;
    // Planar layout [ch][y * width + x] for fast SIMD/PCA/mip operations
    std::array<std::vector<float>, NUM_PBR_CH> ch;

    void resize(int w, int h) {
        width = w;
        height = h;
        size_t n = size_t(w) * size_t(h);
        for (int c = 0; c < NUM_PBR_CH; ++c) {
            ch[c].assign(n, 0.0f);
        }
    }
};

struct Vec3 {
    float x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
};

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

inline Vec3 lerp3(Vec3 a, Vec3 b, float t) {
    return {lerpf(a.x, b.x, t), lerpf(a.y, b.y, t), lerpf(a.z, b.z, t)};
}

inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3 norm3(Vec3 v) {
    float l = std::sqrt(dot3(v, v));
    return l > 1e-8f ? v * (1.0f / l) : Vec3{0.0f, 0.0f, 1.0f};
}

inline float srgb_to_linear(float c) {
    c = clampf(c, 0.0f, 1.0f);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linear_to_srgb(float c) {
    c = clampf(c, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

// Fast tileable integer hash
inline uint32_t hash2d(int x, int y, uint32_t seed) {
    uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

inline float hash2df(int x, int y, uint32_t seed) {
    return float(hash2d(x, y, seed) & 0x00FFFFFFu) / float(0x01000000u);
}

// Tileable value noise with period (px, py)
inline float tile_noise(float u, float v, int px, int py, uint32_t seed) {
    float x = u * float(px);
    float y = v * float(py);
    int x0 = int(std::floor(x));
    int y0 = int(std::floor(y));
    float fx = x - float(x0);
    float fy = y - float(y0);
    float sx = fx * fx * (3.0f - 2.0f * fx);
    float sy = fy * fy * (3.0f - 2.0f * fy);
    int ix0 = ((x0 % px) + px) % px;
    int iy0 = ((y0 % py) + py) % py;
    int ix1 = (ix0 + 1) % px;
    int iy1 = (iy0 + 1) % py;
    float n00 = hash2df(ix0, iy0, seed);
    float n10 = hash2df(ix1, iy0, seed);
    float n01 = hash2df(ix0, iy1, seed);
    float n11 = hash2df(ix1, iy1, seed);
    return lerpf(lerpf(n00, n10, sx), lerpf(n01, n11, sx), sy);
}

inline float tile_fbm(float u, float v, int base_px, int base_py, int octaves, uint32_t seed, float gain = 0.5f) {
    float sum = 0.0f;
    float amp = 1.0f;
    float norm = 0.0f;
    int px = base_px;
    int py = base_py;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * tile_noise(u, v, px, py, seed + uint32_t(i) * 101u);
        norm += amp;
        amp *= gain;
        px *= 2;
        py *= 2;
    }
    return sum / norm;
}

// Tileable Worley / Cellular distance (F1 and F2-F1 edge distance)
struct WorleyRes {
    float f1;
    float edge; // f2 - f1
    uint32_t cell_id;
};

inline WorleyRes tile_worley(float u, float v, int cells, uint32_t seed) {
    float x = u * float(cells);
    float y = v * float(cells);
    int cx = int(std::floor(x));
    int cy = int(std::floor(y));
    float f1 = 1e9f, f2 = 1e9f;
    uint32_t best_id = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = cx + dx;
            int ny = cy + dy;
            int wx = ((nx % cells) + cells) % cells;
            int wy = ((ny % cells) + cells) % cells;
            float jx = hash2df(wx, wy, seed) * 0.8f + 0.1f;
            float jy = hash2df(wx, wy, seed + 777u) * 0.8f + 0.1f;
            float ddx = float(nx) + jx - x;
            float ddy = float(ny) + jy - y;
            float d = std::sqrt(ddx * ddx + ddy * ddy);
            if (d < f1) {
                f2 = f1;
                f1 = d;
                best_id = hash2d(wx, wy, seed + 333u);
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return {f1, f2 - f1, best_id};
}

inline void height_to_normals(const std::vector<float>& height, int w, int h, float strength,
                              std::vector<float>& nx_out, std::vector<float>& ny_out) {
    nx_out.resize(size_t(w) * size_t(h));
    ny_out.resize(size_t(w) * size_t(h));
    for (int y = 0; y < h; ++y) {
        int ym = (y - 1 + h) % h;
        int yp = (y + 1) % h;
        for (int x = 0; x < w; ++x) {
            int xm = (x - 1 + w) % w;
            int xp = (x + 1) % w;
            // Sobel kernel for clean tileable normals
            float tl = height[size_t(ym) * w + xm];
            float t  = height[size_t(ym) * w + x];
            float tr = height[size_t(ym) * w + xp];
            float l  = height[size_t(y)  * w + xm];
            float r  = height[size_t(y)  * w + xp];
            float bl = height[size_t(yp) * w + xm];
            float b  = height[size_t(yp) * w + x];
            float br = height[size_t(yp) * w + xp];

            float gx = (tr + 2.0f * r + br) - (tl + 2.0f * l + bl);
            float gy = (bl + 2.0f * b + br) - (tl + 2.0f * t + tr);
            Vec3 n = norm3({-gx * strength, -gy * strength, 1.0f});
            size_t idx = size_t(y) * w + x;
            nx_out[idx] = clampf(n.x, -1.0f, 1.0f);
            ny_out[idx] = clampf(n.y, -1.0f, 1.0f);
        }
    }
}

enum class MaterialType {
    BrickWall,
    BrushedMetalPanel,
    MossyCobblestone,
    WoodPlanks
};

inline std::string material_name(MaterialType t) {
    switch (t) {
        case MaterialType::BrickWall: return "brick_wall";
        case MaterialType::BrushedMetalPanel: return "metal_panel";
        case MaterialType::MossyCobblestone: return "mossy_rock";
        case MaterialType::WoodPlanks: return "wood_planks";
    }
    return "unknown";
}

inline PBRTexture generate_procedural_pbr(MaterialType type, int w, int h) {
    PBRTexture tex;
    tex.name = material_name(type);
    tex.resize(w, h);
    std::vector<float> height(size_t(w) * size_t(h), 0.0f);

    int num_threads = std::max(1, int(std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    auto worker = [&](int tid) {
        int y0 = (h * tid) / num_threads;
        int y1 = (h * (tid + 1)) / num_threads;
        for (int y = y0; y < y1; ++y) {
            float v = (float(y) + 0.5f) / float(h);
            for (int x = 0; x < w; ++x) {
                float u = (float(x) + 0.5f) / float(w);
                size_t idx = size_t(y) * w + x;

                Vec3 albedo{0.5f, 0.5f, 0.5f};
                float rough = 0.5f;
                float metal = 0.0f;
                float ao = 1.0f;
                float ht = 0.5f;

                if (type == MaterialType::BrickWall) {
                    const int cols = 8;
                    const int rows = 16;
                    float row_f = v * float(rows);
                    int row_i = int(std::floor(row_f)) % rows;
                    float stagger = (row_i & 1) ? 0.5f : 0.0f;
                    float col_f = u * float(cols) + stagger;
                    int col_i = int(std::floor(col_f)) % cols;
                    float bu = col_f - std::floor(col_f);
                    float bv = row_f - std::floor(row_f);

                    float warp_u = (tile_fbm(u, v, 16, 16, 4, 11) - 0.5f) * 0.035f;
                    float warp_v = (tile_fbm(u, v, 16, 16, 4, 29) - 0.5f) * 0.045f;
                    float eu = std::min(bu + warp_u, 1.0f - (bu + warp_u));
                    float ev = std::min(bv + warp_v, 1.0f - (bv + warp_v));

                    float mask_u = smoothstep(0.03f, 0.075f, eu);
                    float mask_v = smoothstep(0.06f, 0.14f, ev);
                    float brick_mask = mask_u * mask_v;

                    float bid1 = hash2df(col_i, row_i, 101);
                    float bid2 = hash2df(col_i, row_i, 202);
                    float grain = tile_fbm(u, v, 16, 16, 6, 303, 0.55f);
                    float micro = tile_fbm(u, v, 64, 64, 4, 404, 0.5f);
                    float mortar_grain = tile_fbm(u, v, 32, 32, 5, 505, 0.6f);

                    Vec3 brick_base{
                        clampf(0.46f + 0.16f * (bid1 - 0.5f) + 0.12f * (grain - 0.5f), 0.15f, 0.85f),
                        clampf(0.19f + 0.09f * (bid2 - 0.5f) + 0.07f * (grain - 0.5f), 0.05f, 0.55f),
                        clampf(0.13f + 0.06f * (bid1 - 0.5f) + 0.05f * (micro - 0.5f), 0.04f, 0.45f)
                    };
                    // Slight soot/moss weathering
                    float grime = smoothstep(0.55f, 0.85f, tile_fbm(u, v, 4, 4, 4, 606));
                    brick_base = lerp3(brick_base, {0.16f, 0.17f, 0.14f}, grime * 0.45f);

                    Vec3 mortar_col{
                        0.56f + 0.12f * (mortar_grain - 0.5f),
                        0.54f + 0.12f * (mortar_grain - 0.5f),
                        0.50f + 0.11f * (mortar_grain - 0.5f)
                    };

                    albedo = lerp3(mortar_col, brick_base, brick_mask);
                    rough = lerpf(0.92f - 0.08f * mortar_grain, 0.68f + 0.22f * grain - 0.1f * bid2, brick_mask);
                    metal = 0.0f;
                    ao = clampf(lerpf(0.38f + 0.2f * mortar_grain, 0.88f + 0.12f * grain, brick_mask), 0.0f, 1.0f);
                    float brick_h = 0.72f + 0.12f * (bid1 - 0.5f) + 0.18f * (grain - 0.5f) + 0.06f * (micro - 0.5f);
                    float mortar_h = 0.18f + 0.10f * mortar_grain;
                    ht = lerpf(mortar_h, brick_h, brick_mask);
                } else if (type == MaterialType::BrushedMetalPanel) {
                    // Sci-fi painted + bare brushed metal panels with rivets, scratches, rust
                    const int panels = 4;
                    float pu = u * float(panels);
                    float pv = v * float(panels);
                    int pi = int(std::floor(pu)) % panels;
                    int pj = int(std::floor(pv)) % panels;
                    float lu = pu - std::floor(pu);
                    float lv = pv - std::floor(pv);
                    float edge = std::min(std::min(lu, 1.0f - lu), std::min(lv, 1.0f - lv));
                    float seam = smoothstep(0.012f, 0.028f, edge);

                    // Corner rivets
                    float ru = std::min(std::abs(lu - 0.08f), std::abs(lu - 0.92f));
                    float rv = std::min(std::abs(lv - 0.08f), std::abs(lv - 0.92f));
                    float rdist = std::sqrt(ru * ru + rv * rv);
                    float rivet = 1.0f - smoothstep(0.020f, 0.030f, rdist);

                    // Strong anisotropic brushing streaks
                    float brush = tile_fbm(u, v, 8, 128, 5, 111, 0.55f);
                    float scratch = smoothstep(0.74f, 0.84f, tile_fbm(u, v, 32, 8, 5, 222, 0.6f));
                    float wear = tile_fbm(u, v, 8, 8, 5, 333, 0.55f);
                    float edge_wear = (1.0f - smoothstep(0.025f, 0.12f, edge)) * smoothstep(0.35f, 0.68f, wear);
                    float paint_mask = smoothstep(0.42f, 0.50f, wear - edge_wear * 0.65f - scratch * 0.5f);

                    // Panel color variation (teal-grey vs dark olive paint)
                    float pvar = hash2df(pi, pj, 444);
                    Vec3 paint_col = lerp3({0.22f, 0.31f, 0.34f}, {0.36f, 0.33f, 0.24f}, pvar);
                    // Warning stripe on one panel
                    if ((pi + pj) % 3 == 0 && lv > 0.78f && lv < 0.92f) {
                        float stripe = std::fmod((lu + lv) * 14.0f, 1.0f) < 0.5f ? 1.0f : 0.0f;
                        paint_col = lerp3({0.14f, 0.14f, 0.15f}, {0.82f, 0.64f, 0.14f}, stripe);
                    }
                    Vec3 metal_col{
                        0.68f + 0.16f * (brush - 0.5f),
                        0.70f + 0.16f * (brush - 0.5f),
                        0.73f + 0.15f * (brush - 0.5f)
                    };
                    float rust_mask = smoothstep(0.68f, 0.80f, tile_fbm(u, v, 12, 12, 5, 555)) * (1.0f - paint_mask);
                    Vec3 rust_col{0.44f, 0.20f, 0.10f};

                    Vec3 base = lerp3(metal_col, paint_col, paint_mask);
                    base = lerp3(base, rust_col, rust_mask);
                    base = lerp3(base, metal_col * 1.05f, rivet);
                    albedo = lerp3({0.07f, 0.07f, 0.08f}, base, seam);

                    metal = clampf(lerpf(0.95f * (1.0f - rust_mask), 0.05f, paint_mask), 0.0f, 1.0f);
                    metal = lerpf(0.2f, std::max(metal, rivet * 0.95f), seam);
                    rough = lerpf(0.24f + 0.18f * brush + 0.55f * rust_mask, 0.52f + 0.14f * wear, paint_mask);
                    rough = lerpf(0.85f, lerpf(rough, 0.22f, rivet), seam);
                    ao = clampf(lerpf(0.25f, 0.94f - 0.15f * rust_mask - 0.1f * (1.0f - smoothstep(0.03f, 0.05f, rdist)), seam), 0.0f, 1.0f);
                    ht = lerpf(0.10f, 0.60f + 0.06f * paint_mask + 0.05f * (brush - 0.5f) - 0.06f * scratch + 0.22f * rivet, seam);
                } else if (type == MaterialType::MossyCobblestone) {
                    float wu = u + (tile_fbm(u, v, 8, 8, 4, 71) - 0.5f) * 0.04f;
                    float wv = v + (tile_fbm(u, v, 8, 8, 4, 83) - 0.5f) * 0.04f;
                    WorleyRes w1 = tile_worley(wu, wv, 7, 91);
                    float rock_mask = smoothstep(0.04f, 0.13f, w1.edge);

                    float cid1 = float(w1.cell_id & 0xFFu) / 255.0f;
                    float cid2 = float((w1.cell_id >> 8) & 0xFFu) / 255.0f;
                    float macro = tile_fbm(u, v, 8, 8, 6, 105, 0.55f);
                    float detail = tile_fbm(u, v, 32, 32, 5, 209, 0.55f);

                    float moss_n = tile_fbm(u, v, 6, 6, 5, 311, 0.55f);
                    float moss_mask = smoothstep(0.46f, 0.64f, moss_n + (1.0f - rock_mask) * 0.45f);

                    Vec3 stone_col{
                        clampf(0.36f + 0.16f * (cid1 - 0.5f) + 0.14f * (macro - 0.5f) + 0.08f * (detail - 0.5f), 0.08f, 0.85f),
                        clampf(0.35f + 0.14f * (cid2 - 0.5f) + 0.12f * (macro - 0.5f) + 0.07f * (detail - 0.5f), 0.08f, 0.85f),
                        clampf(0.32f + 0.12f * (cid1 - 0.5f) + 0.10f * (macro - 0.5f), 0.08f, 0.85f)
                    };
                    Vec3 dirt_col{0.20f + 0.08f * detail, 0.16f + 0.06f * detail, 0.11f + 0.05f * detail};
                    Vec3 moss_col{0.18f + 0.10f * detail, 0.34f + 0.16f * moss_n, 0.11f + 0.06f * detail};

                    Vec3 base = lerp3(dirt_col, stone_col, rock_mask);
                    albedo = lerp3(base, moss_col, moss_mask);
                    rough = lerpf(lerpf(0.92f, 0.55f + 0.30f * detail, rock_mask), 0.88f + 0.08f * detail, moss_mask);
                    metal = 0.0f;
                    ao = clampf(lerpf(0.28f, 0.90f - 0.18f * w1.f1, rock_mask) * (1.0f - 0.15f * moss_mask), 0.0f, 1.0f);
                    float stone_h = (0.85f - 0.45f * w1.f1) * rock_mask + 0.16f * (macro - 0.5f) + 0.08f * detail;
                    ht = lerpf(stone_h, 0.35f + 0.15f * detail, moss_mask * (1.0f - rock_mask * 0.7f));
                } else { // WoodPlanks
                    const int planks = 6;
                    float pu = u * float(planks);
                    int pi = int(std::floor(pu)) % planks;
                    float lu = pu - std::floor(pu);
                    // Vertical butt joint staggered per plank
                    float butt_off = hash2df(pi, 0, 501);
                    float pv = std::fmod(v + butt_off, 1.0f);
                    float edge_u = std::min(lu, 1.0f - lu);
                    float edge_v = std::min(pv, 1.0f - pv);
                    float seam = smoothstep(0.015f, 0.04f, edge_u) * smoothstep(0.004f, 0.012f, edge_v);

                    float p_seed = hash2df(pi, 1, 601);
                    float p_hue = hash2df(pi, 2, 701);
                    // Elongated wood rings + knots
                    float warp = tile_fbm(u + p_seed, v, 8, 2, 5, 801, 0.55f);
                    float rings = std::sin((lu * 10.0f + warp * 14.0f + p_seed * 6.28f) * 3.14159f) * 0.5f + 0.5f;
                    float fine_grain = tile_fbm(u, v, 64, 8, 5, 901, 0.55f);
                    float knot_u = lu - 0.5f;
                    float knot_v = std::fmod(v * 2.0f + p_seed, 1.0f) - 0.5f;
                    float knot_d = std::sqrt(knot_u * knot_u * 4.0f + knot_v * knot_v * 0.8f);
                    float knot = 1.0f - smoothstep(0.10f, 0.24f, knot_d);

                    Vec3 light_wood{0.58f + 0.12f * (p_hue - 0.5f), 0.39f + 0.08f * (p_hue - 0.5f), 0.22f + 0.05f * (p_hue - 0.5f)};
                    Vec3 dark_wood{0.31f + 0.07f * (p_hue - 0.5f), 0.19f + 0.05f * (p_hue - 0.5f), 0.10f + 0.03f * (p_hue - 0.5f)};
                    Vec3 wood_col = lerp3(dark_wood, light_wood, rings * 0.7f + fine_grain * 0.3f);
                    wood_col = lerp3(wood_col, {0.16f, 0.09f, 0.05f}, knot * 0.85f);

                    albedo = lerp3({0.06f, 0.04f, 0.03f}, wood_col, seam);
                    rough = lerpf(0.92f, clampf(0.42f + 0.32f * (1.0f - rings) + 0.15f * fine_grain + 0.2f * knot, 0.15f, 0.95f), seam);
                    metal = 0.0f;
                    ao = clampf(lerpf(0.22f, 0.88f + 0.12f * rings - 0.2f * knot, seam), 0.0f, 1.0f);
                    ht = lerpf(0.10f, 0.62f + 0.12f * rings + 0.10f * (fine_grain - 0.5f) - 0.18f * knot, seam);
                }

                tex.ch[0][idx] = clampf(albedo.x, 0.0f, 1.0f);
                tex.ch[1][idx] = clampf(albedo.y, 0.0f, 1.0f);
                tex.ch[2][idx] = clampf(albedo.z, 0.0f, 1.0f);
                tex.ch[5][idx] = clampf(rough, 0.04f, 1.0f);
                tex.ch[6][idx] = clampf(metal, 0.0f, 1.0f);
                tex.ch[7][idx] = clampf(ao, 0.0f, 1.0f);
                height[idx] = ht;
            }
        }
    };

    for (int t = 0; t < num_threads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();

    float strength = (type == MaterialType::MossyCobblestone) ? 2.6f :
                     (type == MaterialType::BrickWall) ? 2.2f :
                     (type == MaterialType::BrushedMetalPanel) ? 1.8f : 1.5f;
    height_to_normals(height, w, h, strength, tex.ch[3], tex.ch[4]);
    return tex;
}

// Downsample PBR texture by 2x (box filter; normals renormalized)
inline PBRTexture downsample_pbr(const PBRTexture& src) {
    PBRTexture dst;
    dst.name = src.name;
    int w = std::max(1, src.width / 2);
    int h = std::max(1, src.height / 2);
    dst.resize(w, h);
    for (int y = 0; y < h; ++y) {
        int y0 = y * 2;
        int y1 = std::min(y0 + 1, src.height - 1);
        for (int x = 0; x < w; ++x) {
            int x0 = x * 2;
            int x1 = std::min(x0 + 1, src.width - 1);
            size_t i00 = size_t(y0) * src.width + x0;
            size_t i10 = size_t(y0) * src.width + x1;
            size_t i01 = size_t(y1) * src.width + x0;
            size_t i11 = size_t(y1) * src.width + x1;
            size_t di = size_t(y) * w + x;
            for (int c = 0; c < NUM_PBR_CH; ++c) {
                dst.ch[c][di] = 0.25f * (src.ch[c][i00] + src.ch[c][i10] + src.ch[c][i01] + src.ch[c][i11]);
            }
        }
    }
    return dst;
}

// Cook-Torrance GGX PBR shader evaluation under 2 directional lights + hemisphere ambient
inline Vec3 eval_pbr_lit(const PBRTexture& tex, size_t idx) {
    Vec3 albedo{
        srgb_to_linear(tex.ch[0][idx]),
        srgb_to_linear(tex.ch[1][idx]),
        srgb_to_linear(tex.ch[2][idx])
    };
    float nx = clampf(tex.ch[3][idx], -1.0f, 1.0f);
    float ny = clampf(tex.ch[4][idx], -1.0f, 1.0f);
    float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
    Vec3 N = norm3({nx, ny, nz});
    float rough = clampf(tex.ch[5][idx], 0.04f, 1.0f);
    float metal = clampf(tex.ch[6][idx], 0.0f, 1.0f);
    float ao = clampf(tex.ch[7][idx], 0.0f, 1.0f);

    Vec3 V = norm3({0.25f, 0.35f, 0.90f});
    Vec3 F0 = lerp3({0.04f, 0.04f, 0.04f}, albedo, metal);
    float a = rough * rough;
    float a2 = a * a;
    float NdotV = std::max(dot3(N, V), 0.001f);

    auto add_light = [&](Vec3 L, Vec3 rad) -> Vec3 {
        L = norm3(L);
        float NdotL = std::max(dot3(N, L), 0.0f);
        if (NdotL <= 0.0f) return {0.0f, 0.0f, 0.0f};
        Vec3 H = norm3(V + L);
        float NdotH = std::max(dot3(N, H), 0.0f);
        float HdotV = std::max(dot3(H, V), 0.0f);

        float denom = (NdotH * NdotH * (a2 - 1.0f) + 1.0f);
        float D = a2 / (3.14159265f * denom * denom + 1e-6f);

        float k = (rough + 1.0f) * (rough + 1.0f) / 8.0f;
        float Gv = NdotV / (NdotV * (1.0f - k) + k);
        float Gl = NdotL / (NdotL * (1.0f - k) + k);
        float G = Gv * Gl;

        float fres = std::pow(1.0f - HdotV, 5.0f);
        Vec3 F{F0.x + (1.0f - F0.x) * fres, F0.y + (1.0f - F0.y) * fres, F0.z + (1.0f - F0.z) * fres};

        Vec3 spec = F * (D * G / (4.0f * NdotV * NdotL + 1e-5f));
        Vec3 kD{(1.0f - F.x) * (1.0f - metal), (1.0f - F.y) * (1.0f - metal), (1.0f - F.z) * (1.0f - metal)};
        Vec3 diff = (kD * albedo) * (1.0f / 3.14159265f);
        return (diff + spec) * rad * NdotL;
    };

    Vec3 lo = add_light({0.6f, 0.5f, 0.65f}, {2.6f, 2.45f, 2.2f})
            + add_light({-0.7f, -0.3f, 0.55f}, {0.75f, 0.90f, 1.25f});
    Vec3 amb = (albedo * (1.0f - metal) * 0.16f + F0 * (0.12f * (1.0f - rough))) * ao;
    Vec3 col = lo + amb;
    // ACES-like filmic tonemap + sRGB
    auto tm = [](float x) {
        x = std::max(0.0f, x);
        return linear_to_srgb((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
    };
    return {tm(col.x), tm(col.y), tm(col.z)};
}

struct QualityMetrics {
    double albedo_psnr = 0.0;
    double normal_psnr = 0.0;
    double normal_deg_mean = 0.0;
    double normal_deg_p95 = 0.0;
    double orm_psnr = 0.0;
    double lit_pbr_psnr = 0.0;
    double all_psnr = 0.0;
};

inline QualityMetrics evaluate_quality(const PBRTexture& ref, const PBRTexture& test) {
    size_t n = size_t(ref.width) * size_t(ref.height);
    double mse_albedo = 0.0;
    double mse_normal = 0.0;
    double mse_orm = 0.0;
    double mse_lit = 0.0;
    double deg_sum = 0.0;
    std::vector<float> degs(n);

    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            double d = double(clampf(test.ch[c][i], 0.0f, 1.0f)) - double(ref.ch[c][i]);
            mse_albedo += d * d;
        }
        // Normal in [0,1] normalized scale (so PSNR uses peak=1.0 like 8-bit normal maps)
        float rnx = ref.ch[3][i], rny = ref.ch[4][i];
        float rnz = std::sqrt(std::max(0.0f, 1.0f - rnx * rnx - rny * rny));
        float tnx = clampf(test.ch[3][i], -1.0f, 1.0f);
        float tny = clampf(test.ch[4][i], -1.0f, 1.0f);
        float tnz = std::sqrt(std::max(0.0f, 1.0f - tnx * tnx - tny * tny));
        Vec3 rn = norm3({rnx, rny, rnz});
        Vec3 tn = norm3({tnx, tny, tnz});
        double dx = 0.5 * (double(tn.x) - double(rn.x));
        double dy = 0.5 * (double(tn.y) - double(rn.y));
        mse_normal += dx * dx + dy * dy;
        float cos_a = clampf(dot3(rn, tn), -1.0f, 1.0f);
        float ang = std::acos(cos_a) * (180.0f / 3.14159265f);
        degs[i] = ang;
        deg_sum += double(ang);

        for (int c = 5; c < 8; ++c) {
            double d = double(clampf(test.ch[c][i], 0.0f, 1.0f)) - double(ref.ch[c][i]);
            mse_orm += d * d;
        }

        Vec3 rl = eval_pbr_lit(ref, i);
        Vec3 tl = eval_pbr_lit(test, i);
        double dr = double(tl.x) - double(rl.x);
        double dg = double(tl.y) - double(rl.y);
        double db = double(tl.z) - double(rl.z);
        mse_lit += dr * dr + dg * dg + db * db;
    }

    auto psnr = [](double mse) {
        if (mse <= 1e-12) return 99.0;
        return 10.0 * std::log10(1.0 / mse);
    };

    mse_albedo /= double(n * 3);
    mse_normal /= double(n * 2);
    mse_orm /= double(n * 3);
    mse_lit /= double(n * 3);
    double mse_all = (mse_albedo * 3.0 + mse_normal * 2.0 + mse_orm * 3.0) / 8.0;

    std::nth_element(degs.begin(), degs.begin() + size_t(n * 0.95), degs.end());

    QualityMetrics m;
    m.albedo_psnr = psnr(mse_albedo);
    m.normal_psnr = psnr(mse_normal);
    m.normal_deg_mean = deg_sum / double(n);
    m.normal_deg_p95 = degs[size_t(n * 0.95)];
    m.orm_psnr = psnr(mse_orm);
    m.lit_pbr_psnr = psnr(mse_lit);
    m.all_psnr = psnr(mse_all);
    return m;
}

// Save simple RGB PPM (easy for Python Pillow to load and compose into high-res comparison PNGs)
inline void save_ppm(const std::string& path, int w, int h, const std::vector<uint8_t>& rgb) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
}

inline void save_pbr_preview_ppms(const PBRTexture& tex, const std::string& prefix) {
    size_t n = size_t(tex.width) * size_t(tex.height);
    std::vector<uint8_t> alb(n * 3), nrm(n * 3), orm(n * 3), lit(n * 3);
    for (size_t i = 0; i < n; ++i) {
        alb[i * 3 + 0] = uint8_t(clampf(tex.ch[0][i], 0.0f, 1.0f) * 255.0f + 0.5f);
        alb[i * 3 + 1] = uint8_t(clampf(tex.ch[1][i], 0.0f, 1.0f) * 255.0f + 0.5f);
        alb[i * 3 + 2] = uint8_t(clampf(tex.ch[2][i], 0.0f, 1.0f) * 255.0f + 0.5f);

        float nx = clampf(tex.ch[3][i], -1.0f, 1.0f);
        float ny = clampf(tex.ch[4][i], -1.0f, 1.0f);
        float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
        nrm[i * 3 + 0] = uint8_t((nx * 0.5f + 0.5f) * 255.0f + 0.5f);
        nrm[i * 3 + 1] = uint8_t((ny * 0.5f + 0.5f) * 255.0f + 0.5f);
        nrm[i * 3 + 2] = uint8_t((nz * 0.5f + 0.5f) * 255.0f + 0.5f);

        orm[i * 3 + 0] = uint8_t(clampf(tex.ch[7][i], 0.0f, 1.0f) * 255.0f + 0.5f); // AO -> R
        orm[i * 3 + 1] = uint8_t(clampf(tex.ch[5][i], 0.0f, 1.0f) * 255.0f + 0.5f); // Rough -> G
        orm[i * 3 + 2] = uint8_t(clampf(tex.ch[6][i], 0.0f, 1.0f) * 255.0f + 0.5f); // Metal -> B

        Vec3 l = eval_pbr_lit(tex, i);
        lit[i * 3 + 0] = uint8_t(clampf(l.x, 0.0f, 1.0f) * 255.0f + 0.5f);
        lit[i * 3 + 1] = uint8_t(clampf(l.y, 0.0f, 1.0f) * 255.0f + 0.5f);
        lit[i * 3 + 2] = uint8_t(clampf(l.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    }
    save_ppm(prefix + "_albedo.ppm", tex.width, tex.height, alb);
    save_ppm(prefix + "_normal.ppm", tex.width, tex.height, nrm);
    save_ppm(prefix + "_orm.ppm", tex.width, tex.height, orm);
    save_ppm(prefix + "_lit.ppm", tex.width, tex.height, lit);
}

} // namespace jtc
