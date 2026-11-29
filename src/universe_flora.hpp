#pragma once
// =============================================================================
// universe_flora.hpp — Parametric 3D Procedural Terrain, Mineral Boulders,
//                      Trees (6 archetypes), Flowers (4 archetypes), and
//                      Other Plants (6 archetypes: ferns, grasses, cacti,
//                      agave, mushrooms, crystal spires)
// =============================================================================

#include "universe_genomes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace univ {

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(Vec3 o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3 v) { return std::sqrt(dot3(v, v)); }
inline Vec3 norm3(Vec3 v) {
    float l = len3(v);
    return (l > 1e-6f) ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 1, 0};
}

// Unified 48-byte vertex for terrain, rocks/ores, bark, stems, foliage, flowers, & liquid
struct UnivVert {
    float pos[3];
    float nrm[3];
    float uv[2];
    float extra[4]; // [matSlot, shadeMode, emissiveBoost, auxTintOrSeed]
};
static_assert(sizeof(UnivVert) == 48, "UnivVert must be 48 bytes");

// Shade modes:
//   0 = Parametric Terrain (4-material slope/altitude/noise blend w/ hex-tiling)
//   1 = 3D Biplanar Rock / Mineral Ore (uses matSlot + crystal sparkle / ore metallic)
//   2 = Solid Botanical / Bark / Stem / Mushroom / Cactus / Crystal (uses matSlot UV)
//   3 = Alpha-Cutout Foliage / Flower Blossom / Fern Frond (double-sided + backlit translucency)
//   4 = Liquid Sea / Molten Lava Plane

struct MeshData {
    std::vector<UnivVert> opaqueVerts;
    std::vector<uint32_t> opaqueIdx;
    std::vector<UnivVert> cutoutVerts;
    std::vector<uint32_t> cutoutIdx;

    uint32_t add_vert(bool cutout, Vec3 p, Vec3 n, float u, float v,
                      float matSlot, float mode, float emiss = 0.0f, float aux = 0.0f) {
        auto& vs = cutout ? cutoutVerts : opaqueVerts;
        uint32_t id = uint32_t(vs.size());
        vs.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}, {u, v}, {matSlot, mode, emiss, aux}});
        return id;
    }
    void add_tri(bool cutout, uint32_t a, uint32_t b, uint32_t c) {
        auto& ix = cutout ? cutoutIdx : opaqueIdx;
        ix.push_back(a); ix.push_back(b); ix.push_back(c);
    }
    void add_quad(bool cutout, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        add_tri(cutout, a, b, c);
        add_tri(cutout, a, c, d);
    }
};

// -----------------------------------------------------------------------------
// Fast Deterministic CPU 2D Value/Simplex-Like fBm + Craters for Planet Height
// -----------------------------------------------------------------------------
inline float hash21_cpu(int ix, int iz, uint32_t seed) {
    uint32_t h = uint32_t(ix) * 374761393u + uint32_t(iz) * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0xFFFFu) / 65535.0f;
}

inline float vnoise2_cpu(float x, float z, uint32_t seed) {
    int ix = int(std::floor(x)), iz = int(std::floor(z));
    float fx = x - float(ix), fz = z - float(iz);
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    float a = hash21_cpu(ix, iz, seed);
    float b = hash21_cpu(ix + 1, iz, seed);
    float c = hash21_cpu(ix, iz + 1, seed);
    float d = hash21_cpu(ix + 1, iz + 1, seed);
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uz;
}

inline float fbm2_cpu(float x, float z, int oct, uint32_t seed) {
    float v = 0.0f, a = 0.5f, norm = 0.0f;
    for (int i = 0; i < oct; ++i) {
        v += a * vnoise2_cpu(x, z, seed + uint32_t(i) * 31u);
        norm += a;
        x *= 2.03f; z *= 2.03f; a *= 0.5f;
    }
    return v / std::max(norm, 1e-5f);
}

inline float eval_planet_height(const PlanetGenome& g, float wx, float wz) {
    uint32_t s = uint32_t(g.seed ^ (g.seed >> 32));
    float f = g.terrainFreq;
    float baseN = fbm2_cpu(wx * f, wz * f, 5, s + 11u) * 2.0f - 1.0f;
    float ridgeN = 1.0f - std::fabs(fbm2_cpu(wx * f * 1.35f + 19.3f, wz * f * 1.35f - 7.1f, 4, s + 73u) * 2.0f - 1.0f);
    ridgeN = ridgeN * ridgeN;

    // Scenic bowl/valley composition: foreground meadow/shore around (0, 0), dramatic peaks behind (z < -35)
    float distCenter = std::sqrt(wx * wx + (wz + 8.0f) * (wz + 8.0f));
    float backMountain = std::clamp((-wz - 22.0f) / 72.0f, 0.0f, 1.35f);
    float sideHills = std::clamp((std::fabs(wx) - 24.0f) / 55.0f, 0.0f, 1.0f);

    float h = (baseN * 0.45f + (ridgeN - 0.35f) * g.ridgeWeight) * g.terrainAmp * (0.28f + 0.85f * backMountain + 0.45f * sideHills);
    h += backMountain * backMountain * g.terrainAmp * 1.25f;

    // Mesa / Canyon terracing for Arid Mesa worlds
    if (g.terraceSteps > 0.5f && h > 2.5f) {
        float stepH = g.terrainAmp / g.terraceSteps;
        float q = h / stepH;
        float fl = std::floor(q);
        float fr = q - fl;
        float smoothFr = fr * fr * (3.0f - 2.0f * fr);
        h = (fl + std::pow(smoothFr, 3.0f)) * stepH;
    }

    // Impact craters (bowl + raised rim)
    if (g.craterWeight > 0.02f) {
        static const float kCraters[5][4] = {
            {-22.0f, -26.0f, 14.0f, 1.0f},
            { 24.0f, -34.0f, 18.0f, 1.15f},
            {  5.0f, -52.0f, 22.0f, 1.3f},
            {-14.0f,   8.0f,  8.5f, 0.65f},
            { 18.0f,  -4.0f,  9.5f, 0.72f},
        };
        for (int c = 0; c < 5; ++c) {
            float dx = wx - kCraters[c][0], dz = wz - kCraters[c][1];
            float rn = std::sqrt(dx * dx + dz * dz) / kCraters[c][2];
            if (rn < 1.55f) {
                float bowl = (rn < 1.0f) ? (-1.0f + rn * rn) : 0.0f;
                float rim  = 0.38f * std::exp(-std::pow((rn - 1.02f) / 0.18f, 2.0f));
                h += (bowl + rim) * 5.8f * g.craterWeight * kCraters[c][3];
            }
        }
    }

    // Optional scenic water/lava basin off to the right-foreground so liquid reflects sky & flora!
    if (g.hasLiquid) {
        float dx = (wx - 16.0f) / 24.0f;
        float dz = (wz + 14.0f) / 19.0f;
        float d2 = dx * dx + dz * dz;
        if (d2 < 1.8f) {
            float dip = std::exp(-d2 * 1.9f);
            h -= dip * 6.8f;
        }
    }

    // Keep foreground camera pad gently walkable
    float padMask = std::exp(-(distCenter * distCenter) / (18.0f * 18.0f));
    h = h * (1.0f - 0.52f * padMask) + 0.5f * padMask;
    return h;
}

inline Vec3 eval_planet_normal(const PlanetGenome& g, float wx, float wz) {
    const float eps = 0.35f;
    float hL = eval_planet_height(g, wx - eps, wz);
    float hR = eval_planet_height(g, wx + eps, wz);
    float hD = eval_planet_height(g, wx, wz - eps);
    float hU = eval_planet_height(g, wx, wz + eps);
    return norm3({hL - hR, 2.0f * eps, hD - hU});
}

// -----------------------------------------------------------------------------
// Build Terrain Mesh + Optional Liquid / Lava Plane
// -----------------------------------------------------------------------------
inline void build_planet_terrain(const PlanetGenome& g, MeshData& mesh,
                                 float halfExtent = 135.0f, int gridN = 180) {
    uint32_t base = uint32_t(mesh.opaqueVerts.size());
    for (int iz = 0; iz <= gridN; ++iz) {
        float vz = float(iz) / float(gridN);
        float wz = -halfExtent + vz * (2.0f * halfExtent);
        for (int ix = 0; ix <= gridN; ++ix) {
            float vx = float(ix) / float(gridN);
            float wx = -halfExtent + vx * (2.0f * halfExtent);
            float wy = eval_planet_height(g, wx, wz);
            Vec3 n = eval_planet_normal(g, wx, wz);
            // extra: matSlot=0, shadeMode=0 (terrain), emiss=0, aux=height
            mesh.add_vert(false, {wx, wy, wz}, n, wx * 0.14f, wz * 0.14f, 0.0f, 0.0f, 0.0f, wy);
        }
    }
    int stride = gridN + 1;
    for (int iz = 0; iz < gridN; ++iz) {
        for (int ix = 0; ix < gridN; ++ix) {
            uint32_t i00 = base + uint32_t(iz * stride + ix);
            uint32_t i10 = i00 + 1;
            uint32_t i01 = i00 + uint32_t(stride);
            uint32_t i11 = i01 + 1;
            mesh.add_quad(false, i00, i01, i11, i10);
        }
    }

    if (g.hasLiquid) {
        float y = g.liquidLevel;
        float e = halfExtent * 0.95f;
        uint32_t a = mesh.add_vert(false, {-e, y, -e}, {0, 1, 0}, 0, 0, 0, 4.0f, g.liquidEmissive, g.liquidRough);
        uint32_t b = mesh.add_vert(false, { e, y, -e}, {0, 1, 0}, 1, 0, 0, 4.0f, g.liquidEmissive, g.liquidRough);
        uint32_t c = mesh.add_vert(false, { e, y,  e}, {0, 1, 0}, 1, 1, 0, 4.0f, g.liquidEmissive, g.liquidRough);
        uint32_t d = mesh.add_vert(false, {-e, y,  e}, {0, 1, 0}, 0, 1, 0, 4.0f, g.liquidEmissive, g.liquidRough);
        mesh.add_quad(false, a, d, c, b);
    }
}

// -----------------------------------------------------------------------------
// Helper: Tapered Curved Tube (Trunks, Branches, Stems, Mushroom Stalks)
// -----------------------------------------------------------------------------
inline void add_tapered_tube(MeshData& mesh, const std::vector<Vec3>& pts,
                             const std::vector<float>& radii, int radialSegs,
                             float matSlot, float shadeMode = 2.0f,
                             float emiss = 0.0f, float uvScaleV = 0.5f) {
    if (pts.size() < 2) return;
    int rings = int(pts.size());
    uint32_t base = uint32_t(mesh.opaqueVerts.size());
    float distAcc = 0.0f;

    Vec3 prevT = norm3(pts[1] - pts[0]);
    Vec3 upRef = (std::fabs(prevT.y) < 0.92f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 right = norm3(cross3(upRef, prevT));
    Vec3 fwd   = norm3(cross3(prevT, right));

    for (int r = 0; r < rings; ++r) {
        if (r > 0) distAcc += len3(pts[r] - pts[r - 1]);
        Vec3 tang = (r == 0) ? norm3(pts[1] - pts[0])
                  : ((r == rings - 1) ? norm3(pts[r] - pts[r - 1])
                                      : norm3(pts[r + 1] - pts[r - 1]));
        // Parallel-transport frame
        right = norm3(right - tang * dot3(right, tang));
        fwd   = norm3(cross3(tang, right));

        float rad = radii[r];
        for (int s = 0; s <= radialSegs; ++s) {
            float u = float(s) / float(radialSegs);
            float ang = u * 6.2831853f;
            Vec3 n = norm3(right * std::cos(ang) + fwd * std::sin(ang));
            Vec3 p = pts[r] + n * rad;
            mesh.add_vert(false, p, n, u * 2.0f, distAcc * uvScaleV, matSlot, shadeMode, emiss, 0.0f);
        }
    }
    int stride = radialSegs + 1;
    for (int r = 0; r < rings - 1; ++r) {
        for (int s = 0; s < radialSegs; ++s) {
            uint32_t i00 = base + uint32_t(r * stride + s);
            uint32_t i10 = i00 + 1;
            uint32_t i01 = i00 + uint32_t(stride);
            uint32_t i11 = i01 + 1;
            mesh.add_quad(false, i00, i10, i11, i01);
        }
    }
}

// Helper: Curved Double-Sided Botanical Card (Leaves, Fronds, Petals)
inline void add_curved_card(MeshData& mesh, Vec3 origin, Vec3 dir, Vec3 side,
                            float len, float width, float droop, float matSlot,
                            float emiss = 0.0f, int segs = 3) {
    Vec3 fwd = norm3(dir);
    Vec3 rt  = norm3(side - fwd * dot3(side, fwd));
    Vec3 up  = norm3(cross3(rt, fwd));
    uint32_t base = uint32_t(mesh.cutoutVerts.size());

    for (int i = 0; i <= segs; ++i) {
        float t = float(i) / float(segs);
        Vec3 center = origin + fwd * (t * len) + up * (std::sin(t * 3.14159f) * len * 0.14f - t * t * droop * len);
        Vec3 n = norm3(up + fwd * (0.25f * t));
        float hw = width * 0.5f;
        Vec3 pL = center - rt * hw + up * (hw * 0.12f);
        Vec3 pR = center + rt * hw + up * (hw * 0.12f);
        mesh.add_vert(true, pL, norm3(n - rt * 0.2f), 0.0f, t, matSlot, 3.0f, emiss, 0.0f);
        mesh.add_vert(true, pR, norm3(n + rt * 0.2f), 1.0f, t, matSlot, 3.0f, emiss, 0.0f);
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t i0 = base + uint32_t(i * 2);
        mesh.add_quad(true, i0, i0 + 1, i0 + 3, i0 + 2);
    }
}

// Helper: Crossed 3-Plane Lush Foliage Cluster (Zero Flat-Billboard Look!)
inline void add_foliage_cluster(MeshData& mesh, Vec3 center, float scale, float matSlot,
                                float emiss, SeedRng& rng) {
    float yaw0 = rng.range(0.0f, 6.283f);
    for (int k = 0; k < 3; ++k) {
        float a = yaw0 + float(k) * 2.0944f + rng.range(-0.25f, 0.25f);
        float tilt = rng.range(-0.35f, 0.45f);
        Vec3 fwd = norm3({std::cos(a), tilt, std::sin(a)});
        Vec3 rt  = norm3(cross3({0, 1, 0}, fwd));
        add_curved_card(mesh, center - fwd * (scale * 0.35f), fwd, rt, scale, scale * 0.92f, 0.18f, matSlot, emiss, 2);
    }
}

// Helper: Domed Umbrella Cap (Giant Fungal Tree Caps & Clustered Mushrooms!)
inline void add_mushroom_cap(MeshData& mesh, Vec3 apex, float radius, float height,
                             float matSlot, float emiss, int radSegs = 16, int rings = 6) {
    uint32_t base = uint32_t(mesh.opaqueVerts.size());
    for (int r = 0; r <= rings; ++r) {
        float fr = float(r) / float(rings); // 0 = center top, 1 = outer rim
        float rad = radius * std::sin(fr * 1.5708f);
        float yOff = height * std::cos(fr * 1.5708f) - height * 0.35f;
        for (int s = 0; s <= radSegs; ++s) {
            float a = (float(s) / float(radSegs)) * 6.2831853f;
            float ruffle = 1.0f + 0.06f * std::sin(a * 7.0f) * fr;
            Vec3 p = {apex.x + std::cos(a) * rad * ruffle, apex.y + yOff, apex.z + std::sin(a) * rad * ruffle};
            Vec3 n = norm3({std::cos(a) * fr * 0.85f, std::max(0.2f, 1.0f - fr * 0.65f), std::sin(a) * fr * 0.85f});
            float u = 0.5f + 0.48f * fr * std::cos(a);
            float v = 0.5f + 0.48f * fr * std::sin(a);
            mesh.add_vert(false, p, n, u, v, matSlot, 2.0f, emiss, 0.0f);
        }
    }
    int stride = radSegs + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < radSegs; ++s) {
            uint32_t i00 = base + uint32_t(r * stride + s);
            uint32_t i10 = i00 + 1;
            uint32_t i01 = i00 + uint32_t(stride);
            uint32_t i11 = i01 + 1;
            mesh.add_quad(false, i00, i01, i11, i10);
        }
    }
    // Underside gill cone so looking up under giant caps looks rich!
    uint32_t ctr = mesh.add_vert(false, {apex.x, apex.y - height * 0.20f, apex.z}, {0, -1, 0},
                                 0.5f, 0.5f, matSlot, 2.0f, emiss * 1.25f, 0.0f);
    for (int s = 0; s < radSegs; ++s) {
        uint32_t rim0 = base + uint32_t(rings * stride + s);
        uint32_t rim1 = rim0 + 1;
        mesh.add_tri(false, ctr, rim1, rim0);
    }
}

// -----------------------------------------------------------------------------
// 1. Fractured Mineral Boulder / Ore Outcrop (Faceted Planar-Cut Polyhedron!)
// -----------------------------------------------------------------------------
inline void build_mineral_boulder(MeshData& mesh, Vec3 worldPos, float radius,
                                  int matSlot, float emissBoost, uint64_t seed) {
    SeedRng rng(seed);
    // Generate 8 random cleavage planes to carve angular natural rock facets!
    struct Plane { Vec3 n; float d; };
    Plane planes[8];
    for (int i = 0; i < 8; ++i) {
        float th = rng.range(0.0f, 6.283f);
        float ph = rng.range(-0.45f, 1.2f);
        planes[i].n = norm3({std::cos(th) * std::cos(ph), std::sin(ph), std::sin(th) * std::cos(ph)});
        planes[i].d = rng.range(0.68f, 0.96f);
    }
    float sx = rng.range(0.85f, 1.38f), sy = rng.range(0.62f, 1.18f), sz = rng.range(0.85f, 1.35f);
    uint32_t s32 = uint32_t(seed & 0xFFFFu);

    const int rings = 10, segs = 16;
    auto evalPt = [&](float u, float v) -> Vec3 {
        float phi = v * 3.14159265f;
        float th  = u * 6.2831853f;
        Vec3 d = {std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
        float r = 1.0f;
        for (int i = 0; i < 8; ++i) {
            float proj = dot3(d, planes[i].n);
            if (proj > 0.12f) r = std::min(r, planes[i].d / proj);
        }
        r *= 0.88f + 0.24f * vnoise2_cpu(d.x * 3.2f + d.z * 2.1f, d.y * 3.2f - d.x * 1.7f, s32);
        return {worldPos.x + d.x * r * radius * sx,
                worldPos.y + (d.y * r * radius * sy) + radius * sy * 0.42f,
                worldPos.z + d.z * r * radius * sz};
    };

    uint32_t base = uint32_t(mesh.opaqueVerts.size());
    std::vector<Vec3> grid((rings + 1) * (segs + 1));
    for (int r = 0; r <= rings; ++r)
        for (int s = 0; s <= segs; ++s)
            grid[r * (segs + 1) + s] = evalPt(float(s) / segs, float(r) / rings);

    for (int r = 0; r <= rings; ++r) {
        for (int s = 0; s <= segs; ++s) {
            Vec3 p = grid[r * (segs + 1) + s];
            Vec3 pR = grid[r * (segs + 1) + std::min(s + 1, segs)];
            Vec3 pL = grid[r * (segs + 1) + std::max(s - 1, 0)];
            Vec3 pU = grid[std::max(r - 1, 0) * (segs + 1) + s];
            Vec3 pD = grid[std::min(r + 1, rings) * (segs + 1) + s];
            Vec3 n = norm3(cross3(pD - pU, pR - pL));
            if (len3(n) < 0.1f) n = norm3(p - worldPos);
            mesh.add_vert(false, p, n, float(s) / segs, float(r) / rings,
                          float(matSlot), 1.0f, emissBoost, float(s32 % 100) * 0.01f);
        }
    }
    int stride = segs + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            uint32_t i00 = base + uint32_t(r * stride + s);
            mesh.add_quad(false, i00, i00 + uint32_t(stride), i00 + uint32_t(stride) + 1, i00 + 1);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Parametric 3D Procedural Tree Builder (All 6 Silhouettes!)
// -----------------------------------------------------------------------------
inline void build_procedural_tree(MeshData& mesh, const TreeGenome& g, Vec3 basePos, uint64_t instSeed) {
    SeedRng rng(instSeed ^ g.seed);
    float sc = rng.range(0.82f, 1.20f);
    float H  = g.height * sc;
    float R0 = g.trunkRadius * sc;
    float leanAng = rng.range(0.0f, 6.283f);
    Vec3 leanDir = {std::cos(leanAng), 0.0f, std::sin(leanAng)};

    // Build curved tapered trunk (with buttress root flare at bottom!)
    int trunkSegs = 8;
    std::vector<Vec3> trunkPts(trunkSegs + 1);
    std::vector<float> trunkRad(trunkSegs + 1);
    for (int i = 0; i <= trunkSegs; ++i) {
        float t = float(i) / float(trunkSegs);
        float bend = g.trunkCurve * H * (t * t * 0.55f);
        float sway = std::sin(t * 4.2f) * g.trunkCurve * 0.35f;
        trunkPts[i] = {basePos.x + leanDir.x * (bend + sway),
                       basePos.y - 0.35f + t * (H + 0.35f),
                       basePos.z + leanDir.z * (bend + sway)};
        float flare = (i == 0) ? 1.45f : ((i == 1) ? 1.12f : 1.0f);
        float bulge = (g.archetype == TREE_BAOBAB) ? (1.0f + 0.38f * std::sin(t * 3.14159f)) : 1.0f;
        trunkRad[i] = R0 * (1.0f - (1.0f - g.trunkTaper) * t) * flare * bulge;
    }
    add_tapered_tube(mesh, trunkPts, trunkRad, 9, float(g.barkMatSlot), 2.0f, 0.0f, 0.55f);

    Vec3 topPos = trunkPts.back();

    if (g.archetype == TREE_PALM) {
        // Crown of arching pinnate palm fronds radiating from top of curved trunk!
        int nFronds = g.branchesPerTier;
        for (int i = 0; i < nFronds; ++i) {
            float a = (float(i) / float(nFronds)) * 6.2831853f + rng.range(-0.2f, 0.2f);
            float elev = (i % 2 == 0) ? 0.55f : 0.22f;
            Vec3 dir = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 side = norm3(cross3({0, 1, 0}, dir));
            add_curved_card(mesh, topPos + Vec3{0, -0.1f, 0}, dir, side,
                            g.leafCardScale * sc * rng.range(0.88f, 1.15f),
                            g.leafCardScale * sc * 0.44f, g.branchDroop * 1.45f,
                            float(g.leafMatSlot), g.biolumStrength, 4);
        }
        return;
    }

    if (g.archetype == TREE_FUNGAL_ALIEN) {
        // Giant central bioluminescent umbrella cap + 2-3 smaller side-stalk caps!
        add_mushroom_cap(mesh, topPos + Vec3{0, 0.2f, 0}, g.crownRadius * sc * 0.78f,
                         g.crownRadius * sc * 0.38f, float(g.leafMatSlot), g.biolumStrength, 18, 6);
        int subCaps = g.branchesPerTier;
        for (int i = 0; i < subCaps; ++i) {
            float t = rng.range(0.42f, 0.72f);
            int idx = std::clamp(int(t * trunkSegs), 1, trunkSegs - 1);
            Vec3 b0 = trunkPts[idx];
            float a = float(i) * (6.2831853f / float(subCaps)) + rng.range(-0.3f, 0.3f);
            float len = g.crownRadius * sc * rng.range(0.45f, 0.78f);
            Vec3 b1 = b0 + Vec3{std::cos(a) * len * 0.6f, len * 0.45f, std::sin(a) * len * 0.6f};
            Vec3 b2 = b0 + Vec3{std::cos(a) * len, len * 0.85f, std::sin(a) * len};
            add_tapered_tube(mesh, {b0, b1, b2}, {trunkRad[idx] * 0.52f, trunkRad[idx] * 0.38f, trunkRad[idx] * 0.28f},
                             7, float(g.barkMatSlot), 2.0f, 0.0f, 0.6f);
            add_mushroom_cap(mesh, b2, g.crownRadius * sc * rng.range(0.32f, 0.48f),
                             g.crownRadius * sc * 0.22f, float(g.leafMatSlot), g.biolumStrength, 14, 5);
        }
        return;
    }

    // Branching trees: DECIDUOUS, CONIFER, ACACIA, BAOBAB
    for (int tier = 0; tier < g.branchTiers; ++tier) {
        float tf = (g.branchTiers > 1) ? (float(tier) / float(g.branchTiers - 1)) : 0.5f;
        float hFrac = g.crownStartFrac + tf * (0.94f - g.crownStartFrac);
        float fIdx = hFrac * float(trunkSegs);
        int i0 = std::clamp(int(fIdx), 0, trunkSegs - 1);
        float alpha = fIdx - float(i0);
        Vec3 bOrg = trunkPts[i0] * (1.0f - alpha) + trunkPts[i0 + 1] * alpha;
        float bBaseR = trunkRad[i0] * (g.archetype == TREE_BAOBAB ? 0.32f : 0.58f);

        float tierRad = g.crownRadius * sc * (g.archetype == TREE_CONIFER ? (1.0f - 0.72f * tf)
                                            : (g.archetype == TREE_ACACIA ? (0.75f + 0.35f * tf)
                                                                          : (0.72f + 0.38f * std::sin(tf * 3.14159f))));
        for (int b = 0; b < g.branchesPerTier; ++b) {
            float a = (float(b) / float(g.branchesPerTier)) * 6.2831853f + float(tier) * 0.85f + rng.range(-0.28f, 0.28f);
            float len = tierRad * rng.range(0.78f, 1.15f);
            float rise = (g.archetype == TREE_CONIFER) ? (-len * g.branchDroop)
                       : ((g.archetype == TREE_ACACIA) ? (len * 0.48f) : (len * rng.range(0.28f, 0.58f)));
            Vec3 mid = bOrg + Vec3{std::cos(a) * len * 0.55f, rise * 0.62f, std::sin(a) * len * 0.55f};
            Vec3 tip = bOrg + Vec3{std::cos(a) * len, rise, std::sin(a) * len};
            add_tapered_tube(mesh, {bOrg, mid, tip}, {bBaseR, bBaseR * 0.62f, bBaseR * 0.24f},
                             6, float(g.barkMatSlot), 2.0f, 0.0f, 0.6f);

            // Attach lush foliage clusters along mid + tip (flat canopy pads for Acacia!)
            float cardSc = g.leafCardScale * sc * (g.archetype == TREE_CONIFER ? (1.05f - 0.42f * tf) : rng.range(0.85f, 1.18f));
            add_foliage_cluster(mesh, tip, cardSc, float(g.leafMatSlot), g.biolumStrength, rng);
            if (g.archetype == TREE_DECIDUOUS || g.archetype == TREE_CONIFER) {
                add_foliage_cluster(mesh, mid + Vec3{0, 0.25f, 0}, cardSc * 0.82f, float(g.leafMatSlot), g.biolumStrength, rng);
            }
        }
    }
    // Crown apex foliage cap
    add_foliage_cluster(mesh, topPos + Vec3{0, 0.25f, 0}, g.leafCardScale * sc * 1.05f, float(g.leafMatSlot), g.biolumStrength, rng);
}

// -----------------------------------------------------------------------------
// 3. Parametric 3D Procedural Flower Builder (All 4 Archetypes!)
// -----------------------------------------------------------------------------
inline void add_3d_blossom_head(MeshData& mesh, Vec3 center, Vec3 axis, float radius,
                                float cupDepth, float matSlot, float emiss) {
    Vec3 up = norm3(axis);
    Vec3 ref = (std::fabs(up.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 rt  = norm3(cross3(ref, up));
    Vec3 fw  = norm3(cross3(up, rt));

    // Curved 3D radial corolla disc (10 radial segments x 2 concentric rings so blossoms have real 3D cup depth!)
    const int segs = 10;
    uint32_t ctr = mesh.add_vert(true, center, up, 0.5f, 0.5f, matSlot, 3.0f, emiss, 0.0f);
    uint32_t ring1 = uint32_t(mesh.cutoutVerts.size());
    for (int s = 0; s <= segs; ++s) {
        float a = (float(s) / segs) * 6.2831853f;
        Vec3 dir = rt * std::cos(a) + fw * std::sin(a);
        Vec3 pMid = center + dir * (radius * 0.52f) + up * (radius * cupDepth * 0.42f);
        mesh.add_vert(true, pMid, norm3(up + dir * 0.2f), 0.5f + 0.25f * std::cos(a), 0.5f + 0.25f * std::sin(a),
                      matSlot, 3.0f, emiss, 0.0f);
    }
    uint32_t ring2 = uint32_t(mesh.cutoutVerts.size());
    for (int s = 0; s <= segs; ++s) {
        float a = (float(s) / segs) * 6.2831853f;
        Vec3 dir = rt * std::cos(a) + fw * std::sin(a);
        Vec3 pOut = center + dir * radius + up * (radius * cupDepth * 0.92f);
        mesh.add_vert(true, pOut, norm3(up - dir * (0.35f * cupDepth)),
                      0.5f + 0.50f * std::cos(a), 0.5f + 0.50f * std::sin(a),
                      matSlot, 3.0f, emiss, 0.0f);
    }
    for (int s = 0; s < segs; ++s) {
        mesh.add_tri(true, ctr, ring1 + uint32_t(s), ring1 + uint32_t(s + 1));
        mesh.add_quad(true, ring1 + uint32_t(s), ring2 + uint32_t(s), ring2 + uint32_t(s + 1), ring1 + uint32_t(s + 1));
    }
}

inline void build_procedural_flower(MeshData& mesh, const FlowerGenome& g, Vec3 basePos, uint64_t instSeed) {
    SeedRng rng(instSeed ^ g.seed);
    float sc = rng.range(0.85f, 1.25f);
    float H  = g.stemHeight * sc;
    float R  = g.blossomRadius * sc;
    float yaw = rng.range(0.0f, 6.283f);
    Vec3 lean = {std::cos(yaw) * 0.16f * H, 0.0f, std::sin(yaw) * 0.16f * H};

    // Main curved stem
    Vec3 p0 = basePos + Vec3{0, -0.05f, 0};
    Vec3 p1 = basePos + Vec3{lean.x * 0.35f, H * 0.52f, lean.z * 0.35f};
    Vec3 p2 = basePos + Vec3{lean.x, H, lean.z};
    add_tapered_tube(mesh, {p0, p1, p2}, {0.028f * sc, 0.022f * sc, 0.015f * sc},
                     5, float(g.leafMatSlot), 2.0f, 0.0f, 2.0f);

    // Basal leaves at foot of flower
    for (int l = 0; l < 3; ++l) {
        float la = yaw + float(l) * 2.094f + 0.4f;
        Vec3 ld = norm3({std::cos(la), 0.48f, std::sin(la)});
        Vec3 ls = norm3(cross3({0, 1, 0}, ld));
        add_curved_card(mesh, basePos + Vec3{0, 0.08f, 0}, ld, ls, R * 1.45f, R * 0.85f, 0.32f,
                        float(g.leafMatSlot), g.biolumStrength * 0.3f, 2);
    }

    if (g.archetype == FLOWER_OPEN_CUP) {
        add_3d_blossom_head(mesh, p2, norm3(Vec3{lean.x * 0.5f, 1.0f, lean.z * 0.5f}),
                            R, g.cupDepth, float(g.blossomMatSlot), g.biolumStrength);
    } else if (g.archetype == FLOWER_UMBEL) {
        for (int i = 0; i < g.blossomCount; ++i) {
            float a = yaw + float(i) * (6.2831853f / float(g.blossomCount));
            Vec3 tip = p2 + Vec3{std::cos(a) * R * 1.05f, R * 0.45f, std::sin(a) * R * 1.05f};
            add_tapered_tube(mesh, {p2, tip}, {0.014f * sc, 0.010f * sc}, 4, float(g.leafMatSlot), 2.0f, 0.0f, 2.0f);
            add_3d_blossom_head(mesh, tip, norm3(tip - p1), R * 0.85f, g.cupDepth, float(g.blossomMatSlot), g.biolumStrength);
        }
    } else if (g.archetype == FLOWER_SPIKE) {
        for (int i = 0; i < g.blossomCount; ++i) {
            float ft = 0.42f + 0.58f * (float(i) / float(std::max(1, g.blossomCount - 1)));
            Vec3 bPos = p0 * (1.0f - ft) + p2 * ft;
            float a = float(i) * 2.39996f; // golden angle phyllotaxis!
            Vec3 outD = norm3({std::cos(a), 0.35f, std::sin(a)});
            add_3d_blossom_head(mesh, bPos + outD * (R * 0.45f), outD, R * (1.05f - 0.35f * ft),
                                g.cupDepth, float(g.blossomMatSlot), g.biolumStrength);
        }
    } else {
        // FLOWER_BELL_PEND: Hanging lantern bellflowers!
        for (int i = 0; i < g.blossomCount; ++i) {
            float a = yaw + float(i) * (6.2831853f / float(g.blossomCount));
            Vec3 tip = p2 + Vec3{std::cos(a) * R * 0.85f, -R * 0.20f, std::sin(a) * R * 0.85f};
            add_tapered_tube(mesh, {p2, tip}, {0.014f * sc, 0.010f * sc}, 4, float(g.leafMatSlot), 2.0f, 0.0f, 2.0f);
            add_3d_blossom_head(mesh, tip, norm3({std::cos(a) * 0.35f, -0.92f, std::sin(a) * 0.35f}),
                                R, g.cupDepth, float(g.blossomMatSlot), g.biolumStrength);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Parametric 3D Other Plants (Ferns, Grasses, Cacti, Agave, Mushrooms, Crystals)
// -----------------------------------------------------------------------------
inline void build_procedural_plant(MeshData& mesh, const PlantGenome& g, Vec3 basePos, uint64_t instSeed) {
    SeedRng rng(instSeed ^ g.seed);
    float sc = g.scale * rng.range(0.82f, 1.22f);

    if (g.archetype == PLANT_FERN_ROSETTE || g.archetype == PLANT_GRASS_TUFT) {
        int n = g.elementCount;
        bool isGrass = (g.archetype == PLANT_GRASS_TUFT);
        for (int i = 0; i < n; ++i) {
            float a = (float(i) / float(n)) * 6.2831853f + rng.range(-0.22f, 0.22f);
            float elev = isGrass ? rng.range(0.65f, 1.15f) : rng.range(0.32f, 0.65f);
            Vec3 dir = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 side = norm3(cross3({0, 1, 0}, dir));
            float len = sc * rng.range(0.75f, 1.15f) * (isGrass ? g.heightRatio : 1.0f);
            float wid = isGrass ? (sc * 0.28f) : (sc * 0.46f);
            add_curved_card(mesh, basePos + Vec3{std::cos(a) * 0.08f, 0.02f, std::sin(a) * 0.08f},
                            dir, side, len, wid, isGrass ? 0.28f : 0.45f, float(g.matSlot), g.biolumStrength, 3);
        }
    } else if (g.archetype == PLANT_CACTUS_BARREL) {
        // Columnar ribbed saguaro cactus with 1-2 upward-curving arms!
        float H = sc * g.heightRatio;
        float R = sc * 0.24f;
        std::vector<Vec3> pts;
        std::vector<float> rads;
        for (int i = 0; i <= 6; ++i) {
            float t = float(i) / 6.0f;
            pts.push_back(basePos + Vec3{0, -0.1f + t * H, 0});
            float cap = (i == 6) ? 0.15f : ((i == 5) ? 0.85f : 1.0f);
            rads.push_back(R * (0.85f + 0.20f * std::sin(t * 3.14159f)) * cap);
        }
        add_tapered_tube(mesh, pts, rads, 10, float(g.matSlot), 2.0f, g.biolumStrength, 0.7f);
        // 2 iconic side arms
        float armYaw = rng.range(0.0f, 6.283f);
        for (int a = 0; a < 2; ++a) {
            float ang = armYaw + float(a) * 3.14159f + rng.range(-0.4f, 0.4f);
            float hStart = H * rng.range(0.36f, 0.58f);
            float outLen = R * rng.range(2.6f, 3.8f);
            Vec3 p0 = basePos + Vec3{0, hStart, 0};
            Vec3 p1 = p0 + Vec3{std::cos(ang) * outLen * 0.75f, 0.05f, std::sin(ang) * outLen * 0.75f};
            Vec3 p2 = p0 + Vec3{std::cos(ang) * outLen, outLen * 0.65f, std::sin(ang) * outLen};
            Vec3 p3 = p2 + Vec3{0, H * rng.range(0.28f, 0.42f), 0};
            add_tapered_tube(mesh, {p0, p1, p2, p3}, {R * 0.68f, R * 0.65f, R * 0.62f, R * 0.14f},
                             8, float(g.matSlot), 2.0f, g.biolumStrength, 0.7f);
        }
    } else if (g.archetype == PLANT_AGAVE_SPINE) {
        // Thick spiral rosette of fleshy pointed agave blades!
        int n = g.elementCount;
        for (int i = 0; i < n; ++i) {
            float ft = float(i) / float(n);
            float a = float(i) * 2.39996f;
            float elev = 0.25f + 0.95f * ft;
            float len = sc * (1.05f - 0.38f * ft);
            Vec3 d = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 p0 = basePos + Vec3{0, 0.05f, 0};
            Vec3 p1 = p0 + d * (len * 0.55f);
            Vec3 p2 = p0 + d * len + Vec3{0, -len * 0.12f, 0};
            add_tapered_tube(mesh, {p0, p1, p2}, {sc * 0.14f, sc * 0.10f, 0.015f},
                             5, float(g.matSlot), 2.0f, g.biolumStrength, 0.9f);
        }
    } else if (g.archetype == PLANT_MUSHROOM_CLUST) {
        int n = g.elementCount;
        for (int i = 0; i < n; ++i) {
            float a = float(i) * 2.39996f + rng.range(-0.2f, 0.2f);
            float dist = (i == 0) ? 0.0f : sc * rng.range(0.28f, 0.75f);
            float mh = sc * (i == 0 ? 1.15f : rng.range(0.45f, 0.92f));
            float mr = mh * rng.range(0.42f, 0.62f);
            Vec3 mBase = basePos + Vec3{std::cos(a) * dist, -0.05f, std::sin(a) * dist};
            Vec3 mMid  = mBase + Vec3{std::cos(a) * mh * 0.18f, mh * 0.52f, std::sin(a) * mh * 0.18f};
            Vec3 mTop  = mBase + Vec3{std::cos(a) * mh * 0.24f, mh, std::sin(a) * mh * 0.24f};
            add_tapered_tube(mesh, {mBase, mMid, mTop}, {mr * 0.22f, mr * 0.16f, mr * 0.14f},
                             7, float(g.matSlot), 2.0f, g.biolumStrength * 0.35f, 1.0f);
            add_mushroom_cap(mesh, mTop, mr, mr * 0.55f, float(g.matSlot), g.biolumStrength, 12, 4);
        }
    } else {
        // PLANT_CRYSTAL_SPIRE: Sharp hexagonal faceted crystal prism cluster!
        int n = g.elementCount;
        for (int i = 0; i < n; ++i) {
            float a = float(i) * 2.39996f;
            float tilt = (i == 0) ? 0.08f : rng.range(0.22f, 0.62f);
            float ch = sc * g.heightRatio * (i == 0 ? 1.15f : rng.range(0.48f, 0.92f));
            float cr = ch * rng.range(0.11f, 0.17f);
            Vec3 dir = norm3({std::cos(a) * std::sin(tilt), std::cos(tilt), std::sin(a) * std::sin(tilt)});
            Vec3 p0 = basePos + Vec3{std::cos(a) * sc * 0.15f, -0.25f, std::sin(a) * sc * 0.15f};
            Vec3 p1 = p0 + dir * (ch * 0.78f);
            Vec3 p2 = p0 + dir * ch;
            add_tapered_tube(mesh, {p0, p1, p2}, {cr * 1.05f, cr * 0.92f, 0.008f},
                             6, float(g.matSlot), 2.0f, g.biolumStrength, 0.8f);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Populate Complete Coherent Ecosystem for ANY PlanetGenome!
// -----------------------------------------------------------------------------
inline void populate_planet_ecosystem(const PlanetGenome& g, MeshData& mesh) {
    SeedRng rng(g.seed ^ 0xA5A5F00D12345678ull);
    build_planet_terrain(g, mesh, 135.0f, 180);

    // Keep camera sightline around (0, y, 22) looking toward (0, y, -20) clear of close blockers!
    auto valid_spot = [&](float wx, float wz, float minClearCam) -> bool {
        float h = eval_planet_height(g, wx, wz);
        if (g.hasLiquid && h < g.liquidLevel + 0.35f) return false;
        float dxC = wx - 0.0f, dzC = wz - 22.0f;
        if (dxC * dxC + dzC * dzC < minClearCam * minClearCam) return false;
        return true;
    };

    // 1. Mineral Boulders & Ore Outcrops (always present, showcase heroes in foreground + scattered across hills)
    int nBoulders = int(38.0f * g.boulderDensity);
    // Hero foreground rock + glowing/metallic ore boulder right in scenic view!
    {
        float hx1 = -5.8f, hz1 = 7.5f;
        build_mineral_boulder(mesh, {hx1, eval_planet_height(g, hx1, hz1) - 0.25f, hz1}, 1.45f, 1,
                              (g.surfaceMats[1].flags & 1u) ? 0.85f : 0.0f, rng.next_u64());
        float hx2 = 5.4f, hz2 = 9.2f;
        build_mineral_boulder(mesh, {hx2, eval_planet_height(g, hx2, hz2) - 0.20f, hz2}, 1.15f, 0,
                              0.0f, rng.next_u64());
    }
    for (int i = 0; i < nBoulders; ++i) {
        float wx = rng.range(-72.0f, 72.0f);
        float wz = rng.range(-68.0f, 24.0f);
        if (!valid_spot(wx, wz, 7.5f)) continue;
        float wy = eval_planet_height(g, wx, wz);
        int mSlot = rng.chance(0.45f) ? 1 : 0;
        float emiss = (mSlot == 1 && (g.surfaceMats[1].flags & 1u)) ? 0.85f : 0.0f;
        build_mineral_boulder(mesh, {wx, wy - 0.25f, wz}, rng.range(0.55f, 2.45f), mSlot, emiss, rng.next_u64());
    }

    // 2. Procedural Trees (framed nicely left/right & midground valley)
    if (!g.trees.empty() && g.floraDensity > 0.1f) {
        // Hero midground left & right trees so every tree silhouette shines cleanly!
        static const float kHeroTrees[6][2] = {
            {-11.5f, -3.5f}, {12.5f, -6.5f}, {-19.0f, -18.0f},
            { 20.0f, -22.0f}, {-6.5f, -24.0f}, {  6.0f, -28.0f}
        };
        for (int i = 0; i < 6; ++i) {
            float wx = kHeroTrees[i][0], wz = kHeroTrees[i][1];
            if (!valid_spot(wx, wz, 10.0f)) continue;
            const auto& tg = g.trees[size_t(i) % g.trees.size()];
            build_procedural_tree(mesh, tg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
        int nTrees = int(34.0f * g.floraDensity);
        for (int i = 0; i < nTrees; ++i) {
            float wx = rng.range(-76.0f, 76.0f);
            float wz = rng.range(-72.0f, 12.0f);
            if (!valid_spot(wx, wz, 13.0f)) continue;
            if (std::fabs(wx) < 5.0f && wz > -10.0f) continue; // keep center foreground vista open
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.72f) continue;
            const auto& tg = g.trees[rng.next_u64() % g.trees.size()];
            build_procedural_tree(mesh, tg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
    }

    // 3. Procedural Flowers (vivid foreground botanical showcase + meadow drifts!)
    if (!g.flowers.empty() && g.floraDensity > 0.1f) {
        // Foreground hero flower clusters on left & right of camera path
        for (int i = 0; i < 18; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float wx = side * rng.range(1.2f, 9.5f);
            float wz = rng.range(5.5f, 15.8f);
            if (!valid_spot(wx, wz, 4.0f)) continue;
            const auto& fg = g.flowers[size_t(i) % g.flowers.size()];
            build_procedural_flower(mesh, fg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
        int nFlw = int(65.0f * g.floraDensity);
        for (int i = 0; i < nFlw; ++i) {
            float wx = rng.range(-36.0f, 36.0f);
            float wz = rng.range(-32.0f, 16.0f);
            if (!valid_spot(wx, wz, 4.5f)) continue;
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.78f) continue;
            const auto& fg = g.flowers[rng.next_u64() % g.flowers.size()];
            build_procedural_flower(mesh, fg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
    }

    // 4. Other Plants (Ferns, Reeds, Cacti, Agave, Mushrooms, Crystal Spires)
    if (!g.plants.empty() && g.floraDensity > 0.05f) {
        // Foreground showcase specimens
        for (int i = 0; i < 12; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float wx = side * rng.range(2.6f, 11.5f);
            float wz = rng.range(2.0f, 14.5f);
            if (!valid_spot(wx, wz, 4.5f)) continue;
            const auto& pg = g.plants[size_t(i) % g.plants.size()];
            build_procedural_plant(mesh, pg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
        int nPl = int(62.0f * g.floraDensity);
        for (int i = 0; i < nPl; ++i) {
            float wx = rng.range(-52.0f, 52.0f);
            float wz = rng.range(-48.0f, 16.0f);
            if (!valid_spot(wx, wz, 5.5f)) continue;
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.70f) continue;
            const auto& pg = g.plants[rng.next_u64() % g.plants.size()];
            build_procedural_plant(mesh, pg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
    }
}

} // namespace univ
