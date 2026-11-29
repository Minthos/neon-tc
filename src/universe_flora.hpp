#pragma once
// =============================================================================
// universe_flora.hpp — Photorealistic Parametric 3D Procedural Terrain,
//                      Faceted Mineral Boulders, Recursive Volumetric Trees,
//                      3D Wildflower Clumps, Fluted Cacti, Flat-Faceted
//                      Mineral Crystals, Grass Meadows & Fungi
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

// Unified 48-byte vertex:
//   extra.x = matSlot (0..9)
//   extra.y = shadeMode:
//       0 = Parametric Terrain (height-splatted 4-mat + shoreline wetness + hex-tiling)
//       1 = 3D Biplanar Fractured Rock / Metallic Ore Boulder
//       2 = Solid Bark / Stems / Fluted Cactus / Mushroom Cap / Grass Blade
//       3 = Alpha-Cutout Foliage / Flower Blossom / Fern Frond (double-sided + SSS)
//       4 = Translucent Beer-Lambert Water / Crusted Molten Lava
//       5 = Sharp Flat-Faceted Refractive/Fresnel Mineral Crystal
//   extra.z = emissiveBoost (0 = non-emissive)
//   extra.w = vertexAO (for foliage/grass/bark/terrain height, or water depth for mode 4)
struct UnivVert {
    float pos[3];
    float nrm[3];
    float uv[2];
    float extra[4];
};
static_assert(sizeof(UnivVert) == 48, "UnivVert must be 48 bytes");

struct MeshData {
    std::vector<UnivVert> opaqueVerts;
    std::vector<uint32_t> opaqueIdx;
    std::vector<UnivVert> cutoutVerts;
    std::vector<uint32_t> cutoutIdx;

    uint32_t add_vert(bool cutout, Vec3 p, Vec3 n, float u, float v,
                      float matSlot, float mode, float emiss = 0.0f, float aoOrAux = 1.0f) {
        auto& vs = cutout ? cutoutVerts : opaqueVerts;
        uint32_t id = uint32_t(vs.size());
        vs.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}, {u, v}, {matSlot, mode, emiss, aoOrAux}});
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
// Deterministic Domain-Warped fBm + Erosion Gullies + Craters Heightfield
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
        // Rotate each octave slightly to eliminate axis-aligned grid artifacts!
        float nx = 1.62f * x - 1.22f * z;
        float nz = 1.22f * x + 1.62f * z;
        x = nx; z = nz; a *= 0.5f;
    }
    return v / std::max(norm, 1e-5f);
}

inline float ridged_fbm2_cpu(float x, float z, int oct, uint32_t seed) {
    float v = 0.0f, a = 0.5f, weight = 1.0f, norm = 0.0f;
    for (int i = 0; i < oct; ++i) {
        float n = 1.0f - std::fabs(vnoise2_cpu(x, z, seed + uint32_t(i) * 43u) * 2.0f - 1.0f);
        n = n * n * weight;
        weight = std::clamp(n * 1.8f, 0.15f, 1.0f);
        v += a * n;
        norm += a;
        float nx = 1.65f * x - 1.20f * z;
        float nz = 1.20f * x + 1.65f * z;
        x = nx; z = nz; a *= 0.5f;
    }
    return v / std::max(norm, 1e-5f);
}

inline float eval_planet_height(const PlanetGenome& g, float wx, float wz) {
    uint32_t s = uint32_t(g.seed ^ (g.seed >> 32));
    float f = g.terrainFreq;
    // Domain warp for natural folded geology & eroded valleys!
    float warpX = (fbm2_cpu(wx * f * 0.85f + 13.7f, wz * f * 0.85f - 5.2f, 3, s + 5u) - 0.5f) * 22.0f;
    float warpZ = (fbm2_cpu(wx * f * 0.85f - 9.1f,  wz * f * 0.85f + 17.4f, 3, s + 19u) - 0.5f) * 22.0f;
    float qx = wx + warpX, qz = wz + warpZ;

    float baseN  = fbm2_cpu(qx * f, qz * f, 5, s + 11u) * 2.0f - 1.0f;
    float ridgeN = ridged_fbm2_cpu(qx * f * 1.15f + 19.3f, qz * f * 1.15f - 7.1f, 5, s + 73u);
    float microN = (fbm2_cpu(wx * 0.09f, wz * 0.09f, 3, s + 131u) - 0.5f) * 0.55f;

    // Scenic National-Geographic composition: open central valley flanked by dramatic silhouetted peaks!
    float distCenter = std::sqrt(wx * wx + (wz + 8.0f) * (wz + 8.0f));
    float backDist   = std::clamp((-wz - 26.0f) / 96.0f, 0.0f, 1.35f);
    // Central valley vista opening so 35-42% of sky, clouds, rings & jagged mountain silhouettes shine through!
    float valleyNotch = 1.0f - 0.62f * std::exp(-((wx + 5.0f) * (wx + 5.0f)) / (46.0f * 46.0f));
    float sideHills   = std::clamp((std::fabs(wx) - 24.0f) / 62.0f, 0.0f, 1.15f);

    float ridgePeak = std::pow(std::clamp(ridgeN, 0.0f, 1.0f), 1.35f);
    float h = (baseN * 0.36f + (ridgePeak - 0.24f) * g.ridgeWeight * 1.45f) * g.terrainAmp
            * (0.20f + 0.85f * backDist * valleyNotch + 0.38f * sideHills);
    h += backDist * backDist * valleyNotch * g.terrainAmp * 0.72f + microN;

    // Mesa / Canyon terracing with sharp strata cliffs
    if (g.terraceSteps > 0.5f && h > 2.2f) {
        float stepH = g.terrainAmp / g.terraceSteps;
        float q = h / stepH;
        float fl = std::floor(q);
        float fr = q - fl;
        float smoothFr = fr * fr * (3.0f - 2.0f * fr);
        h = (fl + std::pow(smoothFr, 3.2f)) * stepH;
    }

    // Impact craters (sharp bowl + raised ejecta rim)
    if (g.craterWeight > 0.02f) {
        static const float kCraters[6][4] = {
            {-22.0f, -26.0f, 14.0f, 1.0f},
            { 24.0f, -34.0f, 18.0f, 1.15f},
            {  4.0f, -54.0f, 23.0f, 1.35f},
            {-13.0f,   6.0f,  8.0f, 0.65f},
            { 16.0f,  -4.0f,  9.5f, 0.72f},
            { -4.0f, -15.0f,  5.5f, 0.45f},
        };
        for (int c = 0; c < 6; ++c) {
            float dx = wx - kCraters[c][0], dz = wz - kCraters[c][1];
            float rn = std::sqrt(dx * dx + dz * dz) / kCraters[c][2];
            if (rn < 1.60f) {
                float bowl = (rn < 1.0f) ? (-1.0f + rn * rn) : 0.0f;
                float rim  = 0.40f * std::exp(-std::pow((rn - 1.02f) / 0.16f, 2.0f));
                h += (bowl + rim) * 5.8f * g.craterWeight * kCraters[c][3];
            }
        }
    }

    // Scenic water/lava cove sweeping from right-foreground into midground valley
    if (g.hasLiquid) {
        float dx = (wx - 11.5f) / 21.0f;
        float dz = (wz + 12.0f) / 18.0f;
        float d2 = dx * dx + dz * dz;
        if (d2 < 2.1f) {
            float dip = std::exp(-d2 * 1.75f);
            h -= dip * 6.5f;
        }
    }

    float padMask = std::exp(-(distCenter * distCenter) / (19.0f * 19.0f));
    h = h * (1.0f - 0.50f * padMask) + (0.4f + microN * 0.5f) * padMask;
    return h;
}

inline Vec3 eval_planet_normal(const PlanetGenome& g, float wx, float wz) {
    const float eps = 0.28f;
    float hL = eval_planet_height(g, wx - eps, wz);
    float hR = eval_planet_height(g, wx + eps, wz);
    float hD = eval_planet_height(g, wx, wz - eps);
    float hU = eval_planet_height(g, wx, wz + eps);
    return norm3({hL - hR, 2.0f * eps, hD - hU});
}

// -----------------------------------------------------------------------------
// Build High-Resolution Terrain + Depth-Aware Translucent Water / Lava Surface
// -----------------------------------------------------------------------------
inline void build_planet_terrain(const PlanetGenome& g, MeshData& mesh,
                                 float halfExtent = 145.0f, int gridN = 224) {
    uint32_t base = uint32_t(mesh.opaqueVerts.size());
    for (int iz = 0; iz <= gridN; ++iz) {
        float vz = float(iz) / float(gridN);
        float wz = -halfExtent + vz * (2.0f * halfExtent);
        for (int ix = 0; ix <= gridN; ++ix) {
            float vx = float(ix) / float(gridN);
            float wx = -halfExtent + vx * (2.0f * halfExtent);
            float wy = eval_planet_height(g, wx, wz);
            Vec3 n = eval_planet_normal(g, wx, wz);
            mesh.add_vert(false, {wx, wy, wz}, n, wx * 0.16f, wz * 0.16f, 0.0f, 0.0f, 0.0f, wy);
        }
    }
    int stride = gridN + 1;
    for (int iz = 0; iz < gridN; ++iz) {
        for (int ix = 0; ix < gridN; ++ix) {
            uint32_t i00 = base + uint32_t(iz * stride + ix);
            mesh.add_quad(false, i00, i00 + uint32_t(stride), i00 + uint32_t(stride) + 1, i00 + 1);
        }
    }

    // Subdivided water/lava mesh storing exact local water depth in extra.w for Beer-Lambert shore absorption & foam!
    if (g.hasLiquid) {
        int wN = 72;
        float e = halfExtent * 0.92f;
        uint32_t wb = uint32_t(mesh.opaqueVerts.size());
        for (int iz = 0; iz <= wN; ++iz) {
            float wz = -e + (float(iz) / wN) * (2.0f * e);
            for (int ix = 0; ix <= wN; ++ix) {
                float wx = -e + (float(ix) / wN) * (2.0f * e);
                float bedH = eval_planet_height(g, wx, wz);
                float depth = std::max(0.0f, g.liquidLevel - bedH);
                mesh.add_vert(false, {wx, g.liquidLevel, wz}, {0, 1, 0},
                              wx * 0.08f, wz * 0.08f, 0.0f, 4.0f, g.liquidEmissive, depth);
            }
        }
        int ws = wN + 1;
        for (int iz = 0; iz < wN; ++iz) {
            for (int ix = 0; ix < wN; ++ix) {
                uint32_t i00 = wb + uint32_t(iz * ws + ix);
                mesh.add_quad(false, i00, i00 + uint32_t(ws), i00 + uint32_t(ws) + 1, i00 + 1);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Helper: Organic Tapered Tube (Optional 3D Fluting for Sculptural Cacti!)
// -----------------------------------------------------------------------------
inline void add_tapered_tube(MeshData& mesh, const std::vector<Vec3>& pts,
                             const std::vector<float>& radii, int radialSegs,
                             float matSlot, float shadeMode = 2.0f,
                             float emiss = 0.0f, float uvScaleV = 0.5f,
                             int fluteRibs = 0, float fluteAmp = 0.0f,
                             float aoBase = 0.72f, float aoTop = 1.0f) {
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
        float fr = float(r) / float(rings - 1);
        float ao = aoBase + (aoTop - aoBase) * fr;
        Vec3 tang = (r == 0) ? norm3(pts[1] - pts[0])
                  : ((r == rings - 1) ? norm3(pts[r] - pts[r - 1])
                                      : norm3(pts[r + 1] - pts[r - 1]));
        right = norm3(right - tang * dot3(right, tang));
        fwd   = norm3(cross3(tang, right));

        float rad0 = radii[r];
        for (int s = 0; s <= radialSegs; ++s) {
            float u = float(s) / float(radialSegs);
            float ang = u * 6.2831853f;
            float flute = (fluteRibs > 0) ? (1.0f + fluteAmp * std::cos(ang * float(fluteRibs))) : 1.0f;
            float fluteDeriv = (fluteRibs > 0) ? (-fluteAmp * float(fluteRibs) * std::sin(ang * float(fluteRibs))) : 0.0f;
            Vec3 radial = right * std::cos(ang) + fwd * std::sin(ang);
            Vec3 tangAng = fwd * std::cos(ang) - right * std::sin(ang);
            Vec3 n = norm3(radial - tangAng * (fluteDeriv * 0.35f));
            Vec3 p = pts[r] + radial * (rad0 * flute);
            // Crevice darkening inside cactus flutes!
            float ribAO = (fluteRibs > 0) ? (0.76f + 0.24f * (0.5f + 0.5f * std::cos(ang * float(fluteRibs)))) : 1.0f;
            mesh.add_vert(false, p, n, u * 2.0f, distAcc * uvScaleV, matSlot, shadeMode, emiss, ao * ribAO);
        }
    }
    int stride = radialSegs + 1;
    for (int r = 0; r < rings - 1; ++r) {
        for (int s = 0; s < radialSegs; ++s) {
            uint32_t i00 = base + uint32_t(r * stride + s);
            mesh.add_quad(false, i00, i00 + 1, i00 + uint32_t(stride) + 1, i00 + uint32_t(stride));
        }
    }
}

// Helper: Curved Double-Sided Botanical Card with Vertex AO (Sunlit Tip vs Shaded Interior!)
inline void add_curved_card(MeshData& mesh, Vec3 origin, Vec3 dir, Vec3 side,
                            float len, float width, float droop, float matSlot,
                            float emiss = 0.0f, int segs = 3,
                            float aoBase = 0.65f, float aoTip = 1.0f) {
    Vec3 fwd = norm3(dir);
    Vec3 rt  = norm3(side - fwd * dot3(side, fwd));
    Vec3 up  = norm3(cross3(rt, fwd));
    uint32_t base = uint32_t(mesh.cutoutVerts.size());

    for (int i = 0; i <= segs; ++i) {
        float t = float(i) / float(segs);
        float ao = aoBase + (aoTip - aoBase) * t;
        Vec3 center = origin + fwd * (t * len) + up * (std::sin(t * 3.14159f) * len * 0.14f - t * t * droop * len);
        Vec3 n = norm3(up + fwd * (0.28f * t));
        float hw = width * 0.5f;
        Vec3 pL = center - rt * hw + up * (hw * 0.14f);
        Vec3 pR = center + rt * hw + up * (hw * 0.14f);
        mesh.add_vert(true, pL, norm3(n - rt * 0.25f), 0.0f, t, matSlot, 3.0f, emiss, ao);
        mesh.add_vert(true, pR, norm3(n + rt * 0.25f), 1.0f, t, matSlot, 3.0f, emiss, ao);
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t i0 = base + uint32_t(i * 2);
        mesh.add_quad(true, i0, i0 + 1, i0 + 3, i0 + 2);
    }
}

// Helper: Dense Volumetric Foliage Cluster (5 overlapping cards + Spherical Crown-Depth AO!)
inline void add_foliage_cluster(MeshData& mesh, Vec3 center, Vec3 crownCenter, float crownRadius,
                                float scale, float matSlot, float emiss, SeedRng& rng, int cardCount = 5) {
    // Compute volumetric crown-depth AO: interior crown is rich dark shaded green, top/outer tips are bright!
    Vec3 rel = center - crownCenter;
    float radialFrac = std::clamp(len3(rel) / std::max(crownRadius, 0.5f), 0.0f, 1.2f);
    float upFrac = std::clamp(rel.y / std::max(crownRadius, 0.5f) * 0.5f + 0.5f, 0.0f, 1.0f);
    float baseAO = std::clamp(0.32f + 0.36f * radialFrac + 0.32f * upFrac, 0.28f, 1.0f);
    float tipAO  = std::clamp(baseAO + 0.24f, 0.45f, 1.0f);

    float yaw0 = rng.range(0.0f, 6.283f);
    for (int k = 0; k < cardCount; ++k) {
        float a = yaw0 + (float(k) / float(cardCount)) * 6.2831853f + rng.range(-0.3f, 0.3f);
        float tilt = rng.range(-0.28f, 0.52f);
        Vec3 fwd = norm3({std::cos(a), tilt, std::sin(a)});
        Vec3 rt  = norm3(cross3({0, 1, 0}, fwd));
        Vec3 jitter = {rng.range(-0.22f, 0.22f) * scale, rng.range(-0.18f, 0.18f) * scale, rng.range(-0.22f, 0.22f) * scale};
        add_curved_card(mesh, center + jitter - fwd * (scale * 0.38f), fwd, rt,
                        scale * rng.range(0.86f, 1.14f), scale * rng.range(0.82f, 1.05f),
                        0.22f, matSlot, emiss, 2, baseAO, tipAO);
    }
}

// Helper: Domed Umbrella Cap with Underside Gill AO (Giant Fungal Trees & Mushrooms!)
inline void add_mushroom_cap(MeshData& mesh, Vec3 apex, float radius, float height,
                             float matSlot, float emiss, int radSegs = 18, int rings = 6) {
    uint32_t base = uint32_t(mesh.opaqueVerts.size());
    for (int r = 0; r <= rings; ++r) {
        float fr = float(r) / float(rings);
        float rad = radius * std::sin(fr * 1.5708f);
        float yOff = height * std::cos(fr * 1.5708f) - height * 0.36f;
        float ao = 0.72f + 0.28f * (1.0f - fr * 0.4f);
        for (int s = 0; s <= radSegs; ++s) {
            float a = (float(s) / float(radSegs)) * 6.2831853f;
            float ruffle = 1.0f + 0.055f * std::sin(a * 7.0f) * fr;
            Vec3 p = {apex.x + std::cos(a) * rad * ruffle, apex.y + yOff, apex.z + std::sin(a) * rad * ruffle};
            Vec3 n = norm3({std::cos(a) * fr * 0.85f, std::max(0.22f, 1.0f - fr * 0.62f), std::sin(a) * fr * 0.85f});
            float u = 0.5f + 0.48f * fr * std::cos(a);
            float v = 0.5f + 0.48f * fr * std::sin(a);
            mesh.add_vert(false, p, n, u, v, matSlot, 2.0f, emiss, ao);
        }
    }
    int stride = radSegs + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < radSegs; ++s) {
            uint32_t i00 = base + uint32_t(r * stride + s);
            mesh.add_quad(false, i00, i00 + uint32_t(stride), i00 + uint32_t(stride) + 1, i00 + 1);
        }
    }
    uint32_t ctr = mesh.add_vert(false, {apex.x, apex.y - height * 0.24f, apex.z}, {0, -1, 0},
                                 0.5f, 0.5f, matSlot, 2.0f, emiss * 1.25f, 0.45f);
    for (int s = 0; s < radSegs; ++s) {
        uint32_t rim0 = base + uint32_t(rings * stride + s);
        mesh.add_tri(false, ctr, rim0 + 1, rim0);
    }
}

// Helper: TRUE Sharp Flat-Faceted Hexagonal Mineral Crystal Prism (mode = 5!)
inline void add_flat_crystal_prism(MeshData& mesh, Vec3 basePos, Vec3 dir,
                                   float length, float radius, float matSlot, float emiss) {
    Vec3 up = norm3(dir);
    Vec3 ref = (std::fabs(up.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 rt = norm3(cross3(ref, up));
    Vec3 fw = norm3(cross3(up, rt));

    const int sides = 6;
    Vec3 bot[6], mid[6];
    Vec3 tip = basePos + up * length;
    float shaftH = length * 0.74f;
    for (int i = 0; i < sides; ++i) {
        float a = float(i) * (6.2831853f / float(sides));
        // Slight natural asymmetry in hexagonal crystal prism faces
        float rScale = (i % 2 == 0) ? 1.0f : 0.92f;
        Vec3 rad = (rt * std::cos(a) + fw * std::sin(a)) * (radius * rScale);
        bot[i] = basePos + rad * 1.04f;
        mid[i] = basePos + up * shaftH + rad * 0.90f;
    }
    // Emit each side quad & apex triangle with TRUE FLAT FACE NORMALS!
    for (int i = 0; i < sides; ++i) {
        int j = (i + 1) % sides;
        Vec3 nSide = norm3(cross3(mid[i] - bot[i], bot[j] - bot[i]));
        if (dot3(nSide, (bot[i] + bot[j]) * 0.5f - basePos) < 0.0f) nSide = nSide * -1.0f;
        uint32_t v0 = mesh.add_vert(false, bot[i], nSide, 0.0f, 0.0f, matSlot, 5.0f, emiss, 0.65f);
        uint32_t v1 = mesh.add_vert(false, bot[j], nSide, 1.0f, 0.0f, matSlot, 5.0f, emiss, 0.65f);
        uint32_t v2 = mesh.add_vert(false, mid[j], nSide, 1.0f, 0.75f, matSlot, 5.0f, emiss, 0.95f);
        uint32_t v3 = mesh.add_vert(false, mid[i], nSide, 0.0f, 0.75f, matSlot, 5.0f, emiss, 0.95f);
        mesh.add_quad(false, v0, v1, v2, v3);

        Vec3 nTip = norm3(cross3(tip - mid[i], mid[j] - mid[i]));
        if (dot3(nTip, up) < 0.0f) nTip = nTip * -1.0f;
        uint32_t t0 = mesh.add_vert(false, mid[i], nTip, 0.0f, 0.75f, matSlot, 5.0f, emiss, 0.95f);
        uint32_t t1 = mesh.add_vert(false, mid[j], nTip, 1.0f, 0.75f, matSlot, 5.0f, emiss, 0.95f);
        uint32_t t2 = mesh.add_vert(false, tip,    nTip, 0.5f, 1.00f, matSlot, 5.0f, emiss, 1.00f);
        mesh.add_tri(false, t0, t1, t2);
    }
}

// -----------------------------------------------------------------------------
// 1. Fractured Mineral Boulder / Ore Outcrop (Sharp Cleavage Planes + Base AO!)
// -----------------------------------------------------------------------------
inline void build_mineral_boulder(MeshData& mesh, Vec3 worldPos, float radius,
                                  int matSlot, float emissBoost, uint64_t seed) {
    SeedRng rng(seed);
    struct Plane { Vec3 n; float d; };
    Plane planes[9];
    for (int i = 0; i < 9; ++i) {
        float th = rng.range(0.0f, 6.283f);
        float ph = rng.range(-0.35f, 1.25f);
        planes[i].n = norm3({std::cos(th) * std::cos(ph), std::sin(ph), std::sin(th) * std::cos(ph)});
        planes[i].d = rng.range(0.64f, 0.94f);
    }
    float sx = rng.range(0.85f, 1.42f), sy = rng.range(0.56f, 1.08f), sz = rng.range(0.85f, 1.40f);
    uint32_t s32 = uint32_t(seed & 0xFFFFu);

    const int rings = 12, segs = 18;
    auto evalPt = [&](float u, float v) -> Vec3 {
        float phi = v * 3.14159265f;
        float th  = u * 6.2831853f;
        Vec3 d = {std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
        float r = 1.0f;
        for (int i = 0; i < 9; ++i) {
            float proj = dot3(d, planes[i].n);
            if (proj > 0.10f) r = std::min(r, planes[i].d / proj);
        }
        r *= 0.86f + 0.26f * vnoise2_cpu(d.x * 3.6f + d.z * 2.3f, d.y * 3.6f - d.x * 1.9f, s32);
        return {worldPos.x + d.x * r * radius * sx,
                worldPos.y + (d.y * r * radius * sy) + radius * sy * 0.38f,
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
            // Subtle ground contact AO near bottom of boulder (never crushes rock faces to flat black!)
            float groundAO = std::clamp(0.64f + 0.36f * ((p.y - worldPos.y) / std::max(radius * sy, 0.25f)), 0.60f, 1.0f);
            mesh.add_vert(false, p, n, float(s) / segs, float(r) / rings,
                          float(matSlot), 1.0f, emissBoost, groundAO);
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
// 2. Photorealistic Recursive Volumetric Tree Builder (All 6 Silhouettes!)
// -----------------------------------------------------------------------------
inline void build_procedural_tree(MeshData& mesh, const TreeGenome& g, Vec3 basePos, uint64_t instSeed) {
    SeedRng rng(instSeed ^ g.seed);
    float sc = rng.range(0.84f, 1.22f);
    float H  = g.height * sc;
    float R0 = g.trunkRadius * sc;
    float leanAng = rng.range(0.0f, 6.283f);
    Vec3 leanDir = {std::cos(leanAng), 0.0f, std::sin(leanAng)};

    // Build gnarled tapered trunk with flared buttress roots
    int trunkSegs = 9;
    std::vector<Vec3> trunkPts(trunkSegs + 1);
    std::vector<float> trunkRad(trunkSegs + 1);
    for (int i = 0; i <= trunkSegs; ++i) {
        float t = float(i) / float(trunkSegs);
        float bend = g.trunkCurve * H * (t * t * 0.52f);
        float sway = std::sin(t * 4.5f + float(instSeed & 7u)) * g.trunkCurve * 0.30f;
        trunkPts[i] = {basePos.x + leanDir.x * (bend + sway),
                       basePos.y - 0.45f + t * (H + 0.45f),
                       basePos.z + leanDir.z * (bend + sway)};
        float flare = (i == 0) ? 1.55f : ((i == 1) ? 1.18f : 1.0f);
        float bulge = (g.archetype == TREE_BAOBAB) ? (1.0f + 0.42f * std::sin(t * 3.14159f)) : 1.0f;
        trunkRad[i] = R0 * (1.0f - (1.0f - g.trunkTaper) * t) * flare * bulge;
    }
    add_tapered_tube(mesh, trunkPts, trunkRad, 10, float(g.barkMatSlot), 2.0f, 0.0f, 0.55f, 0, 0.0f, 0.52f, 0.92f);

    Vec3 topPos = trunkPts.back();
    Vec3 crownCtr = basePos + Vec3{leanDir.x * g.trunkCurve * H * 0.3f, H * 0.72f, leanDir.z * g.trunkCurve * H * 0.3f};

    if (g.archetype == TREE_PALM) {
        int nFronds = g.branchesPerTier + 3;
        for (int i = 0; i < nFronds; ++i) {
            float a = (float(i) / float(nFronds)) * 6.2831853f + rng.range(-0.18f, 0.18f);
            float elev = (i % 3 == 0) ? 0.65f : ((i % 3 == 1) ? 0.32f : 0.05f);
            Vec3 dir = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 side = norm3(cross3({0, 1, 0}, dir));
            add_curved_card(mesh, topPos + Vec3{0, -0.1f, 0}, dir, side,
                            g.leafCardScale * sc * rng.range(0.88f, 1.18f),
                            g.leafCardScale * sc * 0.46f, g.branchDroop * 1.45f,
                            float(g.leafMatSlot), g.biolumStrength, 4, 0.58f, 1.0f);
        }
        return;
    }

    if (g.archetype == TREE_FUNGAL_ALIEN) {
        add_mushroom_cap(mesh, topPos + Vec3{0, 0.2f, 0}, g.crownRadius * sc * 0.76f,
                         g.crownRadius * sc * 0.36f, float(g.leafMatSlot), g.biolumStrength, 20, 7);
        int subCaps = g.branchesPerTier;
        for (int i = 0; i < subCaps; ++i) {
            float t = rng.range(0.40f, 0.72f);
            int idx = std::clamp(int(t * trunkSegs), 1, trunkSegs - 1);
            Vec3 b0 = trunkPts[idx];
            float a = float(i) * (6.2831853f / float(subCaps)) + rng.range(-0.3f, 0.3f);
            float len = g.crownRadius * sc * rng.range(0.45f, 0.76f);
            Vec3 b1 = b0 + Vec3{std::cos(a) * len * 0.58f, len * 0.42f, std::sin(a) * len * 0.58f};
            Vec3 b2 = b0 + Vec3{std::cos(a) * len, len * 0.82f, std::sin(a) * len};
            add_tapered_tube(mesh, {b0, b1, b2}, {trunkRad[idx] * 0.50f, trunkRad[idx] * 0.36f, trunkRad[idx] * 0.25f},
                             7, float(g.barkMatSlot), 2.0f, 0.0f, 0.6f, 0, 0.0f, 0.6f, 0.9f);
            add_mushroom_cap(mesh, b2, g.crownRadius * sc * rng.range(0.32f, 0.48f),
                             g.crownRadius * sc * 0.22f, float(g.leafMatSlot), g.biolumStrength, 16, 5);
        }
        return;
    }

    if (g.archetype == TREE_CONIFER) {
        // Lush Pacific-Northwest / Alpine spruce spire: 12 dense drooping shingled bough whorls!
        int tiers = std::max(11, g.branchTiers + 5);
        for (int tier = 0; tier < tiers; ++tier) {
            float tf = float(tier) / float(tiers - 1);
            float hFrac = 0.14f + tf * 0.83f;
            float fIdx = hFrac * float(trunkSegs);
            int i0 = std::clamp(int(fIdx), 0, trunkSegs - 1);
            float alpha = fIdx - float(i0);
            Vec3 bOrg = trunkPts[i0] * (1.0f - alpha) + trunkPts[i0 + 1] * alpha;
            float tierRad = g.crownRadius * sc * (1.0f - 0.82f * std::pow(tf, 0.82f));
            int nBoughs = (tf > 0.78f) ? 5 : 8;
            for (int b = 0; b < nBoughs; ++b) {
                float a = (float(b) / float(nBoughs)) * 6.2831853f + float(tier) * 0.78f + rng.range(-0.18f, 0.18f);
                float len = tierRad * rng.range(0.86f, 1.14f);
                Vec3 dir = norm3({std::cos(a), -0.26f + 0.34f * tf, std::sin(a)});
                Vec3 side = norm3(cross3({0, 1, 0}, dir));
                float aoIn = 0.34f + 0.34f * tf;
                float aoOut = 0.76f + 0.24f * tf;
                add_curved_card(mesh, bOrg, dir, side, len * 1.24f, len * 0.84f, 0.30f,
                                float(g.leafMatSlot), g.biolumStrength, 3, aoIn, aoOut);
                // Layered cross-angled needle tuft so foliage looks dense and 3D from every angle!
                Vec3 dirUp = norm3(dir + Vec3{0, 0.24f, 0});
                Vec3 sideT = norm3(side * 0.65f + Vec3{0, 0.76f, 0});
                add_curved_card(mesh, bOrg + dir * (len * 0.20f), dirUp, sideT, len * 0.96f, len * 0.70f, 0.22f,
                                float(g.leafMatSlot), g.biolumStrength, 2, aoIn + 0.08f, aoOut);
            }
        }
        // Dense evergreen crown spire tip!
        add_foliage_cluster(mesh, topPos + Vec3{0, 0.15f, 0}, crownCtr, g.crownRadius * sc,
                            g.leafCardScale * sc * 0.62f, float(g.leafMatSlot), g.biolumStrength, rng, 6);
        return;
    }

    // Recursive Branching Trees: DECIDUOUS, ACACIA, BAOBAB (Primary + Secondary Limbs + Volumetric Crowns!)
    for (int tier = 0; tier < g.branchTiers; ++tier) {
        float tf = (g.branchTiers > 1) ? (float(tier) / float(g.branchTiers - 1)) : 0.5f;
        float hFrac = g.crownStartFrac + tf * (0.94f - g.crownStartFrac);
        float fIdx = hFrac * float(trunkSegs);
        int i0 = std::clamp(int(fIdx), 0, trunkSegs - 1);
        float alpha = fIdx - float(i0);
        Vec3 bOrg = trunkPts[i0] * (1.0f - alpha) + trunkPts[i0 + 1] * alpha;
        float bBaseR = trunkRad[i0] * (g.archetype == TREE_BAOBAB ? 0.30f : 0.56f);

        float tierRad = g.crownRadius * sc * (g.archetype == TREE_ACACIA ? (0.78f + 0.36f * tf)
                                                                         : (0.74f + 0.36f * std::sin(tf * 3.14159f)));
        for (int b = 0; b < g.branchesPerTier; ++b) {
            float a = (float(b) / float(g.branchesPerTier)) * 6.2831853f + float(tier) * 0.95f + rng.range(-0.25f, 0.25f);
            float len = tierRad * rng.range(0.78f, 1.12f);
            float rise = (g.archetype == TREE_ACACIA) ? (len * 0.44f) : (len * rng.range(0.32f, 0.62f));
            Vec3 mid = bOrg + Vec3{std::cos(a) * len * 0.55f, rise * 0.62f, std::sin(a) * len * 0.55f};
            Vec3 tip = bOrg + Vec3{std::cos(a) * len, rise, std::sin(a) * len};
            add_tapered_tube(mesh, {bOrg, mid, tip}, {bBaseR, bBaseR * 0.60f, bBaseR * 0.22f},
                             6, float(g.barkMatSlot), 2.0f, 0.0f, 0.6f, 0, 0.0f, 0.55f, 0.85f);

            // Secondary forked sub-branch for realistic silhouette!
            for (int sub = 0; sub < 2; ++sub) {
                float sa = a + (sub == 0 ? 0.58f : -0.58f) + rng.range(-0.18f, 0.18f);
                float slen = len * rng.range(0.45f, 0.65f);
                Vec3 sTip = mid + Vec3{std::cos(sa) * slen, slen * (g.archetype == TREE_ACACIA ? 0.24f : 0.45f), std::sin(sa) * slen};
                add_tapered_tube(mesh, {mid, sTip}, {bBaseR * 0.42f, bBaseR * 0.14f},
                                 5, float(g.barkMatSlot), 2.0f, 0.0f, 0.6f, 0, 0.0f, 0.6f, 0.9f);
                float cardSc = g.leafCardScale * sc * rng.range(0.86f, 1.18f);
                add_foliage_cluster(mesh, sTip, crownCtr, g.crownRadius * sc, cardSc,
                                    float(g.leafMatSlot), g.biolumStrength, rng, 7);
            }
            float cardSc = g.leafCardScale * sc * rng.range(0.96f, 1.28f);
            add_foliage_cluster(mesh, tip, crownCtr, g.crownRadius * sc, cardSc,
                                float(g.leafMatSlot), g.biolumStrength, rng, 8);
        }
    }
    add_foliage_cluster(mesh, topPos + Vec3{0, 0.35f, 0}, crownCtr, g.crownRadius * sc,
                        g.leafCardScale * sc * 1.22f, float(g.leafMatSlot), g.biolumStrength, rng, 9);
}

// -----------------------------------------------------------------------------
// 3. Delicate 3D Wildflower Clumps (Natural Scale + Layered 3D Corollas!)
// -----------------------------------------------------------------------------
inline void add_3d_blossom_head(MeshData& mesh, Vec3 center, Vec3 axis, float radius,
                                float cupDepth, float matSlot, float emiss) {
    Vec3 up = norm3(axis);
    Vec3 ref = (std::fabs(up.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 rt  = norm3(cross3(ref, up));
    Vec3 fw  = norm3(cross3(up, rt));

    const int segs = 12;
    uint32_t ctr = mesh.add_vert(true, center, up, 0.5f, 0.5f, matSlot, 3.0f, emiss, 0.72f);
    uint32_t ring1 = uint32_t(mesh.cutoutVerts.size());
    for (int s = 0; s <= segs; ++s) {
        float a = (float(s) / segs) * 6.2831853f;
        Vec3 dir = rt * std::cos(a) + fw * std::sin(a);
        Vec3 pMid = center + dir * (radius * 0.52f) + up * (radius * cupDepth * 0.45f);
        mesh.add_vert(true, pMid, norm3(up + dir * 0.22f), 0.5f + 0.25f * std::cos(a), 0.5f + 0.25f * std::sin(a),
                      matSlot, 3.0f, emiss, 0.90f);
    }
    uint32_t ring2 = uint32_t(mesh.cutoutVerts.size());
    for (int s = 0; s <= segs; ++s) {
        float a = (float(s) / segs) * 6.2831853f;
        Vec3 dir = rt * std::cos(a) + fw * std::sin(a);
        Vec3 pOut = center + dir * radius + up * (radius * cupDepth * 0.95f);
        mesh.add_vert(true, pOut, norm3(up - dir * (0.35f * cupDepth)),
                      0.5f + 0.50f * std::cos(a), 0.5f + 0.50f * std::sin(a),
                      matSlot, 3.0f, emiss, 1.0f);
    }
    for (int s = 0; s < segs; ++s) {
        mesh.add_tri(true, ctr, ring1 + uint32_t(s), ring1 + uint32_t(s + 1));
        mesh.add_quad(true, ring1 + uint32_t(s), ring2 + uint32_t(s), ring2 + uint32_t(s + 1), ring1 + uint32_t(s + 1));
    }
}

inline void build_procedural_flower(MeshData& mesh, const FlowerGenome& g, Vec3 basePos, uint64_t instSeed) {
    SeedRng rng(instSeed ^ g.seed);
    // Natural delicate multi-stem wildflower clump (3-4 slender stems, realistic botanical scale!)
    int stems = rng.range_int(3, 4);
    for (int st = 0; st < stems; ++st) {
        float sc = rng.range(0.55f, 0.85f);
        float H  = g.stemHeight * sc * 0.64f;
        float R  = g.blossomRadius * sc * 0.44f;
        float yaw = rng.range(0.0f, 6.283f);
        Vec3 rootOff = {std::cos(yaw) * 0.10f * float(st), 0.0f, std::sin(yaw) * 0.10f * float(st)};
        Vec3 lean = {std::cos(yaw) * 0.28f * H, 0.0f, std::sin(yaw) * 0.28f * H};

        Vec3 p0 = basePos + rootOff + Vec3{0, -0.04f, 0};
        Vec3 p1 = p0 + Vec3{lean.x * 0.35f, H * 0.55f, lean.z * 0.35f};
        Vec3 p2 = p0 + Vec3{lean.x, H, lean.z};
        add_tapered_tube(mesh, {p0, p1, p2}, {0.015f * sc, 0.012f * sc, 0.008f * sc},
                         4, float(g.leafMatSlot), 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.48f, 0.88f);

        if (st == 0) {
            for (int l = 0; l < 4; ++l) {
                float la = yaw + float(l) * 1.57f + 0.3f;
                Vec3 ld = norm3({std::cos(la), 0.42f, std::sin(la)});
                Vec3 ls = norm3(cross3({0, 1, 0}, ld));
                add_curved_card(mesh, basePos + Vec3{0, 0.05f, 0}, ld, ls, R * 1.65f, R * 0.80f, 0.35f,
                                float(g.leafMatSlot), g.biolumStrength * 0.25f, 2, 0.48f, 0.92f);
            }
        }

        if (g.archetype == FLOWER_OPEN_CUP) {
            add_3d_blossom_head(mesh, p2, norm3(Vec3{lean.x * 0.6f, 1.0f, lean.z * 0.6f}),
                                R, g.cupDepth, float(g.blossomMatSlot), g.biolumStrength);
        } else if (g.archetype == FLOWER_UMBEL) {
            for (int i = 0; i < g.blossomCount; ++i) {
                float a = yaw + float(i) * (6.2831853f / float(g.blossomCount));
                Vec3 tip = p2 + Vec3{std::cos(a) * R * 1.0f, R * 0.42f, std::sin(a) * R * 1.0f};
                add_tapered_tube(mesh, {p2, tip}, {0.009f * sc, 0.006f * sc}, 4, float(g.leafMatSlot), 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.6f, 0.9f);
                add_3d_blossom_head(mesh, tip, norm3(tip - p1), R * 0.80f, g.cupDepth, float(g.blossomMatSlot), g.biolumStrength);
            }
        } else if (g.archetype == FLOWER_SPIKE) {
            for (int i = 0; i < g.blossomCount; ++i) {
                float ft = 0.42f + 0.58f * (float(i) / float(std::max(1, g.blossomCount - 1)));
                Vec3 bPos = p0 * (1.0f - ft) + p2 * ft;
                float a = float(i) * 2.39996f;
                Vec3 outD = norm3({std::cos(a), 0.35f, std::sin(a)});
                add_3d_blossom_head(mesh, bPos + outD * (R * 0.45f), outD, R * (1.0f - 0.35f * ft),
                                    g.cupDepth, float(g.blossomMatSlot), g.biolumStrength);
            }
        } else {
            for (int i = 0; i < g.blossomCount; ++i) {
                float a = yaw + float(i) * (6.2831853f / float(g.blossomCount));
                Vec3 tip = p2 + Vec3{std::cos(a) * R * 0.85f, -R * 0.22f, std::sin(a) * R * 0.85f};
                add_tapered_tube(mesh, {p2, tip}, {0.009f * sc, 0.006f * sc}, 4, float(g.leafMatSlot), 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.6f, 0.9f);
                add_3d_blossom_head(mesh, tip, norm3({std::cos(a) * 0.35f, -0.92f, std::sin(a) * 0.35f}),
                                    R, g.cupDepth, float(g.blossomMatSlot), g.biolumStrength);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Other Plants: Ferns, 3D Tapering Grass Tussocks, Fluted Cacti, Agave,
//    Mushrooms & Sharp Flat-Faceted Mineral Crystals!
// -----------------------------------------------------------------------------
inline void build_grass_tussock(MeshData& mesh, Vec3 basePos, float scale, int matSlot, uint64_t seed) {
    SeedRng rng(seed);
    int nBlades = rng.range_int(9, 13);
    for (int i = 0; i < nBlades; ++i) {
        float a = (float(i) / float(nBlades)) * 6.2831853f + rng.range(-0.35f, 0.35f);
        float dist = rng.range(0.02f, 0.34f) * scale;
        float h = rng.range(0.20f, 0.50f) * scale;
        float w = rng.range(0.014f, 0.025f) * scale; // fine slender grass blades!
        float arch = rng.range(0.35f, 0.72f) * h;
        Vec3 d = {std::cos(a), 0.0f, std::sin(a)};
        Vec3 rt = {-d.z, 0.0f, d.x};
        Vec3 p0 = basePos + d * dist + Vec3{0, -0.02f, 0};
        Vec3 p1 = p0 + d * (arch * 0.42f) + Vec3{0, h * 0.60f, 0};
        Vec3 p2 = p0 + d * arch + Vec3{0, h * 0.92f, 0};
        Vec3 n0 = norm3(Vec3{-d.x * 0.2f, 0.95f, -d.z * 0.2f});
        Vec3 n2 = norm3(Vec3{d.x * 0.45f, 0.88f, d.z * 0.45f});

        // Sample deep foliage green region (u=0.46..0.54, v=0.22..0.72) with root-to-tip AO!
        uint32_t v0 = mesh.add_vert(false, p0 - rt * w, n0, 0.46f, 0.22f, float(matSlot), 2.0f, 0.0f, 0.38f);
        uint32_t v1 = mesh.add_vert(false, p0 + rt * w, n0, 0.54f, 0.22f, float(matSlot), 2.0f, 0.0f, 0.38f);
        uint32_t v2 = mesh.add_vert(false, p1 - rt * (w * 0.58f), n0, 0.47f, 0.48f, float(matSlot), 2.0f, 0.0f, 0.72f);
        uint32_t v3 = mesh.add_vert(false, p1 + rt * (w * 0.58f), n0, 0.53f, 0.48f, float(matSlot), 2.0f, 0.0f, 0.72f);
        uint32_t v4 = mesh.add_vert(false, p2, n2, 0.50f, 0.72f, float(matSlot), 2.0f, 0.0f, 1.00f);
        mesh.add_quad(false, v0, v1, v3, v2);
        mesh.add_tri(false, v2, v3, v4);
    }
}

inline void build_procedural_plant(MeshData& mesh, const PlantGenome& g, Vec3 basePos, uint64_t instSeed) {
    SeedRng rng(instSeed ^ g.seed);
    float sc = g.scale * rng.range(0.80f, 1.18f);

    if (g.archetype == PLANT_FERN_ROSETTE) {
        int n = g.elementCount;
        for (int i = 0; i < n; ++i) {
            float a = (float(i) / float(n)) * 6.2831853f + rng.range(-0.22f, 0.22f);
            float elev = rng.range(0.32f, 0.65f);
            Vec3 dir = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 side = norm3(cross3({0, 1, 0}, dir));
            add_curved_card(mesh, basePos + Vec3{std::cos(a) * 0.06f, 0.02f, std::sin(a) * 0.06f},
                            dir, side, sc * rng.range(0.68f, 1.02f), sc * 0.42f, 0.48f,
                            float(g.matSlot), g.biolumStrength, 3, 0.42f, 1.0f);
        }
    } else if (g.archetype == PLANT_GRASS_TUFT) {
        build_grass_tussock(mesh, basePos, sc * 1.15f, g.matSlot, rng.next_u64());
    } else if (g.archetype == PLANT_CACTUS_BARREL) {
        // True 3D Sculptural Fluted Saguaro Cactus with graceful upward-curving arms!
        float H = sc * g.heightRatio * 0.76f;
        float R = sc * 0.17f;
        std::vector<Vec3> pts;
        std::vector<float> rads;
        for (int i = 0; i <= 7; ++i) {
            float t = float(i) / 7.0f;
            pts.push_back(basePos + Vec3{0, -0.15f + t * H, 0});
            float cap = (i == 7) ? 0.06f : ((i == 6) ? 0.78f : 1.0f);
            rads.push_back(R * (0.86f + 0.18f * std::sin(t * 3.14159f)) * cap);
        }
        add_tapered_tube(mesh, pts, rads, 20, float(g.matSlot), 2.0f, g.biolumStrength, 0.8f,
                         /*fluteRibs=*/10, /*fluteAmp=*/0.14f, 0.58f, 1.0f);
        float armYaw = rng.range(0.0f, 6.283f);
        int nArms = rng.range_int(1, 2);
        for (int a = 0; a < nArms; ++a) {
            float ang = armYaw + float(a) * 2.85f + rng.range(-0.4f, 0.4f);
            float hStart = H * rng.range(0.38f, 0.58f);
            float outLen = R * rng.range(2.8f, 4.0f);
            Vec3 p0 = basePos + Vec3{0, hStart, 0};
            Vec3 p1 = p0 + Vec3{std::cos(ang) * outLen * 0.72f, 0.04f, std::sin(ang) * outLen * 0.72f};
            Vec3 p2 = p0 + Vec3{std::cos(ang) * outLen, outLen * 0.62f, std::sin(ang) * outLen};
            Vec3 p3 = p2 + Vec3{0, H * rng.range(0.24f, 0.38f), 0};
            Vec3 p4 = p3 + Vec3{0, R * 0.55f, 0};
            add_tapered_tube(mesh, {p0, p1, p2, p3, p4},
                             {R * 0.68f, R * 0.64f, R * 0.62f, R * 0.58f, R * 0.06f},
                             16, float(g.matSlot), 2.0f, g.biolumStrength, 0.8f,
                             8, 0.13f, 0.65f, 1.0f);
        }
    } else if (g.archetype == PLANT_AGAVE_SPINE) {
        int n = g.elementCount;
        for (int i = 0; i < n; ++i) {
            float ft = float(i) / float(n);
            float a = float(i) * 2.39996f;
            float elev = 0.22f + 0.90f * ft;
            float len = sc * 0.75f * (1.05f - 0.38f * ft);
            Vec3 d = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 p0 = basePos + Vec3{0, 0.04f, 0};
            Vec3 p1 = p0 + d * (len * 0.55f);
            Vec3 p2 = p0 + d * len + Vec3{0, -len * 0.12f, 0};
            add_tapered_tube(mesh, {p0, p1, p2}, {sc * 0.10f, sc * 0.07f, 0.010f},
                             5, float(g.matSlot), 2.0f, g.biolumStrength, 0.9f, 0, 0.0f, 0.48f, 1.0f);
        }
    } else if (g.archetype == PLANT_MUSHROOM_CLUST) {
        int n = g.elementCount;
        for (int i = 0; i < n; ++i) {
            float a = float(i) * 2.39996f + rng.range(-0.2f, 0.2f);
            float dist = (i == 0) ? 0.0f : sc * rng.range(0.24f, 0.68f);
            float mh = sc * 0.82f * (i == 0 ? 1.15f : rng.range(0.45f, 0.88f));
            float mr = mh * rng.range(0.42f, 0.60f);
            Vec3 mBase = basePos + Vec3{std::cos(a) * dist, -0.05f, std::sin(a) * dist};
            Vec3 mMid  = mBase + Vec3{std::cos(a) * mh * 0.16f, mh * 0.52f, std::sin(a) * mh * 0.16f};
            Vec3 mTop  = mBase + Vec3{std::cos(a) * mh * 0.22f, mh, std::sin(a) * mh * 0.22f};
            add_tapered_tube(mesh, {mBase, mMid, mTop}, {mr * 0.20f, mr * 0.14f, mr * 0.12f},
                             7, float(g.matSlot), 2.0f, g.biolumStrength * 0.35f, 1.0f, 0, 0.0f, 0.52f, 0.92f);
            add_mushroom_cap(mesh, mTop, mr, mr * 0.54f, float(g.matSlot), g.biolumStrength, 14, 5);
        }
    } else {
        // PLANT_CRYSTAL_SPIRE: Natural mineral crystal geode emerging from a fractured host rock outcrop!
        build_mineral_boulder(mesh, basePos + Vec3{0, -0.15f, 0}, sc * 0.42f, 1, 0.0f, rng.next_u64());
        int n = std::min(7, g.elementCount);
        for (int i = 0; i < n; ++i) {
            float a = float(i) * 2.39996f + rng.range(-0.18f, 0.18f);
            float tilt = (i == 0) ? rng.range(0.08f, 0.22f) : rng.range(0.28f, 0.74f);
            float ch = sc * g.heightRatio * 0.46f * (i == 0 ? 1.15f : rng.range(0.32f, 0.76f));
            float cr = ch * rng.range(0.11f, 0.17f);
            Vec3 dir = norm3({std::cos(a) * std::sin(tilt), std::cos(tilt), std::sin(a) * std::sin(tilt)});
            Vec3 origin = basePos + Vec3{std::cos(a) * sc * 0.14f, -0.12f, std::sin(a) * sc * 0.14f};
            add_flat_crystal_prism(mesh, origin, dir, ch, cr, float(g.matSlot), g.biolumStrength);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Populate Photorealistic Balanced Ecosystem for ANY PlanetGenome!
// -----------------------------------------------------------------------------
inline void populate_planet_ecosystem(const PlanetGenome& g, MeshData& mesh) {
    SeedRng rng(g.seed ^ 0xA5A5F00D12345678ull);
    build_planet_terrain(g, mesh, 145.0f, 224);

    auto valid_spot = [&](float wx, float wz, float minClearCam) -> bool {
        float h = eval_planet_height(g, wx, wz);
        if (g.hasLiquid && h < g.liquidLevel + 0.32f) return false;
        float dxC = wx - 0.0f, dzC = wz - 22.0f;
        if (dxC * dxC + dzC * dzC < minClearCam * minClearCam) return false;
        return true;
    };

    // 1. Fractured Mineral Boulders & Ore Outcrops (hero specimens + natural talus clusters)
    {
        float hx1 = -6.2f, hz1 = 7.2f;
        build_mineral_boulder(mesh, {hx1, eval_planet_height(g, hx1, hz1) - 0.22f, hz1}, 1.35f, 1,
                              (g.surfaceMats[1].flags & 1u) ? 0.85f : 0.0f, rng.next_u64());
        // Small satellite scree rocks right next to hero boulder for natural geology!
        for (int k = 0; k < 3; ++k) {
            float sx = hx1 + rng.range(-2.2f, 2.2f), sz = hz1 + rng.range(-1.8f, 1.8f);
            build_mineral_boulder(mesh, {sx, eval_planet_height(g, sx, sz) - 0.10f, sz}, rng.range(0.28f, 0.58f),
                                  k == 0 ? 1 : 0, 0.0f, rng.next_u64());
        }
        float hx2 = 5.6f, hz2 = 9.5f;
        build_mineral_boulder(mesh, {hx2, eval_planet_height(g, hx2, hz2) - 0.18f, hz2}, 0.95f, 0, 0.0f, rng.next_u64());
    }
    int nBoulders = int(46.0f * g.boulderDensity);
    for (int i = 0; i < nBoulders; ++i) {
        float wx = rng.range(-78.0f, 78.0f);
        float wz = rng.range(-74.0f, 22.0f);
        if (!valid_spot(wx, wz, 7.5f)) continue;
        float wy = eval_planet_height(g, wx, wz);
        int mSlot = rng.chance(0.42f) ? 1 : 0;
        float emiss = (mSlot == 1 && (g.surfaceMats[1].flags & 1u)) ? 0.85f : 0.0f;
        build_mineral_boulder(mesh, {wx, wy - 0.22f, wz}, rng.range(0.45f, 2.25f), mSlot, emiss, rng.next_u64());
    }

    // 2. Procedural Trees (cinematic framing on left/right + midground forest groves!)
    if (!g.trees.empty() && g.floraDensity > 0.1f) {
        static const float kHeroTrees[7][2] = {
            {-11.8f, -2.5f}, {14.2f, -6.5f}, {-19.5f, -18.0f},
            { 21.0f, -21.0f}, {-7.2f, -24.5f}, {  6.5f, -29.0f}, {-26.0f, -6.0f}
        };
        for (int i = 0; i < 7; ++i) {
            float wx = kHeroTrees[i][0], wz = kHeroTrees[i][1];
            if (!valid_spot(wx, wz, 10.5f)) continue;
            const auto& tg = g.trees[size_t(i) % g.trees.size()];
            build_procedural_tree(mesh, tg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
        int nTrees = int(38.0f * g.floraDensity);
        for (int i = 0; i < nTrees; ++i) {
            float wx = rng.range(-82.0f, 82.0f);
            float wz = rng.range(-78.0f, 10.0f);
            if (!valid_spot(wx, wz, 13.5f)) continue;
            if (std::fabs(wx) < 5.5f && wz > -12.0f) continue;
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.72f) continue;
            const auto& tg = g.trees[rng.next_u64() % g.trees.size()];
            build_procedural_tree(mesh, tg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
    }

    // 3. Dense Foreground 3D Grass / Sedge Meadows (use true foliage slot per biome!)
    if (g.floraDensity >= 0.55f) {
        int grassSlot = (g.archetype == WORLD_ARID_MESA || g.archetype == WORLD_CRYO_FROST) ? 6 : 7;
        float grassMult = (g.archetype == WORLD_CRYO_FROST) ? 0.40f : 1.0f;
        int nGrass = int(280.0f * g.floraDensity * grassMult);
        for (int i = 0; i < nGrass; ++i) {
            float wx = rng.range(-28.0f, 28.0f);
            float wz = rng.range(-20.0f, 18.5f);
            if (!valid_spot(wx, wz, 3.2f)) continue;
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.80f) continue;
            build_grass_tussock(mesh, {wx, eval_planet_height(g, wx, wz), wz},
                                rng.range(0.65f, 1.30f), grassSlot, rng.next_u64());
        }
    }

    // 4. Delicate 3D Wildflower Clumps
    if (!g.flowers.empty() && g.floraDensity > 0.1f) {
        for (int i = 0; i < 20; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float wx = side * rng.range(1.4f, 10.5f);
            float wz = rng.range(5.0f, 16.5f);
            if (!valid_spot(wx, wz, 4.0f)) continue;
            const auto& fg = g.flowers[size_t(i) % g.flowers.size()];
            build_procedural_flower(mesh, fg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
        int nFlw = int(68.0f * g.floraDensity);
        for (int i = 0; i < nFlw; ++i) {
            float wx = rng.range(-34.0f, 34.0f);
            float wz = rng.range(-28.0f, 16.5f);
            if (!valid_spot(wx, wz, 4.5f)) continue;
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.78f) continue;
            const auto& fg = g.flowers[rng.next_u64() % g.flowers.size()];
            build_procedural_flower(mesh, fg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
    }

    // 5. Other Plants (Ferns, Fluted Cacti, Agave, Mushrooms, Tasteful Crystal Outcrops!)
    if (!g.plants.empty() && g.floraDensity > 0.05f) {
        for (int i = 0; i < 10; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float wx = side * rng.range(3.8f, 13.5f);
            float wz = rng.range(-1.0f, 12.5f);
            if (!valid_spot(wx, wz, 7.5f)) continue;
            const auto& pg = g.plants[size_t(i) % g.plants.size()];
            build_procedural_plant(mesh, pg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
        int nPl = int(52.0f * g.floraDensity);
        for (int i = 0; i < nPl; ++i) {
            float wx = rng.range(-54.0f, 54.0f);
            float wz = rng.range(-48.0f, 13.5f);
            if (!valid_spot(wx, wz, 8.0f)) continue;
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.72f) continue;
            const auto& pg = g.plants[rng.next_u64() % g.plants.size()];
            build_procedural_plant(mesh, pg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64());
        }
    }
}

} // namespace univ
