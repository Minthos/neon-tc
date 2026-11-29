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
// Helper: Organic Tapered Tube (Helical Twist + 3D Fluting + Crevice AO!)
// -----------------------------------------------------------------------------
inline void add_tapered_tube(MeshData& mesh, const std::vector<Vec3>& pts,
                             const std::vector<float>& radii, int radialSegs,
                             float matSlot, float shadeMode = 2.0f,
                             float emiss = 0.0f, float uvScaleV = 0.5f,
                             int fluteRibs = 0, float fluteAmp = 0.0f,
                             float aoBase = 0.72f, float aoTop = 1.0f,
                             float twistRate = 0.0f) {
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
        int prevI = std::max(r - 1, 0);
        int nextI = std::min(r + 1, rings - 1);
        Vec3 tang = norm3(pts[nextI] - pts[prevI]);
        right = norm3(right - tang * dot3(right, tang));
        fwd   = norm3(cross3(tang, right));

        float rad0 = radii[r];
        float twistAng = fr * twistRate;
        for (int s = 0; s <= radialSegs; ++s) {
            float u = float(s) / float(radialSegs);
            float ang = u * 6.2831853f;
            float fAng = (ang + twistAng) * float(fluteRibs);
            float flute = (fluteRibs > 0) ? (1.0f + fluteAmp * std::cos(fAng)) : 1.0f;
            float fluteDeriv = (fluteRibs > 0) ? (-fluteAmp * float(fluteRibs) * std::sin(fAng)) : 0.0f;
            Vec3 radial = right * std::cos(ang) + fwd * std::sin(ang);
            Vec3 tangAng = fwd * std::cos(ang) - right * std::sin(ang);
            Vec3 n = norm3(radial - tangAng * (fluteDeriv * 0.35f));
            Vec3 p = pts[r] + radial * (rad0 * flute);
            float ribAO = (fluteRibs > 0) ? (0.74f + 0.26f * (0.5f + 0.5f * std::cos(fAng))) : 1.0f;
            mesh.add_vert(false, p, n, u * 2.0f + twistAng * 0.25f, distAcc * uvScaleV, matSlot, shadeMode, emiss, ao * ribAO);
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

// Helper: 3D V-Folded / Keeled Multi-Segment Botanical Frond / Leaf-Twig Sprig!
// 3-column cross-section (Left margin - Midrib keel - Right margin) with true dihedral normals!
inline void add_keeled_frond(MeshData& mesh, Vec3 origin, Vec3 dir, Vec3 side,
                             float len, float width, float droop, float vFold,
                             float matSlot, float emiss = 0.0f, int segs = 4,
                             float aoBase = 0.60f, float aoTip = 1.0f,
                             float tipUpturn = 0.0f, float twist = 0.0f) {
    Vec3 fwd = norm3(dir);
    Vec3 rt0 = norm3(side - fwd * dot3(side, fwd));
    Vec3 up0 = norm3(cross3(rt0, fwd));
    uint32_t base = uint32_t(mesh.cutoutVerts.size());

    for (int i = 0; i <= segs; ++i) {
        float t = float(i) / float(segs);
        float ao = aoBase + (aoTip - aoBase) * t;
        // S-curve longitudinal arch + optional upturned tip (classic spruce/cedar/fern silhouette!)
        float archY = std::sin(t * 3.14159f) * len * 0.14f
                    - t * t * droop * len
                    + t * t * t * tipUpturn * len * 0.45f;
        Vec3 center = origin + fwd * (t * len) + up0 * archY;

        float tw = t * twist;
        Vec3 rt = rt0 * std::cos(tw) + up0 * std::sin(tw);
        Vec3 up = up0 * std::cos(tw) - rt0 * std::sin(tw);

        float hw = width * 0.5f;
        float foldH = hw * vFold * (0.45f + 0.55f * std::sin(t * 3.14159f));
        Vec3 pM = center - up * (foldH * 0.35f);
        Vec3 pL = center - rt * hw + up * foldH;
        Vec3 pR = center + rt * hw + up * foldH;

        Vec3 nC = norm3(up + fwd * (0.22f * t));
        Vec3 nL = norm3(nC - rt * (0.32f + vFold * 0.65f));
        Vec3 nR = norm3(nC + rt * (0.32f + vFold * 0.65f));

        mesh.add_vert(true, pL, nL, 0.0f, t, matSlot, 3.0f, emiss, ao);
        mesh.add_vert(true, pM, nC, 0.5f, t, matSlot, 3.0f, emiss, ao * 0.90f);
        mesh.add_vert(true, pR, nR, 1.0f, t, matSlot, 3.0f, emiss, ao);
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t i0 = base + uint32_t(i * 3);
        mesh.add_quad(true, i0,     i0 + 1, i0 + 4, i0 + 3);
        mesh.add_quad(true, i0 + 1, i0 + 2, i0 + 5, i0 + 4);
    }
}

// Helper: Volumetric 3D Leaf-Twig Cluster (V-Folded Sprigs + Spherical Crown-Depth AO!)
inline void add_foliage_cluster(MeshData& mesh, Vec3 center, Vec3 crownCenter, float crownRadius,
                                float scale, float aspect, float fold, float droop,
                                float matSlot, float emiss, SeedRng& rng, int sprigCount = 5, int segs = 3) {
    Vec3 rel = center - crownCenter;
    float radialFrac = std::clamp(len3(rel) / std::max(crownRadius, 0.5f), 0.0f, 1.25f);
    float upFrac = std::clamp(rel.y / std::max(crownRadius, 0.5f) * 0.5f + 0.5f, 0.0f, 1.0f);
    float baseAO = std::clamp(0.30f + 0.36f * radialFrac + 0.34f * upFrac, 0.26f, 1.0f);
    float tipAO  = std::clamp(baseAO + 0.26f, 0.45f, 1.0f);

    float yaw0 = rng.range(0.0f, 6.283f);
    for (int k = 0; k < sprigCount; ++k) {
        float a = yaw0 + (float(k) / float(sprigCount)) * 6.2831853f + rng.range(-0.32f, 0.32f);
        float tilt = rng.range(-0.32f, 0.58f);
        Vec3 fwd = norm3({std::cos(a), tilt, std::sin(a)});
        Vec3 rt  = norm3(cross3({0, 1, 0}, fwd));
        if (len3(rt) < 0.1f) rt = {1, 0, 0};
        float roll = rng.range(-0.55f, 0.55f);
        Vec3 up = norm3(cross3(rt, fwd));
        Vec3 side = norm3(rt * std::cos(roll) + up * std::sin(roll));
        Vec3 jitter = {rng.range(-0.20f, 0.20f) * scale, rng.range(-0.16f, 0.16f) * scale, rng.range(-0.20f, 0.20f) * scale};
        float sLen = scale * rng.range(0.82f, 1.18f);
        add_keeled_frond(mesh, center + jitter - fwd * (sLen * 0.28f), fwd, side,
                         sLen, sLen * aspect * rng.range(0.85f, 1.15f),
                         droop, fold, matSlot, emiss, segs, baseAO, tipAO, 0.0f, rng.range(-0.3f, 0.3f));
    }
}

// Helper: Sculpted Pleated Dome OR Goblet/Trumpet Bio-Canopy with Underside Gills!
inline void add_pleated_cap(MeshData& mesh, Vec3 apex, float radius, float domeHeight,
                            float ruffleFreq, float ruffleAmp,
                            float matSlot, float emiss, int radSegs = 22, int rings = 7) {
    uint32_t base = uint32_t(mesh.opaqueVerts.size());
    bool isGoblet = (domeHeight < 0.0f);
    float absH = std::fabs(domeHeight);
    for (int r = 0; r <= rings; ++r) {
        float fr = float(r) / float(rings);
        float rad = radius * (isGoblet ? std::pow(fr, 0.72f) : std::sin(fr * 1.5708f));
        float yOff = isGoblet ? (absH * (fr * fr * 1.15f - 0.12f))
                              : (absH * std::cos(fr * 1.5708f) - absH * 0.34f);
        float ao = isGoblet ? (0.48f + 0.52f * fr) : (0.72f + 0.28f * (1.0f - fr * 0.38f));
        for (int s = 0; s <= radSegs; ++s) {
            float a = (float(s) / float(radSegs)) * 6.2831853f;
            float pleat = std::sin(a * ruffleFreq) * fr * fr;
            float rMod = 1.0f + ruffleAmp * pleat;
            float yWave = absH * ruffleAmp * 0.55f * pleat;
            Vec3 p = {apex.x + std::cos(a) * rad * rMod, apex.y + yOff + yWave, apex.z + std::sin(a) * rad * rMod};
            Vec3 n = isGoblet
                ? norm3({-std::cos(a) * 0.45f * fr, 0.88f, -std::sin(a) * 0.45f * fr})
                : norm3({std::cos(a) * fr * 0.85f, std::max(0.20f, 1.0f - fr * 0.62f), std::sin(a) * fr * 0.85f});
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
    // Sculpted underside radial gill cone
    uint32_t ctr = mesh.add_vert(false, {apex.x, apex.y - absH * (isGoblet ? 0.25f : 0.24f), apex.z}, {0, -1, 0},
                                 0.5f, 0.5f, matSlot, 2.0f, emiss * 1.25f, 0.42f);
    for (int s = 0; s < radSegs; ++s) {
        uint32_t rim0 = base + uint32_t(rings * stride + s);
        mesh.add_tri(false, ctr, rim0 + 1, rim0);
    }
}

// Helper: TRUE Sharp Flat-Faceted N-Sided Mineral Crystal Prism (mode = 5!)
inline void add_flat_crystal_prism(MeshData& mesh, Vec3 basePos, Vec3 dir,
                                   float length, float radius, float matSlot, float emiss,
                                   int sides = 6) {
    sides = std::clamp(sides, 4, 8);
    Vec3 up = norm3(dir);
    Vec3 ref = (std::fabs(up.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 rt = norm3(cross3(ref, up));
    Vec3 fw = norm3(cross3(up, rt));

    Vec3 bot[8], mid[8];
    Vec3 tip = basePos + up * length;
    float shaftH = length * 0.74f;
    for (int i = 0; i < sides; ++i) {
        float a = float(i) * (6.2831853f / float(sides));
        float rScale = (i % 2 == 0) ? 1.0f : 0.91f;
        Vec3 rad = (rt * std::cos(a) + fw * std::sin(a)) * (radius * rScale);
        bot[i] = basePos + rad * 1.04f;
        mid[i] = basePos + up * shaftH + rad * 0.90f;
    }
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
// 2. Unified Continuous Morphogenetic Recursive Tree Engine (NO Archetype Switch!)
//    Root buttresses + Multi-stems + Levels 0->1->2->3 L-system + 3D Keeled Organs
// -----------------------------------------------------------------------------
inline float eval_crown_envelope(float tf, float peakT, float sharp) {
    tf = std::clamp(tf, 0.0f, 1.0f);
    peakT = std::clamp(peakT, 0.05f, 0.96f);
    float v = (tf < peakT) ? (0.35f + 0.65f * (tf / peakT))
                           : (1.0f - 0.80f * ((tf - peakT) / std::max(1.0f - peakT, 0.05f)));
    return std::pow(std::clamp(v, 0.14f, 1.0f), sharp);
}

inline void emit_epiphyte_tendril(MeshData& mesh, Vec3 anchor, float len, float matSlot, float emiss, SeedRng& rng) {
    int segs = 3;
    float w = rng.range(0.05f, 0.11f);
    Vec3 dir = norm3({rng.range(-0.14f, 0.14f), -1.0f, rng.range(-0.14f, 0.14f)});
    Vec3 side = norm3(cross3(dir, {1, 0, 0}));
    if (len3(side) < 0.1f) side = {0, 0, 1};
    add_keeled_frond(mesh, anchor, dir, side, len, w * 2.2f, 0.05f, 0.30f, matSlot, emiss, segs, 0.55f, 0.95f);
}

inline void emit_tree_organ(MeshData& mesh, const TreeGenome& g, Vec3 pos, Vec3 limbDir,
                            Vec3 crownCtr, float crownRad, float sc, float localScale,
                            int detailLevel, SeedRng& rng) {
    float oSc = g.organScale * sc * localScale;
    if (g.organKind == ORGAN_TWIG_SPRAY) {
        int cnt = std::max(2, g.organPerTwig - (2 - detailLevel));
        int segs = (detailLevel >= 2) ? 3 : 2;
        add_foliage_cluster(mesh, pos, crownCtr, crownRad, oSc, g.organAspect,
                            g.organFold, g.organDroop, float(g.leafMatSlot),
                            g.biolumStrength, rng, cnt, segs);
    } else if (g.organKind == ORGAN_NEEDLE_BOUGH) {
        Vec3 dir = norm3(limbDir);
        Vec3 side = norm3(cross3({0, 1, 0}, dir));
        if (len3(side) < 0.1f) side = {1, 0, 0};
        Vec3 rel = pos - crownCtr;
        float aoIn  = std::clamp(0.32f + 0.34f * (len3(rel) / std::max(crownRad, 0.5f)), 0.28f, 0.78f);
        float aoOut = std::clamp(aoIn + 0.34f, 0.55f, 1.0f);
        int segs = (detailLevel >= 2) ? 3 : 2;
        add_keeled_frond(mesh, pos - dir * (oSc * 0.22f), dir, side, oSc * 1.32f, oSc * g.organAspect * 1.08f,
                         g.organDroop, g.organFold, float(g.leafMatSlot), g.biolumStrength,
                         segs, aoIn, aoOut, g.tipUpturn, rng.range(-0.18f, 0.18f));
        // Layered 3D fanned side-shoots give conifer boughs authentic feathery volume!
        int sidePairs = (detailLevel >= 1) ? 2 : 1;
        for (int p = 0; p < sidePairs; ++p) {
            float sgn = (p == 0) ? 1.0f : -1.0f;
            Vec3 sDir = norm3(dir * 0.74f + side * (sgn * 0.58f) + Vec3{0, 0.18f, 0});
            Vec3 sSide = norm3(cross3({0, 1, 0}, sDir));
            Vec3 sTilted = norm3(sSide * 0.76f + Vec3{0, 0.65f * sgn, 0});
            add_keeled_frond(mesh, pos + dir * (oSc * 0.08f), sDir, sTilted,
                             oSc * 0.96f, oSc * g.organAspect * 0.92f,
                             g.organDroop * 0.85f, g.organFold, float(g.leafMatSlot), g.biolumStrength,
                             2, aoIn + 0.08f, aoOut, g.tipUpturn * 0.9f);
        }
    } else if (g.organKind == ORGAN_ARCHING_FROND) {
        int nFronds = std::max(6, g.organPerTwig - (2 - detailLevel) * 2);
        int segs = (detailLevel >= 2) ? 5 : 3;
        float yaw0 = rng.range(0.0f, 6.283f);
        for (int i = 0; i < nFronds; ++i) {
            float fr = float(i) / float(nFronds);
            float a = yaw0 + float(i) * 2.399963f + rng.range(-0.14f, 0.14f);
            float elev = -0.06f + 0.72f * fr;
            Vec3 dir = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 side = norm3(cross3({0, 1, 0}, dir));
            if (len3(side) < 0.1f) side = {1, 0, 0};
            float fLen = oSc * rng.range(0.84f, 1.18f);
            add_keeled_frond(mesh, pos + Vec3{0, -0.06f, 0}, dir, side,
                             fLen, fLen * g.organAspect, g.organDroop * (1.30f - 0.55f * fr),
                             g.organFold, float(g.leafMatSlot), g.biolumStrength,
                             segs, 0.48f, 1.0f, 0.0f, rng.range(-0.22f, 0.22f));
        }
    } else {
        // ORGAN_PLEATED_CAP: Sculpted dome OR goblet bio-canopy + optional biolum tendrils!
        int rSegs = (detailLevel >= 2) ? 22 : 14;
        int rings = (detailLevel >= 2) ? 7 : 5;
        add_pleated_cap(mesh, pos + Vec3{0, 0.10f, 0}, oSc * 0.85f, oSc * g.capDome,
                        g.capRuffleFreq, g.capRuffleAmp, float(g.leafMatSlot),
                        g.biolumStrength, rSegs, rings);
        if (g.epiphyteDensity > 0.25f && detailLevel >= 1) {
            int nT = int(5.0f * g.epiphyteDensity);
            for (int k = 0; k < nT; ++k) {
                float a = rng.range(0.0f, 6.283f);
                float r = oSc * rng.range(0.45f, 0.78f);
                emit_epiphyte_tendril(mesh, pos + Vec3{std::cos(a) * r, -0.15f, std::sin(a) * r},
                                      oSc * rng.range(0.55f, 1.25f), float(g.leafMatSlot),
                                      g.biolumStrength * 0.9f, rng);
            }
        }
    }
}

inline void grow_limb_recursive(MeshData& mesh, const TreeGenome& g,
                                Vec3 startPos, Vec3 startDir, float length, float baseRad,
                                int depth, int maxDepthEff, int detailLevel,
                                Vec3 crownCtr, float crownRad, float sc, SeedRng& rng) {
    if (length < 0.22f || baseRad < 0.008f) return;

    int segs = (depth == 1) ? (detailLevel >= 2 ? 6 : 4)
             : ((depth == 2) ? (detailLevel >= 2 ? 4 : 3) : 2);
    int radSegs = (depth == 1) ? (detailLevel >= 2 ? 7 : 5)
                : ((depth == 2) ? 5 : 4);

    std::vector<Vec3> pts(segs + 1);
    std::vector<float> rads(segs + 1);
    pts[0] = startPos;
    rads[0] = baseRad;

    Vec3 curDir = norm3(startDir);
    float dIdx = float(std::clamp(depth - 1, 0, 2));
    int di = int(dIdx);
    float stepL = length / float(segs);
    float grav = g.gravitropism[di];
    float gnarl = g.gnarlLevel[di];

    for (int i = 1; i <= segs; ++i) {
        float t = float(i) / float(segs);
        // Gravitropism + S-curve tip upturn + organic 3D gnarl crook!
        Vec3 jitter = {rng.range(-1.0f, 1.0f) * gnarl,
                       rng.range(-0.6f, 0.6f) * gnarl,
                       rng.range(-1.0f, 1.0f) * gnarl};
        float upForce = grav * (1.0f - 0.5f * t) + g.tipUpturn * (t * t) * 1.4f;
        curDir = norm3(curDir + Vec3{0, upForce * 0.42f, 0} + jitter * 0.35f);
        pts[i] = pts[i - 1] + curDir * stepL;
        rads[i] = baseRad * (1.0f - 0.72f * t);
    }

    float aoB = 0.48f + 0.14f * float(depth);
    float aoT = std::min(1.0f, aoB + 0.28f);
    add_tapered_tube(mesh, pts, rads, radSegs, float(g.barkMatSlot), 2.0f, 0.0f, 0.65f, 0, 0.0f, aoB, aoT);

    // Optional hanging epiphytes (moss curtains / aerial vines) on humid/xeno primary limbs!
    if (depth == 1 && g.epiphyteDensity > 0.2f && detailLevel >= 1 && g.organKind != ORGAN_PLEATED_CAP) {
        int nEp = rng.chance(g.epiphyteDensity) ? rng.range_int(1, 2) : 0;
        for (int e = 0; e < nEp; ++e) {
            int idx = rng.range_int(1, std::max(1, segs - 1));
            emit_epiphyte_tendril(mesh, pts[idx], length * rng.range(0.32f, 0.68f),
                                  float(g.leafMatSlot), g.biolumStrength * 0.6f, rng);
        }
    }

    // Along-limb foliage for conifers or lush feathered broadleaves!
    if (g.organAlongLimb > 0.15f &&
        ((g.organKind == ORGAN_NEEDLE_BOUGH && depth == 1) ||
         (g.organKind == ORGAN_TWIG_SPRAY && depth >= maxDepthEff - 1))) {
        int nAlong = (g.organKind == ORGAN_NEEDLE_BOUGH) ? (detailLevel >= 2 ? 2 : 1)
                                                         : (rng.chance(g.organAlongLimb) ? 1 : 0);
        for (int k = 0; k < nAlong; ++k) {
            float ft = 0.38f + 0.46f * (float(k + 1) / float(nAlong + 1));
            int idx = std::clamp(int(ft * float(segs)), 1, segs - 1);
            Vec3 lDir = norm3(pts[idx] - pts[idx - 1]);
            float locSc = (1.0f - 0.30f * ft) * (depth == 1 ? 0.92f : 0.72f);
            emit_tree_organ(mesh, g, pts[idx], lDir, crownCtr, crownRad, sc, locSc, detailLevel, rng);
        }
    }

    // Spawn recursive child limbs (depth + 1) OR emit terminal botanical organ!
    if (depth < maxDepthEff) {
        int nChildren = (depth == 1) ? ((detailLevel >= 2) ? rng.range_int(2, 4) : 2)
                                     : ((detailLevel >= 2) ? 2 : 1);
        if (g.organKind == ORGAN_NEEDLE_BOUGH)
            nChildren = (detailLevel >= 2) ? 2 : 1;
        if (g.organKind == ORGAN_ARCHING_FROND || g.organKind == ORGAN_PLEATED_CAP)
            nChildren = rng.chance(g.forkProb) ? 2 : 1;

        for (int c = 0; c < nChildren; ++c) {
            float attachT = (nChildren == 1) ? 0.95f : (0.45f + 0.50f * (float(c) / float(nChildren - 1)));
            int idx = std::clamp(int(attachT * float(segs)), 1, segs);
            Vec3 origin = pts[idx];
            Vec3 pDir = norm3(pts[idx] - pts[std::max(0, idx - 1)]);

            // Construct orthonormal basis around parent limb for natural 3D branch divergence!
            Vec3 ref = (std::fabs(pDir.y) < 0.90f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
            Vec3 rt = norm3(cross3(ref, pDir));
            Vec3 up = norm3(cross3(pDir, rt));
            float az = float(c) * 2.399963f + rng.range(-0.55f, 0.55f) + float(depth) * 1.1f;
            float sp = g.splitAngle[std::min(depth, 2)] * rng.range(0.75f, 1.25f);
            Vec3 cDir = norm3(pDir * std::cos(sp) + (rt * std::cos(az) + up * std::sin(az)) * std::sin(sp));

            float cLen = length * g.lengthDecay[std::min(depth, 2)] * rng.range(0.78f, 1.18f);
            float cRad = rads[idx] * g.radiusDecay * rng.range(0.88f, 1.10f);
            grow_limb_recursive(mesh, g, origin, cDir, cLen, cRad, depth + 1, maxDepthEff,
                                detailLevel, crownCtr, crownRad, sc, rng);
        }
        // Tip organ on parent branch tip too if sparse
        if (g.organKind == ORGAN_TWIG_SPRAY && depth == maxDepthEff - 1) {
            emit_tree_organ(mesh, g, pts.back(), curDir, crownCtr, crownRad, sc, 0.78f, detailLevel, rng);
        }
    } else {
        float locSc = (depth == 3) ? 0.72f : ((depth == 2) ? 0.88f : 1.0f);
        emit_tree_organ(mesh, g, pts.back(), curDir, crownCtr, crownRad, sc, locSc, detailLevel, rng);
    }
}

inline void build_procedural_tree(MeshData& mesh, const TreeGenome& g, Vec3 basePos,
                                  uint64_t instSeed, int detailLevel = 2) {
    SeedRng rng(instSeed ^ g.seed);
    float sc = rng.range(0.80f, 1.24f);
    float H  = g.height * sc;
    float R0 = g.trunkRadius * sc;
    int maxDepthEff = std::min(g.maxDepth, (detailLevel >= 2) ? 3 : ((detailLevel == 1) ? 2 : 1));
    if (g.organKind == ORGAN_TWIG_SPRAY && detailLevel == 0) maxDepthEff = 2;

    // 1. Sculpted 3D Root Buttress Fins gripping the ground collar (on hero & midground trees!)
    if (detailLevel >= 1 && g.rootButtresses > 0) {
        int nRoots = (detailLevel >= 2) ? g.rootButtresses : std::min(4, g.rootButtresses);
        float rYaw0 = rng.range(0.0f, 6.283f);
        for (int r = 0; r < nRoots; ++r) {
            float a = rYaw0 + (float(r) / float(nRoots)) * 6.2831853f + rng.range(-0.32f, 0.32f);
            float rLen = g.rootSpread * sc * rng.range(0.75f, 1.25f);
            float rH   = R0 * rng.range(2.2f, 3.4f);
            Vec3 d = {std::cos(a), 0.0f, std::sin(a)};
            Vec3 p0 = basePos + d * (R0 * 0.28f) + Vec3{0, rH, 0};
            Vec3 p1 = basePos + d * (rLen * 0.32f) + Vec3{0, rH * 0.42f, 0};
            Vec3 p2 = basePos + d * (rLen * 0.68f) + Vec3{0, rH * 0.12f, 0};
            Vec3 p3 = basePos + d * rLen + Vec3{0, -0.30f, 0};
            add_tapered_tube(mesh, {p0, p1, p2, p3}, {R0 * 0.44f, R0 * 0.36f, R0 * 0.24f, R0 * 0.09f},
                             6, float(g.barkMatSlot), 2.0f, 0.0f, 0.7f, 0, 0.0f, 0.44f, 0.78f);
        }
    }

    // 2. Grow 1..4 Multi-Stems from the root collar!
    float baseLeanAng = rng.range(0.0f, 6.283f);
    for (int st = 0; st < g.stemCount; ++st) {
        float stScale = (st == 0) ? 1.0f : rng.range(0.68f, 0.92f);
        float stH = H * stScale;
        float stR = R0 * stScale;
        float stYaw = baseLeanAng + (float(st) / float(std::max(1, g.stemCount))) * 6.2831853f + rng.range(-0.35f, 0.35f);
        float splay = (g.stemCount > 1) ? g.stemSpread * rng.range(0.7f, 1.3f) : 0.0f;
        Vec3 leanDir = {std::cos(stYaw), 0.0f, std::sin(stYaw)};

        int trunkSegs = (detailLevel >= 2) ? 11 : 7;
        int radSegs   = (g.fluteRibs > 0 && detailLevel >= 2) ? 16 : ((detailLevel >= 2) ? 10 : 7);
        std::vector<Vec3> trunkPts(trunkSegs + 1);
        std::vector<float> trunkRad(trunkSegs + 1);
        trunkPts[0] = basePos + Vec3{leanDir.x * R0 * 0.25f * float(st > 0), -0.38f, leanDir.z * R0 * 0.25f * float(st > 0)};

        Vec3 tDir = norm3({leanDir.x * std::sin(splay), std::cos(splay), leanDir.z * std::sin(splay)});
        float segL = (stH + 0.38f) / float(trunkSegs);
        float phase = rng.range(0.0f, 6.283f);

        for (int i = 0; i <= trunkSegs; ++i) {
            float t = float(i) / float(trunkSegs);
            if (i > 0) {
                float bend = g.trunkCurve * (0.35f + 0.65f * t);
                float swayX = std::sin(t * 5.2f + phase) * g.trunkGnarl;
                float swayZ = std::cos(t * 4.7f + phase * 1.3f) * g.trunkGnarl;
                tDir = norm3(tDir + Vec3{leanDir.x * bend * 0.25f + swayX * 0.22f,
                                         0.18f * g.apicalDominance,
                                         leanDir.z * bend * 0.25f + swayZ * 0.22f});
                trunkPts[i] = trunkPts[i - 1] + tDir * segL;
            }
            float flare = (i == 0) ? g.rootFlare : ((i == 1) ? (1.0f + (g.rootFlare - 1.0f) * 0.35f) : 1.0f);
            float bulge = 1.0f + g.bulgeAmp * std::exp(-std::pow((t - g.bulgePos) / 0.26f, 2.0f));
            trunkRad[i] = stR * (1.0f - (1.0f - g.trunkTaper) * t) * flare * bulge;
        }
        add_tapered_tube(mesh, trunkPts, trunkRad, radSegs, float(g.barkMatSlot), 2.0f, 0.0f, 0.55f,
                         g.fluteRibs, g.fluteAmp, 0.48f, 0.90f, g.trunkTwist);

        Vec3 topPos = trunkPts.back();
        Vec3 topDir = norm3(trunkPts[trunkSegs] - trunkPts[trunkSegs - 1]);
        Vec3 crownCtr = trunkPts[trunkSegs / 2] * 0.35f + topPos * 0.65f;
        float crRad = g.crownRadius * sc * stScale;

        // Single-depth crown-apex species (palms, tree-ferns, giant stalked bio-umbrellas)
        if (maxDepthEff <= 1 && (g.organKind == ORGAN_ARCHING_FROND || g.organKind == ORGAN_PLEATED_CAP)) {
            emit_tree_organ(mesh, g, topPos, topDir, crownCtr, crRad, sc * stScale, 1.05f, detailLevel, rng);
            continue;
        }

        // Recursive L-System / Weber-Penn Branching Whorls along trunk!
        int whorls = std::max(2, g.branchWhorls - (detailLevel == 0 ? 2 : 0));
        float phylloAz = rng.range(0.0f, 6.283f);
        for (int w = 0; w < whorls; ++w) {
            float tf = (whorls > 1) ? (float(w) / float(whorls - 1)) : 0.5f;
            float hFrac = g.crownStartFrac + tf * (0.94f - g.crownStartFrac);
            float fIdx = hFrac * float(trunkSegs);
            int i0 = std::clamp(int(fIdx), 0, trunkSegs - 1);
            float alpha = fIdx - float(i0);
            Vec3 bOrg = trunkPts[i0] * (1.0f - alpha) + trunkPts[i0 + 1] * alpha;
            float env = eval_crown_envelope(tf, g.crownPeakT, g.crownSharpness);
            float bBaseR = trunkRad[i0] * g.radiusDecay * (0.65f + 0.35f * env);

            int nB = std::max(1, g.branchesPerNode - ((detailLevel == 0 && g.branchesPerNode > 3) ? 1 : 0));
            if (tf > 0.80f && nB > 3) nB = std::max(2, nB - 2);

            for (int b = 0; b < nB; ++b) {
                float a = g.useSpiralPhyllo
                        ? (phylloAz + float(w * nB + b) * 2.399963f + rng.range(-0.22f, 0.22f))
                        : (phylloAz + (float(b) / float(nB)) * 6.2831853f + float(w) * 0.85f + rng.range(-0.24f, 0.24f));
                float sp = g.splitAngle[0] * (1.0f - 0.30f * tf) * rng.range(0.82f, 1.18f);
                Vec3 bDir = norm3({std::cos(a) * std::sin(sp), std::cos(sp), std::sin(a) * std::sin(sp)});
                float bLen = crRad * env * rng.range(0.76f, 1.16f);
                grow_limb_recursive(mesh, g, bOrg, bDir, bLen, bBaseR, 1, maxDepthEff,
                                    detailLevel, crownCtr, crRad, sc * stScale, rng);
            }
        }

        // Apical crown leader / terminal spire or canopy top!
        if (g.organKind == ORGAN_PLEATED_CAP) {
            emit_tree_organ(mesh, g, topPos, topDir, crownCtr, crRad, sc * stScale, 1.05f, detailLevel, rng);
        } else if (g.organKind == ORGAN_ARCHING_FROND) {
            emit_tree_organ(mesh, g, topPos, topDir, crownCtr, crRad, sc * stScale, 0.92f, detailLevel, rng);
        } else {
            emit_tree_organ(mesh, g, topPos + Vec3{0, 0.15f, 0}, topDir, crownCtr, crRad,
                            sc * stScale, (g.organKind == ORGAN_NEEDLE_BOUGH ? 0.58f : 0.92f), detailLevel, rng);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Sculpted 3D Multi-Petal Wildflowers (Individual Petals + Calyx + Stamens!)
// -----------------------------------------------------------------------------
inline void add_3d_sculpted_blossom(MeshData& mesh, Vec3 center, Vec3 axis,
                                    const FlowerGenome& g, float radius, int detailLevel = 2) {
    Vec3 up = norm3(axis);
    Vec3 ref = (std::fabs(up.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 rt  = norm3(cross3(ref, up));
    Vec3 fw  = norm3(cross3(up, rt));

    // 1. Sculpted 3D green sepal calyx cup underneath blossom!
    if (detailLevel >= 2) {
        int sepN = 5;
        uint32_t cBot = mesh.add_vert(false, center - up * (radius * 0.25f), up * -1.0f,
                                      0.5f, 0.2f, float(g.leafMatSlot), 2.0f, 0.0f, 0.55f);
        for (int s = 0; s < sepN; ++s) {
            float a0 = (float(s) / float(sepN)) * 6.2831853f;
            float a1 = a0 + 0.42f;
            Vec3 d0 = rt * std::cos(a0) + fw * std::sin(a0);
            Vec3 d1 = rt * std::cos(a1) + fw * std::sin(a1);
            Vec3 tip = center + norm3(d0 + d1) * (radius * 0.55f) + up * (radius * 0.06f);
            uint32_t v0 = mesh.add_vert(false, center + d0 * (radius * 0.20f), norm3(d0 - up * 0.5f),
                                        0.45f, 0.3f, float(g.leafMatSlot), 2.0f, 0.0f, 0.65f);
            uint32_t v1 = mesh.add_vert(false, center + d1 * (radius * 0.20f), norm3(d1 - up * 0.5f),
                                        0.55f, 0.3f, float(g.leafMatSlot), 2.0f, 0.0f, 0.65f);
            uint32_t v2 = mesh.add_vert(false, tip, norm3(d0 + d1),
                                        0.50f, 0.6f, float(g.leafMatSlot), 2.0f, 0.0f, 0.85f);
            mesh.add_tri(false, cBot, v0, v1);
            mesh.add_tri(false, v0, v2, v1);
        }
    }

    // 2. Raised 3D stamen/pollen dome at the center (samples blossom core UV = 0.5, 0.5!)
    {
        float stR = radius * 0.24f;
        float stH = radius * 0.22f;
        uint32_t apex = mesh.add_vert(false, center + up * stH, up, 0.5f, 0.5f,
                                      float(g.blossomMatSlot), 2.0f, g.biolumStrength * 1.25f, 0.95f);
        uint32_t ring = uint32_t(mesh.opaqueVerts.size());
        const int segs = 6;
        for (int s = 0; s <= segs; ++s) {
            float a = (float(s) / float(segs)) * 6.2831853f;
            Vec3 d = rt * std::cos(a) + fw * std::sin(a);
            mesh.add_vert(false, center + d * stR + up * (stH * 0.25f), norm3(up + d * 0.7f),
                          0.5f + 0.06f * std::cos(a), 0.5f + 0.06f * std::sin(a),
                          float(g.blossomMatSlot), 2.0f, g.biolumStrength, 0.78f);
        }
        for (int s = 0; s < segs; ++s)
            mesh.add_tri(false, apex, ring + uint32_t(s), ring + uint32_t(s + 1));
    }

    // 3. Individual sculpted 3D curved, cupped, curled, ruffled petals (1..2 staggered whorls!)
    int whorls = (detailLevel >= 2) ? g.petalWhorls : 1;
    int pSegs = (detailLevel >= 2) ? 3 : 2;
    for (int w = 0; w < whorls; ++w) {
        float wf = float(w);
        float pLen = radius * (w == 0 ? 1.0f : 0.76f);
        float pWid = pLen * g.petalWidth * (w == 0 ? 1.0f : 0.85f);
        float cupA = g.petalCupAngle + wf * 0.28f;
        float aOff = wf * (3.14159265f / float(std::max(1, g.petalCount)));

        for (int p = 0; p < g.petalCount; ++p) {
            float a = aOff + (float(p) / float(g.petalCount)) * 6.2831853f;
            Vec3 pDir = rt * std::cos(a) + fw * std::sin(a);
            Vec3 pSide = fw * std::cos(a) - rt * std::sin(a);
            uint32_t base = uint32_t(mesh.cutoutVerts.size());

            for (int i = 0; i <= pSegs; ++i) {
                float t = float(i) / float(pSegs);
                float profile = std::sin(std::pow(t, 0.72f) * 3.14159265f);
                float hw = pWid * 0.5f * std::max(0.10f, profile);
                // Cupped base -> arched middle -> reflexed curled tip + subtle ruffle!
                float rDist = t * pLen * std::cos(cupA * (1.0f - 0.55f * g.petalCurl * t));
                float yLift = t * pLen * std::sin(cupA) - t * t * pLen * g.petalCurl * 0.52f;
                float ruf = std::sin(t * 9.0f + float(p) * 1.7f) * g.petalRuffle * pLen * t;
                Vec3 mid = center + pDir * rDist + up * (yLift + ruf);
                Vec3 nM = norm3(up * std::cos(cupA) - pDir * std::sin(cupA) + pDir * (t * g.petalCurl * 0.8f));
                float ao = 0.62f + 0.38f * t;

                // Sample rich petal blade region of flower atlas radially along petal angle a!
                float uvR = 0.14f + 0.34f * t;
                float uC = 0.5f + uvR * std::cos(a);
                float vC = 0.5f + uvR * std::sin(a);
                float uL = 0.5f + uvR * std::cos(a - 0.12f * profile);
                float vL = 0.5f + uvR * std::sin(a - 0.12f * profile);
                float uR = 0.5f + uvR * std::cos(a + 0.12f * profile);
                float vR = 0.5f + uvR * std::sin(a + 0.12f * profile);

                Vec3 cupLift = up * (hw * 0.24f);
                mesh.add_vert(true, mid - pSide * hw + cupLift, norm3(nM - pSide * 0.35f), uL, vL,
                              float(g.blossomMatSlot), 3.0f, g.biolumStrength, ao);
                mesh.add_vert(true, mid, nM, uC, vC,
                              float(g.blossomMatSlot), 3.0f, g.biolumStrength, ao * 0.92f);
                mesh.add_vert(true, mid + pSide * hw + cupLift, norm3(nM + pSide * 0.35f), uR, vR,
                              float(g.blossomMatSlot), 3.0f, g.biolumStrength, ao);
            }
            for (int i = 0; i < pSegs; ++i) {
                uint32_t i0 = base + uint32_t(i * 3);
                mesh.add_quad(true, i0,     i0 + 1, i0 + 4, i0 + 3);
                mesh.add_quad(true, i0 + 1, i0 + 2, i0 + 5, i0 + 4);
            }
        }
    }
}

inline void build_procedural_flower(MeshData& mesh, const FlowerGenome& g, Vec3 basePos,
                                    uint64_t instSeed, int detailLevel = 2) {
    SeedRng rng(instSeed ^ g.seed);
    int stems = std::max(2, g.stemsPerClump - (detailLevel < 2 ? 1 : 0));
    for (int st = 0; st < stems; ++st) {
        float sc = rng.range(0.75f, 1.18f);
        float H  = g.stemHeight * sc;
        float R  = g.blossomRadius * sc;
        float yaw = rng.range(0.0f, 6.283f);
        Vec3 rootOff = {std::cos(yaw) * 0.08f * float(st), 0.0f, std::sin(yaw) * 0.08f * float(st)};
        Vec3 lean = {std::cos(yaw) * g.stemArch * H, 0.0f, std::sin(yaw) * g.stemArch * H};

        Vec3 p0 = basePos + rootOff + Vec3{0, -0.04f, 0};
        Vec3 p1 = p0 + Vec3{lean.x * 0.38f, H * 0.56f, lean.z * 0.38f};
        Vec3 p2 = p0 + Vec3{lean.x, H, lean.z};
        add_tapered_tube(mesh, {p0, p1, p2}, {0.013f * sc, 0.010f * sc, 0.006f * sc},
                         4, float(g.leafMatSlot), 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.48f, 0.88f);

        // Basal V-folded rosette leaves + alternating stem leaf!
        if (st == 0) {
            for (int l = 0; l < 4; ++l) {
                float la = yaw + float(l) * 1.57f + 0.35f;
                Vec3 ld = norm3({std::cos(la), 0.40f, std::sin(la)});
                Vec3 ls = norm3(cross3({0, 1, 0}, ld));
                add_keeled_frond(mesh, basePos + Vec3{0, 0.04f, 0}, ld, ls,
                                 R * 2.2f, R * 1.0f, 0.38f, 0.28f,
                                 float(g.leafMatSlot), g.biolumStrength * 0.20f, 2, 0.45f, 0.92f);
            }
        } else if (detailLevel >= 2) {
            Vec3 ld = norm3({std::cos(yaw + 1.4f), 0.5f, std::sin(yaw + 1.4f)});
            Vec3 ls = norm3(cross3({0, 1, 0}, ld));
            add_keeled_frond(mesh, p1, ld, ls, R * 1.4f, R * 0.65f, 0.30f, 0.25f,
                             float(g.leafMatSlot), 0.0f, 2, 0.55f, 0.92f);
        }

        if (g.style == INFL_SOLITARY) {
            add_3d_sculpted_blossom(mesh, p2, norm3(Vec3{lean.x * 0.65f, 1.0f, lean.z * 0.65f}), g, R, detailLevel);
        } else if (g.style == INFL_UMBEL) {
            int cnt = std::max(2, g.blossomCount - (detailLevel < 2 ? 1 : 0));
            for (int i = 0; i < cnt; ++i) {
                float a = yaw + float(i) * (6.2831853f / float(cnt));
                Vec3 tip = p2 + Vec3{std::cos(a) * R * 1.25f, R * 0.55f, std::sin(a) * R * 1.25f};
                add_tapered_tube(mesh, {p2, tip}, {0.007f * sc, 0.004f * sc}, 4,
                                 float(g.leafMatSlot), 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.6f, 0.9f);
                add_3d_sculpted_blossom(mesh, tip, norm3(tip - p1), g, R * 0.85f, detailLevel);
            }
        } else if (g.style == INFL_RACEME) {
            int cnt = std::max(4, g.blossomCount - (detailLevel < 2 ? 2 : 0));
            for (int i = 0; i < cnt; ++i) {
                float ft = 0.40f + 0.60f * (float(i) / float(std::max(1, cnt - 1)));
                Vec3 bPos = p0 * (1.0f - ft) + p2 * ft;
                float a = float(i) * 2.399963f;
                Vec3 outD = norm3({std::cos(a), 0.32f, std::sin(a)});
                add_3d_sculpted_blossom(mesh, bPos + outD * (R * 0.55f), outD, g,
                                        R * (1.05f - 0.38f * ft), std::max(1, detailLevel - 1));
            }
        } else {
            int cnt = std::max(2, g.blossomCount);
            for (int i = 0; i < cnt; ++i) {
                float a = yaw + float(i) * (6.2831853f / float(cnt));
                Vec3 tip = p2 + Vec3{std::cos(a) * R * 1.05f, -R * 0.28f, std::sin(a) * R * 1.05f};
                add_tapered_tube(mesh, {p2, tip}, {0.007f * sc, 0.004f * sc}, 4,
                                 float(g.leafMatSlot), 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.6f, 0.9f);
                add_3d_sculpted_blossom(mesh, tip, norm3({std::cos(a) * 0.32f, -0.94f, std::sin(a) * 0.32f}),
                                        g, R, detailLevel);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Continuous Morphogenetic Ground Flora (Woody Shrubs, Keeled Rosettes,
//    Morpho Xerophytes, Pleated/Goblet Coral-Fungi & Host-Rock Crystal Geodes!)
// -----------------------------------------------------------------------------
inline void build_grass_tussock(MeshData& mesh, Vec3 basePos, float scale, int matSlot, uint64_t seed) {
    SeedRng rng(seed);
    int nBlades = rng.range_int(9, 13);
    for (int i = 0; i < nBlades; ++i) {
        float a = (float(i) / float(nBlades)) * 6.2831853f + rng.range(-0.35f, 0.35f);
        float dist = rng.range(0.02f, 0.34f) * scale;
        float h = rng.range(0.20f, 0.50f) * scale;
        float w = rng.range(0.014f, 0.024f) * scale;
        float arch = rng.range(0.35f, 0.72f) * h;
        Vec3 d = {std::cos(a), 0.0f, std::sin(a)};
        Vec3 rt = {-d.z, 0.0f, d.x};
        Vec3 p0 = basePos + d * dist + Vec3{0, -0.02f, 0};
        Vec3 p1 = p0 + d * (arch * 0.42f) + Vec3{0, h * 0.60f, 0};
        Vec3 p2 = p0 + d * arch + Vec3{0, h * 0.92f, 0};
        Vec3 n0 = norm3(Vec3{-d.x * 0.2f, 0.95f, -d.z * 0.2f});
        Vec3 n2 = norm3(Vec3{d.x * 0.45f, 0.88f, d.z * 0.45f});

        uint32_t v0 = mesh.add_vert(false, p0 - rt * w, n0, 0.46f, 0.22f, float(matSlot), 2.0f, 0.0f, 0.38f);
        uint32_t v1 = mesh.add_vert(false, p0 + rt * w, n0, 0.54f, 0.22f, float(matSlot), 2.0f, 0.0f, 0.38f);
        uint32_t v2 = mesh.add_vert(false, p1 - rt * (w * 0.58f), n0, 0.47f, 0.48f, float(matSlot), 2.0f, 0.0f, 0.72f);
        uint32_t v3 = mesh.add_vert(false, p1 + rt * (w * 0.58f), n0, 0.53f, 0.48f, float(matSlot), 2.0f, 0.0f, 0.72f);
        uint32_t v4 = mesh.add_vert(false, p2, n2, 0.50f, 0.72f, float(matSlot), 2.0f, 0.0f, 1.00f);
        mesh.add_quad(false, v0, v1, v3, v2);
        mesh.add_tri(false, v2, v3, v4);
    }
}

inline void build_procedural_plant(MeshData& mesh, const PlantGenome& g, Vec3 basePos,
                                   uint64_t instSeed, int detailLevel = 2) {
    SeedRng rng(instSeed ^ g.seed);
    float sc = g.scale * rng.range(0.78f, 1.22f);

    if (g.habit == HABIT_WOOD_SHRUB) {
        // Real 2-level forked woody underbrush shrub / juniper / sagebrush / volcanic scrub!
        int nStems = std::max(4, g.elementCount - (detailLevel < 2 ? 2 : 0));
        Vec3 shrubCtr = basePos + Vec3{0, sc * g.heightRatio * 0.55f, 0};
        float shrubR = sc * 1.05f;
        float yaw0 = rng.range(0.0f, 6.283f);
        for (int i = 0; i < nStems; ++i) {
            float a = yaw0 + (float(i) / float(nStems)) * 6.2831853f + rng.range(-0.32f, 0.32f);
            float sp = g.spreadAngle * rng.range(0.55f, 1.15f);
            float len = sc * g.heightRatio * rng.range(0.72f, 1.18f);
            Vec3 d1 = norm3({std::cos(a) * std::sin(sp), std::cos(sp), std::sin(a) * std::sin(sp)});
            Vec3 p0 = basePos + Vec3{std::cos(a) * 0.06f, -0.06f, std::sin(a) * 0.06f};
            Vec3 p1 = p0 + d1 * (len * 0.54f) + Vec3{rng.range(-0.1f, 0.1f) * len, 0.05f * len, rng.range(-0.1f, 0.1f) * len};
            Vec3 p2 = p1 + norm3(d1 + Vec3{0, -g.archCurve * 0.35f, 0}) * (len * 0.52f);
            float r0 = sc * 0.038f;
            add_tapered_tube(mesh, {p0, p1, p2}, {r0, r0 * 0.62f, r0 * 0.25f},
                             5, float(g.barkMatSlot), 2.0f, 0.0f, 1.0f, 0, 0.0f, 0.42f, 0.85f);

            // Forked woody secondary twigs crowned with V-folded foliage sprig clusters!
            int subs = (detailLevel >= 2) ? 2 : 1;
            for (int s = 0; s < subs; ++s) {
                float sa = a + (s == 0 ? 0.62f : -0.62f) + rng.range(-0.25f, 0.25f);
                float slen = len * rng.range(0.45f, 0.68f);
                Vec3 sTip = p1 + Vec3{std::cos(sa) * slen * 0.85f, slen * 0.45f, std::sin(sa) * slen * 0.85f};
                add_tapered_tube(mesh, {p1, sTip}, {r0 * 0.45f, r0 * 0.15f},
                                 4, float(g.barkMatSlot), 2.0f, 0.0f, 1.0f, 0, 0.0f, 0.55f, 0.88f);
                add_foliage_cluster(mesh, sTip, shrubCtr, shrubR, sc * 0.54f, g.widthRatio,
                                    g.vFold, g.archCurve * 0.5f, float(g.matSlot), g.biolumStrength,
                                    rng, detailLevel >= 2 ? 4 : 3, 2);
            }
            add_foliage_cluster(mesh, p2, shrubCtr, shrubR, sc * 0.60f, g.widthRatio,
                                g.vFold, g.archCurve * 0.5f, float(g.matSlot), g.biolumStrength,
                                rng, detailLevel >= 2 ? 4 : 3, 2);
        }
    } else if (g.habit == HABIT_KEELED_ROSETTE) {
        // Multi-tiered concentric 3D V-folded arching woodland ferns / agaves / bromeliads!
        int total = std::max(6, g.elementCount - (detailLevel < 2 ? 3 : 0));
        int segs = (detailLevel >= 2) ? 5 : 3;
        float yaw0 = rng.range(0.0f, 6.283f);
        for (int i = 0; i < total; ++i) {
            float fr = float(i) / float(std::max(1, total - 1));
            float a = yaw0 + float(i) * 2.399963f + rng.range(-0.15f, 0.15f);
            float elev = 0.20f + 0.72f * fr * g.heightRatio;
            float fLen = sc * (1.05f - 0.38f * fr) * rng.range(0.85f, 1.15f);
            Vec3 dir = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 side = norm3(cross3({0, 1, 0}, dir));
            if (len3(side) < 0.1f) side = {1, 0, 0};
            add_keeled_frond(mesh, basePos + Vec3{std::cos(a) * 0.05f, 0.02f, std::sin(a) * 0.05f},
                             dir, side, fLen, fLen * g.widthRatio,
                             g.archCurve * (1.20f - 0.55f * fr), g.vFold,
                             float(g.matSlot), g.biolumStrength, segs,
                             0.38f + 0.25f * fr, 1.0f, 0.0f, g.twistRate);
        }
    } else if (g.habit == HABIT_XEROPHYTE) {
        // Continuous morphogenetic desert succulent: barrel cluster / spiral organ-pipe / segmented candelabra!
        int cols = g.elementCount;
        int radSegs = (detailLevel >= 2) ? 18 : 12;
        float yaw0 = rng.range(0.0f, 6.283f);
        for (int c = 0; c < cols; ++c) {
            float cf = (c == 0) ? 1.0f : rng.range(0.45f, 0.85f);
            float ca = yaw0 + float(c) * 2.399963f + rng.range(-0.25f, 0.25f);
            float off = (c == 0) ? 0.0f : sc * rng.range(0.18f, 0.52f);
            float H = sc * g.heightRatio * 0.68f * cf;
            float R = sc * g.widthRatio * (0.75f + 0.25f * cf);
            Vec3 cBase = basePos + Vec3{std::cos(ca) * off, -0.14f, std::sin(ca) * off};
            float lean = (c == 0) ? rng.range(0.0f, 0.12f) : rng.range(0.14f, 0.42f);

            int segs = (g.segmentPinch > 0.05f) ? 12 : 8;
            std::vector<Vec3> pts(segs + 1);
            std::vector<float> rads(segs + 1);
            for (int i = 0; i <= segs; ++i) {
                float t = float(i) / float(segs);
                pts[i] = cBase + Vec3{std::cos(ca) * lean * t * H * 0.45f, t * H, std::sin(ca) * lean * t * H * 0.45f};
                float cap = (i == segs) ? 0.06f : ((i == segs - 1) ? 0.78f : 1.0f);
                float swell = 0.82f + 0.26f * std::sin(t * 3.14159f);
                float segMod = (g.segmentPinch > 0.05f)
                             ? (1.0f - g.segmentPinch * std::pow(std::fabs(std::sin(t * 9.4247f)), 3.0f))
                             : 1.0f;
                rads[i] = R * swell * segMod * cap;
            }
            add_tapered_tube(mesh, pts, rads, radSegs, float(g.matSlot), 2.0f, g.biolumStrength, 0.8f,
                             g.ribCount, g.ribDepth, 0.56f, 1.0f, g.twistRate);

            // Optional 1..2 generations of smoothly curved branching succulent arms!
            if (g.tiers >= 1 && H > 0.95f && (c == 0 || rng.chance(0.45f))) {
                int nArms = rng.range_int(1, (g.tiers >= 2) ? 3 : 2);
                for (int a = 0; a < nArms; ++a) {
                    float ang = ca + float(a) * 2.39996f + rng.range(-0.4f, 0.4f);
                    float hStart = H * rng.range(0.34f, 0.60f);
                    float outLen = R * rng.range(1.9f, 3.1f);
                    float armH = H * rng.range(0.32f, 0.52f);
                    Vec3 outD = {std::cos(ang), 0.0f, std::sin(ang)};
                    Vec3 p0 = cBase + Vec3{0, hStart, 0};
                    std::vector<Vec3> aPts;
                    std::vector<float> aRads;
                    const int kBend = 5;
                    for (int k = 0; k <= kBend; ++k) {
                        float u = float(k) / float(kBend);
                        // Smooth quarter-ellipse sweep from horizontal base into vertical column!
                        float rx = std::sin(u * 1.5708f) * outLen;
                        float ry = (1.0f - std::cos(u * 1.5708f)) * outLen * 0.95f;
                        aPts.push_back(p0 + outD * rx + Vec3{0, ry, 0});
                        aRads.push_back(R * (0.52f + 0.14f * std::sin(u * 1.5708f)));
                    }
                    Vec3 elbowTop = aPts.back();
                    aPts.push_back(elbowTop + outD * (0.04f * armH) + Vec3{0, armH * 0.55f, 0});
                    aRads.push_back(R * 0.64f);
                    aPts.push_back(elbowTop + outD * (0.06f * armH) + Vec3{0, armH, 0});
                    aRads.push_back(R * 0.56f);
                    aPts.push_back(elbowTop + outD * (0.06f * armH) + Vec3{0, armH + R * 0.34f, 0});
                    aRads.push_back(R * 0.34f);
                    aPts.push_back(elbowTop + outD * (0.06f * armH) + Vec3{0, armH + R * 0.52f, 0});
                    aRads.push_back(R * 0.05f);
                    add_tapered_tube(mesh, aPts, aRads,
                                     std::max(10, radSegs - 4), float(g.matSlot), 2.0f, g.biolumStrength, 0.8f,
                                     std::max(6, g.ribCount - 2), g.ribDepth * 0.92f, 0.62f, 1.0f, g.twistRate * 0.7f);
                }
            }
        }
    } else if (g.habit == HABIT_CORAL_FUNGAL) {
        // Pleated domed caps OR deep fluted goblet-pitcher fungal/coral colonies!
        int n = std::max(3, g.elementCount - (detailLevel < 2 ? 2 : 0));
        for (int i = 0; i < n; ++i) {
            float a = float(i) * 2.399963f + rng.range(-0.22f, 0.22f);
            float dist = (i == 0) ? 0.0f : sc * rng.range(0.20f, 0.62f);
            float mh = sc * g.heightRatio * 0.72f * (i == 0 ? 1.15f : rng.range(0.42f, 0.88f));
            float mr = mh * g.widthRatio * rng.range(0.75f, 1.20f);
            Vec3 mBase = basePos + Vec3{std::cos(a) * dist, -0.05f, std::sin(a) * dist};
            Vec3 mMid  = mBase + Vec3{std::cos(a) * mh * 0.18f, mh * 0.52f, std::sin(a) * mh * 0.18f};
            Vec3 mTop  = mBase + Vec3{std::cos(a) * mh * 0.24f, mh, std::sin(a) * mh * 0.24f};
            add_tapered_tube(mesh, {mBase, mMid, mTop}, {mr * 0.22f, mr * 0.14f, mr * 0.11f},
                             6, float(g.matSlot), 2.0f, g.biolumStrength * 0.35f, 1.0f, 0, 0.0f, 0.50f, 0.92f);
            add_pleated_cap(mesh, mTop, mr, mr * g.capCup, g.ruffleFreq, 0.14f,
                            float(g.matSlot), g.biolumStrength, detailLevel >= 2 ? 16 : 12, 5);
        }
    } else {
        // HABIT_CRYSTAL_GEODE: Fractured ore rock base + N-sided crystal prisms + fine druzy shards!
        build_mineral_boulder(mesh, basePos + Vec3{0, -0.15f, 0}, sc * 0.42f, 1, 0.0f, rng.next_u64());
        int n = std::min(8, g.elementCount);
        for (int i = 0; i < n; ++i) {
            float a = float(i) * 2.399963f + rng.range(-0.18f, 0.18f);
            float tilt = (i == 0) ? rng.range(0.06f, 0.20f) : rng.range(0.26f, 0.78f);
            float ch = sc * g.heightRatio * 0.44f * (i == 0 ? 1.15f : rng.range(0.26f, 0.76f));
            float cr = ch * g.widthRatio * rng.range(0.82f, 1.22f);
            Vec3 dir = norm3({std::cos(a) * std::sin(tilt), std::cos(tilt), std::sin(a) * std::sin(tilt)});
            Vec3 origin = basePos + Vec3{std::cos(a) * sc * 0.14f, -0.12f, std::sin(a) * sc * 0.14f};
            add_flat_crystal_prism(mesh, origin, dir, ch, cr, float(g.matSlot), g.biolumStrength, g.ribCount);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Populate High-Detail Morphogenetic Ecosystem with Distance-Adaptive LOD!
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
    auto lod_for = [](float wx, float wz) -> int {
        float d2 = wx * wx + (wz - 22.0f) * (wz - 22.0f);
        if (d2 < 36.0f * 36.0f) return 2; // Hero foreground: full 3-level recursive twigs, buttresses & 3D petals!
        if (d2 < 68.0f * 68.0f) return 1; // Midground
        return 0;                         // Distant silhouette
    };

    // 1. Fractured Mineral Boulders & Ore Outcrops (hero specimens + natural talus clusters)
    {
        float hx1 = -6.2f, hz1 = 7.2f;
        build_mineral_boulder(mesh, {hx1, eval_planet_height(g, hx1, hz1) - 0.22f, hz1}, 1.35f, 1,
                              (g.surfaceMats[1].flags & 1u) ? 0.85f : 0.0f, rng.next_u64());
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

    // 2. Morphogenetic Evolved Trees (3-4 distinct species per world, hero foreground = full 3-level LOD!)
    if (!g.trees.empty() && g.floraDensity > 0.1f) {
        static const float kHeroTrees[8][2] = {
            {-11.6f, -1.5f}, {13.8f, -5.0f}, {-19.0f, -16.5f}, {20.5f, -19.5f},
            { -7.4f, -23.0f}, { 6.8f, -27.5f}, {-25.5f, -5.5f}, {26.0f, -8.5f}
        };
        for (int i = 0; i < 8; ++i) {
            float wx = kHeroTrees[i][0], wz = kHeroTrees[i][1];
            if (!valid_spot(wx, wz, 10.5f)) continue;
            const auto& tg = g.trees[size_t(i) % g.trees.size()];
            build_procedural_tree(mesh, tg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64(), lod_for(wx, wz));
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
            build_procedural_tree(mesh, tg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64(), lod_for(wx, wz));
        }
    }

    // 3. Dense Foreground 3D Grass / Sedge Meadows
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

    // 4. High-Detail Sculpted 3D Multi-Petal Wildflowers
    if (!g.flowers.empty() && g.floraDensity > 0.1f) {
        for (int i = 0; i < 20; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float wx = side * rng.range(1.4f, 10.5f);
            float wz = rng.range(5.0f, 16.5f);
            if (!valid_spot(wx, wz, 4.0f)) continue;
            const auto& fg = g.flowers[size_t(i) % g.flowers.size()];
            build_procedural_flower(mesh, fg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64(), lod_for(wx, wz));
        }
        int nFlw = int(60.0f * g.floraDensity);
        for (int i = 0; i < nFlw; ++i) {
            float wx = rng.range(-32.0f, 32.0f);
            float wz = rng.range(-24.0f, 16.5f);
            if (!valid_spot(wx, wz, 4.5f)) continue;
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.78f) continue;
            const auto& fg = g.flowers[rng.next_u64() % g.flowers.size()];
            build_procedural_flower(mesh, fg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64(), lod_for(wx, wz));
        }
    }

    // 5. Morphogenetic Ground Flora (Woody Shrubs, Keeled Ferns/Rosettes, Morpho Xerophytes, Coral-Fungi & Geodes!)
    if (!g.plants.empty() && g.floraDensity > 0.05f) {
        for (int i = 0; i < 14; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float wx = side * rng.range(3.2f, 14.5f);
            float wz = rng.range(-2.0f, 13.5f);
            if (!valid_spot(wx, wz, 7.0f)) continue;
            const auto& pg = g.plants[size_t(i) % g.plants.size()];
            build_procedural_plant(mesh, pg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64(), lod_for(wx, wz));
        }
        int nPl = int(56.0f * g.floraDensity);
        for (int i = 0; i < nPl; ++i) {
            float wx = rng.range(-54.0f, 54.0f);
            float wz = rng.range(-48.0f, 13.5f);
            if (!valid_spot(wx, wz, 8.0f)) continue;
            Vec3 n = eval_planet_normal(g, wx, wz);
            if (n.y < 0.72f) continue;
            const auto& pg = g.plants[rng.next_u64() % g.plants.size()];
            build_procedural_plant(mesh, pg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64(), lod_for(wx, wz));
        }
    }
}

} // namespace univ
