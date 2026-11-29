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
    Vec3 up0 = norm3(cross3(fwd, rt0));
    if (std::fabs(fwd.y) < 0.92f && up0.y < 0.0f) { up0 = up0 * -1.0f; rt0 = rt0 * -1.0f; }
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
// 2. Compositional Morphogenetic 3D Botany Engine (NO Hard-Coded Archetypes!)
//    Braided Multi-Stems + Terrain-Hugging Surface & Banyan Prop-Roots +
//    Sympodial / Monopodial / Pagoda / Weeping Grammars + Wind-Flagging +
//    3D Compound Pinnate Fronds + Coral-Antlers + Canopy Blossoms / Pods / Brackets!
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

// True 3D Sculpted Compound Pinnate Frond: arched 3D rachis + pairs of individual 3D V-folded leaflets!
inline void add_3d_compound_frond(MeshData& mesh, Vec3 origin, Vec3 dirIn, Vec3 sideIn,
                                  float len, float maxWid, float droop, float vFold,
                                  float matSlot, float barkSlot, float emiss,
                                  int leafletPairs, int detailLevel) {
    Vec3 fwd = norm3(dirIn);
    Vec3 rt0 = norm3(sideIn - fwd * dot3(sideIn, fwd));
    if (len3(rt0) < 0.1f) rt0 = norm3(cross3({0, 1, 0}, fwd));
    if (len3(rt0) < 0.1f) rt0 = {1, 0, 0};
    Vec3 up0 = norm3(cross3(fwd, rt0));
    if (std::fabs(fwd.y) < 0.92f && up0.y < 0.0f) { up0 = up0 * -1.0f; rt0 = rt0 * -1.0f; }

    if (detailLevel <= 0) {
        add_keeled_frond(mesh, origin, fwd, rt0, len, maxWid, droop, vFold, matSlot, emiss, 3, 0.45f, 1.0f);
        return;
    }

    int rSegs = (detailLevel >= 2) ? 6 : 4;
    std::vector<Vec3> rPts(rSegs + 1);
    std::vector<float> rRad(rSegs + 1);
    for (int i = 0; i <= rSegs; ++i) {
        float t = float(i) / float(rSegs);
        float archY = std::sin(t * 3.14159f) * len * 0.16f - t * t * droop * len;
        rPts[i] = origin + fwd * (t * len) + up0 * archY;
        rRad[i] = len * 0.015f * (1.0f - 0.78f * t);
    }
    add_tapered_tube(mesh, rPts, rRad, 4, barkSlot, 2.0f, 0.0f, 1.5f, 0, 0.0f, 0.48f, 0.92f);

    int pairs = (detailLevel >= 2) ? leafletPairs : std::max(4, leafletPairs / 2);
    for (int i = 0; i < pairs; ++i) {
        float t = 0.10f + 0.85f * (float(i) / float(std::max(1, pairs - 1)));
        float fi = t * float(rSegs);
        int k0 = std::clamp(int(fi), 0, rSegs - 1);
        float al = fi - float(k0);
        Vec3 pos = rPts[k0] * (1.0f - al) + rPts[k0 + 1] * al;
        Vec3 tang = norm3(rPts[k0 + 1] - rPts[k0]);
        Vec3 up = norm3(cross3(tang, rt0));
        if (up.y < 0.0f) up = up * -1.0f;

        float env = std::sin(std::pow(t, 0.68f) * 3.14159f);
        float lLen = maxWid * 0.68f * std::max(0.28f, env);
        float lWid = (len / float(pairs)) * 1.18f;
        float ao = 0.62f + 0.38f * t;

        for (int s = -1; s <= 1; s += 2) {
            float fs = float(s);
            Vec3 lDir = norm3(rt0 * fs * 0.86f + tang * 0.38f + up * (vFold * 0.55f));
            Vec3 lSide = norm3(cross3(up, lDir));
            Vec3 p0 = pos;
            Vec3 pM = pos + lDir * (lLen * 0.48f) + up * (lLen * 0.08f);
            Vec3 pT = pos + lDir * lLen - up * (lLen * 0.16f);
            Vec3 nL = norm3(up * 0.88f + lDir * 0.22f - lSide * 0.28f);
            Vec3 nR = norm3(up * 0.88f + lDir * 0.22f + lSide * 0.28f);

            // Solid V-creased 3D diamond leaflet (samples lush bright blade interior UV!)
            uint32_t v0 = mesh.add_vert(false, p0, nL, 0.32f, 0.44f, matSlot, 2.0f, emiss, ao * 0.86f);
            uint32_t vL = mesh.add_vert(false, pM - lSide * (lWid * 0.5f) - up * (lWid * 0.10f), nL, 0.24f, 0.50f, matSlot, 2.0f, emiss, ao);
            uint32_t vM = mesh.add_vert(false, pM + up * (lWid * 0.09f), norm3(up), 0.30f, 0.52f, matSlot, 2.0f, emiss, ao * 0.96f);
            uint32_t vR = mesh.add_vert(false, pM + lSide * (lWid * 0.5f) - up * (lWid * 0.10f), nR, 0.36f, 0.50f, matSlot, 2.0f, emiss, ao);
            uint32_t vT = mesh.add_vert(false, pT, norm3(up + lDir * 0.35f), 0.28f, 0.58f, matSlot, 2.0f, emiss, std::min(1.0f, ao + 0.14f));
            mesh.add_tri(false, v0, vL, vM);
            mesh.add_tri(false, v0, vM, vR);
            mesh.add_tri(false, vL, vT, vM);
            mesh.add_tri(false, vM, vT, vR);
        }
    }
}

// Sculpted 3D Hanging Seed Pod / Fruit / Glowing Ribbed Bio-Lantern / Conifer Cone!
inline void add_3d_hanging_pod(MeshData& mesh, Vec3 anchor, float scale, int style,
                               float matSlot, float stemSlot, float emiss, SeedRng& rng) {
    if (style == 2) {
        // Sculpted ribbed conifer cone perched or nodding along bough
        float h = scale * rng.range(0.18f, 0.30f);
        float r = h * 0.40f;
        Vec3 tilt = norm3({rng.range(-0.35f, 0.35f), -0.92f, rng.range(-0.35f, 0.35f)});
        add_tapered_tube(mesh,
                         {anchor, anchor + tilt * (h * 0.32f), anchor + tilt * (h * 0.72f), anchor + tilt * h},
                         {r * 0.20f, r * 0.95f, r * 0.80f, r * 0.12f},
                         7, stemSlot, 2.0f, 0.0f, 3.0f, 5, 0.14f, 0.55f, 0.92f);
        return;
    }
    float pedLen = scale * ((style == 1) ? rng.range(0.45f, 1.05f) : rng.range(0.18f, 0.42f));
    Vec3 sway = {rng.range(-0.08f, 0.08f) * pedLen, 0.0f, rng.range(-0.08f, 0.08f) * pedLen};
    Vec3 pMid = anchor + sway * 0.5f + Vec3{0, -pedLen * 0.5f, 0};
    Vec3 pTop = anchor + sway + Vec3{0, -pedLen, 0};
    add_tapered_tube(mesh, {anchor, pMid, pTop}, {0.012f * scale, 0.008f * scale, 0.010f * scale},
                     4, stemSlot, 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.55f, 0.85f);

    float podH = scale * ((style == 1) ? rng.range(0.28f, 0.46f) : rng.range(0.20f, 0.34f));
    float podR = podH * ((style == 1) ? 0.44f : 0.48f);
    float podEmiss = (style == 1) ? std::max(0.85f, emiss * 1.45f) : emiss * 0.35f;
    add_tapered_tube(mesh,
                     {pTop,
                      pTop + Vec3{0, -podH * 0.25f, 0},
                      pTop + Vec3{0, -podH * 0.62f, 0},
                      pTop + Vec3{0, -podH * 0.88f, 0},
                      pTop + Vec3{0, -podH, 0}},
                     {podR * 0.16f, podR * 0.85f, podR * 1.05f, podR * 0.62f, podR * 0.08f},
                     8, matSlot, 2.0f, podEmiss, 2.0f, (style == 1 ? 6 : 5), 0.16f, 0.72f, 1.0f);
}

// Sculpted 3D Tiered Shelf / Bracket Fungi clinging horizontally to tree trunks!
inline void add_3d_trunk_bracket(MeshData& mesh, Vec3 anchor, Vec3 outDir, float radius,
                                 float matSlot, float emiss, SeedRng& rng) {
    Vec3 fwd = norm3({outDir.x, 0.0f, outDir.z});
    if (len3(fwd) < 0.1f) fwd = {1, 0, 0};
    Vec3 rt = {-fwd.z, 0.0f, fwd.x};
    int shelves = rng.range_int(2, 3);
    for (int sh = 0; sh < shelves; ++sh) {
        float sc = radius * (1.0f - 0.24f * float(sh)) * rng.range(0.82f, 1.18f);
        Vec3 org = anchor + Vec3{0, float(sh) * radius * 0.36f, 0} + rt * (rng.range(-0.35f, 0.35f) * radius);
        const int segs = 7;
        uint32_t ctrT = mesh.add_vert(false, org + Vec3{0, sc * 0.14f, 0}, {0, 1, 0}, 0.5f, 0.5f, matSlot, 2.0f, emiss * 0.5f, 0.52f);
        uint32_t ctrB = mesh.add_vert(false, org - Vec3{0, sc * 0.08f, 0}, {0, -1, 0}, 0.5f, 0.5f, matSlot, 2.0f, emiss * 1.1f, 0.40f);
        uint32_t rimStart = uint32_t(mesh.opaqueVerts.size());
        for (int i = 0; i <= segs; ++i) {
            float fr = (float(i) / float(segs)) - 0.5f;
            float a = fr * 2.55f;
            float wave = 1.0f + 0.12f * std::sin(float(i) * 2.2f);
            Vec3 d = norm3(fwd * std::cos(a) + rt * std::sin(a));
            Vec3 p = org + d * (sc * wave) + Vec3{0, sc * 0.06f * std::sin(float(i) * 1.8f), 0};
            mesh.add_vert(false, p, norm3(d * 0.35f + Vec3{0, 0.92f, 0}),
                          0.5f + 0.45f * std::cos(a), 0.5f + 0.45f * std::sin(a),
                          matSlot, 2.0f, emiss, 0.92f);
        }
        for (int i = 0; i < segs; ++i) {
            mesh.add_tri(false, ctrT, rimStart + uint32_t(i + 1), rimStart + uint32_t(i));
            mesh.add_tri(false, ctrB, rimStart + uint32_t(i), rimStart + uint32_t(i + 1));
        }
    }
}

// Lightweight 3D 5-Petal Canopy Blossom (blooming directly in tree canopies, shrubs & cacti!)
inline void add_3d_canopy_blossom(MeshData& mesh, Vec3 center, Vec3 axis, float radius,
                                  float matSlot, float emiss, SeedRng& rng) {
    Vec3 up = norm3(axis);
    Vec3 ref = (std::fabs(up.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 rt = norm3(cross3(ref, up));
    Vec3 fw = norm3(cross3(up, rt));
    float a0 = rng.range(0.0f, 6.283f);
    const int nP = 5;
    for (int p = 0; p < nP; ++p) {
        float a = a0 + (float(p) / float(nP)) * 6.2831853f;
        Vec3 d = rt * std::cos(a) + fw * std::sin(a);
        Vec3 s = fw * std::cos(a) - rt * std::sin(a);
        Vec3 pMid = center + d * (radius * 0.56f) + up * (radius * 0.24f);
        Vec3 pTip = center + d * radius + up * (radius * 0.34f);
        float hw = radius * 0.34f;
        Vec3 n = norm3(up * 0.85f - d * 0.30f);
        float uC = 0.5f + 0.34f * std::cos(a), vC = 0.5f + 0.34f * std::sin(a);
        uint32_t v0 = mesh.add_vert(true, center, up, 0.5f, 0.5f, matSlot, 3.0f, emiss * 1.15f, 0.72f);
        uint32_t vL = mesh.add_vert(true, pMid - s * hw, n, 0.5f + 0.28f * std::cos(a - 0.3f), 0.5f + 0.28f * std::sin(a - 0.3f), matSlot, 3.0f, emiss, 0.92f);
        uint32_t vR = mesh.add_vert(true, pMid + s * hw, n, 0.5f + 0.28f * std::cos(a + 0.3f), 0.5f + 0.28f * std::sin(a + 0.3f), matSlot, 3.0f, emiss, 0.92f);
        uint32_t vT = mesh.add_vert(true, pTip, norm3(up + d * 0.25f), uC, vC, matSlot, 3.0f, emiss, 1.0f);
        mesh.add_tri(true, v0, vL, vT);
        mesh.add_tri(true, v0, vT, vR);
    }
}

// Dichotomous Ribbed 3D Coral/Antler Terminal Organ + Glowing/Colored Flared Spore-Cups!
inline void add_3d_coral_antler(MeshData& mesh, Vec3 origin, Vec3 dir, float scale,
                                float bodySlot, float tipSlot, float emiss, int detailLevel, SeedRng& rng) {
    Vec3 d0 = norm3(dir);
    Vec3 ref = (std::fabs(d0.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 rt = norm3(cross3(ref, d0));
    Vec3 fw = norm3(cross3(d0, rt));
    int prongs = (detailLevel >= 2) ? 3 : 2;
    float yaw0 = rng.range(0.0f, 6.283f);
    for (int i = 0; i < prongs; ++i) {
        float a = yaw0 + (float(i) / float(prongs)) * 6.2831853f + rng.range(-0.3f, 0.3f);
        Vec3 pDir = norm3(d0 * 0.65f + (rt * std::cos(a) + fw * std::sin(a)) * 0.72f + Vec3{0, 0.25f, 0});
        float len = scale * rng.range(0.85f, 1.32f);
        Vec3 p1 = origin + pDir * (len * 0.55f);
        Vec3 p2 = p1 + norm3(pDir + Vec3{0, 0.55f, 0}) * (len * 0.52f);
        float r0 = scale * 0.16f;
        add_tapered_tube(mesh, {origin, p1, p2}, {r0, r0 * 0.80f, r0 * 0.62f},
                         7, bodySlot, 2.0f, std::max(0.35f, emiss * 0.95f), 1.4f, 6, 0.16f, 0.68f, 1.0f);
        // Sculpted flared glowing spore-trumpet cup at each antler prong tip!
        Vec3 tipDir = norm3(p2 - p1);
        add_tapered_tube(mesh, {p2, p2 + tipDir * (r0 * 1.5f), p2 + tipDir * (r0 * 2.5f)},
                         {r0 * 0.58f, r0 * 1.65f, r0 * 0.28f},
                         7, tipSlot, 2.0f, std::max(0.65f, emiss * 1.55f), 2.0f, 6, 0.12f, 0.82f, 1.0f);
    }
}

// Banyan / Mangrove Aerial Prop-Root curving from sweeping mid-branch down into the terrain!
inline void emit_prop_root(MeshData& mesh, Vec3 branchPos, float groundY, float baseRad,
                           float barkSlot, SeedRng& rng) {
    float drop = branchPos.y - groundY;
    if (drop < 1.2f || drop > 12.0f) return;
    Vec3 drift = {rng.range(-0.45f, 0.45f), 0.0f, rng.range(-0.45f, 0.45f)};
    std::vector<Vec3> pts(5);
    std::vector<float> rads(5);
    for (int i = 0; i <= 4; ++i) {
        float t = float(i) / 4.0f;
        float sway = std::sin(t * 3.14159f) * 0.22f;
        pts[i] = {branchPos.x + drift.x * t + sway * rng.range(-0.5f, 0.5f),
                  branchPos.y - drop * t - (i == 4 ? 0.28f : 0.0f),
                  branchPos.z + drift.z * t};
        float flare = (i == 4) ? 1.65f : ((i == 0) ? 1.35f : 0.92f);
        rads[i] = baseRad * flare;
    }
    add_tapered_tube(mesh, pts, rads, 5, barkSlot, 2.0f, 0.0f, 0.7f, 0, 0.0f, 0.52f, 0.75f);
}

// Graceful Draped Weeping Leafy / Beaded Curtain hanging vertically with subtle wind drift!
inline void emit_weeping_curtain(MeshData& mesh, Vec3 anchor, float length, float width,
                                 Vec3 windVec, float matSlot, float emiss, int detailLevel, SeedRng& rng) {
    int segs = (detailLevel >= 2) ? 3 : 2;
    Vec3 dir = norm3(Vec3{windVec.x * 0.45f + rng.range(-0.08f, 0.08f), -1.0f,
                          windVec.z * 0.45f + rng.range(-0.08f, 0.08f)});
    float yaw = rng.range(0.0f, 6.283f);
    Vec3 side = norm3(Vec3{std::cos(yaw), 0.0f, std::sin(yaw)});
    add_keeled_frond(mesh, anchor, dir, side, length, width * 1.25f, 0.04f, 0.28f, matSlot, emiss, segs, 0.46f, 0.96f, 0.0f, rng.range(-0.5f, 0.5f));
}

inline void emit_tree_organ(MeshData& mesh, const TreeGenome& g, Vec3 pos, Vec3 limbDir,
                            Vec3 crownCtr, float crownRad, float sc, float localScale,
                            int detailLevel, SeedRng& rng) {
    float oSc = g.organScale * sc * localScale;
    Vec3 windVec = {std::cos(g.windFlagAngle) * g.windFlagStrength, 0.0f, std::sin(g.windFlagAngle) * g.windFlagStrength};

    if (g.organKind == ORGAN_TWIG_SPRAY) {
        int cnt = std::max(2, g.organPerTwig - (2 - detailLevel));
        int segs = (detailLevel >= 2) ? 3 : 2;
        add_foliage_cluster(mesh, pos, crownCtr, crownRad, oSc, g.organAspect,
                            g.organFold, g.organDroop, float(g.leafMatSlot),
                            g.biolumStrength, rng, cnt, segs);
        // Optional 3D canopy blossoms blooming right inside the sunlit foliage shell!
        if (g.canopyBlossomDensity > 0.15f && detailLevel >= 1 && rng.chance(g.canopyBlossomDensity)) {
            int nBl = (detailLevel >= 2) ? rng.range_int(3, 5) : 1;
            for (int b = 0; b < nBl; ++b) {
                Vec3 bOff = {rng.range(-0.48f, 0.48f) * oSc, rng.range(0.02f, 0.45f) * oSc, rng.range(-0.48f, 0.48f) * oSc};
                add_3d_canopy_blossom(mesh, pos + bOff, norm3(bOff + Vec3{0, 0.65f, 0}),
                                      oSc * rng.range(0.18f, 0.30f), float(g.blossomMatSlot), g.biolumStrength, rng);
            }
        }
        // Optional weeping leafy veil curtains cascading down from outer twigs!
        if (g.curtainDensity > 0.20f && detailLevel >= 1 && rng.chance(g.curtainDensity * 0.62f)) {
            emit_weeping_curtain(mesh, pos + Vec3{0, -0.05f, 0},
                                 g.curtainLength * sc * rng.range(0.68f, 1.25f),
                                 oSc * 0.62f, windVec, float(g.leafMatSlot), g.biolumStrength, detailLevel, rng);
        }
    } else if (g.organKind == ORGAN_NEEDLE_BOUGH) {
        Vec3 dir = norm3(limbDir + windVec * 0.35f);
        Vec3 side = norm3(cross3({0, 1, 0}, dir));
        if (len3(side) < 0.1f) side = {1, 0, 0};
        Vec3 rel = pos - crownCtr;
        float aoIn  = std::clamp(0.32f + 0.34f * (len3(rel) / std::max(crownRad, 0.5f)), 0.28f, 0.78f);
        float aoOut = std::clamp(aoIn + 0.34f, 0.55f, 1.0f);
        int segs = (detailLevel >= 2) ? 3 : 2;
        add_keeled_frond(mesh, pos - dir * (oSc * 0.22f), dir, side, oSc * 1.32f, oSc * g.organAspect * 1.08f,
                         g.organDroop, g.organFold, float(g.leafMatSlot), g.biolumStrength,
                         segs, aoIn, aoOut, g.tipUpturn, rng.range(-0.18f, 0.18f));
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
    } else if (g.organKind == ORGAN_ARCHING_FROND || g.organKind == ORGAN_PINNATE_3D) {
        int nFronds = std::max(5, g.organPerTwig - (2 - detailLevel) * 2);
        int segs = (detailLevel >= 2) ? 5 : 3;
        float yaw0 = rng.range(0.0f, 6.283f);
        for (int i = 0; i < nFronds; ++i) {
            float fr = float(i) / float(nFronds);
            float a = yaw0 + float(i) * 2.399963f + rng.range(-0.14f, 0.14f);
            float elev = -0.06f + 0.72f * fr;
            Vec3 dir = norm3(Vec3{std::cos(a), elev, std::sin(a)} + windVec * 0.30f);
            Vec3 side = norm3(cross3({0, 1, 0}, dir));
            if (len3(side) < 0.1f) side = {1, 0, 0};
            float fLen = oSc * rng.range(0.84f, 1.18f);
            if (g.organKind == ORGAN_PINNATE_3D) {
                add_3d_compound_frond(mesh, pos + Vec3{0, -0.05f, 0}, dir, side,
                                      fLen, fLen * g.organAspect * 1.15f,
                                      g.organDroop * (1.28f - 0.52f * fr), g.organFold,
                                      float(g.leafMatSlot), float(g.barkMatSlot), g.biolumStrength,
                                      (detailLevel >= 2 ? 9 : 5), detailLevel);
            } else {
                add_keeled_frond(mesh, pos + Vec3{0, -0.06f, 0}, dir, side,
                                 fLen, fLen * g.organAspect, g.organDroop * (1.30f - 0.55f * fr),
                                 g.organFold, float(g.leafMatSlot), g.biolumStrength,
                                 segs, 0.48f, 1.0f, 0.0f, rng.range(-0.22f, 0.22f));
            }
        }
    } else if (g.organKind == ORGAN_CORAL_ANTLER) {
        add_3d_coral_antler(mesh, pos, limbDir, oSc, float(g.leafMatSlot), float(g.blossomMatSlot),
                            g.biolumStrength, detailLevel, rng);
        if (g.canopyBlossomDensity > 0.2f && detailLevel >= 2 && rng.chance(g.canopyBlossomDensity)) {
            add_3d_canopy_blossom(mesh, pos + norm3(limbDir) * (oSc * 0.55f), norm3(limbDir),
                                  oSc * 0.30f, float(g.blossomMatSlot), g.biolumStrength * 1.2f, rng);
        }
    } else {
        // ORGAN_PLEATED_CAP: Sculpted dome OR goblet bio-canopy + tendrils + hanging glowing bio-lanterns!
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
        if (g.podDensity > 0.20f && detailLevel >= 1) {
            int nPods = (detailLevel >= 2) ? rng.range_int(2, 4) : 1;
            for (int k = 0; k < nPods; ++k) {
                float a = rng.range(0.0f, 6.283f);
                float r = oSc * rng.range(0.38f, 0.72f);
                add_3d_hanging_pod(mesh, pos + Vec3{std::cos(a) * r, -0.10f, std::sin(a) * r},
                                   sc * 1.1f, g.podStyle, float(g.podMatSlot), float(g.barkMatSlot),
                                   std::max(g.biolumStrength, 0.75f), rng);
            }
        }
    }
}

inline void grow_limb_recursive(MeshData& mesh, const TreeGenome& g,
                                Vec3 startPos, Vec3 startDir, float length, float baseRad,
                                int depth, int maxDepthEff, int detailLevel,
                                Vec3 crownCtr, float crownRad, float sc, float groundYBase,
                                const PlanetGenome* terrainPG, SeedRng& rng) {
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
    int di = std::clamp(depth - 1, 0, 2);
    float stepL = length / float(segs);
    float grav = g.gravitropism[di];
    float gnarl = g.gnarlLevel[di];
    Vec3 windVec = {std::cos(g.windFlagAngle) * g.windFlagStrength, 0.0f, std::sin(g.windFlagAngle) * g.windFlagStrength};

    for (int i = 1; i <= segs; ++i) {
        float t = float(i) / float(segs);
        Vec3 jitter = {rng.range(-1.0f, 1.0f) * gnarl,
                       rng.range(-0.6f, 0.6f) * gnarl,
                       rng.range(-1.0f, 1.0f) * gnarl};
        float upForce = grav * (1.0f - 0.5f * t) + g.tipUpturn * (t * t) * 1.4f;
        curDir = norm3(curDir + Vec3{0, upForce * 0.42f, 0} + windVec * (0.28f * t) + jitter * 0.35f);
        pts[i] = pts[i - 1] + curDir * stepL;
        rads[i] = baseRad * (1.0f - 0.72f * t);
    }

    float aoB = 0.48f + 0.14f * float(depth);
    float aoT = std::min(1.0f, aoB + 0.28f);
    add_tapered_tube(mesh, pts, rads, radSegs, float(g.barkMatSlot), 2.0f, 0.0f, 0.65f, 0, 0.0f, aoB, aoT);

    // Optional Banyan / Mangrove Aerial Prop-Roots dropping from primary sweeping boughs straight into terrain!
    if (depth == 1 && g.propRootDensity > 0.20f && detailLevel >= 1 && rng.chance(g.propRootDensity)) {
        int idx = rng.range_int(std::max(1, segs / 2), segs);
        Vec3 rp = pts[idx];
        float gY = terrainPG ? eval_planet_height(*terrainPG, rp.x, rp.z) : groundYBase;
        emit_prop_root(mesh, rp, gY, std::max(0.055f, rads[idx] * 0.68f), float(g.barkMatSlot), rng);
    }

    // Optional Hanging 3D Seed Pods / Fruit / Lanterns / Conifer Cones along primary/secondary boughs!
    if (depth == 1 && g.podDensity > 0.22f && g.organKind != ORGAN_PLEATED_CAP && detailLevel >= 2 && rng.chance(g.podDensity * 0.65f)) {
        int idx = rng.range_int(std::max(1, segs / 2), segs);
        add_3d_hanging_pod(mesh, pts[idx] + Vec3{0, -rads[idx], 0}, sc, g.podStyle,
                           float(g.podMatSlot), float(g.barkMatSlot), g.biolumStrength, rng);
    }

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
        if (g.organKind == ORGAN_ARCHING_FROND || g.organKind == ORGAN_PINNATE_3D || g.organKind == ORGAN_PLEATED_CAP)
            nChildren = rng.chance(g.forkProb) ? 2 : 1;
        if (g.branchStrategy == BRANCH_SYMPODIAL_FORK)
            nChildren = (detailLevel >= 2) ? rng.range_int(2, 3) : 2;

        for (int c = 0; c < nChildren; ++c) {
            float attachT = (g.branchStrategy == BRANCH_SYMPODIAL_FORK)
                          ? (0.82f + 0.16f * (float(c) / float(std::max(1, nChildren - 1))))
                          : ((nChildren == 1) ? 0.95f : (0.45f + 0.50f * (float(c) / float(nChildren - 1))));
            int idx = std::clamp(int(attachT * float(segs)), 1, segs);
            Vec3 origin = pts[idx];
            Vec3 pDir = norm3(pts[idx] - pts[std::max(0, idx - 1)]);

            Vec3 ref = (std::fabs(pDir.y) < 0.90f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
            Vec3 rt = norm3(cross3(ref, pDir));
            Vec3 up = norm3(cross3(pDir, rt));
            float az = float(c) * (6.2831853f / float(std::max(1, nChildren))) + rng.range(-0.48f, 0.48f) + float(depth) * 1.1f;
            float sp = g.splitAngle[std::min(depth, 2)] * rng.range(0.76f, 1.24f);
            Vec3 cDir = norm3(pDir * std::cos(sp) + (rt * std::cos(az) + up * std::sin(az)) * std::sin(sp));

            float cLen = length * g.lengthDecay[std::min(depth, 2)] * rng.range(0.78f, 1.18f);
            // Murray's Law / Leonardo pipe-model area preservation at forks!
            float cRad = rads[idx] * g.radiusDecay * rng.range(0.88f, 1.10f);
            grow_limb_recursive(mesh, g, origin, cDir, cLen, cRad, depth + 1, maxDepthEff,
                                detailLevel, crownCtr, crownRad, sc, groundYBase, terrainPG, rng);
        }
        if (g.organKind == ORGAN_TWIG_SPRAY && depth == maxDepthEff - 1) {
            emit_tree_organ(mesh, g, pts.back(), curDir, crownCtr, crownRad, sc, 0.78f, detailLevel, rng);
        }
    } else {
        float locSc = (depth == 3) ? 0.72f : ((depth == 2) ? 0.88f : 1.0f);
        emit_tree_organ(mesh, g, pts.back(), curDir, crownCtr, crownRad, sc, locSc, detailLevel, rng);
    }
}

inline void build_procedural_tree(MeshData& mesh, const TreeGenome& g, Vec3 basePos,
                                  uint64_t instSeed, int detailLevel = 2,
                                  const PlanetGenome* terrainPG = nullptr) {
    SeedRng rng(instSeed ^ g.seed);
    float sc = rng.range(0.80f, 1.24f);
    float H  = g.height * sc;
    float R0 = g.trunkRadius * sc;
    int maxDepthEff = std::min(g.maxDepth, (detailLevel >= 2) ? 3 : ((detailLevel == 1) ? 2 : 1));
    if (g.organKind == ORGAN_TWIG_SPRAY && detailLevel == 0) maxDepthEff = 2;
    Vec3 windVec = {std::cos(g.windFlagAngle) * g.windFlagStrength, 0.0f, std::sin(g.windFlagAngle) * g.windFlagStrength};

    // 1. Sculpted 3D Root Buttress Fins + Terrain-Hugging Creeping Surface Roots!
    if (detailLevel >= 1 && g.rootButtresses > 0) {
        int nRoots = (detailLevel >= 2) ? g.rootButtresses : std::min(4, g.rootButtresses);
        float rYaw0 = rng.range(0.0f, 6.283f);
        for (int r = 0; r < nRoots; ++r) {
            float a = rYaw0 + (float(r) / float(nRoots)) * 6.2831853f + rng.range(-0.32f, 0.32f);
            float crawl = (g.surfaceRootCrawl > 0.1f && detailLevel >= 2) ? (1.0f + g.surfaceRootCrawl * 1.15f) : 1.0f;
            float rLen = g.rootSpread * sc * crawl * rng.range(0.75f, 1.25f);
            float rH   = R0 * rng.range(2.2f, 3.4f);
            Vec3 d = {std::cos(a), 0.0f, std::sin(a)};
            Vec3 rt = {-d.z, 0.0f, d.x};
            float snake = rng.range(-0.35f, 0.35f) * g.surfaceRootCrawl;

            const int rPtsN = 5;
            std::vector<Vec3> rPts(rPtsN);
            std::vector<float> rRads(rPtsN);
            for (int k = 0; k < rPtsN; ++k) {
                float u = float(k) / float(rPtsN - 1);
                float dist = R0 * 0.25f + u * rLen;
                float wx = basePos.x + d.x * dist + rt.x * (std::sin(u * 4.5f) * snake * rLen * 0.25f);
                float wz = basePos.z + d.z * dist + rt.z * (std::sin(u * 4.5f) * snake * rLen * 0.25f);
                float gY = terrainPG ? eval_planet_height(*terrainPG, wx, wz) : basePos.y;
                float above = rH * std::pow(1.0f - u, 2.3f) + (u > 0.35f && u < 0.85f ? R0 * 0.14f : 0.0f) - (k == rPtsN - 1 ? 0.28f : 0.0f);
                rPts[k] = {wx, gY + above, wz};
                rRads[k] = R0 * (0.44f * (1.0f - 0.80f * u));
            }
            add_tapered_tube(mesh, rPts, rRads, 6, float(g.barkMatSlot), 2.0f, 0.0f, 0.7f, 0, 0.0f, 0.44f, 0.78f);
        }
    }

    // 2. Grow 1..4 Multi-Stems (Optional Helical Braiding + Wind-Flagging + Sympodial Y-Forking!)
    float baseLeanAng = rng.range(0.0f, 6.283f);
    for (int st = 0; st < g.stemCount; ++st) {
        float stScale = (st == 0) ? 1.0f : rng.range(0.72f, 0.94f);
        float stH = H * stScale;
        if (g.branchStrategy == BRANCH_SYMPODIAL_FORK) stH *= std::clamp(g.crownStartFrac + 0.14f, 0.42f, 0.68f);
        float stR = R0 * stScale;
        float stYaw = baseLeanAng + (float(st) / float(std::max(1, g.stemCount))) * 6.2831853f + rng.range(-0.28f, 0.28f);
        float splay = (g.stemCount > 1 && g.braidTwist < 0.1f) ? g.stemSpread * rng.range(0.7f, 1.3f) : 0.0f;
        Vec3 leanDir = {std::cos(stYaw), 0.0f, std::sin(stYaw)};

        int trunkSegs = (detailLevel >= 2) ? 12 : 7;
        int radSegs   = (g.fluteRibs > 0 && detailLevel >= 2) ? 16 : ((detailLevel >= 2) ? 10 : 7);
        std::vector<Vec3> trunkPts(trunkSegs + 1);
        std::vector<float> trunkRad(trunkSegs + 1);

        Vec3 spinePos = basePos + Vec3{0, -0.38f, 0};
        Vec3 tDir = norm3({leanDir.x * std::sin(splay), std::cos(splay), leanDir.z * std::sin(splay)});
        float segL = (stH + 0.38f) / float(trunkSegs);
        float phase = rng.range(0.0f, 6.283f);

        for (int i = 0; i <= trunkSegs; ++i) {
            float t = float(i) / float(trunkSegs);
            if (i > 0) {
                float bend = g.trunkCurve * (0.35f + 0.65f * t);
                float swayX = std::sin(t * 5.2f + phase) * g.trunkGnarl;
                float swayZ = std::cos(t * 4.7f + phase * 1.3f) * g.trunkGnarl;
                tDir = norm3(tDir + Vec3{leanDir.x * bend * 0.22f + swayX * 0.22f + windVec.x * (0.34f * t),
                                         0.18f * g.apicalDominance,
                                         leanDir.z * bend * 0.22f + swayZ * 0.22f + windVec.z * (0.34f * t)});
                spinePos = spinePos + tDir * segL;
            }
            if (g.stemCount > 1 && g.braidTwist > 0.1f) {
                // Helically entwine stems around shared spine, then splay apart smoothly near top!
                float bAng = stYaw + t * g.braidTwist;
                float braidR = R0 * (0.72f + 0.85f * std::pow(t, 2.4f));
                trunkPts[i] = spinePos + Vec3{std::cos(bAng) * braidR, 0.0f, std::sin(bAng) * braidR};
            } else {
                Vec3 off0 = {leanDir.x * R0 * 0.25f * float(st > 0), 0.0f, leanDir.z * R0 * 0.25f * float(st > 0)};
                trunkPts[i] = spinePos + off0;
            }
            float flare = (i == 0) ? g.rootFlare : ((i == 1) ? (1.0f + (g.rootFlare - 1.0f) * 0.35f) : 1.0f);
            float bulge = 1.0f + g.bulgeAmp * std::exp(-std::pow((t - g.bulgePos) / 0.26f, 2.0f));
            trunkRad[i] = stR * (1.0f - (1.0f - g.trunkTaper) * t) * flare * bulge;
        }
        add_tapered_tube(mesh, trunkPts, trunkRad, radSegs, float(g.barkMatSlot), 2.0f, 0.0f, 0.55f,
                         g.fluteRibs, g.fluteAmp, 0.48f, 0.90f, g.trunkTwist);

        // Optional 3D Clustered Shelf / Bracket Fungi clinging to lower/mid trunk!
        if (st == 0 && g.trunkBracketDensity > 0.25f && detailLevel >= 2) {
            int nBr = rng.range_int(2, 4);
            for (int k = 0; k < nBr; ++k) {
                float tf = rng.range(0.18f, 0.62f);
                int idx = std::clamp(int(tf * float(trunkSegs)), 1, trunkSegs - 1);
                float ba = rng.range(0.0f, 6.283f);
                Vec3 outD = {std::cos(ba), 0.0f, std::sin(ba)};
                add_3d_trunk_bracket(mesh, trunkPts[idx] + outD * (trunkRad[idx] * 0.88f), outD,
                                     trunkRad[idx] * rng.range(0.85f, 1.45f),
                                     float(g.bracketMatSlot), g.biolumStrength * 0.5f, rng);
            }
        }

        Vec3 topPos = trunkPts.back();
        Vec3 topDir = norm3(trunkPts[trunkSegs] - trunkPts[trunkSegs - 1]);
        Vec3 crownCtr = topPos + Vec3{0, H * 0.22f, 0};
        float crRad = g.crownRadius * sc * stScale;

        // Single-depth crown-apex species (single palms, giant stalked bio-umbrellas)
        if (maxDepthEff <= 1 && (g.organKind == ORGAN_ARCHING_FROND || g.organKind == ORGAN_PINNATE_3D || g.organKind == ORGAN_PLEATED_CAP)) {
            emit_tree_organ(mesh, g, topPos, topDir, crownCtr, crRad, sc * stScale, 1.05f, detailLevel, rng);
            continue;
        }

        // Branching Architecture Dispatch!
        if (g.branchStrategy == BRANCH_SYMPODIAL_FORK) {
            // Bold Murray's-Law Y/Trident Trunk Bifurcation (ancient oaks, banyans, dragon-trees, coral-antlers!)
            int nForks = (detailLevel >= 2) ? rng.range_int(4, 5) : 3;
            float az0 = rng.range(0.0f, 6.283f);
            for (int f = 0; f < nForks; ++f) {
                float a = az0 + (float(f) / float(nForks)) * 6.2831853f + rng.range(-0.26f, 0.26f);
                float sp = g.splitAngle[0] * rng.range(0.84f, 1.16f);
                Vec3 fDir = norm3({std::cos(a) * std::sin(sp), std::cos(sp), std::sin(a) * std::sin(sp)});
                float fLen = (crRad * 0.72f + H * 0.16f) * rng.range(0.82f, 1.16f);
                float fRad = std::max(stR * 0.42f, trunkRad.back() * 0.78f);
                grow_limb_recursive(mesh, g, topPos - topDir * 0.14f, fDir, fLen, fRad, 1, maxDepthEff,
                                    detailLevel, crownCtr, crRad, sc * stScale, basePos.y, terrainPG, rng);
            }
            continue;
        }

        // Monopodial / Tiered-Pagoda / Weeping-Curtain Branching Whorls along trunk!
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
                        : (phylloAz + (float(b) / float(nB)) * 6.2831853f + float(w) * 0.85f + rng.range(-0.22f, 0.22f));
                float sp = g.splitAngle[0] * (1.0f - 0.26f * tf) * rng.range(0.84f, 1.16f);
                Vec3 bDir = norm3({std::cos(a) * std::sin(sp), std::cos(sp), std::sin(a) * std::sin(sp)});
                float bLen = crRad * env * rng.range(0.78f, 1.16f);
                grow_limb_recursive(mesh, g, bOrg, bDir, bLen, bBaseR, 1, maxDepthEff,
                                    detailLevel, crownCtr, crRad, sc * stScale, basePos.y, terrainPG, rng);
            }
        }

        // Apical crown leader / terminal spire or canopy top!
        if (g.organKind == ORGAN_PLEATED_CAP || g.organKind == ORGAN_ARCHING_FROND || g.organKind == ORGAN_PINNATE_3D) {
            emit_tree_organ(mesh, g, topPos, topDir, crownCtr, crRad, sc * stScale, 0.98f, detailLevel, rng);
        } else {
            emit_tree_organ(mesh, g, topPos + Vec3{0, 0.15f, 0}, topDir, crownCtr, crRad,
                            sc * stScale, (g.organKind == ORGAN_NEEDLE_BOUGH ? 0.62f : 0.92f), detailLevel, rng);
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

    // 3. Dispatch orthogonal 3D Corolla Geometry: Trumpet-Bell, Globe-Starburst, or Sculpted Multi-Petal Whorls!
    if (g.corolla == COROLLA_TRUMPET_BELL) {
        // True 3D flared tubular trumpet/bell corolla with pleated scalloped mouth + 3 protruding anthers!
        int rings = (detailLevel >= 2) ? 6 : 4;
        int segs  = (detailLevel >= 2) ? 14 : 10;
        float bellLen = radius * 1.65f;
        uint32_t base = uint32_t(mesh.opaqueVerts.size());
        for (int r = 0; r <= rings; ++r) {
            float t = float(r) / float(rings);
            float rad = radius * (0.14f + 0.86f * std::pow(t, 1.45f));
            float yOff = t * bellLen;
            float ao = 0.56f + 0.44f * t;
            for (int s = 0; s <= segs; ++s) {
                float a = (float(s) / float(segs)) * 6.2831853f;
                float pleat = 1.0f + 0.14f * std::sin(a * float(std::max(5, g.petalCount))) * t * t;
                Vec3 d = rt * std::cos(a) + fw * std::sin(a);
                Vec3 p = center + d * (rad * pleat) + up * yOff;
                Vec3 n = norm3(d * 0.85f + up * 0.40f);
                float uvR = 0.14f + 0.32f * t;
                mesh.add_vert(false, p, n, 0.5f + uvR * std::cos(a), 0.5f + uvR * std::sin(a),
                              float(g.blossomMatSlot), 2.0f, g.biolumStrength, ao);
            }
        }
        int stride = segs + 1;
        for (int r = 0; r < rings; ++r) {
            for (int s = 0; s < segs; ++s) {
                uint32_t i00 = base + uint32_t(r * stride + s);
                mesh.add_quad(false, i00, i00 + 1, i00 + uint32_t(stride) + 1, i00 + uint32_t(stride));
                mesh.add_quad(false, i00, i00 + uint32_t(stride), i00 + uint32_t(stride) + 1, i00 + 1);
            }
        }
        // Protruding 3D anther filaments extending from the trumpet throat!
        if (detailLevel >= 2) {
            for (int k = 0; k < 3; ++k) {
                float a = float(k) * 2.0944f;
                Vec3 d = rt * std::cos(a) + fw * std::sin(a);
                Vec3 tip = center + up * (bellLen * 1.15f) + d * (radius * 0.24f);
                add_tapered_tube(mesh, {center + up * (bellLen * 0.25f), tip},
                                 {radius * 0.025f, radius * 0.045f}, 4,
                                 float(g.blossomMatSlot), 2.0f, g.biolumStrength * 1.3f, 2.0f, 0, 0.0f, 0.8f, 1.0f);
            }
        }
        return;
    }

    if (g.corolla == COROLLA_GLOBE_SPIKE) {
        // True 3D spherical allium / protea starburst head of radiating 3D floret spikes!
        int nSpikes = (detailLevel >= 2) ? 26 : 14;
        Vec3 gCtr = center + up * (radius * 0.72f);
        float gRad = radius * 0.92f;
        for (int i = 0; i < nSpikes; ++i) {
            float y = 1.0f - (float(i) / float(std::max(1, nSpikes - 1))) * 1.55f;
            float rXY = std::sqrt(std::max(0.0f, 1.0f - y * y));
            float th = float(i) * 2.399963f;
            Vec3 d = norm3(rt * (std::cos(th) * rXY) + fw * (std::sin(th) * rXY) + up * y);
            Vec3 s = norm3(cross3(d, (std::fabs(d.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0})));
            Vec3 baseP = gCtr + d * (gRad * 0.28f);
            Vec3 tipP  = gCtr + d * gRad;
            float hw = gRad * 0.14f;
            uint32_t v0 = mesh.add_vert(false, baseP - s * hw, d, 0.50f, 0.50f, float(g.blossomMatSlot), 2.0f, g.biolumStrength, 0.65f);
            uint32_t v1 = mesh.add_vert(false, baseP + s * hw, d, 0.50f, 0.50f, float(g.blossomMatSlot), 2.0f, g.biolumStrength, 0.65f);
            uint32_t v2 = mesh.add_vert(false, tipP, d, 0.5f + 0.30f * std::cos(th), 0.5f + 0.30f * std::sin(th),
                                        float(g.blossomMatSlot), 2.0f, g.biolumStrength * 1.35f, 1.0f);
            mesh.add_tri(false, v0, v1, v2);
            mesh.add_tri(false, v0, v2, v1);
        }
        return;
    }

    // COROLLA_PETAL_WHORL: Individual sculpted 3D curved, cupped, curled, ruffled petals (1..2 staggered whorls!)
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
            // Optional 3D blossoms or hanging berries on woody shrub tips!
            if (g.accentDensity > 0.25f && detailLevel >= 1 && rng.chance(g.accentDensity)) {
                add_3d_canopy_blossom(mesh, p2 + Vec3{0, sc * 0.14f, 0}, norm3(d1 + Vec3{0, 0.6f, 0}),
                                      sc * rng.range(0.10f, 0.16f), float(g.accentMatSlot), g.biolumStrength, rng);
            }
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
        // Optional central bromeliad / yucca floral spire rising from rosette heart!
        if (g.accentDensity > 0.35f && detailLevel >= 2) {
            float spH = sc * g.heightRatio * 1.15f;
            add_tapered_tube(mesh, {basePos, basePos + Vec3{0, spH * 0.55f, 0}, basePos + Vec3{0, spH, 0}},
                             {sc * 0.032f, sc * 0.022f, sc * 0.012f}, 5, float(g.matSlot), 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.55f, 0.95f);
            for (int b = 0; b < 5; ++b) {
                float bt = 0.55f + 0.45f * (float(b) / 4.0f);
                float ba = float(b) * 2.39996f;
                Vec3 bd = norm3({std::cos(ba), 0.35f, std::sin(ba)});
                add_3d_canopy_blossom(mesh, basePos + Vec3{0, spH * bt, 0} + bd * (sc * 0.08f), bd,
                                      sc * 0.14f * (1.15f - 0.35f * bt), float(g.accentMatSlot), g.biolumStrength, rng);
            }
        }
    } else if (g.habit == HABIT_XEROPHYTE) {
        if (g.cladodeMode > 0.5f) {
            // Articulated branching flattened 3D prickly-pear succulent cladode paddles + rim blooms!
            int roots = std::clamp(g.elementCount, 2, 4);
            float yaw0 = rng.range(0.0f, 6.283f);
            auto emit_cladode = [&](Vec3 pBase, Vec3 upDir, Vec3 faceNorm, float pH, float pW, float pThick) {
                Vec3 u = norm3(upDir);
                Vec3 fn = norm3(faceNorm - u * dot3(faceNorm, u));
                if (len3(fn) < 0.1f) fn = norm3(cross3({0, 1, 0}, u));
                if (len3(fn) < 0.1f) fn = {1, 0, 0};
                Vec3 rt = norm3(cross3(u, fn));
                const int rings = 6, segs = 12;
                uint32_t base = uint32_t(mesh.opaqueVerts.size());
                for (int r = 0; r <= rings; ++r) {
                    float t = float(r) / float(rings);
                    float env = std::sin(std::pow(t, 0.78f) * 3.14159f);
                    float wCur = std::max(0.06f, env) * pW * 0.5f;
                    float thCur = std::max(0.05f, env) * pThick * 0.5f;
                    Vec3 ctr = pBase + u * (t * pH);
                    for (int s = 0; s <= segs; ++s) {
                        float a = (float(s) / float(segs)) * 6.2831853f;
                        Vec3 off = rt * (std::cos(a) * wCur) + fn * (std::sin(a) * thCur);
                        Vec3 n = norm3(rt * (std::cos(a) / std::max(wCur, 0.02f)) + fn * (std::sin(a) / std::max(thCur, 0.02f)));
                        mesh.add_vert(false, ctr + off, n, float(s) / float(segs) * 2.0f, t,
                                      float(g.matSlot), 2.0f, g.biolumStrength, 0.58f + 0.42f * t);
                    }
                }
                int stride = segs + 1;
                for (int r = 0; r < rings; ++r)
                    for (int s = 0; s < segs; ++s) {
                        uint32_t i00 = base + uint32_t(r * stride + s);
                        mesh.add_quad(false, i00, i00 + 1, i00 + uint32_t(stride) + 1, i00 + uint32_t(stride));
                    }
            };
            for (int r = 0; r < roots; ++r) {
                float a = yaw0 + float(r) * 2.39996f + rng.range(-0.3f, 0.3f);
                Vec3 d = norm3({std::cos(a) * 0.35f, 1.0f, std::sin(a) * 0.35f});
                Vec3 fn = {-std::sin(a), 0.0f, std::cos(a)};
                float h1 = sc * rng.range(0.45f, 0.68f);
                float w1 = h1 * rng.range(0.68f, 0.88f);
                Vec3 bPos = basePos + Vec3{std::cos(a) * sc * 0.14f, -0.06f, std::sin(a) * sc * 0.14f};
                emit_cladode(bPos, d, fn, h1, w1, w1 * 0.24f);
                // 2..3 child paddles budding asymmetrically along the rim!
                int nChild = (detailLevel >= 2) ? rng.range_int(2, 3) : 2;
                for (int c = 0; c < nChild; ++c) {
                    float ca = a + (c - 0.5f) * 1.15f + rng.range(-0.25f, 0.25f);
                    Vec3 cBase = bPos + d * (h1 * rng.range(0.68f, 0.92f)) + Vec3{std::cos(ca) * w1 * 0.22f, 0, std::sin(ca) * w1 * 0.22f};
                    Vec3 cDir = norm3({std::cos(ca) * 0.55f, 0.88f, std::sin(ca) * 0.55f});
                    Vec3 cFn  = {-std::sin(ca + 0.5f), 0.0f, std::cos(ca + 0.5f)};
                    float h2 = h1 * rng.range(0.68f, 0.88f);
                    emit_cladode(cBase, cDir, cFn, h2, h2 * 0.78f, h2 * 0.19f);
                    if (g.accentDensity > 0.30f && detailLevel >= 2 && rng.chance(g.accentDensity)) {
                        add_3d_canopy_blossom(mesh, cBase + cDir * (h2 * 0.96f), cDir, sc * 0.13f,
                                              float(g.accentMatSlot), g.biolumStrength, rng);
                    }
                }
            }
            return;
        }
        // Continuous morphogenetic desert succulent: barrel cluster / spiral organ-pipe / curved candelabra!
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
    } else if (g.habit == HABIT_LOTUS_SUCCULENT) {
        // True 3D Sculpted Fleshy Lotus Succulent (Golden-Angle Phyllotaxis 137.5° Thick Petals + Bloom Spire!)
        int nPetals = (detailLevel >= 2) ? g.elementCount : std::max(10, g.elementCount / 2);
        float yaw0 = rng.range(0.0f, 6.283f);
        for (int i = 0; i < nPetals; ++i) {
            float fr = float(i) / float(std::max(1, nPetals - 1)); // 0 = inner tight upright, 1 = outer splayed flat
            float a = yaw0 + float(i) * 2.39996323f;
            float elev = 1.15f - 1.02f * std::pow(fr, 0.85f);
            float pLen = sc * (0.28f + 0.68f * fr);
            float pWid = pLen * g.widthRatio * (0.85f + 0.30f * (1.0f - fr));
            float pThk = pWid * 0.34f;
            Vec3 d = norm3({std::cos(a) * std::cos(elev), std::sin(elev), std::sin(a) * std::cos(elev)});
            Vec3 rt = {-std::sin(a), 0.0f, std::cos(a)};
            Vec3 up = norm3(cross3(rt, d));
            Vec3 p0 = basePos + Vec3{std::cos(a) * (sc * 0.04f * fr), 0.03f, std::sin(a) * (sc * 0.04f * fr)};
            Vec3 pM = p0 + d * (pLen * 0.58f) + up * (pLen * 0.06f);
            Vec3 pT = p0 + d * pLen + up * (pLen * 0.16f); // fleshy upturned pointed mucronate tip!
            float ao = 0.42f + 0.58f * fr;
            // Solid 3D thick diamond-beveled succulent leaf (upper concave trough + lower convex keel!)
            uint32_t vB  = mesh.add_vert(false, p0, norm3(up), 0.50f, 0.15f, float(g.matSlot), 2.0f, g.biolumStrength, ao * 0.75f);
            uint32_t vL  = mesh.add_vert(false, pM - rt * (pWid * 0.5f) + up * (pThk * 0.25f), norm3(up - rt * 0.55f), 0.25f, 0.55f, float(g.matSlot), 2.0f, g.biolumStrength, ao);
            uint32_t vR  = mesh.add_vert(false, pM + rt * (pWid * 0.5f) + up * (pThk * 0.25f), norm3(up + rt * 0.55f), 0.75f, 0.55f, float(g.matSlot), 2.0f, g.biolumStrength, ao);
            uint32_t vK  = mesh.add_vert(false, pM - up * pThk, norm3(up * -0.8f + d * 0.4f), 0.50f, 0.55f, float(g.matSlot), 2.0f, g.biolumStrength, ao * 0.68f);
            uint32_t vT  = mesh.add_vert(false, pT, norm3(up + d * 0.55f), 0.50f, 0.92f, float(g.matSlot), 2.0f, g.biolumStrength * 1.15f, std::min(1.0f, ao + 0.15f));
            // Upper face (2 tris) + lower keeled belly (4 tris) = watertight solid 3D fleshy leaf!
            mesh.add_tri(false, vB, vL, vT);
            mesh.add_tri(false, vB, vT, vR);
            mesh.add_tri(false, vB, vK, vL);
            mesh.add_tri(false, vB, vR, vK);
            mesh.add_tri(false, vK, vT, vL);
            mesh.add_tri(false, vK, vR, vT);
        }
        // Optional tall arching succulent flower stalk sprouting from lotus center!
        if (g.accentDensity > 0.35f && detailLevel >= 2) {
            float stH = sc * 1.15f;
            float sa = rng.range(0.0f, 6.283f);
            Vec3 lean = {std::cos(sa) * stH * 0.32f, 0.0f, std::sin(sa) * stH * 0.32f};
            Vec3 s0 = basePos + Vec3{0, 0.08f, 0};
            Vec3 s1 = s0 + lean * 0.45f + Vec3{0, stH * 0.65f, 0};
            Vec3 s2 = s0 + lean + Vec3{0, stH, 0};
            add_tapered_tube(mesh, {s0, s1, s2}, {sc * 0.025f, sc * 0.018f, sc * 0.010f}, 4,
                             float(g.matSlot), 2.0f, 0.0f, 2.0f, 0, 0.0f, 0.60f, 0.95f);
            for (int b = 0; b < 4; ++b) {
                float ba = sa + float(b) * 1.57f;
                Vec3 bp = s2 + Vec3{std::cos(ba) * sc * 0.14f, -sc * 0.04f * float(b % 2), std::sin(ba) * sc * 0.14f};
                add_3d_canopy_blossom(mesh, bp, norm3({std::cos(ba) * 0.4f, 0.9f, std::sin(ba) * 0.4f}),
                                      sc * 0.14f, float(g.accentMatSlot), g.biolumStrength, rng);
            }
        }
    } else if (g.habit == HABIT_COMPOUND_FERN) {
        // True 3D Compound Pinnate Woodland Fern + Coiled 3D Spiral Fiddlehead Crosiers!
        int nFronds = std::max(5, g.elementCount - (detailLevel < 2 ? 3 : 0));
        float yaw0 = rng.range(0.0f, 6.283f);
        for (int i = 0; i < nFronds; ++i) {
            float fr = float(i) / float(std::max(1, nFronds - 1));
            float a = yaw0 + float(i) * 2.399963f + rng.range(-0.15f, 0.15f);
            float elev = 0.08f + 0.56f * fr * g.heightRatio;
            float fLen = sc * (1.12f - 0.30f * fr) * rng.range(0.86f, 1.14f);
            Vec3 dir = norm3({std::cos(a), elev, std::sin(a)});
            Vec3 side = norm3(cross3({0, 1, 0}, dir));
            if (len3(side) < 0.1f) side = {1, 0, 0};
            add_3d_compound_frond(mesh, basePos + Vec3{std::cos(a) * 0.04f, 0.02f, std::sin(a) * 0.04f},
                                  dir, side, fLen, fLen * g.widthRatio * 1.45f,
                                  g.archCurve * (1.28f - 0.45f * fr), g.vFold,
                                  float(g.matSlot), float(g.barkMatSlot), g.biolumStrength,
                                  g.tiers, detailLevel);
        }
        // Coiled 3D spiral fiddlehead crosiers unfurling from center of fern crown!
        if (g.accentDensity > 0.30f && detailLevel >= 2) {
            for (int f = 0; f < 3; ++f) {
                float a = yaw0 + float(f) * 2.094f + 0.5f;
                Vec3 out = {std::cos(a), 0.0f, std::sin(a)};
                float fH = sc * rng.range(0.32f, 0.52f);
                std::vector<Vec3> fPts;
                std::vector<float> fRads;
                for (int k = 0; k <= 8; ++k) {
                    float t = float(k) / 8.0f;
                    if (t < 0.45f) {
                        float u = t / 0.45f;
                        fPts.push_back(basePos + out * (sc * 0.05f) + Vec3{0, u * fH, 0});
                    } else {
                        // Tight golden spiral curl at crosier tip!
                        float u = (t - 0.45f) / 0.55f;
                        float ang = u * 4.8f;
                        float rC = fH * 0.24f * (1.0f - 0.72f * u);
                        Vec3 cCtr = basePos + out * (sc * 0.05f + fH * 0.22f) + Vec3{0, fH, 0};
                        fPts.push_back(cCtr - out * (std::cos(ang) * rC) + Vec3{0, std::sin(ang) * rC, 0});
                    }
                    fRads.push_back(sc * 0.024f * (1.0f - 0.62f * t));
                }
                add_tapered_tube(mesh, fPts, fRads, 5, float(g.matSlot), 2.0f, g.biolumStrength, 2.0f, 0, 0.0f, 0.50f, 0.95f);
            }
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
            build_procedural_tree(mesh, tg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64(), lod_for(wx, wz), &g);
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
            build_procedural_tree(mesh, tg, {wx, eval_planet_height(g, wx, wz), wz}, rng.next_u64(), lod_for(wx, wz), &g);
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
