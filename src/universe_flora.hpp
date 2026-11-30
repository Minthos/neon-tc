#pragma once
// =============================================================================
// universe_flora.hpp — Compact First-Principles Geological Terrain Engine +
//                      Universal Single-Grammar 3D Morphogenetic Botany Engine
//
// Replaces 6 hardcoded biome generators and 6 separate tree/flower/plant
// builders with:
//   1. eval_terrain_height(TerrainDNA, x, z)  (~85 LoC: tectonics, ridges,
//      fluvial/glacial valleys, strata mesas, Voronoi karst towers, asymmetric
//      aeolian dunes, craters, and volcanic calderas)
//   2. build_morpho_organism(MeshData, BotanyDNA, ...) (~240 LoC: ONE recursive
//      morphogenetic interpreter generating ALL Earth & extrapolated flora!)
// =============================================================================

#include "universe_genomes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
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
//   extra.y = shadeMode (0=terrain, 1=biplanar rock, 2=solid bark/organ,
//                        3=alpha-cutout foliage/blossom, 4=water/lava, 5=crystal)
//   extra.z = emissiveBoost
//   extra.w = vertexAO / terrain height / water depth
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
    // Cached 512x512x4 RGBA32F terrain geomorphology map:
    //   R = eroded + thermal-talus height, G = talusNorm, B = D8 flowNorm, A = ridgeMap01
    std::vector<float>    terrainHeight512;
    float                 terrainHalfExtent = 0.0f;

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

// =============================================================================
// 1. Unified First-Principles Geological Heightfield Engine (~85 lines!)
// =============================================================================
inline float hash21_cpu(int ix, int iz, uint32_t seed) {
    uint32_t h = uint32_t(ix) * 374761393u + uint32_t(iz) * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0xFFFFu) / 65535.0f;
}

inline float vnoise2_cpu(float x, float z, uint32_t seed) {
    int ix = int(std::floor(x)), iz = int(std::floor(z));
    float fx = x - float(ix), fz = z - float(iz);
    float ux = fx * fx * (3.0f - 2.0f * fx), uz = fz * fz * (3.0f - 2.0f * fz);
    float a = hash21_cpu(ix, iz, seed), b = hash21_cpu(ix + 1, iz, seed);
    float c = hash21_cpu(ix, iz + 1, seed), d = hash21_cpu(ix + 1, iz + 1, seed);
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uz;
}

inline float fbm2_cpu(float x, float z, uint32_t seed, int octaves = 5) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * (vnoise2_cpu(x * freq, z * freq, seed + uint32_t(i) * 97u) * 2.0f - 1.0f);
        norm += amp; amp *= 0.5f; freq *= 2.03f;
    }
    return sum / norm;
}

inline float ridged2_cpu(float x, float z, uint32_t seed, int octaves = 4) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f, weight = 1.0f;
    for (int i = 0; i < octaves; ++i) {
        float n = 1.0f - std::fabs(vnoise2_cpu(x * freq, z * freq, seed + uint32_t(i) * 131u) * 2.0f - 1.0f);
        n = n * n * weight;
        weight = std::clamp(n * 1.6f, 0.25f, 1.0f);
        sum += amp * n; norm += amp; amp *= 0.5f; freq *= 2.07f;
    }
    return sum / norm;
}

inline float smoothstep_cpu(float e0, float e1, float x) {
    float t = std::clamp((x - e0) / std::max(1e-5f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Smooth C2 quintic gradient Perlin noise (zero C1 cusps!) for clean pre-erosion mountain massifs
inline float grad_noise2_cpu(float x, float z, uint32_t seed) {
    float ixf = std::floor(x), izf = std::floor(z);
    int ix = int(ixf), iz = int(izf);
    float fx = x - ixf, fz = z - izf;
    float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    float uz = fz * fz * fz * (fz * (fz * 6.0f - 15.0f) + 10.0f);
    auto dotG = [&](int cx, int cz, float dx, float dz) -> float {
        float a = hash21_cpu(cx, cz, seed) * 6.283185307f;
        return std::cos(a) * dx + std::sin(a) * dz;
    };
    float va = dotG(ix,     iz,     fx,        fz);
    float vb = dotG(ix + 1, iz,     fx - 1.0f, fz);
    float vc = dotG(ix,     iz + 1, fx,        fz - 1.0f);
    float vd = dotG(ix + 1, iz + 1, fx - 1.0f, fz - 1.0f);
    return (va + (vb - va) * ux) + ((vc + (vd - vc) * ux) - (va + (vb - va) * ux)) * uz;
}

inline float smooth_fbm2_cpu(float x, float z, uint32_t seed, int octaves = 3, float gain = 0.28f) {
    float sum = 0.0f, amp = 1.0f, freq = 1.0f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * grad_noise2_cpu(x * freq, z * freq, seed + uint32_t(i) * 173u);
        norm += amp;
        amp *= gain;
        freq *= 2.02f;
    }
    return sum / norm;
}

// Analytical Voronoi distance (f1, f2-f1 edge) + cell random height for craggy karst monoliths
inline void voronoi2_cpu(float x, float z, uint32_t seed, float& outF1, float& outEdge, float& outCellRand) {
    int ix = int(std::floor(x)), iz = int(std::floor(z));
    float f1 = 1e9f, f2 = 1e9f, cellR = 0.5f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = ix + dx, cz = iz + dz;
            float rx = float(cx) + 0.14f + 0.72f * hash21_cpu(cx, cz, seed + 11u);
            float rz = float(cz) + 0.14f + 0.72f * hash21_cpu(cx, cz, seed + 53u);
            float d = std::sqrt((x - rx) * (x - rx) + (z - rz) * (z - rz));
            if (d < f1) { f2 = f1; f1 = d; cellR = hash21_cpu(cx, cz, seed + 97u); }
            else if (d < f2) { f2 = d; }
        }
    }
    outF1 = f1; outEdge = f2 - f1; outCellRand = cellR;
}

inline float crater_field_cpu(float x, float z, uint32_t seed, float cellSize) {
    float gx = x / cellSize, gz = z / cellSize;
    int ix = int(std::floor(gx)), iz = int(std::floor(gz));
    float out = 0.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = ix + dx, cz = iz + dz;
            if (hash21_cpu(cx, cz, seed + 7u) < 0.45f) continue;
            float ox = float(cx) + 0.2f + 0.6f * hash21_cpu(cx, cz, seed + 19u);
            float oz = float(cz) + 0.2f + 0.6f * hash21_cpu(cx, cz, seed + 37u);
            float rad = 0.22f + 0.30f * hash21_cpu(cx, cz, seed + 61u);
            float d = std::sqrt((gx - ox) * (gx - ox) + (gz - oz) * (gz - oz)) / rad;
            if (d < 1.65f) {
                float bowl = (d < 1.0f) ? (d * d - 1.0f) * 0.48f : 0.0f;
                // Crisp terraced crater inner wall + ejecta rim apron
                float rim  = std::exp(-std::pow((d - 1.02f) / 0.19f, 2.0f)) * 0.24f;
                float ring = (d < 0.88f && d > 0.45f) ? 0.045f * std::sin(d * 18.0f) : 0.0f;
                out += (bowl + rim + ring) * rad * cellSize * 0.42f;
            }
        }
    }
    return out;
}

// =============================================================================
// 1B. Runevision Phacelle Noise & Advanced Terrain Erosion Filter (MPL-2.0)
//     Based on Rune Skovbo Johansen (2025-2026):
//     https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html
//     Stateless, scale-invariant dendritic erosion with stacked fading, partial
//     unit-circle normalization, straight gullies, pointy peaks, separate ridge
//     vs crease rounding, and parallel dendritic ridgeMap output.
// =============================================================================
struct PhacelleOut {
    float cosVal;
    float sinVal;
    float sideX;
    float sideZ;
};

inline float clamp01_cpu(float x) { return std::clamp(x, 0.0f, 1.0f); }
inline float ease_out_cpu(float t) {
    float v = 1.0f - clamp01_cpu(t);
    return 1.0f - v * v;
}
inline float pow_inv_cpu(float t, float power) {
    return 1.0f - std::pow(1.0f - clamp01_cpu(t), power);
}
inline float smooth_start_cpu(float t, float smoothing) {
    if (smoothing <= 1e-6f || t >= smoothing) return t - 0.5f * smoothing;
    return 0.5f * t * t / smoothing;
}

inline PhacelleOut phacelle_noise_cpu(float px, float pz, float normDirX, float normDirZ,
                                      float freq, float offset, float normalization, uint32_t seed) {
    constexpr float TAU = 6.28318530718f;
    // Orthogonal stripe direction scaled by freq * TAU
    float sideX = -normDirZ * freq * TAU;
    float sideZ =  normDirX * freq * TAU;
    float offRad = offset * TAU;

    float pIntXf = std::floor(px), pIntZf = std::floor(pz);
    int   pIntX  = int(pIntXf),    pIntZ  = int(pIntZf);
    float pFracX = px - pIntXf,    pFracZ = pz - pIntZf;

    float phaseX = 0.0f, phaseY = 0.0f, weightSum = 0.0f;
    for (int i = -1; i <= 2; ++i) {
        int gx = pIntX + i;
        float fi = float(i);
        for (int j = -1; j <= 2; ++j) {
            int gz = pIntZ + j;
            float rx = hash21_cpu(gx, gz, seed) - 0.5f;
            float rz = hash21_cpu(gx, gz, seed ^ 0x9E3779B9u) - 0.5f;
            float vx = pFracX - fi - rx;
            float vz = pFracZ - float(j) - rz;
            float sqrDist = vx * vx + vz * vz;
            if (sqrDist >= 2.25f) continue; // exp(-2.25 * 2) < 0.01111 => weight == 0
            float weight = std::exp(-sqrDist * 2.0f) - 0.01111f;
            if (weight <= 0.0f) continue;
            weightSum += weight;
            float waveInput = vx * sideX + vz * sideZ + offRad;
            phaseX += std::cos(waveInput) * weight;
            phaseY += std::sin(waveInput) * weight;
        }
    }

    if (weightSum <= 1e-8f) return {0.0f, 0.0f, sideX, sideZ};
    float invW = 1.0f / weightSum;
    float ix = phaseX * invW, iy = phaseY * invW;
    // Partial unit-circle normalization: preserves consistent gully amplitude without loopy spikes
    float mag = std::sqrt(ix * ix + iy * iy);
    float normMag = std::max(1.0f - normalization, mag);
    float invM = (normMag > 1e-8f) ? (1.0f / normMag) : 1.0f;
    return {ix * invM, iy * invM, sideX, sideZ};
}

struct ErosionOut {
    float deltaH;
    float slopeX;
    float slopeZ;
    float magnitude;
    float ridgeMap; // [-1, +1]: -1 = sharp dendritic gully crease, +1 = sharp ridge crest
};

inline ErosionOut apply_runevision_erosion(float px, float pz, float h0, float gradX, float gradZ,
                                           float fadeTarget, const TerrainDNA& td, uint32_t seed) {
    constexpr float LACUNARITY    = 2.0f;
    constexpr float GAIN          = 0.5f;
    constexpr float CELL_SCALE    = 0.70f;
    constexpr float NORMALIZATION = 0.50f;
    constexpr float ONSET_IN      = 1.25f;
    constexpr float ONSET_OCT     = 1.25f;
    constexpr float ONSET_RM_IN   = 2.80f;
    constexpr float ONSET_RM_OCT  = 1.50f;
    constexpr float ASSUMED_SLOPE = 0.70f;

    float scale = std::max(2.0f, td.erosionScale);
    float strength = td.erosionStrength * scale;
    fadeTarget = std::clamp(fadeTarget, -1.0f, 1.0f);

    float curH = h0, curGx = gradX, curGz = gradZ;
    float freq = 1.0f / (scale * CELL_SCALE);
    float slopeLen = std::max(std::sqrt(gradX * gradX + gradZ * gradZ), 1e-10f);
    float magnitude = 0.0f;
    float roundingMult = 1.0f;

    float rIn = (td.creaseRounding + (td.ridgeRounding - td.creaseRounding) * clamp01_cpu(fadeTarget + 0.5f)) * 0.14f;
    float combiMask = ease_out_cpu(smooth_start_cpu(slopeLen * ONSET_IN, rIn * ONSET_IN));

    float ridgeMapCombiMask  = ease_out_cpu(slopeLen * ONSET_RM_IN);
    float ridgeMapFadeTarget = fadeTarget;

    // Straight-gully assumed-slope directional guide
    float gullySlopeX = (gradX / slopeLen) * ASSUMED_SLOPE;
    float gullySlopeZ = (gradZ / slopeLen) * ASSUMED_SLOPE;

    int octaves = std::clamp(td.erosionOctaves, 1, 6);
    for (int i = 0; i < octaves; ++i) {
        float gl = std::sqrt(gullySlopeX * gullySlopeX + gullySlopeZ * gullySlopeZ);
        float ndX = (gl > 1e-10f) ? (gullySlopeX / gl) : gullySlopeX;
        float ndZ = (gl > 1e-10f) ? (gullySlopeZ / gl) : gullySlopeZ;

        PhacelleOut ph = phacelle_noise_cpu(px * freq, pz * freq, ndX, ndZ,
                                            CELL_SCALE, 0.25f, NORMALIZATION, seed + uint32_t(i) * 977u);
        float sideX = ph.sideX * (-freq);
        float sideZ = ph.sideZ * (-freq);
        float sloping = std::fabs(ph.sinVal);

        // Straight gullies: unmasked sign(sin) triangle-slope propagation so tributaries branch cleanly
        float sgn = (ph.sinVal >= 0.0f) ? 1.0f : -1.0f;
        float stepG = strength * td.gullyWeight;
        gullySlopeX += sgn * sideX * stepG;
        gullySlopeZ += sgn * sideZ * stepG;

        // Gully height offset [-1, 1] and slope derivative
        float gH  = ph.cosVal;
        float gDx = ph.sinVal * sideX;
        float gDz = ph.sinVal * sideZ;

        // Stacked fading toward fadeTarget + pointy-peak gullyWeight scaling
        float gwH  = gH * td.gullyWeight;
        float fH   = fadeTarget + (gwH - fadeTarget) * combiMask;
        float fDx  = gDx * td.gullyWeight * combiMask;
        float fDz  = gDz * td.gullyWeight * combiMask;

        curH  += fH * strength;
        curGx += fDx * strength;
        curGz += fDz * strength;
        magnitude += strength;

        fadeTarget = fH;

        float rOct = (td.creaseRounding + (td.ridgeRounding - td.creaseRounding) * clamp01_cpu(ph.cosVal + 0.5f)) * roundingMult;
        float newMask = ease_out_cpu(smooth_start_cpu(sloping * ONSET_OCT, rOct * ONSET_OCT));
        combiMask = pow_inv_cpu(combiMask, td.erosionDetail) * newMask;

        // Parallel crisp dendritic ridgeMap (unweighted & unrounded)
        ridgeMapFadeTarget = ridgeMapFadeTarget + (gH - ridgeMapFadeTarget) * ridgeMapCombiMask;
        float newRmMask = ease_out_cpu(sloping * ONSET_RM_OCT);
        ridgeMapCombiMask *= newRmMask;

        strength *= GAIN;
        freq *= LACUNARITY;
        roundingMult *= LACUNARITY;
    }

    float ridgeMap = std::clamp(ridgeMapFadeTarget * (1.0f - ridgeMapCombiMask), -1.0f, 1.0f);
    return {curH - h0, curGx - gradX, curGz - gradZ, magnitude, ridgeMap};
}

struct TerrainSample {
    float height       = 0.0f;
    float ridgeMap     = 0.0f; // [-1, +1] from Runevision ErosionFilter (-1 = drainage crease, +1 = sharp ridge)
    float erosionDelta = 0.0f; // Normalized erosion displacement [-1, +1]
};

// Pre-erosion macro landform heightfield (smooth C2 tectonic massifs, rivers, caldera, karst & valley framing)
inline float eval_base_terrain_height(const TerrainDNA& td, float x, float z) {
    uint32_t s = uint32_t(td.seed ^ (td.seed >> 32));
    float fx = x * td.baseFreq, fz = z * td.baseFreq;
    bool useErosion = (td.erosionStrength > 0.005f && td.erosionOctaves > 0);

    // 1. Domain-warped tectonic folding & mountain massifs
    //    When Runevision erosion is active, feed it SMOOTH C2 quintic hills (no spiky ridged cusps!)
    //    so Phacelle ErosionFilter itself sculpts razor-crisp pyramidal peaks & branching gullies!
    float wx = smooth_fbm2_cpu(fx * 0.65f + 13.7f, fz * 0.65f - 8.2f, s + 101u, 2, 0.35f) * td.warpAmp;
    float wz = smooth_fbm2_cpu(fx * 0.65f - 5.1f,  fz * 0.65f + 19.4f, s + 211u, 2, 0.35f) * td.warpAmp;
    float h = 0.0f;
    float base = 0.0f;
    if (useErosion) {
        // Broad, smooth C2 alpine massifs (Runevision-style smooth base -> majestic eroded ridges!)
        base = smooth_fbm2_cpu(fx + wx * 0.65f, fz + wz * 0.65f, s, 3, 0.24f);
        float dome = smooth_fbm2_cpu(fx * 1.45f + wx * 0.45f, fz * 1.45f + wz * 0.45f, s + 313u, 2, 0.25f);
        // Smooth soft-abs mountain spines (C2 smooth instead of discontinuous |x| cusps!)
        float softRidge = 1.0f - std::sqrt(dome * dome + 0.08f) * 1.35f;
        h = (base * (1.0f - td.ridgeWeight * 0.55f) + softRidge * (td.ridgeWeight * 0.55f)) * td.upliftAmp * 1.18f;
    } else {
        base = fbm2_cpu(fx + wx, fz + wz, s, 5);
        float ridge = ridged2_cpu(fx * 1.18f + wx * 0.72f, fz * 1.18f + wz * 0.72f, s + 313u, 5) * 2.0f - 0.85f;
        h = (base * (1.0f - td.ridgeWeight) + ridge * td.ridgeWeight) * td.upliftAmp;
    }

    // 2. Fluvial meandering valleys, V-canyons & U-shaped glacial fjords
    if (td.riverDepth > 0.01f) {
        float rx = x * td.riverFreq + 1.15f * smooth_fbm2_cpu(x * td.riverFreq * 0.7f, z * td.riverFreq * 0.7f, s + 419u, 2, 0.35f);
        float rz = z * td.riverFreq + 1.15f * smooth_fbm2_cpu(x * td.riverFreq * 0.7f + 7.1f, z * td.riverFreq * 0.7f - 4.3f, s + 467u, 2, 0.35f);
        float rawCh = smooth_fbm2_cpu(rx, rz, s + 521u, 2, 0.30f);
        // Smooth bottom valley channel (avoids sharp zero-slope creases before erosion)
        float channel = std::sqrt(rawCh * rawCh + 0.004f);
        float carve = 1.0f - smoothstep_cpu(0.06f, 0.38f, std::pow(channel, 1.0f / std::max(0.5f, td.valleyPower)));
        h -= carve * td.riverDepth * td.upliftAmp * 0.76f;
    }

    // 3. Sculpted asymmetric craggy Voronoi karst limestone monoliths (Guilin / Ha Long)
    if (td.karstWeight > 0.01f) {
        float kwx = smooth_fbm2_cpu(x * 0.030f + 4.1f, z * 0.030f - 6.7f, s + 613u, 3, 0.35f) * 0.55f;
        float kwz = smooth_fbm2_cpu(x * 0.030f - 9.2f, z * 0.030f + 3.4f, s + 631u, 3, 0.35f) * 0.55f;
        float f1 = 0.0f, edge = 0.0f, cellR = 0.5f;
        voronoi2_cpu(x * td.karstScale + kwx, z * td.karstScale + kwz, s + 641u, f1, edge, cellR);

        float spireCore = 1.0f - smoothstep_cpu(0.05f, 0.46f, f1);
        float shoulder  = smoothstep_cpu(0.06f, 0.36f, edge) * (1.0f - smoothstep_cpu(0.24f, 0.60f, f1));
        float cragMod   = 0.78f + 0.42f * smooth_fbm2_cpu(x * 0.045f + kwx, z * 0.045f + kwz, s + 683u, 2, 0.35f);
        float rawKarst  = (std::pow(spireCore, 0.68f) * 0.82f + shoulder * 0.32f)
                        * cragMod * (0.50f + 1.02f * cellR) * td.upliftAmp * 1.20f;
        float benchU = rawKarst / 4.5f;
        float benchF = benchU - std::floor(benchU);
        float karstH = (std::floor(benchU) + smoothstep_cpu(0.18f, 0.82f, benchF) * 0.65f + benchF * 0.35f) * 4.5f;

        float valleyFloor = base * 2.2f - 1.2f;
        h = valleyFloor * (1.0f - 0.10f * td.karstWeight) + karstH * td.karstWeight;
    }

    // 4. Central volcanic caldera rim + basin (pre-erosion so radial gullies carve down the cone!)
    if (td.calderaRadius > 4.0f) {
        float d = std::sqrt((x - 10.0f) * (x - 10.0f) + (z + 8.0f) * (z + 8.0f)) / td.calderaRadius;
        float basin = (1.0f - smoothstep_cpu(0.25f, 0.95f, d)) * (td.upliftAmp * 0.65f);
        float rim   = std::exp(-std::pow((d - 1.05f) / 0.24f, 2.0f)) * (td.upliftAmp * 0.72f);
        h += rim - basin;
    }

    // 5. Gentle valley amphitheater framing so showcase vistas rise majestically around the foreground
    float rDist = std::sqrt(x * x + z * z);
    h += smoothstep_cpu(24.0f, 132.0f, rDist) * (td.upliftAmp * 0.48f) - 0.8f;
    return h;
}

inline TerrainSample eval_terrain_sample(const TerrainDNA& td, float x, float z) {
    uint32_t s = uint32_t(td.seed ^ (td.seed >> 32));
    float h = eval_base_terrain_height(td, x, z);
    TerrainSample out{};
    out.height = h;

    // 6. Runevision Phacelle Noise & Advanced Terrain Erosion Filter!
    if (td.erosionStrength > 0.005f && td.erosionOctaves > 0) {
        // Central difference over 1.2m gives a rock-solid smooth gradient for directional gullies
        const float eps = 1.20f;
        float hL = eval_base_terrain_height(td, x - eps, z);
        float hR = eval_base_terrain_height(td, x + eps, z);
        float hD = eval_base_terrain_height(td, x, z - eps);
        float hU = eval_base_terrain_height(td, x, z + eps);
        float gx = (hR - hL) / (2.0f * eps);
        float gz = (hU - hD) / (2.0f * eps);

        float valleyAlt = -0.32f * td.upliftAmp - 2.0f;
        float peakAlt   =  0.95f * td.upliftAmp + 4.0f;
        float fadeTarget = std::clamp(((h - valleyAlt) / std::max(1.0f, peakAlt - valleyAlt)) * 2.0f - 1.0f, -1.0f, 1.0f);

        ErosionOut er = apply_runevision_erosion(x, z, h, gx, gz, fadeTarget, td, s + 1709u);
        // Runevision TERRAIN_HEIGHT_OFFSET = (-0.40, 0.48): preserves both peak height & valley floors cleanly!
        float offset = (-0.40f * 0.52f + (-fadeTarget) * 0.48f) * er.magnitude;
        h += er.deltaH + offset;
        out.ridgeMap = er.ridgeMap;
        out.erosionDelta = (er.magnitude > 1e-4f) ? std::clamp(er.deltaH / er.magnitude, -1.0f, 1.0f) : 0.0f;
    }

    // 7. Stratigraphic sedimentary caprock mesas + concave talus aprons (carved cleanly by pre-strata erosion!)
    if (td.strataSteps > 0.5f) {
        float stepH = std::max(2.0f, td.upliftAmp / td.strataSteps);
        float u = h / stepH;
        float fl = std::floor(u), fr = u - fl;
        float sh = 0.04f + 0.24f * (1.0f - std::clamp(td.strataSharpness, 0.0f, 1.0f));
        float cliff = smoothstep_cpu(0.58f - sh, 0.76f + sh, fr);
        float talus = fr * fr * 0.28f;
        float stepped = fl + talus * (1.0f - cliff) + cliff;
        float flute = (ridged2_cpu(x * 0.09f, z * 0.09f, s + 577u, 3) - 0.5f) * 0.16f;
        h = (stepped * 0.82f + u * 0.18f + flute * cliff * (1.0f - cliff) * 2.6f) * stepH;
    }

    // 8. Razor-crested sinuous asymmetric aeolian barchan sand dunes / glacial sastrugi!
    if (td.duneAmp > 0.05f) {
        float ca = std::cos(td.duneAngle), sa = std::sin(td.duneAngle);
        float along  = (x * ca + z * sa) * td.duneFreq;
        float across = (-x * sa + z * ca) * td.duneFreq * 0.28f;
        float warpD  = 2.8f * fbm2_cpu(across + 3.1f, along * 0.22f, s + 751u, 3);
        float phase  = along * 6.283185f + warpD;
        float asymWave = std::sin(phase + 0.56f * std::sin(phase));
        float sharpRidge = 1.0f - std::fabs(std::sin((phase + 0.35f * std::sin(phase)) * 0.5f));
        float duneProf = (0.5f + 0.5f * asymWave) * 0.58f + std::pow(sharpRidge, 1.35f) * 0.42f;
        float sub = 0.11f * std::sin(phase * 2.2f + 0.8f);
        h += (duneProf - 0.42f + sub) * td.duneAmp;
        if (td.duneAmp > 4.0f) {
            float ox = (x + 4.0f) * 0.052f, oz = (z + 6.0f) * 0.044f;
            float d2 = ox * ox + oz * oz;
            float oasisDep = std::exp(-d2 * 1.85f) * 9.5f;
            h = h * (1.0f - 0.65f * std::exp(-d2 * 2.2f)) - oasisDep + 1.8f;
        }
    }

    // 9. Analytical multi-scale impact craters
    if (td.craterWeight > 0.01f) {
        h += (crater_field_cpu(x, z, s + 821u, 52.0f) + 0.48f * crater_field_cpu(x, z, s + 911u, 18.0f)
            + 0.24f * crater_field_cpu(x, z, s + 977u, 7.5f)) * td.craterWeight;
    }

    // 10. Subtle high-frequency bedrock crags (gentle on eroded worlds so Phacelle ribs dominate!)
    float microAmp = (td.duneAmp > 4.0f) ? 0.08f
                   : ((td.erosionStrength > 0.05f) ? 0.22f : (0.48f + 0.65f * td.ridgeWeight));
    h += (ridged2_cpu(x * 0.11f, z * 0.11f, s + 1091u, 3) - 0.46f) * microAmp;

    out.height = h;
    return out;
}

inline float eval_terrain_height(const TerrainDNA& td, float x, float z) {
    return eval_terrain_sample(td, x, z).height;
}

inline TerrainSample eval_terrain_sample(const PlanetGenome& p, float x, float z) {
    return eval_terrain_sample(p.terrain, x, z);
}

inline float eval_terrain_height(const PlanetGenome& p, float x, float z) {
    return eval_terrain_sample(p.terrain, x, z).height;
}

inline Vec3 eval_terrain_normal(const PlanetGenome& p, float x, float z) {
    const float e = 0.28f;
    float hL = eval_terrain_height(p, x - e, z), hR = eval_terrain_height(p, x + e, z);
    float hD = eval_terrain_height(p, x, z - e), hU = eval_terrain_height(p, x, z + e);
    return norm3({hL - hR, 2.0f * e, hD - hU});
}

// =============================================================================
// 2. High-Detail Multithreaded Eroded Terrain Mesh (512x512 w/ Baked RidgeMap
//    & Curvature!), Liquid Surface & Fractured Mineral Boulders
// =============================================================================
inline void build_terrain_mesh(MeshData& mesh, const PlanetGenome& p, float halfExtent = 135.0f, int gridN = 512) {
    uint32_t baseV = uint32_t(mesh.opaqueVerts.size());
    float step = (2.0f * halfExtent) / float(gridN);
    int stride = gridN + 1;
    size_t totalVerts = size_t(stride) * size_t(stride);
    std::vector<float> H(totalVerts);
    std::vector<float> RM(totalVerts);
    const bool hasErosion = (p.terrain.erosionStrength > 0.005f && p.terrain.erosionOctaves > 0);

    // 1. Multithreaded evaluation of uniform 512x512 Phacelle-eroded heightfield
    unsigned int numThreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    auto evalParallel = [&](auto&& fn) {
        if (numThreads > 1u) {
            std::vector<std::thread> workers;
            workers.reserve(numThreads);
            for (unsigned int t = 0; t < numThreads; ++t) {
                int zStart = int((size_t(stride) * t) / numThreads);
                int zEnd   = int((size_t(stride) * (t + 1)) / numThreads);
                workers.emplace_back([&, zStart, zEnd]() { fn(zStart, zEnd); });
            }
            for (auto& w : workers) w.join();
        } else {
            fn(0, stride);
        }
    };

    evalParallel([&](int zStart, int zEnd) {
        for (int iz = zStart; iz < zEnd; ++iz) {
            float z = -halfExtent + float(iz) * step;
            size_t rowOff = size_t(iz) * size_t(stride);
            for (int ix = 0; ix <= gridN; ++ix) {
                float x = -halfExtent + float(ix) * step;
                TerrainSample ts = eval_terrain_sample(p.terrain, x, z);
                H[rowOff + size_t(ix)]  = ts.height;
                RM[rowOff + size_t(ix)] = ts.ridgeMap;
            }
        }
    });

    // 2. Wave 3A: Iterative Thermal Erosion Talus/Scree Deposition (angle-of-repose cliff aprons!)
    std::vector<float> H0 = H;
    std::vector<float> talusAcc(totalVerts, 0.0f);
    const bool doThermal = (p.terrain.duneAmp < 3.5f && (p.terrain.upliftAmp > 6.0f || p.terrain.erosionStrength > 0.04f));
    if (doThermal) {
        float reposeTan = (p.terrain.karstWeight > 0.3f || p.terrain.strataSteps > 1.0f) ? 1.42f : 0.86f;
        float thresh = step * reposeTan;
        std::vector<float> dH(totalVerts, 0.0f);
        for (int iter = 0; iter < 6; ++iter) {
            std::fill(dH.begin(), dH.end(), 0.0f);
            for (int iz = 1; iz < gridN; ++iz) {
                size_t row = size_t(iz) * size_t(stride);
                for (int ix = 1; ix < gridN; ++ix) {
                    size_t c = row + size_t(ix);
                    float hc = H[c];
                    const size_t nIdx[4] = {c - 1, c + 1, c - size_t(stride), c + size_t(stride)};
                    float diffs[4], dSum = 0.0f, dMax = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        float df = hc - H[nIdx[k]];
                        diffs[k] = (df > thresh) ? (df - thresh) : 0.0f;
                        dSum += diffs[k];
                        dMax = std::max(dMax, diffs[k]);
                    }
                    if (dSum > 1e-5f) {
                        float move = 0.24f * dMax;
                        dH[c] -= move;
                        float invSum = move / dSum;
                        for (int k = 0; k < 4; ++k) {
                            if (diffs[k] > 0.0f) {
                                float dep = diffs[k] * invSum;
                                dH[nIdx[k]] += dep;
                                talusAcc[nIdx[k]] += dep;
                            }
                        }
                    }
                }
            }
            for (size_t i = 0; i < totalVerts; ++i) H[i] += dH[i];
        }
    }

    // 3. Wave 3A: O(N) Bucket-Sorted D8 Hydrological Flow Accumulation Map!
    std::vector<float> flowAcc(totalVerts, 1.0f);
    {
        float minH = H[0], maxH = H[0];
        for (float v : H) { minH = std::min(minH, v); maxH = std::max(maxH, v); }
        float invRange = 255.0f / std::max(1e-3f, maxH - minH);
        std::array<std::vector<uint32_t>, 256> bins;
        for (auto& b : bins) b.reserve(totalVerts / 128u);
        for (size_t i = 0; i < totalVerts; ++i) {
            int bi = std::clamp(int((H[i] - minH) * invRange), 0, 255);
            bins[size_t(bi)].push_back(uint32_t(i));
        }
        const int dx8[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
        const int dz8[8] = {0, 0, -1, 1, -1, -1, 1, 1};
        const float invD8[8] = {1.0f, 1.0f, 1.0f, 1.0f, 0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f};
        for (int bi = 255; bi >= 0; --bi) {
            for (uint32_t idx : bins[size_t(bi)]) {
                int iz = int(idx) / stride;
                int ix = int(idx) - iz * stride;
                if (ix <= 0 || ix >= gridN || iz <= 0 || iz >= gridN) continue;
                float hc = H[idx];
                float bestSlope = 0.0f;
                int bestIdx = -1;
                for (int k = 0; k < 8; ++k) {
                    int ni = (iz + dz8[k]) * stride + (ix + dx8[k]);
                    float sl = (hc - H[size_t(ni)]) * invD8[k];
                    if (sl > bestSlope) { bestSlope = sl; bestIdx = ni; }
                }
                if (bestIdx >= 0) flowAcc[size_t(bestIdx)] += flowAcc[idx];
            }
        }
    }

    // Export 512x512x4 RGBA32F GPU terrain geomorphology map (Height, TalusNorm, D8FlowNorm, RidgeMap01)!
    mesh.terrainHalfExtent = halfExtent;
    mesh.terrainHeight512.resize(512u * 512u * 4u);
    for (int iz = 0; iz < 512; ++iz) {
        int sz = (iz * gridN) / 511;
        for (int ix = 0; ix < 512; ++ix) {
            int sx = (ix * gridN) / 511;
            size_t si = size_t(sz * stride + sx);
            size_t di = (size_t(iz) * 512u + size_t(ix)) * 4u;
            float tNorm = std::clamp(talusAcc[si] * 1.15f, 0.0f, 1.0f);
            float fNorm = std::clamp((std::log2(1.0f + flowAcc[si]) - 1.5f) / 7.5f, 0.0f, 1.0f);
            float rNorm = hasErosion ? std::clamp(RM[si] * 0.5f + 0.5f, 0.0f, 1.0f) : 0.5f;
            mesh.terrainHeight512[di + 0u] = H[si];
            mesh.terrainHeight512[di + 1u] = tNorm;
            mesh.terrainHeight512[di + 2u] = fNorm;
            mesh.terrainHeight512[di + 3u] = rNorm;
        }
    }

    // 4. Wave 3B: Camera-Warped 512x512 Foreground-Dense Terrain Mesh (~2.4x sharper foreground silhouette!)
    auto warpCoord = [&](float u, float focus) -> float {
        float fc = focus / halfExtent;
        float d  = u - fc;
        float s  = (d >= 0.0f) ? 1.0f : -1.0f;
        float span = (d >= 0.0f) ? (1.0f - fc) : (1.0f + fc);
        float t  = std::clamp(std::fabs(d) / std::max(1e-4f, span), 0.0f, 1.0f);
        float tw = 0.42f * t + 0.58f * t * t * t;
        return (fc + s * span * tw) * halfExtent;
    };

    std::vector<float> WX(stride), WZ(stride);
    for (int i = 0; i <= gridN; ++i) {
        float u = -1.0f + 2.0f * float(i) / float(gridN);
        WX[size_t(i)] = warpCoord(u, 0.0f);
        WZ[size_t(i)] = warpCoord(u, 14.0f);
    }

    auto sampleBilinearDelta = [&](float wx, float wz) -> float {
        float fx = std::clamp((wx + halfExtent) / step, 0.0f, float(gridN) - 1e-3f);
        float fz = std::clamp((wz + halfExtent) / step, 0.0f, float(gridN) - 1e-3f);
        int x0 = int(fx), z0 = int(fz);
        int x1 = std::min(x0 + 1, gridN), z1 = std::min(z0 + 1, gridN);
        float tx = fx - float(x0), tz = fz - float(z0);
        auto dAt = [&](int ix, int iz) {
            size_t i = size_t(iz * stride + ix);
            return H[i] - H0[i];
        };
        float a = dAt(x0, z0) * (1.0f - tx) + dAt(x1, z0) * tx;
        float b = dAt(x0, z1) * (1.0f - tx) + dAt(x1, z1) * tx;
        return a * (1.0f - tz) + b * tz;
    };

    std::vector<float> WH(totalVerts), WRM(totalVerts);
    evalParallel([&](int zStart, int zEnd) {
        for (int iz = zStart; iz < zEnd; ++iz) {
            float z = WZ[size_t(iz)];
            size_t rowOff = size_t(iz) * size_t(stride);
            for (int ix = 0; ix <= gridN; ++ix) {
                float x = WX[size_t(ix)];
                TerrainSample ts = eval_terrain_sample(p.terrain, x, z);
                WH[rowOff + size_t(ix)]  = ts.height + (doThermal ? sampleBilinearDelta(x, z) : 0.0f);
                WRM[rowOff + size_t(ix)] = ts.ridgeMap;
            }
        }
    });

    auto sampleWH = [&](int ix, int iz) -> float {
        ix = std::clamp(ix, 0, gridN);
        iz = std::clamp(iz, 0, gridN);
        return WH[size_t(iz * stride + ix)];
    };

    mesh.opaqueVerts.reserve(mesh.opaqueVerts.size() + totalVerts);
    mesh.opaqueIdx.reserve(mesh.opaqueIdx.size() + size_t(gridN) * size_t(gridN) * 6u);

    for (int iz = 0; iz <= gridN; ++iz) {
        float z = WZ[size_t(iz)];
        float dz = std::max(0.08f, WZ[size_t(std::min(iz + 1, gridN))] - WZ[size_t(std::max(iz - 1, 0))]);
        for (int ix = 0; ix <= gridN; ++ix) {
            float x = WX[size_t(ix)];
            float dx = std::max(0.08f, WX[size_t(std::min(ix + 1, gridN))] - WX[size_t(std::max(ix - 1, 0))]);
            size_t idx = size_t(iz * stride + ix);
            float y = WH[idx];
            float hL = sampleWH(ix - 1, iz), hR = sampleWH(ix + 1, iz);
            float hD = sampleWH(ix, iz - 1), hU = sampleWH(ix, iz + 1);
            Vec3 n = norm3({(hL - hR) / dx, 1.0f, (hD - hU) / dz});
            float avg1 = 0.25f * (hL + hR + hD + hU);
            float avg4 = 0.25f * (sampleWH(ix - 4, iz) + sampleWH(ix + 4, iz) + sampleWH(ix, iz - 4) + sampleWH(ix, iz + 4));
            float lap  = (y - avg1) * 2.15f + (y - avg4) * 0.45f;
            float curv = std::clamp(0.5f + lap * 0.36f, 0.0f, 1.0f);
            float ridge01 = hasErosion
                          ? std::clamp(WRM[idx] * 0.5f + 0.5f, 0.0f, 1.0f)
                          : std::clamp(0.5f + (curv - 0.5f) * 1.35f, 0.0f, 1.0f);
            mesh.add_vert(false, {x, y, z}, n, x * 0.08f, z * 0.08f, 0.0f, 0.0f, ridge01, curv);
        }
    }
    for (int iz = 0; iz < gridN; ++iz) {
        for (int ix = 0; ix < gridN; ++ix) {
            uint32_t i00 = baseV + uint32_t(iz * stride + ix);
            mesh.add_quad(false, i00, i00 + uint32_t(stride), i00 + uint32_t(stride) + 1, i00 + 1);
        }
    }
}

inline void build_liquid_mesh(MeshData& mesh, const PlanetGenome& p, float halfExtent = 135.0f, int gridN = 56) {
    if (!p.hasLiquid) return;
    uint32_t baseV = uint32_t(mesh.opaqueVerts.size());
    float step = (2.0f * halfExtent) / float(gridN);
    for (int iz = 0; iz <= gridN; ++iz) {
        float z = -halfExtent + float(iz) * step;
        for (int ix = 0; ix <= gridN; ++ix) {
            float x = -halfExtent + float(ix) * step;
            float depth = std::max(0.0f, p.liquidLevel - eval_terrain_height(p, x, z));
            mesh.add_vert(false, {x, p.liquidLevel, z}, {0, 1, 0}, x * 0.04f, z * 0.04f,
                          0.0f, 4.0f, p.liquidEmissive, depth);
        }
    }
    int stride = gridN + 1;
    for (int iz = 0; iz < gridN; ++iz) {
        for (int ix = 0; ix < gridN; ++ix) {
            uint32_t i00 = baseV + uint32_t(iz * stride + ix);
            mesh.add_quad(false, i00, i00 + uint32_t(stride), i00 + uint32_t(stride) + 1, i00 + 1);
        }
    }
}

// =============================================================================
// 2B. Biome-Authentic 3D Geological Formations & Landmarks
//     (Angular Fractured Granite, Stratified Sandstone Slabs & Hoodoos,
//      Hexagonal Basalt Columns, Glacial Ice Seracs, Fallen Mossy Logs!)
// =============================================================================
inline void build_mineral_boulder(MeshData& mesh, Vec3 center, float radius, int matSlot, uint64_t seed, int style = 0) {
    SeedRng rng(seed);
    Vec3 planes[10]; float pOff[10];
    int nPlanes = (style == 1) ? 8 : 10;
    for (int k = 0; k < nPlanes; ++k) {
        if (style == 1 && k < 2) {
            // Flat horizontal sedimentary top & undercut bedding planes
            planes[k] = norm3({rng.range(-0.14f, 0.14f), (k == 0) ? 1.0f : -1.0f, rng.range(-0.14f, 0.14f)});
            pOff[k] = (k == 0) ? rng.range(0.54f, 0.72f) : rng.range(0.65f, 0.85f);
        } else if (style == 3 && k < 4) {
            // Sharp diagonal glacial serac cleavage blades
            planes[k] = norm3({rng.range(-1.0f, 1.0f), rng.range(0.15f, 0.85f), rng.range(-1.0f, 1.0f)});
            pOff[k] = rng.range(0.42f, 0.68f);
        } else {
            planes[k] = norm3({rng.range(-1.0f, 1.0f), rng.range(-0.45f, 0.95f), rng.range(-1.0f, 1.0f)});
            pOff[k] = rng.range(0.58f, 0.88f);
        }
    }
    float sx = rng.range(0.90f, 1.45f), sy = rng.range(0.52f, 1.02f), sz = rng.range(0.85f, 1.40f);
    if (style == 1) { sx = rng.range(1.25f, 2.05f); sy = rng.range(0.40f, 0.72f); sz = rng.range(1.05f, 1.75f); }
    if (style == 2) { sx = rng.range(1.65f, 2.50f); sy = rng.range(0.38f, 0.68f); sz = rng.range(0.55f, 0.92f); }
    if (style == 3) { sx = rng.range(0.55f, 0.95f); sy = rng.range(1.35f, 2.35f); sz = rng.range(0.65f, 1.15f); }
    float yaw = rng.range(0.0f, 6.2831853f);
    float cy = std::cos(yaw), syw = std::sin(yaw);
    uint32_t s32 = uint32_t(seed & 0xFFFFu);

    auto deform = [&](Vec3 d) -> Vec3 {
        float crag = ridged2_cpu(d.x * 2.6f + d.z * 1.4f, d.y * 2.6f - d.z * 1.6f, s32, 3);
        float n = 0.22f * (crag - 0.45f);
        Vec3 q = {d.x * (1.0f + n), d.y * (1.0f + n), d.z * (1.0f + n)};
        for (int k = 0; k < nPlanes; ++k) {
            float proj = dot3(q, planes[k]);
            if (proj > pOff[k]) q = q - planes[k] * ((proj - pOff[k]) * 0.88f);
        }
        // Horizontal sedimentary bedding ledges & shale notches for sandstone slabs
        if (style == 1) {
            float notch = 0.08f * std::sin(q.y * 14.0f + float(s32 & 7u));
            q.x *= (1.0f + notch); q.z *= (1.0f + notch);
        }
        // Wind-scoured yardang fluting
        if (style == 2) {
            float groove = 0.09f * std::sin(q.y * 10.0f + q.x * 2.0f);
            q.z *= (1.0f + groove) * (1.0f - 0.25f * std::max(0.0f, q.x));
        }
        float lx = q.x * radius * sx, ly = q.y * radius * sy, lz = q.z * radius * sz;
        return {center.x + lx * cy - lz * syw, center.y + ly, center.z + lx * syw + lz * cy};
    };
    const int rings = 9, segs = 14;
    std::vector<Vec3> pts((rings + 1) * (segs + 1));
    for (int r = 0; r <= rings; ++r) {
        float phi = float(r) / float(rings) * 3.14159265f;
        for (int s = 0; s <= segs; ++s) {
            float th = float(s) / float(segs) * 6.2831853f;
            pts[r * (segs + 1) + s] = deform({std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)});
        }
    }
    float mode = (style == 3 && matSlot >= 6) ? 5.0f : 1.0f;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            Vec3 p00 = pts[r * (segs + 1) + s], p10 = pts[(r + 1) * (segs + 1) + s];
            Vec3 p11 = pts[(r + 1) * (segs + 1) + s + 1], p01 = pts[r * (segs + 1) + s + 1];
            Vec3 fn = norm3(cross3(p10 - p00, p01 - p00));
            if (dot3(fn, (p00 + p11) * 0.5f - center) < 0.0f) fn = fn * -1.0f;
            float u0 = float(s) / segs, u1 = float(s + 1) / segs, v0 = float(r) / rings, v1 = float(r + 1) / rings;
            float baseAO = std::clamp(0.48f + 0.52f * ((p00.y - (center.y - radius * sy)) / std::max(0.2f, 2.0f * radius * sy)), 0.42f, 1.0f);
            float ao = baseAO * (0.68f + 0.32f * std::clamp(fn.y * 0.5f + 0.5f, 0.0f, 1.0f));
            uint32_t a = mesh.add_vert(false, p00, fn, u0, v0, float(matSlot), mode, 0.0f, ao);
            uint32_t b = mesh.add_vert(false, p10, fn, u0, v1, float(matSlot), mode, 0.0f, ao);
            uint32_t c = mesh.add_vert(false, p11, fn, u1, v1, float(matSlot), mode, 0.0f, ao);
            uint32_t d = mesh.add_vert(false, p01, fn, u1, v0, float(matSlot), mode, 0.0f, ao);
            mesh.add_quad(false, a, b, c, d);
        }
    }
}

// Interlocking Hexagonal Columnar Basalt Cluster (Icelandic Svartifoss / Giant's Causeway!)
inline void build_basalt_column_cluster(MeshData& mesh, Vec3 center, float scale, int matSlot, uint64_t seed) {
    SeedRng rng(seed);
    const float colR = 0.64f * scale;
    const float hexStepX = colR * 1.76f;
    const float hexStepZ = colR * 1.54f;
    const int nCols = rng.range_int(8, 11);
    const int ox[11] = {0, 1, -1, 0, 1, -1, 0, 2, -2, 1, -1};
    const int oz[11] = {0, 0,  0, 1, 1, -1,-1, 0,  0,-1,  1};
    float rotA = rng.range(0.0f, 6.2831853f);
    float cr = std::cos(rotA), sr = std::sin(rotA);

    for (int ci = 0; ci < nCols; ++ci) {
        float lx = (float(ox[ci]) + ((oz[ci] & 1) ? 0.5f : 0.0f)) * hexStepX;
        float lz = float(oz[ci]) * hexStepZ;
        float distF = std::sqrt(lx * lx + lz * lz) / std::max(0.1f, colR * 3.8f);
        float h = scale * rng.range(3.4f, 7.2f) * std::max(0.28f, 1.08f - distF * 0.64f);
        Vec3 cBase = {center.x + lx * cr - lz * sr, center.y - 0.65f * scale, center.z + lx * sr + lz * cr};
        float r0 = colR * rng.range(0.90f, 1.04f);
        float tiltX = rng.range(-0.04f, 0.04f), tiltZ = rng.range(-0.04f, 0.04f);
        Vec3 cTop = {cBase.x + tiltX * h, cBase.y + h, cBase.z + tiltZ * h};
        Vec3 cBev = {cTop.x, cTop.y + 0.08f * scale, cTop.z};

        Vec3 bot[6], top[6], bev[6];
        for (int s = 0; s < 6; ++s) {
            float a = rotA + float(s) * 1.04719755f + rng.range(-0.04f, 0.04f);
            float rad = r0 * rng.range(0.94f, 1.06f);
            Vec3 off{std::cos(a) * rad, 0.0f, std::sin(a) * rad};
            bot[s] = cBase + off;
            top[s] = cTop  + off;
            bev[s] = cBev  + off * 0.84f;
        }
        Vec3 capCtr = cBev + Vec3{0.0f, -0.02f * scale, 0.0f};
        for (int s = 0; s < 6; ++s) {
            int j = (s + 1) % 6;
            Vec3 fn = norm3(cross3(top[s] - bot[s], bot[j] - bot[s]));
            if (dot3(fn, (bot[s] + bot[j]) * 0.5f - cBase) < 0.0f) fn = fn * -1.0f;
            uint32_t a = mesh.add_vert(false, bot[s], fn, 0.0f, 0.0f, float(matSlot), 1.0f, 0.0f, 0.48f);
            uint32_t b = mesh.add_vert(false, top[s], fn, 0.0f, 1.0f, float(matSlot), 1.0f, 0.0f, 0.92f);
            uint32_t c = mesh.add_vert(false, top[j], fn, 1.0f, 1.0f, float(matSlot), 1.0f, 0.0f, 0.92f);
            uint32_t d = mesh.add_vert(false, bot[j], fn, 1.0f, 0.0f, float(matSlot), 1.0f, 0.0f, 0.48f);
            mesh.add_quad(false, a, b, c, d);

            // Crisp beveled hexagonal rim + flat top cap
            Vec3 bn = norm3(fn * 0.65f + Vec3{0, 0.76f, 0});
            uint32_t e = mesh.add_vert(false, top[s], bn, 0.0f, 0.0f, float(matSlot), 1.0f, 0.0f, 0.94f);
            uint32_t f = mesh.add_vert(false, bev[s], bn, 0.0f, 0.2f, float(matSlot), 1.0f, 0.0f, 1.00f);
            uint32_t g = mesh.add_vert(false, bev[j], bn, 1.0f, 0.2f, float(matSlot), 1.0f, 0.0f, 1.00f);
            uint32_t k = mesh.add_vert(false, top[j], bn, 1.0f, 0.0f, float(matSlot), 1.0f, 0.0f, 0.94f);
            mesh.add_quad(false, e, f, g, k);

            uint32_t t0 = mesh.add_vert(false, bev[s], {0, 1, 0}, 0.2f, 0.2f, float(matSlot), 1.0f, 0.0f, 1.0f);
            uint32_t t1 = mesh.add_vert(false, capCtr, {0, 1, 0}, 0.5f, 0.5f, float(matSlot), 1.0f, 0.0f, 0.94f);
            uint32_t t2 = mesh.add_vert(false, bev[j], {0, 1, 0}, 0.8f, 0.2f, float(matSlot), 1.0f, 0.0f, 1.0f);
            mesh.add_tri(false, t0, t2, t1);
        }
    }
}

// Sculptural Wind-Eroded Stratified Sandstone Hoodoo / Spire (Monument Valley / Bryce Canyon!)
inline void build_sandstone_hoodoo(MeshData& mesh, Vec3 center, float height, float baseRad, int matSlot, uint64_t seed) {
    SeedRng rng(seed);
    const int rings = 12, sides = 14;
    uint32_t s32 = uint32_t(seed & 0xFFFFu);
    std::vector<Vec3> pts((rings + 1) * (sides + 1));
    float neckT = rng.range(0.52f, 0.70f);
    for (int r = 0; r <= rings; ++r) {
        float t = float(r) / float(rings);
        // Classic wide talus skirt -> undercut soft-shale neck -> overhanging caprock mushroom slab!
        float skirt = 1.18f * std::exp(-t * 4.5f);
        float pinch = -0.44f * std::exp(-std::pow((t - neckT) / 0.16f, 2.0f));
        float cap   =  0.34f * std::exp(-std::pow((t - 0.86f) / 0.10f, 2.0f));
        float strata = 0.09f * std::sin(t * 28.0f + float(s32 & 7u));
        float rad = baseRad * std::max(0.24f, (1.0f - 0.42f * t) + skirt + pinch + cap + strata);
        if (r == rings) rad *= 0.72f;
        float driftX = std::sin(t * 3.2f + float(s32)) * baseRad * 0.14f;
        float driftZ = std::cos(t * 2.8f + float(s32)) * baseRad * 0.14f;
        for (int s = 0; s <= sides; ++s) {
            float th = float(s) / float(sides) * 6.2831853f;
            float asym = 0.84f + 0.32f * fbm2_cpu(std::cos(th) * 1.4f + t * 1.8f, std::sin(th) * 1.4f, s32, 3);
            pts[r * (sides + 1) + s] = {
                center.x + driftX + std::cos(th) * rad * asym,
                center.y - 0.45f + t * height,
                center.z + driftZ + std::sin(th) * rad * asym
            };
        }
    }
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < sides; ++s) {
            Vec3 p00 = pts[r * (sides + 1) + s], p10 = pts[(r + 1) * (sides + 1) + s];
            Vec3 p11 = pts[(r + 1) * (sides + 1) + s + 1], p01 = pts[r * (sides + 1) + s + 1];
            Vec3 fn = norm3(cross3(p10 - p00, p01 - p00));
            if (dot3(fn, (p00 + p11) * 0.5f - Vec3{center.x, p00.y, center.z}) < 0.0f) fn = fn * -1.0f;
            float ao = std::clamp(0.55f + 0.45f * float(r) / float(rings), 0.48f, 1.0f);
            uint32_t a = mesh.add_vert(false, p00, fn, 0.0f, 0.0f, float(matSlot), 1.0f, 0.0f, ao);
            uint32_t b = mesh.add_vert(false, p10, fn, 0.0f, 1.0f, float(matSlot), 1.0f, 0.0f, ao);
            uint32_t c = mesh.add_vert(false, p11, fn, 1.0f, 1.0f, float(matSlot), 1.0f, 0.0f, ao);
            uint32_t d = mesh.add_vert(false, p01, fn, 1.0f, 0.0f, float(matSlot), 1.0f, 0.0f, ao);
            mesh.add_quad(false, a, b, c, d);
        }
    }
    Vec3 topCtr = {center.x, center.y - 0.40f + height, center.z};
    uint32_t tc = mesh.add_vert(false, topCtr, {0, 1, 0}, 0.5f, 0.5f, float(matSlot), 1.0f, 0.0f, 1.0f);
    for (int s = 0; s < sides; ++s) {
        uint32_t v0 = mesh.add_vert(false, pts[rings * (sides + 1) + s],     {0, 1, 0}, 0.2f, 0.2f, float(matSlot), 1.0f, 0.0f, 1.0f);
        uint32_t v1 = mesh.add_vert(false, pts[rings * (sides + 1) + s + 1], {0, 1, 0}, 0.8f, 0.2f, float(matSlot), 1.0f, 0.0f, 1.0f);
        mesh.add_tri(false, v0, v1, tc);
    }
}

// Fallen Terrain-Conforming Mossy Tree Trunk / Driftwood Log (Forest Floor Storytelling!)
inline void build_fallen_mossy_log(MeshData& mesh, Vec3 origin, float yaw, float length, float radius,
                                   int barkSlot, const PlanetGenome& p, uint64_t seed) {
    SeedRng rng(seed);
    Vec3 fwd = {std::cos(yaw), 0.0f, std::sin(yaw)};
    Vec3 rt  = {-fwd.z, 0.0f, fwd.x};
    const int segs = 10, sides = 8;
    std::vector<uint32_t> ring((segs + 1) * (sides + 1));
    for (int i = 0; i <= segs; ++i) {
        float t = float(i) / float(segs);
        float dist = (t - 0.5f) * length;
        float sway = std::sin(t * 3.8f + float(seed & 15u)) * 0.22f * radius;
        float px = origin.x + fwd.x * dist + rt.x * sway;
        float pz = origin.z + fwd.z * dist + rt.z * sway;
        float gy = eval_terrain_height(p, px, pz);
        float r  = radius * (1.0f - 0.35f * t) * (1.0f + 0.35f * std::exp(-t * 8.0f));
        Vec3 ctr = {px, gy + r * 0.58f, pz};
        for (int s = 0; s <= sides; ++s) {
            float sf = float(s) / float(sides);
            float th = sf * 6.2831853f;
            float rib = 1.0f + 0.11f * std::cos(th * 6.0f + t * 2.5f);
            Vec3 n = norm3(rt * std::cos(th) + Vec3{0, 1, 0} * std::sin(th));
            Vec3 wp = ctr + n * (r * rib);
            float ao = 0.42f + 0.58f * std::clamp(n.y * 0.5f + 0.5f, 0.0f, 1.0f);
            ring[size_t(i * (sides + 1) + s)] = mesh.add_vert(false, wp, n, sf, t * length * 0.45f, float(barkSlot), 2.0f, 0.0f, ao);
        }
    }
    for (int i = 0; i < segs; ++i) {
        for (int s = 0; s < sides; ++s) {
            uint32_t a = ring[size_t(i * (sides + 1) + s)];
            uint32_t b = ring[size_t((i + 1) * (sides + 1) + s)];
            uint32_t c = ring[size_t((i + 1) * (sides + 1) + s + 1)];
            uint32_t d = ring[size_t(i * (sides + 1) + s + 1)];
            mesh.add_quad(false, a, b, c, d);
        }
    }
}

// =============================================================================
// 2B. SOTA 2: 3D Volumetric SDF + QEF Sharp-Feature Dual Contouring Geology
//     (Ju et al. SIGGRAPH 2002 + Houdini Worley F2-F1 Stratified Rock Sculpting)
//     Generates TRUE 3D non-heightfield landforms: hollow sandstone arches,
//     undercut karst sea-bridges, basalt lava arches, glacial ice arches, and
//     Houdini-style Voronoi-fractured overhanging cliff blocks!
// =============================================================================
enum SdfMonumentKind : int {
    SDF_MON_SANDSTONE_ARCH = 0, // Monument Valley / Delicate Arch stratified sandstone arch
    SDF_MON_KARST_BRIDGE   = 1, // Undercut limestone karst sea-arch / overhanging grotto bridge
    SDF_MON_BASALT_ARCH    = 2, // Jagged volcanic lava-tube arch / basalt cliff span
    SDF_MON_ICE_ARCH       = 3, // Sharp Worley-cleaved translucent glacial ice arch
    SDF_MON_STRATA_OUTCROP = 4, // Houdini-style stratified Voronoi-fractured overhanging cliff block
};

inline Vec3 hash33_cpu(int ix, int iy, int iz, uint32_t seed) {
    uint32_t h = uint32_t(ix) * 374761393u ^ uint32_t(iy) * 668265263u ^ uint32_t(iz) * 2147483647u ^ (seed * 1274126177u);
    auto step = [&]() {
        h = (h ^ (h >> 13u)) * 1274126177u;
        h ^= (h >> 16u);
        return float(h & 0xFFFFu) / 65535.0f;
    };
    return {step(), step(), step()};
}

// 3D Cellular Worley F2 - F1 (Houdini gold-standard for sharp angular blocky rock cleavage!)
inline float worley_f2_f1_3d(Vec3 p, uint32_t seed) {
    int ix = int(std::floor(p.x)), iy = int(std::floor(p.y)), iz = int(std::floor(p.z));
    float f1 = 1e9f, f2 = 1e9f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                Vec3 rnd = hash33_cpu(ix + dx, iy + dy, iz + dz, seed);
                Vec3 cell{float(ix + dx) + 0.15f + 0.70f * rnd.x,
                          float(iy + dy) + 0.15f + 0.70f * rnd.y,
                          float(iz + dz) + 0.15f + 0.70f * rnd.z};
                Vec3 d = cell - p;
                float dist2 = dot3(d, d);
                if (dist2 < f1) { f2 = f1; f1 = dist2; }
                else if (dist2 < f2) { f2 = dist2; }
            }
        }
    }
    return std::sqrt(f2) - std::sqrt(f1);
}

inline float vnoise3_cpu(Vec3 p, uint32_t seed) {
    int ix = int(std::floor(p.x)), iy = int(std::floor(p.y)), iz = int(std::floor(p.z));
    float fx = p.x - float(ix), fy = p.y - float(iy), fz = p.z - float(iz);
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    auto v = [&](int dx, int dy, int dz) { return hash33_cpu(ix + dx, iy + dy, iz + dz, seed).x; };
    float x00 = v(0,0,0) * (1.0f - ux) + v(1,0,0) * ux;
    float x10 = v(0,1,0) * (1.0f - ux) + v(1,1,0) * ux;
    float x01 = v(0,0,1) * (1.0f - ux) + v(1,0,1) * ux;
    float x11 = v(0,1,1) * (1.0f - ux) + v(1,1,1) * ux;
    float y0 = x00 * (1.0f - uy) + x10 * uy;
    float y1 = x01 * (1.0f - uy) + x11 * uy;
    return y0 * (1.0f - uz) + y1 * uz;
}

inline float smin_cpu(float a, float b, float k) {
    float h = std::clamp(0.5f + 0.5f * (b - a) / std::max(1e-4f, k), 0.0f, 1.0f);
    return b * (1.0f - h) + a * h - k * h * (1.0f - h);
}

inline void build_sdf_monument(MeshData& mesh, Vec3 center, float yaw, float scale,
                               SdfMonumentKind kind, int matSlot, uint64_t seed) {
    uint32_t s32 = uint32_t(seed ^ (seed >> 32u));
    float cy = std::cos(yaw), sy = std::sin(yaw);

    // Local bounding box & sharp voxel resolution (~30k voxels -> ~3 ms in -O3!)
    Vec3 bMin, bMax;
    int nx, ny, nz;
    if (kind == SDF_MON_STRATA_OUTCROP) {
        bMin = {-3.6f, -1.6f, -3.2f}; bMax = {3.6f, 4.4f, 3.2f};
        nx = 26; ny = 22; nz = 24;
    } else {
        bMin = {-11.5f, -2.0f, -5.2f}; bMax = {11.5f, 13.0f, 5.2f};
        nx = 46; ny = 30; nz = 22;
    }

    auto evalSdf = [&](Vec3 p) -> float {
        // Low-frequency tectonic domain warp + chiseled planar cleavage + horizontal strata!
        float n0 = vnoise3_cpu(p * 0.20f, s32 + 11u) - 0.5f;
        float n1 = vnoise3_cpu(p * 0.45f, s32 + 23u) - 0.5f;

        if (kind == SDF_MON_SANDSTONE_ARCH) {
            // Monument Valley / Delicate Arch: wide parabolic sandstone bridge + flared abutment legs + flat caprock!
            float archY = 8.4f - 0.080f * p.x * p.x;
            float archRad = 1.95f + 0.032f * p.x * p.x + 0.28f * n0;
            float dSpan = std::sqrt((p.y - archY) * (p.y - archY) + p.z * p.z * 0.72f) - archRad;
            float dLegL = std::sqrt((p.x + 7.4f) * (p.x + 7.4f) * 0.65f + p.z * p.z * 0.85f) - (2.85f - 0.14f * std::max(0.0f, p.y));
            float dLegR = std::sqrt((p.x - 7.4f) * (p.x - 7.4f) * 0.65f + p.z * p.z * 0.85f) - (2.65f - 0.14f * std::max(0.0f, p.y));
            float dCap  = std::max(p.y - 10.4f, -p.y - 1.2f);
            float dBase = std::max(smin_cpu(dSpan, smin_cpu(dLegL, dLegR, 2.0f), 2.2f), dCap);
            float holeX = p.x / 5.4f, holeY = (p.y - 2.6f) / 4.2f;
            dBase = std::max(dBase, -(std::sqrt(holeX * holeX + holeY * holeY) - 1.0f) * 4.4f);
            // Crisp horizontal sandstone strata ledges + angular vertical joint cleavage
            float strata = std::sin(p.y * 2.65f + n0 * 1.1f);
            float ledge  = (strata + 0.32f * std::sin(p.y * 5.3f)) * 0.34f;
            float crag   = (0.36f - worley_f2_f1_3d({p.x * 0.26f, p.y * 0.14f, p.z * 0.26f}, s32 + 41u)) * 0.56f;
            return dBase - ledge + crag + n1 * 0.24f;
        } else if (kind == SDF_MON_KARST_BRIDGE) {
            // Dramatic undercut Guilin / Xeno limestone karst arch with organic vaulted cave & terraced crown!
            float archY = 8.8f - 0.075f * p.x * p.x + 0.6f * n0;
            float dSpan = std::sqrt((p.y - archY) * (p.y - archY) * 0.85f + p.z * p.z * 0.62f) - (2.25f + 0.024f * p.x * p.x);
            float dLegL = std::sqrt((p.x + 7.2f) * (p.x + 7.2f) * 0.55f + p.z * p.z * 0.72f) - (3.05f - 0.10f * p.y);
            float dLegR = std::sqrt((p.x - 7.0f) * (p.x - 7.0f) * 0.55f + p.z * p.z * 0.72f) - (2.85f - 0.10f * p.y);
            float dBase = std::max(smin_cpu(dSpan, smin_cpu(dLegL, dLegR, 2.4f), 2.3f), p.y - 11.2f);
            float holeX = p.x / 4.9f, holeY = (p.y - 2.4f) / 4.4f;
            dBase = std::max(dBase, -(std::sqrt(holeX * holeX + holeY * holeY) - 1.0f) * 4.2f);
            float flutes = std::sin(p.x * 1.5f + p.z * 1.2f + n0 * 2.0f) * 0.24f;
            float crag   = (0.35f - worley_f2_f1_3d({p.x * 0.24f, p.y * 0.36f, p.z * 0.24f}, s32 + 53u)) * 0.52f;
            return dBase + flutes + crag + n1 * 0.26f;
        } else if (kind == SDF_MON_BASALT_ARCH) {
            // Chiseled angular volcanic basalt lava-tube arch with crisp flat cliff cleavage planes!
            float archY = 7.8f - 0.084f * p.x * p.x;
            // Boxier angular arch profile (p-norm 3.0) instead of blobby round sausage!
            float dy = std::fabs(p.y - archY), dz = std::fabs(p.z * 0.80f);
            float dSpan = std::pow(dy * dy * dy + dz * dz * dz, 1.0f / 3.0f) - (1.88f + 0.025f * p.x * p.x);
            float dLegL = std::max(std::fabs(p.x + 6.9f) * 0.78f, std::fabs(p.z) * 0.92f) - (2.35f - 0.10f * std::max(0.0f, p.y));
            float dLegR = std::max(std::fabs(p.x - 6.9f) * 0.78f, std::fabs(p.z) * 0.92f) - (2.35f - 0.10f * std::max(0.0f, p.y));
            float dBase = std::max(smin_cpu(dSpan, smin_cpu(dLegL, dLegR, 1.2f), 1.4f), p.y - 9.8f);
            float holeX = p.x / 5.0f, holeY = (p.y - 2.2f) / 4.0f;
            dBase = std::max(dBase, -(std::sqrt(holeX * holeX + holeY * holeY) - 1.0f) * 4.2f);
            // Crisp vertical basalt columnar flutes + terraced angular cleavage!
            float colFlute = std::sin(p.x * 2.8f + std::sin(p.z * 2.4f)) * 0.18f;
            float crag = (0.38f - worley_f2_f1_3d({p.x * 0.30f, p.y * 0.16f, p.z * 0.30f}, s32 + 71u)) * 0.54f;
            return dBase + colFlute + crag + n1 * 0.18f;
        } else if (kind == SDF_MON_ICE_ARCH) {
            // Razor-sharp chiseled crystalline glacier ice arch with faceted oblique cleavage planes!
            float archY = 8.4f - 0.084f * p.x * p.x;
            // Diamond/prismatic faceted cross-section (L1+L2 blend) for sharp crystalline serac ridges!
            float dy = std::fabs(p.y - archY), dz = std::fabs(p.z * 1.15f);
            float dSpan = (0.55f * (dy + dz) + 0.45f * std::sqrt(dy * dy + dz * dz)) - (1.72f + 0.022f * p.x * p.x);
            float dLegL = (0.55f * (std::fabs(p.x + 7.0f) * 0.80f + std::fabs(p.z)) + 0.45f * std::sqrt((p.x + 7.0f)*(p.x + 7.0f)*0.64f + p.z*p.z)) - (2.35f - 0.12f * std::max(0.0f, p.y));
            float dLegR = (0.55f * (std::fabs(p.x - 7.0f) * 0.80f + std::fabs(p.z)) + 0.45f * std::sqrt((p.x - 7.0f)*(p.x - 7.0f)*0.64f + p.z*p.z)) - (2.35f - 0.12f * std::max(0.0f, p.y));
            float dBase = std::max(smin_cpu(dSpan, smin_cpu(dLegL, dLegR, 1.0f), 1.1f), p.y - 10.6f);
            float holeX = p.x / 5.2f, holeY = (p.y - 2.4f) / 4.3f;
            dBase = std::max(dBase, -(std::sqrt(holeX * holeX + holeY * holeY) - 1.0f) * 4.4f);
            // Sharp planar glacial fracture bevels (no blobby Worley lumps!)
            float bevel1 = std::fabs(p.x * 0.35f + p.y * 0.72f - p.z * 0.40f - 4.2f) * 0.08f;
            float sharp  = (0.36f - worley_f2_f1_3d({p.x * 0.24f, p.y * 0.22f, p.z * 0.24f}, s32 + 89u)) * 0.48f;
            return dBase + sharp - bevel1;
        } else {
            // SDF_MON_STRATA_OUTCROP: Houdini-style stratified Voronoi-fractured overhanging cliff boulder!
            float leanX = p.x - 0.28f * std::max(0.0f, p.y);
            float dEll = std::sqrt((leanX / 2.55f) * (leanX / 2.55f) + ((p.y - 1.1f) / 2.25f) * ((p.y - 1.1f) / 2.25f) + (p.z / 2.20f) * (p.z / 2.20f)) - 1.0f;
            float dBase = dEll * 2.1f;
            float strata = std::sin(p.y * 3.6f + n0 * 1.3f) * 0.24f;
            float crag = (0.40f - worley_f2_f1_3d({p.x * 0.52f, p.y * 0.30f, p.z * 0.52f}, s32 + 97u)) * 0.58f;
            return dBase - strata + crag + n1 * 0.18f;
        }
    };

    const Vec3 step{(bMax.x - bMin.x) / float(nx - 1),
                    (bMax.y - bMin.y) / float(ny - 1),
                    (bMax.z - bMin.z) / float(nz - 1)};
    auto gIdx = [&](int x, int y, int z) -> size_t { return (size_t(z) * size_t(ny) + size_t(y)) * size_t(nx) + size_t(x); };

    // 1. Sample 3D SDF grid
    std::vector<float> field(size_t(nx) * size_t(ny) * size_t(nz));
    for (int z = 0; z < nz; ++z) {
        float pz = bMin.z + float(z) * step.z;
        for (int y = 0; y < ny; ++y) {
            float py = bMin.y + float(y) * step.y;
            for (int x = 0; x < nx; ++x) {
                float px = bMin.x + float(x) * step.x;
                field[gIdx(x, y, z)] = evalSdf({px, py, pz});
            }
        }
    }

    auto evalGrad = [&](Vec3 p) -> Vec3 {
        const float e = 0.08f;
        float gx = evalSdf({p.x + e, p.y, p.z}) - evalSdf({p.x - e, p.y, p.z});
        float gy = evalSdf({p.x, p.y + e, p.z}) - evalSdf({p.x, p.y - e, p.z});
        float gz = evalSdf({p.x, p.y, p.z + e}) - evalSdf({p.x, p.y, p.z - e});
        return norm3({gx, gy, gz});
    };

    // 2. Dual Contouring QEF Sharp-Feature Vertex Placement (one vertex per sign-changing cell!)
    const int cxN = nx - 1, cyN = ny - 1, czN = nz - 1;
    auto cIdx = [&](int x, int y, int z) -> size_t { return (size_t(z) * size_t(cyN) + size_t(y)) * size_t(cxN) + size_t(x); };
    std::vector<int32_t> cellVert(size_t(cxN) * size_t(cyN) * size_t(czN), -1);

    constexpr int kEdges[12][2] = {
        {0,1},{2,3},{4,5},{6,7}, {0,2},{1,3},{4,6},{5,7}, {0,4},{1,5},{2,6},{3,7}
    };
    for (int z = 0; z < czN; ++z) {
        for (int y = 0; y < cyN; ++y) {
            for (int x = 0; x < cxN; ++x) {
                float cv[8];
                Vec3  cp[8];
                int negMask = 0;
                for (int c = 0; c < 8; ++c) {
                    int dx = (c & 1), dy = (c >> 1) & 1, dz = (c >> 2) & 1;
                    cv[c] = field[gIdx(x + dx, y + dy, z + dz)];
                    cp[c] = {bMin.x + float(x + dx) * step.x,
                             bMin.y + float(y + dy) * step.y,
                             bMin.z + float(z + dz) * step.z};
                    if (cv[c] < 0.0f) negMask |= (1 << c);
                }
                if (negMask == 0 || negMask == 255) continue;

                Vec3 ePts[12], eNrm[12];
                int eCnt = 0;
                Vec3 massPt{0, 0, 0};
                for (int e = 0; e < 12; ++e) {
                    int a = kEdges[e][0], b = kEdges[e][1];
                    if ((cv[a] < 0.0f) == (cv[b] < 0.0f)) continue;
                    float t = cv[a] / (cv[a] - cv[b]);
                    Vec3 p = cp[a] + (cp[b] - cp[a]) * std::clamp(t, 0.0f, 1.0f);
                    // One secant refinement step for razor-crisp zero-crossing accuracy
                    float fv = evalSdf(p);
                    Vec3 g = evalGrad(p);
                    p = p - g * std::clamp(fv, -step.x * 0.4f, step.x * 0.4f);
                    ePts[eCnt] = p;
                    eNrm[eCnt] = evalGrad(p);
                    massPt = massPt + p;
                    ++eCnt;
                }
                if (eCnt == 0) continue;
                Vec3 vPos = massPt * (1.0f / float(eCnt));

                // 5-iteration clamped Gauss-Seidel QEF projection (recovers sharp strata ledges & Worley corners!)
                Vec3 lo = cp[0] - step * 0.12f, hi = cp[7] + step * 0.12f;
                for (int it = 0; it < 5; ++it) {
                    Vec3 corr{0, 0, 0};
                    for (int k = 0; k < eCnt; ++k) {
                        float dist = dot3(eNrm[k], vPos - ePts[k]);
                        corr = corr - eNrm[k] * dist;
                    }
                    vPos = vPos + corr * (0.42f / float(eCnt));
                    vPos.x = std::clamp(vPos.x, lo.x, hi.x);
                    vPos.y = std::clamp(vPos.y, lo.y, hi.y);
                    vPos.z = std::clamp(vPos.z, lo.z, hi.z);
                }

                Vec3 nLoc = evalGrad(vPos);
                // 3D volumetric SDF cavity AO (darkens arch undersides, deep strata notches & overhangs!)
                float ao1 = std::clamp(evalSdf(vPos + nLoc * 0.65f) / 0.65f, 0.0f, 1.0f);
                float ao2 = std::clamp(evalSdf(vPos + nLoc * 1.80f) / 1.80f, 0.0f, 1.0f);
                float ao  = std::clamp(0.38f + 0.62f * (0.55f * ao1 + 0.45f * ao2), 0.32f, 1.0f);

                // Transform to world space
                Vec3 wp{center.x + (vPos.x * cy - vPos.z * sy) * scale,
                        center.y + vPos.y * scale,
                        center.z + (vPos.x * sy + vPos.z * cy) * scale};
                Vec3 wn = norm3({nLoc.x * cy - nLoc.z * sy, nLoc.y, nLoc.x * sy + nLoc.z * cy});
                float u = (vPos.x + vPos.z) * 0.16f * scale;
                float v = vPos.y * 0.16f * scale;
                float modeTag = (kind == SDF_MON_ICE_ARCH) ? 5.0f : 1.0f;
                cellVert[cIdx(x, y, z)] = int32_t(mesh.add_vert(false, wp, wn, u, v, float(matSlot), modeTag, 0.0f, ao));
            }
        }
    }

    // 3. Emit exact outward-oriented Dual Quads across all interior sign-changing X, Y, Z grid edges
    for (int z = 1; z < czN; ++z) {
        for (int y = 1; y < cyN; ++y) {
            for (int x = 1; x < cxN; ++x) {
                float d0 = field[gIdx(x, y, z)];
                // +X edge
                float dX = field[gIdx(x + 1, y, z)];
                if ((d0 < 0.0f) != (dX < 0.0f)) {
                    int32_t v0 = cellVert[cIdx(x, y - 1, z - 1)];
                    int32_t v1 = cellVert[cIdx(x, y,     z - 1)];
                    int32_t v2 = cellVert[cIdx(x, y,     z    )];
                    int32_t v3 = cellVert[cIdx(x, y - 1, z    )];
                    if (v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0) {
                        if (d0 < 0.0f) mesh.add_quad(false, uint32_t(v0), uint32_t(v1), uint32_t(v2), uint32_t(v3));
                        else           mesh.add_quad(false, uint32_t(v0), uint32_t(v3), uint32_t(v2), uint32_t(v1));
                    }
                }
                // +Y edge
                float dY = field[gIdx(x, y + 1, z)];
                if ((d0 < 0.0f) != (dY < 0.0f)) {
                    int32_t v0 = cellVert[cIdx(x - 1, y, z - 1)];
                    int32_t v1 = cellVert[cIdx(x - 1, y, z    )];
                    int32_t v2 = cellVert[cIdx(x,     y, z    )];
                    int32_t v3 = cellVert[cIdx(x,     y, z - 1)];
                    if (v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0) {
                        if (d0 < 0.0f) mesh.add_quad(false, uint32_t(v0), uint32_t(v1), uint32_t(v2), uint32_t(v3));
                        else           mesh.add_quad(false, uint32_t(v0), uint32_t(v3), uint32_t(v2), uint32_t(v1));
                    }
                }
                // +Z edge
                float dZ = field[gIdx(x, y, z + 1)];
                if ((d0 < 0.0f) != (dZ < 0.0f)) {
                    int32_t v0 = cellVert[cIdx(x - 1, y - 1, z)];
                    int32_t v1 = cellVert[cIdx(x,     y - 1, z)];
                    int32_t v2 = cellVert[cIdx(x,     y,     z)];
                    int32_t v3 = cellVert[cIdx(x - 1, y,     z)];
                    if (v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0) {
                        if (d0 < 0.0f) mesh.add_quad(false, uint32_t(v0), uint32_t(v1), uint32_t(v2), uint32_t(v3));
                        else           mesh.add_quad(false, uint32_t(v0), uint32_t(v3), uint32_t(v2), uint32_t(v1));
                    }
                }
            }
        }
    }
}

// =============================================================================
// 3. Universal Single-Grammar 3D Morphogenetic Botany Engine (~240 lines!)
//    ONE interpreter renders ALL Earth & extrapolated flora from BotanyDNA!
// =============================================================================
struct OrganSpine {
    std::vector<Vec3>  pts;
    std::vector<Vec3>  dirs;
    std::vector<float> rads;
};

// Right-handed stable orthonormal basis with upward-facing gravity invariant!
inline void make_up_basis(Vec3 fwd, Vec3& rt, Vec3& up) {
    Vec3 ref = (std::fabs(fwd.y) < 0.94f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    rt = norm3(cross3(ref, fwd));
    up = norm3(cross3(fwd, rt));
    if (std::fabs(fwd.y) < 0.92f && up.y < 0.0f) {
        up = up * -1.0f;
        rt = rt * -1.0f;
    }
}

inline void emit_morpho_organ(MeshData& mesh, const MorphoStage& st,
                              Vec3 origin, Vec3 initDir, Vec3 braidCenter, float braidOffsetR, float braidPhase,
                              float lenScale, float radScale, float speciesBiolum,
                              const PlanetGenome* planet, SeedRng& rng,
                              OrganSpine* outSpine, bool worldLod = false) {
    float L = std::max(0.03f, st.length * lenScale);
    const float R0 = std::max(0.002f, st.baseRadius * radScale);
    const float R1 = std::max(0.001f, st.tipRadius * radScale);
    const float emiss = std::max(st.emissive, (st.matSlot >= 8) ? speciesBiolum * 0.35f : 0.0f);
    int segs = std::clamp(int(st.segs), 2, 16);
    if (worldLod && segs > 4) segs = std::max(3, (segs * 2) / 3);

    // A. Flat-Faceted Mineral / Ice Crystal Prism (ORG_CRYSTAL_PRISM)
    if (st.kind == ORG_CRYSTAL_PRISM) {
        int sides = std::clamp(int(st.sides), 4, 8);
        Vec3 fwd = norm3(initDir), rt, up;
        make_up_basis(fwd, rt, up);
        Vec3 pTop = origin + fwd * (L * 0.78f);
        Vec3 pApex = origin + fwd * L;
        std::vector<Vec3> bot(sides), top(sides);
        for (int i = 0; i < sides; ++i) {
            float a = float(i) / float(sides) * 6.2831853f;
            float asym = 0.86f + 0.28f * rng.next_f();
            Vec3 radDir = rt * std::cos(a) + up * std::sin(a);
            bot[i] = origin + radDir * (R0 * asym);
            top[i] = pTop   + radDir * (R1 * asym);
        }
        for (int i = 0; i < sides; ++i) {
            int j = (i + 1) % sides;
            Vec3 fn = norm3(cross3(top[i] - bot[i], bot[j] - bot[i]));
            if (dot3(fn, (bot[i] + bot[j]) * 0.5f - origin) < 0.0f) fn = fn * -1.0f;
            uint32_t a = mesh.add_vert(false, bot[i], fn, 0.3f, 0.1f, float(st.matSlot), 5.0f, emiss, 0.85f);
            uint32_t b = mesh.add_vert(false, top[i], fn, 0.3f, 0.8f, float(st.matSlot), 5.0f, emiss, 1.0f);
            uint32_t c = mesh.add_vert(false, top[j], fn, 0.7f, 0.8f, float(st.matSlot), 5.0f, emiss, 1.0f);
            uint32_t d = mesh.add_vert(false, bot[j], fn, 0.7f, 0.1f, float(st.matSlot), 5.0f, emiss, 0.85f);
            mesh.add_quad(false, a, b, c, d);
            Vec3 pn = norm3(cross3(pApex - top[i], top[j] - top[i]));
            if (dot3(pn, fwd) < 0.0f) pn = pn * -1.0f;
            uint32_t e = mesh.add_vert(false, top[i], pn, 0.3f, 0.8f, float(st.matSlot), 5.0f, emiss, 1.0f);
            uint32_t f = mesh.add_vert(false, pApex,  pn, 0.5f, 1.0f, float(st.matSlot), 5.0f, emiss, 1.0f);
            uint32_t g = mesh.add_vert(false, top[j], pn, 0.7f, 0.8f, float(st.matSlot), 5.0f, emiss, 1.0f);
            mesh.add_tri(false, e, f, g);
        }
        return;
    }

    // B. 3D Multi-Plane Cupped Billowing Foliage / Blossom Spray Clump (ORG_SPRAY_CLUMP)
    //    4 asymmetrically tilted, cupped & arched 3D cards create rich sculptural crown puffs (zero flat-plane grid!)
    if (st.kind == ORG_SPRAY_CLUMP) {
        const float w = std::max(0.14f, R0);
        const float h = std::max(0.20f, L);
        const int cards = worldLod ? 3 : 4;
        float azBase = rng.range(0.0f, 6.2831853f);
        for (int c = 0; c < cards; ++c) {
            float az = azBase + float(c) * (6.2831853f / float(cards)) + rng.range(-0.42f, 0.42f);
            float tilt = rng.range(-0.12f, 0.68f);
            float cSc = rng.range(0.76f, 1.24f);
            float cw = w * cSc, ch = h * cSc;
            Vec3 fwd = norm3({std::cos(az) * std::cos(tilt), std::sin(tilt), std::sin(az) * std::cos(tilt)});
            Vec3 rt, up; make_up_basis(fwd, rt, up);
            Vec3 jitter = rt * rng.range(-w * 0.22f, w * 0.22f) + up * rng.range(-w * 0.16f, w * 0.22f);
            Vec3 o = origin + jitter;
            Vec3 p0 = o - fwd * (ch * 0.28f);
            Vec3 p1 = o + fwd * (ch * 0.30f) + up * (ch * 0.16f);
            Vec3 p2 = o + fwd * (ch * 0.90f) - up * (ch * 0.12f);
            float fold = std::max(0.16f, st.vCrease) * cw;
            auto emitRow = [&](Vec3 ctr, float rw, float vCoord, float ao) {
                Vec3 nL = norm3(up + rt * -0.45f), nC = up, nR = norm3(up + rt * 0.45f);
                uint32_t iL = mesh.add_vert(true, ctr - rt * rw + up * fold, nL, 0.02f, vCoord, float(st.matSlot), 3.0f, emiss, ao);
                uint32_t iC = mesh.add_vert(true, ctr,                       nC, 0.50f, vCoord, float(st.matSlot), 3.0f, emiss, ao * 0.84f);
                uint32_t iR = mesh.add_vert(true, ctr + rt * rw + up * fold, nR, 0.98f, vCoord, float(st.matSlot), 3.0f, emiss, ao);
                return std::array<uint32_t, 3>{iL, iC, iR};
            };
            auto r0 = emitRow(p0, cw * 0.52f, 0.04f, 0.58f);
            auto r1 = emitRow(p1, cw * 1.05f, 0.50f, 0.86f);
            auto r2 = emitRow(p2, cw * 0.64f, 0.96f, 1.00f);
            mesh.add_quad(true, r0[0], r1[0], r1[1], r0[1]); mesh.add_quad(true, r0[1], r1[1], r1[2], r0[2]);
            mesh.add_quad(true, r1[0], r2[0], r2[1], r1[1]); mesh.add_quad(true, r1[1], r2[1], r2[2], r1[2]);
        }
        return;
    }

    // C. Integrate Continuous 3D Spine (shared by ORG_SOLID_LOFT & ORG_KEELED_CARD!)
    std::vector<Vec3>  pts(segs + 1), dirs(segs + 1);
    std::vector<float> rads(segs + 1);
    Vec3 curP = origin, curD = norm3(initDir);
    // Hanging tendrils, willow curtains, cones, lanterns & descending banyan prop-roots start downward with organic arch!
    bool isPendant = (st.gravitropism <= -0.92f);
    if (isPendant) {
        curD = norm3({curD.x * 0.34f + rng.range(-0.16f, 0.16f), -0.94f, curD.z * 0.34f + rng.range(-0.16f, 0.16f)});
        if (st.dropToGround > 0.5f) {
            float gY = planet ? eval_terrain_height(*planet, origin.x, origin.z) : 0.0f;
            float dropH = origin.y - (gY - 0.35f);
            if (dropH < 0.4f) return;
            L = std::min(L, dropH * 1.06f);
        } else {
            L *= rng.range(0.52f, 1.16f); // Natural irregular tiered cascade for weeping willow veils & tendrils!
        }
    }
    Vec3 initRt, initUp; make_up_basis(curD, initRt, initUp);
    float stepL = L / float(segs);
    float gnarlPh = rng.range(0.0f, 6.283f);

    for (int i = 0; i <= segs; ++i) {
        float t = float(i) / float(segs);
        // Smooth radial profile: taper + root base flare + bulge (baobab/cattail/lantern) + nodePinch (bamboo/cone)
        float rad = R0 + (R1 - R0) * std::pow(t, 0.82f);
        if (st.baseFlare > 0.01f) rad *= (1.0f + st.baseFlare * std::exp(-t * 7.0f));
        if (st.bulgeAmp  > 0.01f) rad *= (1.0f + st.bulgeAmp * std::exp(-std::pow((t - st.bulgePos) / 0.24f, 2.0f)));
        if (st.nodePinch > 0.01f && st.nodeFreq > 0.5f) {
            float nodeWave = std::pow(std::fabs(std::sin(t * st.nodeFreq * 3.14159265f)), 0.35f);
            rad *= (1.0f - st.nodePinch * (1.0f - nodeWave));
        }

        // Optional helical braiding around shared stem axis!
        Vec3 pos = curP;
        if (st.braidTwist > 0.05f && braidOffsetR > 1e-4f) {
            float bEnv = std::sin(std::min(1.0f, t * 1.25f) * 3.14159265f);
            float ang  = braidPhase + t * st.braidTwist * 3.14159265f;
            pos.x = braidCenter.x + (curP.x - braidCenter.x) * (1.0f - 0.55f * bEnv) + std::cos(ang) * braidOffsetR * (0.45f + 0.55f * bEnv);
            pos.z = braidCenter.z + (curP.z - braidCenter.z) * (1.0f - 0.55f * bEnv) + std::sin(ang) * braidOffsetR * (0.45f + 0.55f * bEnv);
        }

        // Terrain-hugging surface roots & descending banyan aerial prop-roots!
        if (st.dropToGround > 0.5f && !isPendant) {
            float gY = planet ? eval_terrain_height(*planet, pos.x, pos.z) : 0.0f;
            float targetY = gY + rad * 0.45f - 0.12f * t;
            pos.y = pos.y * (1.0f - t) + targetY * t;
        }

        pts[i] = pos; dirs[i] = curD; rads[i] = rad;
        if (i == segs) break;

        // Tropism + tipUpturn + spiral curlRate (coiled fern fiddlehead!) + organic gnarl
        Vec3 rt, up; make_up_basis(curD, rt, up);
        float gravGain  = (st.gravitropism < 0.0f) ? 1.15f : 0.45f;
        float gravForce = st.gravitropism * (gravGain / float(segs));
        float upturnF   = st.tipUpturn * (t * t) * (1.45f / float(segs));
        Vec3 delta = Vec3{0.0f, gravForce + upturnF, 0.0f};
        if (std::fabs(st.curlRate) > 0.05f) {
            float cStep = st.curlRate * (0.40f + 1.55f * t * t) / float(segs);
            curD = norm3(curD * std::cos(cStep) + up * std::sin(cStep));
        }
        if (st.gnarl > 0.01f) {
            float gA = st.gnarl * (0.48f / float(segs));
            delta = delta + rt * (std::sin(gnarlPh + t * 5.2f) * gA) + up * (std::cos(gnarlPh * 1.3f + t * 4.1f) * gA * 0.65f);
        }
        curD = norm3(curD + delta);
        curP = curP + curD * stepL;
    }

    if (outSpine) { outSpine->pts = pts; outSpine->dirs = dirs; outSpine->rads = rads; }

    // D. V-Folded Keeled Alpha-Cutout Ribbon (ORG_KEELED_CARD: conifers, willow veils, bamboo leaves)
    if (st.kind == ORG_KEELED_CARD) {
        std::vector<std::array<uint32_t, 3>> rows(segs + 1);
        for (int i = 0; i <= segs; ++i) {
            float t = float(i) / float(segs);
            Vec3 fwd = dirs[i], rt, up; make_up_basis(fwd, rt, up);
            float rw = std::max(0.015f, rads[i]);
            float fold = st.vCrease * rw;
            float ao = 0.58f + 0.42f * t;
            Vec3 nL = norm3(up + rt * -0.35f), nC = up, nR = norm3(up + rt * 0.35f);
            rows[i][0] = mesh.add_vert(true, pts[i] - rt * rw + up * fold, nL, 0.03f, t, float(st.matSlot), 3.0f, emiss, ao);
            rows[i][1] = mesh.add_vert(true, pts[i],                       nC, 0.50f, t, float(st.matSlot), 3.0f, emiss, ao * 0.88f);
            rows[i][2] = mesh.add_vert(true, pts[i] + rt * rw + up * fold, nR, 0.97f, t, float(st.matSlot), 3.0f, emiss, ao);
        }
        for (int i = 0; i < segs; ++i) {
            mesh.add_quad(true, rows[i][0], rows[i + 1][0], rows[i + 1][1], rows[i][1]);
            mesh.add_quad(true, rows[i][1], rows[i + 1][1], rows[i + 1][2], rows[i][2]);
        }
        return;
    }

    // E. Unified 3D Lofted Organ (ORG_SOLID_LOFT):
    //    Handles trunks, roots, branches, bamboo culms, ribbed cacti, flat cladodes,
    //    3D V-folded palm/fern leaflets, grass blades, lotus leaves, cattails, cones,
    //    lanterns, pleated dome caps, goblet cups, AND 3D flared trumpet bells!
    int sides = std::clamp(int(st.sides), 4, 24);
    if (worldLod && sides > 5) sides = std::max(5, (sides * 2) / 3);
    bool isBell = (std::fabs(st.bellFlare) > 0.05f);
    std::vector<uint32_t> ringIdx((segs + 1) * (sides + 1));

    for (int i = 0; i <= segs; ++i) {
        float t = float(i) / float(segs);
        Vec3 ctr = pts[i], fwd = dirs[i], rt, up;
        make_up_basis(fwd, rt, up);
        float rx = rads[i];
        float ry = rads[i] * std::clamp(st.flatness, 0.04f, 1.0f);

        if (isBell) {
            // Unified bell/cap/goblet/trumpet profile anchored at origin along initDir!
            Vec3 ax = norm3(initDir);
            make_up_basis(ax, rt, up);
            float hPos = 0.0f, bRad = 0.0f;
            if (st.bellFlare > 0.0f && st.vCrease >= 0.0f) {
                // Pleated dome umbrella cap or shelf bracket!
                bRad = R0 * (1.0f - t) + R1 * std::sin(std::min(1.0f, t * 1.18f) * 1.5708f);
                hPos = L * (0.72f * std::sin(t * 2.15f) + 0.12f * t);
            } else if (st.bellFlare > 0.0f && st.vCrease < 0.0f) {
                // Open flared 3D trumpet lily / cactus bloom bell!
                bRad = R0 + (R1 - R0) * std::pow(t, 1.75f);
                hPos = L * t;
            } else {
                // Fluted goblet / pitcher bio-canopy!
                bRad = R0 + (R1 - R0) * std::pow(t, 0.72f);
                hPos = L * (0.85f * t + 0.15f * t * t);
            }
            ctr = origin + ax * hPos;
            rx = bRad;
            ry = bRad * std::clamp(st.flatness, 0.18f, 1.0f);
        }

        for (int s = 0; s <= sides; ++s) {
            float sf = float(s) / float(sides);
            float th = sf * 6.2831853f;
            float c = std::cos(th), sn = std::sin(th);
            float ribMod = (st.ribCount > 0.5f && st.ribAmp > 0.005f)
                         ? (1.0f + st.ribAmp * std::cos(th * st.ribCount) * (isBell ? (0.35f + 0.65f * t) : 1.0f))
                         : 1.0f;
            // V-crease / petal cupping along cross-section!
            float creaseY = (std::fabs(st.vCrease) > 0.01f && !isBell)
                          ? (st.vCrease * rx * std::fabs(c))
                          : 0.0f;
            Vec3 local = rt * (c * rx * ribMod) + up * (sn * ry * ribMod + creaseY);
            Vec3 wp = ctr + local;
            // Wave 2: Terrain-conforming root skirt on primary trunk bases so trees grip steep slopes with zero gaps!
            if (planet && st.parentStage < 0 && !isBell && i <= 1 && st.dropToGround < 0.5f) {
                float gY = eval_terrain_height(*planet, wp.x, wp.z);
                if (i == 0) {
                    wp.y = std::min(wp.y, gY - 0.14f);
                } else {
                    float blendW = 0.35f;
                    wp.y = wp.y * (1.0f - blendW) + std::max(wp.y, gY + stepL * 0.65f) * blendW;
                }
            }
            Vec3 wn = norm3(rt * (c / std::max(1e-4f, rx)) + up * (sn / std::max(1e-4f, ry)));
            if (isBell && st.bellFlare > 0.0f && st.vCrease >= 0.0f) {
                wn = norm3(wn * 0.45f + norm3(initDir) * (0.85f - 0.65f * t));
            }
            float u = sf, v = t * std::max(1.0f, L * 0.45f);
            if (st.uvMode == 1) {
                // Radial polar mapping inside opaque petal/cap disk!
                u = 0.5f + 0.42f * (0.15f + 0.85f * t) * c;
                v = 0.5f + 0.42f * (0.15f + 0.85f * t) * sn;
            } else if (st.uvMode == 2) {
                // Clean opaque solid leaf/blade interior UV (never samples alpha-cutout gaps!)
                u = 0.38f + 0.24f * sf;
                v = 0.34f + 0.32f * t;
            }
            float ao = isBell ? (0.65f + 0.35f * t) : (0.58f + 0.42f * std::clamp(wn.y * 0.5f + 0.5f, 0.0f, 1.0f));
            ringIdx[i * (sides + 1) + s] = mesh.add_vert(false, wp, wn, u, v, float(st.matSlot), 2.0f, emiss, ao);
        }
    }

    for (int i = 0; i < segs; ++i) {
        for (int s = 0; s < sides; ++s) {
            uint32_t a = ringIdx[i * (sides + 1) + s];
            uint32_t b = ringIdx[(i + 1) * (sides + 1) + s];
            uint32_t c = ringIdx[(i + 1) * (sides + 1) + s + 1];
            uint32_t d = ringIdx[i * (sides + 1) + s + 1];
            mesh.add_quad(false, a, b, c, d);
        }
    }
    // Cap closed tips on solid organs (cacti, cones, cattails, lanterns, cladodes)
    if (!isBell && R1 > 0.008f) {
        Vec3 tipP = pts[segs] + dirs[segs] * (R1 * 0.55f);
        uint32_t tipV = mesh.add_vert(false, tipP, dirs[segs], 0.5f, 0.5f, float(st.matSlot), 2.0f, emiss, 1.0f);
        for (int s = 0; s < sides; ++s) {
            mesh.add_tri(false, ringIdx[segs * (sides + 1) + s], tipV, ringIdx[segs * (sides + 1) + s + 1]);
        }
    }
    // Delicate 3D protruding stamen filaments + glowing pollen anthers inside flared trumpet bells!
    if (isBell && st.bellFlare > 0.0f && st.vCrease < 0.0f && !worldLod) {
        Vec3 ax = norm3(initDir), rt, up;
        make_up_basis(ax, rt, up);
        for (int k = 0; k < 4; ++k) {
            float a = float(k) * 1.570796f + 0.35f;
            Vec3 sDir = norm3(ax + (rt * std::cos(a) + up * std::sin(a)) * 0.28f);
            Vec3 p0 = origin + ax * (L * 0.14f);
            Vec3 p1 = origin + sDir * (L * 1.05f);
            Vec3 p2 = p1 + sDir * (L * 0.14f);
            float rw = std::max(0.008f, R1 * 0.07f);
            Vec3 sRt = norm3(cross3(sDir, (std::fabs(sDir.y) < 0.9f) ? Vec3{0,1,0} : Vec3{1,0,0}));
            uint32_t v0 = mesh.add_vert(false, p0 - sRt * (rw * 0.5f), sRt, 0.50f, 0.50f, float(st.matSlot), 2.0f, emiss + 0.25f, 0.9f);
            uint32_t v1 = mesh.add_vert(false, p0 + sRt * (rw * 0.5f), sRt, 0.50f, 0.50f, float(st.matSlot), 2.0f, emiss + 0.25f, 0.9f);
            uint32_t v2 = mesh.add_vert(false, p1 + sRt * rw,          ax,  0.50f, 0.50f, float(st.matSlot), 2.0f, emiss + 0.45f, 1.0f);
            uint32_t v3 = mesh.add_vert(false, p1 - sRt * rw,          ax,  0.50f, 0.50f, float(st.matSlot), 2.0f, emiss + 0.45f, 1.0f);
            uint32_t v4 = mesh.add_vert(false, p2,                     ax,  0.50f, 0.50f, float(st.matSlot), 2.0f, emiss + 0.55f, 1.0f);
            mesh.add_quad(false, v0, v1, v2, v3);
            mesh.add_tri(false, v3, v2, v4);
        }
    }
}

// =============================================================================
// 3B. SOTA 1: 3D Volumetric Space Colonization + Leonardo da Vinci Pipe Model
//     (Runions, Lane & Prusinkiewicz EG NPH 2007; Palubicki et al. SIGGRAPH 2009)
//     Grows organic light-seeking multi-lobe crowns with natural intermediate
//     boughs, exact area-conserving pipe forks (r^2.35 = sum r_i^2.35), and
//     parallel-transport generalized cylinder bark tubes!
// =============================================================================
inline void emit_space_colonized_skeleton(MeshData& mesh, const MorphoStage& st,
                                          Vec3 worldOrigin, float baseScale,
                                          const PlanetGenome* planet, SeedRng& rng,
                                          std::vector<OrganSpine>& outSpines, size_t maxSpines,
                                          bool worldLod) {
    struct ScNode {
        Vec3  pos;
        Vec3  dir;
        int   parent = -1;
        float rad    = 0.02f;
        int   depth  = 0;
        std::vector<int> children;
    };
    struct Lobe { Vec3 ctr; float rx, ry, rz; };

    const float H      = std::max(2.5f, st.length * baseScale);
    const float crownR = std::max(1.4f, st.baseRadius * baseScale);
    const float tipR   = std::max(0.012f, st.tipRadius * baseScale);
    const float trunkH = H * std::clamp(st.startT, 0.20f, 0.50f);
    const float crownAspect = std::clamp(st.pitchBase, 0.35f, 0.95f);
    const float crownCY = trunkH + (H - trunkH) * 0.54f;
    const float segLen  = std::clamp(H * (worldLod ? 0.088f : 0.068f), 0.36f, 0.82f);
    const float inflR   = crownR * 0.68f;
    const float killR   = segLen * 1.48f;

    // 1. Multi-lobe asymmetric crown envelope ("one ellipsoid grows suspiciously tidy trees")
    int nLobes = std::clamp(int(st.whorls), 3, 6);
    std::vector<Lobe> lobes;
    lobes.push_back({{worldOrigin.x + rng.range(-0.18f, 0.18f) * crownR,
                      worldOrigin.y + crownCY + (H - trunkH) * 0.14f,
                      worldOrigin.z + rng.range(-0.18f, 0.18f) * crownR},
                     crownR * 0.66f, (H - trunkH) * 0.44f * crownAspect, crownR * 0.66f});
    float lobePhi0 = rng.range(0.0f, 6.2831853f);
    for (int l = 1; l < nLobes; ++l) {
        float az = lobePhi0 + float(l - 1) * (6.2831853f / float(nLobes - 1)) + rng.range(-0.34f, 0.34f);
        float offR = crownR * rng.range(0.36f, 0.66f);
        float offY = (H - trunkH) * rng.range(-0.16f, 0.22f);
        float radS = rng.range(0.46f, 0.68f);
        lobes.push_back({{worldOrigin.x + std::cos(az) * offR,
                          worldOrigin.y + crownCY + offY,
                          worldOrigin.z + std::sin(az) * offR},
                         crownR * radS, (H - trunkH) * 0.38f * crownAspect * rng.range(0.82f, 1.18f), crownR * radS});
    }

    int targetAttr = worldLod ? 155 : 290;
    std::vector<Vec3> attractors;
    attractors.reserve(targetAttr);
    for (int a = 0; a < targetAttr; ++a) {
        const Lobe& lb = lobes[a % int(lobes.size())];
        Vec3 u{0, 0, 0};
        for (int tr = 0; tr < 10; ++tr) {
            u = {rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f)};
            float r2 = dot3(u, u);
            if (r2 <= 1.0f && r2 >= 0.10f) break;
        }
        attractors.push_back({lb.ctr.x + u.x * lb.rx,
                              std::max(worldOrigin.y + trunkH * 0.72f, lb.ctr.y + u.y * lb.ry),
                              lb.ctr.z + u.z * lb.rz});
    }

    // 2. Curved/gnarled trunk spine up to trunkH + initial scaffold limbs reaching each lobe
    std::vector<ScNode> nodes;
    nodes.reserve(worldLod ? 220 : 380);
    int trunkSegs = 4;
    Vec3 leanDir = norm3({rng.range(-0.14f, 0.14f), 1.0f, rng.range(-0.14f, 0.14f)});
    Vec3 curP = worldOrigin;
    for (int i = 0; i <= trunkSegs; ++i) {
        ScNode nd;
        nd.pos = curP;
        nd.dir = leanDir;
        nd.parent = (i == 0) ? -1 : (i - 1);
        nd.depth = i;
        if (nd.parent >= 0) nodes[nd.parent].children.push_back(int(nodes.size()));
        nodes.push_back(nd);
        float tStep = trunkH / float(trunkSegs);
        leanDir = norm3(leanDir + Vec3{rng.range(-0.12f, 0.12f), 0.15f, rng.range(-0.12f, 0.12f)} * st.gnarl);
        curP = curP + leanDir * tStep;
    }

    int apexIdx = int(nodes.size()) - 1;
    for (int l = 0; l < nLobes; ++l) {
        Vec3 toLobe = norm3(lobes[l].ctr - nodes[apexIdx].pos);
        Vec3 midDir = norm3(toLobe + Vec3{0.0f, 0.18f, 0.0f});
        ScNode nd;
        nd.pos = nodes[apexIdx].pos + midDir * (segLen * 1.15f);
        nd.dir = midDir;
        nd.parent = apexIdx;
        nd.depth = nodes[apexIdx].depth + 1;
        nodes[apexIdx].children.push_back(int(nodes.size()));
        nodes.push_back(nd);
    }

    // 3. Iterative Space Colonization Loop (Runions et al. 2007)
    const int maxNodes = worldLod ? 185 : 330;
    const int maxIters = worldLod ? 48 : 72;
    const float inflR2 = inflR * inflR;
    const float killR2 = killR * killR;
    std::vector<uint8_t> attrAlive(attractors.size(), 1u);
    std::vector<Vec3> accDir;
    std::vector<int>  accCnt;

    for (int iter = 0; iter < maxIters && int(nodes.size()) < maxNodes; ++iter) {
        size_t nNow = nodes.size();
        accDir.assign(nNow, Vec3{0, 0, 0});
        accCnt.assign(nNow, 0);
        int aliveCount = 0;

        for (size_t ai = 0; ai < attractors.size(); ++ai) {
            if (!attrAlive[ai]) continue;
            ++aliveCount;
            const Vec3& ap = attractors[ai];
            int bestNode = -1;
            float bestD2 = inflR2;
            for (size_t ni = size_t(std::max(1, trunkSegs - 1)); ni < nNow; ++ni) {
                Vec3 diff = ap - nodes[ni].pos;
                float d2 = dot3(diff, diff);
                if (d2 < killR2) { attrAlive[ai] = 0u; bestNode = -1; break; }
                if (d2 < bestD2) { bestD2 = d2; bestNode = int(ni); }
            }
            if (bestNode >= 0) {
                Vec3 diff = norm3(ap - nodes[bestNode].pos);
                accDir[bestNode] = accDir[bestNode] + diff;
                accCnt[bestNode] += 1;
            }
        }
        if (aliveCount == 0) break;

        bool grewAny = false;
        for (size_t ni = 0; ni < nNow && int(nodes.size()) < maxNodes; ++ni) {
            if (accCnt[ni] == 0) continue;
            Vec3 avg = norm3(accDir[ni]);
            Vec3 jit{rng.range(-1.0f, 1.0f), rng.range(-0.5f, 0.7f), rng.range(-1.0f, 1.0f)};
            Vec3 growD = norm3(avg * 0.78f + nodes[ni].dir * 0.16f + Vec3{0.0f, st.gravitropism * 0.24f, 0.0f} + jit * (st.gnarl * 0.34f));
            Vec3 newP = nodes[ni].pos + growD * segLen;
            if (nodes[ni].parent >= 0 && len3(newP - nodes[nodes[ni].parent].pos) < segLen * 0.55f) continue;

            ScNode ch;
            ch.pos = newP;
            ch.dir = growD;
            ch.parent = int(ni);
            ch.depth = nodes[ni].depth + 1;
            nodes[ni].children.push_back(int(nodes.size()));
            nodes.push_back(ch);
            grewAny = true;

            for (size_t ai = 0; ai < attractors.size(); ++ai) {
                if (!attrAlive[ai]) continue;
                Vec3 d = attractors[ai] - newP;
                if (dot3(d, d) < killR2) attrAlive[ai] = 0u;
            }
        }
        if (!grewAny) break;
    }

    // 4. Node Smoothing / Relocation + Exact Leonardo da Vinci Pipe Model (E = 2.35)
    std::vector<Vec3> smoothPos(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        smoothPos[i] = nodes[i].pos;
        if (nodes[i].parent >= 0 && nodes[i].children.size() == 1u) {
            Vec3 p0 = nodes[nodes[i].parent].pos;
            Vec3 p2 = nodes[nodes[i].children[0]].pos;
            smoothPos[i] = nodes[i].pos * 0.74f + (p0 + p2) * 0.13f;
        }
    }
    for (size_t i = 0; i < nodes.size(); ++i) nodes[i].pos = smoothPos[i];

    constexpr float kPipeE = 2.35f;
    for (int i = int(nodes.size()) - 1; i >= 0; --i) {
        if (nodes[i].children.empty()) {
            nodes[i].rad = tipR;
        } else {
            float sumE = 0.0f;
            for (int c : nodes[i].children) sumE += std::pow(nodes[c].rad, kPipeE);
            nodes[i].rad = std::pow(sumE, 1.0f / kPipeE);
        }
    }
    float trunkBaseR = std::max(nodes[0].rad, H * 0.038f);
    float radNorm = (nodes[0].rad > 1e-4f) ? (trunkBaseR / nodes[0].rad) : 1.0f;
    radNorm = std::clamp(radNorm, 0.72f, 1.55f);
    for (auto& nd : nodes) nd.rad *= radNorm;
    trunkBaseR = nodes[0].rad;

    // 5. Continuous Primary/Secondary/Tertiary Chains + Parallel-Transport Generalized Cylinder Bark Tubes
    std::vector<uint8_t> visited(nodes.size(), 0u);
    auto emitChain = [&](int startIdx) {
        std::vector<int> chain;
        int cur = startIdx;
        if (nodes[cur].parent >= 0) chain.push_back(nodes[cur].parent);
        while (cur >= 0) {
            chain.push_back(cur);
            visited[cur] = 1u;
            int bestChild = -1;
            float bestR = -1.0f;
            for (int c : nodes[cur].children) {
                if (!visited[c] && nodes[c].rad > bestR) { bestR = nodes[c].rad; bestChild = c; }
            }
            cur = bestChild;
        }
        if (chain.size() < 2u) return;

        float chainMaxR = nodes[chain[0]].rad;
        int sides = (chainMaxR > trunkBaseR * 0.40f) ? (worldLod ? 6 : 8)
                  : ((chainMaxR > trunkBaseR * 0.16f) ? (worldLod ? 5 : 6) : 4);
        int nPts = int(chain.size());
        std::vector<uint32_t> ringIdx(size_t(nPts) * size_t(sides + 1));

        Vec3 prevFwd = norm3(nodes[chain[1]].pos - nodes[chain[0]].pos);
        Vec3 rt, up;
        make_up_basis(prevFwd, rt, up);
        float uvV = 0.0f;

        OrganSpine sp;
        bool exportSpine = (startIdx > 0 && chainMaxR < trunkBaseR * 0.48f && outSpines.size() < maxSpines);

        for (int i = 0; i < nPts; ++i) {
            int ni = chain[i];
            Vec3 p = nodes[ni].pos;
            Vec3 fwd = (i + 1 < nPts) ? norm3(nodes[chain[i + 1]].pos - p)
                                      : norm3(p - nodes[chain[i - 1]].pos);
            if (i > 0) {
                uvV += len3(p - nodes[chain[i - 1]].pos) * 0.48f;
                Vec3 rotAxis = cross3(prevFwd, fwd);
                float sinA = len3(rotAxis);
                if (sinA > 1e-4f) {
                    Vec3 k = rotAxis * (1.0f / sinA);
                    float cosA = std::clamp(dot3(prevFwd, fwd), -1.0f, 1.0f);
                    auto rodrigues = [&](Vec3 v) {
                        return v * cosA + cross3(k, v) * sinA + k * (dot3(k, v) * (1.0f - cosA));
                    };
                    rt = norm3(rodrigues(rt));
                    up = norm3(cross3(fwd, rt));
                }
                prevFwd = fwd;
            }

            float r = nodes[ni].rad;
            bool isRootRing = (ni <= 1);
            float flare = (ni == 0) ? (1.0f + st.baseFlare * 0.85f)
                        : ((ni == 1) ? (1.0f + st.baseFlare * 0.34f) : 1.0f);
            r *= flare;
            if (i == nPts - 1 && nodes[ni].children.empty()) r = std::max(0.008f, r * 0.55f);

            if (exportSpine) { sp.pts.push_back(p); sp.dirs.push_back(fwd); }

            for (int s = 0; s <= sides; ++s) {
                float sf = float(s) / float(sides);
                float th = sf * 6.2831853f;
                float cs = std::cos(th), sn = std::sin(th);
                float ribMod = (st.ribCount > 0.5f && r > trunkBaseR * 0.25f)
                             ? (1.0f + st.ribAmp * std::cos(th * st.ribCount) * (isRootRing ? 1.85f : 0.75f))
                             : 1.0f;
                Vec3 wp = p + (rt * cs + up * sn) * (r * ribMod);
                if (planet && isRootRing) {
                    float gY = eval_terrain_height(*planet, wp.x, wp.z);
                    if (ni == 0) wp.y = std::min(wp.y, gY - 0.16f);
                    else wp.y = wp.y * 0.65f + std::max(wp.y, gY + segLen * 0.45f) * 0.35f;
                }
                Vec3 wn = norm3(rt * cs + up * sn);
                float ao = (ni <= 1) ? 0.56f : (0.62f + 0.38f * std::clamp(wn.y * 0.5f + 0.5f, 0.0f, 1.0f));
                ringIdx[size_t(i) * size_t(sides + 1) + size_t(s)] =
                    mesh.add_vert(false, wp, wn, sf, uvV, float(st.matSlot), 2.0f, 0.0f, ao);
            }
        }
        for (int i = 0; i < nPts - 1; ++i) {
            for (int s = 0; s < sides; ++s) {
                uint32_t a = ringIdx[size_t(i) * size_t(sides + 1) + size_t(s)];
                uint32_t b = ringIdx[size_t(i + 1) * size_t(sides + 1) + size_t(s)];
                uint32_t c = ringIdx[size_t(i + 1) * size_t(sides + 1) + size_t(s + 1)];
                uint32_t d = ringIdx[size_t(i) * size_t(sides + 1) + size_t(s + 1)];
                mesh.add_quad(false, a, b, c, d);
            }
        }
        if (exportSpine && sp.pts.size() >= 2u) outSpines.push_back(std::move(sp));
    };

    emitChain(0);
    std::vector<int> forkStarts;
    for (int i = 0; i < int(nodes.size()); ++i) {
        if (!visited[i]) forkStarts.push_back(i);
    }
    std::sort(forkStarts.begin(), forkStarts.end(), [&](int a, int b) {
        return nodes[a].rad > nodes[b].rad;
    });
    for (int idx : forkStarts) {
        if (!visited[idx]) emitChain(idx);
    }

    // 6. Gnarled terrain-conforming surface buttress roots radiating from trunk collar
    if (st.baseFlare > 0.35f) {
        int nRoots = worldLod ? 4 : 6;
        float rPhi0 = rng.range(0.0f, 6.2831853f);
        for (int ri = 0; ri < nRoots; ++ri) {
            float az = rPhi0 + float(ri) / float(nRoots) * 6.2831853f + rng.range(-0.24f, 0.24f);
            float rLen = trunkBaseR * rng.range(3.2f, 5.2f);
            int rSegs = 4, rSides = 5;
            std::vector<uint32_t> rRing(size_t(rSegs + 1) * size_t(rSides + 1));
            for (int k = 0; k <= rSegs; ++k) {
                float t = float(k) / float(rSegs);
                float dist = trunkBaseR * 0.45f + rLen * t;
                float rx = worldOrigin.x + std::cos(az + 0.22f * std::sin(t * 3.14f)) * dist;
                float rz = worldOrigin.z + std::sin(az + 0.22f * std::sin(t * 3.14f)) * dist;
                float gY = planet ? eval_terrain_height(*planet, rx, rz) : worldOrigin.y;
                float ry = (k == 0) ? (worldOrigin.y + trunkBaseR * 1.15f)
                                    : (gY + trunkBaseR * 0.42f * (1.0f - t) * (1.0f - t) - 0.14f * t);
                Vec3 p{rx, ry, rz};
                Vec3 fD = norm3({std::cos(az), -0.45f * (1.0f - t) - 0.1f, std::sin(az)});
                Vec3 rRt, rUp; make_up_basis(fD, rRt, rUp);
                float rad = trunkBaseR * (0.48f * (1.0f - 0.78f * t));
                for (int s = 0; s <= rSides; ++s) {
                    float sf = float(s) / float(rSides);
                    float th = sf * 6.2831853f;
                    Vec3 wn = norm3(rRt * std::cos(th) + rUp * std::sin(th));
                    Vec3 wp = p + wn * rad;
                    rRing[size_t(k) * size_t(rSides + 1) + size_t(s)] =
                        mesh.add_vert(false, wp, wn, sf, t * 2.0f, float(st.matSlot), 2.0f, 0.0f, 0.52f + 0.28f * (1.0f - t));
                }
            }
            for (int k = 0; k < rSegs; ++k) {
                for (int s = 0; s < rSides; ++s) {
                    mesh.add_quad(false,
                                  rRing[size_t(k) * size_t(rSides + 1) + size_t(s)],
                                  rRing[size_t(k + 1) * size_t(rSides + 1) + size_t(s)],
                                  rRing[size_t(k + 1) * size_t(rSides + 1) + size_t(s + 1)],
                                  rRing[size_t(k) * size_t(rSides + 1) + size_t(s + 1)]);
                }
            }
        }
    }
}

inline void build_morpho_organism(MeshData& mesh, const BotanyDNA& dna, Vec3 worldOrigin,
                                  float extraScale = 1.0f, const PlanetGenome* planet = nullptr,
                                  bool worldLod = false) {
    SeedRng rng(dna.seed ^ uint64_t(int(worldOrigin.x * 31.0f) * 73856093 ^ int(worldOrigin.z * 31.0f) * 19349663));
    float baseScale = dna.scale * extraScale;
    std::array<std::vector<OrganSpine>, MAX_MORPHO_STAGES> stageSpines;
    const size_t maxSpines = worldLod ? 26u : 48u;
    const size_t opqStart = mesh.opaqueVerts.size();
    const size_t cutStart = mesh.cutoutVerts.size();

    for (int si = 0; si < int(dna.stageCount) && si < MAX_MORPHO_STAGES; ++si) {
        const MorphoStage& st = dna.stages[si];
        auto& outSpines = stageSpines[si];
        int effRec = worldLod ? std::min(1, int(st.recurseMax)) : int(st.recurseMax);

        auto spawnOne = [&](auto& self, Vec3 orig, Vec3 dir, Vec3 braidCtr, float braidR, float braidPh,
                            float lSc, float rSc, int depth) -> void {
            OrganSpine sp;
            bool needSpine = (depth < effRec);
            for (int k = si + 1; k < int(dna.stageCount); ++k) {
                if (dna.stages[k].parentStage == si) { needSpine = true; break; }
            }
            emit_morpho_organ(mesh, st, orig, dir, braidCtr, braidR, braidPh,
                              lSc, rSc, dna.biolum, planet, rng, needSpine ? &sp : nullptr, worldLod);
            if (!needSpine || sp.pts.size() < 2) return;
            if (outSpines.size() < maxSpines) outSpines.push_back(sp);

            // Self-recursion for multi-level sympodial Y-forking, coral-antlers & prickly-pear cladodes!
            if (depth < effRec) {
                int forks = 2;
                float phi0 = rng.range(0.0f, 6.283f);
                for (int f = 0; f < forks; ++f) {
                    if (!rng.chance(st.spawnProb)) continue;
                    float frac = 0.68f + 0.28f * float(f);
                    size_t idx = std::min(sp.pts.size() - 1, size_t(frac * float(sp.pts.size() - 1)));
                    Vec3 pD = sp.dirs[idx], rt, up; make_up_basis(pD, rt, up);
                    float az = phi0 + float(f) * 3.14159265f + rng.range(-0.45f, 0.45f);
                    float pitch = std::clamp(st.pitchEnd * rng.range(0.75f, 1.25f), 0.28f, 1.25f);
                    Vec3 cDir = norm3(pD * std::cos(pitch) + (rt * std::cos(az) + up * std::sin(az)) * std::sin(pitch));
                    self(self, sp.pts[idx], cDir, orig, 0.0f, 0.0f,
                         lSc * st.recurseDecay * rng.range(0.85f, 1.12f),
                         rSc * st.recurseDecay * 0.92f, depth + 1);
                }
            }
        };

        if (st.kind == ORG_SPACE_COLONIZE) {
            emit_space_colonized_skeleton(mesh, st, worldOrigin, baseScale, planet, rng,
                                          outSpines, maxSpines, worldLod);
            continue;
        }

        if (st.parentStage < 0) {
            // Root-level stage spawning around worldOrigin (trunks, bamboo culms, grass tufts, ferns, crystals)
            int total = int(st.count) * int(std::max<uint8_t>(1, st.whorls));
            float baseAz = rng.range(0.0f, 6.283f);
            for (int w = 0; w < int(std::max<uint8_t>(1, st.whorls)); ++w) {
                float wt = (st.whorls > 1) ? float(w) / float(st.whorls - 1) : 0.0f;
                float pitch = st.pitchBase + (st.pitchEnd - st.pitchBase) * wt;
                for (int c = 0; c < int(st.count); ++c) {
                    if (!rng.chance(st.spawnProb)) continue;
                    int idx = w * int(st.count) + c;
                    float az = (st.divAngle < 0.01f)
                             ? (baseAz + float(c) / float(std::max(1, int(st.count))) * 6.2831853f + wt * 0.55f)
                             : (baseAz + float(idx) * st.divAngle);
                    float spR = st.groundSpread * baseScale * std::sqrt(rng.range(0.08f, 1.0f));
                    Vec3 orig = {worldOrigin.x + std::cos(az) * spR, worldOrigin.y, worldOrigin.z + std::sin(az) * spR};
                    if (planet && st.groundSpread > 0.05f) orig.y = eval_terrain_height(*planet, orig.x, orig.z);
                    float braidR = (st.braidTwist > 0.05f) ? (st.baseRadius * baseScale * 1.15f) : 0.0f;
                    if (braidR > 0.0f) {
                        orig.x += std::cos(az) * braidR;
                        orig.z += std::sin(az) * braidR;
                    }
                    float pJit = std::max(0.0f, pitch + rng.range(-0.12f, 0.12f));
                    Vec3 dir = norm3({std::cos(az) * std::sin(pJit), std::cos(pJit), std::sin(az) * std::sin(pJit)});
                    float lJit = baseScale * rng.range(0.84f, 1.16f) * (1.0f - 0.22f * wt);
                    spawnOne(spawnOne, orig, dir, worldOrigin, braidR, az, lJit, baseScale, 0);
                }
            }
            (void)total;
        } else if (st.parentStage < si) {
            // Child stage spawning along every spine produced by parentStage!
            const auto& parents = stageSpines[st.parentStage];
            for (const auto& pSp : parents) {
                if (pSp.pts.size() < 2) continue;
                int nW = std::max(1, int(st.whorls));
                int nC = std::max(1, int(st.count));
                float phiBase = rng.range(0.0f, 6.283f);
                for (int w = 0; w < nW; ++w) {
                    float wt = (nW > 1) ? float(w) / float(nW - 1) : 0.5f;
                    float pt = std::clamp(st.startT + (st.endT - st.startT) * wt, 0.0f, 1.0f);
                    float fIdx = pt * float(pSp.pts.size() - 1);
                    size_t i0 = std::min(pSp.pts.size() - 1, size_t(fIdx));
                    size_t i1 = std::min(pSp.pts.size() - 1, i0 + 1);
                    float fFr = fIdx - float(i0);
                    Vec3 pPos = pSp.pts[i0] * (1.0f - fFr) + pSp.pts[i1] * fFr;
                    Vec3 pDir = norm3(pSp.dirs[i0] * (1.0f - fFr) + pSp.dirs[i1] * fFr);
                    Vec3 rt, up; make_up_basis(pDir, rt, up);

                    // Silhouette length envelope along parent
                    float env = 1.0f;
                    if (st.envSharp > 0.01f) {
                        float dPeak = std::fabs(wt - st.envPeakT) / std::max(0.15f, std::max(st.envPeakT, 1.0f - st.envPeakT));
                        env = std::max(0.28f, 1.0f - std::pow(std::clamp(dPeak, 0.0f, 1.0f), st.envSharp) * 0.72f);
                    }
                    float pitch = st.pitchBase + (st.pitchEnd - st.pitchBase) * wt;
                    for (int c = 0; c < nC; ++c) {
                        if (!rng.chance(st.spawnProb)) continue;
                        float az;
                        if (std::fabs(st.divAngle - 3.14159f) < 0.05f && nC == 2) {
                            // Distichous left/right pinnate leaflets or bamboo twigs!
                            az = (c == 0) ? 0.0f : 3.14159265f;
                        } else if (st.divAngle < 0.01f) {
                            az = phiBase + float(c) / float(nC) * 6.2831853f + float(w) * 0.62f;
                        } else {
                            az = phiBase + float(w * nC + c) * st.divAngle;
                        }
                        Vec3 radial = rt * std::cos(az) + up * std::sin(az);
                        Vec3 cDir = norm3(pDir * std::cos(pitch) + radial * std::sin(pitch));
                        float lSc = baseScale * env * rng.range(0.86f, 1.14f);
                        float rSc = baseScale * std::sqrt(env);
                        spawnOne(spawnOne, pPos, cDir, pPos, 0.0f, 0.0f, lSc, rSc, 0);
                    }
                }
            }
        }
    }

    // Wave 2: Volumetric Canopy Shape Normals & Interior Depth AO (GDC Ghost of Tsushima / SpeedTree)!
    // Replaces flat leaf-card lighting with lush, sunlit 3D billowing crown shading + shaded interior mass.
    Vec3 cSum{0.0f, 0.0f, 0.0f};
    float minY = 1e9f, maxY = -1e9f;
    size_t cCount = 0;
    for (size_t i = cutStart; i < mesh.cutoutVerts.size(); ++i) {
        const auto& v = mesh.cutoutVerts[i];
        cSum = cSum + Vec3{v.pos[0], v.pos[1], v.pos[2]};
        minY = std::min(minY, v.pos[1]);
        maxY = std::max(maxY, v.pos[1]);
        ++cCount;
    }
    for (size_t i = opqStart; i < mesh.opaqueVerts.size(); ++i) {
        const auto& v = mesh.opaqueVerts[i];
        if (v.extra[0] >= 5.5f && v.extra[1] < 4.5f) { // Solid foliage/frond/petal organs (skip bark & crystals)
            cSum = cSum + Vec3{v.pos[0], v.pos[1], v.pos[2]};
            minY = std::min(minY, v.pos[1]);
            maxY = std::max(maxY, v.pos[1]);
            ++cCount;
        }
    }
    if (cCount >= 16) {
        Vec3 center = cSum * (1.0f / float(cCount));
        float maxR2 = 0.0f;
        for (size_t i = cutStart; i < mesh.cutoutVerts.size(); ++i) {
            const auto& v = mesh.cutoutVerts[i];
            Vec3 d = Vec3{v.pos[0], v.pos[1], v.pos[2]} - center;
            maxR2 = std::max(maxR2, dot3(d, d));
        }
        for (size_t i = opqStart; i < mesh.opaqueVerts.size(); ++i) {
            const auto& v = mesh.opaqueVerts[i];
            if (v.extra[0] >= 5.5f && v.extra[1] < 4.5f) {
                Vec3 d = Vec3{v.pos[0], v.pos[1], v.pos[2]} - center;
                maxR2 = std::max(maxR2, dot3(d, d));
            }
        }
        float crownRad = std::sqrt(maxR2);
        float ySpan = std::max(0.35f, maxY - minY);
        if (crownRad > 0.45f) {
            Vec3 nCenter = center - Vec3{0.0f, crownRad * 0.28f, 0.0f};
            auto applyCrown = [&](UnivVert& v, float sphereBlend) {
                Vec3 vp{v.pos[0], v.pos[1], v.pos[2]};
                Vec3 vn{v.nrm[0], v.nrm[1], v.nrm[2]};
                Vec3 nSph = norm3(vp - nCenter);
                Vec3 nOut = norm3(vn * (1.0f - sphereBlend) + nSph * sphereBlend);
                v.nrm[0] = nOut.x; v.nrm[1] = nOut.y; v.nrm[2] = nOut.z;
                float shellFrac  = std::clamp(len3(vp - center) / crownRad, 0.0f, 1.0f);
                float heightFrac = std::clamp((vp.y - minY) / ySpan, 0.0f, 1.0f);
                float depthAO = 0.50f + 0.50f * (0.55f * shellFrac + 0.45f * heightFrac);
                v.extra[3] = std::clamp(v.extra[3] * depthAO, 0.30f, 1.0f);
            };
            for (size_t i = cutStart; i < mesh.cutoutVerts.size(); ++i) {
                applyCrown(mesh.cutoutVerts[i], 0.66f);
            }
            for (size_t i = opqStart; i < mesh.opaqueVerts.size(); ++i) {
                if (mesh.opaqueVerts[i].extra[0] >= 5.5f && mesh.opaqueVerts[i].extra[1] < 4.5f) {
                    applyCrown(mesh.opaqueVerts[i], 0.34f);
                }
            }
        }
    }
}

// =============================================================================
// 4. SOTA 3: Abiotic Viability + Multi-Generation Self-Thinning Ecological
//    Succession Simulator (Far Cry 5 GDC + Lane & Prusinkiewicz 2002)
//    Paired with Rule-of-Thirds 3D SDF Geological Monuments & Biome Landmarks!
// =============================================================================
inline void populate_planet_ecosystem(const PlanetGenome& p, MeshData& mesh, uint64_t scatterSeed = 777ull) {
    build_terrain_mesh(mesh, p);
    build_liquid_mesh(mesh, p);
    SeedRng rng(p.seed ^ scatterSeed);

    const bool isVolcanic  = (p.liquidEmissive > 0.5f);
    const bool isStratMesa = (p.terrain.strataSteps > 3.0f && p.physics.hydrosphere < 0.25f);
    const bool isOasis     = (p.terrain.duneAmp > 2.0f && p.hasLiquid);
    const bool isCryo      = (p.physics.insolation < 0.20f && p.atmoDensity > 0.20f);
    const bool isKarst     = (p.terrain.karstWeight > 0.30f && !isVolcanic && !isCryo);
    const bool isMangrove  = (p.hasLiquid && p.physics.hydrosphere > 0.78f && p.physics.insolation > 0.65f && !isVolcanic);
    const bool isXeno      = (p.physics.xenobiology > 0.35f);
    const bool isWoodland  = (p.floraDensity > 0.45f && p.physics.hydrosphere > 0.35f && !isVolcanic && !isCryo);

    Vec3 sunD = norm3({p.sunDir[0], p.sunDir[1], p.sunDir[2]});

    auto inCamCorridor = [](float x, float z, float padX = 9.0f) {
        return std::fabs(x) < padX && z > 12.0f && z < 36.0f;
    };

    // -------------------------------------------------------------------------
    // A. SOTA 2 Rule-of-Thirds 3D Volumetric SDF Geological Monuments!
    //    True 3D non-heightfield arches, grotto bridges & overhanging cliff blocks!
    // -------------------------------------------------------------------------
    auto placeArch = [&](float x, float z, float yaw, float scale, SdfMonumentKind kind, int matSlot) {
        float y = eval_terrain_height(p, x, z);
        if (p.hasLiquid && (kind == SDF_MON_KARST_BRIDGE || kind == SDF_MON_BASALT_ARCH)) {
            y = std::max(y, p.liquidLevel - 0.65f);
        }
        build_sdf_monument(mesh, {x, y - 0.8f * scale, z}, yaw, scale, kind, matSlot, rng.next_u64());
    };

    if (isStratMesa) {
        // Iconic Monument Valley / Delicate Arch stratified sandstone arch on left-midground Rule of Thirds!
        placeArch(-13.5f, -18.5f, 0.38f, 1.18f, SDF_MON_SANDSTONE_ARCH, 0);
    } else if (isVolcanic) {
        // Jagged volcanic basalt lava-tube arch spanning across the glowing molten lava river!
        placeArch(-3.5f, -17.0f, 0.24f, 1.12f, SDF_MON_BASALT_ARCH, 0);
    } else if (isCryo) {
        // Razor-sharp translucent sapphire glacier ice arch framing the ringed gas giant!
        placeArch(11.5f, -17.5f, -0.36f, 1.18f, SDF_MON_ICE_ARCH, 6);
    } else if (isXeno) {
        // Dramatic undercut twilight karst sea-arch rising from the bioluminescent lagoon!
        placeArch(11.0f, -17.0f, -0.34f, 1.10f, SDF_MON_KARST_BRIDGE, 0);
    } else if (isKarst) {
        // Iconic Guilin Elephant-Trunk undercut limestone karst sea-arch framing the misty valley!
        placeArch(-5.5f, -20.0f, 0.28f, 1.34f, SDF_MON_KARST_BRIDGE, 0);
    }

    // Houdini-style Voronoi-fractured stratified overhanging cliff outcrops (replaces generic foreground rocks!)
    int nOutcrops = isOasis ? 3 : (isCryo ? 4 : 6);
    int placedOutcrops = 0;
    for (int att = 0; att < 140 && placedOutcrops < nOutcrops; ++att) {
        float x = rng.range(-56.0f, 56.0f), z = rng.range(-48.0f, 18.0f);
        if (inCamCorridor(x, z, 9.5f)) continue;
        TerrainSample ts = eval_terrain_sample(p, x, z);
        if (p.hasLiquid && ts.height < p.liquidLevel - 0.2f) continue;
        if (isOasis && p.hasLiquid && ts.height < p.liquidLevel + 2.8f) continue;
        if (eval_terrain_normal(p, x, z).y < 0.66f) continue;
        int slot = (isStratMesa || isOasis) ? 0 : (isCryo ? (rng.chance(0.55f) ? 6 : 0) : (rng.chance(0.25f) ? 1 : 0));
        build_sdf_monument(mesh, {x, ts.height - 0.5f, z}, rng.range(0.0f, 6.283f),
                           rng.range(0.85f, 1.45f), SDF_MON_STRATA_OUTCROP, slot, rng.next_u64());
        ++placedOutcrops;
    }

    // Biome-specific geological formations (Basalt Columns, Sandstone Hoodoos, Glacial Seracs)
    if (isVolcanic) {
        int placedCols = 0;
        for (int att = 0; att < 420 && placedCols < 24; ++att) {
            float x = rng.range(-64.0f, 64.0f), z = rng.range(-58.0f, 26.0f);
            if (inCamCorridor(x, z, 8.0f)) continue;
            TerrainSample ts = eval_terrain_sample(p, x, z);
            if (ts.height < p.liquidLevel - 1.2f || ts.height > p.liquidLevel + 4.8f) continue;
            build_basalt_column_cluster(mesh, {x, ts.height - 0.35f, z}, rng.range(1.05f, 1.65f), 0, rng.next_u64());
            ++placedCols;
        }
    }

    if (isStratMesa) {
        int placedHoodoo = 0;
        for (int att = 0; att < 260 && placedHoodoo < 10; ++att) {
            float x = rng.range(-74.0f, 74.0f), z = rng.range(-74.0f, 16.0f);
            if (std::fabs(x) < 11.5f && z > -22.0f) continue;
            if (std::fabs(x + 13.5f) < 12.0f && std::fabs(z + 18.5f) < 10.0f) continue; // Don't crowd the Sandstone Arch!
            TerrainSample ts = eval_terrain_sample(p, x, z);
            if (eval_terrain_normal(p, x, z).y < 0.72f) continue;
            build_sandstone_hoodoo(mesh, {x, ts.height, z}, rng.range(8.0f, 14.5f), rng.range(1.8f, 3.0f), 0, rng.next_u64());
            ++placedHoodoo;
        }
    }

    if (isCryo) {
        int placedSerac = 0;
        for (int att = 0; att < 260 && placedSerac < 24; ++att) {
            float x = rng.range(-78.0f, 78.0f), z = rng.range(-76.0f, 20.0f);
            if (inCamCorridor(x, z, 8.5f)) continue;
            TerrainSample ts = eval_terrain_sample(p, x, z);
            if (eval_terrain_normal(p, x, z).y < 0.62f) continue;
            float rad = rng.range(1.3f, 3.2f);
            build_mineral_boulder(mesh, {x, ts.height - rad * 0.20f, z}, rad, rng.chance(0.58f) ? 6 : 0, rng.next_u64(), 3);
            ++placedSerac;
        }
    }

    // Companion talus rockfalls, stratified slabs & desert yardangs
    int rockStyle = isStratMesa ? 1 : (isOasis ? 2 : 0);
    int numBoulders = isOasis ? 12 : int(38.0f * std::max(0.55f, p.boulderDensity));
    int placedBoulders = 0;
    for (int attempt = 0; attempt < numBoulders * 6 && placedBoulders < numBoulders; ++attempt) {
        float x = rng.range(-86.0f, 86.0f), z = rng.range(-86.0f, 24.0f);
        if (inCamCorridor(x, z, 6.5f)) continue;
        TerrainSample ts = eval_terrain_sample(p, x, z);
        if (p.hasLiquid && ts.height < p.liquidLevel - 0.35f) continue;
        if (isOasis && p.hasLiquid && ts.height < p.liquidLevel + 2.2f) continue;
        if (eval_terrain_normal(p, x, z).y < 0.70f) continue;
        if (p.terrain.erosionStrength > 0.05f && ts.ridgeMap > 0.35f && rng.chance(0.75f)) continue;
        float rad = rng.range(0.80f, 2.5f) * (ts.ridgeMap < -0.18f ? 1.15f : 0.92f);
        int slot = (isStratMesa || isOasis) ? 0 : (rng.chance(0.30f) ? 1 : 0);
        build_mineral_boulder(mesh, {x, ts.height - rad * 0.28f, z}, rad, slot, rng.next_u64(), rockStyle);
        if (rad > 1.45f && rng.chance(0.65f)) {
            float ca = rng.range(0.0f, 6.283f), cr = rad * rng.range(0.95f, 1.55f);
            float cx = x + std::cos(ca) * cr, cz = z + std::sin(ca) * cr;
            float cy = eval_terrain_height(p, cx, cz);
            build_mineral_boulder(mesh, {cx, cy - rad * 0.14f, cz}, rad * rng.range(0.38f, 0.62f), slot, rng.next_u64(), rockStyle);
        }
        ++placedBoulders;
    }

    // Fallen nurse logs on forested woodland worlds
    std::vector<Vec3> nurseLogs;
    if (isWoodland) {
        for (int att = 0; att < 140 && nurseLogs.size() < 12u; ++att) {
            float x = rng.range(-62.0f, 62.0f), z = rng.range(-56.0f, 20.0f);
            if (inCamCorridor(x, z, 7.5f)) continue;
            float y = eval_terrain_height(p, x, z);
            if (p.hasLiquid && y < p.liquidLevel + 0.15f) continue;
            if (eval_terrain_normal(p, x, z).y < 0.80f) continue;
            if (p.physics.insolation < 0.45f && y > p.highlandStart + 3.0f) continue;
            build_fallen_mossy_log(mesh, {x, y, z}, rng.range(0.0f, 6.283f),
                                   rng.range(4.2f, 7.8f), rng.range(0.24f, 0.42f), 4, p, rng.next_u64());
            nurseLogs.push_back({x, y, z});
        }
    }

    if (p.species.empty() || p.floraDensity <= 0.01f) return;

    std::vector<int> byTier[4];
    for (int i = 0; i < int(p.species.size()); ++i) {
        byTier[std::min(3, int(p.species[i].tier))].push_back(i);
    }

    // -------------------------------------------------------------------------
    // B. SOTA 3: Abiotic Terrain Viability Scorer (Far Cry 5 GDC)
    //    Combines slope, concavity/moisture (ridgeMap), sun-aspect warmth,
    //    altitude snowline, and water shoreline distance!
    // -------------------------------------------------------------------------
    auto evalViability = [&](float x, float z, int tier, float& outY) -> float {
        TerrainSample ts = eval_terrain_sample(p, x, z);
        outY = ts.height;
        Vec3 n = eval_terrain_normal(p, x, z);
        float minSlopeY = (tier == 3) ? 0.50f : ((tier == 0 && isXeno) ? 0.62f : 0.68f);
        if (n.y < minSlopeY) return 0.0f;
        if (tier == 0 && p.terrain.erosionStrength > 0.05f && ts.ridgeMap > 0.56f) return 0.0f;
        if (p.hasLiquid) {
            float minW = (isMangrove && tier == 0) ? (p.liquidLevel - 0.55f) : (p.liquidLevel + (tier == 0 ? 0.18f : 0.06f));
            if (outY < minW) return 0.0f;
            if (isOasis && outY > p.liquidLevel + (tier == 0 ? 4.8f : 2.6f)) return 0.0f;
        }
        if (tier == 0 && p.physics.insolation < 0.45f && outY > p.highlandStart + 9.0f) return 0.0f;

        float slopeScore   = std::clamp((n.y - minSlopeY) / (1.0f - minSlopeY), 0.0f, 1.0f);
        float moistScore   = std::clamp(0.55f - 0.50f * ts.ridgeMap, 0.15f, 1.0f); // Concave valleys hold moisture!
        float sunAspect    = std::clamp(0.50f + 0.50f * dot3(n, sunD), 0.25f, 1.0f);
        float waterProx    = 1.0f;
        if (p.hasLiquid) {
            float dh = std::max(0.0f, outY - p.liquidLevel);
            waterProx = isOasis ? std::exp(-dh * 0.42f) : (0.65f + 0.35f * std::exp(-dh * 0.12f));
        }
        float altPenalty   = (p.physics.insolation < 0.45f && outY > p.highlandStart)
                           ? std::clamp(1.0f - (outY - p.highlandStart) / 10.0f, 0.15f, 1.0f) : 1.0f;
        return slopeScore * moistScore * sunAspect * waterProx * altPenalty;
    };

    // -------------------------------------------------------------------------
    // C. Multi-Generation Self-Thinning Ecological Succession (Lane & Prusinkiewicz 2002)
    //    Gen 0: Ancient champion trees claim prime moist valleys (large competition radius)
    //    Gen 1: Mature second-generation stand propagates outside champion drip-lines
    //    Gen 2: Young forest-edge saplings create natural age-gradient borders!
    // -------------------------------------------------------------------------
    struct EcoPlant {
        Vec3  pos;
        float scale;
        float compR;   // Canopy competition / self-thinning radius
        float trunkR;  // Tight trunk exclusion radius (understory CAN grow inside compR outside trunkR!)
        int   spIdx;
        int   gen;
    };
    std::vector<EcoPlant> canopyPop;

    int targetCanopy = isOasis ? 18 : int(40.0f * p.floraDensity);
    if (!byTier[0].empty() && targetCanopy > 0) {
        auto collidesCanopy = [&](float x, float z, float myCompR) {
            for (const auto& ep : canopyPop) {
                float dx = ep.pos.x - x, dz = ep.pos.z - z;
                float minD = std::max(ep.compR, myCompR) * 0.86f;
                if (dx * dx + dz * dz < minD * minD) return true;
            }
            return false;
        };

        // Gen 0: Ancient Old-Growth Champion Trees (selected via Mitchell best-of-5 abiotic viability!)
        int nChamps = std::max(6, targetCanopy / 3);
        for (int c = 0; c < nChamps; ++c) {
            float bestV = -1.0f, bx = 0, bz = 0, by = 0;
            for (int k = 0; k < 14; ++k) {
                float x = rng.range(-78.0f, 78.0f), z = rng.range(-78.0f, 20.0f);
                if (std::fabs(x) < 13.5f && z > 6.0f && z < 36.0f) continue;
                float y = 0.0f;
                float v = evalViability(x, z, 0, y);
                if (v <= 0.12f) continue;
                if (collidesCanopy(x, z, 5.4f)) continue;
                if (v > bestV) { bestV = v; bx = x; bz = z; by = y; }
            }
            if (bestV > 0.12f) {
                float sc = rng.range(1.06f, 1.36f) * (0.85f + 0.25f * bestV);
                int spIdx = byTier[0][rng.range_int(0, int(byTier[0].size()) - 1)];
                canopyPop.push_back({{bx, by, bz}, sc, 5.2f * sc, 1.55f * sc, spIdx, 0});
            }
        }

        // Gen 1 & Gen 2: Local Seed Propagation & Self-Thinning (natural age-gradient forest edges!)
        for (int gen = 1; gen <= 2; ++gen) {
            int genQuota = (gen == 1) ? (targetCanopy * 4 / 9) : (targetCanopy - int(canopyPop.size()));
            size_t parentCount = canopyPop.size();
            if (parentCount == 0) break;
            int added = 0;
            for (int att = 0; att < genQuota * 24 && added < genQuota; ++att) {
                const EcoPlant& par = canopyPop[rng.range_int(0, int(parentCount) - 1)];
                float ang = rng.range(0.0f, 6.2831853f);
                float dist = par.compR * rng.range(1.05f, isOasis ? 2.1f : 2.65f);
                float x = par.pos.x + std::cos(ang) * dist;
                float z = par.pos.z + std::sin(ang) * dist;
                if (std::fabs(x) > 96.0f || std::fabs(z) > 96.0f) continue;
                if (std::fabs(x) < 13.5f && z > 6.0f && z < 36.0f) continue;
                float y = 0.0f;
                float v = evalViability(x, z, 0, y);
                if (v < 0.10f) continue;
                // Gen 1 = mature mid-age stand; Gen 2 = younger forest-edge saplings!
                float sc = (gen == 1) ? rng.range(0.82f, 1.10f) : rng.range(0.56f, 0.84f);
                float cR = 4.2f * sc;
                if (collidesCanopy(x, z, cR)) continue;
                int spIdx = rng.chance(0.75f) ? par.spIdx : byTier[0][rng.range_int(0, int(byTier[0].size()) - 1)];
                canopyPop.push_back({{x, y, z}, sc, cR, 1.35f * sc, spIdx, gen});
                ++added;
            }
        }

        for (const auto& ep : canopyPop) {
            build_morpho_organism(mesh, p.species[ep.spIdx], {ep.pos.x, ep.pos.y - 0.08f, ep.pos.z}, ep.scale, &p, true);
        }
    }

    // -------------------------------------------------------------------------
    // D. Far Cry 5 Priority-Radius Understory, Nurse-Log Halos & Sunlit Clearings!
    //    Tier 1 (shrubs/bamboo/cacti) & Tier 2 (ferns/wildflowers/reeds) obey
    //    tight trunk exclusion while thriving under canopies or in sunlit glades!
    // -------------------------------------------------------------------------
    auto scatterUnderstory = [&](int tier, int targetCount, float minR, float maxR,
                                 float scaleLo, float scaleHi, bool shadeLoving) {
        if (byTier[tier].empty() || targetCount <= 0) return;
        int placed = 0;
        for (int att = 0; att < targetCount * 20 && placed < targetCount; ++att) {
            float x = 0.0f, z = 0.0f;
            if (shadeLoving && !nurseLogs.empty() && rng.chance(0.18f)) {
                Vec3 lg = nurseLogs[rng.range_int(0, int(nurseLogs.size()) - 1)];
                float a = rng.range(0.0f, 6.283f), r = rng.range(0.9f, 3.6f);
                x = lg.x + std::cos(a) * r; z = lg.z + std::sin(a) * r;
            } else if (shadeLoving && !canopyPop.empty() && rng.chance(0.58f)) {
                const EcoPlant& tr = canopyPop[rng.range_int(0, int(canopyPop.size()) - 1)];
                float a = rng.range(0.0f, 6.283f), r = rng.range(tr.trunkR + 0.4f, tr.compR * 1.25f);
                x = tr.pos.x + std::cos(a) * r; z = tr.pos.z + std::sin(a) * r;
            } else {
                float r = std::sqrt(rng.range(minR * minR, maxR * maxR));
                float a = rng.range(0.0f, 6.283f);
                x = std::cos(a) * r; z = std::sin(a) * r;
            }
            if (std::fabs(x) > 100.0f || std::fabs(z) > 100.0f) continue;
            if (tier == 1 && inCamCorridor(x, z, 10.5f)) continue;
            if (tier == 2 && inCamCorridor(x, z, 4.0f)) continue;

            // Far Cry 5 priority check: never intersect a canopy tree's tight trunk exclusion core!
            bool hitsTrunk = false;
            for (const auto& tr : canopyPop) {
                float dx = tr.pos.x - x, dz = tr.pos.z - z;
                if (dx * dx + dz * dz < tr.trunkR * tr.trunkR) { hitsTrunk = true; break; }
            }
            if (hitsTrunk) continue;

            float y = 0.0f;
            float v = evalViability(x, z, tier, y);
            if (v < 0.08f) continue;

            int spIdx = byTier[tier][rng.range_int(0, int(byTier[tier].size()) - 1)];
            float sc = rng.range(scaleLo, scaleHi) * (0.82f + 0.30f * v);
            build_morpho_organism(mesh, p.species[spIdx], {x, y - 0.08f, z}, sc, &p, true);
            ++placed;
        }
    };

    int nMid    = isOasis ? 14 : int(30.0f * p.floraDensity);
    int nGround = isOasis ? 38 : int(64.0f * p.floraDensity);
    int nCryst  = (isCryo || isXeno) ? 32 : int(22.0f * std::max(0.65f, p.floraDensity));

    scatterUnderstory(1, nMid,    8.5f, 82.0f, 0.72f, 1.24f, true);
    scatterUnderstory(2, nGround, 5.0f, 68.0f, 0.68f, 1.28f, true);
    scatterUnderstory(3, nCryst,  7.5f, 78.0f, 0.85f, 1.65f, false);
}

} // namespace univ
