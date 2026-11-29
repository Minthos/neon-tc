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

inline float eval_terrain_height(const TerrainDNA& td, float x, float z) {
    uint32_t s = uint32_t(td.seed ^ (td.seed >> 32));
    float fx = x * td.baseFreq, fz = z * td.baseFreq;

    // 1. Domain-warped tectonic folding + ridged multifractal alpine arêtes
    float wx = fbm2_cpu(fx * 0.65f + 13.7f, fz * 0.65f - 8.2f, s + 101u, 3) * td.warpAmp;
    float wz = fbm2_cpu(fx * 0.65f - 5.1f,  fz * 0.65f + 19.4f, s + 211u, 3) * td.warpAmp;
    float base  = fbm2_cpu(fx + wx, fz + wz, s, 5);
    float ridge = ridged2_cpu(fx * 1.18f + wx * 0.72f, fz * 1.18f + wz * 0.72f, s + 313u, 5) * 2.0f - 0.85f;
    float h = (base * (1.0f - td.ridgeWeight) + ridge * td.ridgeWeight) * td.upliftAmp;

    // 1B. Analytical hydraulic erosion gullies & dendritic drainage chutes on uplifted mountains!
    if (td.duneAmp < 2.0f && td.craterWeight < 0.55f && td.upliftAmp > 10.0f) {
        float ex = x * 0.038f + wx * 1.65f, ez = z * 0.038f + wz * 1.65f;
        float rill1 = ridged2_cpu(ex, ez, s + 359u, 4);
        float rill2 = ridged2_cpu(ex * 2.15f + 4.3f, ez * 2.15f - 7.1f, s + 389u, 3);
        float elevMask = smoothstep_cpu(-1.5f, td.upliftAmp * 0.45f, h);
        // Carve sharp V-gullies downward while keeping rocky arête ribs proud!
        float gully = (1.0f - rill1) * 0.72f + (1.0f - rill2) * 0.28f;
        h -= gully * elevMask * td.upliftAmp * (0.14f + 0.14f * td.ridgeWeight);
    }

    // 2. Fluvial meandering valleys, V-canyons & U-shaped glacial fjords
    if (td.riverDepth > 0.01f) {
        float rx = x * td.riverFreq + 1.4f * fbm2_cpu(x * td.riverFreq * 0.7f, z * td.riverFreq * 0.7f, s + 419u, 3);
        float rz = z * td.riverFreq + 1.4f * fbm2_cpu(x * td.riverFreq * 0.7f + 7.1f, z * td.riverFreq * 0.7f - 4.3f, s + 467u, 3);
        float channel = std::fabs(fbm2_cpu(rx, rz, s + 521u, 3));
        float carve = 1.0f - smoothstep_cpu(0.02f, 0.34f, std::pow(channel, 1.0f / std::max(0.5f, td.valleyPower)));
        h -= carve * td.riverDepth * td.upliftAmp * 0.85f;
    }

    // 3. Stratigraphic sedimentary caprock mesas + concave talus aprons (Monument Valley / Utah!)
    if (td.strataSteps > 0.5f) {
        float stepH = std::max(2.0f, td.upliftAmp / td.strataSteps);
        float u = h / stepH;
        float fl = std::floor(u), fr = u - fl;
        // Asymmetric mesa profile: gentle talus ramp (0..0.62) -> sheer vertical sandstone caprock cliff (0.62..0.84) -> flat bench!
        float sh = 0.04f + 0.24f * (1.0f - std::clamp(td.strataSharpness, 0.0f, 1.0f));
        float cliff = smoothstep_cpu(0.58f - sh, 0.76f + sh, fr);
        float talus = fr * fr * 0.28f;
        float stepped = fl + talus * (1.0f - cliff) + cliff;
        // Subtle vertical canyon chimney flutes along cliff faces
        float flute = (ridged2_cpu(x * 0.09f + wx, z * 0.09f + wz, s + 577u, 3) - 0.5f) * 0.18f;
        h = (stepped * 0.84f + u * 0.16f + flute * cliff * (1.0f - cliff) * 3.0f) * stepH;
    }

    // 4. Sculpted asymmetric craggy Voronoi karst limestone monoliths (Guilin / Ha Long — NOT smooth cones!)
    if (td.karstWeight > 0.01f) {
        // Strong multi-scale horizontal domain warp breaks radial symmetry into rugged rocky buttresses!
        float kwx = fbm2_cpu(x * 0.032f + 4.1f, z * 0.032f - 6.7f, s + 613u, 4) * 0.55f
                  + fbm2_cpu(x * 0.085f, z * 0.085f, s + 619u, 3) * 0.16f;
        float kwz = fbm2_cpu(x * 0.032f - 9.2f, z * 0.032f + 3.4f, s + 631u, 4) * 0.55f
                  + fbm2_cpu(x * 0.085f + 5.0f, z * 0.085f - 2.0f, s + 643u, 3) * 0.16f;
        float f1 = 0.0f, edge = 0.0f, cellR = 0.5f;
        voronoi2_cpu(x * td.karstScale + kwx, z * td.karstScale + kwz, s + 641u, f1, edge, cellR);

        // Combine steep buttressed cliff walls + jagged limestone summit crags + stepped horizontal benches!
        float spireCore = 1.0f - smoothstep_cpu(0.05f, 0.44f, f1);
        float shoulder  = smoothstep_cpu(0.06f, 0.34f, edge) * (1.0f - smoothstep_cpu(0.24f, 0.58f, f1));
        float cragRidge = ridged2_cpu(x * 0.052f + kwx * 0.9f, z * 0.052f + kwz * 0.9f, s + 683u, 4);
        float rawKarst  = (std::pow(spireCore, 0.62f) * 0.80f + shoulder * 0.34f)
                        * (0.68f + 0.62f * cragRidge) * (0.48f + 1.08f * cellR) * td.upliftAmp * 1.24f;
        // Subtle horizontal karst dissolution benches on the limestone towers
        float benchU = rawKarst / 4.2f;
        float benchF = benchU - std::floor(benchU);
        float karstH = (std::floor(benchU) + smoothstep_cpu(0.18f, 0.82f, benchF) * 0.72f + benchF * 0.28f) * 4.2f;

        float valleyFloor = base * 2.0f - 1.6f;
        h = valleyFloor * (1.0f - 0.10f * td.karstWeight) + karstH * td.karstWeight;
    }

    // 5. Razor-crested sinuous asymmetric aeolian barchan sand dunes / glacial sastrugi!
    if (td.duneAmp > 0.05f) {
        float ca = std::cos(td.duneAngle), sa = std::sin(td.duneAngle);
        float along  = (x * ca + z * sa) * td.duneFreq;
        float across = (-x * sa + z * ca) * td.duneFreq * 0.28f;
        float warpD  = 2.8f * fbm2_cpu(across + 3.1f, along * 0.22f, s + 751u, 3);
        float phase  = along * 6.283185f + warpD;
        // Asymmetric windward swell + razor-crisp knife-edge barchan crest + steep leeward slip face!
        float asymWave = std::sin(phase + 0.56f * std::sin(phase));
        float sharpRidge = 1.0f - std::fabs(std::sin((phase + 0.35f * std::sin(phase)) * 0.5f));
        float duneProf = (0.5f + 0.5f * asymWave) * 0.58f + std::pow(sharpRidge, 1.35f) * 0.42f;
        float sub = 0.11f * std::sin(phase * 2.2f + 0.8f);
        h += (duneProf - 0.42f + sub) * td.duneAmp;
        // Natural sunken desert oasis hollow nestled smoothly in midground when dunes dominate!
        if (td.duneAmp > 4.0f) {
            float ox = (x + 4.0f) * 0.052f, oz = (z + 6.0f) * 0.044f;
            float d2 = ox * ox + oz * oz;
            float oasisDep = std::exp(-d2 * 1.85f) * 9.5f;
            h = h * (1.0f - 0.65f * std::exp(-d2 * 2.2f)) - oasisDep + 1.8f;
        }
    }

    // 6. Analytical multi-scale impact craters & central volcanic caldera rim + basin
    if (td.craterWeight > 0.01f) {
        h += (crater_field_cpu(x, z, s + 821u, 52.0f) + 0.48f * crater_field_cpu(x, z, s + 911u, 18.0f)
            + 0.24f * crater_field_cpu(x, z, s + 977u, 7.5f)) * td.craterWeight;
    }
    if (td.calderaRadius > 4.0f) {
        float d = std::sqrt((x - 10.0f) * (x - 10.0f) + (z + 8.0f) * (z + 8.0f)) / td.calderaRadius;
        float basin = (1.0f - smoothstep_cpu(0.25f, 0.95f, d)) * (td.upliftAmp * 0.65f);
        float rim   = std::exp(-std::pow((d - 1.05f) / 0.24f, 2.0f)) * (td.upliftAmp * 0.68f);
        h += rim - basin;
    }

    // 7. Fine geological micro-relief (crisp alpine rock crags, talus ribs & erosion rills)
    float microAmp = (td.duneAmp > 4.0f) ? 0.08f : (0.48f + 0.65f * td.ridgeWeight);
    h += (ridged2_cpu(x * 0.095f, z * 0.095f, s + 1091u, 3) - 0.46f) * microAmp;

    // Gentle valley framing so hero showcase cameras always enjoy foreground + scenic vistas
    float rDist = std::sqrt(x * x + z * z);
    h += smoothstep_cpu(26.0f, 135.0f, rDist) * (td.upliftAmp * 0.36f) - 1.1f;
    return h;
}

inline float eval_terrain_height(const PlanetGenome& p, float x, float z) {
    return eval_terrain_height(p.terrain, x, z);
}

inline Vec3 eval_terrain_normal(const PlanetGenome& p, float x, float z) {
    const float e = 0.28f;
    float hL = eval_terrain_height(p, x - e, z), hR = eval_terrain_height(p, x + e, z);
    float hD = eval_terrain_height(p, x, z - e), hU = eval_terrain_height(p, x, z + e);
    return norm3({hL - hR, 2.0f * e, hD - hU});
}

// =============================================================================
// 2. High-Detail Terrain Mesh (320x320 w/ Baked Curvature & Erosion Flow!),
//    Liquid Surface & Fractured Mineral Boulders
// =============================================================================
inline void build_terrain_mesh(MeshData& mesh, const PlanetGenome& p, float halfExtent = 135.0f, int gridN = 320) {
    uint32_t baseV = uint32_t(mesh.opaqueVerts.size());
    float step = (2.0f * halfExtent) / float(gridN);
    int stride = gridN + 1;
    std::vector<float> H(size_t(stride) * size_t(stride));
    for (int iz = 0; iz <= gridN; ++iz) {
        float z = -halfExtent + float(iz) * step;
        for (int ix = 0; ix <= gridN; ++ix) {
            float x = -halfExtent + float(ix) * step;
            H[size_t(iz * stride + ix)] = eval_terrain_height(p, x, z);
        }
    }
    auto sampleH = [&](int ix, int iz) -> float {
        ix = std::clamp(ix, 0, gridN);
        iz = std::clamp(iz, 0, gridN);
        return H[size_t(iz * stride + ix)];
    };
    for (int iz = 0; iz <= gridN; ++iz) {
        float z = -halfExtent + float(iz) * step;
        for (int ix = 0; ix <= gridN; ++ix) {
            float x = -halfExtent + float(ix) * step;
            float y = sampleH(ix, iz);
            // Fast, exact normal directly from the cached 320x320 height grid!
            float hL = sampleH(ix - 1, iz), hR = sampleH(ix + 1, iz);
            float hD = sampleH(ix, iz - 1), hU = sampleH(ix, iz + 1);
            Vec3 n = norm3({hL - hR, 2.0f * step, hD - hU});
            // Multi-radius geometric Laplacian curvature:
            //   < 0.5 = concave gully / crevice / talus foot (cavity AO + sediment/moss/snow traps!)
            //   = 0.5 = flat plane
            //   > 0.5 = convex ridge crest / cliff edge (weathered bright rock edge / wind scour!)
            float avg1 = 0.25f * (hL + hR + hD + hU);
            float avg3 = 0.25f * (sampleH(ix - 3, iz) + sampleH(ix + 3, iz) + sampleH(ix, iz - 3) + sampleH(ix, iz + 3));
            float lap  = (y - avg1) * 1.45f + (y - avg3) * 0.42f;
            float curv = std::clamp(0.5f + lap * 0.34f, 0.0f, 1.0f);
            // Alluvial sediment / talus flow deposition mask (strongest in concave hollows & sloped gullies)
            float slope = 1.0f - n.y;
            float sediment = std::clamp((0.52f - curv) * 2.2f * (0.35f + 1.25f * slope), 0.0f, 1.0f);
            mesh.add_vert(false, {x, y, z}, n, x * 0.08f, z * 0.08f, 0.0f, 0.0f, sediment, curv);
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

inline void build_mineral_boulder(MeshData& mesh, Vec3 center, float radius, int matSlot, uint64_t seed) {
    SeedRng rng(seed);
    Vec3 planes[6]; float pOff[6];
    for (int k = 0; k < 6; ++k) {
        planes[k] = norm3({rng.range(-1, 1), rng.range(-0.6f, 1.0f), rng.range(-1, 1)});
        pOff[k] = rng.range(0.68f, 0.96f);
    }
    float sx = rng.range(0.85f, 1.38f), sy = rng.range(0.55f, 1.05f), sz = rng.range(0.82f, 1.32f);
    uint32_t s32 = uint32_t(seed & 0xFFFFu);
    auto deform = [&](Vec3 d) -> Vec3 {
        float n = 0.16f * fbm2_cpu(d.x * 2.4f + d.z * 1.1f, d.y * 2.4f - d.z * 1.3f, s32, 3);
        Vec3 q = {d.x * (1.0f + n), d.y * (1.0f + n), d.z * (1.0f + n)};
        for (int k = 0; k < 6; ++k) {
            float proj = dot3(q, planes[k]);
            if (proj > pOff[k]) q = q - planes[k] * ((proj - pOff[k]) * 0.72f);
        }
        return {center.x + q.x * radius * sx, center.y + q.y * radius * sy, center.z + q.z * radius * sz};
    };
    const int rings = 6, segs = 10;
    std::vector<Vec3> pts((rings + 1) * (segs + 1));
    for (int r = 0; r <= rings; ++r) {
        float phi = float(r) / float(rings) * 3.14159265f;
        for (int s = 0; s <= segs; ++s) {
            float th = float(s) / float(segs) * 6.2831853f;
            pts[r * (segs + 1) + s] = deform({std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)});
        }
    }
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            Vec3 p00 = pts[r * (segs + 1) + s], p10 = pts[(r + 1) * (segs + 1) + s];
            Vec3 p11 = pts[(r + 1) * (segs + 1) + s + 1], p01 = pts[r * (segs + 1) + s + 1];
            Vec3 fn = norm3(cross3(p10 - p00, p01 - p00));
            if (dot3(fn, (p00 + p11) * 0.5f - center) < 0.0f) fn = fn * -1.0f;
            float u0 = float(s) / segs, u1 = float(s + 1) / segs, v0 = float(r) / rings, v1 = float(r + 1) / rings;
            float ao = 0.65f + 0.35f * std::clamp(fn.y * 0.5f + 0.5f, 0.0f, 1.0f);
            uint32_t a = mesh.add_vert(false, p00, fn, u0, v0, float(matSlot), 1.0f, 0.0f, ao);
            uint32_t b = mesh.add_vert(false, p10, fn, u0, v1, float(matSlot), 1.0f, 0.0f, ao);
            uint32_t c = mesh.add_vert(false, p11, fn, u1, v1, float(matSlot), 1.0f, 0.0f, ao);
            uint32_t d = mesh.add_vert(false, p01, fn, u1, v0, float(matSlot), 1.0f, 0.0f, ao);
            mesh.add_quad(false, a, b, c, d);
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

    // B. 3D Multi-Plane Radiating Foliage / Blossom Spray Clump (ORG_SPRAY_CLUMP)
    if (st.kind == ORG_SPRAY_CLUMP) {
        const float w = std::max(0.12f, R0);
        const float h = std::max(0.18f, L);
        const int cards = 3;
        for (int c = 0; c < cards; ++c) {
            float az = float(c) * 2.094395f + rng.range(-0.35f, 0.35f);
            float tilt = rng.range(0.18f, 0.55f);
            Vec3 fwd = norm3({std::cos(az) * std::cos(tilt), std::sin(tilt), std::sin(az) * std::cos(tilt)});
            Vec3 rt, up; make_up_basis(fwd, rt, up);
            Vec3 p0 = origin - fwd * (h * 0.25f);
            Vec3 p1 = origin + fwd * (h * 0.32f) + up * (h * 0.10f);
            Vec3 p2 = origin + fwd * (h * 0.88f) - up * (h * 0.06f);
            float fold = std::max(0.12f, st.vCrease) * w;
            auto emitRow = [&](Vec3 ctr, float rw, float vCoord, float ao) {
                Vec3 nL = norm3(up + rt * -0.35f), nC = up, nR = norm3(up + rt * 0.35f);
                uint32_t iL = mesh.add_vert(true, ctr - rt * rw + up * fold, nL, 0.02f, vCoord, float(st.matSlot), 3.0f, emiss, ao);
                uint32_t iC = mesh.add_vert(true, ctr,                       nC, 0.50f, vCoord, float(st.matSlot), 3.0f, emiss, ao * 0.86f);
                uint32_t iR = mesh.add_vert(true, ctr + rt * rw + up * fold, nR, 0.98f, vCoord, float(st.matSlot), 3.0f, emiss, ao);
                return std::array<uint32_t, 3>{iL, iC, iR};
            };
            auto r0 = emitRow(p0, w * 0.55f, 0.04f, 0.62f);
            auto r1 = emitRow(p1, w * 1.00f, 0.50f, 0.88f);
            auto r2 = emitRow(p2, w * 0.68f, 0.96f, 1.00f);
            mesh.add_quad(true, r0[0], r1[0], r1[1], r0[1]); mesh.add_quad(true, r0[1], r1[1], r1[2], r0[2]);
            mesh.add_quad(true, r1[0], r2[0], r2[1], r1[1]); mesh.add_quad(true, r1[1], r2[1], r2[2], r1[2]);
        }
        return;
    }

    // C. Integrate Continuous 3D Spine (shared by ORG_SOLID_LOFT & ORG_KEELED_CARD!)
    std::vector<Vec3>  pts(segs + 1), dirs(segs + 1);
    std::vector<float> rads(segs + 1);
    Vec3 curP = origin, curD = norm3(initDir);
    // Hanging tendrils, willow curtains, cones, lanterns & descending banyan prop-roots start strictly downward!
    bool isPendant = (st.gravitropism <= -0.92f);
    if (isPendant) {
        curD = norm3({curD.x * 0.14f + rng.range(-0.08f, 0.08f), -1.0f, curD.z * 0.14f + rng.range(-0.08f, 0.08f)});
        if (st.dropToGround > 0.5f) {
            float gY = planet ? eval_terrain_height(*planet, origin.x, origin.z) : 0.0f;
            float dropH = origin.y - (gY - 0.30f);
            if (dropH < 0.4f) return;
            L = std::min(L, dropH);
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

inline void build_morpho_organism(MeshData& mesh, const BotanyDNA& dna, Vec3 worldOrigin,
                                  float extraScale = 1.0f, const PlanetGenome* planet = nullptr,
                                  bool worldLod = false) {
    SeedRng rng(dna.seed ^ uint64_t(int(worldOrigin.x * 31.0f) * 73856093 ^ int(worldOrigin.z * 31.0f) * 19349663));
    float baseScale = dna.scale * extraScale;
    std::array<std::vector<OrganSpine>, MAX_MORPHO_STAGES> stageSpines;
    const size_t maxSpines = worldLod ? 14u : 36u;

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
}

// =============================================================================
// 4. Unified Ecosystem Populator (Places Boulders + ALL BotanyDNA Organisms!)
// =============================================================================
inline void populate_planet_ecosystem(const PlanetGenome& p, MeshData& mesh, uint64_t scatterSeed = 777ull) {
    build_terrain_mesh(mesh, p);
    build_liquid_mesh(mesh, p);
    SeedRng rng(p.seed ^ scatterSeed);

    // 1. Fractured bedrock & mineral ore boulders across slopes & lowlands
    int numBoulders = int(38.0f * p.boulderDensity);
    for (int i = 0; i < numBoulders; ++i) {
        float x = rng.range(-88.0f, 88.0f), z = rng.range(-88.0f, 88.0f);
        if (x * x + z * z < 16.0f) continue;
        float y = eval_terrain_height(p, x, z);
        if (p.hasLiquid && y < p.liquidLevel - 0.5f) continue;
        float rad = rng.range(0.85f, 3.1f);
        int slot = rng.chance(0.42f) ? 1 : 0;
        build_mineral_boulder(mesh, {x, y - rad * 0.25f, z}, rad, slot, rng.next_u64());
    }

    if (p.species.empty() || p.floraDensity <= 0.01f) return;

    // 2. Partition species by tier for balanced ecological layering (canopy -> mid -> ground -> crystal)
    std::vector<int> byTier[4];
    for (int i = 0; i < int(p.species.size()); ++i) {
        byTier[std::min(3, int(p.species[i].tier))].push_back(i);
    }

    auto scatterTier = [&](int tier, int targetCount, float minR, float maxR, float minSlopeY,
                           float scaleLo, float scaleHi, bool nearWaterOnly = false) {
        if (byTier[tier].empty() || targetCount <= 0) return;
        int placed = 0;
        for (int attempt = 0; attempt < targetCount * 14 && placed < targetCount; ++attempt) {
            float r = std::sqrt(rng.range(minR * minR, maxR * maxR));
            float a = rng.range(0.0f, 6.2831853f);
            float x = std::cos(a) * r, z = std::sin(a) * r;
            // Keep hero camera sightline corridor unobstructed (no branches poking the lens!)
            if (tier <= 1 && std::fabs(x) < 11.5f && z > 10.0f && z < 36.0f) continue;
            float y = eval_terrain_height(p, x, z);
            Vec3 n = eval_terrain_normal(p, x, z);
            if (n.y < minSlopeY) continue;
            if (p.hasLiquid && y < p.liquidLevel + (tier == 0 ? 0.25f : 0.12f)) continue;
            if (nearWaterOnly && p.hasLiquid && y > p.liquidLevel + 6.5f) continue;
            // Avoid drowning high alpine snow peaks with trees
            if (tier == 0 && p.physics.insolation < 0.45f && y > p.highlandStart + 9.0f) continue;
            int spIdx = byTier[tier][rng.range_int(0, int(byTier[tier].size()) - 1)];
            float sc = rng.range(scaleLo, scaleHi);
            build_morpho_organism(mesh, p.species[spIdx], {x, y - 0.08f, z}, sc, &p, true);
            ++placed;
        }
    };

    bool oasisWorld = (p.terrain.duneAmp > 2.0f && p.hasLiquid);
    scatterTier(0, int(28.0f * p.floraDensity), 11.0f, 84.0f, 0.72f, 0.78f, 1.24f, oasisWorld);
    scatterTier(1, int(26.0f * p.floraDensity),  9.0f, 78.0f, 0.68f, 0.75f, 1.18f, oasisWorld);
    scatterTier(2, int(48.0f * p.floraDensity),  6.0f, 68.0f, 0.66f, 0.72f, 1.22f, oasisWorld);
    scatterTier(3, int(20.0f * std::max(0.6f, p.floraDensity)), 8.0f, 76.0f, 0.52f, 0.80f, 1.45f, false);
}

} // namespace univ
