#pragma once
// =============================================================================
// universe_genomes.hpp — Compact First-Principles Genomes for Materials,
//                        Unified Morphogenetic Botany (BotanyDNA), and
//                        Physics-Driven Planetary Geology (PlanetPhysics + TerrainDNA)
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace univ {

// -----------------------------------------------------------------------------
// Deterministic 64-bit SplitMix64 PRNG (zero global state, infinite seed space)
// -----------------------------------------------------------------------------
struct SeedRng {
    uint64_t state;
    explicit SeedRng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ull) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return uint32_t(next_u64() >> 32); }
    float next_f() { return float(next_u64() >> 40) * (1.0f / 16777216.0f); } // [0, 1)
    float range(float lo, float hi) { return lo + (hi - lo) * next_f(); }
    int range_int(int lo, int hi) {
        if (hi <= lo) return lo;
        return lo + int(next_u64() % uint64_t(hi - lo + 1));
    }
    bool chance(float p) { return next_f() < p; }
    SeedRng fork(uint64_t salt) {
        return SeedRng(next_u64() ^ (salt * 0xD1B54A32D192ED03ull));
    }
};

struct Color3 {
    float r = 0.5f, g = 0.5f, b = 0.5f;
};

inline Color3 hsv_to_rgb(float h, float s, float v) {
    h = h - std::floor(h);
    float c = v * s;
    float x = c * (1.0f - std::fabs(std::fmod(h * 6.0f, 2.0f) - 1.0f));
    float m = v - c;
    float r = 0, g = 0, b = 0;
    int seg = int(h * 6.0f) % 6;
    if (seg == 0)      { r = c; g = x; b = 0; }
    else if (seg == 1) { r = x; g = c; b = 0; }
    else if (seg == 2) { r = 0; g = c; b = x; }
    else if (seg == 3) { r = 0; g = x; b = c; }
    else if (seg == 4) { r = x; g = 0; b = c; }
    else               { r = c; g = 0; b = x; }
    return {std::clamp(r + m, 0.0f, 1.0f), std::clamp(g + m, 0.0f, 1.0f), std::clamp(b + m, 0.0f, 1.0f)};
}

inline Color3 mix_col(Color3 a, Color3 b, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t};
}

inline Color3 scale_col(Color3 a, float s) {
    return {std::clamp(a.r * s, 0.0f, 1.0f), std::clamp(a.g * s, 0.0f, 1.0f), std::clamp(a.b * s, 0.0f, 1.0f)};
}

// -----------------------------------------------------------------------------
// Material Families (synthesized on GPU via unified parametric compute shader!)
// -----------------------------------------------------------------------------
enum MaterialFamily : uint32_t {
    MFAM_ROCK_CRYSTAL    = 0,
    MFAM_ROCK_FRACTURE   = 1,
    MFAM_ROCK_STRATIFIED = 2,
    MFAM_MINERAL_ORE     = 3,
    MFAM_SOIL_ORGANIC    = 4,
    MFAM_SOIL_CRACKED    = 5,
    MFAM_SOIL_RIPPLED    = 6,
    MFAM_ICE_FROST       = 7,
    MFAM_TREE_BARK       = 8,
    MFAM_WOOD_FIBER      = 9,
};

struct alignas(16) MaterialGenomeGPU {
    float colA[4];
    float colB[4];
    float colC[4];
    float pbr[4];
    float scales[4];
    float structure[4];
    float veins[4];
    float micro[4];
    uint32_t family;
    uint32_t seed;
    uint32_t flags;
    uint32_t pad;
};
static_assert(sizeof(MaterialGenomeGPU) == 144, "MaterialGenomeGPU layout check");

enum FoliageFamily : uint32_t {
    FFAM_BROADLEAF_SPRAY = 0,
    FFAM_CONIFER_NEEDLES = 1,
    FFAM_PALM_FERN_FROND = 2,
    FFAM_FLOWER_BLOSSOM  = 3,
    FFAM_MUSHROOM_CAP    = 4,
    FFAM_SUCCULENT_RIB   = 5,
};

struct alignas(16) FoliageGenomeGPU {
    float colBase[4];
    float colTip[4];
    float colVein[4];
    float shape[4];
    float layout[4];
    float surface[4];
    uint32_t family;
    uint32_t seed;
    uint32_t flags;
    uint32_t pad;
};
static_assert(sizeof(FoliageGenomeGPU) == 112, "FoliageGenomeGPU layout check");

// -----------------------------------------------------------------------------
// Unified First-Principles Morphogenetic Botany DNA (ONE Grammar for ALL Flora!)
// -----------------------------------------------------------------------------
enum OrganKind : uint8_t {
    ORG_SOLID_LOFT     = 0,
    ORG_KEELED_CARD    = 1,
    ORG_SPRAY_CLUMP    = 2,
    ORG_CRYSTAL_PRISM  = 3,
    ORG_SPACE_COLONIZE = 4, // Runions 2007 / Palubicki 2009 3D Space Colonization + da Vinci Pipe Model
};

struct MorphoStage {
    int8_t    parentStage   = -1;
    OrganKind kind          = ORG_SOLID_LOFT;
    uint8_t   matSlot       = 4;
    uint8_t   uvMode        = 0;

    uint8_t   count         = 1;
    uint8_t   whorls        = 1;
    uint8_t   recurseMax    = 0;
    uint8_t   sides         = 8;
    float     startT        = 0.0f;
    float     endT          = 1.0f;
    float     divAngle      = 2.39996f;
    float     pitchBase     = 0.45f;
    float     pitchEnd      = 0.45f;
    float     envPeakT      = 0.5f;
    float     envSharp      = 0.0f;
    float     spawnProb     = 1.0f;
    float     recurseDecay  = 0.66f;

    float     length        = 4.0f;
    float     baseRadius    = 0.18f;
    float     tipRadius     = 0.02f;
    float     flatness      = 1.0f;
    float     vCrease       = 0.0f;
    float     ribCount      = 0.0f;
    float     ribAmp        = 0.0f;
    float     bellFlare     = 0.0f;
    float     nodePinch     = 0.0f;
    float     nodeFreq      = 0.0f;
    float     bulgePos      = 0.0f;
    float     bulgeAmp      = 0.0f;

    float     gravitropism  = 0.65f;
    float     tipUpturn     = 0.0f;
    float     curlRate      = 0.0f;
    float     gnarl         = 0.25f;
    float     braidTwist    = 0.0f;
    float     baseFlare     = 0.0f;
    float     groundSpread  = 0.0f;
    float     dropToGround  = 0.0f;
    float     emissive      = 0.0f;
    uint8_t   segs          = 7;
};

constexpr int MAX_MORPHO_STAGES = 6;

struct BotanyDNA {
    uint64_t    seed       = 0;
    std::string label;
    uint8_t     tier       = 0;
    uint8_t     stageCount = 0;
    float       scale      = 1.0f;
    float       biolum     = 0.0f;
    float       windSway   = 0.35f;
    std::array<MorphoStage, MAX_MORPHO_STAGES> stages{};

    size_t byte_footprint() const {
        return sizeof(uint64_t) + 4 * sizeof(float) + 2 + size_t(stageCount) * sizeof(MorphoStage);
    }
};

// -----------------------------------------------------------------------------
// First-Principles Planetary Physics & Analytical Geological Process DNA
// -----------------------------------------------------------------------------
struct PlanetPhysics {
    float insolation  = 0.55f;
    float hydrosphere = 0.65f;
    float atmosphere  = 0.72f;
    float tectonics   = 0.55f;
    float wind        = 0.35f;
    float gravity     = 0.50f;
    float xenobiology = 0.00f;
    float magmaHeat   = 0.00f;
};

struct TerrainDNA {
    uint64_t seed         = 1;
    float upliftAmp       = 22.0f;
    float baseFreq        = 0.011f;
    float warpAmp         = 0.45f;
    float ridgeWeight     = 0.35f;
    float riverDepth      = 0.35f;
    float riverFreq       = 0.008f;
    float valleyPower     = 1.4f;
    float strataSteps     = 0.0f;
    float strataSharpness = 0.65f;
    float karstWeight     = 0.0f;
    float karstScale      = 0.022f;
    float duneAmp         = 0.0f;
    float duneFreq        = 0.032f;
    float duneAngle       = 0.45f;
    float craterWeight    = 0.05f;
    float calderaRadius   = 0.0f;

    // Runevision Phacelle Noise & Advanced Terrain Erosion Filter parameters
    float erosionStrength = 0.22f;  // Overall erosion amplitude relative to erosionScale (0 = disabled)
    float erosionScale    = 22.0f;  // Primary gully wavelength in world meters
    float erosionDetail   = 1.55f;  // pow_inv stacked-mask exponent controlling dendritic branching density
    float gullyWeight     = 0.50f;  // Gully vs peak-sharpening ratio (lower = sharper alpine peaks)
    float ridgeRounding   = 0.08f;  // Ridge crest edge rounding (0 = razor-sharp arêtes)
    float creaseRounding  = 0.03f;  // Valley/gully crease edge rounding (0 = sharp V-chutes)
    int   erosionOctaves  = 5;      // Phacelle erosion octaves (0..5)
};

constexpr int PLANET_SURFACE_MATS = 6;
constexpr int PLANET_FOLIAGE_MATS = 4;
constexpr int PLANET_TOTAL_MATS   = 10;

struct PlanetGenome {
    uint64_t      seed = 0;
    std::string   name;
    std::string   subtitle;
    PlanetPhysics physics{};
    TerrainDNA    terrain{};

    float sunDir[3]      = {0.55f, 0.65f, 0.52f};
    float sunColor[3]    = {1.0f, 0.96f, 0.88f};
    float sunIntensity   = 3.0f;
    float skyZenith[3]   = {0.14f, 0.36f, 0.72f};
    float skyHorizon[3]  = {0.58f, 0.76f, 0.92f};
    float fogColor[3]    = {0.55f, 0.72f, 0.86f};
    float fogDensity     = 0.0018f;
    float atmoDensity    = 1.0f;
    float starVisibility = 0.05f;
    bool  hasRings       = false;
    float ringTilt       = 0.35f;
    float ringColor[3]   = {0.82f, 0.74f, 0.62f};
    bool  hasCompanion   = false;
    float companionDir[3]= {-0.45f, 0.42f, -0.78f};
    float companionColor[3]={0.76f, 0.68f, 0.88f};
    float companionRadius= 0.11f;

    bool  hasLiquid      = false;
    float liquidLevel    = -2.0f;
    float liquidColor[3] = {0.06f, 0.24f, 0.38f};
    float liquidEmissive = 0.0f;
    float liquidRough    = 0.08f;

    float rockSlopeThresh= 0.78f;
    float highlandStart  = 8.0f;
    float highlandSpan   = 18.0f;

    std::array<MaterialGenomeGPU, PLANET_SURFACE_MATS> surfaceMats{};
    std::array<FoliageGenomeGPU,  PLANET_FOLIAGE_MATS> foliageMats{};
    std::array<std::string, PLANET_TOTAL_MATS> matLabels{};

    std::vector<BotanyDNA> species;
    float floraDensity   = 1.0f;
    float boulderDensity = 1.0f;
};

// =============================================================================
// Standalone Infinite Asset Material Generators (Rock, Soil, Bark, Foliage)
// =============================================================================

inline MaterialGenomeGPU generate_rock_mineral_genome(uint64_t seed, int forceFamily = -1,
                                                      std::string* outName = nullptr) {
    SeedRng rng(seed);
    MaterialGenomeGPU g{};
    uint32_t fam = (forceFamily >= 0 && forceFamily <= 3) ? uint32_t(forceFamily) : uint32_t(rng.range_int(0, 3));
    g.family = fam;
    g.seed = rng.next_u32() & 0xFFFFu;

    if (fam == MFAM_ROCK_CRYSTAL) {
        float baseHue = rng.chance(0.75f) ? rng.range(0.03f, 0.14f) : rng.next_f();
        float sat = rng.range(0.04f, 0.32f), val = rng.range(0.26f, 0.68f);
        Color3 cA = hsv_to_rgb(baseHue, sat, val);
        Color3 cB = hsv_to_rgb(baseHue + rng.range(-0.08f, 0.12f), sat * 0.6f, std::clamp(val + rng.range(0.06f, 0.18f), 0.15f, 0.85f));
        Color3 cC = hsv_to_rgb(baseHue + rng.range(0.1f, 0.5f), rng.range(0.05f, 0.25f), rng.range(0.08f, 0.22f));
        g.colA[0]=cA.r; g.colA[1]=cA.g; g.colA[2]=cA.b; g.colA[3]=0.0f;
        g.colB[0]=cB.r; g.colB[1]=cB.g; g.colB[2]=cB.b; g.colB[3]=0.0f;
        g.colC[0]=cC.r; g.colC[1]=cC.g; g.colC[2]=cC.b; g.colC[3]=rng.range(0.2f, 0.7f);
        g.pbr[0] = rng.range(0.58f, 0.82f); g.pbr[1] = rng.range(0.18f, 0.34f);
        g.pbr[2] = rng.range(0.0f, 0.06f);  g.pbr[3] = rng.range(0.05f, 0.25f);
        g.scales[0] = rng.range(14.0f, 30.0f); g.scales[1] = rng.range(40.0f, 72.0f);
        g.scales[2] = rng.range(88.0f, 136.0f); g.scales[3] = rng.range(0.85f, 1.35f);
        g.structure[0] = rng.range(0.0f, 3.0f); g.structure[1] = rng.range(0.02f, 0.08f);
        g.structure[2] = rng.range(0.15f, 0.40f); g.structure[3] = rng.range(0.0f, 0.12f);
        g.veins[0] = rng.range(3.0f, 8.0f); g.veins[1] = rng.range(6.0f, 14.0f);
        g.veins[2] = rng.range(0.05f, 0.25f); g.veins[3] = rng.range(0.45f, 0.90f);
        g.micro[0] = rng.range(0.6f, 1.0f); g.micro[1] = rng.range(0.0f, 0.25f);
        g.micro[2] = rng.range(2.2f, 3.2f); g.micro[3] = rng.range(0.75f, 1.15f);
        g.flags = 2u;
        if (outName) *outName = "Crystalline Rock";
    } else if (fam == MFAM_ROCK_FRACTURE) {
        float hue = rng.chance(0.7f) ? rng.range(0.55f, 0.72f) : rng.range(0.0f, 0.15f);
        float sat = rng.range(0.04f, 0.26f), val = rng.range(0.10f, 0.36f);
        Color3 cA = hsv_to_rgb(hue, sat, val);
        Color3 cB = hsv_to_rgb(hue + rng.range(-0.06f, 0.08f), sat * 1.1f, std::clamp(val + rng.range(0.08f, 0.18f), 0.12f, 0.58f));
        Color3 cC = hsv_to_rgb(rng.range(0.04f, 0.14f), rng.range(0.15f, 0.45f), rng.range(0.22f, 0.44f));
        bool obsidianLike = rng.chance(0.25f);
        g.colA[0]=cA.r; g.colA[1]=cA.g; g.colA[2]=cA.b; g.colA[3]=0.0f;
        g.colB[0]=cB.r; g.colB[1]=cB.g; g.colB[2]=cB.b; g.colB[3]=0.0f;
        g.colC[0]=cC.r; g.colC[1]=cC.g; g.colC[2]=cC.b; g.colC[3]=0.0f;
        g.pbr[0] = obsidianLike ? rng.range(0.24f, 0.42f) : rng.range(0.56f, 0.84f);
        g.pbr[1] = rng.range(0.16f, 0.32f); g.pbr[2] = obsidianLike ? 0.08f : 0.02f; g.pbr[3] = 0.04f;
        g.scales[0] = rng.range(10.0f, 22.0f); g.scales[1] = rng.range(28.0f, 52.0f);
        g.scales[2] = rng.range(72.0f, 118.0f); g.scales[3] = rng.range(0.75f, 1.45f);
        g.structure[0] = rng.range(0.0f, 2.0f); g.structure[1] = rng.range(0.02f, 0.06f);
        g.structure[2] = rng.range(0.45f, 0.92f); g.structure[3] = obsidianLike ? 0.04f : rng.range(0.15f, 0.65f);
        g.veins[0] = rng.range(4.0f, 10.0f); g.veins[1] = rng.range(8.0f, 16.0f);
        g.veins[2] = rng.range(0.0f, 0.25f); g.veins[3] = rng.range(0.55f, 0.95f);
        g.micro[0] = rng.range(0.65f, 1.0f); g.micro[1] = rng.range(0.15f, 0.55f);
        g.micro[2] = rng.range(2.6f, 3.8f); g.micro[3] = rng.range(0.85f, 1.25f);
        g.flags = obsidianLike ? 2u : 0u;
        if (outName) *outName = obsidianLike ? "Glassy Obsidian" : "Fractured Basalt";
    } else if (fam == MFAM_ROCK_STRATIFIED) {
        float hue = rng.chance(0.70f) ? rng.range(0.02f, 0.13f) : rng.next_f();
        float sat = rng.range(0.14f, 0.58f), val = rng.range(0.32f, 0.78f);
        Color3 cA = hsv_to_rgb(hue, sat, val);
        Color3 cB = hsv_to_rgb(hue + rng.range(-0.04f, 0.06f), std::clamp(sat * 1.25f, 0.05f, 0.80f), std::clamp(val * rng.range(0.58f, 0.82f), 0.12f, 0.72f));
        Color3 cC = hsv_to_rgb(hue + rng.range(0.05f, 0.25f), sat * 0.5f, std::clamp(val + 0.14f, 0.25f, 0.92f));
        g.colA[0]=cA.r; g.colA[1]=cA.g; g.colA[2]=cA.b; g.colA[3]=0.0f;
        g.colB[0]=cB.r; g.colB[1]=cB.g; g.colB[2]=cB.b; g.colB[3]=0.0f;
        g.colC[0]=cC.r; g.colC[1]=cC.g; g.colC[2]=cC.b; g.colC[3]=0.0f;
        g.pbr[0] = rng.range(0.62f, 0.88f); g.pbr[1] = rng.range(0.12f, 0.24f);
        g.pbr[2] = rng.range(0.0f, 0.04f);  g.pbr[3] = rng.range(0.0f, 0.12f);
        g.scales[0] = rng.range(10.0f, 24.0f); g.scales[1] = rng.range(32.0f, 64.0f);
        g.scales[2] = rng.range(80.0f, 128.0f); g.scales[3] = rng.range(1.6f, 3.8f);
        g.structure[0] = rng.range(5.0f, 16.0f); g.structure[1] = rng.range(0.03f, 0.14f);
        g.structure[2] = rng.range(0.15f, 0.45f); g.structure[3] = rng.range(0.0f, 0.15f);
        g.veins[0] = rng.range(3.0f, 7.0f); g.veins[1] = rng.range(8.0f, 18.0f);
        g.veins[2] = rng.range(0.05f, 0.35f); g.veins[3] = rng.range(0.25f, 0.65f);
        g.micro[0] = rng.range(0.65f, 1.0f); g.micro[1] = rng.range(0.05f, 0.35f);
        g.micro[2] = rng.range(2.0f, 3.2f); g.micro[3] = rng.range(0.75f, 1.15f);
        g.flags = 0u;
        if (outName) *outName = "Stratified Stone";
    } else {
        float hostHue = rng.next_f();
        Color3 hostA = hsv_to_rgb(hostHue, rng.range(0.06f, 0.24f), rng.range(0.12f, 0.34f));
        Color3 hostB = hsv_to_rgb(hostHue + 0.05f, rng.range(0.08f, 0.28f), rng.range(0.18f, 0.44f));
        float oreHue = rng.next_f();
        bool metallicOre = rng.chance(0.55f);
        bool glowCrystal = !metallicOre && rng.chance(0.35f);
        Color3 oreCol = metallicOre
            ? hsv_to_rgb(rng.chance(0.5f) ? rng.range(0.06f, 0.15f) : rng.range(0.45f, 0.68f), rng.range(0.35f, 0.82f), rng.range(0.58f, 0.92f))
            : hsv_to_rgb(oreHue, rng.range(0.55f, 0.92f), rng.range(0.45f, 0.92f));
        g.colA[0]=hostA.r; g.colA[1]=hostA.g; g.colA[2]=hostA.b; g.colA[3]=0.0f;
        g.colB[0]=hostB.r; g.colB[1]=hostB.g; g.colB[2]=hostB.b; g.colB[3]=0.0f;
        g.colC[0]=oreCol.r; g.colC[1]=oreCol.g; g.colC[2]=oreCol.b;
        g.colC[3] = glowCrystal ? rng.range(0.55f, 0.95f) : rng.range(0.25f, 0.65f);
        g.pbr[0] = rng.range(0.55f, 0.80f); g.pbr[1] = rng.range(0.22f, 0.45f);
        g.pbr[2] = rng.range(0.02f, 0.12f); g.pbr[3] = metallicOre ? rng.range(0.72f, 0.95f) : rng.range(0.05f, 0.25f);
        g.scales[0] = rng.range(12.0f, 24.0f); g.scales[1] = rng.range(36.0f, 64.0f);
        g.scales[2] = rng.range(80.0f, 128.0f); g.scales[3] = rng.range(0.8f, 1.5f);
        g.structure[0] = rng.range(0.0f, 4.0f); g.structure[1] = rng.range(0.04f, 0.12f);
        g.structure[2] = rng.range(0.25f, 0.65f); g.structure[3] = rng.range(0.0f, 0.15f);
        g.veins[0] = rng.range(4.0f, 12.0f); g.veins[1] = rng.range(6.0f, 16.0f);
        g.veins[2] = rng.range(0.32f, 0.68f); g.veins[3] = rng.range(0.65f, 1.0f);
        g.micro[0] = rng.range(0.75f, 1.0f); g.micro[1] = rng.range(0.0f, 0.2f);
        g.micro[2] = rng.range(2.6f, 3.6f); g.micro[3] = rng.range(0.90f, 1.30f);
        g.flags = (glowCrystal ? 1u : 0u) | 2u;
        if (outName) *outName = metallicOre ? "Metallic Ore" : (glowCrystal ? "Luminous Mineral" : "Gemstone Seam");
    }
    return g;
}

inline MaterialGenomeGPU generate_soil_dirt_genome(uint64_t seed, int forceFamily = -1,
                                                   std::string* outName = nullptr) {
    SeedRng rng(seed);
    MaterialGenomeGPU g{};
    uint32_t fam = (forceFamily >= 4 && forceFamily <= 7) ? uint32_t(forceFamily) : uint32_t(rng.range_int(4, 7));
    g.family = fam;
    g.seed = rng.next_u32() & 0xFFFFu;

    if (fam == MFAM_SOIL_ORGANIC) {
        bool exotic = rng.chance(0.28f);
        float dirtHue = exotic ? rng.range(0.68f, 0.92f) : rng.range(0.04f, 0.11f);
        float bioHue  = exotic ? rng.range(0.45f, 0.88f) : rng.range(0.18f, 0.36f);
        Color3 dirtA = hsv_to_rgb(dirtHue, rng.range(0.24f, 0.52f), rng.range(0.14f, 0.34f));
        Color3 dirtB = hsv_to_rgb(dirtHue + 0.02f, rng.range(0.20f, 0.45f), rng.range(0.22f, 0.44f));
        Color3 bioC  = hsv_to_rgb(bioHue, rng.range(0.42f, 0.78f), rng.range(0.24f, 0.52f));
        g.colA[0]=dirtA.r; g.colA[1]=dirtA.g; g.colA[2]=dirtA.b; g.colA[3]=0.0f;
        g.colB[0]=dirtB.r; g.colB[1]=dirtB.g; g.colB[2]=dirtB.b; g.colB[3]=0.0f;
        g.colC[0]=bioC.r;  g.colC[1]=bioC.g;  g.colC[2]=bioC.b;  g.colC[3]=exotic ? 0.35f : 0.0f;
        g.pbr[0] = rng.range(0.80f, 0.94f); g.pbr[1] = rng.range(0.08f, 0.16f); g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(6.0f, 14.0f); g.scales[1] = rng.range(28.0f, 56.0f);
        g.scales[2] = rng.range(88.0f, 128.0f); g.scales[3] = 1.0f;
        g.structure[0] = 0.0f; g.structure[1] = rng.range(0.02f, 0.06f);
        g.structure[2] = rng.range(0.08f, 0.25f); g.structure[3] = rng.range(0.15f, 0.45f);
        g.veins[0] = rng.range(6.0f, 14.0f); g.veins[1] = 6.0f; g.veins[2] = rng.range(0.25f, 0.78f); g.veins[3] = 0.2f;
        g.micro[0] = rng.range(0.65f, 1.0f); g.micro[1] = rng.range(0.30f, 0.85f);
        g.micro[2] = rng.range(2.0f, 3.0f);  g.micro[3] = rng.range(0.75f, 1.1f);
        g.flags = exotic && rng.chance(0.4f) ? 1u : 0u;
        if (outName) *outName = exotic ? "Alien Mycelium Soil" : "Humus & Moss Turf";
    } else if (fam == MFAM_SOIL_CRACKED) {
        bool saltPan = rng.chance(0.28f);
        float hue = saltPan ? rng.range(0.08f, 0.18f) : rng.range(0.02f, 0.13f);
        Color3 mudA = saltPan ? hsv_to_rgb(hue, rng.range(0.06f, 0.18f), rng.range(0.66f, 0.88f))
                              : hsv_to_rgb(hue, rng.range(0.28f, 0.62f), rng.range(0.30f, 0.58f));
        Color3 mudB = scale_col(mudA, rng.range(0.78f, 0.92f));
        Color3 crackC = scale_col(mudA, rng.range(0.28f, 0.48f));
        g.colA[0]=mudA.r; g.colA[1]=mudA.g; g.colA[2]=mudA.b; g.colA[3]=0.0f;
        g.colB[0]=mudB.r; g.colB[1]=mudB.g; g.colB[2]=mudB.b; g.colB[3]=0.0f;
        g.colC[0]=crackC.r; g.colC[1]=crackC.g; g.colC[2]=crackC.b; g.colC[3]=0.0f;
        g.pbr[0] = rng.range(0.76f, 0.94f); g.pbr[1] = rng.range(0.10f, 0.22f); g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(8.0f, 18.0f); g.scales[1] = rng.range(24.0f, 44.0f);
        g.scales[2] = rng.range(80.0f, 120.0f); g.scales[3] = 1.0f;
        g.structure[0] = 0.0f; g.structure[1] = rng.range(0.02f, 0.07f);
        g.structure[2] = rng.range(0.55f, 0.95f); g.structure[3] = rng.range(0.05f, 0.25f);
        g.veins[0] = 6.0f; g.veins[1] = 10.0f; g.veins[2] = 0.15f; g.veins[3] = 0.35f;
        g.micro[0] = rng.range(0.6f, 0.95f); g.micro[1] = rng.range(0.1f, 0.4f);
        g.micro[2] = rng.range(2.6f, 3.8f);  g.micro[3] = rng.range(0.85f, 1.25f);
        g.flags = saltPan ? 2u : 0u;
        if (outName) *outName = saltPan ? "Alkali Salt Crust" : "Cracked Clay Mudflat";
    } else if (fam == MFAM_SOIL_RIPPLED) {
        float hue = rng.chance(0.75f) ? rng.range(0.03f, 0.14f) : rng.next_f();
        bool volcanicAsh = rng.chance(0.28f);
        Color3 sA = volcanicAsh ? hsv_to_rgb(rng.range(0.0f, 0.12f), rng.range(0.04f, 0.16f), rng.range(0.16f, 0.34f))
                                : hsv_to_rgb(hue, rng.range(0.22f, 0.65f), rng.range(0.45f, 0.80f));
        Color3 sB = scale_col(sA, rng.range(0.72f, 0.88f));
        Color3 pebC = hsv_to_rgb(hue + rng.range(-0.08f, 0.08f), rng.range(0.08f, 0.28f), rng.range(0.16f, 0.42f));
        g.colA[0]=sA.r; g.colA[1]=sA.g; g.colA[2]=sA.b; g.colA[3]=0.0f;
        g.colB[0]=sB.r; g.colB[1]=sB.g; g.colB[2]=sB.b; g.colB[3]=0.0f;
        g.colC[0]=pebC.r; g.colC[1]=pebC.g; g.colC[2]=pebC.b; g.colC[3]=0.25f;
        g.pbr[0] = rng.range(0.74f, 0.92f); g.pbr[1] = rng.range(0.10f, 0.22f); g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(12.0f, 26.0f); g.scales[1] = rng.range(48.0f, 88.0f);
        g.scales[2] = rng.range(96.0f, 144.0f); g.scales[3] = rng.range(1.0f, 2.2f);
        g.structure[0] = rng.range(5.0f, 14.0f); g.structure[1] = rng.range(0.04f, 0.12f);
        g.structure[2] = 0.10f; g.structure[3] = rng.range(0.15f, 0.65f);
        g.veins[0] = 4.0f; g.veins[1] = 6.0f; g.veins[2] = 0.0f; g.veins[3] = 0.3f;
        g.micro[0] = rng.range(0.65f, 1.0f); g.micro[1] = rng.range(0.2f, 0.6f);
        g.micro[2] = rng.range(1.8f, 2.8f);  g.micro[3] = rng.range(0.75f, 1.15f);
        g.flags = volcanicAsh ? 0u : 2u;
        if (outName) *outName = volcanicAsh ? "Volcanic Ash Regolith" : "Rippled Silica Sand";
    } else {
        float hue = rng.chance(0.75f) ? rng.range(0.52f, 0.62f) : rng.range(0.42f, 0.80f);
        Color3 iA = hsv_to_rgb(hue, rng.range(0.10f, 0.34f), rng.range(0.74f, 0.94f));
        Color3 iB = hsv_to_rgb(hue + 0.03f, rng.range(0.32f, 0.62f), rng.range(0.44f, 0.72f));
        Color3 iC = hsv_to_rgb(hue - 0.02f, rng.range(0.04f, 0.14f), rng.range(0.88f, 0.98f));
        g.colA[0]=iA.r; g.colA[1]=iA.g; g.colA[2]=iA.b; g.colA[3]=0.0f;
        g.colB[0]=iB.r; g.colB[1]=iB.g; g.colB[2]=iB.b; g.colB[3]=0.0f;
        g.colC[0]=iC.r; g.colC[1]=iC.g; g.colC[2]=iC.b; g.colC[3]=0.55f;
        g.pbr[0] = rng.range(0.22f, 0.56f); g.pbr[1] = rng.range(0.22f, 0.40f); g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(8.0f, 20.0f); g.scales[1] = rng.range(30.0f, 60.0f);
        g.scales[2] = rng.range(88.0f, 132.0f); g.scales[3] = 1.0f;
        g.structure[0] = rng.range(2.0f, 6.0f); g.structure[1] = rng.range(0.03f, 0.09f);
        g.structure[2] = rng.range(0.35f, 0.78f); g.structure[3] = rng.range(0.05f, 0.20f);
        g.veins[0] = rng.range(4.0f, 9.0f); g.veins[1] = 12.0f; g.veins[2] = rng.range(0.25f, 0.65f); g.veins[3] = rng.range(0.55f, 0.90f);
        g.micro[0] = 0.8f; g.micro[1] = rng.range(0.25f, 0.75f);
        g.micro[2] = rng.range(2.0f, 3.2f); g.micro[3] = rng.range(0.75f, 1.15f);
        g.flags = 2u;
        if (outName) *outName = "Glacial Ice & Frost";
    }
    return g;
}

inline MaterialGenomeGPU generate_bark_or_wood_genome(uint64_t seed, bool isWood,
                                                      bool exoticPalette = false,
                                                      std::string* outName = nullptr) {
    SeedRng rng(seed);
    MaterialGenomeGPU g{};
    g.family = isWood ? MFAM_WOOD_FIBER : MFAM_TREE_BARK;
    g.seed = rng.next_u32() & 0xFFFFu;

    if (!isWood) {
        bool birch = !exoticPalette && rng.chance(0.22f);
        float hue = exoticPalette ? rng.range(0.45f, 0.92f) : (birch ? rng.range(0.06f, 0.12f) : rng.range(0.03f, 0.10f));
        Color3 outer = birch ? hsv_to_rgb(hue, rng.range(0.05f, 0.14f), rng.range(0.68f, 0.86f))
                             : hsv_to_rgb(hue, rng.range(0.20f, 0.52f), rng.range(0.18f, 0.42f));
        Color3 inner = scale_col(outer, birch ? 0.25f : 0.38f);
        Color3 moss  = exoticPalette ? hsv_to_rgb(rng.range(0.42f, 0.62f), 0.75f, 0.55f)
                                     : hsv_to_rgb(rng.range(0.22f, 0.34f), 0.52f, 0.34f);
        g.colA[0]=outer.r; g.colA[1]=outer.g; g.colA[2]=outer.b; g.colA[3]=0.0f;
        g.colB[0]=inner.r; g.colB[1]=inner.g; g.colB[2]=inner.b; g.colB[3]=0.0f;
        g.colC[0]=moss.r;  g.colC[1]=moss.g;  g.colC[2]=moss.b;  g.colC[3]=exoticPalette ? 0.45f : 0.0f;
        g.pbr[0] = rng.range(0.76f, 0.92f); g.pbr[1] = rng.range(0.10f, 0.20f); g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = birch ? rng.range(5.0f, 9.0f) : rng.range(10.0f, 18.0f);
        g.scales[1] = rng.range(20.0f, 36.0f); g.scales[2] = rng.range(64.0f, 96.0f);
        g.scales[3] = birch ? rng.range(2.2f, 3.8f) : rng.range(0.25f, 0.55f);
        g.structure[0] = birch ? rng.range(8.0f, 16.0f) : rng.range(2.0f, 6.0f);
        g.structure[1] = rng.range(0.04f, 0.12f); g.structure[2] = rng.range(0.40f, 0.85f); g.structure[3] = rng.range(0.1f, 0.35f);
        g.veins[0] = 6.0f; g.veins[1] = 8.0f; g.veins[2] = rng.range(0.15f, 0.55f); g.veins[3] = 0.3f;
        g.micro[0] = 0.85f; g.micro[1] = rng.range(0.10f, 0.55f); g.micro[2] = rng.range(2.8f, 3.8f); g.micro[3] = 1.0f;
        g.flags = (exoticPalette && rng.chance(0.45f)) ? 1u : 0u;
        if (outName) *outName = exoticPalette ? "Alien Bark" : (birch ? "Papery Birch Bark" : "Furrowed Tree Bark");
    } else {
        float hue = exoticPalette ? rng.range(0.50f, 0.92f) : rng.range(0.05f, 0.11f);
        Color3 wA = hsv_to_rgb(hue, rng.range(0.32f, 0.58f), rng.range(0.44f, 0.72f));
        Color3 wB = scale_col(wA, rng.range(0.62f, 0.80f));
        Color3 pore = scale_col(wA, 0.38f);
        g.colA[0]=wA.r; g.colA[1]=wA.g; g.colA[2]=wA.b; g.colA[3]=0.0f;
        g.colB[0]=wB.r; g.colB[1]=wB.g; g.colB[2]=wB.b; g.colB[3]=0.0f;
        g.colC[0]=pore.r; g.colC[1]=pore.g; g.colC[2]=pore.b; g.colC[3]=0.0f;
        g.pbr[0] = rng.range(0.48f, 0.70f); g.pbr[1] = rng.range(0.14f, 0.24f); g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(48.0f, 80.0f); g.scales[1] = rng.range(96.0f, 144.0f);
        g.scales[2] = 16.0f; g.scales[3] = 0.12f;
        g.structure[0] = rng.range(6.0f, 14.0f); g.structure[1] = 0.04f; g.structure[2] = 0.15f; g.structure[3] = rng.range(0.25f, 0.55f);
        g.veins[0] = 8.0f; g.veins[1] = 6.0f; g.veins[2] = 0.2f; g.veins[3] = 0.2f;
        g.micro[0] = 0.8f; g.micro[1] = 0.0f; g.micro[2] = 1.9f; g.micro[3] = 0.85f;
        g.flags = 0u;
        if (outName) *outName = "Wood Grain Fiber";
    }
    return g;
}

inline FoliageGenomeGPU generate_foliage_genome(uint64_t seed, int forceFamily = -1,
                                                bool exoticPalette = false,
                                                std::string* outName = nullptr) {
    SeedRng rng(seed);
    FoliageGenomeGPU g{};
    uint32_t fam = (forceFamily >= 0 && forceFamily <= 5) ? uint32_t(forceFamily) : uint32_t(rng.range_int(0, 5));
    g.family = fam;
    g.seed = rng.next_u32() & 0xFFFFu;

    if (fam == FFAM_BROADLEAF_SPRAY || fam == FFAM_CONIFER_NEEDLES || fam == FFAM_PALM_FERN_FROND) {
        float hue;
        if (exoticPalette) {
            hue = rng.chance(0.5f) ? rng.range(0.46f, 0.62f) : rng.range(0.75f, 0.96f);
        } else {
            float roll = rng.next_f();
            if (roll < 0.70f)      hue = rng.range(0.21f, 0.38f);
            else if (roll < 0.88f) hue = rng.range(0.04f, 0.15f);
            else                   hue = rng.range(0.42f, 0.52f);
        }
        Color3 cBase = hsv_to_rgb(hue, rng.range(0.45f, 0.82f), rng.range(0.22f, 0.44f));
        Color3 cTip  = hsv_to_rgb(hue + rng.range(-0.06f, 0.08f), rng.range(0.50f, 0.86f), rng.range(0.36f, 0.66f));
        Color3 cVein = hsv_to_rgb(hue - rng.range(0.02f, 0.07f), rng.range(0.35f, 0.72f), rng.range(0.48f, 0.82f));
        g.colBase[0]=cBase.r; g.colBase[1]=cBase.g; g.colBase[2]=cBase.b; g.colBase[3]=1.0f;
        g.colTip[0] =cTip.r;  g.colTip[1] =cTip.g;  g.colTip[2] =cTip.b;  g.colTip[3] =rng.range(0.55f, 0.88f);
        g.colVein[0]=cVein.r; g.colVein[1]=cVein.g; g.colVein[2]=cVein.b; g.colVein[3]=exoticPalette ? rng.range(0.35f, 0.85f) : 0.0f;
        g.shape[0] = (fam == FFAM_CONIFER_NEEDLES) ? rng.range(0.08f, 0.16f) : rng.range(0.28f, 0.62f);
        g.shape[1] = rng.range(0.0f, 0.045f); g.shape[2] = rng.range(18.0f, 44.0f);
        g.shape[3] = (fam == FFAM_BROADLEAF_SPRAY && rng.chance(0.35f)) ? float(rng.range_int(3, 5)) : 1.0f;
        g.layout[0] = (fam == FFAM_CONIFER_NEEDLES) ? float(rng.range_int(14, 22))
                    : (fam == FFAM_PALM_FERN_FROND ? float(rng.range_int(10, 16)) : float(rng.range_int(0, 3)));
        g.layout[1] = rng.range(0.65f, 1.25f); g.layout[2] = rng.range(-0.18f, 0.25f); g.layout[3] = rng.range(0.18f, 0.34f);
        g.surface[0] = rng.range(0.34f, 0.62f); g.surface[1] = rng.range(0.45f, 0.90f);
        g.surface[2] = rng.range(0.0f, 0.35f);  g.surface[3] = rng.range(1.4f, 2.4f);
        g.flags = (exoticPalette && rng.chance(0.5f)) ? 1u : 0u;
        if (outName) *outName = (fam == FFAM_CONIFER_NEEDLES) ? "Needle Cluster"
                              : (fam == FFAM_PALM_FERN_FROND ? "Pinnate Frond" : "Broadleaf Spray");
    } else if (fam == FFAM_FLOWER_BLOSSOM) {
        float hue = rng.next_f();
        Color3 cPetal = hsv_to_rgb(hue, rng.range(0.55f, 0.96f), rng.range(0.62f, 0.98f));
        Color3 cTip   = hsv_to_rgb(hue + rng.range(-0.12f, 0.14f), rng.range(0.35f, 0.92f), rng.range(0.75f, 1.0f));
        Color3 cCore  = hsv_to_rgb(rng.chance(0.65f) ? rng.range(0.10f, 0.16f) : hue + 0.5f, rng.range(0.65f, 0.98f), rng.range(0.65f, 0.98f));
        g.colBase[0]=cPetal.r; g.colBase[1]=cPetal.g; g.colBase[2]=cPetal.b; g.colBase[3]=1.0f;
        g.colTip[0] =cTip.r;   g.colTip[1] =cTip.g;   g.colTip[2] =cTip.b;   g.colTip[3] =rng.range(0.62f, 0.92f);
        g.colVein[0]=cCore.r;  g.colVein[1]=cCore.g;  g.colVein[2]=cCore.b;  g.colVein[3]=exoticPalette ? rng.range(0.55f, 1.0f) : 0.10f;
        static const int kPetalCounts[6] = {4, 5, 6, 7, 8, 11};
        g.shape[0] = rng.range(0.28f, 0.78f); g.shape[1] = rng.range(0.0f, 0.25f);
        g.shape[2] = rng.range(0.35f, 1.35f); g.shape[3] = rng.chance(0.35f) ? 2.0f : 1.0f;
        g.layout[0] = float(kPetalCounts[rng.range_int(0, 5)]);
        g.layout[1] = rng.range(0.0f, 6.283f); g.layout[2] = rng.range(0.05f, 0.28f); g.layout[3] = rng.range(0.10f, 0.24f);
        g.surface[0] = rng.range(0.28f, 0.55f); g.surface[1] = rng.range(0.30f, 0.75f);
        g.surface[2] = rng.range(0.0f, 0.45f);  g.surface[3] = rng.range(1.2f, 2.0f);
        g.flags = exoticPalette ? 1u : 0u;
        if (outName) *outName = "Flower Blossom";
    } else if (fam == FFAM_MUSHROOM_CAP) {
        float hue = exoticPalette ? rng.range(0.48f, 0.92f) : rng.range(0.0f, 0.14f);
        Color3 cBase = hsv_to_rgb(hue, rng.range(0.50f, 0.90f), rng.range(0.32f, 0.78f));
        Color3 cRim  = hsv_to_rgb(hue + rng.range(-0.08f, 0.10f), rng.range(0.45f, 0.85f), rng.range(0.52f, 0.92f));
        Color3 cSpot = exoticPalette ? hsv_to_rgb(hue + 0.35f, 0.85f, 0.98f) : Color3{0.92f, 0.88f, 0.78f};
        g.colBase[0]=cBase.r; g.colBase[1]=cBase.g; g.colBase[2]=cBase.b; g.colBase[3]=1.0f;
        g.colTip[0] =cRim.r;  g.colTip[1] =cRim.g;  g.colTip[2] =cRim.b;  g.colTip[3] =rng.range(0.45f, 0.85f);
        g.colVein[0]=cSpot.r; g.colVein[1]=cSpot.g; g.colVein[2]=cSpot.b; g.colVein[3]=exoticPalette ? rng.range(0.65f, 1.0f) : 0.0f;
        g.shape[0] = rng.range(0.4f, 0.9f); g.shape[1] = rng.range(0.04f, 0.12f); g.shape[2] = rng.range(16.0f, 36.0f); g.shape[3] = 1.0f;
        g.layout[0] = rng.range(6.0f, 14.0f); g.layout[1] = 0.0f; g.layout[2] = 0.15f; g.layout[3] = 0.18f;
        g.surface[0] = rng.range(0.28f, 0.62f); g.surface[1] = rng.range(0.4f, 0.85f);
        g.surface[2] = rng.range(0.35f, 0.85f); g.surface[3] = rng.range(1.6f, 2.6f);
        g.flags = exoticPalette ? 1u : 0u;
        if (outName) *outName = exoticPalette ? "Biolum Fungal Cap" : "Spotted Fungal Cap";
    } else {
        float hue = exoticPalette ? rng.range(0.48f, 0.82f) : rng.range(0.24f, 0.42f);
        Color3 cBase = hsv_to_rgb(hue, rng.range(0.38f, 0.72f), rng.range(0.24f, 0.50f));
        Color3 cTip  = hsv_to_rgb(hue + 0.05f, rng.range(0.30f, 0.65f), rng.range(0.42f, 0.70f));
        Color3 cSpin = exoticPalette ? hsv_to_rgb(hue + 0.15f, 0.75f, 0.95f) : Color3{0.84f, 0.78f, 0.58f};
        g.colBase[0]=cBase.r; g.colBase[1]=cBase.g; g.colBase[2]=cBase.b; g.colBase[3]=1.0f;
        g.colTip[0] =cTip.r;  g.colTip[1] =cTip.g;  g.colTip[2] =cTip.b;  g.colTip[3] =0.30f;
        g.colVein[0]=cSpin.r; g.colVein[1]=cSpin.g; g.colVein[2]=cSpin.b; g.colVein[3]=exoticPalette ? 0.55f : 0.0f;
        g.shape[0] = rng.range(8.0f, 16.0f); g.shape[1] = 0.5f; g.shape[2] = 12.0f; g.shape[3] = 1.0f;
        g.layout[0] = rng.range(8.0f, 14.0f); g.layout[1] = 0.0f; g.layout[2] = 0.1f; g.layout[3] = 0.1f;
        g.surface[0] = rng.range(0.42f, 0.68f); g.surface[1] = 0.6f; g.surface[2] = 0.55f; g.surface[3] = 2.4f;
        g.flags = exoticPalette ? 3u : 0u;
        if (outName) *outName = exoticPalette ? "Crystal Flora" : "Ribbed Succulent";
    }
    return g;
}

} // namespace univ

#include "universe_evolution.hpp"
