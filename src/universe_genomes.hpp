#pragma once
// =============================================================================
// universe_genomes.hpp — Infinite Parametric Genomes for Rocks, Minerals, Soils,
//                        Trees, Flowers, Plants, and Complete Planets & Moons
//
// Any uint64_t seed deterministically generates:
//   - MaterialGenomeGPU (rocks, crystals, metallic ores, soils, muds, sands,
//     regoliths, frost, tree bark, interior wood)
//   - FoliageGenomeGPU  (broadleaves, needles, palm/fern fronds, multi-petal
//     flowers, mushroom/alien caps)
//   - TreeGenome, FlowerGenome, PlantGenome (3D botanical architecture)
//   - PlanetGenome      (atmosphere, starlight, liquid sea, terrain, paired
//     material palette, and full multi-species ecosystem)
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
    MFAM_ROCK_CRYSTAL    = 0, // Igneous crystalline (granite, gabbro, pegmatite, quartz-mica)
    MFAM_ROCK_FRACTURE   = 1, // Volcanic / tectonic angular fractured rock, vesicles, obsidian
    MFAM_ROCK_STRATIFIED = 2, // Sedimentary / metamorphic banded (sandstone, marble, slate, gneiss)
    MFAM_MINERAL_ORE     = 3, // Rich metallic/gem mineral matrix & crystal seams (pyrite, copper, amethyst, malachite)
    MFAM_SOIL_ORGANIC    = 4, // Loam, humus, mossy turf, fungal mycelium, root-rich dirt
    MFAM_SOIL_CRACKED    = 5, // Desiccated mudflats, clay polygons, salt crusts, alkali flats
    MFAM_SOIL_RIPPLED    = 6, // Wind-blown sand dunes, volcanic tephra, regolith pebbles, snowpack
    MFAM_ICE_FROST       = 7, // Glacial blue ice, fractured permafrost, methane frost
    MFAM_TREE_BARK       = 8, // Furrowed, peeling, ringed, plated, or smooth alien bark
    MFAM_WOOD_FIBER      = 9, // Anisotropic elongated wood fibers, vessels, heartwood grain
};

// 160-byte GPU UBO describing ANY procedural surface material!
struct alignas(16) MaterialGenomeGPU {
    float colA[4];        // Primary mineral/soil/bark RGB, .w = family (as float/uint)
    float colB[4];        // Secondary crystal/band/clump RGB, .w = seed
    float colC[4];        // Accent / ore vein / crevice / moss / frost RGB, .w = emissiveOrSparkle
    float pbr[4];         // [roughBase, roughVar, metallicBase, metallicVein]
    float scales[4];      // [coarseFreq, medFreq, fineFreq, anisoY]
    float structure[4];   // [strataFreq, strataWarp, crackDepth, vesicleOrPore]
    float veins[4];       // [veinFreq, veinSharpness, veinCoverage, facetCleavage]
    float micro[4];       // [grainContrast, mossOrDust, normalStrength, heightContrast]
    uint32_t family;      // MaterialFamily
    uint32_t seed;
    uint32_t flags;       // bit 0: emissive veins/pores, bit 1: sparkly crystal micro-glint
    uint32_t pad;
};
static_assert(sizeof(MaterialGenomeGPU) == 144, "MaterialGenomeGPU layout check");

// -----------------------------------------------------------------------------
// Foliage / Blossom / Cap Families (synthesized on GPU with crisp alpha + translucency!)
// -----------------------------------------------------------------------------
enum FoliageFamily : uint32_t {
    FFAM_BROADLEAF_SPRAY = 0, // 5-7 veined blades on a woody twig (ovate/cordate/lanceolate/lobed)
    FFAM_CONIFER_NEEDLES = 1, // Dense radiating pine/fir/alien needle clusters along a branchlet
    FFAM_PALM_FERN_FROND = 2, // Pinnate feather frond (palm or arching forest fern)
    FFAM_FLOWER_BLOSSOM  = 3, // Parametric 3..12-petal radial flower (cup, star, daisy, orchid, bell)
    FFAM_MUSHROOM_CAP    = 4, // Radial spotted / gilled / bioluminescent fungal or alien canopy
    FFAM_SUCCULENT_RIB   = 5, // Ribbed cactus / agave / crystal-flora skin & spines
};

// 144-byte GPU UBO describing ANY procedural leaf, needle, frond, flower, or cap atlas!
struct alignas(16) FoliageGenomeGPU {
    float colBase[4];     // Primary pigment (chlorophyll / petal base / cap base), .w = alphaTightness
    float colTip[4];      // Secondary gradient (tip / autumn / petal outer / biolum rim), .w = translucency
    float colVein[4];     // Vein / stamen / spot / stem accent RGB, .w = emissiveStrength
    float shape[4];       // [bladeAspect, serrateAmp, serrateFreq, lobeCount]
    float layout[4];      // [count (petals/leaves/fronds), spreadAngle, curvature, centerRadius]
    float surface[4];     // [roughBase, veinStrength, spotDensity, normalStrength]
    uint32_t family;      // FoliageFamily
    uint32_t seed;
    uint32_t flags;       // bit 0: bioluminescent veins/spots/center, bit 1: metallic/crystalline sheen
    uint32_t pad;
};
static_assert(sizeof(FoliageGenomeGPU) == 112, "FoliageGenomeGPU layout check");

// -----------------------------------------------------------------------------
// 3D Morphogenetic Botanical DNA (Continuous Developmental Grammars!)
// Instead of fixed templates, every species' architecture is procedurally
// evolved from continuous developmental traits conditioned on planetary climate.
// -----------------------------------------------------------------------------
enum TreeOrganKind : uint32_t {
    ORGAN_TWIG_SPRAY    = 0, // 3D V-folded multi-leaf twig sprays along fine sub-branches
    ORGAN_NEEDLE_BOUGH  = 1, // Shingled drooping/upturned conifer & larch feather-boughs
    ORGAN_ARCHING_FROND = 2, // Multi-segment V-keeled pinnate/feather fronds (palms, cycads, dragon-trees)
    ORGAN_PLEATED_CAP   = 3, // Sculpted ruffled/tiered domed or cupped bio-canopies + tendrils
    ORGAN_PINNATE_3D    = 4, // True 3D sculpted compound rachis + individual 3D angled V-folded leaflets!
    ORGAN_CORAL_ANTLER  = 5, // Dichotomous ribbed 3D antler/coral branches + terminal glowing buds/cups!
};

enum BranchStrategy : uint32_t {
    BRANCH_MONOPODIAL      = 0, // Continuous central leader + spiral/whorled lateral boughs
    BRANCH_SYMPODIAL_FORK  = 1, // Dichotomous/trichotomous Y-candelabra bifurcation (oaks, dragon-trees, coral!)
    BRANCH_TIERED_PAGODA   = 2, // Spaced horizontal radiating shelf-plateaus with bare trunk intervals
    BRANCH_WEEPING_CURTAIN = 3, // High arched crown limbs draping cascading leafy/beaded veil curtains!
};

struct TreeGenome {
    uint64_t seed = 0;
    TreeOrganKind organKind = ORGAN_TWIG_SPRAY;
    BranchStrategy branchStrategy = BRANCH_MONOPODIAL;
    std::string label;

    // Trunk, multi-stem, braiding, prop-roots & root buttress morphogenesis
    int   stemCount = 1;            // 1 = single bole, 2..4 = multi-stem coppice/mallee/braided
    float stemSpread = 0.16f;       // Outward divergence angle of multi-stems (rad)
    float braidTwist = 0.0f;        // > 0: multi-stems helically braid around each other before splaying!
    int   rootButtresses = 4;       // 3..7 sculpted 3D root buttresses gripping terrain
    float rootFlare = 1.55f;        // Base flare multiplier
    float rootSpread = 1.25f;       // Root reach (m)
    float surfaceRootCrawl = 0.0f;  // > 0: long sinuous terrain-hugging surface roots crawling outward!
    float propRootDensity = 0.0f;   // > 0: banyan/mangrove aerial stilt roots dropping from branches to ground!
    float height = 10.5f;           // Total height (m)
    float trunkRadius = 0.42f;      // Base trunk radius (m)
    float trunkTaper = 0.22f;       // Top/base radius ratio
    float bulgePos = 0.35f;         // Position of optional succulent/bottle trunk swell
    float bulgeAmp = 0.0f;          // 0 = normal taper, 0.3..0.65 = bottle/baobab swell
    float trunkCurve = 0.14f;       // Macro wind/phototropic sweep
    float trunkGnarl = 0.16f;       // Mid-frequency organic crook/gnarl
    float trunkTwist = 0.6f;        // Helical bark/limb twist
    int   fluteRibs = 0;            // 0 = cylindrical, 6..12 = fluted strangler/ribbed bole
    float fluteAmp = 0.0f;

    // Environmental wind-flagging (krummholz / coastal / alpine wind-sculpted lean!)
    float windFlagAngle = 0.0f;     // Prevailing wind azimuth (rad)
    float windFlagStrength = 0.0f;  // 0 = calm, 0.3..0.85 = dramatic wind-sculpted flagging!

    // Recursive L-system / Weber-Penn branching grammar (Levels 0 -> 1 -> 2 -> 3)
    int   maxDepth = 3;             // 1 = crown rosette/stalk, 2 = candelabra, 3 = full twigs
    float apicalDominance = 0.55f;  // 0 = early fork/umbrella, 1 = continuous central leader
    float crownStartFrac = 0.34f;   // Height fraction where first limbs emerge
    float crownPeakT = 0.48f;       // Envelope peak: 0.1 = cone, 0.5 = oval, 0.95 = umbrella
    float crownSharpness = 1.0f;    // Envelope curvature exponent
    float crownRadius = 4.4f;       // Max horizontal reach (m)
    int   branchWhorls = 6;         // Number of branching nodes along trunk
    int   branchesPerNode = 3;      // Limbs per node/whorl
    bool  useSpiralPhyllo = true;   // Golden-angle spiral vs whorled tiers
    float forkProb = 0.35f;         // Probability of dichotomous trunk/limb bifurcation
    float splitAngle[3]   = {0.82f, 0.68f, 0.58f};   // Divergence angle per depth (rad)
    float gravitropism[3] = {0.10f, 0.05f, -0.08f};  // +upward reach, -weeping droop
    float tipUpturn = 0.25f;        // S-curve upturned tips on drooping boughs
    float lengthDecay[3]  = {0.62f, 0.58f, 0.52f};
    float radiusDecay     = 0.58f;  // Pipe-model radius ratio
    float gnarlLevel[3]   = {0.18f, 0.26f, 0.32f};

    // Terminal organ, weeping veil curtains & combinable secondary botanical organs!
    float organScale = 1.45f;       // Size of leaf sprigs / needle fans / fronds / caps (m)
    float organAspect = 0.72f;      // Width/length aspect
    float organFold = 0.24f;        // V-fold 3D crease depth
    float organDroop = 0.20f;       // Longitudinal arch/droop
    int   organPerTwig = 4;         // Number of 3D sprigs per terminal twig
    float organAlongLimb = 0.45f;   // Foliage coverage along mid-branches (0 = tips only, 1 = full)
    float capDome = 0.42f;          // For ORGAN_PLEATED_CAP: dome height (negative = goblet!)
    float capRuffleFreq = 7.0f;     // Pleats/lobes around cap margin
    float capRuffleAmp = 0.12f;
    float epiphyteDensity = 0.0f;   // Hanging moss / vine / bioluminescent tendril curtains
    float curtainDensity = 0.0f;    // Dense cascading weeping foliage/vine curtains!
    float curtainLength = 2.4f;     // Length of weeping curtains (m)

    // Combinable Secondary Organs (ANY species can simultaneously blossom, fruit, or host brackets!)
    float canopyBlossomDensity = 0.0f; // 3D miniature multi-petal blossoms blooming in canopy!
    float podDensity = 0.0f;           // 3D hanging seed pods / fruit / glowing lanterns / cones!
    int   podStyle = 0;                // 0 = hanging fluted tear-drop fruit/pod, 1 = glowing ribbed lantern, 2 = conifer cone
    float trunkBracketDensity = 0.0f;  // 3D tiered shelf/bracket fungi clinging to trunk & lower limbs!

    int   barkMatSlot = 4;
    int   leafMatSlot = 6;
    int   blossomMatSlot = 8;
    int   podMatSlot = 8;
    int   bracketMatSlot = 5;
    float biolumStrength = 0.0f;
};

enum InflorescenceStyle : uint32_t {
    INFL_SOLITARY   = 0, // Single or twin sculpted cupped/reflexed blooms on arching stems
    INFL_UMBEL      = 1, // Forked pedicel dome/corymb of multi-petal blossoms
    INFL_RACEME     = 2, // Tall spiraled lupine/foxglove flower spire with graded blooms
    INFL_PENDULOUS  = 3, // Arching garland with nodding bell/lantern blossoms
};

enum CorollaShape : uint32_t {
    COROLLA_PETAL_WHORL = 0, // Individual 3D cupped/reflexed/ruffled petals + calyx + stamen dome
    COROLLA_TRUMPET_BELL = 1,// Sculpted 3D flared tubular trumpet/bell with pleated rim + anthers!
    COROLLA_GLOBE_SPIKE = 2, // 3D spherical allium/protea starburst head of radiating florets + bracts!
};

struct FlowerGenome {
    uint64_t seed = 0;
    InflorescenceStyle style = INFL_SOLITARY;
    CorollaShape corolla = COROLLA_PETAL_WHORL;
    std::string label;
    float stemHeight = 0.55f;       // Natural wildflower stem height (m)
    float stemArch = 0.24f;         // Graceful stem curve
    float blossomRadius = 0.11f;    // Individual sculpted blossom radius (m)
    int   petalCount = 5;           // 3..10 individual 3D petals per whorl
    int   petalWhorls = 2;          // 1..2 staggered whorls
    float petalWidth = 0.58f;       // Relative petal width (0.22 = daisy, 0.85 = rose/poppy)
    float petalCupAngle = 0.42f;    // -0.25 = reflexed lily, 0.2 = flat, 0.85 = deep tulip/bell
    float petalCurl = 0.28f;        // Tip outward reflex / curl
    float petalRuffle = 0.08f;      // Organic margin wave
    int   blossomCount = 3;         // Blooms per stalk (1..9)
    int   stemsPerClump = 3;        // 2..5 stems per wildflower clump
    int   blossomMatSlot = 8;
    int   leafMatSlot = 6;
    float biolumStrength = 0.0f;
};

enum FloraHabit : uint32_t {
    HABIT_WOOD_SHRUB      = 0, // 2-level forked woody underbrush shrub + optional blossoms/berries!
    HABIT_KEELED_ROSETTE  = 1, // 3D V-folded multi-segment arching fern / sedge / agave / bromeliad
    HABIT_XEROPHYTE       = 2, // Continuous ribbed/twisted/branched desert succulent OR prickly cladode pads!
    HABIT_CORAL_FUNGAL    = 3, // Ruffled/pleated multi-tiered fungi, shelf brackets, goblet/coral flora
    HABIT_CRYSTAL_GEODE   = 4, // Fractured host ore boulder + asymmetric faceted mineral crystal cluster
    HABIT_LOTUS_SUCCULENT = 5, // True 3D sculpted thick fleshy golden-angle lotus succulent + optional bloom spire!
    HABIT_COMPOUND_FERN   = 6, // True 3D compound pinnate fern with arched rachises, 3D leaflets & fiddleheads!
};

struct PlantGenome {
    uint64_t seed = 0;
    FloraHabit habit = HABIT_KEELED_ROSETTE;
    std::string label;
    float scale = 1.0f;             // Overall scale (m)
    int   elementCount = 10;        // Blades / limbs / stems / caps / prisms
    int   tiers = 2;                // Concentric whorls / branching generations
    float spreadAngle = 0.58f;      // Outward splay
    float heightRatio = 1.0f;
    float widthRatio = 0.28f;       // Blade/limb fatness
    float vFold = 0.26f;            // 3D keel V-fold depth for blades/fronds
    float archCurve = 0.45f;        // Longitudinal droop/arch
    float twistRate = 0.15f;        // Helical twist (spiraled cactus ribs, twisted agave, gnarled shrubs)
    int   ribCount = 8;             // Ribs on succulent or prism sides (4..8) on crystal
    float ribDepth = 0.14f;
    float segmentPinch = 0.0f;      // > 0 creates segmented prickly-pear/cholla/bamboo-like nodes!
    float capCup = 0.45f;           // Positive = domed cap, negative = trumpet/goblet pitcher!
    float ruffleFreq = 6.0f;
    float cladodeMode = 0.0f;       // > 0.5: flat articulated prickly-pear succulent cladode paddles!
    float accentDensity = 0.0f;     // > 0: 3D shrub blossoms, berries, rosette flower spire, or glowing spores!
    int   barkMatSlot = 4;          // Woody stem slot for shrubs
    int   matSlot = 7;              // Primary foliage/body slot
    int   accentMatSlot = 8;        // Secondary blossom / berry / glowing spore slot
    float biolumStrength = 0.0f;
};

// Evolutionary climate niche guiding continuous species morphogenesis on any planet!
struct EcoNiche {
    float temperature = 0.5f;   // 0 = arctic cryo, 0.5 = temperate, 1 = scorching desert/volcanic
    float moisture    = 0.6f;   // 0 = hyper-arid, 1 = lush rainforest/swamp
    float wind        = 0.3f;   // 0 = calm, 1 = windswept krummholz/twisted forms
    float exotic      = 0.0f;   // 0 = Earth-like botany, 1 = alien xeno-biology
};

// -----------------------------------------------------------------------------
// Complete Planet / Moon Genome (100% derived from a single uint64_t worldSeed!)
// -----------------------------------------------------------------------------
enum WorldArchetype : int {
    WORLD_TERRESTRIAL_LUSH = 0, // Earth-like temperate forest, meadow, granite mountains, lakes
    WORLD_ARID_MESA        = 1, // Red sandstone canyons, copper veins, desert sand, acacias & cacti
    WORLD_XENO_BIOLUM      = 2, // Alien twilight moon, amethyst-crystal rock, glowing fungi & orchids
    WORLD_CRYO_FROST       = 3, // Glacial ice & frost-granite, permafrost, frost-firs & ice crystals
    WORLD_VOLCANIC_SULFUR  = 4, // Basalt & golden pyrite/sulfur vents, tephra ash, lava pools
    WORLD_AIRLESS_MOON     = 5, // Barren cratered anorthosite & metallic meteorites, black starry sky
    WORLD_ARCHETYPE_COUNT  = 6
};

// Standard 10-slot procedural PBR palette per planet/moon:
//   0: Primary Bedrock / Cliff Rock    (MaterialGenomeGPU)
//   1: Secondary Outcrop / Mineral Ore (MaterialGenomeGPU)
//   2: Lowland Soil / Dirt / Sand      (MaterialGenomeGPU)
//   3: Highland / Alpine / Frost / Ash (MaterialGenomeGPU)
//   4: Tree Bark (Primary Species)     (MaterialGenomeGPU)
//   5: Interior Wood / Secondary Bark  (MaterialGenomeGPU)
//   6: Primary Tree Foliage Atlas      (FoliageGenomeGPU)
//   7: Secondary Shrub / Fern / Plant  (FoliageGenomeGPU)
//   8: Primary Flower Blossom Atlas    (FoliageGenomeGPU)
//   9: Exotic Flora / Mushroom / Cap   (FoliageGenomeGPU)
constexpr int PLANET_SURFACE_MATS = 6;  // Slots 0..5 -> MaterialGenomeGPU
constexpr int PLANET_FOLIAGE_MATS = 4;  // Slots 6..9 -> FoliageGenomeGPU
constexpr int PLANET_TOTAL_MATS   = 10;

struct PlanetGenome {
    uint64_t seed = 0;
    WorldArchetype archetype = WORLD_TERRESTRIAL_LUSH;
    std::string name;
    std::string subtitle;

    // Atmosphere, sky, starlight & liquid sea
    float sunDir[3]      = {0.55f, 0.65f, 0.52f};
    float sunColor[3]    = {1.0f, 0.96f, 0.88f};
    float sunIntensity   = 3.0f;
    float skyZenith[3]   = {0.14f, 0.36f, 0.72f};
    float skyHorizon[3]  = {0.58f, 0.76f, 0.92f};
    float fogColor[3]    = {0.55f, 0.72f, 0.86f};
    float fogDensity     = 0.0018f;
    float atmoDensity    = 1.0f;    // 0 = crisp black starry sky (airless moon)
    float starVisibility = 0.05f;   // 1.0 on airless/twilight moons
    bool  hasRings       = false;
    float ringTilt       = 0.35f;
    float ringColor[3]   = {0.82f, 0.74f, 0.62f};
    bool  hasCompanion   = false;
    float companionDir[3]= {-0.45f, 0.42f, -0.78f};
    float companionColor[3]={0.76f, 0.68f, 0.88f};
    float companionRadius= 0.11f;

    // Liquid sea / lava / ice sheet level (world Y)
    bool  hasLiquid      = false;
    float liquidLevel    = -2.0f;
    float liquidColor[3] = {0.06f, 0.24f, 0.38f};
    float liquidEmissive = 0.0f;    // > 0 for molten lava!
    float liquidRough    = 0.08f;

    // Terrain topography parameters (evaluated analytically & cached in terrain tiles!)
    float terrainAmp     = 22.0f;
    float terrainFreq    = 0.011f;
    float ridgeWeight    = 0.35f;
    float craterWeight   = 0.15f;
    float terraceSteps   = 0.0f;    // > 0 for mesa/canyon plateaus
    float rockSlopeThresh= 0.78f;   // Normal.y below which cliff rock dominates

    // 10-slot GPU Procedural Material & Foliage Genomes
    std::array<MaterialGenomeGPU, PLANET_SURFACE_MATS> surfaceMats{};
    std::array<FoliageGenomeGPU,  PLANET_FOLIAGE_MATS> foliageMats{};
    std::array<std::string, PLANET_TOTAL_MATS> matLabels{};

    // Ecosystem species (empty on airless moons except mineral boulders/crystals)
    std::vector<TreeGenome>   trees;
    std::vector<FlowerGenome> flowers;
    std::vector<PlantGenome>  plants;
    float floraDensity   = 1.0f;    // 0 = barren, 1 = lush
    float boulderDensity = 1.0f;
};

// =============================================================================
// Standalone Infinite Asset Generators (usable individually OR per planet!)
// =============================================================================

inline MaterialGenomeGPU generate_rock_mineral_genome(uint64_t seed, int forceFamily = -1,
                                                      std::string* outName = nullptr) {
    SeedRng rng(seed);
    MaterialGenomeGPU g{};
    uint32_t fam = (forceFamily >= 0 && forceFamily <= 3)
                 ? uint32_t(forceFamily)
                 : uint32_t(rng.range_int(0, 3));
    g.family = fam;
    g.seed = rng.next_u32() & 0xFFFFu;

    if (fam == MFAM_ROCK_CRYSTAL) {
        // Infinite igneous crystalline rocks (granite, diorite, pink syenite, green peridotite, alien gneiss)
        float baseHue = rng.chance(0.75f) ? rng.range(0.03f, 0.14f) : rng.next_f();
        float sat = rng.range(0.04f, 0.32f);
        float val = rng.range(0.26f, 0.68f);
        Color3 cA = hsv_to_rgb(baseHue, sat, val);
        Color3 cB = hsv_to_rgb(baseHue + rng.range(-0.08f, 0.12f), sat * 0.6f, std::clamp(val + rng.range(0.06f, 0.18f), 0.15f, 0.85f));
        Color3 cC = hsv_to_rgb(baseHue + rng.range(0.1f, 0.5f), rng.range(0.05f, 0.25f), rng.range(0.08f, 0.22f)); // dark biotite/hornblende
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
        g.flags = 2u; // sparkly quartz/mica cleavage
        if (outName) *outName = "Crystalline Rock";
    } else if (fam == MFAM_ROCK_FRACTURE) {
        // Volcanic basalt, obsidian, scoria, anorthosite, fractured tectonic slate
        float hue = rng.chance(0.7f) ? rng.range(0.55f, 0.72f) : rng.range(0.0f, 0.15f);
        float sat = rng.range(0.04f, 0.26f);
        float val = rng.range(0.10f, 0.36f);
        Color3 cA = hsv_to_rgb(hue, sat, val);
        Color3 cB = hsv_to_rgb(hue + rng.range(-0.06f, 0.08f), sat * 1.1f, std::clamp(val + rng.range(0.08f, 0.18f), 0.12f, 0.58f));
        Color3 cC = hsv_to_rgb(rng.range(0.04f, 0.14f), rng.range(0.15f, 0.45f), rng.range(0.22f, 0.44f)); // crevice dust
        bool obsidianLike = rng.chance(0.25f);
        g.colA[0]=cA.r; g.colA[1]=cA.g; g.colA[2]=cA.b; g.colA[3]=0.0f;
        g.colB[0]=cB.r; g.colB[1]=cB.g; g.colB[2]=cB.b; g.colB[3]=0.0f;
        g.colC[0]=cC.r; g.colC[1]=cC.g; g.colC[2]=cC.b; g.colC[3]=0.0f;
        g.pbr[0] = obsidianLike ? rng.range(0.24f, 0.42f) : rng.range(0.56f, 0.84f);
        g.pbr[1] = rng.range(0.16f, 0.32f);
        g.pbr[2] = obsidianLike ? 0.08f : 0.02f; g.pbr[3] = 0.04f;
        g.scales[0] = rng.range(10.0f, 22.0f); g.scales[1] = rng.range(28.0f, 52.0f);
        g.scales[2] = rng.range(72.0f, 118.0f); g.scales[3] = rng.range(0.75f, 1.45f);
        g.structure[0] = rng.range(0.0f, 2.0f); g.structure[1] = rng.range(0.02f, 0.06f);
        g.structure[2] = rng.range(0.45f, 0.92f); // deep angular cracks
        g.structure[3] = obsidianLike ? 0.04f : rng.range(0.15f, 0.65f); // vesicles
        g.veins[0] = rng.range(4.0f, 10.0f); g.veins[1] = rng.range(8.0f, 16.0f);
        g.veins[2] = rng.range(0.0f, 0.25f); g.veins[3] = rng.range(0.55f, 0.95f);
        g.micro[0] = rng.range(0.65f, 1.0f); g.micro[1] = rng.range(0.15f, 0.55f);
        g.micro[2] = rng.range(2.6f, 3.8f); g.micro[3] = rng.range(0.85f, 1.25f);
        g.flags = obsidianLike ? 2u : 0u;
        if (outName) *outName = obsidianLike ? "Glassy Obsidian" : "Fractured Basalt";
    } else if (fam == MFAM_ROCK_STRATIFIED) {
        // Sedimentary & metamorphic banded rock (red sandstone, travertine, banded iron, marble, slate)
        float hue = rng.chance(0.70f) ? rng.range(0.02f, 0.13f) : rng.next_f();
        float sat = rng.range(0.14f, 0.58f);
        float val = rng.range(0.32f, 0.78f);
        Color3 cA = hsv_to_rgb(hue, sat, val);
        Color3 cB = hsv_to_rgb(hue + rng.range(-0.04f, 0.06f), std::clamp(sat * 1.25f, 0.05f, 0.80f), std::clamp(val * rng.range(0.58f, 0.82f), 0.12f, 0.72f));
        Color3 cC = hsv_to_rgb(hue + rng.range(0.05f, 0.25f), sat * 0.5f, std::clamp(val + 0.14f, 0.25f, 0.92f));
        g.colA[0]=cA.r; g.colA[1]=cA.g; g.colA[2]=cA.b; g.colA[3]=0.0f;
        g.colB[0]=cB.r; g.colB[1]=cB.g; g.colB[2]=cB.b; g.colB[3]=0.0f;
        g.colC[0]=cC.r; g.colC[1]=cC.g; g.colC[2]=cC.b; g.colC[3]=0.0f;
        g.pbr[0] = rng.range(0.62f, 0.88f); g.pbr[1] = rng.range(0.12f, 0.24f);
        g.pbr[2] = rng.range(0.0f, 0.04f);  g.pbr[3] = rng.range(0.0f, 0.12f);
        g.scales[0] = rng.range(10.0f, 24.0f); g.scales[1] = rng.range(32.0f, 64.0f);
        g.scales[2] = rng.range(80.0f, 128.0f); g.scales[3] = rng.range(1.6f, 3.8f); // strong bedding aniso
        g.structure[0] = rng.range(5.0f, 16.0f); // strata band frequency
        g.structure[1] = rng.range(0.03f, 0.14f); // fold/cross-bed warp
        g.structure[2] = rng.range(0.15f, 0.45f); g.structure[3] = rng.range(0.0f, 0.15f);
        g.veins[0] = rng.range(3.0f, 7.0f); g.veins[1] = rng.range(8.0f, 18.0f);
        g.veins[2] = rng.range(0.05f, 0.35f); g.veins[3] = rng.range(0.25f, 0.65f);
        g.micro[0] = rng.range(0.65f, 1.0f); g.micro[1] = rng.range(0.05f, 0.35f);
        g.micro[2] = rng.range(2.0f, 3.2f); g.micro[3] = rng.range(0.75f, 1.15f);
        g.flags = 0u;
        if (outName) *outName = "Stratified Stone";
    } else {
        // MFAM_MINERAL_ORE: Rich metallic/gem/crystal veins (gold-quartz, malachite, amethyst, cobaltite, sulfur, copper, bismuth)
        float hostHue = rng.next_f();
        Color3 hostA = hsv_to_rgb(hostHue, rng.range(0.06f, 0.24f), rng.range(0.12f, 0.34f));
        Color3 hostB = hsv_to_rgb(hostHue + 0.05f, rng.range(0.08f, 0.28f), rng.range(0.18f, 0.44f));
        // Vivid mineral/ore color across full spectrum!
        float oreHue = rng.next_f();
        bool metallicOre = rng.chance(0.55f);
        bool glowCrystal = !metallicOre && rng.chance(0.35f);
        Color3 oreCol = metallicOre
            ? hsv_to_rgb(rng.chance(0.5f) ? rng.range(0.06f, 0.15f) : rng.range(0.45f, 0.68f),
                         rng.range(0.35f, 0.82f), rng.range(0.58f, 0.92f))
            : hsv_to_rgb(oreHue, rng.range(0.55f, 0.92f), rng.range(0.45f, 0.92f));
        g.colA[0]=hostA.r; g.colA[1]=hostA.g; g.colA[2]=hostA.b; g.colA[3]=0.0f;
        g.colB[0]=hostB.r; g.colB[1]=hostB.g; g.colB[2]=hostB.b; g.colB[3]=0.0f;
        g.colC[0]=oreCol.r; g.colC[1]=oreCol.g; g.colC[2]=oreCol.b;
        g.colC[3] = glowCrystal ? rng.range(0.55f, 0.95f) : rng.range(0.25f, 0.65f);
        g.pbr[0] = rng.range(0.55f, 0.80f);
        g.pbr[1] = rng.range(0.22f, 0.45f);
        g.pbr[2] = rng.range(0.02f, 0.12f);
        g.pbr[3] = metallicOre ? rng.range(0.72f, 0.95f) : rng.range(0.05f, 0.25f);
        g.scales[0] = rng.range(12.0f, 24.0f); g.scales[1] = rng.range(36.0f, 64.0f);
        g.scales[2] = rng.range(80.0f, 128.0f); g.scales[3] = rng.range(0.8f, 1.5f);
        g.structure[0] = rng.range(0.0f, 4.0f); g.structure[1] = rng.range(0.04f, 0.12f);
        g.structure[2] = rng.range(0.25f, 0.65f); g.structure[3] = rng.range(0.0f, 0.15f);
        g.veins[0] = rng.range(4.0f, 12.0f);   // vein network frequency
        g.veins[1] = rng.range(6.0f, 16.0f);   // vein edge sharpness
        g.veins[2] = rng.range(0.32f, 0.68f);  // generous mineral exposure
        g.veins[3] = rng.range(0.65f, 1.0f);   // crisp crystalline facets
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
    uint32_t fam = (forceFamily >= 4 && forceFamily <= 7)
                 ? uint32_t(forceFamily)
                 : uint32_t(rng.range_int(4, 7));
    g.family = fam;
    g.seed = rng.next_u32() & 0xFFFFu;

    if (fam == MFAM_SOIL_ORGANIC) {
        // Dark loam, peat humus, grassy/mossy turf, red tropical laterite, alien violet mycelium
        bool exotic = rng.chance(0.28f);
        float dirtHue = exotic ? rng.range(0.68f, 0.92f) : rng.range(0.04f, 0.11f);
        float bioHue  = exotic ? rng.range(0.45f, 0.88f) : rng.range(0.18f, 0.36f);
        Color3 dirtA = hsv_to_rgb(dirtHue, rng.range(0.24f, 0.52f), rng.range(0.14f, 0.34f));
        Color3 dirtB = hsv_to_rgb(dirtHue + 0.02f, rng.range(0.20f, 0.45f), rng.range(0.22f, 0.44f));
        Color3 bioC  = hsv_to_rgb(bioHue, rng.range(0.42f, 0.78f), rng.range(0.24f, 0.52f));
        g.colA[0]=dirtA.r; g.colA[1]=dirtA.g; g.colA[2]=dirtA.b; g.colA[3]=0.0f;
        g.colB[0]=dirtB.r; g.colB[1]=dirtB.g; g.colB[2]=dirtB.b; g.colB[3]=0.0f;
        g.colC[0]=bioC.r;  g.colC[1]=bioC.g;  g.colC[2]=bioC.b;  g.colC[3]=exotic ? 0.35f : 0.0f;
        g.pbr[0] = rng.range(0.80f, 0.94f); g.pbr[1] = rng.range(0.08f, 0.16f);
        g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(6.0f, 14.0f); g.scales[1] = rng.range(28.0f, 56.0f);
        g.scales[2] = rng.range(88.0f, 128.0f); g.scales[3] = 1.0f;
        g.structure[0] = 0.0f; g.structure[1] = rng.range(0.02f, 0.06f);
        g.structure[2] = rng.range(0.08f, 0.25f); g.structure[3] = rng.range(0.15f, 0.45f);
        g.veins[0] = rng.range(6.0f, 14.0f); g.veins[1] = 6.0f;
        g.veins[2] = rng.range(0.25f, 0.78f); // organic moss/mycelium coverage
        g.veins[3] = 0.2f;
        g.micro[0] = rng.range(0.65f, 1.0f); g.micro[1] = rng.range(0.30f, 0.85f);
        g.micro[2] = rng.range(2.0f, 3.0f);  g.micro[3] = rng.range(0.75f, 1.1f);
        g.flags = exotic && rng.chance(0.4f) ? 1u : 0u;
        if (outName) *outName = exotic ? "Alien Mycelium Soil" : "Humus & Moss Turf";
    } else if (fam == MFAM_SOIL_CRACKED) {
        // Desiccated mudflats, terracotta clay, white alkali salt pans, cracked sulfur crust
        bool saltPan = rng.chance(0.28f);
        float hue = saltPan ? rng.range(0.08f, 0.18f) : rng.range(0.02f, 0.13f);
        Color3 mudA = saltPan
            ? hsv_to_rgb(hue, rng.range(0.06f, 0.18f), rng.range(0.66f, 0.88f))
            : hsv_to_rgb(hue, rng.range(0.28f, 0.62f), rng.range(0.30f, 0.58f));
        Color3 mudB = scale_col(mudA, rng.range(0.78f, 0.92f));
        Color3 crackC = scale_col(mudA, rng.range(0.28f, 0.48f));
        g.colA[0]=mudA.r; g.colA[1]=mudA.g; g.colA[2]=mudA.b; g.colA[3]=0.0f;
        g.colB[0]=mudB.r; g.colB[1]=mudB.g; g.colB[2]=mudB.b; g.colB[3]=0.0f;
        g.colC[0]=crackC.r; g.colC[1]=crackC.g; g.colC[2]=crackC.b; g.colC[3]=0.0f;
        g.pbr[0] = rng.range(0.76f, 0.94f); g.pbr[1] = rng.range(0.10f, 0.22f);
        g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(8.0f, 18.0f); // polygon mud plates
        g.scales[1] = rng.range(24.0f, 44.0f);
        g.scales[2] = rng.range(80.0f, 120.0f); g.scales[3] = 1.0f;
        g.structure[0] = 0.0f; g.structure[1] = rng.range(0.02f, 0.07f);
        g.structure[2] = rng.range(0.55f, 0.95f); // deep polygonal desiccation cracks
        g.structure[3] = rng.range(0.05f, 0.25f);
        g.veins[0] = 6.0f; g.veins[1] = 10.0f; g.veins[2] = 0.15f; g.veins[3] = 0.35f;
        g.micro[0] = rng.range(0.6f, 0.95f); g.micro[1] = rng.range(0.1f, 0.4f);
        g.micro[2] = rng.range(2.6f, 3.8f);  g.micro[3] = rng.range(0.85f, 1.25f);
        g.flags = saltPan ? 2u : 0u;
        if (outName) *outName = saltPan ? "Alkali Salt Crust" : "Cracked Clay Mudflat";
    } else if (fam == MFAM_SOIL_RIPPLED) {
        // Wind-rippled silica sand, Martian iron dust, black basalt beach, lunar regolith w/ pebbles
        float hue = rng.chance(0.75f) ? rng.range(0.03f, 0.14f) : rng.next_f();
        bool volcanicAsh = rng.chance(0.28f);
        Color3 sA = volcanicAsh
            ? hsv_to_rgb(rng.range(0.0f, 0.12f), rng.range(0.04f, 0.16f), rng.range(0.16f, 0.34f))
            : hsv_to_rgb(hue, rng.range(0.22f, 0.65f), rng.range(0.45f, 0.80f));
        Color3 sB = scale_col(sA, rng.range(0.72f, 0.88f));
        Color3 pebC = hsv_to_rgb(hue + rng.range(-0.08f, 0.08f), rng.range(0.08f, 0.28f), rng.range(0.16f, 0.42f));
        g.colA[0]=sA.r; g.colA[1]=sA.g; g.colA[2]=sA.b; g.colA[3]=0.0f;
        g.colB[0]=sB.r; g.colB[1]=sB.g; g.colB[2]=sB.b; g.colB[3]=0.0f;
        g.colC[0]=pebC.r; g.colC[1]=pebC.g; g.colC[2]=pebC.b; g.colC[3]=0.25f;
        g.pbr[0] = rng.range(0.74f, 0.92f); g.pbr[1] = rng.range(0.10f, 0.22f);
        g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(12.0f, 26.0f); g.scales[1] = rng.range(48.0f, 88.0f);
        g.scales[2] = rng.range(96.0f, 144.0f); g.scales[3] = rng.range(1.0f, 2.2f);
        g.structure[0] = rng.range(5.0f, 14.0f); // aeolian ripple waves
        g.structure[1] = rng.range(0.04f, 0.12f);
        g.structure[2] = 0.10f;
        g.structure[3] = rng.range(0.15f, 0.65f); // scattered pebbles / clinkers
        g.veins[0] = 4.0f; g.veins[1] = 6.0f; g.veins[2] = 0.0f; g.veins[3] = 0.3f;
        g.micro[0] = rng.range(0.65f, 1.0f); g.micro[1] = rng.range(0.2f, 0.6f);
        g.micro[2] = rng.range(1.8f, 2.8f);  g.micro[3] = rng.range(0.75f, 1.15f);
        g.flags = volcanicAsh ? 0u : 2u; // silica sparkle
        if (outName) *outName = volcanicAsh ? "Volcanic Ash Regolith" : "Rippled Silica Sand";
    } else {
        // MFAM_ICE_FROST: Glacial blue ice, fractured permafrost, alien methane snow/frost
        float hue = rng.chance(0.75f) ? rng.range(0.52f, 0.62f) : rng.range(0.42f, 0.80f);
        Color3 iA = hsv_to_rgb(hue, rng.range(0.10f, 0.34f), rng.range(0.74f, 0.94f));
        Color3 iB = hsv_to_rgb(hue + 0.03f, rng.range(0.32f, 0.62f), rng.range(0.44f, 0.72f));
        Color3 iC = hsv_to_rgb(hue - 0.02f, rng.range(0.04f, 0.14f), rng.range(0.88f, 0.98f)); // snow frost in cracks
        g.colA[0]=iA.r; g.colA[1]=iA.g; g.colA[2]=iA.b; g.colA[3]=0.0f;
        g.colB[0]=iB.r; g.colB[1]=iB.g; g.colB[2]=iB.b; g.colB[3]=0.0f;
        g.colC[0]=iC.r; g.colC[1]=iC.g; g.colC[2]=iC.b; g.colC[3]=0.55f;
        g.pbr[0] = rng.range(0.22f, 0.56f); g.pbr[1] = rng.range(0.22f, 0.40f);
        g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(8.0f, 20.0f); g.scales[1] = rng.range(30.0f, 60.0f);
        g.scales[2] = rng.range(88.0f, 132.0f); g.scales[3] = 1.0f;
        g.structure[0] = rng.range(2.0f, 6.0f); g.structure[1] = rng.range(0.03f, 0.09f);
        g.structure[2] = rng.range(0.35f, 0.78f); g.structure[3] = rng.range(0.05f, 0.20f);
        g.veins[0] = rng.range(4.0f, 9.0f); g.veins[1] = 12.0f; g.veins[2] = rng.range(0.25f, 0.65f);
        g.veins[3] = rng.range(0.55f, 0.90f);
        g.micro[0] = 0.8f; g.micro[1] = rng.range(0.25f, 0.75f);
        g.micro[2] = rng.range(2.0f, 3.2f); g.micro[3] = rng.range(0.75f, 1.15f);
        g.flags = 2u; // frost crystal sparkle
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
        // Furrowed oak, pale peeling birch, reddish redwood, ringed palm, or alien purple/teal bark!
        bool birch = !exoticPalette && rng.chance(0.22f);
        float hue = exoticPalette ? rng.range(0.45f, 0.92f) : (birch ? rng.range(0.06f, 0.12f) : rng.range(0.03f, 0.10f));
        Color3 outer = birch
            ? hsv_to_rgb(hue, rng.range(0.05f, 0.14f), rng.range(0.68f, 0.86f))
            : hsv_to_rgb(hue, rng.range(0.20f, 0.52f), rng.range(0.18f, 0.42f));
        Color3 inner = scale_col(outer, birch ? 0.25f : 0.38f);
        Color3 moss  = exoticPalette
            ? hsv_to_rgb(rng.range(0.42f, 0.62f), 0.75f, 0.55f)
            : hsv_to_rgb(rng.range(0.22f, 0.34f), 0.52f, 0.34f);
        g.colA[0]=outer.r; g.colA[1]=outer.g; g.colA[2]=outer.b; g.colA[3]=0.0f;
        g.colB[0]=inner.r; g.colB[1]=inner.g; g.colB[2]=inner.b; g.colB[3]=0.0f;
        g.colC[0]=moss.r;  g.colC[1]=moss.g;  g.colC[2]=moss.b;  g.colC[3]=exoticPalette ? 0.45f : 0.0f;
        g.pbr[0] = rng.range(0.76f, 0.92f); g.pbr[1] = rng.range(0.10f, 0.20f);
        g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = birch ? rng.range(5.0f, 9.0f) : rng.range(10.0f, 18.0f);
        g.scales[1] = rng.range(20.0f, 36.0f); g.scales[2] = rng.range(64.0f, 96.0f);
        g.scales[3] = birch ? rng.range(2.2f, 3.8f) : rng.range(0.25f, 0.55f); // horizontal lenticels vs vertical plates
        g.structure[0] = birch ? rng.range(8.0f, 16.0f) : rng.range(2.0f, 6.0f);
        g.structure[1] = rng.range(0.04f, 0.12f);
        g.structure[2] = rng.range(0.40f, 0.85f); g.structure[3] = rng.range(0.1f, 0.35f);
        g.veins[0] = 6.0f; g.veins[1] = 8.0f; g.veins[2] = rng.range(0.15f, 0.55f); g.veins[3] = 0.3f;
        g.micro[0] = 0.85f; g.micro[1] = rng.range(0.10f, 0.55f);
        g.micro[2] = rng.range(2.8f, 3.8f); g.micro[3] = 1.0f;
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
        g.pbr[0] = rng.range(0.48f, 0.70f); g.pbr[1] = rng.range(0.14f, 0.24f);
        g.pbr[2] = 0.0f; g.pbr[3] = 0.0f;
        g.scales[0] = rng.range(48.0f, 80.0f); g.scales[1] = rng.range(96.0f, 144.0f);
        g.scales[2] = 16.0f; g.scales[3] = 0.12f; // elongated fibers
        g.structure[0] = rng.range(6.0f, 14.0f); g.structure[1] = 0.04f;
        g.structure[2] = 0.15f; g.structure[3] = rng.range(0.25f, 0.55f);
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
    uint32_t fam = (forceFamily >= 0 && forceFamily <= 5)
                 ? uint32_t(forceFamily)
                 : uint32_t(rng.range_int(0, 5));
    g.family = fam;
    g.seed = rng.next_u32() & 0xFFFFu;

    if (fam == FFAM_BROADLEAF_SPRAY || fam == FFAM_CONIFER_NEEDLES || fam == FFAM_PALM_FERN_FROND) {
        // Rich botanical chlorophylls, autumn gold/crimson, arctic frost-sage, or alien teal/magenta/violet!
        float hue;
        if (exoticPalette) {
            hue = rng.chance(0.5f) ? rng.range(0.46f, 0.62f) : rng.range(0.75f, 0.96f);
        } else {
            float roll = rng.next_f();
            if (roll < 0.70f)      hue = rng.range(0.21f, 0.38f); // lush emerald/olive/pine
            else if (roll < 0.88f) hue = rng.range(0.04f, 0.15f); // autumn amber/crimson/ochre
            else                   hue = rng.range(0.42f, 0.52f); // blue-spruce / sage
        }
        Color3 cBase = hsv_to_rgb(hue, rng.range(0.45f, 0.82f), rng.range(0.22f, 0.44f));
        Color3 cTip  = hsv_to_rgb(hue + rng.range(-0.06f, 0.08f), rng.range(0.50f, 0.86f), rng.range(0.36f, 0.66f));
        Color3 cVein = hsv_to_rgb(hue - rng.range(0.02f, 0.07f), rng.range(0.35f, 0.72f), rng.range(0.48f, 0.82f));
        g.colBase[0]=cBase.r; g.colBase[1]=cBase.g; g.colBase[2]=cBase.b; g.colBase[3]=1.0f;
        g.colTip[0] =cTip.r;  g.colTip[1] =cTip.g;  g.colTip[2] =cTip.b;  g.colTip[3] =rng.range(0.55f, 0.88f);
        g.colVein[0]=cVein.r; g.colVein[1]=cVein.g; g.colVein[2]=cVein.b; g.colVein[3]=exoticPalette ? rng.range(0.35f, 0.85f) : 0.0f;
        g.shape[0] = (fam == FFAM_CONIFER_NEEDLES) ? rng.range(0.08f, 0.16f) : rng.range(0.28f, 0.62f);
        g.shape[1] = rng.range(0.0f, 0.045f); // serration
        g.shape[2] = rng.range(18.0f, 44.0f);
        g.shape[3] = (fam == FFAM_BROADLEAF_SPRAY && rng.chance(0.35f)) ? float(rng.range_int(3, 5)) : 1.0f; // lobed maple/oak!
        g.layout[0] = (fam == FFAM_CONIFER_NEEDLES) ? float(rng.range_int(14, 22))
                    : (fam == FFAM_PALM_FERN_FROND ? float(rng.range_int(10, 16)) : float(rng.range_int(0, 3)));
        g.layout[1] = rng.range(0.65f, 1.25f);
        g.layout[2] = rng.range(-0.18f, 0.25f);
        g.layout[3] = rng.range(0.18f, 0.34f);
        g.surface[0] = rng.range(0.34f, 0.62f); g.surface[1] = rng.range(0.45f, 0.90f);
        g.surface[2] = rng.range(0.0f, 0.35f);  g.surface[3] = rng.range(1.4f, 2.4f);
        g.flags = (exoticPalette && rng.chance(0.5f)) ? 1u : 0u;
        if (outName) *outName = (fam == FFAM_CONIFER_NEEDLES) ? "Needle Cluster"
                              : (fam == FFAM_PALM_FERN_FROND ? "Pinnate Frond" : "Broadleaf Spray");
    } else if (fam == FFAM_FLOWER_BLOSSOM) {
        // Infinite parametric flowers: 3..12 petals, vivid pigments, contrasting nectar throat & glowing pollen!
        float hue = rng.next_f();
        Color3 cPetal = hsv_to_rgb(hue, rng.range(0.55f, 0.96f), rng.range(0.62f, 0.98f));
        Color3 cTip   = hsv_to_rgb(hue + rng.range(-0.12f, 0.14f), rng.range(0.35f, 0.92f), rng.range(0.75f, 1.0f));
        Color3 cCore  = hsv_to_rgb(rng.chance(0.65f) ? rng.range(0.10f, 0.16f) : hue + 0.5f,
                                   rng.range(0.65f, 0.98f), rng.range(0.65f, 0.98f));
        g.colBase[0]=cPetal.r; g.colBase[1]=cPetal.g; g.colBase[2]=cPetal.b; g.colBase[3]=1.0f;
        g.colTip[0] =cTip.r;   g.colTip[1] =cTip.g;   g.colTip[2] =cTip.b;   g.colTip[3] =rng.range(0.62f, 0.92f);
        g.colVein[0]=cCore.r;  g.colVein[1]=cCore.g;  g.colVein[2]=cCore.b;  g.colVein[3]=exoticPalette ? rng.range(0.55f, 1.0f) : 0.10f;
        static const int kPetalCounts[6] = {4, 5, 6, 7, 8, 11};
        int nPetals = kPetalCounts[rng.range_int(0, 5)];
        g.shape[0] = rng.range(0.28f, 0.78f);  // petal fatness (narrow daisy vs wide rose)
        g.shape[1] = rng.range(0.0f, 0.25f);   // tip notch / heart-petal or pointed star!
        g.shape[2] = rng.range(0.35f, 1.35f);  // tip sharpness exponent
        g.shape[3] = rng.chance(0.35f) ? 2.0f : 1.0f; // double-row staggered petals
        g.layout[0] = float(nPetals);
        g.layout[1] = rng.range(0.0f, 6.283f); // phase
        g.layout[2] = rng.range(0.05f, 0.28f); // organic petal curl
        g.layout[3] = rng.range(0.10f, 0.24f); // central stamen disk radius
        g.surface[0] = rng.range(0.28f, 0.55f); g.surface[1] = rng.range(0.30f, 0.75f);
        g.surface[2] = rng.range(0.0f, 0.45f);  g.surface[3] = rng.range(1.2f, 2.0f);
        g.flags = exoticPalette ? 1u : 0u;
        if (outName) *outName = "Flower Blossom";
    } else if (fam == FFAM_MUSHROOM_CAP) {
        // Spotted amanita, golden chanterelle, violet/cyan biolum alien canopy cap
        float hue = exoticPalette ? rng.range(0.48f, 0.92f) : rng.range(0.0f, 0.14f);
        Color3 cBase = hsv_to_rgb(hue, rng.range(0.50f, 0.90f), rng.range(0.32f, 0.78f));
        Color3 cRim  = hsv_to_rgb(hue + rng.range(-0.08f, 0.10f), rng.range(0.45f, 0.85f), rng.range(0.52f, 0.92f));
        Color3 cSpot = exoticPalette
            ? hsv_to_rgb(hue + 0.35f, 0.85f, 0.98f)
            : Color3{0.92f, 0.88f, 0.78f};
        g.colBase[0]=cBase.r; g.colBase[1]=cBase.g; g.colBase[2]=cBase.b; g.colBase[3]=1.0f;
        g.colTip[0] =cRim.r;  g.colTip[1] =cRim.g;  g.colTip[2] =cRim.b;  g.colTip[3] =rng.range(0.45f, 0.85f);
        g.colVein[0]=cSpot.r; g.colVein[1]=cSpot.g; g.colVein[2]=cSpot.b; g.colVein[3]=exoticPalette ? rng.range(0.65f, 1.0f) : 0.0f;
        g.shape[0] = rng.range(0.4f, 0.9f); g.shape[1] = rng.range(0.04f, 0.12f);
        g.shape[2] = rng.range(16.0f, 36.0f); // radial gills
        g.shape[3] = 1.0f;
        g.layout[0] = rng.range(6.0f, 14.0f); g.layout[1] = 0.0f; g.layout[2] = 0.15f; g.layout[3] = 0.18f;
        g.surface[0] = rng.range(0.28f, 0.62f); g.surface[1] = rng.range(0.4f, 0.85f);
        g.surface[2] = rng.range(0.35f, 0.85f); // vivid cap spots
        g.surface[3] = rng.range(1.6f, 2.6f);
        g.flags = exoticPalette ? 1u : 0u;
        if (outName) *outName = exoticPalette ? "Biolum Fungal Cap" : "Spotted Fungal Cap";
    } else {
        // FFAM_SUCCULENT_RIB: Cactus ribs, agave skin, or faceted crystal-flora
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

// -----------------------------------------------------------------------------
// Continuous Compositional Morphogenetic Evolution Generators (NO Archetypes!)
// Every 64-bit seed + EcoNiche composes branching architecture, trunk/root DNA,
// primary 3D organs, AND secondary blossoms/pods/lanterns/brackets on the fly!
// -----------------------------------------------------------------------------
inline TreeGenome evolve_tree_species(uint64_t seed, EcoNiche niche,
                                      int forceOrgan = -1,
                                      int barkSlot = 4, int leafSlot = 6,
                                      float biolum = 0.0f,
                                      int forceStrategy = -1,
                                      int blossomSlot = 8) {
    SeedRng rng(seed);
    TreeGenome t{};
    t.seed = seed;
    t.barkMatSlot = barkSlot;
    t.leafMatSlot = leafSlot;
    t.blossomMatSlot = blossomSlot;
    t.podMatSlot = blossomSlot;
    t.bracketMatSlot = 5;
    t.biolumStrength = biolum;

    // 1. Evolve primary terminal organ kind (including true-3D pinnate & coral-antler organs!)
    if (forceOrgan >= 0 && forceOrgan <= 5) {
        t.organKind = TreeOrganKind(forceOrgan);
    } else {
        float r = rng.next_f();
        if (niche.exotic > 0.55f && r < 0.34f)           t.organKind = ORGAN_PLEATED_CAP;
        else if (niche.exotic > 0.55f && r < 0.58f)      t.organKind = ORGAN_CORAL_ANTLER;
        else if (niche.temperature < 0.35f && r < 0.68f) t.organKind = ORGAN_NEEDLE_BOUGH;
        else if (niche.temperature > 0.65f && r < 0.38f) t.organKind = rng.chance(0.55f) ? ORGAN_PINNATE_3D : ORGAN_ARCHING_FROND;
        else                                             t.organKind = ORGAN_TWIG_SPRAY;
    }

    // 2. Evolve macro branching architecture independently of organ kind!
    if (forceStrategy >= 0 && forceStrategy <= 3) {
        t.branchStrategy = BranchStrategy(forceStrategy);
    } else {
        float sr = rng.next_f();
        if (t.organKind == ORGAN_CORAL_ANTLER) {
            t.branchStrategy = BRANCH_SYMPODIAL_FORK;
        } else if (t.organKind == ORGAN_NEEDLE_BOUGH) {
            t.branchStrategy = (sr < 0.62f) ? BRANCH_MONOPODIAL
                             : ((sr < 0.88f) ? BRANCH_TIERED_PAGODA : BRANCH_WEEPING_CURTAIN);
        } else if (t.organKind == ORGAN_ARCHING_FROND || t.organKind == ORGAN_PINNATE_3D) {
            t.branchStrategy = (sr < 0.55f) ? BRANCH_SYMPODIAL_FORK : BRANCH_MONOPODIAL;
        } else {
            if (sr < 0.34f)      t.branchStrategy = BRANCH_MONOPODIAL;
            else if (sr < 0.64f) t.branchStrategy = BRANCH_SYMPODIAL_FORK;
            else if (sr < 0.84f) t.branchStrategy = BRANCH_TIERED_PAGODA;
            else                 t.branchStrategy = BRANCH_WEEPING_CURTAIN;
        }
    }

    // Continuous morphological latent axes (inventing the "archetype" on the fly!)
    float spireAxis   = rng.next_f(); // 0 = broad spreading/umbrella, 1 = tall narrow spire
    float gnarlAxis   = std::clamp(rng.next_f() * 0.72f + niche.wind * 0.45f, 0.0f, 1.0f);
    float weepAxis    = (t.branchStrategy == BRANCH_WEEPING_CURTAIN) ? rng.range(0.75f, 1.0f) : rng.next_f();
    float succAxis    = std::clamp(rng.next_f() * (1.15f - niche.moisture), 0.0f, 1.0f);
    float multiAxis   = rng.next_f(); // multi-stem coppice / braided / banyan tendency

    if (t.organKind == ORGAN_NEEDLE_BOUGH) {
        spireAxis = std::clamp(spireAxis * 0.65f + 0.35f, 0.15f, 1.0f);
    } else if (t.organKind == ORGAN_ARCHING_FROND || t.organKind == ORGAN_PINNATE_3D) {
        spireAxis = std::clamp(spireAxis * 0.55f + 0.20f, 0.10f, 0.92f);
    }

    // 3. Trunk, braided multi-stems, creeping surface roots & banyan prop-root DNA
    t.stemCount = (multiAxis > 0.72f) ? rng.range_int(2, 4) : (multiAxis > 0.54f ? 2 : 1);
    if (t.organKind == ORGAN_NEEDLE_BOUGH && spireAxis > 0.68f) t.stemCount = (multiAxis > 0.88f) ? 2 : 1;
    t.stemSpread = rng.range(0.10f, 0.34f);
    t.braidTwist = (t.stemCount >= 2 && rng.chance(0.55f)) ? rng.range(1.6f, 4.2f) : 0.0f;
    t.rootButtresses = rng.range_int(3, 7);
    t.rootFlare = rng.range(1.28f, 2.10f);
    t.rootSpread = rng.range(0.85f, 2.15f);
    t.surfaceRootCrawl = (niche.moisture > 0.45f || rng.chance(0.45f)) ? rng.range(0.35f, 0.95f) : 0.0f;
    t.propRootDensity = ((niche.moisture > 0.62f || niche.exotic > 0.50f) &&
                         t.organKind != ORGAN_NEEDLE_BOUGH && rng.chance(0.38f))
                      ? rng.range(0.42f, 0.90f) : 0.0f;

    // Wind-flagging (krummholz alpine / volcanic / coastal silhouettes!)
    t.windFlagAngle = rng.range(0.0f, 6.283f);
    t.windFlagStrength = (niche.wind > 0.45f)
                       ? std::clamp((niche.wind - 0.35f) * rng.range(0.65f, 1.25f), 0.0f, 0.80f) : 0.0f;

    float sizeScale = rng.range(0.76f, 1.26f) * (0.78f + 0.35f * niche.moisture);
    t.height = std::clamp((6.5f + 8.0f * spireAxis) * sizeScale, 5.2f, 15.8f);
    t.trunkRadius = std::clamp(t.height * rng.range(0.032f, 0.058f) * (1.0f + 0.72f * succAxis), 0.22f, 1.05f);
    if (t.stemCount > 1) t.trunkRadius *= (t.braidTwist > 0.1f ? 0.68f : 0.78f);
    t.trunkTaper = (t.branchStrategy == BRANCH_SYMPODIAL_FORK)
                 ? rng.range(0.56f, 0.78f)
                 : std::clamp(0.46f - 0.34f * spireAxis + rng.range(-0.08f, 0.12f), 0.12f, 0.65f);
    t.bulgePos = rng.range(0.22f, 0.62f);
    t.bulgeAmp = (succAxis > 0.52f) ? rng.range(0.22f, 0.58f) : rng.range(0.0f, 0.12f);
    t.trunkCurve = rng.range(0.04f, 0.28f) + niche.wind * rng.range(0.08f, 0.26f);
    t.trunkGnarl = 0.05f + gnarlAxis * 0.34f;
    t.trunkTwist = rng.range(0.3f, 3.0f) * (0.4f + gnarlAxis);
    t.fluteRibs  = (succAxis > 0.58f || niche.exotic > 0.45f || t.organKind == ORGAN_CORAL_ANTLER || rng.chance(0.25f))
                 ? rng.range_int(6, 10) : 0;
    t.fluteAmp   = (t.fluteRibs > 0) ? rng.range(0.06f, 0.15f) : 0.0f;

    // 4. Recursive Branching Grammar (Levels 0 -> 1 -> 2 -> 3)
    if (t.organKind == ORGAN_ARCHING_FROND || t.organKind == ORGAN_PINNATE_3D) {
        t.maxDepth = (t.branchStrategy == BRANCH_SYMPODIAL_FORK) ? 2 : (rng.chance(0.55f) ? 2 : 1);
        t.apicalDominance = (t.maxDepth == 1) ? 0.95f : rng.range(0.18f, 0.48f);
        t.crownStartFrac = (t.maxDepth == 1) ? 0.88f : rng.range(0.44f, 0.68f);
        t.crownPeakT = rng.range(0.75f, 0.98f);
        t.crownRadius = rng.range(2.8f, 4.8f) * sizeScale;
        t.branchWhorls = (t.maxDepth == 1) ? 1 : rng.range_int(2, 3);
        t.branchesPerNode = (t.maxDepth == 1) ? 1 : rng.range_int(3, 4);
        t.forkProb = (t.maxDepth == 2) ? rng.range(0.55f, 0.90f) : 0.0f;
    } else if (t.organKind == ORGAN_PLEATED_CAP) {
        t.maxDepth = (t.branchStrategy == BRANCH_SYMPODIAL_FORK) ? 2 : (rng.chance(0.68f) ? 2 : 1);
        t.apicalDominance = rng.range(0.25f, 0.82f);
        t.crownStartFrac = rng.range(0.36f, 0.72f);
        t.crownPeakT = rng.range(0.65f, 1.0f);
        t.crownRadius = rng.range(2.8f, 5.2f) * sizeScale;
        t.branchWhorls = rng.range_int(2, 5);
        t.branchesPerNode = rng.range_int(2, 4);
        t.forkProb = rng.range(0.35f, 0.75f);
    } else if (t.organKind == ORGAN_CORAL_ANTLER) {
        t.maxDepth = 3;
        t.apicalDominance = rng.range(0.12f, 0.35f);
        t.crownStartFrac = rng.range(0.32f, 0.56f);
        t.crownPeakT = rng.range(0.72f, 0.96f);
        t.crownRadius = rng.range(2.6f, 4.8f) * sizeScale;
        t.branchWhorls = rng.range_int(2, 4);
        t.branchesPerNode = rng.range_int(2, 3);
        t.forkProb = rng.range(0.75f, 0.98f);
    } else if (t.organKind == ORGAN_NEEDLE_BOUGH) {
        t.maxDepth = 2;
        t.apicalDominance = std::clamp(0.58f + 0.40f * spireAxis, 0.52f, 0.98f);
        t.crownStartFrac = rng.range(0.14f, 0.32f);
        t.crownPeakT = rng.range(0.08f, 0.35f);
        t.crownRadius = rng.range(2.4f, 4.4f) * (1.15f - 0.32f * spireAxis) * sizeScale;
        t.branchWhorls = (t.branchStrategy == BRANCH_TIERED_PAGODA) ? rng.range_int(4, 6) : rng.range_int(6, 9);
        t.branchesPerNode = (t.branchStrategy == BRANCH_TIERED_PAGODA) ? rng.range_int(4, 6) : rng.range_int(3, 5);
        t.forkProb = (1.0f - spireAxis) * 0.35f;
    } else {
        t.maxDepth = 3;
        t.apicalDominance = (t.branchStrategy == BRANCH_SYMPODIAL_FORK) ? rng.range(0.08f, 0.30f) : rng.range(0.25f, 0.85f);
        t.crownStartFrac = (t.branchStrategy == BRANCH_WEEPING_CURTAIN) ? rng.range(0.46f, 0.66f) : rng.range(0.26f, 0.56f);
        t.crownPeakT = (t.branchStrategy == BRANCH_TIERED_PAGODA) ? rng.range(0.45f, 0.78f) : rng.range(0.28f, 0.92f);
        t.crownRadius = rng.range(3.2f, 6.2f) * (1.15f - 0.30f * spireAxis) * sizeScale;
        t.branchWhorls = (t.branchStrategy == BRANCH_TIERED_PAGODA) ? rng.range_int(3, 5) : rng.range_int(4, 7);
        t.branchesPerNode = (t.branchStrategy == BRANCH_TIERED_PAGODA) ? rng.range_int(4, 5) : rng.range_int(2, 4);
        t.forkProb = (t.branchStrategy == BRANCH_SYMPODIAL_FORK) ? rng.range(0.65f, 0.95f) : rng.range(0.25f, 0.68f);
    }

    t.crownSharpness = rng.range(0.65f, 1.75f);
    t.useSpiralPhyllo = (t.branchStrategy != BRANCH_TIERED_PAGODA) && rng.chance(0.68f);

    float baseSplit = rng.range(0.42f, 1.24f);
    if (t.organKind == ORGAN_NEEDLE_BOUGH) baseSplit = rng.range(0.95f, 1.48f);
    if (t.branchStrategy == BRANCH_TIERED_PAGODA) baseSplit = rng.range(1.22f, 1.48f); // flat horizontal shelves!
    if (t.branchStrategy == BRANCH_SYMPODIAL_FORK) baseSplit = rng.range(0.68f, 1.08f); // wide bold Y-candelabra dome!
    t.splitAngle[0] = baseSplit;
    t.splitAngle[1] = rng.range(0.52f, 0.96f);
    t.splitAngle[2] = rng.range(0.46f, 0.88f);

    float grav0 = (0.35f - 0.85f * weepAxis) + rng.range(-0.12f, 0.12f);
    if (t.organKind == ORGAN_NEEDLE_BOUGH) grav0 = rng.range(-0.40f, 0.08f);
    if (t.branchStrategy == BRANCH_TIERED_PAGODA) grav0 = rng.range(-0.08f, 0.12f);
    if (t.branchStrategy == BRANCH_SYMPODIAL_FORK) grav0 = rng.range(0.02f, 0.24f); // arches outward into wide sculptural crown!
    if (t.branchStrategy == BRANCH_WEEPING_CURTAIN) grav0 = rng.range(0.18f, 0.45f);
    t.gravitropism[0] = grav0;
    t.gravitropism[1] = (t.branchStrategy == BRANCH_WEEPING_CURTAIN) ? rng.range(-0.62f, -0.25f)
                                                                      : (grav0 * 0.75f + rng.range(-0.25f, 0.25f));
    t.gravitropism[2] = (weepAxis > 0.68f || t.branchStrategy == BRANCH_WEEPING_CURTAIN)
                      ? rng.range(-0.82f, -0.38f) : rng.range(-0.20f, 0.34f);
    t.tipUpturn = (t.organKind == ORGAN_NEEDLE_BOUGH || t.branchStrategy == BRANCH_TIERED_PAGODA || rng.chance(0.50f))
                ? rng.range(0.18f, 0.56f) : 0.0f;

    t.lengthDecay[0] = rng.range(0.56f, 0.74f);
    t.lengthDecay[1] = rng.range(0.48f, 0.68f);
    t.lengthDecay[2] = rng.range(0.44f, 0.62f);
    t.radiusDecay    = (t.branchStrategy == BRANCH_SYMPODIAL_FORK) ? rng.range(0.64f, 0.74f) : rng.range(0.52f, 0.66f);
    t.gnarlLevel[0]  = 0.08f + gnarlAxis * 0.34f;
    t.gnarlLevel[1]  = 0.14f + gnarlAxis * 0.38f;
    t.gnarlLevel[2]  = 0.18f + gnarlAxis * 0.42f;

    // 5. Terminal Organ Morphology
    if (t.organKind == ORGAN_TWIG_SPRAY) {
        t.organScale = rng.range(1.00f, 1.68f) * (0.85f + 0.25f * sizeScale);
        t.organAspect = rng.range(0.68f, 1.05f);
        t.organFold = rng.range(0.18f, 0.36f);
        t.organDroop = rng.range(0.12f, 0.42f) + (weepAxis > 0.68f ? 0.35f : 0.0f);
        t.organPerTwig = rng.range_int(3, 5);
        t.organAlongLimb = rng.range(0.28f, 0.75f);
    } else if (t.organKind == ORGAN_NEEDLE_BOUGH) {
        t.organScale = rng.range(1.25f, 1.80f) * sizeScale;
        t.organAspect = rng.range(0.75f, 1.05f);
        t.organFold = rng.range(0.16f, 0.30f);
        t.organDroop = rng.range(0.18f, 0.42f);
        t.organPerTwig = rng.range_int(3, 5);
        t.organAlongLimb = rng.range(0.55f, 0.90f);
    } else if (t.organKind == ORGAN_ARCHING_FROND || t.organKind == ORGAN_PINNATE_3D) {
        t.organScale = rng.range(2.3f, 3.6f) * (t.maxDepth == 2 ? 0.65f : 1.0f);
        t.organAspect = rng.range(0.32f, 0.48f);
        t.organFold = rng.range(0.24f, 0.40f);
        t.organDroop = rng.range(0.52f, 0.85f);
        t.organPerTwig = (t.organKind == ORGAN_PINNATE_3D) ? rng.range_int(7, 10) : rng.range_int(9, 13);
        t.organAlongLimb = 0.0f;
    } else if (t.organKind == ORGAN_CORAL_ANTLER) {
        t.organScale = rng.range(0.85f, 1.45f) * sizeScale;
        t.organAspect = rng.range(0.45f, 0.85f);
        t.organFold = 0.25f;
        t.organDroop = 0.0f;
        t.organPerTwig = rng.range_int(3, 5);
        t.organAlongLimb = 0.0f;
    } else {
        t.organScale = rng.range(1.6f, 3.2f) * sizeScale;
        t.organAspect = rng.range(0.75f, 1.15f);
        t.capDome = rng.chance(0.34f) ? rng.range(-0.44f, -0.18f) : rng.range(0.24f, 0.58f);
        t.capRuffleFreq = float(rng.range_int(5, 13));
        t.capRuffleAmp = rng.range(0.07f, 0.24f);
        t.organPerTwig = rng.range_int(1, 2);
        t.organAlongLimb = 0.0f;
    }

    // 6. Combinable Secondary Organs & Weeping Veil Curtains!
    t.epiphyteDensity = (niche.moisture > 0.55f || niche.exotic > 0.45f)
                      ? (rng.chance(0.55f) ? rng.range(0.35f, 0.85f) : 0.0f) : 0.0f;
    t.curtainDensity = (t.branchStrategy == BRANCH_WEEPING_CURTAIN) ? rng.range(0.65f, 1.0f)
                     : ((niche.moisture > 0.72f && rng.chance(0.25f)) ? rng.range(0.30f, 0.60f) : 0.0f);
    t.curtainLength  = rng.range(1.8f, 3.6f) * sizeScale;

    // Flowering canopy blossoms (cherry/jacaranda/xeno-blossom trees!)
    if ((t.organKind == ORGAN_TWIG_SPRAY || t.organKind == ORGAN_CORAL_ANTLER) && rng.chance(0.42f)) {
        t.canopyBlossomDensity = rng.range(0.40f, 0.88f);
    }
    // Hanging 3D seed pods, glowing bio-lanterns, or conifer cones!
    if (t.organKind == ORGAN_PLEATED_CAP && rng.chance(0.72f)) {
        t.podDensity = rng.range(0.45f, 0.90f);
        t.podStyle = 1; // glowing ribbed bio-lantern!
    } else if (t.organKind == ORGAN_NEEDLE_BOUGH && rng.chance(0.60f)) {
        t.podDensity = rng.range(0.35f, 0.75f);
        t.podStyle = 2; // sculpted conifer cones!
    } else if (rng.chance(0.35f)) {
        t.podDensity = rng.range(0.30f, 0.70f);
        t.podStyle = (niche.exotic > 0.45f) ? 1 : 0; // hanging fluted seed-pod / fruit!
    }
    // Trunk shelf/bracket fungi on moist/old/exotic boles!
    if ((niche.moisture > 0.48f || niche.exotic > 0.45f) && rng.chance(0.48f)) {
        t.trunkBracketDensity = rng.range(0.35f, 0.88f);
    }

    // Procedurally synthesize a descriptive botanical name from the evolved trait combination!
    const char* pfx = (t.braidTwist > 0.5f) ? "Braided "
                    : (t.propRootDensity > 0.35f ? "Banyan "
                    : (t.windFlagStrength > 0.35f ? "Krummholz "
                    : (t.branchStrategy == BRANCH_TIERED_PAGODA ? "Pagoda "
                    : (t.branchStrategy == BRANCH_WEEPING_CURTAIN ? "Weeping "
                    : (t.branchStrategy == BRANCH_SYMPODIAL_FORK ? "Forked "
                    : (t.stemCount > 1 ? "Multi-Stem "
                    : (gnarlAxis > 0.65f ? "Gnarled " : "Spreading ")))))));
    const char* sfx = (t.organKind == ORGAN_NEEDLE_BOUGH) ? "Evergreen"
                    : (t.organKind == ORGAN_PINNATE_3D ? "Pinnate-Crown"
                    : (t.organKind == ORGAN_ARCHING_FROND ? (t.maxDepth > 1 ? "Dragon-Frond" : "Crown-Palm")
                    : (t.organKind == ORGAN_CORAL_ANTLER ? "Antler-Coral"
                    : (t.organKind == ORGAN_PLEATED_CAP ? (t.capDome < 0 ? "Goblet-Canopy" : "Pleated-Umbrella")
                                                        : (t.canopyBlossomDensity > 0.35f ? "Blossom-Tree" : "Broadleaf")))));
    t.label = std::string(pfx) + sfx;
    return t;
}

inline FlowerGenome evolve_flower_species(uint64_t seed, EcoNiche niche,
                                          int forceStyle = -1,
                                          int blossomSlot = 8, int leafSlot = 6,
                                          float biolum = 0.0f,
                                          int forceCorolla = -1) {
    SeedRng rng(seed);
    FlowerGenome f{};
    f.seed = seed;
    f.style = (forceStyle >= 0 && forceStyle <= 3)
            ? InflorescenceStyle(forceStyle)
            : InflorescenceStyle(rng.range_int(0, 3));
    if (forceCorolla >= 0 && forceCorolla <= 2) {
        f.corolla = CorollaShape(forceCorolla);
    } else {
        float cr = rng.next_f();
        if (f.style == INFL_PENDULOUS) f.corolla = (cr < 0.72f) ? COROLLA_TRUMPET_BELL : COROLLA_PETAL_WHORL;
        else if (cr < 0.56f)           f.corolla = COROLLA_PETAL_WHORL;
        else if (cr < 0.80f)           f.corolla = COROLLA_TRUMPET_BELL;
        else                           f.corolla = COROLLA_GLOBE_SPIKE;
    }
    f.blossomMatSlot = blossomSlot;
    f.leafMatSlot = leafSlot;
    f.biolumStrength = biolum;

    static const int kPetals[7] = {3, 4, 5, 6, 7, 8, 10};
    f.petalCount = kPetals[rng.range_int(0, 6)];
    f.petalWhorls = rng.chance(0.55f) ? 2 : 1;
    f.petalWidth = rng.range(0.28f, 0.82f);
    f.petalCurl = rng.range(0.12f, 0.48f);
    f.petalRuffle = rng.range(0.03f, 0.14f);
    f.stemsPerClump = rng.range_int(3, 5);
    f.stemArch = rng.range(0.12f, 0.42f) + niche.wind * 0.12f;

    switch (f.style) {
        case INFL_SOLITARY:
            f.stemHeight = rng.range(0.38f, 0.72f);
            f.blossomRadius = rng.range(0.085f, 0.155f);
            f.petalCupAngle = rng.range(-0.18f, 0.62f);
            f.blossomCount = 1;
            break;
        case INFL_UMBEL:
            f.stemHeight = rng.range(0.45f, 0.82f);
            f.blossomRadius = rng.range(0.065f, 0.115f);
            f.petalCupAngle = rng.range(0.10f, 0.52f);
            f.blossomCount = rng.range_int(3, 6);
            break;
        case INFL_RACEME:
            f.stemHeight = rng.range(0.62f, 1.08f);
            f.blossomRadius = rng.range(0.058f, 0.098f);
            f.petalCupAngle = rng.range(0.28f, 0.72f);
            f.blossomCount = rng.range_int(6, 9);
            break;
        case INFL_PENDULOUS:
            f.stemHeight = rng.range(0.52f, 0.90f);
            f.blossomRadius = rng.range(0.075f, 0.125f);
            f.petalCupAngle = rng.range(0.58f, 0.92f);
            f.blossomCount = rng.range_int(2, 4);
            break;
    }
    f.label = (f.corolla == COROLLA_TRUMPET_BELL) ? "3D Trumpet-Bell Bloom"
            : (f.corolla == COROLLA_GLOBE_SPIKE   ? "3D Starburst Globe" : "3D Sculpted Corolla");
    return f;
}

inline PlantGenome evolve_plant_species(uint64_t seed, EcoNiche niche,
                                        int forceHabit = -1,
                                        int matSlot = 7, int barkSlot = 4,
                                        float biolum = 0.0f,
                                        int accentSlot = 8) {
    SeedRng rng(seed);
    PlantGenome p{};
    p.seed = seed;
    p.habit = (forceHabit >= 0 && forceHabit <= 6)
            ? FloraHabit(forceHabit)
            : FloraHabit(rng.range_int(0, 6));
    p.matSlot = matSlot;
    p.barkMatSlot = barkSlot;
    p.accentMatSlot = accentSlot;
    p.biolumStrength = biolum;

    switch (p.habit) {
        case HABIT_WOOD_SHRUB:
            p.scale = rng.range(0.95f, 2.05f) * (0.75f + 0.35f * niche.moisture);
            p.elementCount = rng.range_int(5, 9);
            p.tiers = 2;
            p.spreadAngle = rng.range(0.45f, 1.05f);
            p.heightRatio = rng.range(0.55f, 1.15f);
            p.widthRatio = rng.range(0.55f, 0.95f);
            p.vFold = rng.range(0.18f, 0.34f);
            p.archCurve = rng.range(0.15f, 0.45f);
            p.twistRate = rng.range(0.12f, 0.42f) + niche.wind * 0.25f;
            p.accentDensity = rng.chance(0.58f) ? rng.range(0.40f, 0.90f) : 0.0f; // flowering / fruiting shrub!
            p.label = (p.accentDensity > 0.35f) ? "Flowering Woody Shrub" : "Branching Woody Shrub";
            break;
        case HABIT_KEELED_ROSETTE:
            p.label = "Keeled Arching Rosette";
            p.scale = rng.range(0.85f, 1.85f);
            p.elementCount = rng.range_int(8, 16);
            p.tiers = rng.range_int(2, 3);
            p.spreadAngle = rng.range(0.40f, 0.92f);
            p.heightRatio = rng.range(0.45f, 1.15f);
            p.widthRatio = rng.range(0.18f, 0.42f);
            p.vFold = rng.range(0.20f, 0.42f);
            p.archCurve = rng.range(0.28f, 0.82f);
            p.twistRate = rng.range(-0.35f, 0.35f);
            p.accentDensity = rng.chance(0.45f) ? rng.range(0.45f, 0.95f) : 0.0f; // central bromeliad/yucca bloom spire!
            break;
        case HABIT_XEROPHYTE:
            p.scale = rng.range(1.05f, 2.45f);
            p.elementCount = rng.range_int(2, 5);
            p.tiers = rng.range_int(0, 2);
            p.spreadAngle = rng.range(0.25f, 0.85f);
            p.heightRatio = rng.range(0.65f, 2.30f);
            p.widthRatio = rng.range(0.14f, 0.32f);
            p.ribCount = rng.range_int(6, 13);
            p.ribDepth = rng.range(0.10f, 0.20f);
            p.twistRate = rng.chance(0.48f) ? rng.range(0.6f, 2.4f) : rng.range(0.0f, 0.3f);
            p.segmentPinch = rng.chance(0.38f) ? rng.range(0.22f, 0.48f) : 0.0f;
            p.cladodeMode = rng.chance(0.38f) ? rng.range(0.60f, 1.0f) : 0.0f; // prickly-pear articulated paddles!
            p.accentDensity = rng.chance(0.48f) ? rng.range(0.40f, 0.85f) : 0.0f; // crown desert blooms/fruits!
            p.label = (p.cladodeMode > 0.5f) ? "Prickly-Cladode Succulent" : "Morpho Xerophyte";
            break;
        case HABIT_CORAL_FUNGAL:
            p.label = "Sculpted Fungal Coral";
            p.scale = rng.range(0.70f, 1.55f);
            p.elementCount = rng.range_int(4, 8);
            p.tiers = rng.range_int(1, 2);
            p.spreadAngle = rng.range(0.30f, 0.72f);
            p.heightRatio = rng.range(0.65f, 1.45f);
            p.widthRatio = rng.range(0.32f, 0.62f);
            p.capCup = rng.chance(0.46f) ? rng.range(-0.55f, -0.22f) : rng.range(0.25f, 0.65f);
            p.ruffleFreq = float(rng.range_int(5, 12));
            p.twistRate = rng.range(0.15f, 0.55f);
            p.accentDensity = rng.chance(0.50f) ? rng.range(0.40f, 0.90f) : 0.0f;
            break;
        case HABIT_CRYSTAL_GEODE:
            p.label = "Host-Rock Mineral Geode";
            p.scale = rng.range(1.05f, 2.15f);
            p.elementCount = rng.range_int(5, 9);
            p.tiers = 2;
            p.spreadAngle = rng.range(0.22f, 0.72f);
            p.heightRatio = rng.range(1.25f, 2.25f);
            p.widthRatio = rng.range(0.10f, 0.18f);
            p.ribCount = rng.range_int(5, 7);
            break;
        case HABIT_LOTUS_SUCCULENT:
            // Thick fleshy 3D overlapping lotus-rosette petals + optional blooming desert spire!
            p.label = "3D Lotus Succulent";
            p.scale = rng.range(0.75f, 1.55f);
            p.elementCount = rng.range_int(18, 28); // golden-angle fleshy petals!
            p.tiers = rng.range_int(2, 4);
            p.spreadAngle = rng.range(0.55f, 1.15f);
            p.heightRatio = rng.range(0.42f, 0.78f);
            p.widthRatio = rng.range(0.32f, 0.56f);
            p.vFold = rng.range(0.18f, 0.36f);
            p.archCurve = rng.range(0.10f, 0.34f);
            p.accentDensity = rng.chance(0.62f) ? rng.range(0.50f, 1.0f) : 0.0f;
            break;
        case HABIT_COMPOUND_FERN:
            // True 3D compound pinnate fern: arched 3D rachis + angled 3D leaflets + spiral fiddleheads!
            p.label = "3D Compound Pinnate Fern";
            p.scale = rng.range(1.05f, 1.95f);
            p.elementCount = rng.range_int(7, 11); // arched 3D rachises
            p.tiers = rng.range_int(7, 11);        // leaflet pairs per rachis!
            p.spreadAngle = rng.range(0.50f, 0.95f);
            p.heightRatio = rng.range(0.65f, 1.15f);
            p.widthRatio = rng.range(0.24f, 0.42f);
            p.vFold = rng.range(0.22f, 0.38f);
            p.archCurve = rng.range(0.45f, 0.85f);
            p.accentDensity = rng.chance(0.65f) ? rng.range(0.50f, 1.0f) : 0.0f; // coiled spiral fiddleheads!
            break;
    }
    return p;
}

// =============================================================================
// Complete Planet / Moon Generator — ANY uint64_t seed -> Coherent World!
// =============================================================================
inline PlanetGenome generate_planet_genome(uint64_t worldSeed, int forceArchetype = -1) {
    SeedRng rng(worldSeed);
    PlanetGenome p{};
    p.seed = worldSeed;
    p.archetype = (forceArchetype >= 0 && forceArchetype < WORLD_ARCHETYPE_COUNT)
                ? WorldArchetype(forceArchetype)
                : WorldArchetype(rng.range_int(0, WORLD_ARCHETYPE_COUNT - 1));

    // Procedural star-catalog name from seed
    static const char* kSyllA[12] = {"Aethel", "Vesper", "Kael", "Solis", "Nyx", "Thal",
                                     "Orin", "Calyx", "Valk", "Zephyr", "Erebus", "Lyra"};
    static const char* kSyllB[12] = {"ia", "os", "on", "ara", "is", "en",
                                     "ux", "or", "eth", "al", "um", "ix"};
    static const char* kRoman[6]  = {"I", "II", "III", "IV", "V", "VI"};
    p.name = std::string(kSyllA[rng.range_int(0, 11)]) + kSyllB[rng.range_int(0, 11)] + "-" + kRoman[rng.range_int(0, 5)];

    auto norm3 = [](float v[3]) {
        float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        if (l > 1e-6f) { v[0]/=l; v[1]/=l; v[2]/=l; }
    };

    if (p.archetype == WORLD_TERRESTRIAL_LUSH) {
        p.subtitle = "Temperate Alpine Valley & Forest";
        p.sunDir[0] = 0.72f; p.sunDir[1] = 0.34f; p.sunDir[2] = 0.60f; norm3(p.sunDir);
        p.sunColor[0] = 1.0f; p.sunColor[1] = 0.89f; p.sunColor[2] = 0.72f; p.sunIntensity = 4.2f;
        p.skyZenith[0] = 0.07f; p.skyZenith[1] = 0.24f; p.skyZenith[2] = 0.62f;
        p.skyHorizon[0]= 0.56f; p.skyHorizon[1]= 0.72f; p.skyHorizon[2]= 0.88f;
        p.fogColor[0]  = 0.48f; p.fogColor[1]  = 0.64f; p.fogColor[2]  = 0.84f;
        p.fogDensity = 0.0022f; p.atmoDensity = 1.0f; p.starVisibility = 0.0f;
        p.hasCompanion = true;
        p.companionDir[0] = -0.35f; p.companionDir[1] = 0.30f; p.companionDir[2] = -0.89f; norm3(p.companionDir);
        p.companionColor[0] = 0.86f; p.companionColor[1] = 0.84f; p.companionColor[2] = 0.80f; p.companionRadius = 0.048f;
        p.hasLiquid = true; p.liquidLevel = -1.8f;
        p.liquidColor[0] = 0.02f; p.liquidColor[1] = 0.13f; p.liquidColor[2] = 0.21f; p.liquidRough = 0.04f;
        p.terrainAmp = 24.0f; p.terrainFreq = 0.011f; p.ridgeWeight = 0.62f; p.craterWeight = 0.02f; p.rockSlopeThresh = 0.76f;

        p.surfaceMats[0] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_CRYSTAL, &p.matLabels[0]);
        p.surfaceMats[0].colA[0]=0.32f; p.surfaceMats[0].colA[1]=0.32f; p.surfaceMats[0].colA[2]=0.31f;
        p.surfaceMats[0].colB[0]=0.48f; p.surfaceMats[0].colB[1]=0.47f; p.surfaceMats[0].colB[2]=0.44f;
        p.surfaceMats[0].colC[0]=0.14f; p.surfaceMats[0].colC[1]=0.15f; p.surfaceMats[0].colC[2]=0.14f;
        p.surfaceMats[1] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_FRACTURE, &p.matLabels[1]);
        p.surfaceMats[1].colA[0]=0.26f; p.surfaceMats[1].colA[1]=0.27f; p.surfaceMats[1].colA[2]=0.28f;
        p.surfaceMats[1].colB[0]=0.40f; p.surfaceMats[1].colB[1]=0.39f; p.surfaceMats[1].colB[2]=0.36f;
        p.surfaceMats[1].colC[0]=0.18f; p.surfaceMats[1].colC[1]=0.25f; p.surfaceMats[1].colC[2]=0.11f; // mossy crevices!
        p.surfaceMats[2] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_ORGANIC, &p.matLabels[2]);
        // Natural temperate forest floor: dark earthy loam + deep olive-emerald meadow turf
        p.surfaceMats[2].colA[0]=0.17f; p.surfaceMats[2].colA[1]=0.13f; p.surfaceMats[2].colA[2]=0.08f;
        p.surfaceMats[2].colB[0]=0.25f; p.surfaceMats[2].colB[1]=0.20f; p.surfaceMats[2].colB[2]=0.12f;
        p.surfaceMats[2].colC[0]=0.13f; p.surfaceMats[2].colC[1]=0.24f; p.surfaceMats[2].colC[2]=0.07f;
        p.surfaceMats[2].veins[2] = 0.78f;
        p.surfaceMats[3] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_RIPPLED, &p.matLabels[3]);
        // Alpine gravel scree / dry highland grass transition
        p.surfaceMats[3].colA[0]=0.36f; p.surfaceMats[3].colA[1]=0.34f; p.surfaceMats[3].colA[2]=0.26f;
        p.surfaceMats[3].colB[0]=0.26f; p.surfaceMats[3].colB[1]=0.24f; p.surfaceMats[3].colB[2]=0.18f;
        p.surfaceMats[4] = generate_bark_or_wood_genome(rng.next_u64(), false, false, &p.matLabels[4]);
        p.surfaceMats[4].colA[0]=0.24f; p.surfaceMats[4].colA[1]=0.19f; p.surfaceMats[4].colA[2]=0.14f;
        p.surfaceMats[4].colB[0]=0.09f; p.surfaceMats[4].colB[1]=0.07f; p.surfaceMats[4].colB[2]=0.05f;
        p.surfaceMats[5] = generate_bark_or_wood_genome(rng.next_u64(), true,  false, &p.matLabels[5]);

        p.foliageMats[0] = generate_foliage_genome(rng.next_u64(), FFAM_BROADLEAF_SPRAY, false, &p.matLabels[6]);
        p.foliageMats[0].colBase[0]=0.09f; p.foliageMats[0].colBase[1]=0.21f; p.foliageMats[0].colBase[2]=0.05f;
        p.foliageMats[0].colTip[0] =0.22f; p.foliageMats[0].colTip[1] =0.35f; p.foliageMats[0].colTip[2] =0.08f;
        p.foliageMats[0].colVein[0]=0.28f; p.foliageMats[0].colVein[1]=0.39f; p.foliageMats[0].colVein[2]=0.10f;
        p.foliageMats[1] = generate_foliage_genome(rng.next_u64(), FFAM_PALM_FERN_FROND, false, &p.matLabels[7]);
        p.foliageMats[1].colBase[0]=0.08f; p.foliageMats[1].colBase[1]=0.20f; p.foliageMats[1].colBase[2]=0.05f;
        p.foliageMats[1].colTip[0] =0.18f; p.foliageMats[1].colTip[1] =0.33f; p.foliageMats[1].colTip[2] =0.08f;
        p.foliageMats[2] = generate_foliage_genome(rng.next_u64(), FFAM_FLOWER_BLOSSOM,  false, &p.matLabels[8]);
        // Warm golden alpine wildflowers (buttercups & mountain daisies)
        p.foliageMats[2].layout[0] = 6.0f; p.foliageMats[2].shape[0] = 0.56f;
        p.foliageMats[2].colBase[0]=0.94f; p.foliageMats[2].colBase[1]=0.74f; p.foliageMats[2].colBase[2]=0.14f;
        p.foliageMats[2].colTip[0] =0.99f; p.foliageMats[2].colTip[1] =0.92f; p.foliageMats[2].colTip[2] =0.52f;
        p.foliageMats[2].colVein[0]=0.72f; p.foliageMats[2].colVein[1]=0.38f; p.foliageMats[2].colVein[2]=0.06f;
        p.foliageMats[3] = generate_foliage_genome(rng.next_u64(), FFAM_CONIFER_NEEDLES, false, &p.matLabels[9]);
        p.foliageMats[3].colBase[0]=0.05f; p.foliageMats[3].colBase[1]=0.15f; p.foliageMats[3].colBase[2]=0.06f;
        p.foliageMats[3].colTip[0] =0.12f; p.foliageMats[3].colTip[1] =0.25f; p.foliageMats[3].colTip[2] =0.09f;

        // Evolve 4 distinct compositional tree species, 3 flower corolla types & 4 ground-flora species!
        EcoNiche niche{0.48f, 0.78f, 0.28f, 0.0f};
        p.trees.push_back(evolve_tree_species(rng.next_u64(), niche, ORGAN_NEEDLE_BOUGH, 4, 9, 0.0f, BRANCH_MONOPODIAL, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), niche, ORGAN_TWIG_SPRAY,   4, 6, 0.0f, BRANCH_SYMPODIAL_FORK, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.44f, 0.88f, 0.35f, 0.0f}, ORGAN_TWIG_SPRAY, 4, 6, 0.0f, BRANCH_WEEPING_CURTAIN, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.35f, 0.68f, 0.42f, 0.0f}, ORGAN_NEEDLE_BOUGH, 4, 9, 0.0f, BRANCH_TIERED_PAGODA, 8));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_UMBEL,    8, 6, 0.0f, COROLLA_PETAL_WHORL));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_RACEME,   8, 6, 0.0f, COROLLA_TRUMPET_BELL));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_SOLITARY, 8, 6, 0.0f, COROLLA_GLOBE_SPIKE));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_WOOD_SHRUB,     6, 4, 0.0f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_COMPOUND_FERN,  7, 4, 0.0f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_WOOD_SHRUB,     9, 4, 0.0f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_KEELED_ROSETTE, 7, 4, 0.0f, 8));
        p.floraDensity = 1.05f; p.boulderDensity = 0.88f;

    } else if (p.archetype == WORLD_ARID_MESA) {
        p.subtitle = "Red Sandstone Canyon & Desert Oasis";
        p.sunDir[0] = 0.74f; p.sunDir[1] = 0.30f; p.sunDir[2] = 0.60f; norm3(p.sunDir);
        p.sunColor[0] = 1.0f; p.sunColor[1] = 0.83f; p.sunColor[2] = 0.60f; p.sunIntensity = 4.3f;
        p.skyZenith[0] = 0.09f; p.skyZenith[1] = 0.28f; p.skyZenith[2] = 0.62f;
        p.skyHorizon[0]= 0.88f; p.skyHorizon[1]= 0.70f; p.skyHorizon[2]= 0.50f;
        p.fogColor[0]  = 0.80f; p.fogColor[1]  = 0.60f; p.fogColor[2]  = 0.44f;
        p.fogDensity = 0.0020f; p.atmoDensity = 1.0f; p.starVisibility = 0.0f;
        p.hasRings = true; p.ringTilt = 0.28f;
        p.ringColor[0] = 0.90f; p.ringColor[1] = 0.74f; p.ringColor[2] = 0.56f;
        p.hasLiquid = false;
        p.terrainAmp = 26.0f; p.terrainFreq = 0.010f; p.ridgeWeight = 0.38f; p.craterWeight = 0.08f;
        p.terraceSteps = 5.5f; p.rockSlopeThresh = 0.80f;

        p.surfaceMats[0] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_STRATIFIED, &p.matLabels[0]);
        p.surfaceMats[0].colA[0]=0.64f; p.surfaceMats[0].colA[1]=0.32f; p.surfaceMats[0].colA[2]=0.18f;
        p.surfaceMats[0].colB[0]=0.42f; p.surfaceMats[0].colB[1]=0.19f; p.surfaceMats[0].colB[2]=0.10f;
        p.surfaceMats[0].colC[0]=0.76f; p.surfaceMats[0].colC[1]=0.52f; p.surfaceMats[0].colC[2]=0.34f;
        p.surfaceMats[1] = generate_rock_mineral_genome(rng.next_u64(), MFAM_MINERAL_ORE,     &p.matLabels[1]);
        p.surfaceMats[1].colA[0]=0.38f; p.surfaceMats[1].colA[1]=0.24f; p.surfaceMats[1].colA[2]=0.16f;
        p.surfaceMats[1].colB[0]=0.52f; p.surfaceMats[1].colB[1]=0.32f; p.surfaceMats[1].colB[2]=0.20f;
        p.surfaceMats[1].colC[0]=0.16f; p.surfaceMats[1].colC[1]=0.62f; p.surfaceMats[1].colC[2]=0.52f; // natural malachite/turquoise
        p.surfaceMats[2] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_RIPPLED,    &p.matLabels[2]);
        p.surfaceMats[2].colA[0]=0.74f; p.surfaceMats[2].colA[1]=0.50f; p.surfaceMats[2].colA[2]=0.30f;
        p.surfaceMats[2].colB[0]=0.58f; p.surfaceMats[2].colB[1]=0.36f; p.surfaceMats[2].colB[2]=0.20f;
        p.surfaceMats[3] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_CRACKED,    &p.matLabels[3]);
        p.surfaceMats[3].colA[0]=0.60f; p.surfaceMats[3].colA[1]=0.36f; p.surfaceMats[3].colA[2]=0.22f;
        p.surfaceMats[4] = generate_bark_or_wood_genome(rng.next_u64(), false, false, &p.matLabels[4]);
        p.surfaceMats[4].colA[0]=0.34f; p.surfaceMats[4].colA[1]=0.26f; p.surfaceMats[4].colA[2]=0.19f;
        p.surfaceMats[5] = generate_bark_or_wood_genome(rng.next_u64(), true,  false, &p.matLabels[5]);

        p.foliageMats[0] = generate_foliage_genome(rng.next_u64(), FFAM_BROADLEAF_SPRAY, false, &p.matLabels[6]);
        // Sun-baked olive/sage acacia canopy!
        p.foliageMats[0].colBase[0]=0.16f; p.foliageMats[0].colBase[1]=0.24f; p.foliageMats[0].colBase[2]=0.08f;
        p.foliageMats[0].colTip[0] =0.32f; p.foliageMats[0].colTip[1] =0.38f; p.foliageMats[0].colTip[2] =0.13f;
        p.foliageMats[1] = generate_foliage_genome(rng.next_u64(), FFAM_SUCCULENT_RIB,   false, &p.matLabels[7]);
        p.foliageMats[1].flags &= ~2u; // ribbed saguaro skin (not mineral crystal!)
        p.foliageMats[1].colBase[0]=0.16f; p.foliageMats[1].colBase[1]=0.28f; p.foliageMats[1].colBase[2]=0.13f;
        p.foliageMats[1].colTip[0] =0.26f; p.foliageMats[1].colTip[1] =0.38f; p.foliageMats[1].colTip[2] =0.19f;
        p.foliageMats[2] = generate_foliage_genome(rng.next_u64(), FFAM_FLOWER_BLOSSOM,  false, &p.matLabels[8]);
        p.foliageMats[2].colBase[0]=0.92f; p.foliageMats[2].colBase[1]=0.36f; p.foliageMats[2].colBase[2]=0.10f;
        p.foliageMats[2].colTip[0] =0.98f; p.foliageMats[2].colTip[1] =0.74f; p.foliageMats[2].colTip[2] =0.16f;
        p.foliageMats[3] = generate_foliage_genome(rng.next_u64(), FFAM_PALM_FERN_FROND, false, &p.matLabels[9]);

        // Evolve 3 varied arid tree species (tiered umbrella acacia, dichotomous 3D pinnate dragon-tree, wind-swept scrub!) + lotus succulents & xerophytes!
        EcoNiche niche{0.90f, 0.16f, 0.42f, 0.0f};
        p.trees.push_back(evolve_tree_species(rng.next_u64(), niche, ORGAN_TWIG_SPRAY,  4, 6, 0.0f, BRANCH_TIERED_PAGODA, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.95f, 0.10f, 0.25f, 0.0f}, ORGAN_PINNATE_3D, 4, 9, 0.0f, BRANCH_SYMPODIAL_FORK, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.88f, 0.20f, 0.65f, 0.0f}, ORGAN_TWIG_SPRAY,  4, 6, 0.0f, BRANCH_SYMPODIAL_FORK, 8));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_SOLITARY, 8, 6, 0.0f, COROLLA_PETAL_WHORL));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_UMBEL,    8, 6, 0.0f, COROLLA_GLOBE_SPIKE));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_XEROPHYTE,       7, 4, 0.0f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_LOTUS_SUCCULENT, 7, 4, 0.0f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_WOOD_SHRUB,      6, 4, 0.0f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_XEROPHYTE,       7, 4, 0.0f, 8));
        p.floraDensity = 0.80f; p.boulderDensity = 1.15f;

    } else if (p.archetype == WORLD_XENO_BIOLUM) {
        p.subtitle = "Bioluminescent Twilight Xeno-Moon";
        p.sunDir[0] = -0.52f; p.sunDir[1] = 0.30f; p.sunDir[2] = 0.80f; norm3(p.sunDir);
        p.sunColor[0] = 0.74f; p.sunColor[1] = 0.84f; p.sunColor[2] = 1.0f; p.sunIntensity = 2.8f;
        p.skyZenith[0] = 0.02f; p.skyZenith[1] = 0.05f; p.skyZenith[2] = 0.16f;
        p.skyHorizon[0]= 0.15f; p.skyHorizon[1]= 0.22f; p.skyHorizon[2]= 0.40f;
        p.fogColor[0]  = 0.10f; p.fogColor[1]  = 0.16f; p.fogColor[2]  = 0.32f;
        p.fogDensity = 0.0032f; p.atmoDensity = 0.90f; p.starVisibility = 0.88f;
        p.hasRings = true; p.ringTilt = -0.36f;
        p.ringColor[0] = 0.56f; p.ringColor[1] = 0.80f; p.ringColor[2] = 0.94f;
        p.hasCompanion = true;
        p.companionDir[0] = 0.18f; p.companionDir[1] = 0.26f; p.companionDir[2] = -0.95f; norm3(p.companionDir);
        p.companionColor[0] = 0.42f; p.companionColor[1] = 0.62f; p.companionColor[2] = 0.92f; p.companionRadius = 0.13f;
        p.hasLiquid = true; p.liquidLevel = -1.8f;
        p.liquidColor[0] = 0.03f; p.liquidColor[1] = 0.20f; p.liquidColor[2] = 0.28f; p.liquidEmissive = 0.12f; p.liquidRough = 0.04f;
        p.terrainAmp = 22.0f; p.terrainFreq = 0.012f; p.ridgeWeight = 0.52f; p.craterWeight = 0.18f; p.rockSlopeThresh = 0.76f;

        p.surfaceMats[0] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_FRACTURE, &p.matLabels[0]);
        p.surfaceMats[0].colA[0]=0.15f; p.surfaceMats[0].colA[1]=0.16f; p.surfaceMats[0].colA[2]=0.22f;
        p.surfaceMats[0].colB[0]=0.24f; p.surfaceMats[0].colB[1]=0.24f; p.surfaceMats[0].colB[2]=0.32f;
        p.surfaceMats[1] = generate_rock_mineral_genome(rng.next_u64(), MFAM_MINERAL_ORE,   &p.matLabels[1]);
        p.surfaceMats[1].colA[0]=0.16f; p.surfaceMats[1].colA[1]=0.15f; p.surfaceMats[1].colA[2]=0.22f;
        p.surfaceMats[1].colC[0]=0.14f; p.surfaceMats[1].colC[1]=0.88f; p.surfaceMats[1].colC[2]=0.96f;
        p.surfaceMats[1].colC[3]=0.88f; p.surfaceMats[1].flags = 3u;
        p.surfaceMats[2] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_ORGANIC,  &p.matLabels[2]);
        p.surfaceMats[2].colA[0]=0.11f; p.surfaceMats[2].colA[1]=0.10f; p.surfaceMats[2].colA[2]=0.17f;
        p.surfaceMats[2].colB[0]=0.16f; p.surfaceMats[2].colB[1]=0.14f; p.surfaceMats[2].colB[2]=0.24f;
        p.surfaceMats[2].colC[0]=0.08f; p.surfaceMats[2].colC[1]=0.42f; p.surfaceMats[2].colC[2]=0.48f;
        p.surfaceMats[2].veins[2] = 0.66f; p.surfaceMats[2].flags = 1u;
        p.surfaceMats[3] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_CRACKED,  &p.matLabels[3]);
        p.surfaceMats[3].colA[0]=0.18f; p.surfaceMats[3].colA[1]=0.16f; p.surfaceMats[3].colA[2]=0.26f;
        p.surfaceMats[4] = generate_bark_or_wood_genome(rng.next_u64(), false, true, &p.matLabels[4]);
        p.surfaceMats[4].colA[0]=0.16f; p.surfaceMats[4].colA[1]=0.17f; p.surfaceMats[4].colA[2]=0.25f;
        p.surfaceMats[4].colC[0]=0.12f; p.surfaceMats[4].colC[1]=0.78f; p.surfaceMats[4].colC[2]=0.86f;
        p.surfaceMats[4].flags = 1u;
        p.surfaceMats[5] = generate_bark_or_wood_genome(rng.next_u64(), true,  true, &p.matLabels[5]);

        p.foliageMats[0] = generate_foliage_genome(rng.next_u64(), FFAM_MUSHROOM_CAP,    true, &p.matLabels[6]);
        p.foliageMats[0].colBase[0]=0.22f; p.foliageMats[0].colBase[1]=0.10f; p.foliageMats[0].colBase[2]=0.44f;
        p.foliageMats[0].colTip[0] =0.12f; p.foliageMats[0].colTip[1] =0.48f; p.foliageMats[0].colTip[2] =0.68f;
        p.foliageMats[0].colVein[0]=0.18f; p.foliageMats[0].colVein[1]=0.96f; p.foliageMats[0].colVein[2]=0.98f;
        p.foliageMats[0].colVein[3]=0.95f; p.foliageMats[0].flags = 1u;
        p.foliageMats[1] = generate_foliage_genome(rng.next_u64(), FFAM_PALM_FERN_FROND, true, &p.matLabels[7]);
        p.foliageMats[1].colBase[0]=0.10f; p.foliageMats[1].colBase[1]=0.32f; p.foliageMats[1].colBase[2]=0.42f;
        p.foliageMats[1].colTip[0] =0.22f; p.foliageMats[1].colTip[1] =0.72f; p.foliageMats[1].colTip[2] =0.76f;
        p.foliageMats[2] = generate_foliage_genome(rng.next_u64(), FFAM_FLOWER_BLOSSOM,  true, &p.matLabels[8]);
        p.foliageMats[2].colBase[0]=0.88f; p.foliageMats[2].colBase[1]=0.18f; p.foliageMats[2].colBase[2]=0.68f;
        p.foliageMats[2].colVein[0]=0.24f; p.foliageMats[2].colVein[1]=0.98f; p.foliageMats[2].colVein[2]=0.92f;
        p.foliageMats[2].colVein[3]=0.95f; p.foliageMats[2].flags = 1u;
        p.foliageMats[3] = generate_foliage_genome(rng.next_u64(), FFAM_SUCCULENT_RIB,   true, &p.matLabels[9]);
        p.foliageMats[3].colBase[0]=0.20f; p.foliageMats[3].colBase[1]=0.66f; p.foliageMats[3].colBase[2]=0.94f;
        p.foliageMats[3].colTip[0] =0.58f; p.foliageMats[3].colTip[1] =0.42f; p.foliageMats[3].colTip[2] =0.96f;
        p.foliageMats[3].flags = 3u;

        // Evolve 4 alien twilight xeno-tree forms (goblet canopies + hanging lanterns, dichotomous coral-antlers, 3D pinnate xeno-fronds!)
        EcoNiche niche{0.45f, 0.82f, 0.25f, 1.0f};
        p.trees.push_back(evolve_tree_species(rng.next_u64(), niche, ORGAN_PLEATED_CAP,   4, 6, 0.85f, BRANCH_SYMPODIAL_FORK, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), niche, ORGAN_CORAL_ANTLER,  4, 6, 0.82f, BRANCH_SYMPODIAL_FORK, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.50f, 0.90f, 0.35f, 1.0f}, ORGAN_PINNATE_3D, 4, 7, 0.50f, BRANCH_MONOPODIAL, 8));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_PENDULOUS, 8, 7, 0.92f, COROLLA_TRUMPET_BELL));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_RACEME,    8, 7, 0.78f, COROLLA_GLOBE_SPIKE));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_CORAL_FUNGAL,    6, 4, 0.88f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_COMPOUND_FERN,   7, 4, 0.55f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_CRYSTAL_GEODE,   9, 4, 0.65f, 8));
        p.floraDensity = 1.0f; p.boulderDensity = 1.0f;

    } else if (p.archetype == WORLD_CRYO_FROST) {
        p.subtitle = "Cryogenic Glacier & Frost-Taiga World";
        p.sunDir[0] = 0.68f; p.sunDir[1] = 0.28f; p.sunDir[2] = 0.68f; norm3(p.sunDir);
        p.sunColor[0] = 1.0f; p.sunColor[1] = 0.95f; p.sunColor[2] = 0.92f; p.sunIntensity = 3.9f;
        p.skyZenith[0] = 0.08f; p.skyZenith[1] = 0.24f; p.skyZenith[2] = 0.56f;
        p.skyHorizon[0]= 0.64f; p.skyHorizon[1]= 0.78f; p.skyHorizon[2]= 0.92f;
        p.fogColor[0]  = 0.60f; p.fogColor[1]  = 0.75f; p.fogColor[2]  = 0.90f;
        p.fogDensity = 0.0022f; p.atmoDensity = 1.0f; p.starVisibility = 0.08f;
        p.hasCompanion = true;
        p.companionDir[0] = -0.34f; p.companionDir[1] = 0.28f; p.companionDir[2] = -0.90f; norm3(p.companionDir);
        p.companionColor[0] = 0.72f; p.companionColor[1] = 0.84f; p.companionColor[2] = 0.95f; p.companionRadius = 0.085f;
        p.hasLiquid = true; p.liquidLevel = -1.9f;
        p.liquidColor[0] = 0.03f; p.liquidColor[1] = 0.16f; p.liquidColor[2] = 0.28f; p.liquidRough = 0.04f;
        p.terrainAmp = 24.0f; p.terrainFreq = 0.011f; p.ridgeWeight = 0.66f; p.craterWeight = 0.08f; p.rockSlopeThresh = 0.76f;

        p.surfaceMats[0] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_CRYSTAL, &p.matLabels[0]);
        p.surfaceMats[0].colA[0]=0.26f; p.surfaceMats[0].colA[1]=0.31f; p.surfaceMats[0].colA[2]=0.38f;
        p.surfaceMats[0].colB[0]=0.42f; p.surfaceMats[0].colB[1]=0.47f; p.surfaceMats[0].colB[2]=0.54f;
        p.surfaceMats[1] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_ICE_FROST,    &p.matLabels[1]);
        p.surfaceMats[2] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_ICE_FROST,    &p.matLabels[2]);
        p.surfaceMats[2].colA[0]=0.84f; p.surfaceMats[2].colA[1]=0.90f; p.surfaceMats[2].colA[2]=0.96f;
        p.surfaceMats[2].colB[0]=0.62f; p.surfaceMats[2].colB[1]=0.76f; p.surfaceMats[2].colB[2]=0.88f;
        p.surfaceMats[3] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_CRACKED, &p.matLabels[3]);
        p.surfaceMats[3].colA[0]=0.42f; p.surfaceMats[3].colA[1]=0.56f; p.surfaceMats[3].colA[2]=0.70f;
        p.surfaceMats[4] = generate_bark_or_wood_genome(rng.next_u64(), false, false, &p.matLabels[4]);
        p.surfaceMats[4].colA[0]=0.22f; p.surfaceMats[4].colA[1]=0.19f; p.surfaceMats[4].colA[2]=0.17f;
        p.surfaceMats[5] = generate_bark_or_wood_genome(rng.next_u64(), true,  false, &p.matLabels[5]);

        p.foliageMats[0] = generate_foliage_genome(rng.next_u64(), FFAM_CONIFER_NEEDLES, false, &p.matLabels[6]);
        p.foliageMats[0].colBase[0]=0.07f; p.foliageMats[0].colBase[1]=0.19f; p.foliageMats[0].colBase[2]=0.18f;
        p.foliageMats[0].colTip[0] =0.72f; p.foliageMats[0].colTip[1] =0.84f; p.foliageMats[0].colTip[2] =0.92f;
        p.foliageMats[1] = generate_foliage_genome(rng.next_u64(), FFAM_SUCCULENT_RIB,   true,  &p.matLabels[7]);
        p.foliageMats[1].colBase[0]=0.32f; p.foliageMats[1].colBase[1]=0.68f; p.foliageMats[1].colBase[2]=0.92f;
        p.foliageMats[1].colTip[0] =0.76f; p.foliageMats[1].colTip[1] =0.90f; p.foliageMats[1].colTip[2] =0.98f;
        p.foliageMats[1].flags = 2u; // glossy striated glacial crystal!
        p.foliageMats[2] = generate_foliage_genome(rng.next_u64(), FFAM_FLOWER_BLOSSOM,  false, &p.matLabels[8]);
        p.foliageMats[2].colBase[0]=0.58f; p.foliageMats[2].colBase[1]=0.84f; p.foliageMats[2].colBase[2]=0.98f;
        p.foliageMats[2].colVein[0]=0.95f; p.foliageMats[2].colVein[1]=0.84f; p.foliageMats[2].colVein[2]=0.28f;
        p.foliageMats[3] = generate_foliage_genome(rng.next_u64(), FFAM_BROADLEAF_SPRAY, false, &p.matLabels[9]);

        // Evolve 3 distinct frost-taiga trees (pagoda frost-cedar, wind-flagged krummholz spruce, weeping snow-birch) + arctic shrubs!
        EcoNiche niche{0.08f, 0.45f, 0.65f, 0.0f};
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.06f, 0.45f, 0.30f, 0.0f}, ORGAN_NEEDLE_BOUGH, 4, 6, 0.0f, BRANCH_TIERED_PAGODA, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.10f, 0.35f, 0.90f, 0.0f}, ORGAN_NEEDLE_BOUGH, 4, 6, 0.0f, BRANCH_MONOPODIAL, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.12f, 0.50f, 0.55f, 0.0f}, ORGAN_TWIG_SPRAY,   4, 9, 0.0f, BRANCH_WEEPING_CURTAIN, 8));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_PENDULOUS, 8, 6, 0.08f, COROLLA_TRUMPET_BELL));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_WOOD_SHRUB,    6, 4, 0.0f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_CRYSTAL_GEODE, 7, 4, 0.14f, 8));
        p.floraDensity = 0.72f; p.boulderDensity = 1.05f;

    } else if (p.archetype == WORLD_VOLCANIC_SULFUR) {
        p.subtitle = "Tectonic Basalt & Pyrite Lava Moon";
        p.sunDir[0] = 0.68f; p.sunDir[1] = 0.28f; p.sunDir[2] = 0.68f; norm3(p.sunDir);
        p.sunColor[0] = 1.0f; p.sunColor[1] = 0.64f; p.sunColor[2] = 0.34f; p.sunIntensity = 3.6f;
        p.skyZenith[0] = 0.09f; p.skyZenith[1] = 0.04f; p.skyZenith[2] = 0.04f;
        p.skyHorizon[0]= 0.62f; p.skyHorizon[1]= 0.24f; p.skyHorizon[2]= 0.09f;
        p.fogColor[0]  = 0.44f; p.fogColor[1]  = 0.18f; p.fogColor[2]  = 0.08f;
        p.fogDensity = 0.0028f; p.atmoDensity = 0.95f; p.starVisibility = 0.18f;
        p.hasLiquid = true; p.liquidLevel = -1.6f;
        p.liquidColor[0] = 1.0f; p.liquidColor[1] = 0.30f; p.liquidColor[2] = 0.03f;
        p.liquidEmissive = 2.9f; p.liquidRough = 0.28f;
        p.terrainAmp = 25.0f; p.terrainFreq = 0.012f; p.ridgeWeight = 0.66f; p.craterWeight = 0.36f; p.rockSlopeThresh = 0.74f;

        p.surfaceMats[0] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_FRACTURE, &p.matLabels[0]);
        p.surfaceMats[0].colA[0]=0.15f; p.surfaceMats[0].colA[1]=0.14f; p.surfaceMats[0].colA[2]=0.15f;
        p.surfaceMats[0].colB[0]=0.26f; p.surfaceMats[0].colB[1]=0.23f; p.surfaceMats[0].colB[2]=0.21f;
        p.surfaceMats[1] = generate_rock_mineral_genome(rng.next_u64(), MFAM_MINERAL_ORE,   &p.matLabels[1]);
        p.surfaceMats[1].colA[0]=0.16f; p.surfaceMats[1].colA[1]=0.15f; p.surfaceMats[1].colA[2]=0.15f;
        p.surfaceMats[1].colC[0]=0.96f; p.surfaceMats[1].colC[1]=0.68f; p.surfaceMats[1].colC[2]=0.12f;
        p.surfaceMats[1].colC[3]=0.70f; p.surfaceMats[1].pbr[3]=0.92f; p.surfaceMats[1].flags = 3u;
        p.surfaceMats[2] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_RIPPLED,  &p.matLabels[2]);
        p.surfaceMats[2].colA[0]=0.18f; p.surfaceMats[2].colA[1]=0.16f; p.surfaceMats[2].colA[2]=0.15f;
        p.surfaceMats[2].colB[0]=0.28f; p.surfaceMats[2].colB[1]=0.22f; p.surfaceMats[2].colB[2]=0.18f;
        p.surfaceMats[3] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_CRACKED,  &p.matLabels[3]);
        p.surfaceMats[3].colA[0]=0.56f; p.surfaceMats[3].colA[1]=0.46f; p.surfaceMats[3].colA[2]=0.14f;
        p.surfaceMats[4] = generate_bark_or_wood_genome(rng.next_u64(), false, false, &p.matLabels[4]);
        p.surfaceMats[4].colA[0]=0.16f; p.surfaceMats[4].colA[1]=0.13f; p.surfaceMats[4].colA[2]=0.12f;
        p.surfaceMats[5] = generate_bark_or_wood_genome(rng.next_u64(), true,  false, &p.matLabels[5]);

        p.foliageMats[0] = generate_foliage_genome(rng.next_u64(), FFAM_SUCCULENT_RIB,   true, &p.matLabels[6]);
        p.foliageMats[0].colBase[0]=0.86f; p.foliageMats[0].colBase[1]=0.48f; p.foliageMats[0].colBase[2]=0.08f;
        p.foliageMats[0].colTip[0] =1.0f;  p.foliageMats[0].colTip[1] =0.76f; p.foliageMats[0].colTip[2] =0.18f;
        p.foliageMats[0].colVein[0]=1.0f;  p.foliageMats[0].colVein[1]=0.38f; p.foliageMats[0].colVein[2]=0.05f;
        p.foliageMats[0].flags = 3u; // glowing sulfur/amber crystal prisms!
        p.foliageMats[1] = generate_foliage_genome(rng.next_u64(), FFAM_BROADLEAF_SPRAY, false, &p.matLabels[7]);
        // Scorched volcanic autumn/ember-ash foliage on gnarled trees!
        p.foliageMats[1].colBase[0]=0.26f; p.foliageMats[1].colBase[1]=0.11f; p.foliageMats[1].colBase[2]=0.06f;
        p.foliageMats[1].colTip[0] =0.58f; p.foliageMats[1].colTip[1] =0.24f; p.foliageMats[1].colTip[2] =0.07f;
        p.foliageMats[1].colVein[0]=0.86f; p.foliageMats[1].colVein[1]=0.36f; p.foliageMats[1].colVein[2]=0.08f;
        p.foliageMats[2] = generate_foliage_genome(rng.next_u64(), FFAM_FLOWER_BLOSSOM,  true, &p.matLabels[8]);
        p.foliageMats[2].colBase[0]=0.96f; p.foliageMats[2].colBase[1]=0.28f; p.foliageMats[2].colBase[2]=0.04f;
        p.foliageMats[3] = generate_foliage_genome(rng.next_u64(), FFAM_MUSHROOM_CAP,    true, &p.matLabels[9]);
        p.foliageMats[3].colBase[0]=0.22f; p.foliageMats[3].colBase[1]=0.12f; p.foliageMats[3].colBase[2]=0.10f;
        p.foliageMats[3].colTip[0] =0.46f; p.foliageMats[3].colTip[1] =0.20f; p.foliageMats[3].colTip[2] =0.10f;

        // Evolve wind-blasted gnarled volcanic trees, dichotomous ember-coral flora, scorched scrub & sulfur geodes!
        EcoNiche niche{0.96f, 0.12f, 0.72f, 0.45f};
        p.trees.push_back(evolve_tree_species(rng.next_u64(), niche, ORGAN_TWIG_SPRAY,   4, 7, 0.15f, BRANCH_SYMPODIAL_FORK, 8));
        p.trees.push_back(evolve_tree_species(rng.next_u64(), {0.98f, 0.08f, 0.88f, 0.65f}, ORGAN_CORAL_ANTLER, 4, 9, 0.55f, BRANCH_SYMPODIAL_FORK, 8));
        p.flowers.push_back(evolve_flower_species(rng.next_u64(), niche, INFL_SOLITARY, 8, 7, 0.55f, COROLLA_TRUMPET_BELL));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_WOOD_SHRUB,    7, 4, 0.15f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_CRYSTAL_GEODE, 6, 4, 0.55f, 8));
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_CORAL_FUNGAL,  9, 4, 0.65f, 8));
        p.floraDensity = 0.44f; p.boulderDensity = 1.40f;

    } else {
        // WORLD_AIRLESS_MOON: Cratered regolith, metallic iron-nickel meteorites, smoky quartz crystals, black starry sky
        p.subtitle = "Airless Cratered Regolith & Ore Moon";
        p.sunDir[0] = 0.78f; p.sunDir[1] = 0.28f; p.sunDir[2] = 0.56f; norm3(p.sunDir);
        p.sunColor[0] = 1.0f; p.sunColor[1] = 0.98f; p.sunColor[2] = 0.94f; p.sunIntensity = 4.2f;
        p.skyZenith[0] = 0.002f; p.skyZenith[1] = 0.003f; p.skyZenith[2] = 0.006f;
        p.skyHorizon[0]= 0.005f; p.skyHorizon[1]= 0.006f; p.skyHorizon[2]= 0.010f;
        p.fogColor[0]  = 0.005f; p.fogColor[1]  = 0.006f; p.fogColor[2]  = 0.010f;
        p.fogDensity = 0.0f; p.atmoDensity = 0.0f; p.starVisibility = 1.0f;
        p.hasRings = true; p.ringTilt = 0.22f;
        p.ringColor[0] = 0.84f; p.ringColor[1] = 0.80f; p.ringColor[2] = 0.74f;
        p.hasCompanion = true;
        p.companionDir[0] = -0.24f; p.companionDir[1] = 0.26f; p.companionDir[2] = -0.94f; norm3(p.companionDir);
        p.companionColor[0] = 0.26f; p.companionColor[1] = 0.52f; p.companionColor[2] = 0.86f; p.companionRadius = 0.14f;
        p.hasLiquid = false;
        p.terrainAmp = 18.0f; p.terrainFreq = 0.013f; p.ridgeWeight = 0.30f; p.craterWeight = 0.98f; p.rockSlopeThresh = 0.82f;

        p.surfaceMats[0] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_FRACTURE, &p.matLabels[0]);
        p.surfaceMats[0].colA[0]=0.30f; p.surfaceMats[0].colA[1]=0.30f; p.surfaceMats[0].colA[2]=0.31f;
        p.surfaceMats[0].colB[0]=0.44f; p.surfaceMats[0].colB[1]=0.43f; p.surfaceMats[0].colB[2]=0.42f;
        p.surfaceMats[1] = generate_rock_mineral_genome(rng.next_u64(), MFAM_MINERAL_ORE,   &p.matLabels[1]);
        p.surfaceMats[1].colA[0]=0.24f; p.surfaceMats[1].colA[1]=0.24f; p.surfaceMats[1].colA[2]=0.26f;
        p.surfaceMats[1].colC[0]=0.82f; p.surfaceMats[1].colC[1]=0.74f; p.surfaceMats[1].colC[2]=0.56f;
        p.surfaceMats[1].pbr[3]=0.94f;
        p.surfaceMats[2] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_RIPPLED,  &p.matLabels[2]);
        p.surfaceMats[2].colA[0]=0.40f; p.surfaceMats[2].colA[1]=0.39f; p.surfaceMats[2].colA[2]=0.38f;
        p.surfaceMats[2].colB[0]=0.28f; p.surfaceMats[2].colB[1]=0.27f; p.surfaceMats[2].colB[2]=0.27f;
        p.surfaceMats[3] = generate_soil_dirt_genome(rng.next_u64(),    MFAM_SOIL_CRACKED,  &p.matLabels[3]);
        p.surfaceMats[3].colA[0]=0.50f; p.surfaceMats[3].colA[1]=0.49f; p.surfaceMats[3].colA[2]=0.47f;
        p.surfaceMats[4] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_CRYSTAL,  &p.matLabels[4]);
        p.surfaceMats[5] = generate_rock_mineral_genome(rng.next_u64(), MFAM_ROCK_STRATIFIED,&p.matLabels[5]);

        p.foliageMats[0] = generate_foliage_genome(rng.next_u64(), FFAM_SUCCULENT_RIB, true, &p.matLabels[6]);
        p.foliageMats[0].colBase[0]=0.36f; p.foliageMats[0].colBase[1]=0.42f; p.foliageMats[0].colBase[2]=0.50f;
        p.foliageMats[0].colTip[0] =0.72f; p.foliageMats[0].colTip[1] =0.76f; p.foliageMats[0].colTip[2] =0.84f;
        p.foliageMats[0].flags = 2u; // smoky lunar quartz crystal!
        p.foliageMats[1] = p.foliageMats[0]; p.matLabels[7] = "Quartz Prism";
        p.foliageMats[2] = p.foliageMats[0]; p.matLabels[8] = "Mineral Shard";
        p.foliageMats[3] = p.foliageMats[0]; p.matLabels[9] = "Ore Crystal";

        EcoNiche niche{0.0f, 0.0f, 0.0f, 0.2f};
        p.plants.push_back(evolve_plant_species(rng.next_u64(), niche, HABIT_CRYSTAL_GEODE, 6, 0, 0.04f));
        p.floraDensity = 0.20f; p.boulderDensity = 1.65f;
    }

    return p;
}

} // namespace univ
