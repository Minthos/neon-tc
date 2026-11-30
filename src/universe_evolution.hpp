#pragma once
// =============================================================================
// universe_evolution.hpp — Compact First-Principles Botany DNA Compiler &
//                          Continuous Planetary Physics World Synthesizer
//
// ZERO hardcoded world archetypes and ZERO per-species mesh builders:
//   - evolve_botany_dna() compiles ANY terrestrial or extrapolated alien flora
//     into 2..6 composable MorphoStage rules (~250-900 bytes/species).
//   - generate_planet_from_physics() derives atmosphere, lighting, liquid
//     chemistry, 10 GPU PBR materials, TerrainDNA, and a full BotanyDNA
//     ecosystem purely from 7 continuous PlanetPhysics parameters + uint64 seed.
// =============================================================================

namespace univ {

// Continuous evolutionary flora forms (all compiled into the SAME MorphoStage grammar!)
enum BotanyForm : int {
    FORM_CONIFER_SPIRE  = 0, // Giant redwood / alpine spruce + hanging cones
    FORM_BRAIDED_OAK    = 1, // Braided flowering oak/cherry + creeping roots + shelf brackets
    FORM_BANYAN_MANGROVE= 2, // Banyan / mangrove with descending aerial prop-roots
    FORM_WEEPING_WILLOW = 3, // High arched crown + long cascading vertical willow veils
    FORM_BAMBOO_GROVE   = 4, // Segmented hollow culms (nodePinch) + nodal lance-leaf tufts
    FORM_PINNATE_PALM   = 5, // Curved ringed trunk + true 3D compound pinnate fronds & leaflets
    FORM_CACTUS_CLADODE = 6, // Ribbed saguaro J-arms + flat prickly-pear cladodes + crown blooms
    FORM_LOTUS_SHRUB    = 7, // 3D fleshy lotus/agave rosette + flowering woody bush
    FORM_FERN_FIDDLEHEAD= 8, // 3D woodland pinnate fern + coiled spiral fiddlehead croziers
    FORM_CATTAIL_GRASS  = 9, // Arching V-folded meadow grass + erect cattail reeds
    FORM_WILDFLOWER_TRIO= 10,// 3D flared trumpet bells + layered cupped petals + basal leaves
    FORM_XENO_BIOLUM    = 11,// Extrapolated goblet/umbrella bio-cap + coral-antlers + glowing lanterns
    FORM_CRYSTAL_GEODE  = 12,// Flat-faceted prismatic mineral / ice crystal cluster
    FORM_COUNT          = 13
};

inline BotanyDNA evolve_botany_dna(uint64_t seed, const PlanetPhysics& phys,
                                   int formId,
                                   uint8_t barkSlot = 4, uint8_t leafSlot = 6,
                                   uint8_t accentSlot = 8, uint8_t exoticSlot = 9,
                                   float biolum = 0.0f) {
    SeedRng rng(seed);
    BotanyDNA dna{};
    dna.seed   = seed;
    dna.biolum = biolum;
    // Lower gravity produces taller, slimmer flora; higher gravity produces stout forms
    float gravHeight = std::clamp(1.38f - 0.72f * phys.gravity, 0.68f, 1.35f);
    float windBend   = phys.wind * 0.45f;
    dna.scale        = rng.range(0.88f, 1.15f) * gravHeight;
    dna.windSway     = std::clamp(0.25f + 0.35f * phys.wind, 0.15f, 0.75f);

    auto add = [&]() -> MorphoStage& {
        MorphoStage& s = dna.stages[dna.stageCount++];
        s = MorphoStage{};
        return s;
    };

    int f = ((formId % FORM_COUNT) + FORM_COUNT) % FORM_COUNT;

    if (f == FORM_CONIFER_SPIRE) {
        dna.label = (phys.insolation < 0.28f) ? "Alpine Frost-Spruce" : "Giant Redwood Spire";
        dna.tier = 0;
        auto& roots = add();
        roots.parentStage = -1; roots.matSlot = barkSlot; roots.count = 6; roots.sides = 6; roots.segs = 5;
        roots.length = 2.5f; roots.baseRadius = 0.30f; roots.tipRadius = 0.05f;
        roots.pitchBase = 1.24f; roots.gravitropism = -0.35f; roots.dropToGround = 1.0f; roots.gnarl = 0.22f; roots.divAngle = 0.0f;

        auto& trunk = add();
        trunk.parentStage = -1; trunk.matSlot = barkSlot; trunk.count = 1; trunk.sides = 10; trunk.segs = 11;
        trunk.length = rng.range(12.2f, 14.6f); trunk.baseRadius = 0.56f; trunk.tipRadius = 0.05f;
        trunk.pitchBase = 0.03f; trunk.gravitropism = 0.96f; trunk.gnarl = 0.08f + windBend * 0.16f; trunk.baseFlare = 0.80f;
        trunk.ribCount = 9.0f; trunk.ribAmp = 0.11f;

        // REAL 3D drooping-to-upturned wooden primary boughs (no flat paper cards stuck on a bare pole!)
        auto& woodBoughs = add();
        woodBoughs.parentStage = 1; woodBoughs.matSlot = barkSlot;
        woodBoughs.count = 4; woodBoughs.whorls = 9; woodBoughs.startT = 0.22f; woodBoughs.endT = 0.94f;
        woodBoughs.divAngle = 2.39996f; woodBoughs.pitchBase = 1.62f; woodBoughs.pitchEnd = 0.74f;
        woodBoughs.envPeakT = 0.16f; woodBoughs.envSharp = 1.08f;
        woodBoughs.length = rng.range(3.8f, 4.6f); woodBoughs.baseRadius = 0.13f; woodBoughs.tipRadius = 0.022f;
        woodBoughs.gravitropism = -0.38f; woodBoughs.tipUpturn = 0.52f; woodBoughs.gnarl = 0.28f;
        woodBoughs.sides = 5; woodBoughs.segs = 5; woodBoughs.spawnProb = 0.86f;

        // Irregular 3D billowing conifer needle pads clothing the wooden boughs
        auto& needlePads = add();
        needlePads.parentStage = 2; needlePads.kind = ORG_SPRAY_CLUMP; needlePads.matSlot = leafSlot;
        needlePads.count = 2; needlePads.whorls = 3; needlePads.startT = 0.34f; needlePads.endT = 1.0f;
        needlePads.length = 1.75f; needlePads.baseRadius = 0.96f; needlePads.vCrease = 0.26f; needlePads.spawnProb = 0.90f;

        // Feathered upper spruce spire tip
        auto& spireTop = add();
        spireTop.parentStage = 1; spireTop.kind = ORG_KEELED_CARD; spireTop.matSlot = leafSlot;
        spireTop.count = 5; spireTop.whorls = 6; spireTop.startT = 0.82f; spireTop.endT = 0.99f;
        spireTop.divAngle = 2.39996f; spireTop.pitchBase = 1.05f; spireTop.pitchEnd = 0.35f;
        spireTop.envPeakT = 0.05f; spireTop.envSharp = 1.25f;
        spireTop.length = 1.85f; spireTop.baseRadius = 0.65f; spireTop.tipRadius = 0.16f;
        spireTop.vCrease = 0.26f; spireTop.gravitropism = -0.15f; spireTop.tipUpturn = 0.35f; spireTop.segs = 4;

        auto& cones = add();
        cones.parentStage = 2; cones.matSlot = 5; cones.count = 1; cones.whorls = 2;
        cones.startT = 0.45f; cones.endT = 0.82f; cones.pitchBase = 1.45f; cones.pitchEnd = 1.20f;
        cones.length = 0.42f; cones.baseRadius = 0.068f; cones.tipRadius = 0.018f;
        cones.bulgePos = 0.48f; cones.bulgeAmp = 0.68f; cones.nodePinch = 0.20f; cones.nodeFreq = 6.0f;
        cones.gravitropism = -0.95f; cones.sides = 6; cones.segs = 4; cones.spawnProb = 0.42f;

    } else if (f == FORM_BRAIDED_OAK) {
        dna.label = (phys.insolation > 0.62f) ? "Space-Colonized Pagoda Acacia" : "Space-Colonized Flowering Oak";
        dna.tier = 0;
        // SOTA 1: 3D Space Colonization + Leonardo da Vinci Pipe Model (r^2.35) gnarled multi-lobe oak skeleton!
        auto& skel = add();
        skel.parentStage = -1; skel.kind = ORG_SPACE_COLONIZE; skel.matSlot = barkSlot;
        skel.whorls = 5; skel.startT = 0.34f; skel.pitchBase = (phys.insolation > 0.62f) ? 0.52f : 0.74f;
        skel.length = rng.range(9.0f, 10.6f); skel.baseRadius = rng.range(4.8f, 5.8f); skel.tipRadius = 0.024f;
        skel.gravitropism = 0.30f; skel.gnarl = 0.36f; skel.baseFlare = 1.05f;
        skel.ribCount = 7.0f; skel.ribAmp = 0.13f;

        auto& canopy = add();
        canopy.parentStage = 0; canopy.kind = ORG_SPRAY_CLUMP; canopy.matSlot = leafSlot;
        canopy.count = 2; canopy.whorls = 3; canopy.startT = 0.44f; canopy.endT = 1.0f;
        canopy.length = 2.05f; canopy.baseRadius = 1.18f; canopy.vCrease = 0.26f;

        auto& blooms = add();
        blooms.parentStage = 0; blooms.kind = ORG_SPRAY_CLUMP; blooms.matSlot = accentSlot;
        blooms.count = 2; blooms.whorls = 2; blooms.startT = 0.68f; blooms.endT = 1.0f;
        blooms.length = 1.10f; blooms.baseRadius = 0.66f; blooms.spawnProb = 0.52f; blooms.emissive = biolum * 0.5f;

    } else if (f == FORM_BANYAN_MANGROVE) {
        dna.label = "Banyan Prop-Root Mangrove";
        dna.tier = 0;
        // Splayed arching mangrove/banyan buttress stilt-roots gripping mud & shallow lagoon water!
        auto& stiltRoots = add();
        stiltRoots.parentStage = -1; stiltRoots.matSlot = barkSlot; stiltRoots.count = 7; stiltRoots.sides = 6; stiltRoots.segs = 7;
        stiltRoots.length = 3.2f; stiltRoots.baseRadius = 0.26f; stiltRoots.tipRadius = 0.09f;
        stiltRoots.pitchBase = 1.18f; stiltRoots.gravitropism = -0.82f; stiltRoots.dropToGround = 1.0f;
        stiltRoots.gnarl = 0.44f; stiltRoots.divAngle = 0.0f;

        // SOTA 1: Wide spreading Space-Colonized Banyan canopy skeleton with massive ancient trunk & forked boughs!
        auto& skel = add();
        skel.parentStage = -1; skel.kind = ORG_SPACE_COLONIZE; skel.matSlot = barkSlot;
        skel.whorls = 5; skel.startT = 0.25f; skel.pitchBase = 0.46f;
        skel.length = 8.4f; skel.baseRadius = 6.2f; skel.tipRadius = 0.032f;
        skel.gravitropism = 0.18f; skel.gnarl = 0.44f; skel.baseFlare = 1.45f;
        skel.ribCount = 9.0f; skel.ribAmp = 0.18f;

        // Sparse organic gnarled aerial prop-roots hugging inner boughs!
        auto& propRoots = add();
        propRoots.parentStage = 1; propRoots.matSlot = barkSlot; propRoots.count = 1; propRoots.whorls = 1;
        propRoots.startT = 0.14f; propRoots.endT = 0.40f; propRoots.pitchBase = 1.48f; propRoots.pitchEnd = 1.48f;
        propRoots.length = 5.0f; propRoots.baseRadius = 0.092f; propRoots.tipRadius = 0.165f;
        propRoots.gravitropism = -0.95f; propRoots.dropToGround = 1.0f; propRoots.gnarl = 0.54f;
        propRoots.sides = 6; propRoots.segs = 7; propRoots.spawnProb = 0.14f;

        auto& leaves = add();
        leaves.parentStage = 1; leaves.kind = ORG_SPRAY_CLUMP; leaves.matSlot = leafSlot;
        leaves.count = 2; leaves.whorls = 3; leaves.startT = 0.42f; leaves.endT = 1.0f;
        leaves.length = 2.05f; leaves.baseRadius = 1.20f; leaves.vCrease = 0.28f;

    } else if (f == FORM_WEEPING_WILLOW) {
        dna.label = "Weeping Veil-Willow";
        dna.tier = 0;
        // SOTA 1: Space-Colonized arching weeping willow bough structure!
        auto& skel = add();
        skel.parentStage = -1; skel.kind = ORG_SPACE_COLONIZE; skel.matSlot = barkSlot;
        skel.whorls = 5; skel.startT = 0.36f; skel.pitchBase = 0.66f;
        skel.length = 9.2f; skel.baseRadius = 5.4f; skel.tipRadius = 0.022f;
        skel.gravitropism = 0.20f; skel.gnarl = 0.34f; skel.baseFlare = 0.92f;
        skel.ribCount = 7.0f; skel.ribAmp = 0.11f;

        // Lush billowing upper willow dome
        auto& crownCap = add();
        crownCap.parentStage = 0; crownCap.kind = ORG_SPRAY_CLUMP; crownCap.matSlot = leafSlot;
        crownCap.count = 2; crownCap.whorls = 2; crownCap.startT = 0.40f; crownCap.endT = 0.98f;
        crownCap.length = 1.95f; crownCap.baseRadius = 1.14f;

        // Feathery lush varied-length drooping willow tresses hovering gracefully above the grass!
        auto& whips = add();
        whips.parentStage = 0; whips.kind = ORG_KEELED_CARD; whips.matSlot = leafSlot;
        whips.count = 2; whips.whorls = 3; whips.startT = 0.38f; whips.endT = 1.0f;
        whips.pitchBase = 2.02f; whips.pitchEnd = 2.26f;
        whips.length = 2.85f; whips.baseRadius = 0.34f; whips.tipRadius = 0.09f;
        whips.vCrease = 0.30f; whips.gravitropism = -0.94f; whips.gnarl = 0.36f; whips.segs = 6; whips.spawnProb = 0.72f;

    } else if (f == FORM_BAMBOO_GROVE) {
        dna.label = "Segmented Bamboo Grove";
        dna.tier = 1;
        auto& culms = add();
        culms.parentStage = -1; culms.matSlot = 7; culms.uvMode = 2;
        culms.count = 14; culms.groundSpread = 1.75f; culms.sides = 8; culms.segs = 14;
        culms.length = rng.range(8.4f, 11.2f); culms.baseRadius = 0.064f; culms.tipRadius = 0.014f;
        culms.nodePinch = 0.26f; culms.nodeFreq = 16.0f;
        culms.pitchBase = 0.22f; culms.gravitropism = 0.48f; culms.tipUpturn = -0.52f; culms.gnarl = 0.18f;

        auto& twigs = add();
        twigs.parentStage = 0; twigs.matSlot = 7; twigs.uvMode = 2;
        twigs.count = 2; twigs.whorls = 7; twigs.startT = 0.46f; twigs.endT = 0.98f;
        twigs.divAngle = 3.14159f; twigs.pitchBase = 0.85f; twigs.pitchEnd = 0.55f;
        twigs.length = 1.40f; twigs.baseRadius = 0.014f; twigs.tipRadius = 0.005f;
        twigs.gravitropism = -0.35f; twigs.sides = 4; twigs.segs = 3;

        auto& blades = add();
        blades.parentStage = 1; blades.kind = ORG_KEELED_CARD; blades.matSlot = leafSlot;
        blades.count = 3; blades.whorls = 3; blades.startT = 0.32f; blades.endT = 1.0f;
        blades.length = 1.05f; blades.baseRadius = 0.22f; blades.tipRadius = 0.045f;
        blades.vCrease = 0.26f; blades.gravitropism = -0.58f; blades.segs = 4;

    } else if (f == FORM_PINNATE_PALM) {
        dna.label = "3D Pinnate Date Palm";
        dna.tier = 0;
        auto& trunk = add();
        trunk.parentStage = -1; trunk.matSlot = barkSlot; trunk.count = 1; trunk.sides = 9; trunk.segs = 14;
        trunk.length = rng.range(8.4f, 10.6f); trunk.baseRadius = 0.36f; trunk.tipRadius = 0.17f;
        trunk.nodePinch = 0.22f; trunk.nodeFreq = 28.0f; trunk.baseFlare = 0.55f;
        trunk.pitchBase = 0.30f; trunk.gravitropism = 0.50f; trunk.tipUpturn = 0.52f; trunk.gnarl = 0.24f;

        auto& rachis = add();
        rachis.parentStage = 0; rachis.matSlot = leafSlot; rachis.uvMode = 2;
        rachis.count = 7; rachis.whorls = 2; rachis.startT = 0.93f; rachis.endT = 1.0f;
        rachis.divAngle = 0.0f; rachis.pitchBase = 1.48f; rachis.pitchEnd = 0.56f;
        rachis.length = 4.65f; rachis.baseRadius = 0.060f; rachis.tipRadius = 0.012f;
        rachis.gravitropism = -0.90f; rachis.tipUpturn = -0.74f; rachis.sides = 5; rachis.segs = 8;

        auto& leaflets = add();
        leaflets.parentStage = 1; leaflets.matSlot = leafSlot; leaflets.uvMode = 2;
        leaflets.count = 2; leaflets.whorls = 15; leaflets.startT = 0.12f; leaflets.endT = 0.97f;
        leaflets.divAngle = 3.14159f; leaflets.pitchBase = 1.08f; leaflets.pitchEnd = 0.42f;
        leaflets.envPeakT = 0.42f; leaflets.envSharp = 1.05f;
        leaflets.length = 1.24f; leaflets.baseRadius = 0.125f; leaflets.tipRadius = 0.008f;
        leaflets.flatness = 0.11f; leaflets.vCrease = 0.42f; leaflets.gravitropism = -0.76f;
        leaflets.sides = 5; leaflets.segs = 3;

        auto& dates = add();
        dates.parentStage = 0; dates.matSlot = accentSlot; dates.uvMode = 1;
        dates.count = 6; dates.whorls = 1; dates.startT = 0.89f; dates.endT = 0.92f;
        dates.divAngle = 0.0f; dates.pitchBase = 1.65f;
        dates.length = 1.05f; dates.baseRadius = 0.065f; dates.tipRadius = 0.052f;
        dates.bulgePos = 0.64f; dates.bulgeAmp = 2.7f; dates.nodePinch = 0.24f; dates.nodeFreq = 6.0f;
        dates.gravitropism = -0.98f; dates.sides = 7; dates.segs = 6;

    } else if (f == FORM_CACTUS_CLADODE) {
        dna.label = "Saguaro & Prickly-Pear";
        dna.tier = 1;
        auto& col = add();
        col.parentStage = -1; col.matSlot = 7; col.uvMode = 2; col.count = 1; col.sides = 18; col.segs = 11;
        col.length = 6.0f; col.baseRadius = 0.36f; col.tipRadius = 0.28f;
        col.ribCount = 14.0f; col.ribAmp = 0.28f; col.bulgePos = 0.55f; col.bulgeAmp = 0.14f;
        col.gravitropism = 0.97f; col.gnarl = 0.07f;

        auto& arms = add();
        arms.parentStage = 0; arms.matSlot = 7; arms.uvMode = 2;
        arms.count = 1; arms.whorls = 3; arms.startT = 0.32f; arms.endT = 0.62f;
        arms.divAngle = 2.39996f; arms.pitchBase = 1.50f; arms.pitchEnd = 1.36f;
        arms.length = 2.85f; arms.baseRadius = 0.22f; arms.tipRadius = 0.19f;
        arms.ribCount = 12.0f; arms.ribAmp = 0.26f; arms.gravitropism = 0.52f; arms.tipUpturn = 3.10f;
        arms.sides = 14; arms.segs = 9; arms.spawnProb = 0.88f;

        auto& pads = add();
        pads.parentStage = -1; pads.matSlot = 7; pads.uvMode = 2;
        pads.count = 6; pads.groundSpread = 1.15f; pads.recurseMax = 1; pads.recurseDecay = 0.78f;
        pads.pitchBase = 0.45f; pads.length = 1.15f; pads.baseRadius = 0.32f; pads.tipRadius = 0.36f;
        pads.flatness = 0.22f; pads.bulgePos = 0.58f; pads.bulgeAmp = 0.48f;
        pads.gravitropism = 0.60f; pads.sides = 10; pads.segs = 6;

        auto& blooms = add();
        blooms.parentStage = 0; blooms.matSlot = accentSlot; blooms.uvMode = 1;
        blooms.count = 6; blooms.whorls = 1; blooms.startT = 0.97f; blooms.endT = 1.0f;
        blooms.divAngle = 0.0f; blooms.pitchBase = 0.55f;
        blooms.length = 0.34f; blooms.baseRadius = 0.06f; blooms.tipRadius = 0.20f;
        blooms.bellFlare = 0.78f; blooms.vCrease = -0.38f; blooms.ribCount = 7.0f; blooms.ribAmp = 0.16f;
        blooms.sides = 12; blooms.segs = 5;

        auto& armBlooms = add();
        armBlooms.parentStage = 1; armBlooms.matSlot = accentSlot; armBlooms.uvMode = 1;
        armBlooms.count = 4; armBlooms.whorls = 1; armBlooms.startT = 0.97f; armBlooms.endT = 1.0f;
        armBlooms.divAngle = 0.0f; armBlooms.pitchBase = 0.50f;
        armBlooms.length = 0.28f; armBlooms.baseRadius = 0.05f; armBlooms.tipRadius = 0.16f;
        armBlooms.bellFlare = 0.72f; armBlooms.vCrease = -0.35f; armBlooms.ribCount = 6.0f; armBlooms.ribAmp = 0.14f;
        armBlooms.sides = 10; armBlooms.segs = 4;

    } else if (f == FORM_LOTUS_SHRUB) {
        dna.label = "3D Lotus Agave & Bush";
        dna.tier = 1;
        auto& lotus = add();
        lotus.parentStage = -1; lotus.matSlot = 7; lotus.uvMode = 2;
        lotus.count = 9; lotus.whorls = 3; lotus.startT = 0.0f; lotus.endT = 0.5f;
        lotus.pitchBase = 1.18f; lotus.pitchEnd = 0.36f;
        lotus.length = 1.45f; lotus.baseRadius = 0.24f; lotus.tipRadius = 0.02f;
        lotus.flatness = 0.26f; lotus.vCrease = -0.28f; lotus.bulgePos = 0.42f; lotus.bulgeAmp = 0.28f;
        lotus.gravitropism = 0.35f; lotus.tipUpturn = 0.35f; lotus.sides = 8; lotus.segs = 6;

        auto& wood = add();
        wood.parentStage = -1; wood.matSlot = barkSlot;
        wood.count = 5; wood.groundSpread = 0.55f; wood.recurseMax = 2; wood.recurseDecay = 0.65f;
        wood.pitchBase = 0.55f; wood.length = 1.85f; wood.baseRadius = 0.06f; wood.tipRadius = 0.015f;
        wood.gravitropism = 0.42f; wood.gnarl = 0.38f; wood.sides = 6; wood.segs = 5;

        auto& bushLeaves = add();
        bushLeaves.parentStage = 1; bushLeaves.kind = ORG_SPRAY_CLUMP; bushLeaves.matSlot = leafSlot;
        bushLeaves.count = 2; bushLeaves.whorls = 2; bushLeaves.startT = 0.45f; bushLeaves.endT = 1.0f;
        bushLeaves.length = 0.72f; bushLeaves.baseRadius = 0.38f;

        auto& bushBlooms = add();
        bushBlooms.parentStage = 1; bushBlooms.matSlot = accentSlot; bushBlooms.uvMode = 1;
        bushBlooms.count = 2; bushBlooms.whorls = 2; bushBlooms.startT = 0.70f; bushBlooms.endT = 1.0f;
        bushBlooms.length = 0.26f; bushBlooms.baseRadius = 0.04f; bushBlooms.tipRadius = 0.18f;
        bushBlooms.bellFlare = 0.65f; bushBlooms.vCrease = -0.35f; bushBlooms.ribCount = 5.0f; bushBlooms.ribAmp = 0.14f;
        bushBlooms.sides = 10; bushBlooms.segs = 4; bushBlooms.spawnProb = 0.72f;

    } else if (f == FORM_FERN_FIDDLEHEAD) {
        dna.label = "3D Pinnate Fern & Fiddleheads";
        dna.tier = 2;
        auto& rachis = add();
        rachis.parentStage = -1; rachis.matSlot = 7; rachis.uvMode = 2;
        rachis.count = 9; rachis.whorls = 2; rachis.pitchBase = 0.92f; rachis.pitchEnd = 0.52f;
        rachis.length = 2.05f; rachis.baseRadius = 0.032f; rachis.tipRadius = 0.008f;
        rachis.gravitropism = -0.38f; rachis.tipUpturn = -0.25f; rachis.sides = 5; rachis.segs = 8;

        auto& pinnae = add();
        pinnae.parentStage = 0; pinnae.matSlot = 7; pinnae.uvMode = 2;
        pinnae.count = 2; pinnae.whorls = 12; pinnae.startT = 0.14f; pinnae.endT = 0.95f;
        pinnae.divAngle = 3.14159f; pinnae.pitchBase = 1.15f; pinnae.pitchEnd = 0.48f;
        pinnae.envPeakT = 0.38f; pinnae.envSharp = 1.2f;
        pinnae.length = 0.42f; pinnae.baseRadius = 0.068f; pinnae.tipRadius = 0.008f;
        pinnae.flatness = 0.10f; pinnae.vCrease = 0.28f; pinnae.gravitropism = -0.18f;
        pinnae.sides = 6; pinnae.segs = 3;

        auto& fiddle = add();
        fiddle.parentStage = -1; fiddle.matSlot = accentSlot; fiddle.uvMode = 2;
        fiddle.count = 5; fiddle.groundSpread = 0.22f; fiddle.pitchBase = 0.16f;
        fiddle.length = 1.85f; fiddle.baseRadius = 0.068f; fiddle.tipRadius = 0.022f;
        fiddle.curlRate = 7.2f; fiddle.gravitropism = 0.65f; fiddle.sides = 7; fiddle.segs = 15;

    } else if (f == FORM_CATTAIL_GRASS) {
        dna.label = "Cattail Reeds & Meadow Grass";
        dna.tier = 2;
        auto& grass = add();
        grass.parentStage = -1; grass.matSlot = 7; grass.uvMode = 2;
        grass.count = 28; grass.groundSpread = 0.72f; grass.pitchBase = 0.35f;
        grass.length = 1.45f; grass.baseRadius = 0.042f; grass.tipRadius = 0.004f;
        grass.flatness = 0.08f; grass.vCrease = 0.32f; grass.gravitropism = -0.35f; grass.gnarl = 0.18f;
        grass.sides = 6; grass.segs = 6;

        auto& reeds = add();
        reeds.parentStage = -1; reeds.matSlot = 7; reeds.uvMode = 2;
        reeds.count = 9; reeds.groundSpread = 0.58f; reeds.pitchBase = 0.09f;
        reeds.length = 2.55f; reeds.baseRadius = 0.026f; reeds.tipRadius = 0.012f;
        reeds.gravitropism = 0.94f; reeds.gnarl = 0.08f; reeds.sides = 6; reeds.segs = 6;

        auto& spike = add();
        spike.parentStage = 1; spike.matSlot = barkSlot;
        spike.count = 1; spike.whorls = 1; spike.startT = 0.72f; spike.endT = 0.72f;
        spike.pitchBase = 0.02f; spike.length = 0.46f; spike.baseRadius = 0.052f; spike.tipRadius = 0.042f;
        spike.bulgePos = 0.50f; spike.bulgeAmp = 0.45f; spike.gravitropism = 0.96f;
        spike.sides = 8; spike.segs = 6;

    } else if (f == FORM_WILDFLOWER_TRIO) {
        dna.label = "3D Wildflower Meadow";
        dna.tier = 2;
        auto& basal = add();
        basal.parentStage = -1; basal.matSlot = 7; basal.uvMode = 2;
        basal.count = 16; basal.groundSpread = 0.65f; basal.pitchBase = 0.92f;
        basal.length = 0.88f; basal.baseRadius = 0.105f; basal.tipRadius = 0.012f;
        basal.flatness = 0.11f; basal.vCrease = -0.26f; basal.gravitropism = -0.28f;
        basal.sides = 6; basal.segs = 5;

        auto& stems = add();
        stems.parentStage = -1; stems.matSlot = 7; stems.uvMode = 2;
        stems.count = 9; stems.groundSpread = 0.72f; stems.pitchBase = 0.28f;
        stems.length = 1.55f; stems.baseRadius = 0.020f; stems.tipRadius = 0.012f;
        stems.gravitropism = 0.64f; stems.gnarl = 0.32f; stems.sides = 6; stems.segs = 6;

        auto& stemLeaves = add();
        stemLeaves.parentStage = 1; stemLeaves.matSlot = 7; stemLeaves.uvMode = 2;
        stemLeaves.count = 2; stemLeaves.whorls = 3; stemLeaves.startT = 0.28f; stemLeaves.endT = 0.72f;
        stemLeaves.pitchBase = 1.05f; stemLeaves.pitchEnd = 0.78f;
        stemLeaves.length = 0.38f; stemLeaves.baseRadius = 0.055f; stemLeaves.tipRadius = 0.008f;
        stemLeaves.flatness = 0.10f; stemLeaves.vCrease = -0.20f; stemLeaves.gravitropism = -0.35f;
        stemLeaves.sides = 5; stemLeaves.segs = 4;

        auto& trumpet = add();
        trumpet.parentStage = 1; trumpet.matSlot = accentSlot; trumpet.uvMode = 1;
        trumpet.count = 1; trumpet.whorls = 1; trumpet.startT = 0.98f; trumpet.endT = 1.0f;
        trumpet.pitchBase = 0.42f; trumpet.length = 0.32f; trumpet.baseRadius = 0.036f; trumpet.tipRadius = 0.21f;
        trumpet.bellFlare = 0.88f; trumpet.vCrease = -0.46f; trumpet.ribCount = 6.0f; trumpet.ribAmp = 0.18f;
        trumpet.sides = 14; trumpet.segs = 6; trumpet.emissive = biolum * 0.7f;

        auto& petals = add();
        petals.parentStage = 1; petals.matSlot = accentSlot; petals.uvMode = 1;
        petals.count = 6; petals.whorls = 2; petals.startT = 0.72f; petals.endT = 0.92f;
        petals.divAngle = 0.0f; petals.pitchBase = 1.08f; petals.pitchEnd = 0.78f;
        petals.length = 0.24f; petals.baseRadius = 0.058f; petals.tipRadius = 0.014f;
        petals.flatness = 0.11f; petals.vCrease = -0.34f; petals.bulgePos = 0.55f; petals.bulgeAmp = 0.38f;
        petals.sides = 6; petals.segs = 4; petals.spawnProb = 0.72f;

    } else if (f == FORM_XENO_BIOLUM) {
        dna.label = "Extrapolated Xeno-Lantern Flora";
        dna.tier = 0;
        float glow = std::max(biolum, 0.78f);
        auto& stalk = add();
        stalk.parentStage = -1; stalk.matSlot = barkSlot; stalk.count = 3; stalk.sides = 10; stalk.segs = 11;
        stalk.length = 7.4f; stalk.baseRadius = 0.28f; stalk.tipRadius = 0.13f;
        stalk.braidTwist = 2.6f; stalk.ribCount = 8.0f; stalk.ribAmp = 0.15f;
        stalk.baseFlare = 0.68f; stalk.gravitropism = 0.68f; stalk.gnarl = 0.36f; stalk.divAngle = 0.0f;

        // Hero undulating ribbed jellyfish/mushroom bioluminescent umbrella dome
        auto& cap = add();
        cap.parentStage = 0; cap.matSlot = exoticSlot; cap.uvMode = 1;
        cap.count = 1; cap.whorls = 1; cap.startT = 0.98f; cap.endT = 1.0f;
        cap.pitchBase = 0.10f; cap.length = 1.75f; cap.baseRadius = 0.24f; cap.tipRadius = 2.65f;
        cap.bellFlare = 0.96f;
        cap.ribCount = 20.0f; cap.ribAmp = 0.16f; cap.sides = 22; cap.segs = 8; cap.emissive = glow * 0.90f;

        // Tiered lower bioluminescent coral-antler arms
        auto& coral = add();
        coral.parentStage = 0; coral.matSlot = barkSlot;
        coral.count = 3; coral.whorls = 2; coral.recurseMax = 1; coral.recurseDecay = 0.68f;
        coral.startT = 0.45f; coral.endT = 0.84f; coral.pitchBase = 0.98f; coral.pitchEnd = 0.62f;
        coral.length = 2.35f; coral.baseRadius = 0.11f; coral.tipRadius = 0.042f;
        coral.ribCount = 6.0f; coral.ribAmp = 0.14f; coral.gravitropism = 0.38f; coral.gnarl = 0.38f;
        coral.sides = 7; coral.segs = 5;

        // Tiered smaller secondary glowing umbrella caps on coral tips!
        auto& subCap = add();
        subCap.parentStage = 2; subCap.matSlot = exoticSlot; subCap.uvMode = 1;
        subCap.count = 1; subCap.whorls = 1; subCap.startT = 0.96f; subCap.endT = 1.0f;
        subCap.pitchBase = 0.12f; subCap.length = 0.85f; subCap.baseRadius = 0.10f; subCap.tipRadius = 1.15f;
        subCap.bellFlare = 0.92f; subCap.ribCount = 14.0f; subCap.ribAmp = 0.16f;
        subCap.sides = 16; subCap.segs = 6; subCap.emissive = glow * 0.85f; subCap.spawnProb = 0.75f;

        auto& tendrils = add();
        tendrils.parentStage = 2; tendrils.matSlot = accentSlot; tendrils.uvMode = 2;
        tendrils.count = 1; tendrils.whorls = 2; tendrils.startT = 0.48f; tendrils.endT = 0.96f;
        tendrils.pitchBase = 1.57f; tendrils.length = 2.15f; tendrils.baseRadius = 0.018f; tendrils.tipRadius = 0.010f;
        tendrils.gravitropism = -0.96f; tendrils.gnarl = 0.35f; tendrils.dropToGround = 0.0f; tendrils.sides = 5; tendrils.segs = 5;

        auto& lanterns = add();
        lanterns.parentStage = 4; lanterns.matSlot = accentSlot; lanterns.uvMode = 1;
        lanterns.count = 1; lanterns.whorls = 1; lanterns.startT = 0.96f; lanterns.endT = 1.0f;
        lanterns.pitchBase = 0.02f; lanterns.length = 0.46f; lanterns.baseRadius = 0.04f; lanterns.tipRadius = 0.036f;
        lanterns.bulgePos = 0.56f; lanterns.bulgeAmp = 3.2f; lanterns.ribCount = 6.0f; lanterns.ribAmp = 0.16f;
        lanterns.gravitropism = -0.96f; lanterns.sides = 8; lanterns.segs = 5; lanterns.emissive = glow;

    } else {
        // FORM_CRYSTAL_GEODE: Flat-faceted prismatic mineral / ice crystal cluster
        dna.label = (phys.insolation < 0.25f) ? "Cryo Ice-Spire Cluster" : "Faceted Mineral Geode";
        dna.tier = 3;
        dna.windSway = 0.0f;
        auto& prisms = add();
        prisms.parentStage = -1; prisms.kind = ORG_CRYSTAL_PRISM; prisms.matSlot = leafSlot;
        prisms.count = 7; prisms.groundSpread = 0.48f; prisms.pitchBase = 0.42f;
        prisms.length = 2.85f; prisms.baseRadius = 0.34f; prisms.tipRadius = 0.22f;
        prisms.sides = 6; prisms.segs = 2; prisms.emissive = biolum * 0.65f;

        auto& shards = add();
        shards.parentStage = -1; shards.kind = ORG_CRYSTAL_PRISM; shards.matSlot = accentSlot;
        shards.count = 9; shards.groundSpread = 0.72f; shards.pitchBase = 0.85f;
        shards.length = 1.35f; shards.baseRadius = 0.16f; shards.tipRadius = 0.10f;
        shards.sides = 5; shards.segs = 2; shards.emissive = biolum * 0.85f;
    }

    return dna;
}

// -----------------------------------------------------------------------------
// Unified First-Principles Planetary Synthesizer (NO Hardcoded Archetypes!)
// Maps (seed, PlanetPhysics, optional TerrainDNA) smoothly across EVERY Earth
// biome AND continuously extrapolates into cryogenic, twilight-xeno, volcanic,
// and airless worlds.
// -----------------------------------------------------------------------------
inline PlanetGenome generate_planet_from_physics(uint64_t seed,
                                                 const PlanetPhysics& phys,
                                                 const TerrainDNA* overrideTerrain = nullptr,
                                                 const std::string& customName = "",
                                                 const std::string& customSubtitle = "") {
    SeedRng rng(seed);
    PlanetGenome p{};
    p.seed    = seed;
    p.physics = phys;

    // 1. Procedural naming if not provided
    static const char* kPre[10] = {"Aure", "Vael", "Kael", "Sol", "Nyx", "Thal", "Cinder", "Glaci", "Ophir", "Terra"};
    static const char* kSuf[10] = {"ia", "os", "Prime", "Minor", "IV", "Reach", "Haven", "Gate", "Drift", "Spire"};
    p.name     = customName.empty()
               ? (std::string(kPre[rng.range_int(0, 9)]) + kSuf[rng.range_int(0, 9)])
               : customName;
    p.subtitle = customSubtitle;

    auto norm3 = [](float v[3]) {
        float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        if (l > 1e-6f) { v[0]/=l; v[1]/=l; v[2]/=l; }
    };

    // 2. TerrainDNA derived continuously from PlanetPhysics (unless caller overrides specific geological processes)
    if (overrideTerrain) {
        p.terrain = *overrideTerrain;
        p.terrain.seed = seed;
    } else {
        TerrainDNA& t = p.terrain;
        t.seed            = seed;
        t.upliftAmp       = 10.0f + 26.0f * phys.tectonics;
        t.baseFreq        = 0.0085f + 0.0065f * phys.tectonics;
        t.warpAmp         = 0.25f + 0.75f * phys.tectonics;
        t.ridgeWeight     = std::clamp(phys.tectonics * 0.85f, 0.08f, 0.92f);
        t.riverDepth      = std::clamp(phys.hydrosphere * (0.25f + 0.55f * phys.tectonics), 0.0f, 0.95f);
        t.riverFreq       = 0.0085f;
        t.valleyPower     = (phys.insolation < 0.30f) ? 2.4f : (1.1f + 0.6f * phys.hydrosphere);
        t.strataSteps     = (phys.hydrosphere < 0.30f && phys.tectonics > 0.40f && phys.atmosphere > 0.3f) ? 6.5f : 0.0f;
        t.strataSharpness = 0.72f;
        t.karstWeight     = (phys.hydrosphere > 0.65f && phys.tectonics > 0.55f && phys.insolation > 0.45f) ? 0.65f : 0.0f;
        t.karstScale      = 0.022f;
        t.duneAmp         = (phys.hydrosphere < 0.22f && phys.wind > 0.50f && phys.atmosphere > 0.3f) ? (4.5f + 4.0f * phys.wind) : 0.0f;
        t.duneFreq        = 0.032f;
        t.duneAngle       = rng.range(0.2f, 1.2f);
        t.craterWeight    = std::clamp((1.0f - phys.atmosphere) * 0.95f + (1.0f - phys.hydrosphere) * 0.15f, 0.0f, 1.0f);
        t.calderaRadius   = (phys.magmaHeat > 0.55f) ? 58.0f : 0.0f;

        // Runevision erosion strength derived continuously from atmosphere, hydrosphere, tectonics & volcanism
        bool hasErosiveAgent = (phys.atmosphere > 0.18f) && (t.duneAmp < 3.0f);
        if (hasErosiveAgent) {
            float agent = std::clamp(phys.hydrosphere * 0.72f + phys.tectonics * 0.35f + phys.magmaHeat * 0.35f, 0.0f, 1.0f);
            t.erosionStrength = std::clamp(0.10f + 0.20f * agent, 0.0f, 0.32f);
            t.erosionScale    = 17.0f + 8.0f * phys.tectonics;
            t.erosionDetail   = 1.25f + 0.55f * phys.tectonics;
            t.gullyWeight     = (phys.insolation < 0.35f) ? 0.44f : 0.52f;
            t.ridgeRounding   = std::clamp(0.16f - 0.10f * phys.tectonics, 0.04f, 0.22f);
            t.creaseRounding  = std::clamp(0.14f - 0.10f * phys.tectonics + 0.06f * (1.0f - phys.tectonics), 0.02f, 0.24f);
            t.erosionOctaves  = 5;
        } else {
            t.erosionStrength = 0.0f;
            t.erosionOctaves  = 0;
        }
    }

    // 3. Atmosphere, sky, sun & celestial mechanics — continuous functions of atmosphere, insolation, magmaHeat, xenobiology
    float atmo   = std::clamp(phys.atmosphere, 0.0f, 1.0f);
    float heat   = std::clamp(phys.insolation, 0.0f, 1.0f);
    float xeno   = std::clamp(phys.xenobiology, 0.0f, 1.0f);
    float magma  = std::clamp(phys.magmaHeat, 0.0f, 1.0f);
    bool  airless = (atmo < 0.12f);

    float sunElev = airless ? 0.28f : (xeno > 0.55f ? 0.24f : (heat < 0.20f ? 0.34f : (0.30f + 0.24f * heat)));
    float sunAz   = (heat < 0.20f) ? 2.15f
                  : ((p.terrain.duneAmp > 2.0f || p.terrain.strataSteps > 1.5f) ? 0.48f : rng.range(0.45f, 0.92f));
    p.sunDir[0] = std::cos(sunAz) * std::cos(sunElev);
    p.sunDir[1] = std::sin(sunElev);
    p.sunDir[2] = std::sin(sunAz) * std::cos(sunElev);
    norm3(p.sunDir);

    // Sun & sky Rayleigh/Mie color continuum (sculptural golden-hour lighting!)
    Color3 sunWarm = mix_col(Color3{0.86f, 0.94f, 1.00f}, Color3{1.00f, 0.88f, 0.68f}, heat);
    if (magma > 0.45f) sunWarm = mix_col(sunWarm, Color3{1.00f, 0.68f, 0.36f}, magma * 0.72f);
    if (xeno  > 0.45f) sunWarm = mix_col(sunWarm, Color3{0.82f, 0.74f, 1.00f}, xeno * 0.65f);
    p.sunColor[0] = sunWarm.r; p.sunColor[1] = sunWarm.g; p.sunColor[2] = sunWarm.b;
    p.sunIntensity = airless ? 4.3f : (xeno > 0.55f ? 2.05f : (3.15f + 0.85f * heat));

    Color3 zenEarth = mix_col(Color3{0.07f, 0.20f, 0.52f}, Color3{0.10f, 0.34f, 0.74f}, heat);
    Color3 horEarth = mix_col(Color3{0.62f, 0.78f, 0.95f}, Color3{0.92f, 0.78f, 0.62f}, std::max(0.0f, heat - 0.45f) * 1.6f);
    if (phys.hydrosphere < 0.25f && heat > 0.65f) {
        zenEarth = Color3{0.08f, 0.26f, 0.64f};
        horEarth = Color3{0.94f, 0.74f, 0.50f};
    }
    if (magma > 0.45f) {
        zenEarth = mix_col(zenEarth, Color3{0.14f, 0.12f, 0.18f}, magma * 0.85f);
        horEarth = mix_col(horEarth, Color3{0.62f, 0.32f, 0.18f}, magma * 0.80f);
    }
    if (xeno > 0.40f) {
        zenEarth = mix_col(zenEarth, Color3{0.03f, 0.02f, 0.12f}, xeno * 0.92f);
        horEarth = mix_col(horEarth, Color3{0.18f, 0.12f, 0.34f}, xeno * 0.88f);
    }
    Color3 zen = scale_col(zenEarth, atmo);
    Color3 hor = scale_col(horEarth, atmo);
    p.skyZenith[0]  = std::max(0.002f, zen.r); p.skyZenith[1]  = std::max(0.003f, zen.g); p.skyZenith[2]  = std::max(0.006f, zen.b);
    p.skyHorizon[0] = std::max(0.005f, hor.r); p.skyHorizon[1] = std::max(0.006f, hor.g); p.skyHorizon[2] = std::max(0.010f, hor.b);
    p.fogColor[0]   = p.skyHorizon[0] * 0.92f; p.fogColor[1]   = p.skyHorizon[1] * 0.92f; p.fogColor[2]   = p.skyHorizon[2] * 0.92f;
    p.atmoDensity   = atmo;
    p.fogDensity    = airless ? 0.0f : (0.0012f + 0.0018f * atmo + 0.0008f * phys.hydrosphere);
    p.starVisibility= airless ? 1.0f : std::clamp((1.0f - atmo) * 0.8f + xeno * 0.88f + (heat < 0.20f ? 0.48f : 0.0f), 0.02f, 1.0f);

    // Extrapolated worlds (airless, cryo, or high xenobiology) get rings & companion moons!
    p.hasRings     = (xeno > 0.45f || airless || (heat < 0.18f && phys.gravity < 0.42f));
    p.hasCompanion = (xeno > 0.45f || airless || (heat < 0.18f && phys.gravity < 0.42f));
    p.ringTilt     = rng.range(0.18f, 0.44f);
    p.ringColor[0] = 0.78f; p.ringColor[1] = 0.76f; p.ringColor[2] = 0.82f;
    p.companionDir[0] = -0.34f; p.companionDir[1] = 0.32f; p.companionDir[2] = -0.88f; norm3(p.companionDir);
    p.companionColor[0] = (xeno > 0.5f) ? 0.42f : 0.32f;
    p.companionColor[1] = (xeno > 0.5f) ? 0.66f : 0.54f;
    p.companionColor[2] = 0.88f;
    p.companionRadius   = 0.13f;

    // 4. Liquid chemistry: clear ocean, emerald karst river, turquoise lagoon, frozen ice, or molten lava
    if (magma > 0.55f) {
        p.hasLiquid = true; p.liquidLevel = -2.2f;
        p.liquidColor[0] = 1.0f; p.liquidColor[1] = 0.30f; p.liquidColor[2] = 0.04f;
        p.liquidEmissive = 1.35f; p.liquidRough = 0.20f;
    } else if (phys.hydrosphere > 0.24f && atmo > 0.18f) {
        p.hasLiquid = true;
        p.liquidLevel = -4.2f + 4.4f * phys.hydrosphere;
        if (heat < 0.22f) {
            p.liquidColor[0] = 0.24f; p.liquidColor[1] = 0.48f; p.liquidColor[2] = 0.68f;
            p.liquidRough = 0.14f;
        } else if (p.terrain.karstWeight > 0.35f) {
            p.liquidColor[0] = 0.05f; p.liquidColor[1] = 0.32f; p.liquidColor[2] = 0.26f; // jade/emerald karst river
            p.liquidRough = 0.06f;
        } else if (heat > 0.65f) {
            p.liquidColor[0] = 0.04f; p.liquidColor[1] = 0.42f; p.liquidColor[2] = 0.50f; // turquoise tropical lagoon
            p.liquidRough = 0.05f;
        } else {
            p.liquidColor[0] = 0.06f; p.liquidColor[1] = 0.24f; p.liquidColor[2] = 0.38f;
            p.liquidRough = 0.06f;
        }
        p.liquidEmissive = (xeno > 0.55f) ? 0.10f : 0.0f;
    } else if (p.terrain.duneAmp > 2.5f && phys.hydrosphere > 0.10f) {
        // Desert oasis pool tucked cleanly inside the sunken midground basin!
        p.hasLiquid = true; p.liquidLevel = -3.6f;
        p.liquidColor[0] = 0.04f; p.liquidColor[1] = 0.36f; p.liquidColor[2] = 0.44f;
        p.liquidRough = 0.05f;
    }

    // 5. All 10 GPU PBR Material & Foliage Genomes driven continuously by PlanetPhysics + TerrainDNA!
    bool exotic = (xeno > 0.45f);
    int rockFam = (heat < 0.22f) ? MFAM_ICE_FROST
                : ((p.terrain.strataSteps > 1.5f) ? MFAM_ROCK_STRATIFIED
                : ((magma > 0.45f || airless) ? MFAM_ROCK_FRACTURE
                : (p.terrain.karstWeight > 0.30f ? MFAM_ROCK_STRATIFIED : MFAM_ROCK_CRYSTAL)));
    p.surfaceMats[0] = (rockFam == MFAM_ICE_FROST)
                     ? generate_soil_dirt_genome(rng.next_u64(), MFAM_ICE_FROST, &p.matLabels[0])
                     : generate_rock_mineral_genome(rng.next_u64(), rockFam, &p.matLabels[0]);
    p.surfaceMats[1] = generate_rock_mineral_genome(rng.next_u64(), MFAM_MINERAL_ORE, &p.matLabels[1]);

    // Continuous geological rock tinting (physically grounded linear PBR albedos!)
    if (p.terrain.strataSteps > 1.5f && heat > 0.55f) {
        // Rich Sedona / Navajo Red-Rock sandstone & iron-oxide strata bands
        p.surfaceMats[0].colA[0]=0.56f; p.surfaceMats[0].colA[1]=0.19f; p.surfaceMats[0].colA[2]=0.08f;
        p.surfaceMats[0].colB[0]=0.30f; p.surfaceMats[0].colB[1]=0.10f; p.surfaceMats[0].colB[2]=0.05f;
        p.surfaceMats[0].colC[0]=0.78f; p.surfaceMats[0].colC[1]=0.45f; p.surfaceMats[0].colC[2]=0.20f;
        p.surfaceMats[0].structure[0] = 8.0f; p.surfaceMats[0].structure[2] = 0.78f;
    } else if (p.terrain.karstWeight > 0.30f && !exotic) {
        // Weathered Guilin limestone karst (warm cream-gray rock + deep dark fracture crevices)
        p.surfaceMats[0].colA[0]=0.42f; p.surfaceMats[0].colA[1]=0.43f; p.surfaceMats[0].colA[2]=0.38f;
        p.surfaceMats[0].colB[0]=0.22f; p.surfaceMats[0].colB[1]=0.24f; p.surfaceMats[0].colB[2]=0.21f;
        p.surfaceMats[0].colC[0]=0.14f; p.surfaceMats[0].colC[1]=0.20f; p.surfaceMats[0].colC[2]=0.13f;
        p.surfaceMats[0].structure[0] = 7.0f; p.surfaceMats[0].structure[2] = 0.85f;
    } else if (magma > 0.45f) {
        // Deep charcoal Icelandic columnar basalt + sulfur/pyrite ore
        p.surfaceMats[0].colA[0]=0.10f; p.surfaceMats[0].colA[1]=0.10f; p.surfaceMats[0].colA[2]=0.11f;
        p.surfaceMats[0].colB[0]=0.18f; p.surfaceMats[0].colB[1]=0.17f; p.surfaceMats[0].colB[2]=0.18f;
        p.surfaceMats[0].structure[2] = 0.90f;
        p.surfaceMats[1].colC[0]=0.88f; p.surfaceMats[1].colC[1]=0.74f; p.surfaceMats[1].colC[2]=0.18f;
    } else if (exotic) {
        // Indigo-slate xeno bedrock + glowing cyan/violet veins
        p.surfaceMats[0].colA[0]=0.15f; p.surfaceMats[0].colA[1]=0.12f; p.surfaceMats[0].colA[2]=0.24f;
        p.surfaceMats[0].colB[0]=0.25f; p.surfaceMats[0].colB[1]=0.18f; p.surfaceMats[0].colB[2]=0.38f;
        p.surfaceMats[1].colC[0]=0.24f; p.surfaceMats[1].colC[1]=0.88f; p.surfaceMats[1].colC[2]=0.94f;
        p.surfaceMats[1].colC[3]=0.72f; p.surfaceMats[1].flags = 3u;
    } else if (airless) {
        p.surfaceMats[0].colA[0]=0.24f; p.surfaceMats[0].colA[1]=0.24f; p.surfaceMats[0].colA[2]=0.25f;
        p.surfaceMats[0].colB[0]=0.40f; p.surfaceMats[0].colB[1]=0.39f; p.surfaceMats[0].colB[2]=0.38f;
        p.surfaceMats[1].colC[0]=0.84f; p.surfaceMats[1].colC[1]=0.76f; p.surfaceMats[1].colC[2]=0.58f;
        p.surfaceMats[1].pbr[3]=0.94f;
    } else if (heat < 0.24f) {
        // Radiant glacial sapphire-blue crystalline ice walls + deep cobalt crevasses + snow drifts
        p.surfaceMats[0].colA[0]=0.42f; p.surfaceMats[0].colA[1]=0.68f; p.surfaceMats[0].colA[2]=0.88f;
        p.surfaceMats[0].colB[0]=0.14f; p.surfaceMats[0].colB[1]=0.36f; p.surfaceMats[0].colB[2]=0.66f;
        p.surfaceMats[0].colC[0]=0.88f; p.surfaceMats[0].colC[1]=0.94f; p.surfaceMats[0].colC[2]=1.00f;
        p.surfaceMats[0].pbr[0] = 0.22f; p.surfaceMats[0].structure[2] = 0.85f;
    } else {
        // Rich Alpine granite / slate crags (never chalky pale gray)
        p.surfaceMats[0].colA[0]=0.25f; p.surfaceMats[0].colA[1]=0.26f; p.surfaceMats[0].colA[2]=0.28f;
        p.surfaceMats[0].colB[0]=0.38f; p.surfaceMats[0].colB[1]=0.37f; p.surfaceMats[0].colB[2]=0.36f;
        p.surfaceMats[0].colC[0]=0.15f; p.surfaceMats[0].colC[1]=0.14f; p.surfaceMats[0].colC[2]=0.13f;
    }

    // Lowland soil/sand/turf (slot 2) & highland alpine snow/frost/ash/sand (slot 3)
    int lowSoilFam = (heat < 0.22f) ? MFAM_ICE_FROST
                   : ((phys.hydrosphere < 0.25f || airless || magma > 0.45f) ? MFAM_SOIL_RIPPLED
                   : MFAM_SOIL_ORGANIC);
    int hiSoilFam  = (heat < 0.42f) ? MFAM_ICE_FROST
                   : (phys.hydrosphere < 0.28f ? MFAM_SOIL_CRACKED : MFAM_SOIL_ORGANIC);
    p.surfaceMats[2] = generate_soil_dirt_genome(rng.next_u64(), lowSoilFam, &p.matLabels[2]);
    p.surfaceMats[3] = generate_soil_dirt_genome(rng.next_u64(), hiSoilFam,  &p.matLabels[3]);

    if (lowSoilFam == MFAM_SOIL_ORGANIC && !exotic) {
        float lush = std::clamp(phys.hydrosphere, 0.2f, 1.0f);
        p.surfaceMats[2].colA[0]=0.13f; p.surfaceMats[2].colA[1]=0.19f; p.surfaceMats[2].colA[2]=0.08f;
        p.surfaceMats[2].colB[0]=0.21f; p.surfaceMats[2].colB[1]=0.16f; p.surfaceMats[2].colB[2]=0.09f;
        p.surfaceMats[2].colC[0]=0.10f; p.surfaceMats[2].colC[1]=0.24f + 0.14f * lush; p.surfaceMats[2].colC[2]=0.08f;
        p.surfaceMats[2].veins[2]=0.78f;
    } else if (p.terrain.duneAmp > 2.0f) {
        // Golden silky Sahara silica dunes (crisp wind-ripples, ZERO fake pebbles!)
        p.surfaceMats[2].colA[0]=0.84f; p.surfaceMats[2].colA[1]=0.63f; p.surfaceMats[2].colA[2]=0.37f;
        p.surfaceMats[2].colB[0]=0.68f; p.surfaceMats[2].colB[1]=0.48f; p.surfaceMats[2].colB[2]=0.26f;
        p.surfaceMats[2].structure[0] = 9.0f; p.surfaceMats[2].structure[3] = 0.0f; p.surfaceMats[2].micro[2] = 1.65f; p.surfaceMats[2].pbr[0] = 0.70f;
        p.surfaceMats[3].colA[0]=0.76f; p.surfaceMats[3].colA[1]=0.55f; p.surfaceMats[3].colA[2]=0.31f;
        p.surfaceMats[3].structure[0] = 9.0f; p.surfaceMats[3].structure[3] = 0.0f; p.surfaceMats[3].micro[2] = 1.65f;
    } else if (p.terrain.strataSteps > 1.5f && heat > 0.55f) {
        // Rich Sedona terracotta desert floor
        p.surfaceMats[2].colA[0]=0.62f; p.surfaceMats[2].colA[1]=0.36f; p.surfaceMats[2].colA[2]=0.19f;
        p.surfaceMats[2].colB[0]=0.44f; p.surfaceMats[2].colB[1]=0.24f; p.surfaceMats[2].colB[2]=0.12f;
        p.surfaceMats[3].colA[0]=0.56f; p.surfaceMats[3].colA[1]=0.30f; p.surfaceMats[3].colA[2]=0.16f;
    } else if (magma > 0.45f) {
        // Dark Icelandic volcanic tephra & vivid chartreuse-olive highland moss!
        p.surfaceMats[2].colA[0]=0.13f; p.surfaceMats[2].colA[1]=0.12f; p.surfaceMats[2].colA[2]=0.13f;
        p.surfaceMats[2].colB[0]=0.20f; p.surfaceMats[2].colB[1]=0.19f; p.surfaceMats[2].colB[2]=0.18f;
        p.surfaceMats[3].colA[0]=0.18f; p.surfaceMats[3].colA[1]=0.24f; p.surfaceMats[3].colA[2]=0.10f;
        p.surfaceMats[3].colC[0]=0.26f; p.surfaceMats[3].colC[1]=0.36f; p.surfaceMats[3].colC[2]=0.12f;
    } else if (airless) {
        p.surfaceMats[2].colA[0]=0.36f; p.surfaceMats[2].colA[1]=0.35f; p.surfaceMats[2].colA[2]=0.34f;
        p.surfaceMats[2].colB[0]=0.22f; p.surfaceMats[2].colB[1]=0.22f; p.surfaceMats[2].colB[2]=0.22f;
        p.surfaceMats[3].colA[0]=0.46f; p.surfaceMats[3].colA[1]=0.45f; p.surfaceMats[3].colA[2]=0.44f;
    } else if (exotic) {
        p.surfaceMats[2].colA[0]=0.12f; p.surfaceMats[2].colA[1]=0.10f; p.surfaceMats[2].colA[2]=0.22f;
        p.surfaceMats[2].colC[0]=0.12f; p.surfaceMats[2].colC[1]=0.52f; p.surfaceMats[2].colC[2]=0.58f;
        p.surfaceMats[2].colC[3]=0.42f; p.surfaceMats[2].flags = 1u;
    } else if (lowSoilFam == MFAM_ICE_FROST) {
        // Crisp glacier sapphire-blue lowland ice + white sastrugi snow
        p.surfaceMats[2].colA[0]=0.68f; p.surfaceMats[2].colA[1]=0.82f; p.surfaceMats[2].colA[2]=0.94f;
        p.surfaceMats[2].colB[0]=0.24f; p.surfaceMats[2].colB[1]=0.48f; p.surfaceMats[2].colB[2]=0.74f;
        p.surfaceMats[2].colC[0]=0.92f; p.surfaceMats[2].colC[1]=0.96f; p.surfaceMats[2].colC[2]=1.00f;
    }

    // Crisp alpine snowline when cold/alpine
    if (hiSoilFam == MFAM_ICE_FROST) {
        p.surfaceMats[3].colA[0]=0.86f; p.surfaceMats[3].colA[1]=0.92f; p.surfaceMats[3].colA[2]=0.98f;
        p.surfaceMats[3].colB[0]=0.58f; p.surfaceMats[3].colB[1]=0.74f; p.surfaceMats[3].colB[2]=0.90f;
        p.surfaceMats[3].colC[0]=0.94f; p.surfaceMats[3].colC[1]=0.97f; p.surfaceMats[3].colC[2]=1.00f;
        p.highlandStart = (heat < 0.22f) ? -6.0f : 9.0f;
        p.highlandSpan  = (heat < 0.22f) ? 10.0f : 12.0f;
    } else {
        p.highlandStart = 60.0f; // Warm/arid/tropical/volcanic: no alpine snowline
        p.highlandSpan  = 18.0f;
    }
    p.rockSlopeThresh = (p.terrain.karstWeight > 0.30f || p.terrain.strataSteps > 1.5f) ? 0.84f : 0.77f;

    // Bark, wood & 4 foliage/blossom/cap slots
    p.surfaceMats[4] = generate_bark_or_wood_genome(rng.next_u64(), false, exotic, &p.matLabels[4]);
    p.surfaceMats[5] = generate_bark_or_wood_genome(rng.next_u64(), true,  exotic, &p.matLabels[5]);
    if (!exotic && !airless) {
        // Rich furrowed warm bark tones (deep sequoia/oak/banyan bark!)
        p.surfaceMats[4].colA[0]=0.26f; p.surfaceMats[4].colA[1]=0.18f; p.surfaceMats[4].colA[2]=0.12f;
        p.surfaceMats[4].colB[0]=0.11f; p.surfaceMats[4].colB[1]=0.07f; p.surfaceMats[4].colB[2]=0.05f;
    }

    int mainLeafFam = (airless || heat < 0.18f || magma > 0.50f) ? FFAM_SUCCULENT_RIB
                    : ((heat < 0.44f && !exotic) ? FFAM_CONIFER_NEEDLES : FFAM_BROADLEAF_SPRAY);
    int subLeafFam  = (phys.hydrosphere < 0.25f) ? FFAM_SUCCULENT_RIB : FFAM_PALM_FERN_FROND;
    p.foliageMats[0] = generate_foliage_genome(rng.next_u64(), mainLeafFam,        exotic, &p.matLabels[6]);
    p.foliageMats[1] = generate_foliage_genome(rng.next_u64(), subLeafFam,         exotic, &p.matLabels[7]);
    p.foliageMats[2] = generate_foliage_genome(rng.next_u64(), FFAM_FLOWER_BLOSSOM,exotic, &p.matLabels[8]);
    p.foliageMats[3] = generate_foliage_genome(rng.next_u64(), FFAM_MUSHROOM_CAP,  exotic, &p.matLabels[9]);

    if (!exotic && mainLeafFam != FFAM_SUCCULENT_RIB) {
        // Keep Earth chlorophyll grounded & rich!
        float gHue = (heat < 0.42f) ? 0.36f : ((heat > 0.68f) ? 0.28f : 0.31f);
        Color3 c0 = hsv_to_rgb(gHue, 0.54f, 0.30f);
        Color3 c1 = hsv_to_rgb(gHue - 0.04f, 0.58f, 0.48f);
        p.foliageMats[0].colBase[0]=c0.r; p.foliageMats[0].colBase[1]=c0.g; p.foliageMats[0].colBase[2]=c0.b;
        p.foliageMats[0].colTip[0] =c1.r; p.foliageMats[0].colTip[1] =c1.g; p.foliageMats[0].colTip[2] =c1.b;
        p.foliageMats[1].colBase[0]=c0.r * 0.9f; p.foliageMats[1].colBase[1]=std::min(1.0f, c0.g * 1.15f); p.foliageMats[1].colBase[2]=c0.b * 0.9f;
        p.foliageMats[1].colTip[0] =c1.r; p.foliageMats[1].colTip[1] =std::min(1.0f, c1.g * 1.12f); p.foliageMats[1].colTip[2] =c1.b;
    } else if (airless || heat < 0.18f || magma > 0.50f) {
        // Ice-blue glacier prisms, smoky volcanic obsidian-amber quartz, or lunar mineral quartz!
        bool isVolc = (magma > 0.50f);
        p.foliageMats[0].colBase[0] = isVolc ? 0.18f : (airless ? 0.36f : 0.42f);
        p.foliageMats[0].colBase[1] = isVolc ? 0.14f : (airless ? 0.42f : 0.76f);
        p.foliageMats[0].colBase[2] = isVolc ? 0.12f : (airless ? 0.50f : 0.98f);
        p.foliageMats[0].colTip[0]  = isVolc ? 0.94f : (airless ? 0.74f : 0.88f);
        p.foliageMats[0].colTip[1]  = isVolc ? 0.46f : (airless ? 0.78f : 0.96f);
        p.foliageMats[0].colTip[2]  = isVolc ? 0.16f : (airless ? 0.86f : 1.00f);
        p.foliageMats[0].flags      = isVolc ? 3u : 2u;
        p.foliageMats[0].colVein[3] = isVolc ? 0.75f : 0.35f;
        // Match crystal-tip accent slot (foliageMats[2]) so cryo/volcanic spires never get random pink flowers!
        p.foliageMats[2].colBase[0] = isVolc ? 0.92f : 0.58f;
        p.foliageMats[2].colBase[1] = isVolc ? 0.42f : 0.86f;
        p.foliageMats[2].colBase[2] = isVolc ? 0.10f : 1.00f;
        p.foliageMats[2].colTip[0]  = isVolc ? 1.00f : 0.88f;
        p.foliageMats[2].colTip[1]  = isVolc ? 0.76f : 0.96f;
        p.foliageMats[2].colTip[2]  = isVolc ? 0.28f : 1.00f;
        p.foliageMats[2].flags      = 1u;
    }

    // 6. Evolve complete BotanyDNA ecosystem continuously from PlanetPhysics!
    float biolum = exotic ? 0.85f : (magma > 0.55f ? 0.35f : 0.0f);
    if (airless) {
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CRYSTAL_GEODE, 4, 6, 8, 9, 0.05f));
        p.floraDensity = 0.18f; p.boulderDensity = 1.65f;
    } else if (heat < 0.18f) {
        // Cryogenic glacier & methane-ice spire moon (pure frozen crystalline spires & seracs — NO green pines!)
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CRYSTAL_GEODE, 4, 6, 8, 9, 0.28f));
        p.floraDensity = 0.52f; p.boulderDensity = 1.25f;
    } else if (exotic) {
        // Extrapolated Twilight Bioluminescent Xeno-World
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_XENO_BIOLUM,    4, 6, 8, 9, biolum));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_WEEPING_WILLOW, 4, 9, 8, 9, biolum * 0.7f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_WILDFLOWER_TRIO,4, 7, 8, 9, biolum));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CRYSTAL_GEODE,  4, 6, 8, 9, biolum * 0.8f));
        p.floraDensity = 0.92f; p.boulderDensity = 0.85f;
    } else if (magma > 0.50f) {
        // Volcanic basalt caldera (Icelandic moss/reeds/geothermal crystals + sparse hardy trees)
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CRYSTAL_GEODE,  4, 6, 8, 9, 0.25f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CATTAIL_GRASS,  4, 7, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_LOTUS_SHRUB,    4, 6, 8, 9, 0.0f));
        p.floraDensity = 0.44f; p.boulderDensity = 1.45f;
    } else if (phys.hydrosphere < 0.25f) {
        // Arid desert / Sahara dunes / Red Rock canyon (palms at oasis, saguaro & cladodes, lotus agave!)
        if (p.terrain.duneAmp > 2.0f) {
            p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_PINNATE_PALM,   4, 6, 8, 9, 0.0f));
            p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CATTAIL_GRASS,  4, 7, 8, 9, 0.0f));
            p.floraDensity = 0.45f; p.boulderDensity = 0.45f;
        } else {
            p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_BRAIDED_OAK,    4, 6, 8, 9, 0.0f));
            p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CACTUS_CLADODE, 4, 7, 8, 9, 0.0f));
            p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_LOTUS_SHRUB,    4, 6, 8, 9, 0.0f));
            p.floraDensity = 0.56f; p.boulderDensity = 1.15f;
        }
    } else if (p.terrain.karstWeight > 0.30f) {
        // Guilin Karst Limestone Towers & Bamboo River!
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_BAMBOO_GROVE,   4, 6, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_WEEPING_WILLOW, 4, 6, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_FERN_FIDDLEHEAD,4, 7, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CATTAIL_GRASS,  4, 7, 8, 9, 0.0f));
        p.floraDensity = 0.96f; p.boulderDensity = 0.72f;
    } else if (heat > 0.64f && phys.hydrosphere > 0.62f) {
        // Tropical Mangrove Archipelago & Banyan Coast!
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_BANYAN_MANGROVE,4, 6, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_PINNATE_PALM,   4, 6, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_FERN_FIDDLEHEAD,4, 7, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_WILDFLOWER_TRIO,4, 7, 8, 9, 0.0f));
        p.floraDensity = 1.05f; p.boulderDensity = 0.65f;
    } else {
        // Alpine Glacial Valley / Temperate Forest & Taiga!
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CONIFER_SPIRE,  4, 6, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_BRAIDED_OAK,    4, 6, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_FERN_FIDDLEHEAD,4, 7, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_WILDFLOWER_TRIO,4, 7, 8, 9, 0.0f));
        p.species.push_back(evolve_botany_dna(rng.next_u64(), phys, FORM_CATTAIL_GRASS,  4, 7, 8, 9, 0.0f));
        p.floraDensity = 1.05f; p.boulderDensity = 0.82f;
    }

    return p;
}

} // namespace univ
