#pragma once
// =============================================================================
// proc_materials.hpp — Zero-LUT Analytical Blue Noise & GPU Procedural PBR
//                      Material/Atlas Synthesizer (Zero-Copy -> JTC-Direct-BC7)
//
// Compute vs. Cache boundary:
//   - Analytical blue noise (IGN + 3D R-sequence) is pure ALU (0 bytes VRAM).
//   - Micro-grain rock crystals, fracture facets, wood pores, bark fissures,
//     and branching leaf-vein atlases require anisotropic + Toksvig prefiltering
//     and are synthesized 100% on GPU directly into GpuJtcDirectEncoder scratch
//     images, then compressed zero-copy into JTC-Direct-BC7.
// =============================================================================

#include "gpu_jtc_direct_enc.hpp"

#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <shaderc/shaderc.hpp>

namespace procmat {

inline std::vector<uint32_t> compile_glsl_comp(const char* src, const char* name) {
    shaderc::Compiler comp;
    shaderc::CompileOptions opts;
    opts.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
    opts.SetOptimizationLevel(shaderc_optimization_level_performance);
    auto res = comp.CompileGlslToSpv(src, shaderc_glsl_compute_shader, name, opts);
    if (res.GetCompilationStatus() != shaderc_compilation_status_success) {
        throw std::runtime_error(std::string("Compute shader compile error in ") + name + ":\n" + res.GetErrorMessage());
    }
    return {res.cbegin(), res.cend()};
}

// -----------------------------------------------------------------------------
// Shared GLSL snippet: Zero-LUT Analytical Blue Noise + Tileable Voronoi/fBm
// -----------------------------------------------------------------------------
inline const char* GLSL_ANALYTICAL_BLUE_NOISE = R"GLSL(
// Jorge Jimenez's Interleaved Gradient Noise (3 FMAs + 2 fract, 0 LUT, 0 VRAM)
// High-frequency blue-noise spectrum on integer 2D pixel/texel grids.
float interleavedGradientNoise(vec2 coord) {
    return fract(52.9829189 * fract(0.06711056 * coord.x + 0.00583715 * coord.y));
}

// 3D Plastic-Constant Low-Discrepancy R-Sequence on an integer 3D lattice (1 dot3 + 1 fract).
// Gives blue-noise-like local discrepancy across 3D cuts/fractures without any 3D LUT.
float r3LatticeNoise(vec3 cell) {
    return fract(dot(cell, vec3(0.754877666, 0.569840291, 0.430159709)));
}

// Analytical fwidth-faded 3D micro-sparkle / grit (zero aliasing at distance).
// Returns centered [-0.5, 0.5] value that smoothly attenuates to 0 when cell size < 1.5 screen px.
float blueNoise3DMicro(vec3 p, float freq) {
    vec3 q = p * freq;
    vec3 fw = fwidth(q);
    float footprint = max(max(fw.x, fw.y), fw.z);
    float fade = 1.0 - smoothstep(0.35, 1.35, footprint);
    if (fade <= 0.001) return 0.0;
    vec3 cell = floor(q);
    float n = r3LatticeNoise(cell);
    return (n - 0.5) * fade;
}
)GLSL";

enum ProcMatId : int {
    PMAT_GRANITE_GRAIN    = 0, // Crystalline quartz/feldspar/biotite interior & terrain rock
    PMAT_BASALT_FRACTURE  = 1, // Dark volcanic angular fracture rock & crater rock
    PMAT_SANDSTONE_GRIT   = 2, // Warm silica sand grit & sedimentary micro-layers
    PMAT_REGOLITH_VOLC    = 3, // Ashy volcanic regolith / scoria dust & pebbles
    PMAT_MOSS_LICHEN      = 4, // Weathered alpine crust & moss/lichen tufts
    PMAT_WOOD_FIBER       = 5, // Anisotropic elongated wood fibers & microscopic vessel pores
    PMAT_TREE_BARK        = 6, // Seamless deeply furrowed bark + sheltered crevice moss
    PMAT_LEAF_ATLAS       = 7, // Branching leaf cluster atlas (ch6=alpha cutout, ch7=translucency)
    PMAT_COUNT            = 8
};

inline const char* proc_mat_name(int id) {
    static const char* kNames[PMAT_COUNT] = {
        "granite_grain", "basalt_fracture", "sandstone_grit", "regolith_volc",
        "moss_lichen", "wood_fiber", "tree_bark", "leaf_atlas"
    };
    return (id >= 0 && id < PMAT_COUNT) ? kNames[id] : "unknown";
}

// -----------------------------------------------------------------------------
// GPU Compute Shaders: 2-Pass Synthesis (Height/Fields -> Normals + 8-ch PBR)
// -----------------------------------------------------------------------------
inline const char* SHADER_PROCMAT_PASS1 = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

// Intermediate scratch:
//   imgA = (albedo.r, albedo.g, albedo.b, height)
//   imgB = (roughness, metallic_or_alpha, ch7_extra, normalStrength)
layout(set = 0, binding = 0, rgba16f) writeonly uniform image2D imgA;
layout(set = 0, binding = 1, rgba16f) writeonly uniform image2D imgB;

layout(push_constant) uniform PC {
    int W, H, matId, seed;
} pc;

float interleavedGradientNoise(vec2 coord) {
    return fract(52.9829189 * fract(0.06711056 * coord.x + 0.00583715 * coord.y));
}

// Periodic integer hashes for guaranteed seamless tiling!
vec2 hash22p(ivec2 p, ivec2 per, int s) {
    ivec2 q = ((p % per) + per) % per;
    uint x = uint(q.x) * 374761393u + uint(q.y) * 668265263u + uint(s) * 2147483647u;
    x = (x ^ (x >> 13u)) * 1274126177u;
    uint y = x * 1664525u + 1013904223u;
    return vec2(float(x & 0xFFFFu), float(y & 0xFFFFu)) / 65535.0;
}

float hash12p(ivec2 p, ivec2 per, int s) {
    return hash22p(p, per, s).x;
}

float valueNoiseTile(vec2 uv, ivec2 per, int s) {
    vec2 g = uv * vec2(per);
    ivec2 i = ivec2(floor(g));
    vec2 f = fract(g);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash12p(i + ivec2(0, 0), per, s);
    float b = hash12p(i + ivec2(1, 0), per, s);
    float c = hash12p(i + ivec2(0, 1), per, s);
    float d = hash12p(i + ivec2(1, 1), per, s);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmTile(vec2 uv, ivec2 basePer, int oct, int s) {
    float v = 0.0, a = 0.5, norm = 0.0;
    ivec2 per = basePer;
    for (int o = 0; o < oct; ++o) {
        v += a * valueNoiseTile(uv, per, s + o * 17);
        norm += a;
        per *= 2;
        a *= 0.5;
    }
    return v / max(norm, 1e-5);
}

// Tileable Voronoi returning vec4(f1, f2 - f1, cellId, facetTilt)
vec4 voronoiTile(vec2 uv, ivec2 per, int s) {
    vec2 g = uv * vec2(per);
    ivec2 ip = ivec2(floor(g));
    vec2 fp = fract(g);
    float d1 = 1e9, d2 = 1e9;
    float cid = 0.0;
    vec2 bestDiff = vec2(0.0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            ivec2 cell = ip + ivec2(dx, dy);
            vec2 rnd = hash22p(cell, per, s);
            vec2 diff = vec2(dx, dy) + (0.12 + 0.76 * rnd) - fp;
            float d = dot(diff, diff);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                cid = rnd.x * 0.618 + rnd.y * 0.382;
                bestDiff = diff;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    float f1 = sqrt(d1);
    float edge = sqrt(d2) - f1;
    // Planar crystal facet slope from cell ID
    float ang = cid * 6.2831853;
    float facet = clamp(0.5 + 0.5 * dot(bestDiff, vec2(cos(ang), sin(ang))), 0.0, 1.0);
    return vec4(f1, edge, cid, facet);
}

// Single analytical leaf blade SDF in local coords: x in [-1,1], y in [0,1] (stem->tip)
// Returns vec4(insideAlpha, veinHeight, translucency, bladePos)
vec4 evalLeaf(vec2 p, float leafSeed) {
    // Subtle organic bend
    p.x += 0.08 * sin(p.y * 3.14159) * (leafSeed - 0.5);
    float t = clamp(p.y, 0.0, 1.0);
    // Pointed ovate leaf width profile
    float halfW = 0.44 * sin(pow(t, 0.72) * 3.14159265) * (1.0 - 0.15 * t);
    // Crisp serrated leaf teeth along margin
    float serrate = 0.028 * pow(max(0.0, sin(t * 36.0 + abs(p.x) * 6.0)), 1.5) * smoothstep(0.08, 0.25, t) * (1.0 - smoothstep(0.86, 0.99, t));
    float w = max(0.0, halfW + serrate);
    float dBlade = abs(p.x) - w;
    // Short petiole stem at base y in [-0.14, 0.05]
    float dStem = max(abs(p.x) - 0.022, max(-0.14 - p.y, p.y - 0.06));
    float d = min(max(dBlade, max(-p.y, p.y - 1.0)), dStem);
    float alpha = 1.0 - smoothstep(-0.012, 0.012, d);

    // Central midrib + branching curved lateral veins
    float midrib = exp(-pow(abs(p.x) / (0.022 * (1.05 - 0.75 * t)), 2.0));
    float sideY = p.y - abs(p.x) * (0.85 + 0.35 * t);
    float latPhase = fract(sideY * 7.5);
    float latDist = abs(latPhase - 0.5) * 2.0;
    float latVein = exp(-pow(latDist / 0.14, 2.0)) * smoothstep(0.03, 0.12, abs(p.x)) * (1.0 - smoothstep(0.75, 0.98, abs(p.x) / max(w, 0.01)));
    // Tertiary micro-vein network
    float microVein = 0.25 * (1.0 - abs(sin(p.x * 48.0 + p.y * 22.0) * sin(p.y * 42.0 - p.x * 18.0)));
    float veinH = clamp(0.18 + 0.55 * midrib + 0.30 * latVein + 0.10 * microVein, 0.0, 1.0);
    // Translucency: thin blade transmits sunlight strongly, thick woody veins/stem block it
    float trans = clamp((0.82 - 0.55 * midrib - 0.28 * latVein) * smoothstep(-0.02, 0.08, p.y), 0.05, 0.95);
    return vec4(alpha, veinH, trans, t);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(pc.W, pc.H);
    float ign = interleavedGradientNoise(vec2(px) + float(pc.seed) * 13.7);
    float ign2 = interleavedGradientNoise(vec2(px.yx) + float(pc.seed) * 29.3 + 7.1);

    vec3 albedo = vec3(0.5);
    float height = 0.5;
    float rough = 0.7;
    float metOrAlpha = 0.0;
    float ch7 = 0.5;
    float nStrength = 1.6;

    if (pc.matId == 0) {
        // PMAT_GRANITE_GRAIN: Multi-scale crystalline quartz/feldspar/biotite micro-facets (2-4 px crystals)
        vec4 vCoarse = voronoiTile(uv, ivec2(24, 24), pc.seed + 1);
        vec4 vMed    = voronoiTile(uv, ivec2(56, 56), pc.seed + 2);
        vec4 vFine   = voronoiTile(uv, ivec2(112, 112), pc.seed + 3);
        float macroN = fbmTile(uv, ivec2(8, 8), 4, pc.seed + 10);

        // Mineral classification per crystal grain: feldspar (warm cream/pink), quartz (translucent grey), biotite (dark mica)
        float mSel = fract(vMed.z * 3.7 + vFine.z * 1.9);
        vec3 colFeldspar = mix(vec3(0.56, 0.50, 0.45), vec3(0.64, 0.55, 0.48), vMed.z);
        vec3 colQuartz   = mix(vec3(0.46, 0.47, 0.49), vec3(0.58, 0.59, 0.61), vFine.w);
        vec3 colBiotite  = mix(vec3(0.11, 0.11, 0.12), vec3(0.20, 0.19, 0.18), vFine.z);
        vec3 crystal = (mSel < 0.48) ? colFeldspar : ((mSel < 0.80) ? colQuartz : colBiotite);

        // Subtle grain boundary shadow + analytical blue-noise sub-grain sparkle
        float crevice = smoothstep(0.0, 0.16, vCoarse.y) * (0.65 + 0.35 * smoothstep(0.0, 0.18, vMed.y));
        albedo = crystal * (0.78 + 0.28 * macroN) * (0.72 + 0.28 * crevice);
        albedo += (ign - 0.5) * 0.045;

        height = clamp(0.35 * vCoarse.w * crevice + 0.35 * vMed.w + 0.20 * vFine.w + 0.10 * macroN, 0.0, 1.0);
        // Biotite & quartz cleavage planes are smoother (micro-specular!), boundaries are matte
        float isMica = step(0.80, mSel);
        float isQuartz = step(0.48, mSel) * (1.0 - isMica);
        rough = clamp(0.76 - 0.34 * isMica - 0.18 * isQuartz + 0.16 * (1.0 - crevice) + (ign2 - 0.5) * 0.06, 0.24, 0.96);
        metOrAlpha = 0.04 * isMica;
        ch7 = height;
        nStrength = 2.6;
    } else if (pc.matId == 1) {
        // PMAT_BASALT_FRACTURE: Dark volcanic angular facets + micro-vesicles + dusty fissures
        vec4 v1 = voronoiTile(uv, ivec2(16, 16), pc.seed + 21);
        vec4 v2 = voronoiTile(uv, ivec2(40, 40), pc.seed + 22);
        vec4 vPore = voronoiTile(uv, ivec2(96, 96), pc.seed + 23);
        float warp = fbmTile(uv, ivec2(12, 12), 4, pc.seed + 24);

        float crack = 1.0 - smoothstep(0.015, 0.11, v1.y);
        float subCrack = 1.0 - smoothstep(0.01, 0.08, v2.y);
        float vesicle = 1.0 - smoothstep(0.08, 0.24, vPore.x);
        vec3 baseCol = mix(vec3(0.13, 0.135, 0.145), vec3(0.24, 0.23, 0.22), v1.z * 0.6 + warp * 0.4);
        vec3 dustCol = vec3(0.29, 0.26, 0.23);
        albedo = mix(baseCol, dustCol, 0.55 * crack + 0.25 * subCrack);
        albedo *= (1.0 - 0.38 * vesicle);
        albedo += (ign - 0.5) * 0.03;

        height = clamp(0.48 * v1.w + 0.26 * v2.w + 0.18 * warp - 0.35 * crack - 0.18 * subCrack - 0.22 * vesicle, 0.0, 1.0);
        rough = clamp(0.58 + 0.28 * crack + 0.14 * vesicle - 0.14 * v2.w + (ign2 - 0.5) * 0.06, 0.30, 0.96);
        metOrAlpha = 0.02;
        ch7 = height;
        nStrength = 3.0;
    } else if (pc.matId == 2) {
        // PMAT_SANDSTONE_GRIT: Warm sedimentary silica grains + cross-bedding ripples
        float rippleWarp = fbmTile(uv, ivec2(6, 6), 3, pc.seed + 31);
        vec2 suv = uv + vec2(0.0, 0.035 * (rippleWarp - 0.5));
        float bed = 0.5 + 0.5 * sin(suv.y * 6.2831853 * 10.0 + rippleWarp * 4.0);
        vec4 vSand = voronoiTile(uv, ivec2(96, 96), pc.seed + 32);
        vec4 vPeb  = voronoiTile(uv, ivec2(32, 32), pc.seed + 33);
        float fineN = fbmTile(uv, ivec2(24, 24), 4, pc.seed + 34);

        vec3 colLight = vec3(0.73, 0.57, 0.39);
        vec3 colOchre = vec3(0.58, 0.37, 0.23);
        albedo = mix(colOchre, colLight, 0.35 + 0.45 * bed + 0.20 * vSand.z);
        albedo *= (0.86 + 0.24 * fineN);
        albedo += (ign - 0.5) * 0.055;

        height = clamp(0.32 * bed + 0.32 * (1.0 - vSand.x) + 0.20 * fineN + 0.16 * vPeb.w, 0.0, 1.0);
        rough = clamp(0.80 + 0.12 * (1.0 - bed) - 0.12 * step(0.86, vSand.z) + (ign2 - 0.5) * 0.07, 0.52, 0.98);
        metOrAlpha = 0.0;
        ch7 = height;
        nStrength = 2.0;
    } else if (pc.matId == 3) {
        // PMAT_REGOLITH_VOLC: Ashy lunar/volcanic regolith, clinkers, micro-craters & pebbles
        vec4 vPeb = voronoiTile(uv, ivec2(20, 20), pc.seed + 41);
        vec4 vGrit = voronoiTile(uv, ivec2(80, 80), pc.seed + 42);
        float ash = fbmTile(uv, ivec2(10, 10), 5, pc.seed + 43);

        // Occasional embedded gravel/scoria pebbles
        float isPebble = smoothstep(0.34, 0.16, vPeb.x) * step(0.52, vPeb.z);
        vec3 ashCol = mix(vec3(0.24, 0.22, 0.20), vec3(0.38, 0.34, 0.30), ash);
        vec3 pebCol = mix(vec3(0.16, 0.15, 0.15), vec3(0.33, 0.28, 0.24), vPeb.w);
        albedo = mix(ashCol, pebCol, isPebble);
        albedo += (ign - 0.5) * 0.045;

        height = clamp(0.45 * ash + 0.22 * (1.0 - vGrit.x) + 0.35 * isPebble * (1.0 - vPeb.x * 2.0), 0.0, 1.0);
        rough = clamp(0.86 - 0.16 * isPebble + (ign2 - 0.5) * 0.06, 0.58, 0.98);
        metOrAlpha = 0.0;
        ch7 = height;
        nStrength = 2.2;
    } else if (pc.matId == 4) {
        // PMAT_MOSS_LICHEN: Organic mossy turf & alpine lichen tufts over weathered stone
        float clump = fbmTile(uv, ivec2(8, 8), 4, pc.seed + 51);
        vec4 vTuft = voronoiTile(uv, ivec2(48, 48), pc.seed + 52);
        vec4 vMicro = voronoiTile(uv, ivec2(112, 112), pc.seed + 53);
        float soil = smoothstep(0.34, 0.56, clump);

        vec3 dirtCol = mix(vec3(0.22, 0.18, 0.13), vec3(0.30, 0.25, 0.19), vTuft.z);
        vec3 mossDark = vec3(0.13, 0.24, 0.09);
        vec3 mossBright = vec3(0.28, 0.40, 0.14);
        vec3 lichenCol = vec3(0.42, 0.45, 0.26);
        vec3 mossCol = mix(mossDark, mossBright, clamp(vTuft.w * 0.65 + (1.0 - vMicro.x) * 0.5, 0.0, 1.0));
        mossCol = mix(mossCol, lichenCol, smoothstep(0.72, 0.90, clump) * 0.65);

        albedo = mix(dirtCol, mossCol, soil) + (ign - 0.5) * 0.04;
        height = clamp(0.25 * (1.0 - soil) + soil * (0.45 + 0.32 * (1.0 - vTuft.x) + 0.23 * (1.0 - vMicro.x)), 0.0, 1.0);
        rough = clamp(0.88 - 0.06 * soil + (ign2 - 0.5) * 0.06, 0.72, 0.98);
        metOrAlpha = 0.0;
        ch7 = height;
        nStrength = 2.4;
    } else if (pc.matId == 5) {
        // PMAT_WOOD_FIBER: Pure anisotropic tracheid fibers + vessel pores + medullary rays
        // (Neutral warm-tan modulation so runtime 3D cylindrical growth rings & knots stay clean!)
        float fiber1 = fbmTile(uv, ivec2(64, 6), 3, pc.seed + 61);
        float fiber2 = fbmTile(uv, ivec2(128, 12), 2, pc.seed + 62);
        vec4 vPore   = voronoiTile(uv, ivec2(96, 16), pc.seed + 63);
        float ray    = fbmTile(uv, ivec2(8, 48), 2, pc.seed + 64);

        float pore = 1.0 - smoothstep(0.06, 0.22, vPore.x);
        float rayFlecks = smoothstep(0.68, 0.85, ray);

        vec3 baseWood = mix(vec3(0.56, 0.43, 0.29), vec3(0.68, 0.54, 0.38), fiber1 * 0.65 + fiber2 * 0.35);
        baseWood = mix(baseWood, vec3(0.30, 0.21, 0.13), 0.72 * pore);
        baseWood = mix(baseWood, vec3(0.74, 0.62, 0.46), 0.22 * rayFlecks);
        albedo = baseWood + (ign - 0.5) * 0.025;

        height = clamp(0.55 + 0.24 * (fiber1 - 0.5) + 0.16 * (fiber2 - 0.5) - 0.38 * pore + 0.08 * rayFlecks, 0.0, 1.0);
        rough = clamp(0.56 + 0.28 * pore - 0.10 * rayFlecks + 0.08 * (1.0 - fiber1) + (ign2 - 0.5) * 0.05, 0.32, 0.94);
        metOrAlpha = 0.0;
        ch7 = height;
        nStrength = 1.8;
    } else if (pc.matId == 6) {
        // PMAT_TREE_BARK: Deep vertical furrowed bark plates + flaky ridges + crevice moss
        float warpX = (fbmTile(uv, ivec2(6, 4), 3, pc.seed + 71) - 0.5) * 0.08;
        vec2 buv = fract(uv + vec2(warpX, 0.0));
        vec4 vPlate = voronoiTile(buv, ivec2(14, 5), pc.seed + 72);
        float ridge = fbmTile(buv, ivec2(28, 8), 4, pc.seed + 73);
        float flake = fbmTile(buv, ivec2(12, 24), 3, pc.seed + 74);

        float fissure = 1.0 - smoothstep(0.02, 0.22, vPlate.y);
        float plateH = clamp((1.0 - fissure) * (0.58 + 0.28 * ridge + 0.14 * flake) + fissure * 0.12 * ridge, 0.0, 1.0);
        float mossPatch = smoothstep(0.56, 0.76, fbmTile(uv, ivec2(6, 6), 3, pc.seed + 75)) * smoothstep(0.55, 0.22, plateH);

        vec3 outerBark = mix(vec3(0.24, 0.18, 0.14), vec3(0.36, 0.29, 0.23), ridge * 0.7 + vPlate.z * 0.3);
        vec3 innerBark = vec3(0.11, 0.075, 0.055);
        vec3 mossCol   = vec3(0.17, 0.29, 0.11);
        albedo = mix(outerBark, innerBark, fissure);
        albedo = mix(albedo, mossCol, mossPatch * 0.85);
        albedo += (ign - 0.5) * 0.035;

        height = plateH;
        rough = clamp(0.84 + 0.10 * fissure - 0.08 * flake + (ign2 - 0.5) * 0.06, 0.66, 0.98);
        metOrAlpha = 0.0;
        ch7 = height;
        nStrength = 3.4;
    } else {
        // PMAT_LEAF_ATLAS: Rich 5-leaf botanical spray cluster (ch6 = crisp alpha cutout, ch7 = translucency)
        // Central woody twig
        float twigX = (uv.x - 0.5) + 0.025 * sin(uv.y * 9.0);
        float dTwig = max(abs(twigX) - 0.016 * (1.2 - 0.6 * uv.y), max(0.04 - uv.y, uv.y - 0.86));
        float bestAlpha = 1.0 - smoothstep(-0.008, 0.008, dTwig);
        float bestH = bestAlpha * 0.45;
        float bestTrans = 0.05;
        vec3 bestCol = vec3(0.26, 0.18, 0.11);
        float bestRough = 0.78;

        // 5 overlapping leaves arranged along the spray
        const vec4 kLeaves[5] = vec4[5](
            vec4(0.50, 0.42,  0.00, 0.54), // top central leaf
            vec4(0.49, 0.32, -0.78, 0.44), // upper-left
            vec4(0.51, 0.34,  0.76, 0.44), // upper-right
            vec4(0.49, 0.14, -1.05, 0.40), // lower-left
            vec4(0.51, 0.16,  1.02, 0.40)  // lower-right
        );
        float fineBio = fbmTile(uv, ivec2(32, 32), 3, pc.seed + 81);
        for (int i = 0; i < 5; ++i) {
            vec2 org = kLeaves[i].xy;
            float ang = kLeaves[i].z;
            float scl = kLeaves[i].w;
            vec2 d = (uv - org) / scl;
            float ca = cos(ang), sa = sin(ang);
            vec2 lp = vec2(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
            vec4 lf = evalLeaf(lp, float(i) * 0.23 + 0.15);
            if (lf.x > 0.02 && (lf.x >= bestAlpha * 0.8 || i == 0)) {
                float blend = clamp(lf.x, 0.0, 1.0);
                // Natural chlorophyll variation from stem to tip + leaf-to-leaf tint
                vec3 cBase = mix(vec3(0.11, 0.27, 0.06), vec3(0.23, 0.42, 0.09), lf.w * 0.65 + fineBio * 0.35);
                cBase = mix(cBase, vec3(0.32, 0.46, 0.13), float(i % 2) * 0.22);
                // Brighter yellow-green veins
                cBase = mix(cBase, vec3(0.34, 0.48, 0.15), smoothstep(0.45, 0.85, lf.y) * 0.45);
                bestCol = mix(bestCol, cBase, blend);
                bestH = mix(bestH, lf.y, blend);
                bestTrans = mix(bestTrans, lf.z, blend);
                bestRough = mix(bestRough, 0.44 + 0.18 * (1.0 - lf.y), blend);
                bestAlpha = max(bestAlpha, lf.x);
            }
        }
        // Color bleed into transparent background so mipmaps never get black fringes!
        vec3 bleedCol = vec3(0.16, 0.32, 0.08);
        albedo = mix(bleedCol, bestCol, smoothstep(0.05, 0.45, bestAlpha)) + (ign - 0.5) * 0.02;
        height = bestH;
        rough = clamp(bestRough + (ign2 - 0.5) * 0.04, 0.30, 0.88);
        metOrAlpha = clamp(bestAlpha, 0.0, 1.0); // ch6 = crisp alpha cutout!
        ch7 = clamp(bestTrans, 0.0, 1.0);        // ch7 = subsurface translucency!
        nStrength = 1.6;
    }

    imageStore(imgA, px, vec4(clamp(albedo, 0.0, 1.0), clamp(height, 0.0, 1.0)));
    imageStore(imgB, px, vec4(rough, metOrAlpha, ch7, nStrength));
}
)GLSL";

inline const char* SHADER_PROCMAT_PASS2 = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) readonly uniform image2D imgA;
layout(set = 0, binding = 1, rgba16f) readonly uniform image2D imgB;
layout(set = 0, binding = 2, rgba8)   writeonly uniform image2D dstY0;
layout(set = 0, binding = 3, rgba8)   writeonly uniform image2D dstY1;

layout(push_constant) uniform PC {
    int W, H, wrapMode, pad;
} pc;

ivec2 addr(ivec2 p) {
    if (pc.wrapMode != 0) {
        return ivec2((p.x + pc.W) % pc.W, (p.y + pc.H) % pc.H);
    }
    return clamp(p, ivec2(0), ivec2(pc.W - 1, pc.H - 1));
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;

    vec4 a = imageLoad(imgA, px);
    vec4 b = imageLoad(imgB, px);

    // 3x3 Sobel height-to-normal (tileable wrap for micro-grain, clamped for leaf atlas)
    float hL  = imageLoad(imgA, addr(px + ivec2(-1,  0))).a;
    float hR  = imageLoad(imgA, addr(px + ivec2( 1,  0))).a;
    float hD  = imageLoad(imgA, addr(px + ivec2( 0, -1))).a;
    float hU  = imageLoad(imgA, addr(px + ivec2( 0,  1))).a;
    float hLD = imageLoad(imgA, addr(px + ivec2(-1, -1))).a;
    float hRD = imageLoad(imgA, addr(px + ivec2( 1, -1))).a;
    float hLU = imageLoad(imgA, addr(px + ivec2(-1,  1))).a;
    float hRU = imageLoad(imgA, addr(px + ivec2( 1,  1))).a;

    float dX = (hRD + 2.0 * hR + hRU) - (hLD + 2.0 * hL + hLU);
    float dY = (hLU + 2.0 * hU + hRU) - (hLD + 2.0 * hD + hRD);
    float str = b.w;
    vec3 n = normalize(vec3(-dX * str, -dY * str, 1.0));

    vec4 y0 = vec4(clamp(a.rgb, 0.0, 1.0), clamp(n.x * 0.5 + 0.5, 0.0, 1.0));
    vec4 y1 = vec4(clamp(n.y * 0.5 + 0.5, 0.0, 1.0), clamp(b.x, 0.0, 1.0), clamp(b.y, 0.0, 1.0), clamp(b.z, 0.0, 1.0));
    imageStore(dstY0, px, y0);
    imageStore(dstY1, px, y1);
}
)GLSL";

// -----------------------------------------------------------------------------
// Material GPU record for runtime rendering (DirectBC7 + latent means for hex-tiling)
// -----------------------------------------------------------------------------
struct alignas(16) PlanetMatGPU {
    float M0[8][4];      // 128 B
    float M1[8][4];      // 128 B
    float bias[8];       //  32 B
    float latMean0[4];   //  16 B  (normalized [0,1] mean of BC7 Plane 0 for variance-preserving hex-tiling)
    float latMean1[4];   //  16 B  (normalized [0,1] mean of BC7 Plane 1 for variance-preserving hex-tiling)
    uint32_t tex0Idx;    //   4 B
    uint32_t tex1Idx;    //   4 B
    uint32_t flags;      //   4 B  (bit 0: hasCh7, bit 1: leafCutoutInCh6)
    uint32_t pad;        //   4 B
};                       // Total = 336 B (16-byte aligned)

// -----------------------------------------------------------------------------
// GPU Procedural Material Synthesizer (writes directly into GpuJtcDirectEncoder scratch!)
// -----------------------------------------------------------------------------
class GpuProcMaterialSynth {
public:
    void init(VkPhysicalDevice physDev, VkDevice dev, uint32_t queueFam, VkQueue q,
              uint32_t maxDim, VkImageView encScratchY0, VkImageView encScratchY1) {
        pd = physDev; device = dev; qFamily = queueFam; queue = q; capDim = maxDim;

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qFamily;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmdBuf));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 4; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));

        imgA = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        imgB = create_img(capDim, capDim, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);

        // Transition intermediate images to GENERAL once
        {
            VkCommandBuffer cmd = begin_cmd();
            barrier_img(cmd, imgA.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            barrier_img(cmd, imgB.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            end_submit_wait(cmd);
        }

        auto make_pipe = [&](const char* glsl, const char* name, uint32_t numImg, uint32_t pcBytes,
                             VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
            std::vector<VkDescriptorSetLayoutBinding> b(numImg);
            for (uint32_t i = 0; i < numImg; ++i)
                b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dci.bindingCount = numImg; dci.pBindings = b.data();
            VK_CHECK(vkCreateDescriptorSetLayout(device, &dci, nullptr, &dsl));
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
            plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
            VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pl));
            auto spv = compile_glsl_comp(glsl, name);
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
            VkShaderModule sm = VK_NULL_HANDLE;
            VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &sm));
            VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
            pci.layout = pl;
            VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));
            vkDestroyShaderModule(device, sm, nullptr);
        };

        make_pipe(SHADER_PROCMAT_PASS1, "procmat_p1.comp", 2, 16, dslP1, plP1, pipeP1);
        make_pipe(SHADER_PROCMAT_PASS2, "procmat_p2.comp", 4, 16, dslP2, plP2, pipeP2);

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descPool; dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dslP1; VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &dsP1));
        dsai.pSetLayouts = &dslP2; VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &dsP2));

        VkDescriptorImageInfo iA{VK_NULL_HANDLE, imgA.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iB{VK_NULL_HANDLE, imgB.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iY0{VK_NULL_HANDLE, encScratchY0, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iY1{VK_NULL_HANDLE, encScratchY1, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w1[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP1, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP1, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iB, nullptr, nullptr},
        };
        VkWriteDescriptorSet w2[4] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP2, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP2, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP2, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP2, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
        };
        vkUpdateDescriptorSets(device, 2, w1, 0, nullptr);
        vkUpdateDescriptorSets(device, 4, w2, 0, nullptr);
        initialized = true;
    }

    void destroy() {
        if (!initialized) return;
        vkDeviceWaitIdle(device);
        auto kill = [&](VkPipeline& p, VkPipelineLayout& pl, VkDescriptorSetLayout& dsl) {
            if (p) vkDestroyPipeline(device, p, nullptr);
            if (pl) vkDestroyPipelineLayout(device, pl, nullptr);
            if (dsl) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
            p = VK_NULL_HANDLE; pl = VK_NULL_HANDLE; dsl = VK_NULL_HANDLE;
        };
        kill(pipeP1, plP1, dslP1);
        kill(pipeP2, plP2, dslP2);
        destroy_img(imgA); destroy_img(imgB);
        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        initialized = false;
    }

    // Synthesizes material `matId` at (W, H) directly into GpuJtcDirectEncoder's scratch_y0 / scratch_y1!
    // Returns GPU synthesis time in ms.
    double synthesize_to_encoder_scratch(int W, int H, int matId, int seed = 1337) {
        auto t0 = std::chrono::steady_clock::now();
        VkCommandBuffer cmd = begin_cmd();
        int pc1[4] = {W, H, matId, seed};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeP1);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plP1, 0, 1, &dsP1, 0, nullptr);
        vkCmdPushConstants(cmd, plP1, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
        vkCmdDispatch(cmd, uint32_t((W + 15) / 16), uint32_t((H + 15) / 16), 1);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

        int wrapMode = (matId == PMAT_LEAF_ATLAS) ? 0 : 1;
        int pc2[4] = {W, H, wrapMode, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeP2);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plP2, 0, 1, &dsP2, 0, nullptr);
        vkCmdPushConstants(cmd, plP2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), pc2);
        vkCmdDispatch(cmd, uint32_t((W + 15) / 16), uint32_t((H + 15) / 16), 1);
        end_submit_wait(cmd);
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

private:
    struct Img { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; };
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t qFamily = 0, capDim = 0;
    VkQueue queue = VK_NULL_HANDLE;
    bool initialized = false;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    Img imgA, imgB;
    VkDescriptorSetLayout dslP1 = VK_NULL_HANDLE, dslP2 = VK_NULL_HANDLE;
    VkPipelineLayout plP1 = VK_NULL_HANDLE, plP2 = VK_NULL_HANDLE;
    VkPipeline pipeP1 = VK_NULL_HANDLE, pipeP2 = VK_NULL_HANDLE;
    VkDescriptorSet dsP1 = VK_NULL_HANDLE, dsP2 = VK_NULL_HANDLE;

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
        throw std::runtime_error("GpuProcMaterialSynth: no matching memory type");
    }

    Img create_img(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) const {
        Img im{};
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D; ci.format = fmt; ci.extent = {w, h, 1};
        ci.mipLevels = 1; ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.usage = usage; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(device, &ci, nullptr, &im.img));
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(device, im.img, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &im.mem));
        VK_CHECK(vkBindImageMemory(device, im.img, im.mem, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = im.img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &im.view));
        return im;
    }

    void destroy_img(Img& im) const {
        if (im.view) vkDestroyImageView(device, im.view, nullptr);
        if (im.img) vkDestroyImage(device, im.img, nullptr);
        if (im.mem) vkFreeMemory(device, im.mem, nullptr);
        im = {};
    }

    VkCommandBuffer begin_cmd() const {
        VK_CHECK(vkResetCommandBuffer(cmdBuf, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmdBuf, &bi));
        return cmdBuf;
    }

    void end_submit_wait(VkCommandBuffer cmd) const {
        VK_CHECK(vkEndCommandBuffer(cmd));
        VK_CHECK(vkResetFences(device, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    void barrier_img(VkCommandBuffer cmd, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                     VkAccessFlags srcA, VkAccessFlags dstA) const {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcA; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
};

} // namespace procmat
