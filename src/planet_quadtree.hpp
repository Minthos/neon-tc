#pragma once
// =============================================================================
// planet_quadtree.hpp — Cascaded Bicubic + Simplex Planetary Quadtree Heightfield,
//                       Deliberate Macro Features, Persistent Dynamic Edit Layer,
//                       and Zero-Copy On-Demand JTC-Direct-BC7 Terrain Tile Pool
//
// Tile geometry:
//   - 256x256 texels with a 4-texel border gutter on all 4 sides (248x248 inner domain).
//   - Level L samples Parent (L-1) with Catmull-Rom bicubic interpolation and adds
//     ONLY level L's simplex octave (1.33x amortized noise across the pyramid).
//   - Deliberate Macro Feature SSBO (continents, ridged mountains, river valleys,
//     stratovolcano with caldera, multi-scale asteroid craters) and Persistent
//     Dynamic Edit SSBO (player digging, fresh impact craters, scorch) are evaluated
//     on GPU and cached into JTC-Direct-BC7 tiles for O(1) runtime terrain shading.
// =============================================================================

#include "gpu_jtc_direct_enc.hpp"
#include "proc_materials.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace planet {

constexpr int TILE_TEX_RES   = 256;
constexpr int TILE_GUTTER    = 4;
constexpr int TILE_INNER_RES = TILE_TEX_RES - 2 * TILE_GUTTER; // 248

// Macro feature types (evaluated deterministically in GPU heightfield pipeline)
enum MacroFeatType : uint32_t {
    FEAT_CONTINENT = 0, // Raised landmass / plateau
    FEAT_RIDGE     = 1, // Oriented ridged alpine mountain range
    FEAT_VOLCANO   = 2, // Stratovolcano cone with sunken caldera + rim
    FEAT_CRATER    = 3, // Impact crater (bowl + raised ejecta rim)
    FEAT_VALLEY    = 4, // Carved river / canyon channel
};

struct alignas(16) MacroFeatureGPU {
    float cx, cz;       // Center in world meters
    float radius;       // Influence radius in world meters
    float amplitude;    // Height contribution in meters
    float dirX, dirZ;   // Orientation unit vector (for ridges/valleys)
    float param0;       // Aspect / caldera radius / rim sharpness
    uint32_t type;      // MacroFeatType
};

// Persistent dynamic player/event edit primitives
enum DynEditType : uint32_t {
    EDIT_IMPACT_CRATER = 0, // Fresh crater bowl + ejecta rim + scorched interior
    EDIT_EXCAVATE      = 1, // Player trench/digging exposing raw rock
    EDIT_RAISE_MOUND   = 2, // Raised earthen berm / pile
};

struct alignas(16) DynamicEditGPU {
    float cx, cz;       // World center (m)
    float radius;       // Radius (m)
    float depth;        // Depth/height (m)
    float scorch;       // Scorch / fresh rock exposure strength [0..1]
    float dirX, dirZ;   // Elongation axis for trenches
    uint32_t type;      // DynEditType
};

// -----------------------------------------------------------------------------
// Shared GLSL: Simplex 2D Noise + Macro Features + Dynamic Edits
//   (Also reused verbatim by the live-procedural shader for the Compute-vs-Cache benchmark!)
// -----------------------------------------------------------------------------
inline const char* GLSL_PLANET_NOISE_AND_FEATURES = R"GLSL(
vec2 mod289_2(vec2 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec3 mod289_3(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec3 permute_3(vec3 x) { return mod289_3(((x * 34.0) + 1.0) * x); }

// Fast analytical 2D simplex noise in [-1, 1]
float snoise2(vec2 v) {
    const vec4 C = vec4(0.211324865405187, 0.366025403784439,
                       -0.577350269189626, 0.024390243902439);
    vec2 i  = floor(v + dot(v, C.yy));
    vec2 x0 = v - i + dot(i, C.xx);
    vec2 i1 = (x0.x > x0.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    vec4 x12 = x0.xyxy + C.xxzz;
    x12.xy -= i1;
    i = mod289_2(i);
    vec3 p = permute_3(permute_3(i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
    vec3 m = max(0.5 - vec3(dot(x0, x0), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)), 0.0);
    m = m * m;
    m = m * m;
    vec3 x = 2.0 * fract(p * C.www) - 1.0;
    vec3 h = abs(x) - 0.5;
    vec3 ox = floor(x + 0.5);
    vec3 a0 = x - ox;
    m *= 1.79284291400159 - 0.85373472095314 * (a0 * a0 + h * h);
    vec3 g;
    g.x = a0.x * x0.x + h.x * x0.y;
    g.yz = a0.yz * x12.xz + h.yz * x12.yw;
    return 130.0 * dot(m, g);
}

struct MacroFeat {
    float cx, cz, radius, amplitude;
    float dirX, dirZ, param0;
    uint type;
};

struct DynEdit {
    float cx, cz, radius, depth;
    float scorch, dirX, dirZ;
    uint type;
};

// Evaluate single deliberate macro feature at world (wx, wz).
// Returns vec2(deltaHeight, featureMask: >0 volcano/lava, <0 crater ejecta)
vec2 evalMacroFeature(MacroFeat f, vec2 wp) {
    vec2 d = wp - vec2(f.cx, f.cz);
    float r = length(d);
    float rn = r / max(f.radius, 1e-3);
    if (rn >= 1.65) return vec2(0.0);

    if (f.type == 0u) {
        // Continent / highland plateau
        float w = 1.0 - smoothstep(0.35, 1.0, rn);
        float warp = snoise2(wp * (1.8 / max(f.radius, 1.0))) * 0.14;
        float h = f.amplitude * clamp(w + warp * w, 0.0, 1.2);
        return vec2(h, 0.0);
    } else if (f.type == 1u) {
        // Oriented ridged alpine mountain range
        vec2 dir = normalize(vec2(f.dirX, f.dirZ) + vec2(1e-6, 0.0));
        vec2 perp = vec2(-dir.y, dir.x);
        float along = dot(d, dir) / max(f.radius, 1.0);
        float across = dot(d, perp) / max(f.radius * max(f.param0, 0.15), 1.0);
        float env = exp(-along * along * 2.2) * exp(-across * across * 2.4);
        float ridge = 1.0 - abs(snoise2(wp * (4.5 / max(f.radius, 1.0))));
        ridge = ridge * ridge;
        float spine = exp(-abs(across) * 2.2);
        return vec2(f.amplitude * env * (0.45 * spine + 0.55 * ridge), 0.0);
    } else if (f.type == 2u) {
        // Stratovolcano cone + sharp caldera depression + radial ridges
        float cone = pow(max(0.0, 1.0 - rn), 1.35);
        float ang = atan(d.y, d.x);
        float fluting = 0.06 * sin(ang * 11.0 + snoise2(wp * 0.015) * 2.0) * smoothstep(0.18, 0.75, rn) * (1.0 - smoothstep(0.75, 1.0, rn));
        float calR = max(f.param0, 0.14);
        float caldera = 1.0 - smoothstep(calR * 0.55, calR, rn);
        float rim = exp(-pow((rn - calR) / 0.055, 2.0)) * 0.14;
        float h = f.amplitude * (cone + fluting + rim - 0.34 * caldera);
        float volcMask = smoothstep(0.95, 0.25, rn);
        return vec2(h, volcMask);
    } else if (f.type == 3u) {
        // Impact crater: smooth parabolic bowl + raised ejecta rim + subtle central peak for large craters
        float bowl = (rn < 1.0) ? (rn * rn - 1.0) : 0.0;
        float rim = exp(-pow((rn - 1.02) / 0.18, 2.0)) * 0.34;
        float ejecta = exp(-max(0.0, rn - 1.0) * 3.8) * 0.08 * (0.5 + 0.5 * snoise2(wp * (8.0 / max(f.radius, 1.0))));
        float cPeak = (f.param0 > 0.5) ? exp(-rn * rn * 28.0) * 0.22 : 0.0;
        float h = f.amplitude * (bowl * 0.85 + rim + ejecta + cPeak);
        float craterMask = -(smoothstep(1.45, 0.85, rn) * 0.85);
        return vec2(h, craterMask);
    } else {
        // Carved river canyon / valley
        vec2 dir = normalize(vec2(f.dirX, f.dirZ) + vec2(1e-6, 0.0));
        vec2 perp = vec2(-dir.y, dir.x);
        float along = dot(d, dir) / max(f.radius, 1.0);
        float meander = sin(along * 5.2) * 0.14 * f.radius;
        float across = (dot(d, perp) - meander) / max(f.radius * max(f.param0, 0.08), 1.0);
        float env = exp(-along * along * 1.8);
        float cut = exp(-across * across * 3.0);
        return vec2(-f.amplitude * env * cut, 0.0);
    }
}

// Evaluate single persistent dynamic edit (player dig / fresh impact / raised mound)
// Returns vec2(deltaHeight, editScorchMask in [0,1])
vec2 evalDynEdit(DynEdit e, vec2 wp) {
    vec2 d = wp - vec2(e.cx, e.cz);
    if (e.type == 0u) {
        // Fresh impact crater: sharp bowl + crisp ejected rim + radial scorch rays
        float r = length(d);
        float rn = r / max(e.radius, 0.1);
        if (rn >= 1.8) return vec2(0.0);
        float bowl = (rn < 1.0) ? (rn * rn - 1.0) : 0.0;
        float rim = exp(-pow((rn - 1.03) / 0.16, 2.0)) * 0.38;
        float roughRim = 1.0 + 0.18 * snoise2(wp * (4.0 / max(e.radius, 1.0)));
        float dh = e.depth * (bowl * 0.92 + rim * roughRim);
        float ang = atan(d.y, d.x);
        float rays = 0.72 + 0.28 * sin(ang * 9.0 + snoise2(wp * 0.25) * 2.5);
        float mask = clamp(e.scorch * smoothstep(1.55, 0.35, rn) * rays, 0.0, 1.0);
        return vec2(dh, mask);
    } else if (e.type == 1u) {
        // Elongated excavation trench
        vec2 dir = normalize(vec2(e.dirX, e.dirZ) + vec2(1e-6, 0.0));
        vec2 perp = vec2(-dir.y, dir.x);
        float a = dot(d, dir) / max(e.radius * 1.6, 0.1);
        float b = dot(d, perp) / max(e.radius * 0.55, 0.1);
        float rn = sqrt(a * a + b * b);
        if (rn >= 1.5) return vec2(0.0);
        float cut = 1.0 - smoothstep(0.25, 1.0, rn);
        float berm = exp(-pow((rn - 1.05) / 0.18, 2.0)) * 0.22;
        return vec2(e.depth * (-cut + berm), clamp(e.scorch * smoothstep(1.25, 0.35, rn), 0.0, 1.0));
    } else {
        // Raised mound
        float rn = length(d) / max(e.radius, 0.1);
        if (rn >= 1.2) return vec2(0.0);
        float w = 1.0 - smoothstep(0.0, 1.0, rn);
        return vec2(e.depth * w * w, clamp(e.scorch * w * 0.6, 0.0, 1.0));
    }
}
)GLSL";

// -----------------------------------------------------------------------------
// Compute Pass A: Cascaded Quadtree Heightfield Generator
//   Level 0: evaluates all macro features + base coarse octaves + dynamic edits
//   Level L>0: Catmull-Rom bicubic sample of parent (L-1) + single level-L simplex octave
//              + high-frequency dynamic edit refinement!
// -----------------------------------------------------------------------------
inline std::string build_shader_quadtree_height() {
    std::string s = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0) uniform sampler2D parentHeightTex;
layout(set = 0, binding = 1, rg32f) writeonly uniform image2D dstHeightImg;

)GLSL";
    s += GLSL_PLANET_NOISE_AND_FEATURES;
    s += R"GLSL(
layout(std430, set = 0, binding = 2) readonly buffer MacroBuf { MacroFeat feats[]; };
layout(std430, set = 0, binding = 3) readonly buffer EditBuf  { DynEdit   edits[]; };

layout(push_constant) uniform PC {
    vec2 tileOrigin;      // World (x, z) of inner [0,0] corner
    float tileSize;       // World size of inner 248x248 region
    int level;            // Quadtree level (0 = root)
    vec2 parentUvOrigin;  // Parent inner UV offset for this child's inner [0,0]
    float parentUvScale;  // 0.5 for standard 2x2 child
    uint numFeats;
    uint numEdits;
    int hasParent;
    float octaveFreq;
    float octaveAmp;
} pc;

// 4-tap Catmull-Rom cubic weight
vec4 cubicWeights(float f) {
    float f2 = f * f;
    float f3 = f2 * f;
    return vec4(
        -0.5 * f3 + f2 - 0.5 * f,
         1.5 * f3 - 2.5 * f2 + 1.0,
        -1.5 * f3 + 2.0 * f2 + 0.5 * f,
         0.5 * f3 - 0.5 * f2
    );
}

vec2 sampleParentBicubic(vec2 uv) {
    vec2 texSize = vec2(256.0);
    vec2 p = uv * texSize - 0.5;
    vec2 ip = floor(p);
    vec2 f = fract(p);
    vec4 wx = cubicWeights(f.x);
    vec4 wy = cubicWeights(f.y);
    vec2 sum = vec2(0.0);
    for (int j = -1; j <= 2; ++j) {
        vec2 row = vec2(0.0);
        for (int i = -1; i <= 2; ++i) {
            vec2 tc = (ip + vec2(float(i), float(j)) + 0.5) / texSize;
            row += wx[i + 1] * textureLod(parentHeightTex, clamp(tc, 0.002, 0.998), 0.0).rg;
        }
        sum += wy[j + 1] * row;
    }
    return sum;
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= 256 || px.y >= 256) return;

    // Inner domain [4..251] spans [0..1]; gutter extends [-4/248 .. 1 + 4/248]
    vec2 innerUV = (vec2(px) - 4.0 + 0.5) / 248.0;
    vec2 wp = pc.tileOrigin + innerUV * pc.tileSize;

    float h = 0.0;
    float editMask = 0.0;

    if (pc.hasParent == 0) {
        // Level 0 root: base planetary elevation + deliberate macro features + 2 base octaves
        h = 18.0 * snoise2(wp * 0.00045) + 9.0 * snoise2(wp * 0.00095 + vec2(37.2, -19.4));
        for (uint i = 0u; i < pc.numFeats; ++i) {
            vec2 mf = evalMacroFeature(feats[i], wp);
            h += mf.x;
        }
        for (uint i = 0u; i < pc.numEdits; ++i) {
            vec2 de = evalDynEdit(edits[i], wp);
            h += de.x;
            editMask = max(editMask, de.y);
        }
    } else {
        // Cascaded child tile: bicubic parent + ONLY level L's single simplex octave!
        vec2 pInner = pc.parentUvOrigin + innerUV * pc.parentUvScale;
        vec2 pTexUV = (pInner * 248.0 + 4.0) / 256.0;
        vec2 parentVal = sampleParentBicubic(pTexUV);
        h = parentVal.x;
        editMask = clamp(parentVal.y, 0.0, 1.0);

        // Single level-specific simplex octave (ridged-blended at high altitude for crisp rock crags)
        float n = snoise2(wp * pc.octaveFreq + vec2(float(pc.level) * 19.3, float(pc.level) * -11.7));
        float ridgeWeight = smoothstep(45.0, 140.0, h);
        float shaped = mix(n, (1.0 - abs(n)) * 1.4 - 0.5, 0.45 * ridgeWeight);
        // Slightly calmer detail inside flat showcase clearing near origin (x,z near 0,0) so props sit cleanly
        float showcaseCalm = smoothstep(14.0, 42.0, length(wp));
        h += pc.octaveAmp * shaped * (0.28 + 0.72 * showcaseCalm);

        // Add high-frequency dynamic edit detail (sharp crater rims / trench walls not resolved in coarse parent)
        if (pc.numEdits > 0u) {
            for (uint i = 0u; i < pc.numEdits; ++i) {
                DynEdit e = edits[i];
                float rn = length(wp - vec2(e.cx, e.cz)) / max(e.radius, 0.1);
                if (rn < 1.8 && e.radius < pc.tileSize * 0.65) {
                    vec2 de = evalDynEdit(e, wp);
                    // Only apply fine rim/mask sharpening at levels that resolve the edit radius
                    if (pc.tileSize <= e.radius * 8.0 && pc.tileSize > e.radius * 3.5) {
                        h += de.x * 0.25;
                    }
                    editMask = max(editMask, de.y);
                }
            }
        }
    }

    imageStore(dstHeightImg, px, vec4(h, editMask, 0.0, 1.0));
}
)GLSL";
    return s;
}

// -----------------------------------------------------------------------------
// Compute Pass B: GPU Terrain PBR Synthesizer (Height/Edits -> Encoder imgY0/imgY1)
//   Bakes macro geology, multi-biome transitions, sedimentary strata, slope/AO,
//   crater ejecta & dynamic edit scorch into 8-ch PBR directly in encoder scratch!
// -----------------------------------------------------------------------------
inline std::string build_shader_terrain_pbr_synth() {
    std::string s = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rg32f) readonly  uniform image2D srcHeightImg;
layout(set = 0, binding = 1, rgba8) writeonly uniform image2D dstY0;
layout(set = 0, binding = 2, rgba8) writeonly uniform image2D dstY1;

)GLSL";
    s += GLSL_PLANET_NOISE_AND_FEATURES;
    s += R"GLSL(
layout(std430, set = 0, binding = 3) readonly buffer MacroBuf { MacroFeat feats[]; };

layout(push_constant) uniform PC {
    vec2 tileOrigin;
    float tileSize;
    uint numFeats;
    int level;
    int pad0, pad1, pad2;
} pc;

float interleavedGradientNoise(vec2 coord) {
    return fract(52.9829189 * fract(0.06711056 * coord.x + 0.00583715 * coord.y));
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= 256 || px.y >= 256) return;

    float texelMeters = pc.tileSize / 248.0;
    vec2 innerUV = (vec2(px) - 4.0 + 0.5) / 248.0;
    vec2 wp = pc.tileOrigin + innerUV * pc.tileSize;

    ivec2 pL = ivec2(max(px.x - 1, 0), px.y);
    ivec2 pR = ivec2(min(px.x + 1, 255), px.y);
    ivec2 pD = ivec2(px.x, max(px.y - 1, 0));
    ivec2 pU = ivec2(px.x, min(px.y + 1, 255));

    vec2 cVal = imageLoad(srcHeightImg, px).rg;
    float hC = cVal.x;
    float editMask = clamp(cVal.y, 0.0, 1.0);
    float hL = imageLoad(srcHeightImg, pL).r;
    float hR = imageLoad(srcHeightImg, pR).r;
    float hD = imageLoad(srcHeightImg, pD).r;
    float hU = imageLoad(srcHeightImg, pU).r;

    float dHdx = (hR - hL) / (2.0 * texelMeters);
    float dHdz = (hU - hD) / (2.0 * texelMeters);
    vec3 N = normalize(vec3(-dHdx, 1.0, -dHdz));
    float slope = 1.0 - clamp(N.y, 0.0, 1.0);
    // Concavity / curvature AO (crevices & valleys darker)
    float lap = (hL + hR + hD + hU - 4.0 * hC) / max(texelMeters, 0.05);
    float ao = clamp(0.86 - 0.35 * clamp(lap, -0.8, 0.8), 0.35, 1.0);

    // Evaluate volcanic & crater masks from MacroFeature SSBO
    float volcMask = 0.0;
    float craterMask = 0.0;
    for (uint i = 0u; i < pc.numFeats; ++i) {
        vec2 mf = evalMacroFeature(feats[i], wp);
        if (mf.y > 0.0) volcMask = max(volcMask, mf.y);
        if (mf.y < 0.0) craterMask = max(craterMask, -mf.y);
    }

    // Multi-scale geological variation & strata
    float nMacro = snoise2(wp * 0.0045) * 0.5 + 0.5;
    float nMeso  = snoise2(wp * 0.042 + vec2(11.3, -7.1)) * 0.5 + 0.5;
    float nFine  = snoise2(wp * 0.24 + vec2(-3.7, 19.2)) * 0.5 + 0.5;
    float strata = 0.5 + 0.5 * sin(hC * 0.36 + snoise2(wp * 0.018) * 2.2);
    float ign = interleavedGradientNoise(vec2(px) + float(pc.level) * 7.0);

    // Biome palette:
    //  1. Warm coastal / valley sandstone & silt (low elevation)
    vec3 colSand    = mix(vec3(0.56, 0.45, 0.31), vec3(0.66, 0.53, 0.37), nMeso * 0.6 + strata * 0.4);
    //  2. Temperate alpine meadow / moss (mid-low elevation, gentle slope)
    vec3 colMeadow  = mix(vec3(0.15, 0.28, 0.11), vec3(0.28, 0.39, 0.15), nMacro * 0.65 + nFine * 0.35);
    //  3. Exposed striated granite cliff (steep slopes & ridges)
    vec3 colGranite = mix(vec3(0.32, 0.31, 0.30), vec3(0.50, 0.46, 0.41), strata * 0.55 + nMeso * 0.45);
    //  4. Dark volcanic basalt & caldera ash
    vec3 colVolc    = mix(vec3(0.12, 0.115, 0.12), vec3(0.26, 0.20, 0.17), nMeso * 0.7 + nFine * 0.3);
    //  5. High-altitude glacier snow / frost
    vec3 colSnow    = mix(vec3(0.76, 0.80, 0.86), vec3(0.88, 0.90, 0.94), nFine);
    //  6. Impact crater ejecta & fresh scorched excavated rock
    vec3 colEjecta  = mix(vec3(0.42, 0.38, 0.33), vec3(0.54, 0.49, 0.43), nMeso);
    vec3 colScorch  = mix(vec3(0.09, 0.075, 0.07), vec3(0.34, 0.17, 0.10), smoothstep(0.35, 0.90, nFine) * 0.55);

    // Smooth physically grounded biome blending
    float wMeadow = smoothstep(-2.0, 14.0, hC) * (1.0 - smoothstep(78.0, 125.0, hC)) * (1.0 - smoothstep(0.12, 0.34, slope));
    float wCliff  = smoothstep(0.16, 0.42, slope);
    float wSnow   = smoothstep(115.0 + (nMacro - 0.5) * 28.0, 165.0, hC) * (1.0 - smoothstep(0.32, 0.58, slope));

    vec3 albedo = mix(colSand, colMeadow, wMeadow);
    albedo = mix(albedo, colGranite, clamp(wCliff + smoothstep(65.0, 118.0, hC) * 0.55, 0.0, 1.0));
    albedo = mix(albedo, colVolc, clamp(volcMask * (0.70 + 0.30 * nMeso), 0.0, 1.0));
    albedo = mix(albedo, colEjecta, clamp(craterMask * 0.65, 0.0, 1.0));
    albedo = mix(albedo, colSnow, wSnow);
    albedo = mix(albedo, colScorch, clamp(editMask * 0.88, 0.0, 1.0));

    // Apply curvature AO + subtle IGN grain
    albedo = clamp(albedo * (0.68 + 0.32 * ao) + (ign - 0.5) * 0.025, 0.0, 1.0);

    // Roughness & Metallic
    float rough = 0.84;
    rough = mix(rough, 0.88, wMeadow);
    rough = mix(rough, 0.68, wCliff);
    rough = mix(rough, 0.62, volcMask * 0.7);
    rough = mix(rough, 0.46, wSnow);
    rough = mix(rough, 0.74, editMask);
    rough = clamp(rough + (nFine - 0.5) * 0.10 + (ign - 0.5) * 0.03, 0.25, 0.98);
    float metallic = 0.0;

    // World-space terrain normal encoded in tangent-like (nx, nz) with fine procedural bump perturbation
    vec2 bump = vec2(snoise2(wp * 0.45 + vec2(3.1, 0.0)) - snoise2(wp * 0.45 - vec2(3.1, 0.0)),
                     snoise2(wp * 0.45 + vec2(0.0, 3.1)) - snoise2(wp * 0.45 - vec2(0.0, 3.1))) * (0.14 * (1.0 - 0.5 * wSnow));
    vec3 nOut = normalize(vec3(N.x + bump.x, max(N.y, 0.15), N.z + bump.y));

    // Channel 7 encodes packed biome micro-grain selector / height-blend weight:
    //   0.0 = sand/regolith, 0.35 = moss/meadow, 0.70 = granite cliff, 1.0 = dark basalt/scorch
    float microBiome = 0.05;
    microBiome = mix(microBiome, 0.35, wMeadow);
    microBiome = mix(microBiome, 0.70, clamp(wCliff + smoothstep(65.0, 118.0, hC) * 0.55, 0.0, 1.0));
    microBiome = mix(microBiome, 0.96, clamp(max(volcMask * 0.85, editMask), 0.0, 1.0));
    microBiome = mix(microBiome, 0.12, wSnow);

    // Pack into GpuJtcDirectEncoder scratch layout:
    //   dstY0 = (R, G, B, nx*0.5+0.5)
    //   dstY1 = (nz*0.5+0.5, roughness, metallic, ch7=microBiome)
    imageStore(dstY0, px, vec4(albedo, clamp(nOut.x * 0.5 + 0.5, 0.0, 1.0)));
    imageStore(dstY1, px, vec4(clamp(nOut.z * 0.5 + 0.5, 0.0, 1.0), rough, metallic, clamp(microBiome, 0.0, 1.0)));
}
)GLSL";
    return s;
}

// -----------------------------------------------------------------------------
// Quadtree Tile Entry (resident on GPU with RG32F height + JTC-Direct-BC7 planes)
// -----------------------------------------------------------------------------
struct QuadTile {
    int id = -1;
    int parentId = -1;
    int level = 0;
    int childSlot = 0; // 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)
    float originX = 0.0f, originZ = 0.0f;
    float size = 2048.0f;
    bool dirty = true;
    bool isLeaf = true;

    // Height + editMask GPU image (256x256 RG32F)
    VkImage heightImg = VK_NULL_HANDLE;
    VkDeviceMemory heightMem = VK_NULL_HANDLE;
    VkImageView heightView = VK_NULL_HANDLE;

    // JTC-Direct-BC7 tile textures (allocated on demand via encoder callback!)
    VkImage bc7P0Img = VK_NULL_HANDLE;
    VkDeviceMemory bc7P0Mem = VK_NULL_HANDLE;
    VkImageView bc7P0View = VK_NULL_HANDLE;
    VkImage bc7P1Img = VK_NULL_HANDLE;
    VkDeviceMemory bc7P1Mem = VK_NULL_HANDLE;
    VkImageView bc7P1View = VK_NULL_HANDLE;
    int chosenDiv = 2;
    uint64_t bc7Bytes = 0;

    // DirectBC7 decode matrix & latent means (or identity matrix when hot/uncompressed!)
    procmat::PlanetMatGPU matGPU{};
    int texSlotP0 = -1;
    int texSlotP1 = -1;

    // Opportunistic deferred compression state:
    //   When hot (isUncompressed == true), the tile renders directly from rawPool[rawSlot]
    //   via an identity PlanetMatGPU (zero extra shader branches!) until compacted in idle cycles.
    bool isUncompressed = false;
    int rawSlot = -1;
    uint64_t lastTouchedFrame = 0;
};

struct RebakeStats {
    int tilesBaked = 0;
    int coalescedHot = 0;     // Re-edits on already-hot uncompressed tiles (wasted BC7 encodes avoided!)
    int forcedEvictions = 0;  // Compactions triggered because the bounded raw pool was full
    double heightMs = 0.0;
    double synthMs = 0.0;
    double encMs = 0.0;
    double totalMs = 0.0;
    uint64_t totalBc7Bytes = 0;
};

struct CompactStats {
    int tilesCompacted = 0;
    double compactMs = 0.0;
    uint64_t bc7BytesProduced = 0;
    uint64_t rawBytesFreed = 0;
};

// Zero-branch identity matrix for uncompressed RGBA8 scratch tiles:
//   decodeDirectBC7(I, y0, y1) reproduces (y0, y1) bit-for-bit with the exact same shader!
inline procmat::PlanetMatGPU make_identity_raw_mat() {
    procmat::PlanetMatGPU m{};
    m.M0[0][0] = 1.0f; m.M0[1][1] = 1.0f; m.M0[2][2] = 1.0f; m.M0[3][3] = 1.0f;
    m.M1[4][0] = 1.0f; m.M1[5][1] = 1.0f; m.M1[6][2] = 1.0f; m.M1[7][3] = 1.0f;
    for (int c = 0; c < 4; ++c) { m.latMean0[c] = 0.5f; m.latMean1[c] = 0.5f; }
    m.flags = 1u;
    return m;
}

// -----------------------------------------------------------------------------
// Planetary Quadtree Manager & GPU Tile Baker
// -----------------------------------------------------------------------------
class PlanetQuadtree {
public:
    std::vector<MacroFeatureGPU> macroFeatures;
    std::vector<DynamicEditGPU>  dynamicEdits;
    std::vector<QuadTile>        tiles;

    void init(VkPhysicalDevice physDev, VkDevice dev, uint32_t queueFam, VkQueue q,
              VkImageView encScratchY0, VkImageView encScratchY1) {
        pd = physDev; device = dev; qFamily = queueFam; queue = q;
        scratchY0View = encScratchY0; scratchY1View = encScratchY1;

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qFamily;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmdBuf));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));

        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(device, &sci, nullptr, &sampNearestClamp));

        VkDescriptorPoolSize ps[] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 8; dpci.poolSizeCount = 3; dpci.pPoolSizes = ps;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));

        // Feature & Edit host-visible SSBOs (64 slots each)
        bufFeats = create_buf(sizeof(MacroFeatureGPU) * 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        bufEdits = create_buf(sizeof(DynamicEditGPU) * 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        bufReadback = create_buf(TILE_TEX_RES * TILE_TEX_RES * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        // Compile compute pipelines
        auto make_pipe = [&](const std::string& glsl, const char* name,
                             const std::vector<VkDescriptorSetLayoutBinding>& b, uint32_t pcBytes,
                             VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) {
            VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dci.bindingCount = uint32_t(b.size()); dci.pBindings = b.data();
            VK_CHECK(vkCreateDescriptorSetLayout(device, &dci, nullptr, &dsl));
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBytes};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
            plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
            VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pl));
            auto spv = procmat::compile_glsl_comp(glsl.c_str(), name);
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

        make_pipe(build_shader_quadtree_height(), "qt_height.comp", {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 48, dslHeight, plHeight, pipeHeight);

        make_pipe(build_shader_terrain_pbr_synth(), "qt_pbr_synth.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 32, dslSynth, plSynth, pipeSynth);

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descPool; dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dslHeight; VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &dsHeight));
        dsai.pSetLayouts = &dslSynth;  VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &dsSynth));

        // Populate deliberate planetary macro features!
        populate_default_planet_features();
        upload_feature_buffers();

        // Build cascaded 5-level quadtree focused on the showcase region (world [-2048, 2048] down to 128m tiles!):
        //   Level 0: 1 root tile   (4096 m x 4096 m, [-2048, +2048])
        //   Level 1: 4 tiles       (2048 m x 2048 m)
        //   Level 2: 4 inner tiles (1024 m x 1024 m around center [-1024, +1024])
        //   Level 3: 4 inner tiles ( 512 m x  512 m around center [-512, +512])
        //   Level 4: 4 inner tiles ( 256 m x  256 m around center [-256, +256])
        //   Level 5: 4 inner tiles ( 128 m x  128 m around center [-128, +128] -> 0.51 m/texel macro+meso!)
        build_cascaded_hierarchy();
        detect_memory_budget_ext();

        initialized = true;
    }

    void destroy() {
        if (!initialized) return;
        vkDeviceWaitIdle(device);
        destroy_raw_tile_pool();
        for (auto& t : tiles) {
            if (t.heightView) vkDestroyImageView(device, t.heightView, nullptr);
            if (t.heightImg)  vkDestroyImage(device, t.heightImg, nullptr);
            if (t.heightMem)  vkFreeMemory(device, t.heightMem, nullptr);
            if (t.bc7P0View)  vkDestroyImageView(device, t.bc7P0View, nullptr);
            if (t.bc7P0Img)   vkDestroyImage(device, t.bc7P0Img, nullptr);
            if (t.bc7P0Mem)   vkFreeMemory(device, t.bc7P0Mem, nullptr);
            if (t.bc7P1View)  vkDestroyImageView(device, t.bc7P1View, nullptr);
            if (t.bc7P1Img)   vkDestroyImage(device, t.bc7P1Img, nullptr);
            if (t.bc7P1Mem)   vkFreeMemory(device, t.bc7P1Mem, nullptr);
        }
        tiles.clear();
        auto kill = [&](VkPipeline& p, VkPipelineLayout& pl, VkDescriptorSetLayout& dsl) {
            if (p) vkDestroyPipeline(device, p, nullptr);
            if (pl) vkDestroyPipelineLayout(device, pl, nullptr);
            if (dsl) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
            p = VK_NULL_HANDLE; pl = VK_NULL_HANDLE; dsl = VK_NULL_HANDLE;
        };
        kill(pipeHeight, plHeight, dslHeight);
        kill(pipeSynth, plSynth, dslSynth);
        destroy_buf(bufFeats); destroy_buf(bufEdits); destroy_buf(bufReadback);
        if (sampNearestClamp) vkDestroySampler(device, sampNearestClamp, nullptr);
        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        initialized = false;
    }

    VkBuffer feats_buffer() const { return bufFeats.buf; }
    VkBuffer edits_buffer() const { return bufEdits.buf; }
    uint32_t num_feats() const { return uint32_t(macroFeatures.size()); }
    uint32_t num_edits() const { return uint32_t(dynamicEdits.size()); }

    void populate_default_planet_features() {
        macroFeatures.clear();
        // Deliberate planetary composition visible both from orbit AND from the ground showcase at (0, 0):
        // 1. Broad central highland continent
        macroFeatures.push_back({   0.0f,    0.0f, 1900.0f,  52.0f, 1.0f, 0.0f, 0.5f, FEAT_CONTINENT});
        // 2. Dramatic ridged alpine mountain range sweeping across the northern horizon
        macroFeatures.push_back({ -80.0f, -520.0f,  980.0f, 185.0f, 0.94f, 0.34f, 0.30f, FEAT_RIDGE});
        // 3. Secondary eastern ridge framing the valley
        macroFeatures.push_back({ 680.0f,  120.0f,  720.0f, 140.0f, -0.30f, 0.95f, 0.32f, FEAT_RIDGE});
        // 4. Iconic stratovolcano with sunken caldera to the northwest
        macroFeatures.push_back({-580.0f, -440.0f,  460.0f, 245.0f, 0.0f, 0.0f, 0.19f, FEAT_VOLCANO});
        // 5. Large ancient asteroid impact basin with central peak to the southwest
        macroFeatures.push_back({-460.0f,  430.0f,  340.0f,  72.0f, 0.0f, 0.0f, 1.0f, FEAT_CRATER});
        // 6. Medium crisp crater on the eastern flank
        macroFeatures.push_back({ 280.0f, -210.0f,  145.0f,  34.0f, 0.0f, 0.0f, 0.0f, FEAT_CRATER});
        // 7. Small fresh crater near the showcase overlook
        macroFeatures.push_back({  95.0f,  105.0f,   58.0f,  14.0f, 0.0f, 0.0f, 0.0f, FEAT_CRATER});
        // 8. Winding river valley / canyon south-east of the showcase plateau
        macroFeatures.push_back({ 240.0f,  340.0f,  900.0f,  44.0f, 0.78f, -0.62f, 0.14f, FEAT_VALLEY});
    }

    void upload_feature_buffers() {
        void* p = nullptr;
        if (!macroFeatures.empty()) {
            VK_CHECK(vkMapMemory(device, bufFeats.mem, 0, sizeof(MacroFeatureGPU) * macroFeatures.size(), 0, &p));
            std::memcpy(p, macroFeatures.data(), sizeof(MacroFeatureGPU) * macroFeatures.size());
            vkUnmapMemory(device, bufFeats.mem);
        }
        if (!dynamicEdits.empty()) {
            VK_CHECK(vkMapMemory(device, bufEdits.mem, 0, sizeof(DynamicEditGPU) * dynamicEdits.size(), 0, &p));
            std::memcpy(p, dynamicEdits.data(), sizeof(DynamicEditGPU) * dynamicEdits.size());
            vkUnmapMemory(device, bufEdits.mem);
        }
    }

    // Add a persistent dynamic edit (player dig, fresh meteor crater, etc.) and mark overlapping tiles dirty!
    int add_dynamic_edit(const DynamicEditGPU& edit) {
        dynamicEdits.push_back(edit);
        upload_feature_buffers();
        int marked = 0;
        const float rPad = edit.radius * 1.9f;
        for (auto& t : tiles) {
            float gutterW = (float(TILE_GUTTER) / float(TILE_INNER_RES)) * t.size;
            float minX = t.originX - gutterW - rPad;
            float maxX = t.originX + t.size + gutterW + rPad;
            float minZ = t.originZ - gutterW - rPad;
            float maxZ = t.originZ + t.size + gutterW + rPad;
            if (edit.cx >= minX && edit.cx <= maxX && edit.cz >= minZ && edit.cz <= maxZ) {
                t.dirty = true;
                ++marked;
            }
        }
        return marked;
    }

    // Re-bake all dirty tiles top-down (height cascade + PBR synth + zero-copy JTC-Direct-BC7 encode).
    // If `onTileBaked` is provided, caller can also capture raw RGBA8 scratch images before encoding.
    RebakeStats bake_dirty_tiles(jtc::JtcDirectBC7GpuEncoder& enc, double rdLambda,
                                 bool toksvigNormals = true,
                                 const std::function<void(QuadTile&)>& afterSynthHook = nullptr) {
        RebakeStats st{};
        auto tAll0 = std::chrono::steady_clock::now();

        // Sort order: tiles are already stored top-down (level 0 -> level 5), so parents always bake before children!
        static const float kOctFreq[6] = {0.0005f, 0.0022f, 0.0052f, 0.0115f, 0.026f, 0.062f};
        static const float kOctAmp[6]  = {0.0f,    14.0f,   7.2f,    3.4f,    1.45f,  0.55f};

        for (auto& t : tiles) {
            if (!t.dirty) continue;

            // Step 1: Cascaded GPU heightfield (parent bicubic + single simplex octave + features/edits)
            auto th0 = std::chrono::steady_clock::now();
            {
                VkImageView pView = (t.parentId >= 0) ? tiles[t.parentId].heightView : t.heightView;
                VkDescriptorImageInfo iPar{sampNearestClamp, pView, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo iDst{VK_NULL_HANDLE, t.heightView, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo bF{bufFeats.buf, 0, VK_WHOLE_SIZE};
                VkDescriptorBufferInfo bE{bufEdits.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w[4] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHeight, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iPar, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHeight, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDst, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHeight, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bF, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHeight, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bE, nullptr},
                };
                vkUpdateDescriptorSets(device, 4, w, 0, nullptr);

                struct HeightPC {
                    float ox, oz, size; int level;
                    float pux, puz, pscale; uint32_t nFeats;
                    uint32_t nEdits; int hasParent; float freq, amp;
                } pc{};
                pc.ox = t.originX; pc.oz = t.originZ; pc.size = t.size; pc.level = t.level;
                if (t.parentId >= 0) {
                    const auto& pt = tiles[t.parentId];
                    pc.pux = (t.originX - pt.originX) / pt.size;
                    pc.puz = (t.originZ - pt.originZ) / pt.size;
                    pc.pscale = t.size / pt.size;
                    pc.hasParent = 1;
                } else {
                    pc.hasParent = 0;
                }
                pc.nFeats = uint32_t(macroFeatures.size());
                pc.nEdits = uint32_t(dynamicEdits.size());
                pc.freq = kOctFreq[std::min(t.level, 5)];
                pc.amp  = kOctAmp[std::min(t.level, 5)];

                VkCommandBuffer cmd = begin_cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHeight);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHeight, 0, 1, &dsHeight, 0, nullptr);
                vkCmdPushConstants(cmd, plHeight, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, TILE_TEX_RES / 16, TILE_TEX_RES / 16, 1);
                end_submit_wait(cmd);
            }
            auto th1 = std::chrono::steady_clock::now();
            st.heightMs += std::chrono::duration<double, std::milli>(th1 - th0).count();

            // Only leaf tiles (tiles actually rendered) need PBR synth & BC7 texture bake!
            // Non-leaf interior nodes serve purely as cascaded heightfield parents (still fast!).
            if (!t.isLeaf) {
                t.dirty = false;
                continue;
            }

            // Step 2: Synthesize 8-ch PBR surface directly into GpuJtcDirectEncoder scratch images!
            auto ts0 = std::chrono::steady_clock::now();
            {
                VkDescriptorImageInfo iH{VK_NULL_HANDLE, t.heightView, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo iY0{VK_NULL_HANDLE, scratchY0View, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo iY1{VK_NULL_HANDLE, scratchY1View, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo bF{bufFeats.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w[4] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSynth, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iH, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSynth, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSynth, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSynth, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bF, nullptr},
                };
                vkUpdateDescriptorSets(device, 4, w, 0, nullptr);

                struct SynthPC { float ox, oz, size; uint32_t nFeats; int level, p0, p1, p2; } pc{};
                pc.ox = t.originX; pc.oz = t.originZ; pc.size = t.size;
                pc.nFeats = uint32_t(macroFeatures.size()); pc.level = t.level;

                VkCommandBuffer cmd = begin_cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSynth);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plSynth, 0, 1, &dsSynth, 0, nullptr);
                vkCmdPushConstants(cmd, plSynth, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, TILE_TEX_RES / 16, TILE_TEX_RES / 16, 1);
                end_submit_wait(cmd);
            }
            auto ts1 = std::chrono::steady_clock::now();
            st.synthMs += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            if (afterSynthHook) afterSynthHook(t);

            // Step 3: Zero-copy GPU encode -> JTC-Direct-BC7!
            auto te0 = std::chrono::steady_clock::now();
            auto allocTile = [&](int chosenDiv, int numMips0, int w1, int h1, int numMips1,
                                 VkImage& p0, VkImageView& v0, VkImage& p1, VkImageView& v1) {
                t.chosenDiv = chosenDiv;
                if (t.bc7P0View) vkDestroyImageView(device, t.bc7P0View, nullptr);
                if (t.bc7P0Img)  vkDestroyImage(device, t.bc7P0Img, nullptr);
                if (t.bc7P0Mem)  vkFreeMemory(device, t.bc7P0Mem, nullptr);
                if (t.bc7P1View) vkDestroyImageView(device, t.bc7P1View, nullptr);
                if (t.bc7P1Img)  vkDestroyImage(device, t.bc7P1Img, nullptr);
                if (t.bc7P1Mem)  vkFreeMemory(device, t.bc7P1Mem, nullptr);
                create_bc7_img(TILE_TEX_RES, TILE_TEX_RES, uint32_t(numMips0), t.bc7P0Img, t.bc7P0Mem, t.bc7P0View);
                create_bc7_img(uint32_t(w1), uint32_t(h1), uint32_t(numMips1), t.bc7P1Img, t.bc7P1Mem, t.bc7P1View);
                p0 = t.bc7P0Img; v0 = t.bc7P0View; p1 = t.bc7P1Img; v1 = t.bc7P1View;
            };
            t.bc7Bytes = enc.encode_from_gpu_images_adaptive(
                TILE_TEX_RES, TILE_TEX_RES, /*hasCh7=*/true, rdLambda, allocTile,
                t.matGPU.M0, t.matGPU.M1, t.matGPU.bias, &t.chosenDiv,
                toksvigNormals, t.matGPU.latMean0, t.matGPU.latMean1);
            t.matGPU.flags = 1u;
            auto te1 = std::chrono::steady_clock::now();
            st.encMs += std::chrono::duration<double, std::milli>(te1 - te0).count();
            st.totalBc7Bytes += t.bc7Bytes;
            ++st.tilesBaked;
            t.dirty = false;
        }
        auto tAll1 = std::chrono::steady_clock::now();
        st.totalMs = std::chrono::duration<double, std::milli>(tAll1 - tAll0).count();
        return st;
    }

    // -------------------------------------------------------------------------
    // Opportunistic Deferred Compression Path (Dynamic VRAM-Driven Scratch Pool):
    //   1. Fast path: bake_dirty_tiles_uncompressed() allocates raw RGBA8 tiles
    //      lazily on demand up to live available GPU VRAM (via VK_EXT_memory_budget,
    //      with NO arbitrary slot cap), coalescing repeated edits on hot tiles
    //      in-place with ZERO wasted BC7 encodes!
    //   2. Idle-budget path: compact_opportunistic() compresses cooled hot tiles
    //      into JTC-Direct-BC7 when the GPU has spare frame time, and
    //      reclaim_free_raw_slots() frees raw VRAM back to the driver once synced.
    // -------------------------------------------------------------------------
    static constexpr uint32_t RAW_TILE_MIPS = 7; // 256 -> 4

    struct VramBudget {
        uint64_t budgetBytes = 0;
        uint64_t usageBytes = 0;
        uint64_t freeBytes = 0;
        uint64_t reserveBytes = 0;
        bool hasMemoryBudgetExt = false;
    };

    static constexpr uint64_t raw_slot_bytes_exact() {
        uint64_t perPlane = 0;
        for (uint32_t m = 0; m < RAW_TILE_MIPS; ++m)
            perPlane += uint64_t(TILE_TEX_RES >> m) * uint64_t(TILE_TEX_RES >> m) * 4ull;
        return perPlane * 2ull; // 2x RGBA8 mip chains = 699,008 B (~0.67 MB)
    }

    VramBudget query_vram_budget() const {
        VramBudget vb{};
        vb.hasMemoryBudgetExt = hasMemBudgetExt;
        if (hasMemBudgetExt) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 mp2{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
            mp2.pNext = &bud;
            vkGetPhysicalDeviceMemoryProperties2(pd, &mp2);
            const auto& mp = mp2.memoryProperties;
            for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
                if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    vb.budgetBytes += bud.heapBudget[h];
                    vb.usageBytes  += bud.heapUsage[h];
                }
            }
        } else {
            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(pd, &mp);
            for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
                if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                    vb.budgetBytes += mp.memoryHeaps[h].size;
            }
            vb.usageBytes = allocated_raw_vram_bytes();
        }
        vb.freeBytes = (vb.budgetBytes > vb.usageBytes) ? (vb.budgetBytes - vb.usageBytes) : 0ull;
        // Keep a small OS/driver safety margin (~6% of budget, clamped to [64 MB, 256 MB])
        vb.reserveBytes = std::clamp<uint64_t>(vb.budgetBytes / 16ull, 64ull << 20, 256ull << 20);
        return vb;
    }

    bool is_vram_pressured() const {
        VramBudget vb = query_vram_budget();
        return vb.freeBytes <= vb.reserveBytes + raw_slot_bytes_exact() * 4ull;
    }

    VkImageView tile_active_view_p0(int tid) const {
        const auto& t = tiles[tid];
        return (t.isUncompressed && t.rawSlot >= 0) ? rawPool[t.rawSlot].y0FullView : t.bc7P0View;
    }
    VkImageView tile_active_view_p1(int tid) const {
        const auto& t = tiles[tid];
        return (t.isUncompressed && t.rawSlot >= 0) ? rawPool[t.rawSlot].y1FullView : t.bc7P1View;
    }
    int active_raw_slots() const {
        int cnt = 0;
        for (const auto& s : rawPool) if (s.inUse) ++cnt;
        return cnt;
    }
    int allocated_raw_slots() const {
        int cnt = 0;
        for (const auto& s : rawPool) if (s.y0Img != VK_NULL_HANDLE) ++cnt;
        return cnt;
    }
    uint64_t raw_slot_bytes() const { return raw_slot_bytes_exact(); }
    uint64_t allocated_raw_vram_bytes() const {
        uint64_t sum = 0;
        for (const auto& s : rawPool) if (s.y0Img != VK_NULL_HANDLE) sum += s.bytes;
        return sum;
    }
    uint64_t active_terrain_vram_bytes() const {
        uint64_t sum = 0;
        for (const auto& t : tiles) {
            if (!t.isLeaf) continue;
            if (t.isUncompressed && t.rawSlot >= 0) sum += rawPool[t.rawSlot].bytes;
            else sum += t.bc7Bytes;
        }
        return sum;
    }

    // Release unused raw scratch slots back to Vulkan (call AFTER syncing descriptors to BC7 views)
    void reclaim_free_raw_slots(int keepWarm = 0) {
        int freeKept = 0;
        for (auto& s : rawPool) {
            if (!s.inUse && s.y0Img != VK_NULL_HANDLE) {
                if (freeKept < keepWarm) {
                    ++freeKept;
                } else {
                    destroy_raw_slot(s);
                }
            }
        }
    }

    // Reset all dynamic edits back to a clean state (for A/B sync vs opportunistic pacing benchmarks)
    void clear_dynamic_edits_and_mark_all_clean_bc7() {
        dynamicEdits.clear();
        for (auto& s : rawPool) { s.inUse = false; s.ownerTile = -1; }
        for (auto& t : tiles) {
            t.isUncompressed = false;
            t.rawSlot = -1;
            t.lastTouchedFrame = 0;
            t.dirty = true;
        }
        upload_feature_buffers();
    }

    // Mark a specific leaf tile (+ its ancestor chain if needed) dirty to simulate streaming arrival
    void mark_tile_dirty(int tid) {
        if (tid >= 0 && tid < int(tiles.size())) tiles[tid].dirty = true;
    }

    // Fast Sub-Millisecond Uncompressed Bake (Height + PBR Synth + GPU Blit Mips into dynamic VRAM pool!)
    RebakeStats bake_dirty_tiles_uncompressed(jtc::JtcDirectBC7GpuEncoder& enc, double rdLambda,
                                              uint64_t curFrame, bool toksvigNormals = true) {
        RebakeStats st{};
        auto tAll0 = std::chrono::steady_clock::now();
        static const float kOctFreq[6] = {0.0005f, 0.0022f, 0.0052f, 0.0115f, 0.026f, 0.062f};
        static const float kOctAmp[6]  = {0.0f,    14.0f,   7.2f,    3.4f,    1.45f,  0.55f};

        for (auto& t : tiles) {
            if (!t.dirty) continue;

            // Step 1: Cascaded GPU heightfield (identical to sync path)
            auto th0 = std::chrono::steady_clock::now();
            dispatch_tile_height(t, kOctFreq[std::min(t.level, 5)], kOctAmp[std::min(t.level, 5)]);
            auto th1 = std::chrono::steady_clock::now();
            st.heightMs += std::chrono::duration<double, std::milli>(th1 - th0).count();

            if (!t.isLeaf) { t.dirty = false; continue; }

            // Acquire, reuse, or dynamically grow raw slot up to available GPU VRAM!
            if (t.isUncompressed && t.rawSlot >= 0) {
                // Already hot! Overwriting in-place avoids a completely wasted BC7 encode!
                ++st.coalescedHot;
            } else {
                int slot = acquire_or_grow_raw_slot();
                if (slot < 0) {
                    // Only triggered if real GPU VRAM headroom is exhausted: compact oldest hot tile!
                    int victim = find_oldest_hot_tile();
                    if (victim >= 0) {
                        double cMs = compact_single_tile(victim, enc, rdLambda, toksvigNormals);
                        st.encMs += cMs;
                        ++st.forcedEvictions;
                    }
                    slot = find_free_allocated_raw_slot();
                }
                t.rawSlot = slot;
                t.isUncompressed = true;
                rawPool[slot].inUse = true;
                rawPool[slot].ownerTile = t.id;
            }
            t.lastTouchedFrame = curFrame;

            // Step 2: Synthesize 8-ch PBR straight into rawPool[slot] Mip 0 + GPU Blit Mip Chain!
            auto ts0 = std::chrono::steady_clock::now();
            auto& rs = rawPool[t.rawSlot];
            {
                VkDescriptorImageInfo iH{VK_NULL_HANDLE, t.heightView, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo iY0{VK_NULL_HANDLE, rs.y0Mip0View, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo iY1{VK_NULL_HANDLE, rs.y1Mip0View, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorBufferInfo bF{bufFeats.buf, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w[4] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSynth, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iH, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSynth, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSynth, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSynth, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bF, nullptr},
                };
                vkUpdateDescriptorSets(device, 4, w, 0, nullptr);

                struct SynthPC { float ox, oz, size; uint32_t nFeats; int level, p0, p1, p2; } pc{};
                pc.ox = t.originX; pc.oz = t.originZ; pc.size = t.size;
                pc.nFeats = uint32_t(macroFeatures.size()); pc.level = t.level;

                VkCommandBuffer cmd = begin_cmd();
                // Transition Mip 0 -> GENERAL for compute write
                barrier_img_mips(cmd, rs.y0Img, 0, 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
                barrier_img_mips(cmd, rs.y1Img, 0, 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSynth);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plSynth, 0, 1, &dsSynth, 0, nullptr);
                vkCmdPushConstants(cmd, plSynth, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, TILE_TEX_RES / 16, TILE_TEX_RES / 16, 1);

                // Generate full mip chain (Mips 1..6) on GPU via hardware vkCmdBlitImage!
                generate_raw_mips_cmd(cmd, rs.y0Img);
                generate_raw_mips_cmd(cmd, rs.y1Img);
                end_submit_wait(cmd);
            }
            auto ts1 = std::chrono::steady_clock::now();
            st.synthMs += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            // Set zero-branch identity PlanetMatGPU so the existing DirectBC7 shader reads raw RGBA8 directly!
            t.matGPU = make_identity_raw_mat();
            t.matGPU.tex0Idx = uint32_t(t.texSlotP0);
            t.matGPU.tex1Idx = uint32_t(t.texSlotP1);
            ++st.tilesBaked;
            t.dirty = false;
        }
        auto tAll1 = std::chrono::steady_clock::now();
        st.totalMs = std::chrono::duration<double, std::milli>(tAll1 - tAll0).count();
        return st;
    }

    // Opportunistic Idle-Budget Background Compactor:
    //   Compresses cooled hot tiles (or oldest under actual GPU VRAM pressure)
    //   into JTC-Direct-BC7 strictly while spare frame-time budget remains!
    CompactStats compact_opportunistic(jtc::JtcDirectBC7GpuEncoder& enc, double rdLambda,
                                       double spareBudgetMs, uint64_t curFrame,
                                       uint64_t cooldownFrames = 4, bool toksvigNormals = true,
                                       int maxTiles = 2) {
        CompactStats cs{};
        double usedMs = 0.0;
        while (cs.tilesCompacted < maxTiles) {
            bool vramPressured = is_vram_pressured();
            double minNeeded = vramPressured ? 1.5 : 3.2;
            if (spareBudgetMs - usedMs < minNeeded) break;

            int cand = find_compaction_candidate(curFrame, vramPressured ? 0ull : cooldownFrames);
            if (cand < 0) break;

            double cMs = compact_single_tile(cand, enc, rdLambda, toksvigNormals);
            usedMs += cMs;
            cs.compactMs += cMs;
            cs.bc7BytesProduced += tiles[cand].bc7Bytes;
            cs.rawBytesFreed += raw_slot_bytes_exact();
            ++cs.tilesCompacted;
        }
        return cs;
    }

    // Readback a specific leaf tile's heightfield to CPU so ground-level props sit flush on the terrain!
    std::vector<float> readback_tile_heights(int tileId) const {
        const auto& t = tiles[tileId];
        VkCommandBuffer cmd = begin_cmd();
        barrier_img(cmd, t.heightImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {TILE_TEX_RES, TILE_TEX_RES, 1};
        vkCmdCopyImageToBuffer(cmd, t.heightImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bufReadback.buf, 1, &r);
        barrier_img(cmd, t.heightImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
        end_submit_wait(cmd);

        std::vector<float> out(TILE_TEX_RES * TILE_TEX_RES);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, bufReadback.mem, 0, TILE_TEX_RES * TILE_TEX_RES * 8, 0, &p));
        const float* rg = static_cast<const float*>(p);
        for (int i = 0; i < TILE_TEX_RES * TILE_TEX_RES; ++i) out[i] = rg[i * 2];
        vkUnmapMemory(device, bufReadback.mem);
        return out;
    }

    // Query world height at (wx, wz) using cached CPU height arrays for leaf tiles
    float sample_world_height(float wx, float wz, const std::vector<std::vector<float>>& leafHeights) const {
        // Pick finest leaf tile containing (wx, wz)
        int bestIdx = -1;
        float bestSize = 1e30f;
        for (size_t i = 0; i < tiles.size(); ++i) {
            const auto& t = tiles[i];
            if (!t.isLeaf || leafHeights[i].empty()) continue;
            if (wx >= t.originX && wx <= t.originX + t.size &&
                wz >= t.originZ && wz <= t.originZ + t.size && t.size < bestSize) {
                bestSize = t.size;
                bestIdx = int(i);
            }
        }
        if (bestIdx < 0) return 0.0f;
        const auto& t = tiles[bestIdx];
        const auto& h = leafHeights[bestIdx];
        float u = (wx - t.originX) / t.size;
        float v = (wz - t.originZ) / t.size;
        float px = u * float(TILE_INNER_RES) + float(TILE_GUTTER) - 0.5f;
        float py = v * float(TILE_INNER_RES) + float(TILE_GUTTER) - 0.5f;
        int x0 = std::clamp(int(std::floor(px)), 0, TILE_TEX_RES - 2);
        int y0 = std::clamp(int(std::floor(py)), 0, TILE_TEX_RES - 2);
        float fx = std::clamp(px - float(x0), 0.0f, 1.0f);
        float fy = std::clamp(py - float(y0), 0.0f, 1.0f);
        float h00 = h[y0 * TILE_TEX_RES + x0];
        float h10 = h[y0 * TILE_TEX_RES + x0 + 1];
        float h01 = h[(y0 + 1) * TILE_TEX_RES + x0];
        float h11 = h[(y0 + 1) * TILE_TEX_RES + x0 + 1];
        return (h00 * (1 - fx) + h10 * fx) * (1 - fy) + (h01 * (1 - fx) + h11 * fx) * fy;
    }

private:
    struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; size_t size = 0; };
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t qFamily = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkImageView scratchY0View = VK_NULL_HANDLE, scratchY1View = VK_NULL_HANDLE;
    bool initialized = false;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSampler sampNearestClamp = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;

    Buf bufFeats, bufEdits, bufReadback;
    VkDescriptorSetLayout dslHeight = VK_NULL_HANDLE, dslSynth = VK_NULL_HANDLE;
    VkPipelineLayout plHeight = VK_NULL_HANDLE, plSynth = VK_NULL_HANDLE;
    VkPipeline pipeHeight = VK_NULL_HANDLE, pipeSynth = VK_NULL_HANDLE;
    VkDescriptorSet dsHeight = VK_NULL_HANDLE, dsSynth = VK_NULL_HANDLE;

    // Dynamic VRAM-driven uncompressed scratch pool (grows lazily up to live available GPU VRAM)
    bool hasMemBudgetExt = false;
    struct RawTileSlot {
        VkImage y0Img = VK_NULL_HANDLE, y1Img = VK_NULL_HANDLE;
        VkDeviceMemory y0Mem = VK_NULL_HANDLE, y1Mem = VK_NULL_HANDLE;
        VkImageView y0Mip0View = VK_NULL_HANDLE, y1Mip0View = VK_NULL_HANDLE;
        VkImageView y0FullView = VK_NULL_HANDLE, y1FullView = VK_NULL_HANDLE;
        uint64_t bytes = 0;
        bool inUse = false;
        int ownerTile = -1;
    };
    std::vector<RawTileSlot> rawPool;

    void detect_memory_budget_ext() {
        uint32_t cnt = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &cnt, nullptr);
        std::vector<VkExtensionProperties> exts(cnt);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &cnt, exts.data());
        hasMemBudgetExt = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
                hasMemBudgetExt = true;
                break;
            }
        }
    }

    bool init_raw_slot(RawTileSlot& s) {
        auto makePlane = [&](VkImage& img, VkDeviceMemory& mem, VkImageView& mip0V, VkImageView& fullV) -> bool {
            VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ci.imageType = VK_IMAGE_TYPE_2D; ci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ci.extent = {TILE_TEX_RES, TILE_TEX_RES, 1};
            ci.mipLevels = RAW_TILE_MIPS; ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(device, &ci, nullptr, &img) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(device, img, &mr);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = mr.size;
            ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (vkAllocateMemory(device, &ai, nullptr, &mem) != VK_SUCCESS) {
                vkDestroyImage(device, img, nullptr); img = VK_NULL_HANDLE;
                return false;
            }
            if (vkBindImageMemory(device, img, mem, 0) != VK_SUCCESS) return false;

            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(device, &vi, nullptr, &mip0V) != VK_SUCCESS) return false;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, RAW_TILE_MIPS, 0, 1};
            if (vkCreateImageView(device, &vi, nullptr, &fullV) != VK_SUCCESS) return false;
            return true;
        };
        if (!makePlane(s.y0Img, s.y0Mem, s.y0Mip0View, s.y0FullView) ||
            !makePlane(s.y1Img, s.y1Mem, s.y1Mip0View, s.y1FullView)) {
            destroy_raw_slot(s);
            return false;
        }
        s.bytes = raw_slot_bytes_exact();
        s.inUse = false;
        s.ownerTile = -1;
        return true;
    }

    void destroy_raw_slot(RawTileSlot& s) {
        if (s.y0Mip0View) { vkDestroyImageView(device, s.y0Mip0View, nullptr); s.y0Mip0View = VK_NULL_HANDLE; }
        if (s.y0FullView) { vkDestroyImageView(device, s.y0FullView, nullptr); s.y0FullView = VK_NULL_HANDLE; }
        if (s.y0Img)      { vkDestroyImage(device, s.y0Img, nullptr); s.y0Img = VK_NULL_HANDLE; }
        if (s.y0Mem)      { vkFreeMemory(device, s.y0Mem, nullptr); s.y0Mem = VK_NULL_HANDLE; }
        if (s.y1Mip0View) { vkDestroyImageView(device, s.y1Mip0View, nullptr); s.y1Mip0View = VK_NULL_HANDLE; }
        if (s.y1FullView) { vkDestroyImageView(device, s.y1FullView, nullptr); s.y1FullView = VK_NULL_HANDLE; }
        if (s.y1Img)      { vkDestroyImage(device, s.y1Img, nullptr); s.y1Img = VK_NULL_HANDLE; }
        if (s.y1Mem)      { vkFreeMemory(device, s.y1Mem, nullptr); s.y1Mem = VK_NULL_HANDLE; }
        s.bytes = 0;
        s.inUse = false;
        s.ownerTile = -1;
    }

    void destroy_raw_tile_pool() {
        for (auto& s : rawPool) destroy_raw_slot(s);
        rawPool.clear();
    }

    int find_free_allocated_raw_slot() const {
        for (size_t i = 0; i < rawPool.size(); ++i)
            if (!rawPool[i].inUse && rawPool[i].y0Img != VK_NULL_HANDLE) return int(i);
        return -1;
    }

    int acquire_or_grow_raw_slot() {
        // 1. Reuse any already-allocated free slot (zero Vulkan allocation cost)
        int slot = find_free_allocated_raw_slot();
        if (slot >= 0) return slot;

        // 2. Check live GPU VRAM headroom (no arbitrary slot cap!)
        VramBudget vb = query_vram_budget();
        if (vb.freeBytes <= vb.reserveBytes + raw_slot_bytes_exact()) return -1;

        // 3. Reuse an empty vector entry or append a new one lazily
        int emptyIdx = -1;
        for (size_t i = 0; i < rawPool.size(); ++i) {
            if (!rawPool[i].inUse && rawPool[i].y0Img == VK_NULL_HANDLE) {
                emptyIdx = int(i);
                break;
            }
        }
        if (emptyIdx < 0) {
            rawPool.emplace_back();
            emptyIdx = int(rawPool.size()) - 1;
        }
        if (!init_raw_slot(rawPool[emptyIdx])) return -1;
        return emptyIdx;
    }

    int find_oldest_hot_tile() const {
        int best = -1;
        uint64_t bestFrame = UINT64_MAX;
        for (const auto& t : tiles) {
            if (t.isLeaf && t.isUncompressed && t.rawSlot >= 0 && t.lastTouchedFrame < bestFrame) {
                bestFrame = t.lastTouchedFrame;
                best = t.id;
            }
        }
        return best;
    }

    int find_compaction_candidate(uint64_t curFrame, uint64_t cooldownFrames) const {
        int best = -1;
        uint64_t bestFrame = UINT64_MAX;
        for (const auto& t : tiles) {
            if (t.isLeaf && t.isUncompressed && t.rawSlot >= 0 &&
                curFrame >= t.lastTouchedFrame + cooldownFrames &&
                t.lastTouchedFrame < bestFrame) {
                bestFrame = t.lastTouchedFrame;
                best = t.id;
            }
        }
        return best;
    }

    void dispatch_tile_height(QuadTile& t, float freq, float amp) {
        VkImageView pView = (t.parentId >= 0) ? tiles[t.parentId].heightView : t.heightView;
        VkDescriptorImageInfo iPar{sampNearestClamp, pView, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iDst{VK_NULL_HANDLE, t.heightView, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bF{bufFeats.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bE{bufEdits.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[4] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHeight, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iPar, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHeight, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDst, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHeight, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bF, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHeight, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bE, nullptr},
        };
        vkUpdateDescriptorSets(device, 4, w, 0, nullptr);

        struct HeightPC {
            float ox, oz, size; int level;
            float pux, puz, pscale; uint32_t nFeats;
            uint32_t nEdits; int hasParent; float freq, amp;
        } pc{};
        pc.ox = t.originX; pc.oz = t.originZ; pc.size = t.size; pc.level = t.level;
        if (t.parentId >= 0) {
            const auto& pt = tiles[t.parentId];
            pc.pux = (t.originX - pt.originX) / pt.size;
            pc.puz = (t.originZ - pt.originZ) / pt.size;
            pc.pscale = t.size / pt.size;
            pc.hasParent = 1;
        }
        pc.nFeats = uint32_t(macroFeatures.size());
        pc.nEdits = uint32_t(dynamicEdits.size());
        pc.freq = freq; pc.amp = amp;

        VkCommandBuffer cmd = begin_cmd();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeHeight);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plHeight, 0, 1, &dsHeight, 0, nullptr);
        vkCmdPushConstants(cmd, plHeight, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, TILE_TEX_RES / 16, TILE_TEX_RES / 16, 1);
        end_submit_wait(cmd);
    }

    void generate_raw_mips_cmd(VkCommandBuffer cmd, VkImage img) const {
        barrier_img_mips(cmd, img, 0, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        barrier_img_mips(cmd, img, 1, RAW_TILE_MIPS - 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         0, VK_ACCESS_TRANSFER_WRITE_BIT);
        int mw = TILE_TEX_RES, mh = TILE_TEX_RES;
        for (uint32_t m = 1; m < RAW_TILE_MIPS; ++m) {
            int nw = std::max(1, mw >> 1), nh = std::max(1, mh >> 1);
            VkImageBlit bl{};
            bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
            bl.srcOffsets[1] = {mw, mh, 1};
            bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            bl.dstOffsets[1] = {nw, nh, 1};
            vkCmdBlitImage(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);
            barrier_img_mips(cmd, img, m, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            mw = nw; mh = nh;
        }
        barrier_img_mips(cmd, img, 0, RAW_TILE_MIPS, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    double compact_single_tile(int tid, jtc::JtcDirectBC7GpuEncoder& enc, double rdLambda, bool toksvigNormals) {
        auto& t = tiles[tid];
        auto& rs = rawPool[t.rawSlot];
        auto t0 = std::chrono::steady_clock::now();

        // Transition Mip 0 from SHADER_READ_ONLY_OPTIMAL -> GENERAL so encoder copies zero-copy on GPU!
        {
            VkCommandBuffer cmd = begin_cmd();
            barrier_img_mips(cmd, rs.y0Img, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            barrier_img_mips(cmd, rs.y1Img, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            end_submit_wait(cmd);
        }

        auto allocTile = [&](int chosenDiv, int numMips0, int w1, int h1, int numMips1,
                             VkImage& p0, VkImageView& v0, VkImage& p1, VkImageView& v1) {
            t.chosenDiv = chosenDiv;
            if (t.bc7P0View) vkDestroyImageView(device, t.bc7P0View, nullptr);
            if (t.bc7P0Img)  vkDestroyImage(device, t.bc7P0Img, nullptr);
            if (t.bc7P0Mem)  vkFreeMemory(device, t.bc7P0Mem, nullptr);
            if (t.bc7P1View) vkDestroyImageView(device, t.bc7P1View, nullptr);
            if (t.bc7P1Img)  vkDestroyImage(device, t.bc7P1Img, nullptr);
            if (t.bc7P1Mem)  vkFreeMemory(device, t.bc7P1Mem, nullptr);
            create_bc7_img(TILE_TEX_RES, TILE_TEX_RES, uint32_t(numMips0), t.bc7P0Img, t.bc7P0Mem, t.bc7P0View);
            create_bc7_img(uint32_t(w1), uint32_t(h1), uint32_t(numMips1), t.bc7P1Img, t.bc7P1Mem, t.bc7P1View);
            p0 = t.bc7P0Img; v0 = t.bc7P0View; p1 = t.bc7P1Img; v1 = t.bc7P1View;
        };
        t.bc7Bytes = enc.encode_from_gpu_images_adaptive(
            TILE_TEX_RES, TILE_TEX_RES, /*hasCh7=*/true, rdLambda, allocTile,
            t.matGPU.M0, t.matGPU.M1, t.matGPU.bias, &t.chosenDiv,
            toksvigNormals, t.matGPU.latMean0, t.matGPU.latMean1, rs.y0Img, rs.y1Img);
        t.matGPU.tex0Idx = uint32_t(t.texSlotP0);
        t.matGPU.tex1Idx = uint32_t(t.texSlotP1);
        t.matGPU.flags = 1u;

        // Release uncompressed scratch slot immediately back to pool!
        rs.inUse = false;
        rs.ownerTile = -1;
        t.rawSlot = -1;
        t.isUncompressed = false;

        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void barrier_img_mips(VkCommandBuffer cmd, VkImage img, uint32_t baseMip, uint32_t mipCount,
                          VkImageLayout oldL, VkImageLayout newL, VkAccessFlags srcA, VkAccessFlags dstA) const {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcA; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, baseMip, mipCount, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }

    int add_tile(int parentId, int level, int slot, float ox, float oz, float sz) {
        QuadTile t{};
        t.id = int(tiles.size());
        t.parentId = parentId;
        t.level = level;
        t.childSlot = slot;
        t.originX = ox; t.originZ = oz; t.size = sz;
        t.dirty = true; t.isLeaf = true;

        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R32G32_SFLOAT;
        ci.extent = {TILE_TEX_RES, TILE_TEX_RES, 1};
        ci.mipLevels = 1; ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(device, &ci, nullptr, &t.heightImg));
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(device, t.heightImg, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &t.heightMem));
        VK_CHECK(vkBindImageMemory(device, t.heightImg, t.heightMem, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = t.heightImg; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = VK_FORMAT_R32G32_SFLOAT;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &t.heightView));

        VkCommandBuffer cmd = begin_cmd();
        barrier_img(cmd, t.heightImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        end_submit_wait(cmd);

        tiles.push_back(t);
        return t.id;
    }

    void subdivide_tile(int idx) {
        tiles[idx].isLeaf = false;
        float ox = tiles[idx].originX;
        float oz = tiles[idx].originZ;
        float hs = tiles[idx].size * 0.5f;
        int lv = tiles[idx].level + 1;
        add_tile(idx, lv, 0, ox,      oz,      hs);
        add_tile(idx, lv, 1, ox + hs, oz,      hs);
        add_tile(idx, lv, 2, ox,      oz + hs, hs);
        add_tile(idx, lv, 3, ox + hs, oz + hs, hs);
    }

    // Build a clean crack-free nested quadtree from 4096 m root down to 128 m ground-level showcase tiles!
    // Every tile subdivided has all 4 quadrants populated, giving 16 rendered leaf tiles covering the entire
    // 4096 m x 4096 m planetary sector with 16x higher density right around the ground-level showcase (0, 0).
    void build_cascaded_hierarchy() {
        tiles.clear();
        // Level 0: [-2048, +2048] (size 4096 m)
        int root = add_tile(-1, 0, 0, -2048.0f, -2048.0f, 4096.0f);
        subdivide_tile(root); // Level 1: 4 tiles (2048 m), indices 1..4

        // Subdivide all 4 Level-1 tiles so Level 2 has 16 tiles (1024 m), then subdivide the 4 central
        // Level-2 tiles around (0,0) down to Level 3 (512 m), then the 4 central Level-3 tiles down to
        // Level 4 (256 m), and the 4 central Level-4 tiles down to Level 5 (128 m -> ~0.5 m/texel!).
        auto subdivide_near_origin = [&](int targetLevel, float maxDist) {
            std::vector<int> toSplit;
            for (const auto& t : tiles) {
                if (t.level == targetLevel && t.isLeaf) {
                    float cx = t.originX + t.size * 0.5f;
                    float cz = t.originZ + t.size * 0.5f;
                    if (std::abs(cx) <= maxDist && std::abs(cz) <= maxDist)
                        toSplit.push_back(t.id);
                }
            }
            for (int id : toSplit) subdivide_tile(id);
        };

        subdivide_near_origin(1, 1500.0f); // Level 2: 1024m tiles (full coverage)
        subdivide_near_origin(2,  700.0f); // Level 3: 512m tiles around [-1024, +1024]
        subdivide_near_origin(3,  350.0f); // Level 4: 256m tiles around [-512, +512]
        subdivide_near_origin(4,  180.0f); // Level 5: 128m tiles around [-256, +256]
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
        throw std::runtime_error("PlanetQuadtree: no matching memory type");
    }

    Buf create_buf(size_t sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) const {
        Buf b{}; b.size = sz;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = sz; ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &ci, nullptr, &b.buf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(device, b.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, props);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(device, b.buf, b.mem, 0));
        return b;
    }

    void destroy_buf(Buf& b) const {
        if (b.buf) vkDestroyBuffer(device, b.buf, nullptr);
        if (b.mem) vkFreeMemory(device, b.mem, nullptr);
        b = {};
    }

    void create_bc7_img(uint32_t w, uint32_t h, uint32_t mips,
                        VkImage& img, VkDeviceMemory& mem, VkImageView& view) const {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D; ci.format = VK_FORMAT_BC7_UNORM_BLOCK;
        ci.extent = {w, h, 1}; ci.mipLevels = mips; ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(device, &ci, nullptr, &img));
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(device, img, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &mem));
        VK_CHECK(vkBindImageMemory(device, img, mem, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = VK_FORMAT_BC7_UNORM_BLOCK;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &view));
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

} // namespace planet
