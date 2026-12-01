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
        pd = physDev; device = dev; queue = q;
        scratchY0View = encScratchY0; scratchY1View = encScratchY1;
        vku::create_cmd_pool_and_fence(device, queueFam, cmdPool, cmdBuf, fence);

        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(device, &sci, nullptr, &sampNearestClamp));

        VkDescriptorPoolSize ps[] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 8; dpci.poolSizeCount = 3; dpci.pPoolSizes = ps;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));

        constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        bufFeats    = vku::create_buf(pd, device, sizeof(MacroFeatureGPU) * 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHost);
        bufEdits    = vku::create_buf(pd, device, sizeof(DynamicEditGPU) * 64,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHost);
        bufReadback = vku::create_buf(pd, device, TILE_TEX_RES * TILE_TEX_RES * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHost);

        pHeight = vku::create_compute_pipe(device, build_shader_quadtree_height().c_str(), "qt_height.comp", {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 48);
        pSynth = vku::create_compute_pipe(device, build_shader_terrain_pbr_synth().c_str(), "qt_pbr_synth.comp", {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }, 32);
        dsHeight = vku::alloc_ds(device, descPool, pHeight.dsl);
        dsSynth  = vku::alloc_ds(device, descPool, pSynth.dsl);

        populate_default_planet_features();
        upload_feature_buffers();
        build_cascaded_hierarchy();
        detect_memory_budget_ext();
        initialized = true;
    }

    void destroy() {
        if (!initialized) return;
        vkDeviceWaitIdle(device);
        destroy_raw_tile_pool();
        for (auto& t : tiles) {
            auto kill3 = [&](VkImageView& v, VkImage& im, VkDeviceMemory& m) {
                if (v) vkDestroyImageView(device, v, nullptr);
                if (im) vkDestroyImage(device, im, nullptr);
                if (m) vkFreeMemory(device, m, nullptr);
            };
            kill3(t.heightView, t.heightImg, t.heightMem);
            kill3(t.bc7P0View, t.bc7P0Img, t.bc7P0Mem);
            kill3(t.bc7P1View, t.bc7P1Img, t.bc7P1Mem);
        }
        tiles.clear();
        vku::destroy_pipe(device, pHeight); vku::destroy_pipe(device, pSynth);
        vku::destroy_buf(device, bufFeats); vku::destroy_buf(device, bufEdits); vku::destroy_buf(device, bufReadback);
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
        macroFeatures = {
            {   0.0f,    0.0f, 1900.0f,  52.0f,  1.00f,  0.00f, 0.50f, FEAT_CONTINENT},
            { -80.0f, -520.0f,  980.0f, 185.0f,  0.94f,  0.34f, 0.30f, FEAT_RIDGE},
            { 680.0f,  120.0f,  720.0f, 140.0f, -0.30f,  0.95f, 0.32f, FEAT_RIDGE},
            {-580.0f, -440.0f,  460.0f, 245.0f,  0.00f,  0.00f, 0.19f, FEAT_VOLCANO},
            {-460.0f,  430.0f,  340.0f,  72.0f,  0.00f,  0.00f, 1.00f, FEAT_CRATER},
            { 280.0f, -210.0f,  145.0f,  34.0f,  0.00f,  0.00f, 0.00f, FEAT_CRATER},
            {  95.0f,  105.0f,   58.0f,  14.0f,  0.00f,  0.00f, 0.00f, FEAT_CRATER},
            { 240.0f,  340.0f,  900.0f,  44.0f,  0.78f, -0.62f, 0.14f, FEAT_VALLEY},
        };
    }

    void upload_feature_buffers() {
        if (!macroFeatures.empty()) vku::upload_host_buf(device, bufFeats, macroFeatures.data(), sizeof(MacroFeatureGPU) * macroFeatures.size());
        if (!dynamicEdits.empty())  vku::upload_host_buf(device, bufEdits, dynamicEdits.data(),  sizeof(DynamicEditGPU)  * dynamicEdits.size());
    }

    int add_dynamic_edit(const DynamicEditGPU& edit) {
        dynamicEdits.push_back(edit);
        upload_feature_buffers();
        int marked = 0;
        const float rPad = edit.radius * 1.9f;
        for (auto& t : tiles) {
            float g = (float(TILE_GUTTER) / float(TILE_INNER_RES)) * t.size + rPad;
            if (edit.cx >= t.originX - g && edit.cx <= t.originX + t.size + g &&
                edit.cz >= t.originZ - g && edit.cz <= t.originZ + t.size + g) { t.dirty = true; ++marked; }
        }
        return marked;
    }

    RebakeStats bake_dirty_tiles(jtc::JtcDirectBC7GpuEncoder& enc, double rdLambda,
                                 bool toksvigNormals = true,
                                 const std::function<void(QuadTile&)>& afterSynthHook = nullptr) {
        RebakeStats st{};
        auto tAll0 = std::chrono::steady_clock::now();
        static constexpr float kOctFreq[6] = {0.0005f, 0.0022f, 0.0052f, 0.0115f, 0.026f, 0.062f};
        static constexpr float kOctAmp[6]  = {0.0f,    14.0f,   7.2f,    3.4f,    1.45f,  0.55f};

        for (auto& t : tiles) {
            if (!t.dirty) continue;
            auto th0 = std::chrono::steady_clock::now();
            dispatch_tile_height(t, kOctFreq[std::min(t.level, 5)], kOctAmp[std::min(t.level, 5)]);
            st.heightMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
            if (!t.isLeaf) { t.dirty = false; continue; }

            auto ts0 = std::chrono::steady_clock::now();
            dispatch_tile_synth(t, scratchY0View, scratchY1View, nullptr);
            st.synthMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            if (afterSynthHook) afterSynthHook(t);

            auto te0 = std::chrono::steady_clock::now();
            t.bc7Bytes = encode_tile_bc7(t, enc, rdLambda, toksvigNormals, VK_NULL_HANDLE, VK_NULL_HANDLE);
            st.encMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
            st.totalBc7Bytes += t.bc7Bytes;
            ++st.tilesBaked;
            t.dirty = false;
        }
        st.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tAll0).count();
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

            auto ts0 = std::chrono::steady_clock::now();
            auto& rs = rawPool[t.rawSlot];
            dispatch_tile_synth(t, rs.y0Mip0View, rs.y1Mip0View, &rs);
            st.synthMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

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

    std::vector<float> readback_tile_heights(int tileId) const {
        const auto& t = tiles[tileId];
        VkCommandBuffer cmd = vku::begin_cmd(cmdBuf);
        vku::barrier_img(cmd, t.heightImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {TILE_TEX_RES, TILE_TEX_RES, 1};
        vkCmdCopyImageToBuffer(cmd, t.heightImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bufReadback.buf, 1, &r);
        vku::barrier_img(cmd, t.heightImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
        vku::end_submit_wait(device, queue, fence, cmd);

        std::vector<float> out(TILE_TEX_RES * TILE_TEX_RES);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, bufReadback.mem, 0, TILE_TEX_RES * TILE_TEX_RES * 8, 0, &p));
        const float* rg = static_cast<const float*>(p);
        for (int i = 0; i < TILE_TEX_RES * TILE_TEX_RES; ++i) out[i] = rg[i * 2];
        vkUnmapMemory(device, bufReadback.mem);
        return out;
    }

    float sample_world_height(float wx, float wz, const std::vector<std::vector<float>>& leafHeights) const {
        int bestIdx = -1;
        float bestSize = 1e30f;
        for (size_t i = 0; i < tiles.size(); ++i) {
            const auto& t = tiles[i];
            if (t.isLeaf && !leafHeights[i].empty() && wx >= t.originX && wx <= t.originX + t.size &&
                wz >= t.originZ && wz <= t.originZ + t.size && t.size < bestSize) { bestSize = t.size; bestIdx = int(i); }
        }
        if (bestIdx < 0) return 0.0f;
        const auto& t = tiles[bestIdx];
        const auto& h = leafHeights[bestIdx];
        float px = ((wx - t.originX) / t.size) * float(TILE_INNER_RES) + float(TILE_GUTTER) - 0.5f;
        float py = ((wz - t.originZ) / t.size) * float(TILE_INNER_RES) + float(TILE_GUTTER) - 0.5f;
        int x0 = std::clamp(int(std::floor(px)), 0, TILE_TEX_RES - 2);
        int y0 = std::clamp(int(std::floor(py)), 0, TILE_TEX_RES - 2);
        float fx = std::clamp(px - float(x0), 0.0f, 1.0f), fy = std::clamp(py - float(y0), 0.0f, 1.0f);
        return (h[y0*TILE_TEX_RES + x0]*(1 - fx) + h[y0*TILE_TEX_RES + x0 + 1]*fx)*(1 - fy)
             + (h[(y0+1)*TILE_TEX_RES + x0]*(1 - fx) + h[(y0+1)*TILE_TEX_RES + x0 + 1]*fx)*fy;
    }

private:
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkImageView scratchY0View = VK_NULL_HANDLE, scratchY1View = VK_NULL_HANDLE;
    bool initialized = false;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSampler sampNearestClamp = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;

    vku::Buf bufFeats, bufEdits, bufReadback;
    vku::CompPipe pHeight, pSynth;
    VkDescriptorSet dsHeight = VK_NULL_HANDLE, dsSynth = VK_NULL_HANDLE;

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
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) { hasMemBudgetExt = true; break; }
    }

    bool init_raw_slot(RawTileSlot& s) {
        auto makePlane = [&](VkImage& img, VkDeviceMemory& mem, VkImageView& mip0V, VkImageView& fullV) -> bool {
            VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ci.imageType = VK_IMAGE_TYPE_2D; ci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ci.extent = {TILE_TEX_RES, TILE_TEX_RES, 1}; ci.mipLevels = RAW_TILE_MIPS;
            ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            if (vkCreateImage(device, &ci, nullptr, &img) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(device, img, &mr);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = mr.size;
            ai.memoryTypeIndex = vku::find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (vkAllocateMemory(device, &ai, nullptr, &mem) != VK_SUCCESS) { vkDestroyImage(device, img, nullptr); img = VK_NULL_HANDLE; return false; }
            if (vkBindImageMemory(device, img, mem, 0) != VK_SUCCESS) return false;
            mip0V = vku::make_view(device, img, VK_FORMAT_R8G8B8A8_UNORM, 0, 1);
            fullV = vku::make_view(device, img, VK_FORMAT_R8G8B8A8_UNORM, 0, RAW_TILE_MIPS);
            return true;
        };
        if (!makePlane(s.y0Img, s.y0Mem, s.y0Mip0View, s.y0FullView) ||
            !makePlane(s.y1Img, s.y1Mem, s.y1Mip0View, s.y1FullView)) { destroy_raw_slot(s); return false; }
        s.bytes = raw_slot_bytes_exact(); s.inUse = false; s.ownerTile = -1;
        return true;
    }

    void destroy_raw_slot(RawTileSlot& s) {
        for (auto* v : {&s.y0Mip0View, &s.y0FullView, &s.y1Mip0View, &s.y1FullView}) if (*v) { vkDestroyImageView(device, *v, nullptr); *v = VK_NULL_HANDLE; }
        for (auto* i : {&s.y0Img, &s.y1Img}) if (*i) { vkDestroyImage(device, *i, nullptr); *i = VK_NULL_HANDLE; }
        for (auto* m : {&s.y0Mem, &s.y1Mem}) if (*m) { vkFreeMemory(device, *m, nullptr); *m = VK_NULL_HANDLE; }
        s.bytes = 0; s.inUse = false; s.ownerTile = -1;
    }

    void destroy_raw_tile_pool() { for (auto& s : rawPool) destroy_raw_slot(s); rawPool.clear(); }

    int find_free_allocated_raw_slot() const {
        for (size_t i = 0; i < rawPool.size(); ++i)
            if (!rawPool[i].inUse && rawPool[i].y0Img != VK_NULL_HANDLE) return int(i);
        return -1;
    }

    int acquire_or_grow_raw_slot() {
        int slot = find_free_allocated_raw_slot();
        if (slot >= 0) return slot;
        VramBudget vb = query_vram_budget();
        if (vb.freeBytes <= vb.reserveBytes + raw_slot_bytes_exact()) return -1;
        int emptyIdx = -1;
        for (size_t i = 0; i < rawPool.size(); ++i)
            if (!rawPool[i].inUse && rawPool[i].y0Img == VK_NULL_HANDLE) { emptyIdx = int(i); break; }
        if (emptyIdx < 0) { rawPool.emplace_back(); emptyIdx = int(rawPool.size()) - 1; }
        return init_raw_slot(rawPool[emptyIdx]) ? emptyIdx : -1;
    }

    int find_compaction_candidate(uint64_t curFrame, uint64_t cooldownFrames) const {
        int best = -1; uint64_t bestFrame = UINT64_MAX;
        for (const auto& t : tiles)
            if (t.isLeaf && t.isUncompressed && t.rawSlot >= 0 &&
                curFrame >= t.lastTouchedFrame + cooldownFrames && t.lastTouchedFrame < bestFrame) {
                bestFrame = t.lastTouchedFrame; best = t.id;
            }
        return best;
    }
    int find_oldest_hot_tile() const { return find_compaction_candidate(UINT64_MAX, 0); }

    void dispatch_tile_height(QuadTile& t, float freq, float amp) {
        VkImageView pView = (t.parentId >= 0) ? tiles[t.parentId].heightView : t.heightView;
        VkDescriptorImageInfo iPar{sampNearestClamp, pView, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iDst{VK_NULL_HANDLE, t.heightView, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bF{bufFeats.buf, 0, VK_WHOLE_SIZE}, bE{bufEdits.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[] = {
            vku::w_img(dsHeight, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iPar),
            vku::w_img(dsHeight, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDst),
            vku::w_buf(dsHeight, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bF),
            vku::w_buf(dsHeight, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bE),
        };
        vkUpdateDescriptorSets(device, 4, w, 0, nullptr);

        struct HeightPC {
            float ox, oz, size; int level;
            float pux, puz, pscale; uint32_t nFeats;
            uint32_t nEdits; int hasParent; float freq, amp;
        } pc{t.originX, t.originZ, t.size, t.level, 0, 0, 0, uint32_t(macroFeatures.size()),
             uint32_t(dynamicEdits.size()), 0, freq, amp};
        if (t.parentId >= 0) {
            const auto& pt = tiles[t.parentId];
            pc.pux = (t.originX - pt.originX) / pt.size;
            pc.puz = (t.originZ - pt.originZ) / pt.size;
            pc.pscale = t.size / pt.size; pc.hasParent = 1;
        }
        VkCommandBuffer cmd = vku::begin_cmd(cmdBuf);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pHeight.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pHeight.pl, 0, 1, &dsHeight, 0, nullptr);
        vkCmdPushConstants(cmd, pHeight.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, TILE_TEX_RES / 16, TILE_TEX_RES / 16, 1);
        vku::end_submit_wait(device, queue, fence, cmd);
    }

    void dispatch_tile_synth(QuadTile& t, VkImageView dstY0, VkImageView dstY1, RawTileSlot* rawMipsTarget) {
        VkDescriptorImageInfo iH{VK_NULL_HANDLE, t.heightView, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iY0{VK_NULL_HANDLE, dstY0, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iY1{VK_NULL_HANDLE, dstY1, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bF{bufFeats.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[] = {
            vku::w_img(dsSynth, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iH),
            vku::w_img(dsSynth, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0),
            vku::w_img(dsSynth, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1),
            vku::w_buf(dsSynth, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bF),
        };
        vkUpdateDescriptorSets(device, 4, w, 0, nullptr);

        struct SynthPC { float ox, oz, size; uint32_t nFeats; int level, p0, p1, p2; }
        pc{t.originX, t.originZ, t.size, uint32_t(macroFeatures.size()), t.level, 0, 0, 0};

        VkCommandBuffer cmd = vku::begin_cmd(cmdBuf);
        if (rawMipsTarget) {
            vku::barrier_img(cmd, rawMipsTarget->y0Img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vku::barrier_img(cmd, rawMipsTarget->y1Img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pSynth.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pSynth.pl, 0, 1, &dsSynth, 0, nullptr);
        vkCmdPushConstants(cmd, pSynth.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, TILE_TEX_RES / 16, TILE_TEX_RES / 16, 1);
        if (rawMipsTarget) {
            generate_raw_mips_cmd(cmd, rawMipsTarget->y0Img);
            generate_raw_mips_cmd(cmd, rawMipsTarget->y1Img);
        }
        vku::end_submit_wait(device, queue, fence, cmd);
    }

    uint64_t encode_tile_bc7(QuadTile& t, jtc::JtcDirectBC7GpuEncoder& enc, double rdLambda,
                             bool toksvigNormals, VkImage srcY0, VkImage srcY1) {
        auto allocTile = [&](int chosenDiv, int numMips0, int w1, int h1, int numMips1,
                             VkImage& p0, VkImageView& v0, VkImage& p1, VkImageView& v1) {
            t.chosenDiv = chosenDiv;
            for (auto* v : {&t.bc7P0View, &t.bc7P1View}) if (*v) { vkDestroyImageView(device, *v, nullptr); *v = VK_NULL_HANDLE; }
            for (auto* i : {&t.bc7P0Img,  &t.bc7P1Img})  if (*i) { vkDestroyImage(device, *i, nullptr); *i = VK_NULL_HANDLE; }
            for (auto* m : {&t.bc7P0Mem,  &t.bc7P1Mem})  if (*m) { vkFreeMemory(device, *m, nullptr); *m = VK_NULL_HANDLE; }
            auto im0 = vku::create_img(pd, device, TILE_TEX_RES, TILE_TEX_RES, VK_FORMAT_BC7_UNORM_BLOCK,
                                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(numMips0));
            auto im1 = vku::create_img(pd, device, uint32_t(w1), uint32_t(h1), VK_FORMAT_BC7_UNORM_BLOCK,
                                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, uint32_t(numMips1));
            t.bc7P0Img = p0 = im0.img; t.bc7P0Mem = im0.mem; t.bc7P0View = v0 = im0.view;
            t.bc7P1Img = p1 = im1.img; t.bc7P1Mem = im1.mem; t.bc7P1View = v1 = im1.view;
        };
        uint64_t bytes = enc.encode_from_gpu_images_adaptive(
            TILE_TEX_RES, TILE_TEX_RES, /*hasCh7=*/true, rdLambda, allocTile,
            t.matGPU.M0, t.matGPU.M1, t.matGPU.bias, &t.chosenDiv,
            toksvigNormals, t.matGPU.latMean0, t.matGPU.latMean1, srcY0, srcY1);
        t.matGPU.flags = 1u;
        return bytes;
    }

    void generate_raw_mips_cmd(VkCommandBuffer cmd, VkImage img) const {
        vku::barrier_img(cmd, img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, 0, 1);
        vku::barrier_img(cmd, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         0, VK_ACCESS_TRANSFER_WRITE_BIT, 1, RAW_TILE_MIPS - 1);
        int mw = TILE_TEX_RES, mh = TILE_TEX_RES;
        for (uint32_t m = 1; m < RAW_TILE_MIPS; ++m) {
            int nw = std::max(1, mw >> 1), nh = std::max(1, mh >> 1);
            VkImageBlit bl{};
            bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1}; bl.srcOffsets[1] = {mw, mh, 1};
            bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};     bl.dstOffsets[1] = {nw, nh, 1};
            vkCmdBlitImage(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);
            vku::barrier_img(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, m, 1);
            mw = nw; mh = nh;
        }
        vku::barrier_img(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, 0, RAW_TILE_MIPS);
    }

    double compact_single_tile(int tid, jtc::JtcDirectBC7GpuEncoder& enc, double rdLambda, bool toksvigNormals) {
        auto& t = tiles[tid];
        auto& rs = rawPool[t.rawSlot];
        auto t0 = std::chrono::steady_clock::now();

        VkCommandBuffer cmd = vku::begin_cmd(cmdBuf);
        vku::barrier_img(cmd, rs.y0Img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        vku::barrier_img(cmd, rs.y1Img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        vku::end_submit_wait(device, queue, fence, cmd);

        t.bc7Bytes = encode_tile_bc7(t, enc, rdLambda, toksvigNormals, rs.y0Img, rs.y1Img);
        t.matGPU.tex0Idx = uint32_t(t.texSlotP0);
        t.matGPU.tex1Idx = uint32_t(t.texSlotP1);
        rs.inUse = false; rs.ownerTile = -1; t.rawSlot = -1; t.isUncompressed = false;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    int add_tile(int parentId, int level, int slot, float ox, float oz, float sz) {
        QuadTile t{};
        t.id = int(tiles.size()); t.parentId = parentId; t.level = level; t.childSlot = slot;
        t.originX = ox; t.originZ = oz; t.size = sz; t.dirty = true; t.isLeaf = true;
        auto him = vku::create_img(pd, device, TILE_TEX_RES, TILE_TEX_RES, VK_FORMAT_R32G32_SFLOAT,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        t.heightImg = him.img; t.heightMem = him.mem; t.heightView = him.view;
        VkCommandBuffer cmd = vku::begin_cmd(cmdBuf);
        vku::barrier_img(cmd, t.heightImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        vku::end_submit_wait(device, queue, fence, cmd);
        tiles.push_back(t);
        return t.id;
    }

    void subdivide_tile(int idx) {
        tiles[idx].isLeaf = false;
        float ox = tiles[idx].originX, oz = tiles[idx].originZ, hs = tiles[idx].size * 0.5f;
        int lv = tiles[idx].level + 1;
        add_tile(idx, lv, 0, ox, oz, hs);      add_tile(idx, lv, 1, ox + hs, oz, hs);
        add_tile(idx, lv, 2, ox, oz + hs, hs); add_tile(idx, lv, 3, ox + hs, oz + hs, hs);
    }

    void build_cascaded_hierarchy() {
        tiles.clear();
        subdivide_tile(add_tile(-1, 0, 0, -2048.0f, -2048.0f, 4096.0f));
        auto subdivide_near_origin = [&](int targetLevel, float maxDist) {
            std::vector<int> toSplit;
            for (const auto& t : tiles)
                if (t.level == targetLevel && t.isLeaf &&
                    std::abs(t.originX + t.size * 0.5f) <= maxDist && std::abs(t.originZ + t.size * 0.5f) <= maxDist)
                    toSplit.push_back(t.id);
            for (int id : toSplit) subdivide_tile(id);
        };
        subdivide_near_origin(1, 1500.0f);
        subdivide_near_origin(2,  700.0f);
        subdivide_near_origin(3,  350.0f);
        subdivide_near_origin(4,  180.0f);
    }
};

} // namespace planet
