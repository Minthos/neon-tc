#pragma once
// =============================================================================
// universe_synth.hpp — Unified GPU Parametric Material & Botanical Atlas
//                      Synthesizer (Zero-Copy -> JTC-Direct-BC7 + Toksvig)
//
// Synthesizes ANY MaterialGenomeGPU (rocks, minerals, ores, soils, muds, sands,
// frost, bark, wood) or FoliageGenomeGPU (broadleaves, needles, fronds, flowers,
// fungal caps, succulents) directly on GPU into JtcDirectBC7GpuEncoder scratch
// images in ~0.35 ms, then compresses zero-copy into JTC-Direct-BC7.
// =============================================================================

#include "gpu_jtc_direct_enc.hpp"
#include "proc_materials.hpp"
#include "universe_genomes.hpp"

#include <chrono>
#include <cstring>
#include <vector>

namespace univ {

// -----------------------------------------------------------------------------
// GPU Compute Shader 1A: Photogrammetry-Grade Procedural Surface Synthesizer
//   Uses C2 quintic tileable Gradient Perlin noise, exact-edge 2-pass Voronoi,
//   multi-layer physical micro-element scattering (pebbles, pine needles,
//   vesicles, birch lenticels), non-periodic geological stratigraphy, and
//   conchoidal fracture math — ZERO axis-aligned square value-noise pillows!
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_MAT_PASS1 = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) writeonly uniform image2D imgA; // rgb=albedo, a=height
layout(set = 0, binding = 1, rgba16f) writeonly uniform image2D imgB; // r=rough, g=metallic, b=ch7(height/emissive), a=normStr
layout(set = 0, binding = 2) uniform MatGenomeUBO {
    vec4 colA;
    vec4 colB;
    vec4 colC;       // .w = emissiveOrSparkle
    vec4 pbr;        // [roughBase, roughVar, metallicBase, metallicVein]
    vec4 scales;     // [coarseFreq, medFreq, fineFreq, anisoY]
    vec4 structure;  // [strataFreq, strataWarp, crackDepth, vesicleOrPore]
    vec4 veins;      // [veinFreq, veinSharpness, veinCoverage, facetCleavage]
    vec4 micro;      // [grainContrast, mossOrDust, normalStrength, heightContrast]
    uint family;
    uint seed;
    uint flags;
    uint pad;
} G;

layout(push_constant) uniform PC { int W, H, p0, p1; } pc;

float ign(vec2 coord) {
    return fract(52.9829189 * fract(0.06711056 * coord.x + 0.00583715 * coord.y));
}

vec2 hash22p(ivec2 p, ivec2 per, uint s) {
    ivec2 q = ((p % per) + per) % per;
    uint x = uint(q.x) * 374761393u + uint(q.y) * 668265263u + s * 2147483647u;
    x = (x ^ (x >> 13u)) * 1274126177u;
    uint y = x * 1664525u + 1013904223u;
    return vec2(float(x & 0xFFFFu), float(y & 0xFFFFu)) / 65535.0;
}

vec4 hash42p(ivec2 p, ivec2 per, uint s) {
    vec2 a = hash22p(p, per, s);
    vec2 b = hash22p(p, per, s ^ 0x9E3779B9u);
    return vec4(a, b);
}

// True C2 Quintic Tileable 2D Gradient Perlin Noise in [0, 1] — ZERO square grid pillows!
float gradNoiseTile(vec2 uv, ivec2 per, uint s) {
    per = max(per, ivec2(2));
    vec2 g = uv * vec2(per);
    ivec2 i = ivec2(floor(g));
    vec2 f = fract(g);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    vec2 g00 = hash22p(i + ivec2(0,0), per, s);
    vec2 g10 = hash22p(i + ivec2(1,0), per, s);
    vec2 g01 = hash22p(i + ivec2(0,1), per, s);
    vec2 g11 = hash22p(i + ivec2(1,1), per, s);
    float a00 = g00.x * 6.2831853, a10 = g10.x * 6.2831853;
    float a01 = g01.x * 6.2831853, a11 = g11.x * 6.2831853;
    float d00 = dot(vec2(cos(a00), sin(a00)), f - vec2(0.0, 0.0));
    float d10 = dot(vec2(cos(a10), sin(a10)), f - vec2(1.0, 0.0));
    float d01 = dot(vec2(cos(a01), sin(a01)), f - vec2(0.0, 1.0));
    float d11 = dot(vec2(cos(a11), sin(a11)), f - vec2(1.0, 1.0));
    float v = mix(mix(d00, d10, u.x), mix(d01, d11, u.x), u.y);
    return clamp(v * 0.72 + 0.5, 0.0, 1.0);
}

float fbmTile(vec2 uv, ivec2 basePer, int oct, uint s) {
    float v = 0.0, a = 0.5, norm = 0.0;
    ivec2 per = max(basePer, ivec2(2));
    for (int o = 0; o < oct; ++o) {
        vec2 sh = vec2(float(o) * 0.173, float(o) * 0.319);
        v += a * gradNoiseTile(fract(uv + sh), per, s + uint(o) * 29u);
        norm += a;
        per *= 2;
        a *= 0.52;
    }
    return v / max(norm, 1e-5);
}

// Sharp gradient-based multifractal ridges for real angular rock cleavage & ice shear
float ridgedTile(vec2 uv, ivec2 basePer, int oct, uint s) {
    float v = 0.0, a = 0.5, norm = 0.0, w = 1.0;
    ivec2 per = max(basePer, ivec2(2));
    for (int o = 0; o < oct; ++o) {
        vec2 sh = vec2(float(o) * 0.231, float(o) * 0.147);
        float n = 1.0 - abs(gradNoiseTile(fract(uv + sh), per, s + uint(o) * 37u) * 2.0 - 1.0);
        n = n * n * w;
        w = clamp(n * 1.85, 0.22, 1.0);
        v += a * n;
        norm += a;
        per *= 2;
        a *= 0.50;
    }
    return v / max(norm, 1e-5);
}

// True 2-pass Inigo Quilez Exact-Edge Distance Voronoi (uniform physical crack width!)
// Returns vec4(f1, exactEdgeDist, cellId, tiltedFacetHeight)
vec4 voronoiExactTile(vec2 uv, ivec2 per, uint s) {
    per = max(per, ivec2(2));
    vec2 g = uv * vec2(per);
    ivec2 ip = ivec2(floor(g));
    vec2 fp = fract(g);

    ivec2 mb = ivec2(0);
    vec2 mr = vec2(0.0);
    float md = 1e9;
    float cid = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            ivec2 b = ivec2(dx, dy);
            vec2 rnd = hash22p(ip + b, per, s);
            vec2 r = vec2(b) + (0.10 + 0.80 * rnd) - fp;
            float d = dot(r, r);
            if (d < md) {
                md = d; mr = r; mb = b;
                cid = rnd.x * 0.61803 + rnd.y * 0.38197;
            }
        }
    }
    float edgeD = 1e9;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            ivec2 b = mb + ivec2(dx, dy);
            vec2 rnd = hash22p(ip + b, per, s);
            vec2 r = vec2(b) + (0.10 + 0.80 * rnd) - fp;
            vec2 diff = r - mr;
            float l2 = dot(diff, diff);
            if (l2 > 1e-5) {
                edgeD = min(edgeD, dot(0.5 * (mr + r), normalize(diff)));
            }
        }
    }
    float ang = cid * 6.2831853;
    float tilt = clamp(0.5 + 0.48 * dot(mr, vec2(cos(ang), sin(ang))), 0.0, 1.0);
    return vec4(sqrt(md), max(0.0, edgeD), cid, tilt);
}

// Tileable Physical Element Scatterer (3D rounded pebbles, pine needles, twigs, birch lenticels, crystals!)
// Returns vec4(height, mask, elemRand, localU)
vec4 scatterShapesTile(vec2 uv, ivec2 per, float prob, float radX, float radY, float rotSpan, uint s) {
    per = max(per, ivec2(2));
    vec2 g = uv * vec2(per);
    ivec2 ip = ivec2(floor(g));
    vec2 fp = fract(g);
    float bestH = 0.0, bestM = 0.0, bestId = 0.0, bestU = 0.5;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            ivec2 cell = ip + ivec2(dx, dy);
            vec4 h1 = hash42p(cell, per, s);
            vec4 h2 = hash42p(cell, per, s + 771u);
            if (h1.z > prob) continue;
            vec2 ctr = vec2(dx, dy) + 0.15 + 0.70 * h1.xy;
            vec2 d = fp - ctr;
            float ang = (h1.w - 0.5) * rotSpan;
            float ca = cos(ang), sa = sin(ang);
            vec2 lp = vec2(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
            float scl = 0.65 + 0.60 * h2.x;
            vec2 q = lp / (vec2(radX, radY) * scl);
            // Slight organic asymmetry so pebbles/flakes aren't perfect geometric ovals
            q.x *= (1.0 + 0.18 * sin(q.y * 3.1 + h2.y * 6.28));
            float r2 = dot(q, q);
            if (r2 < 1.0) {
                float dom = sqrt(max(0.0, 1.0 - r2));
                float h = dom * (0.65 + 0.35 * h2.z);
                if (h > bestH) {
                    bestH = h;
                    bestM = smoothstep(1.0, 0.72, sqrt(r2));
                    bestId = h2.w;
                    bestU = clamp(q.x * 0.5 + 0.5, 0.0, 1.0);
                }
            }
        }
    }
    return vec4(bestH, bestM, bestId, bestU);
}

ivec2 anisoPer(float f, float ay) {
    int px = max(2, int(round(f)));
    int py = max(2, int(round(f * clamp(ay, 0.12, 4.5))));
    return ivec2(px, py);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(pc.W, pc.H);
    float bn1 = ign(vec2(px) + float(G.seed) * 13.7);
    float bn2 = ign(vec2(px.yx) + float(G.seed) * 29.3 + 5.1);

    vec3 cA = G.colA.rgb;
    vec3 cB = G.colB.rgb;
    vec3 cC = G.colC.rgb;
    uint s  = G.seed;
    float roughBase = G.pbr.x;
    float roughVar  = G.pbr.y;
    float metBase   = G.pbr.z;
    float metVein   = G.pbr.w;
    float ay        = G.scales.w;

    vec3 albedo = cA;
    float height = 0.5;
    float rough = roughBase;
    float met = metBase;
    float emissive = 0.0;
    float nStr = G.micro.z;

    if (G.family == 0u) {
        // MFAM_ROCK_CRYSTAL: Bold Chiseled Quarry Granite / Alpine Gneiss (ZERO flat plaster look!)
        // Strong multi-scale angular rock facets + coarse interlocking feldspar/quartz/biotite crystals!
        vec2 w1 = vec2(fbmTile(uv, ivec2(3, 3), 4, s + 9u) - 0.5,
                       fbmTile(uv, ivec2(3, 3), 4, s + 13u) - 0.5) * 0.16;
        vec2 w2 = vec2(fbmTile(fract(uv + w1), ivec2(7, 7), 3, s + 15u) - 0.5,
                       fbmTile(fract(uv + w1), ivec2(7, 7), 3, s + 17u) - 0.5) * 0.05;
        vec2 wuv = fract(uv + w1 + w2);

        // Dramatic chiseled angular rock planes (sharp fractured cliffs, NOT smooth stucco!)
        float rdgA = ridgedTile(wuv, ivec2(4, 3), 5, s + 7u);
        float rdgB = ridgedTile(fract(uv - w1 * 0.7), ivec2(8, 10), 4, s + 8u);
        vec4 vChip = voronoiExactTile(wuv, ivec2(6, 6), s + 2u);
        float mac  = fbmTile(uv, ivec2(4, 4), 4, s + 10u);
        float grit = fbmTile(uv, ivec2(48, 48), 3, s + 11u);

        // Chiseled fracture steps + ragged deep rock seams (only along steep ridge valleys!)
        float chiseled = clamp(0.46 * rdgA + 0.30 * rdgB + 0.24 * vChip.w, 0.0, 1.0);
        float seam = smoothstep(0.74, 0.96, 1.0 - rdgA) * smoothstep(0.35, 0.72, mac);

        // Clearly readable coarse 3-mineral granite/gneiss crystalline matrix:
        //   pink/warm feldspar + bright translucent quartz + dark reflective biotite mica flecks!
        vec4 vCrys1 = voronoiExactTile(uv, ivec2(28, 28), s + 3u);
        vec4 vCrys2 = voronoiExactTile(uv, ivec2(54, 54), s + 4u);
        float isFeldspar = smoothstep(0.42, 0.76, vCrys1.z);
        float isQuartz   = step(0.76, vCrys1.z);
        float isBiotite  = step(0.74, vCrys2.z) * smoothstep(0.48, 0.14, vCrys2.x);
        float ironStain  = smoothstep(0.58, 0.88, fbmTile(fract(uv + w1 * 0.5), ivec2(5, 5), 3, s + 19u));

        vec3 baseRock = mix(cB * 0.82, cA * 1.08, clamp(mac * 0.45 + isFeldspar * 0.40 + rdgA * 0.15, 0.0, 1.0));
        vec3 col = mix(baseRock, mix(cA, vec3(0.84, 0.82, 0.78), 0.52), isQuartz * 0.62);
        col = mix(col, cC * 0.42, isBiotite * 0.85);
        col = mix(col, col * vec3(1.14, 0.95, 0.82), ironStain * 0.38);
        col *= (0.76 + 0.42 * chiseled) * (0.88 + 0.24 * grit);
        col = mix(col, cC * 0.26, seam * 0.75);
        albedo = col + (bn1 - 0.5) * 0.018;

        height = clamp(0.14 + 0.42 * rdgA + 0.24 * rdgB + 0.14 * vChip.w + 0.06 * grit
                       + 0.04 * (1.0 - isBiotite) - 0.36 * seam, 0.0, 1.0);
        rough = clamp(roughBase - roughVar * isQuartz * 0.60 - 0.30 * isBiotite + 0.22 * seam
                      + 0.08 * (1.0 - grit) + (bn2 - 0.5) * 0.04, 0.14, 0.96);
        met = mix(metBase, metVein, isBiotite * 0.78);
        nStr *= 1.85;
    } else if (G.family == 1u) {
        // MFAM_ROCK_FRACTURE: Rugged Volcanic Basalt / Fractured Dark Cliff Rock + Lava Vesicles!
        // Dominated by angular ridged volcanic cleavage & spalled rock steps (NO cobblestone net!)
        vec2 w1 = vec2(fbmTile(uv, ivec2(3, 3), 4, s + 24u) - 0.5,
                       fbmTile(uv, ivec2(3, 3), 4, s + 25u) - 0.5) * 0.14;
        vec2 wuv = fract(uv + w1);
        float rdg1 = ridgedTile(wuv, ivec2(4, 5), 5, s + 26u);
        float rdg2 = ridgedTile(fract(uv - w1 * 0.65), ivec2(9, 8), 4, s + 21u);
        vec4 vFault = voronoiExactTile(wuv, ivec2(4, 4), s + 22u);
        float mac = fbmTile(uv, ivec2(4, 4), 4, s + 27u);
        float fine = fbmTile(uv, ivec2(52, 52), 3, s + 28u);

        // Authentic volcanic gas vesicles (crisp dark bubble pits of varying diameters!)
        vec4 ves1 = scatterShapesTile(uv, ivec2(18, 18), 0.42 * max(0.35, G.structure.w), 0.20, 0.17, 6.28, s + 23u);
        vec4 ves2 = scatterShapesTile(uv, ivec2(38, 38), 0.48 * max(0.35, G.structure.w), 0.18, 0.16, 6.28, s + 29u);
        float vesPit = clamp(max(ves1.x, ves2.x * 0.80), 0.0, 1.0) * max(0.45, G.structure.w);

        // Stepped angular basalt fractures (ONLY sparse fault cracks where mac > 0.56!)
        float faultMask = smoothstep(0.52, 0.82, mac);
        float crack = (1.0 - smoothstep(0.004, 0.030, vFault.y)) * G.structure.z * faultMask;
        float shear = smoothstep(0.78, 0.97, 1.0 - rdg1) * 0.80;
        float crev  = clamp(max(crack, shear), 0.0, 1.0);
        float stepFace = floor(clamp(0.6 * rdg1 + 0.4 * vFault.z, 0.0, 0.99) * 5.0) / 5.0;

        vec3 rock = mix(cA * 0.82, cB * 1.05, clamp(stepFace * 0.45 + rdg1 * 0.35 + fine * 0.20, 0.0, 1.0));
        rock *= (0.76 + 0.42 * (0.60 * rdg1 + 0.40 * rdg2));
        // Subtle warm volcanic ash/dust settled inside fractures
        rock = mix(rock, mix(cC * 0.55, vec3(0.24, 0.22, 0.20), 0.42), crev * 0.72);
        rock *= (1.0 - 0.62 * vesPit);
        albedo = rock + (bn1 - 0.5) * 0.016;

        height = clamp(0.16 + 0.40 * rdg1 + 0.24 * rdg2 + 0.12 * stepFace + 0.08 * fine
                       - 0.40 * crack - 0.24 * shear - 0.36 * vesPit, 0.0, 1.0);
        rough = clamp(roughBase + 0.20 * crev + 0.18 * vesPit - 0.10 * rdg1 + (bn2 - 0.5) * 0.04, 0.24, 0.97);
        met = metBase;
        nStr *= 1.85;
    } else if (G.family == 2u) {
        // MFAM_ROCK_STRATIFIED: Real Non-Periodic Sedimentary Sandstone / Limestone / Banded Slate!
        // Uses a multi-scale warped 1D geological stratigraphy profile (NOT periodic sine zebra stripes!)
        float wMacro = fbmTile(uv, ivec2(3, 3), 4, s + 31u);
        float wMed   = fbmTile(uv, ivec2(9, 9), 4, s + 32u);
        float wX     = fbmTile(uv, ivec2(6, 4), 3, s + 39u);
        float warpY  = G.structure.y * 0.48 * (wMacro - 0.5) + G.structure.y * 0.18 * (wMed - 0.5);
        float yS     = fract(uv.y + warpY);

        // Non-periodic multi-thickness sedimentary bedding strata (thick sandstone cap beds + thin recessed shale!)
        int nBeds = max(8, int(round(G.structure.x * 2.2)));
        float strataMacro = fbmTile(vec2(0.17, yS), ivec2(2, nBeds), 4, s + 35u);
        float strataFine  = fbmTile(vec2(0.63, yS), ivec2(2, nBeds * 3), 3, s + 36u);
        // Cross-bedding diagonal aeolian laminations inside thick sandstone beds
        float crossBed = gradNoiseTile(vec2(uv.x * 0.35 + yS * 1.4, yS), ivec2(4, nBeds * 2), s + 38u);
        // Crisp recessed horizontal bedding partings (sharp dark shale seams where strataMacro crosses thresholds)
        float bedQuant = floor(strataMacro * 5.0) / 5.0;
        float bedFrac  = fract(strataMacro * 5.0);
        float parting  = exp(-pow(min(bedFrac, 1.0 - bedFrac) / 0.065, 2.0));
        float ledgeH   = smoothstep(0.05, 0.22, bedFrac) * (0.45 + 0.55 * bedQuant);

        // Jagged vertical & stepped tectonic joint fractures breaking the beds into real rock blocks!
        vec2 jUV = fract(uv + vec2((wX - 0.5) * 0.055, warpY * 0.55));
        vec4 vJoint = voronoiExactTile(jUV, ivec2(max(3, int(round(G.scales.x * 0.48))), max(4, nBeds / 3)), s + 34u);
        float joint = (1.0 - smoothstep(0.004, 0.032, vJoint.y)) * max(0.45, G.structure.z) * smoothstep(0.28, 0.72, wMacro);
        float spall = ridgedTile(jUV, ivec2(7, 14), 4, s + 37u);
        float sandGrit = fbmTile(uv, ivec2(52, 52), 3, s + 40u);

        // Rich sedimentary mineral color variation (iron-oxide bands, warm ochre beds, dark shale seams)
        vec3 bedCol = mix(cB, cA, clamp(0.15 + 0.62 * bedQuant + 0.23 * strataFine, 0.0, 1.0));
        bedCol = mix(bedCol, cC, smoothstep(0.58, 0.88, strataFine * 0.55 + crossBed * 0.45) * 0.55);
        bedCol *= (0.82 + 0.28 * vJoint.w) * (0.88 + 0.22 * sandGrit);
        bedCol *= (1.0 - 0.52 * parting - 0.45 * joint);
        albedo = bedCol + (bn1 - 0.5) * 0.022;

        height = clamp(0.18 + 0.34 * ledgeH + 0.14 * strataFine + 0.16 * spall + 0.12 * vJoint.w
                       + 0.06 * sandGrit - 0.38 * parting - 0.36 * joint, 0.0, 1.0);
        rough = clamp(roughBase + 0.18 * parting + 0.20 * joint - 0.08 * ledgeH + (bn2 - 0.5) * 0.04, 0.38, 0.98);
        met = mix(metBase, metVein, smoothstep(0.84, 0.96, strataFine) * 0.35);
        nStr *= 1.15;
    } else if (G.family == 3u) {
        // MFAM_MINERAL_ORE: Dark Fractured Host Stone Cut by Sharp Crystalline / Metallic Ore Veins!
        vec2 w1 = vec2(fbmTile(uv, ivec2(4, 4), 4, s + 43u) - 0.5,
                       fbmTile(uv, ivec2(4, 4), 4, s + 44u) - 0.5) * 0.14;
        vec2 wuv = fract(uv + w1);
        vec4 vHost = voronoiExactTile(wuv, ivec2(5, 5), s + 41u);
        float hostRdg = ridgedTile(wuv, ivec2(6, 6), 4, s + 47u);
        float fineR   = fbmTile(uv, ivec2(40, 40), 3, s + 48u);

        // Crisp branching hydrothermal quartz/ore fissures + embedded faceted crystal clusters!
        int vf = max(3, int(round(G.veins.x)));
        float vPath1 = ridgedTile(wuv, ivec2(vf, vf), 4, s + 45u);
        float vPath2 = ridgedTile(fract(uv - w1 * 0.65), ivec2(vf * 2, vf * 2), 3, s + 46u);
        float vEdge  = 1.0 - smoothstep(0.005, 0.045, vHost.y);
        float thr    = 0.78 - clamp(G.veins.z, 0.15, 0.65) * 0.22;
        float oreVein = max(smoothstep(thr, 0.94, vPath1), max(smoothstep(thr + 0.06, 0.96, vPath2) * 0.80, vEdge * smoothstep(0.55, 0.85, vHost.z)));
        float selvage = smoothstep(thr - 0.14, thr + 0.02, vPath1) * (1.0 - oreVein);

        vec4 vCry = voronoiExactTile(uv, ivec2(24, 24), s + 42u);
        float ore = clamp(oreVein, 0.0, 1.0);

        vec3 hostCol = mix(cA, cB, clamp(vHost.z * 0.45 + hostRdg * 0.40 + fineR * 0.15, 0.0, 1.0)) * (0.76 + 0.36 * vHost.w);
        hostCol = mix(hostCol, hostCol * 0.48, selvage * 0.75);
        vec3 oreCol  = cC * (0.65 + 0.72 * vCry.w);
        albedo = mix(hostCol, oreCol, ore) + (bn1 - 0.5) * 0.020;

        height = clamp(mix(0.20 + 0.34 * hostRdg + 0.16 * vHost.w + 0.06 * fineR,
                           0.62 + 0.38 * vCry.w, ore), 0.0, 1.0);
        rough  = clamp(mix(roughBase, 0.10 + 0.18 * (1.0 - vCry.w), ore) + (bn2 - 0.5) * 0.04, 0.08, 0.96);
        met    = mix(metBase, metVein, ore);
        if ((G.flags & 1u) != 0u) emissive = ore * G.colC.w;
        nStr *= 1.15;
    } else if (G.family == 4u) {
        // MFAM_SOIL_ORGANIC: Quixel-Style Forest Floor — Dark Rich Humus + 3D River Pebbles
        //                    + Fallen Pine Needles/Twigs + Fallen Dead Leaves + Plush Cushion Moss!
        float macro = fbmTile(uv, ivec2(3, 3), 4, s + 51u);
        float midN  = fbmTile(uv, ivec2(12, 12), 4, s + 54u);
        float fineN = fbmTile(uv, ivec2(44, 44), 3, s + 55u);
        float dirtGran = fbmTile(uv, ivec2(88, 88), 2, s + 58u);

        // Layer 1: Scattered 3D rounded river pebbles & weathered stones
        vec4 peb1 = scatterShapesTile(uv, ivec2(9, 9),  0.54, 0.26, 0.19, 6.28, s + 52u);
        vec4 peb2 = scatterShapesTile(uv, ivec2(20, 20), 0.58, 0.23, 0.17, 6.28, s + 53u);
        float pebH = max(peb1.x * 0.95, peb2.x * 0.58);
        float pebM = max(peb1.y, peb2.y * 0.88);
        float pebId = (peb1.x >= peb2.x * 0.6) ? peb1.z : peb2.z;

        // Layer 2: Scattered fallen dead forest leaves (warm chestnut, sienna, russet ochre!)
        vec4 leaf1 = scatterShapesTile(uv, ivec2(11, 11), 0.52, 0.27, 0.13, 6.28, s + 60u);
        // Layer 3: Scattered criss-crossing fallen pine needles & fine woody twigs!
        vec4 ndl1 = scatterShapesTile(uv, ivec2(18, 18), 0.70, 0.44, 0.052, 6.28, s + 56u);
        vec4 ndl2 = scatterShapesTile(uv, ivec2(28, 28), 0.62, 0.38, 0.044, 6.28, s + 57u);
        float ndlM = max(ndl1.y, ndl2.y * 0.85);
        float ndlH = max(ndl1.x, ndl2.x * 0.8);

        // Layer 4: Plush velvety cushion moss patches (balanced ~50% so soil/stones/leaves stay clearly visible!)
        float mossNoise = macro * 0.56 + midN * 0.28 + fineN * 0.16;
        float mossCov   = smoothstep(0.68 - G.veins.z * 0.32, 0.80 - G.veins.z * 0.26, mossNoise);
        vec4 mossTuft   = voronoiExactTile(uv, ivec2(52, 52), s + 59u);
        float tuftTip   = clamp(0.45 * (1.0 - mossTuft.x) + 0.35 * fineN + 0.20 * dirtGran, 0.0, 1.0);

        // Compose rich layered forest floor: humus -> pebbles -> twigs -> fallen leaves -> cushion moss!
        vec3 humus = mix(cA * 0.58, cB * 0.90, clamp(midN * 0.45 + fineN * 0.35 + dirtGran * 0.20, 0.0, 1.0));
        vec3 pebCol = mix(vec3(0.28, 0.26, 0.23), vec3(0.56, 0.52, 0.45), pebId) * (0.72 + 0.45 * pebH);
        vec3 floorCol = mix(humus, pebCol, pebM * (1.0 - mossCov * 0.88));
        vec3 twigCol  = mix(vec3(0.22, 0.14, 0.08), vec3(0.38, 0.25, 0.12), ndl1.z);
        floorCol = mix(floorCol, twigCol, ndlM * 0.78 * (1.0 - mossCov * 0.52));
        vec3 deadLeaf = mix(vec3(0.32, 0.16, 0.06), vec3(0.54, 0.32, 0.11), leaf1.z) * (0.80 + 0.35 * leaf1.w);
        floorCol = mix(floorCol, deadLeaf, leaf1.y * 0.82 * (1.0 - mossCov * 0.58));
        vec3 mossCol = mix(cC * 0.38, cC * 1.24, smoothstep(0.16, 0.86, tuftTip));
        mossCol *= mix(vec3(0.88, 0.94, 0.86), vec3(1.16, 1.10, 0.80), smoothstep(0.62, 0.94, tuftTip));

        albedo = mix(floorCol, mossCol, mossCov) + (bn1 - 0.5) * 0.018;
        float soilH = 0.14 + 0.12 * midN + 0.10 * fineN + 0.38 * pebH * (1.0 - mossCov * 0.7)
                    + 0.12 * ndlH + 0.10 * leaf1.x * (1.0 - mossCov * 0.6);
        float mossH = 0.38 + 0.24 * macro + 0.22 * tuftTip + 0.12 * (1.0 - mossTuft.x);
        height = clamp(mix(soilH, mossH, mossCov), 0.0, 1.0);
        rough  = clamp(roughBase - 0.22 * pebM * (1.0 - mossCov) - 0.14 * leaf1.y + 0.04 * mossCov + (bn2 - 0.5) * 0.04, 0.48, 0.98);
        if ((G.flags & 1u) != 0u) emissive = mossCov * smoothstep(0.52, 0.88, tuftTip) * G.colC.w;
        nStr *= 1.35;
    } else if (G.family == 5u) {
        // MFAM_SOIL_CRACKED: Real Mojave Dry Lakebed / Alkali Salt Flat (Multi-Scale Warped Slabs + Blown Silt!)
        vec2 w1 = vec2(fbmTile(uv, ivec2(3, 3), 4, s + 61u) - 0.5,
                       fbmTile(uv, ivec2(3, 3), 4, s + 64u) - 0.5) * 0.14;
        vec2 wuv = fract(uv + w1);
        // Wildly varied slab sizes: huge primary polygons (3..5) subdivided irregularly by fine dry hairline cracks!
        vec4 vPri = voronoiExactTile(wuv, ivec2(4, 4), s + 62u);
        vec4 vSec = voronoiExactTile(fract(uv + w1 * 0.6), ivec2(9, 9), s + 66u);
        float siltMask = smoothstep(0.55, 0.86, fbmTile(uv, ivec2(4, 4), 4, s + 67u));
        float fineN = fbmTile(uv, ivec2(24, 24), 4, s + 63u);
        float grit  = fbmTile(uv, ivec2(64, 64), 3, s + 65u);

        float crk1 = (1.0 - smoothstep(0.003, 0.028, vPri.y)) * G.structure.z * (1.0 - siltMask * 0.55);
        float crk2 = (1.0 - smoothstep(0.002, 0.018, vSec.y)) * G.structure.z * 0.62 * step(0.42, vPri.z) * (1.0 - siltMask * 0.75);
        float crack = clamp(max(crk1, crk2), 0.0, 1.0);
        // Realistic concave dry-curled mud edges catching grazing sunlight!
        float curl = smoothstep(0.02, 0.12, vPri.y) * (1.0 - smoothstep(0.12, 0.42, vPri.y)) * (1.0 - siltMask * 0.5);

        vec3 plateCol = mix(cA, cB, clamp(vPri.z * 0.30 + fineN * 0.48 + grit * 0.22, 0.0, 1.0));
        plateCol = mix(plateCol, plateCol * 1.18 + vec3(0.04), curl * 0.55);
        // Wind-blown dusty silt partially filling shallow cracks & depressions
        vec3 siltCol = mix(cA * 0.92, cB * 1.05, grit);
        plateCol = mix(plateCol, siltCol, siltMask * 0.52);
        albedo = mix(plateCol, cC * 0.34, clamp(crack * 0.88, 0.0, 1.0)) + (bn1 - 0.5) * 0.018;
        height = clamp(0.52 + 0.24 * curl + 0.10 * fineN + 0.06 * grit - 0.64 * crk1 - 0.28 * crk2, 0.0, 1.0);
        rough  = clamp(roughBase + 0.16 * crack - 0.10 * curl + (bn2 - 0.5) * 0.04, 0.48, 0.98);
        nStr *= 1.25;
    } else if (G.family == 6u) {
        // MFAM_SOIL_RIPPLED: Silky Photorealistic Sahara Wind-Rippled Sand / Volcanic Tephra!
        // Real sand has nearly uniform warm albedo + delicate shallow asymmetric normal ripples + tiny quartz glints!
        float warp1 = fbmTile(uv, ivec2(3, 5), 4, s + 71u);
        float warp2 = fbmTile(uv, ivec2(6, 12), 3, s + 74u);
        float rFreq = max(10.0, round(G.structure.x * 1.85));
        float phA = (uv.y + uv.x * 0.14 + G.structure.y * 0.42 * (warp1 - 0.5)) * 6.2831853 * rFreq;
        float phB = (uv.y - uv.x * 0.08 + G.structure.y * 0.36 * (warp2 - 0.5)) * 6.2831853 * (rFreq + 3.0);
        float ripA = 0.5 + 0.5 * sin(phA + 0.44 * sin(phA));
        float ripB = 0.5 + 0.5 * sin(phB + 0.38 * sin(phB));
        float crest = mix(ripA, ripB, smoothstep(0.28, 0.74, warp1) * 0.48);

        // Fine physical silica sand grain texture + wind-sorted coarser crest grains
        float sandGrain1 = gradNoiseTile(uv, ivec2(96, 96), s + 73u);
        float sandGrain2 = gradNoiseTile(uv, ivec2(180, 180), s + 76u);
        float glint = step(0.952, gradNoiseTile(uv, ivec2(148, 148), s + 75u));

        // Rare subtle flat wind-embedded grit pebbles ONLY on gravelly/volcanic tephra (not clean Sahara dunes!)
        float pebProb = clamp((G.structure.w - 0.20) * 0.55, 0.0, 0.35);
        vec4 peb = scatterShapesTile(uv, ivec2(22, 22), pebProb, 0.20, 0.15, 6.28, s + 72u);
        float pebM = peb.y * (1.0 - crest * 0.60);

        // Subtle, natural low-contrast sand albedo (lighting & shadows come from normal + AO, NOT zebra stripes!)
        vec3 sandCol = mix(cB * 0.96, cA * 1.03, clamp(0.32 + 0.48 * crest + 0.12 * sandGrain1 + 0.08 * sandGrain2, 0.0, 1.0));
        vec3 pebCol  = mix(cC * 0.62, cC * 1.08, peb.z);
        albedo = mix(sandCol, pebCol, pebM) + vec3(0.08) * glint * (1.0 - pebM) + (bn1 - 0.5) * 0.014;
        height = clamp(0.36 + 0.36 * crest + 0.12 * sandGrain1 + 0.06 * sandGrain2 + 0.22 * peb.x * pebM, 0.0, 1.0);
        rough  = clamp(roughBase - 0.06 * crest - 0.18 * pebM - 0.38 * glint + (bn2 - 0.5) * 0.04, 0.28, 0.96);
        nStr *= 0.72;
    } else if (G.family == 7u) {
        // MFAM_ICE_FROST: Glossy Conchoidal Glacier Ice Scallops + Sapphire Shear Fractures + Powder Snow!
        vec2 w1 = vec2(fbmTile(uv, ivec2(3, 3), 4, s + 83u) - 0.5,
                       fbmTile(uv, ivec2(3, 3), 4, s + 84u) - 0.5) * 0.14;
        vec2 wuv = fract(uv + w1);
        // Smooth concave conchoidal fracture scallops (Vorley f1 inverted: glass-like bowls meeting at sharp ridges!)
        vec4 vScallop = voronoiExactTile(wuv, ivec2(5, 7), s + 81u);
        float bowl    = clamp(vScallop.x * 1.15, 0.0, 1.0); // concave bowl rising to sharp bright ridge!
        float sastrugi = ridgedTile(wuv, ivec2(3, 8), 4, s + 87u);
        float shear    = ridgedTile(fract(uv - w1 * 0.75), ivec2(6, 6), 4, s + 82u);
        float drift    = fbmTile(uv, ivec2(6, 10), 4, s + 85u);
        float micro    = fbmTile(uv, ivec2(48, 48), 3, s + 88u);
        float sparkle  = step(0.945, gradNoiseTile(uv, ivec2(128, 128), s + 86u));

        float crevasse = smoothstep(0.80, 0.97, shear) * G.structure.z;
        // Soft wind-blown powder snow caught in concave hollows & drifts
        float snowCrust = smoothstep(0.38, 0.80, drift * 0.60 + (1.0 - bowl) * 0.40);
        vec3 deepIce = mix(cB * 0.74, cA * 1.05, clamp(0.28 + 0.45 * bowl + 0.27 * drift, 0.0, 1.0));
        vec3 iceCol  = mix(deepIce, cC, snowCrust * (0.50 + 0.38 * G.micro.y));
        iceCol = mix(iceCol, cB * 0.44, crevasse * 0.78);
        albedo = iceCol * (0.94 + 0.12 * micro) + vec3(0.14) * sparkle + (bn1 - 0.5) * 0.016;

        height = clamp(0.24 + 0.30 * bowl + 0.26 * sastrugi + 0.14 * drift + 0.06 * micro - 0.40 * crevasse, 0.0, 1.0);
        rough  = clamp(mix(roughBase * 0.62, 0.66, snowCrust) + 0.12 * crevasse - 0.36 * sparkle + (bn2 - 0.5) * 0.04, 0.06, 0.90);
        nStr *= 0.95;
    } else if (G.family == 8u) {
        // MFAM_TREE_BARK: Papery Birch (horizontal lenticels + peeling strips!) OR Deep Anastomosing Oak/Redwood Bark!
        if (ay > 2.2) {
            // Authentic Papery Birch Bark: smooth creamy-white horizontal sheets + dark lenticel dashes + amber peel!
            float band = fbmTile(uv, ivec2(2, 18), 4, s + 91u);
            float micro = fbmTile(uv, ivec2(10, 48), 3, s + 92u);
            vec4 lent1 = scatterShapesTile(uv, ivec2(9, 26), 0.76, 0.38, 0.065, 0.16, s + 93u);
            vec4 lent2 = scatterShapesTile(uv, ivec2(14, 40), 0.68, 0.32, 0.055, 0.14, s + 94u);
            float lent = max(lent1.y, lent2.y * 0.85);
            // Horizontal peeling papery strips revealing warm amber-cinnamon inner bark!
            float peelStrip = smoothstep(0.68, 0.82, fbmTile(uv, ivec2(3, 9), 3, s + 95u));
            float peelEdge  = smoothstep(0.64, 0.70, fbmTile(uv, ivec2(3, 9), 3, s + 95u)) * (1.0 - peelStrip);

            vec3 whiteBark = mix(cA * 0.86, cA * 1.06, band * 0.65 + micro * 0.35);
            vec3 innerBark = vec3(0.42, 0.24, 0.13) * (0.85 + 0.30 * micro);
            vec3 bark = mix(whiteBark, innerBark, peelStrip * 0.85);
            bark = mix(bark, cB * 0.72, clamp(lent * 0.92 + peelEdge * 0.65, 0.0, 0.95));
            albedo = bark + (bn1 - 0.5) * 0.018;
            height = clamp(0.66 + 0.16 * band + 0.08 * micro - 0.28 * peelStrip - 0.24 * lent + 0.14 * peelEdge, 0.0, 1.0);
            rough  = clamp(0.58 + 0.24 * peelStrip + 0.20 * lent + (bn2 - 0.5) * 0.05, 0.42, 0.96);
            nStr *= 0.95;
        } else {
            // Deeply Fissured Anastomosing Oak / Sequoia / Banyan Bark (exact-edge diamond vertical furrows!)
            float warpX = (fbmTile(uv, ivec2(4, 3), 4, s + 91u) - 0.5) * max(0.08, G.structure.y);
            vec2 buv = fract(uv + vec2(warpX, 0.0));
            vec4 vFurrow = voronoiExactTile(buv, ivec2(max(7, int(round(G.scales.x * 0.85))), 3), s + 92u);
            float fiber1 = ridgedTile(buv, ivec2(26, 5), 3, s + 93u);
            float fiber2 = fbmTile(buv, ivec2(48, 12), 3, s + 96u);
            float crossCrk = smoothstep(0.76, 0.92, ridgedTile(buv, ivec2(8, 22), 2, s + 95u)) * 0.45;

            float fiss = (1.0 - smoothstep(0.010, 0.11, vFurrow.y)) * G.structure.z;
            float plate = smoothstep(0.04, 0.20, vFurrow.y);
            float hPl = clamp(0.10 + 0.46 * plate * (0.55 + 0.45 * vFurrow.w) + 0.26 * fiber1 + 0.12 * fiber2
                              - 0.42 * fiss - 0.16 * crossCrk * plate, 0.0, 1.0);
            float moss = smoothstep(0.58 - G.micro.y * 0.34, 0.80 - G.micro.y * 0.24, fbmTile(uv, ivec2(6, 6), 3, s + 94u))
                       * smoothstep(0.54, 0.18, hPl);

            vec3 plateCol = mix(cA * 0.72, cA * 1.24, fiber1 * 0.52 + vFurrow.w * 0.28 + fiber2 * 0.20);
            vec3 bark = mix(plateCol, cB * 0.58, clamp(fiss * 0.92 + crossCrk * 0.45, 0.0, 0.96));
            albedo = mix(bark, cC, moss * 0.85) + (bn1 - 0.5) * 0.020;
            height = hPl;
            rough  = clamp(roughBase + 0.16 * fiss - 0.06 * fiber1 + (bn2 - 0.5) * 0.04, 0.58, 0.98);
            if ((G.flags & 1u) != 0u) emissive = moss * G.colC.w;
            nStr *= 1.15;
        }
    } else {
        // MFAM_WOOD_FIBER: Realistic Cathedral Growth-Ring Timber + Longitudinal Tracheids + Vessel Pores!
        float ringWarp = (fbmTile(uv, ivec2(3, 3), 4, s + 105u) - 0.5) * 0.35;
        float ringPhase = (uv.x * 7.0 + sin(uv.y * 6.2831853) * 0.35 + ringWarp * 6.0) * 6.2831853;
        float growthRing = 0.5 + 0.5 * sin(ringPhase + 0.35 * sin(ringPhase));
        float earlyLate  = smoothstep(0.22, 0.78, growthRing);
        float f1 = fbmTile(uv, ivec2(52, 6), 4, s + 101u);
        float f2 = fbmTile(uv, ivec2(110, 14), 2, s + 102u);
        vec4 vPr = scatterShapesTile(uv, ivec2(42, 12), 0.45 * max(0.3, G.structure.w), 0.09, 0.34, 0.10, s + 103u);
        float ray = fbmTile(uv, ivec2(8, 42), 2, s + 104u);
        float pore = vPr.y * G.structure.w;
        float rf   = smoothstep(0.66, 0.86, ray);

        vec3 wd = mix(cB, cA, clamp(0.25 + 0.42 * earlyLate + 0.22 * f1 + 0.11 * f2, 0.0, 1.0));
        wd = mix(wd, cC * 0.65, 0.68 * pore);
        wd = mix(wd, cA * 1.16, 0.18 * rf);
        albedo = wd + (bn1 - 0.5) * 0.016;
        height = clamp(0.50 + 0.18 * (earlyLate - 0.5) + 0.20 * (f1 - 0.5) + 0.12 * (f2 - 0.5) - 0.36 * pore + 0.06 * rf, 0.0, 1.0);
        rough  = clamp(roughBase + 0.24 * pore - 0.10 * earlyLate - 0.08 * rf + (bn2 - 0.5) * 0.04, 0.26, 0.94);
        nStr *= 0.85;
    }

    float ch7 = ((G.flags & 1u) != 0u) ? clamp(emissive, 0.0, 1.0) : clamp(height, 0.0, 1.0);
    imageStore(imgA, px, vec4(clamp(albedo, 0.0, 1.0), clamp(height, 0.0, 1.0)));
    imageStore(imgB, px, vec4(clamp(rough, 0.05, 0.99), clamp(met, 0.0, 1.0), ch7, nStr));
}
)GLSL";

// -----------------------------------------------------------------------------
// GPU Compute Shader 1C: Photogrammetry Heightfield Post-Process (Pass 2)
//   Replaces crunchy 1-px Sobel with:
//     1. Multi-Scale Scharr Normal Filter (±1, ±2, ±5 px blended physically)
//     2. 8-Direction x 4-Step Heightfield Horizon AO (HBAO baked into Albedo & Roughness!)
//     3. Heightfield Curvature Edge-Wear & Crevice Dust (zero runtime GPU cost!)
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_MAT_PASS2 = R"GLSL(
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
        return ivec2(((p.x % pc.W) + pc.W) % pc.W, ((p.y % pc.H) + pc.H) % pc.H);
    }
    return clamp(p, ivec2(0), ivec2(pc.W - 1, pc.H - 1));
}

float loadH(ivec2 p) { return imageLoad(imgA, addr(p)).a; }

vec2 scharrGrad(ivec2 px, int r) {
    float hL  = loadH(px + ivec2(-r,  0));
    float hR  = loadH(px + ivec2( r,  0));
    float hD  = loadH(px + ivec2( 0, -r));
    float hU  = loadH(px + ivec2( 0,  r));
    float hLD = loadH(px + ivec2(-r, -r));
    float hRD = loadH(px + ivec2( r, -r));
    float hLU = loadH(px + ivec2(-r,  r));
    float hRU = loadH(px + ivec2( r,  r));
    float dX = (3.0 * hRD + 10.0 * hR + 3.0 * hRU) - (3.0 * hLD + 10.0 * hL + 3.0 * hLU);
    float dY = (3.0 * hLU + 10.0 * hU + 3.0 * hRU) - (3.0 * hLD + 10.0 * hD + 3.0 * hRD);
    return vec2(dX, dY) / (32.0 * float(r));
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;

    vec4 a = imageLoad(imgA, px);
    vec4 b = imageLoad(imgB, px);
    float hC = a.a;

    // 1. Multi-Scale Physical Scharr Normal (sweeping macro planes + crisp micro relief, ZERO 1-px emboss!)
    vec2 g1 = scharrGrad(px, 1);
    vec2 g2 = scharrGrad(px, 2);
    vec2 g5 = scharrGrad(px, 5);
    vec2 grad = g1 * 0.44 + g2 * 0.36 + g5 * 0.20;
    float str = b.w * 4.8;
    vec3 n = normalize(vec3(-grad.x * str, -grad.y * str, 1.0));

    vec3 alb = a.rgb;
    float rough = b.x;

    // 2. For tiled surface materials (wrapMode != 0): bake true 8-dir Heightfield Horizon AO + Curvature!
    if (pc.wrapMode != 0) {
        const vec2 kDirs[8] = vec2[8](
            vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
            vec2( 0.7071,  0.7071), vec2(-0.7071,  0.7071), vec2( 0.7071, -0.7071), vec2(-0.7071, -0.7071)
        );
        float occ = 0.0;
        float scaleR = max(1.0, float(pc.W) / 256.0);
        for (int d = 0; d < 8; ++d) {
            float maxSlope = 0.0;
            for (int st = 1; st <= 4; ++st) {
                float dist = float(st * st) * 1.15 * scaleR;
                ivec2 sp = px + ivec2(round(kDirs[d] * dist));
                float dh = loadH(sp) - hC;
                float slope = dh / (dist * 0.055);
                maxSlope = max(maxSlope, slope);
            }
            occ += clamp(maxSlope / sqrt(1.0 + maxSlope * maxSlope), 0.0, 1.0);
        }
        float ao = clamp(1.0 - (occ / 8.0) * 0.85, 0.34, 1.0);

        // Multi-radius curvature: crisp bright weathered edges on convex rock/bark/clay + dusty cavities!
        float avg2 = 0.25 * (loadH(px + ivec2(2,0)) + loadH(px + ivec2(-2,0)) + loadH(px + ivec2(0,2)) + loadH(px + ivec2(0,-2)));
        float avg5 = 0.25 * (loadH(px + ivec2(5,0)) + loadH(px + ivec2(-5,0)) + loadH(px + ivec2(0,5)) + loadH(px + ivec2(0,-5)));
        float curv = clamp((hC - avg2) * 1.8 + (hC - avg5) * 0.9, -0.35, 0.35);
        float edgeWear = max(0.0, curv);
        float cavity   = max(0.0, -curv);

        alb   = alb * mix(0.44, 1.0, ao) * (1.0 + edgeWear * 0.42 - cavity * 0.22);
        rough = clamp(rough + (1.0 - ao) * 0.16 + cavity * 0.12 - edgeWear * 0.10, 0.05, 0.99);
    }

    vec4 y0 = vec4(clamp(alb, 0.0, 1.0), clamp(n.x * 0.5 + 0.5, 0.0, 1.0));
    vec4 y1 = vec4(clamp(n.y * 0.5 + 0.5, 0.0, 1.0), clamp(rough, 0.0, 1.0), clamp(b.y, 0.0, 1.0), clamp(b.z, 0.0, 1.0));
    imageStore(dstY0, px, y0);
    imageStore(dstY1, px, y1);
}
)GLSL";

// -----------------------------------------------------------------------------
// GPU Compute Shader 1B: Unified Parametric Botanical / Foliage / Flower Atlas
//   Synthesizes infinite broadleaves, conifer needles, palm/fern fronds,
//   multi-petal flowers, fungal caps, and ribbed succulent/crystal skins!
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_FOLIAGE_PASS1 = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) writeonly uniform image2D imgA; // rgb=albedo, a=height
layout(set = 0, binding = 1, rgba16f) writeonly uniform image2D imgB; // r=rough, g=alpha, b=transOrEmiss, a=normStr
layout(set = 0, binding = 2) uniform FolGenomeUBO {
    vec4 colBase;   // .w = alphaTightness
    vec4 colTip;    // .w = translucency
    vec4 colVein;   // .w = emissiveStrength
    vec4 shape;     // [bladeAspect, serrateAmp, serrateFreq, lobeCount]
    vec4 layoutP;   // [count, spreadAngle, curvature, centerRadius]
    vec4 surface;   // [roughBase, veinStrength, spotDensity, normalStrength]
    uint family;
    uint seed;
    uint flags;
    uint pad;
} F;

layout(push_constant) uniform PC { int W, H, p0, p1; } pc;

float ign(vec2 coord) {
    return fract(52.9829189 * fract(0.06711056 * coord.x + 0.00583715 * coord.y));
}

float hash12(vec2 p, uint s) {
    uint x = uint(int(floor(p.x)) * 374761393) + uint(int(floor(p.y)) * 668265263) + s * 1442695041u;
    x = (x ^ (x >> 13u)) * 1274126177u;
    return float(x & 0xFFFFu) / 65535.0;
}

float vnoise(vec2 p, uint s) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i + vec2(0,0), s), hash12(i + vec2(1,0), s), u.x),
               mix(hash12(i + vec2(0,1), s), hash12(i + vec2(1,1), s), u.x), u.y);
}

// Parametric leaf blade SDF (supports ovate, lanceolate, serrated, AND multi-lobed maple/oak!)
vec4 evalParamLeaf(vec2 p, float lSeed, float aspect, float serrAmp, float serrFreq, float lobes) {
    p.x += F.layoutP.z * 0.25 * sin(p.y * 3.14159) * (lSeed - 0.5);
    float t = clamp(p.y, 0.0, 1.0);
    float halfW = aspect * sin(pow(t, 0.72) * 3.14159265) * (1.0 - 0.14 * t);
    if (lobes > 1.5) {
        float lWave = 0.5 + 0.5 * sin(t * 3.14159265 * lobes - 0.6);
        halfW *= (0.58 + 0.55 * lWave);
    }
    float serr = serrAmp * pow(max(0.0, sin(t * serrFreq + abs(p.x) * 6.0)), 1.4)
               * smoothstep(0.08, 0.25, t) * (1.0 - smoothstep(0.86, 0.99, t));
    float w = max(0.0, halfW + serr);
    float dBlade = abs(p.x) - w;
    float dStem  = max(abs(p.x) - 0.020, max(-0.14 - p.y, p.y - 0.06));
    float d = min(max(dBlade, max(-p.y, p.y - 1.0)), dStem);
    float alpha = 1.0 - smoothstep(-0.012, 0.012, d);

    float midrib = exp(-pow(abs(p.x) / (0.022 * (1.05 - 0.75 * t)), 2.0));
    float sideY  = p.y - abs(p.x) * (0.85 + 0.35 * t);
    float latD   = abs(fract(sideY * 7.5) - 0.5) * 2.0;
    float latV   = exp(-pow(latD / 0.14, 2.0)) * smoothstep(0.03, 0.12, abs(p.x))
                 * (1.0 - smoothstep(0.75, 0.98, abs(p.x) / max(w, 0.01)));
    float veinH  = clamp(0.18 + (0.55 * midrib + 0.30 * latV) * F.surface.y, 0.0, 1.0);
    float trans  = clamp((F.colTip.w - 0.50 * midrib - 0.25 * latV) * smoothstep(-0.02, 0.08, p.y), 0.05, 0.96);
    return vec4(alpha, veinH, trans, t);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(pc.W, pc.H);
    float bn1 = ign(vec2(px) + float(F.seed) * 17.3);
    float bn2 = ign(vec2(px.yx) + float(F.seed) * 23.1);
    float bioN = vnoise(uv * 24.0, F.seed + 7u);

    vec3 cBase = F.colBase.rgb;
    vec3 cTip  = F.colTip.rgb;
    vec3 cVein = F.colVein.rgb;

    vec3 albedo = cBase;
    float height = 0.5;
    float rough = F.surface.x;
    float alpha = 1.0;
    float transOrEmiss = F.colTip.w;
    float nStr = F.surface.w;

    if (F.family == 0u) {
        // FFAM_BROADLEAF_SPRAY: Procedurally evolved 4-mode morphogenetic twig architecture!
        //   Mode 0: 15-leaf forked alternate broadleaf (oak/maple/birch)
        //   Mode 1: 18-leaflet compound pinnate acacia/locust/ash feather-twig
        //   Mode 2: 9-blade radiating palmate fan-spray (chestnut/exotic fan)
        //   Mode 3: 13-blade slender willow/olive/bamboo lance cascade
        int twigMode = int(mod(floor(F.layoutP.x + 0.5), 4.0));
        float twigX = (uv.x - 0.5) + 0.025 * sin(uv.y * 9.0 + float(F.seed));
        float dTwig = max(abs(twigX) - 0.011 * (1.2 - 0.75 * uv.y), max(0.02 - uv.y, uv.y - 0.88));
        vec2 pL = vec2((uv.x - 0.48) * 0.82 + (uv.y - 0.24) * 0.57, -(uv.x - 0.48) * 0.57 + (uv.y - 0.24) * 0.82);
        vec2 pR = vec2((uv.x - 0.52) * 0.82 - (uv.y - 0.28) * 0.57,  (uv.x - 0.52) * 0.57 + (uv.y - 0.28) * 0.82);
        float dSubL = max(abs(pL.x) - 0.008 * (1.0 - pL.y), max(-pL.y, pL.y - 0.34));
        float dSubR = max(abs(pR.x) - 0.008 * (1.0 - pR.y), max(-pR.y, pR.y - 0.34));
        float dWood = (twigMode == 2) ? max(abs(twigX) - 0.012, max(0.02 - uv.y, uv.y - 0.44))
                                      : min(dTwig, min(dSubL, dSubR));
        float bestA = 1.0 - smoothstep(-0.007, 0.007, dWood);
        float bestH = bestA * 0.40;
        float bestT = 0.06;
        vec3  bestC = mix(vec3(0.22, 0.15, 0.10), cBase * 0.42, 0.28);
        float bestR = 0.78;

        int nLeaves = (twigMode == 0) ? 15 : ((twigMode == 1) ? 18 : ((twigMode == 2) ? 9 : 13));
        const vec4 kPos0[15] = vec4[15](
            vec4(0.50, 0.76,  0.02, 0.24), vec4(0.46, 0.66, -0.58, 0.25), vec4(0.54, 0.67,  0.56, 0.25),
            vec4(0.46, 0.50, -0.84, 0.26), vec4(0.54, 0.51,  0.82, 0.26), vec4(0.47, 0.34, -1.04, 0.25),
            vec4(0.53, 0.35,  1.02, 0.25), vec4(0.30, 0.56, -0.32, 0.24), vec4(0.70, 0.57,  0.30, 0.24),
            vec4(0.24, 0.42, -0.78, 0.24), vec4(0.76, 0.43,  0.76, 0.24), vec4(0.32, 0.24, -1.22, 0.23),
            vec4(0.68, 0.25,  1.20, 0.23), vec4(0.38, 0.74, -0.34, 0.22), vec4(0.62, 0.75,  0.32, 0.22)
        );
        for (int i = 0; i < 18; ++i) {
            if (i >= nLeaves) break;
            vec2 org;
            float ang, scl, asp = F.shape.x, lobes = F.shape.w;
            if (twigMode == 0) {
                org = kPos0[i].xy;
                ang = kPos0[i].z * clamp(F.layoutP.y, 0.76, 1.15);
                scl = kPos0[i].w;
            } else if (twigMode == 1) {
                // Compound pinnate acacia/locust leaflets along central + 2 diverging side petioles!
                int shoot = i / 6;
                int k = i % 6;
                float t = (float(k / 2) + 0.35) / 3.2;
                float side = (k % 2 == 0) ? -1.0 : 1.0;
                if (shoot == 0) {
                    org = vec2(0.50 + side * 0.02, 0.34 + t * 0.52);
                    ang = side * (0.95 - 0.35 * t);
                } else {
                    float sgn = (shoot == 1) ? -1.0 : 1.0;
                    org = vec2(0.50 + sgn * (0.08 + t * 0.28), 0.22 + t * 0.38);
                    ang = sgn * 0.55 + side * 0.85;
                }
                scl = 0.20 * (1.0 - 0.22 * t);
                asp = clamp(F.shape.x * 0.62, 0.18, 0.36);
                lobes = 1.0;
            } else if (twigMode == 2) {
                // Palmate radiating fan of 9 deeply veined blades!
                float fr = (float(i) / 8.0) - 0.5;
                org = vec2(0.50 + fr * 0.08, 0.40 - abs(fr) * 0.06);
                ang = fr * 2.55;
                scl = 0.44 * (1.0 - 0.38 * abs(fr));
                asp = clamp(F.shape.x * 0.52, 0.16, 0.32);
                lobes = 1.0;
            } else {
                // Graceful weeping narrow willow / bamboo lance cascade!
                float fr = float(i) / 12.0;
                float side = (i % 2 == 0) ? -1.0 : 1.0;
                org = vec2(0.50 + side * (0.04 + 0.14 * sin(fr * 3.14159)), 0.14 + 0.72 * fr);
                ang = side * (0.48 + 0.55 * (1.0 - fr));
                scl = 0.36 * (0.85 + 0.25 * sin(fr * 3.14159));
                asp = clamp(F.shape.x * 0.38, 0.12, 0.24);
                lobes = 1.0;
            }
            float jitterA = (hash12(vec2(float(i), 1.0), F.seed) - 0.5) * 0.22;
            ang += jitterA;
            scl *= (0.90 + 0.20 * hash12(vec2(float(i), 2.0), F.seed));
            vec2 d = (uv - org) / scl;
            float ca = cos(ang), sa = sin(ang);
            vec2 lp = vec2(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
            vec4 lf = evalParamLeaf(lp, float(i) * 0.19 + 0.11, asp, F.shape.y, F.shape.z, lobes);
            if (lf.x > 0.02 && (lf.x >= bestA * 0.72 || i == 0)) {
                float bl = clamp(lf.x, 0.0, 1.0);
                float leafVar = hash12(vec2(float(i), 3.0), F.seed);
                vec3 lc = mix(cBase, cTip, clamp(lf.w * 0.58 + bioN * 0.24 + leafVar * 0.26, 0.0, 1.0));
                lc *= (0.78 + 0.38 * leafVar);
                lc = mix(lc, cVein, smoothstep(0.45, 0.85, lf.y) * 0.48);
                bestC = mix(bestC, lc, bl);
                bestH = mix(bestH, lf.y * (0.82 + 0.18 * float(i) / float(nLeaves)), bl);
                bestT = mix(bestT, lf.z, bl);
                bestR = mix(bestR, F.surface.x + 0.16 * (1.0 - lf.y), bl);
                bestA = max(bestA, lf.x);
            }
        }
        albedo = mix(mix(cBase, cTip, 0.38), bestC, smoothstep(0.05, 0.45, bestA)) + (bn1 - 0.5) * 0.022;
        height = bestH; rough = bestR; alpha = bestA; transOrEmiss = bestT;

    } else if (F.family == 1u) {
        // FFAM_CONIFER_NEEDLES: Lush, dense 7-shoot feathered evergreen bough with overlapping needle plumes!
        float bestA = 0.0, bestH = 0.25;
        vec3 bestC = vec3(0.22, 0.15, 0.10);

        const vec4 kTwigs[7] = vec4[7](
            vec4(0.50, 0.04,  0.00, 0.90),
            vec4(0.48, 0.14, -0.58, 0.64),
            vec4(0.52, 0.16,  0.56, 0.64),
            vec4(0.48, 0.36, -0.50, 0.54),
            vec4(0.52, 0.38,  0.48, 0.54),
            vec4(0.49, 0.58, -0.40, 0.38),
            vec4(0.51, 0.60,  0.38, 0.38)
        );
        for (int tw = 0; tw < 7; ++tw) {
            vec2 o = kTwigs[tw].xy;
            float a = kTwigs[tw].z;
            float L = kTwigs[tw].w;
            vec2 d = (uv - o) / L;
            float ca = cos(a), sa = sin(a);
            vec2 tp = vec2(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
            float dt = max(abs(tp.x) - 0.018 * (1.1 - 0.6 * clamp(tp.y, 0.0, 1.0)), max(-tp.y, tp.y - 0.94));
            float ta = 1.0 - smoothstep(-0.012, 0.012, dt);
            if (ta > bestA) { bestC = vec3(0.24, 0.16, 0.10); bestH = 0.42; bestA = ta; }

            if (tp.y > -0.04 && tp.y < 1.08 && abs(tp.x) < 0.46) {
                const float kPairs = 16.0;
                float yScaled = tp.y * kPairs;
                int baseI = int(floor(yScaled));
                for (int di = -2; di <= 2; ++di) {
                    int idx = baseI + di;
                    if (idx < 0 || idx > 15) continue;
                    float fy = (float(idx) + 0.45) / kPairs;
                    float env = 0.55 + 0.45 * sin(clamp(fy, 0.0, 1.0) * 2.6 + 0.35);
                    float nLen = 0.35 * env;
                    for (int side = -1; side <= 1; side += 2) {
                        float j = (hash12(vec2(float(idx + tw * 19), float(side + 2)), F.seed) - 0.5) * 0.24;
                        float na = float(side) * (0.48 + 0.30 * (1.0 - fy) + j);
                        vec2 nd = (tp - vec2(0.0, fy)) / max(nLen, 0.08);
                        float cn = cos(na), sn = sin(na);
                        vec2 np = vec2(cn * nd.x - sn * nd.y, sn * nd.x + cn * nd.y);
                        float nt = clamp(np.y, 0.0, 1.0);
                        float hw = 0.22 * (1.0 - 0.68 * nt);
                        float dn = max(abs(np.x) - hw, max(-np.y, np.y - 1.0));
                        float aN = 1.0 - smoothstep(-0.032, 0.032, dn);
                        if (aN > bestA * 0.80) {
                            float nVar = hash12(vec2(float(idx), float(tw * 3 + side)), F.seed);
                            vec3 nc = mix(cBase, cTip, clamp(pow(nt, 0.92) * 0.72 + bioN * 0.18 + nVar * 0.18, 0.0, 1.0));
                            bestC = mix(bestC, nc, aN);
                            bestH = mix(bestH, 0.36 + 0.56 * (1.0 - abs(np.x) / max(hw, 0.01)), aN);
                            bestA = max(bestA, aN);
                        }
                    }
                }
            }
        }
        albedo = mix(mix(cBase, cTip, 0.40), bestC, smoothstep(0.05, 0.45, bestA)) + (bn1 - 0.5) * 0.02;
        height = bestH; rough = F.surface.x; alpha = bestA; transOrEmiss = F.colTip.w * 0.75;

    } else if (F.family == 2u) {
        // FFAM_PALM_FERN_FROND: Arching central rachis + symmetric pinnate feather leaflets!
        float stemX = (uv.x - 0.5) + 0.04 * sin(uv.y * 3.14159) * F.layoutP.z;
        float dStem = max(abs(stemX) - 0.012 * (1.2 - 0.7 * uv.y), max(0.03 - uv.y, uv.y - 0.95));
        float bestA = 1.0 - smoothstep(-0.008, 0.008, dStem);
        float bestH = bestA * 0.55;
        vec3  bestC = mix(cBase * 0.75, cVein, 0.4);
        int pairs = clamp(int(round(F.layoutP.x)), 8, 16);
        for (int i = 0; i < pairs; ++i) {
            float fy = 0.08 + 0.84 * (float(i) / float(pairs));
            float env = sin(pow(clamp((fy - 0.05) / 0.92, 0.0, 1.0), 0.72) * 3.14159);
            float len = 0.46 * max(env, 0.16);
            float ox = 0.5 - 0.04 * sin(fy * 3.14159) * F.layoutP.z;
            for (int side = -1; side <= 1; side += 2) {
                float ang = float(side) * (1.12 - 0.35 * fy);
                vec2 d = (uv - vec2(ox, fy)) / max(len, 0.08);
                float ca = cos(ang), sa = sin(ang);
                vec2 lp = vec2(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
                float t = clamp(lp.y, 0.0, 1.0);
                float hw = 0.14 * sin(pow(t, 0.65) * 3.14159) * (1.0 - 0.2 * t);
                float dl = max(abs(lp.x) - hw, max(-lp.y, lp.y - 1.0));
                float la = 1.0 - smoothstep(-0.015, 0.015, dl);
                if (la > bestA * 0.8) {
                    float rib = exp(-pow(lp.x / 0.025, 2.0));
                    vec3 lc = mix(cBase, cTip, t * 0.75 + bioN * 0.25);
                    lc = mix(lc, cVein, rib * 0.45);
                    bestC = mix(bestC, lc, la);
                    bestH = mix(bestH, 0.28 + 0.52 * rib, la);
                    bestA = max(bestA, la);
                }
            }
        }
        albedo = mix(mix(cBase, cTip, 0.45), bestC, smoothstep(0.05, 0.45, bestA)) + (bn1 - 0.5) * 0.02;
        height = bestH; rough = F.surface.x; alpha = bestA; transOrEmiss = F.colTip.w;

    } else if (F.family == 3u) {
        // FFAM_FLOWER_BLOSSOM: Parametric N-petal radial flower (daisy, rose, orchid, bell, xeno!)
        vec2 p = (uv - 0.5) * 2.0; // [-1, 1]
        float r = length(p);
        float a = atan(p.y, p.x) + F.layoutP.y;
        float nP = max(3.0, round(F.layoutP.x));
        float rCore = clamp(F.layoutP.w, 0.08, 0.28);

        // Evaluate 1 or 2 staggered petal rings
        float petalA = 0.0, petalH = 0.0, petalGrad = 0.0, petalVein = 0.0;
        int rings = (F.shape.w > 1.5) ? 2 : 1;
        for (int ring = 0; ring < rings; ++ring) {
            float phase = float(ring) * (3.14159265 / nP);
            float scaleR = (ring == 0) ? 0.94 : 0.76;
            float angCell = mod(a + phase + 6.2831853, 6.2831853 / nP) - (3.14159265 / nP);
            // Local polar petal coords
            float halfSector = (3.14159265 / nP) * clamp(F.shape.x * 1.35, 0.35, 1.05);
            float rn = clamp((r - rCore * 0.55) / max(scaleR - rCore * 0.55, 0.1), 0.0, 1.15);
            float wProf = sin(pow(clamp(rn, 0.0, 1.0), clamp(F.shape.z, 0.35, 1.35)) * 3.14159265);
            // Optional heart-shaped tip notch!
            float notch = F.shape.y * exp(-pow(angCell / max(halfSector * 0.28, 0.04), 2.0)) * smoothstep(0.65, 1.0, rn);
            float maxR = scaleR - notch;
            float dAng = abs(angCell) - halfSector * wProf;
            float dRad = max(rCore * 0.4 - r, r - maxR);
            float pa = (1.0 - smoothstep(-0.025, 0.025, dAng)) * (1.0 - smoothstep(-0.025, 0.025, dRad));
            if (pa > petalA * 0.85) {
                float pv = 0.5 + 0.5 * cos(angCell * nP * 4.0);
                float ph = 0.35 + 0.35 * sin(clamp(rn, 0.0, 1.0) * 3.14159) + 0.18 * pv + float(ring) * 0.12;
                petalA = max(petalA, pa);
                petalH = mix(petalH, ph, pa);
                petalGrad = mix(petalGrad, clamp(rn, 0.0, 1.0), pa);
                petalVein = mix(petalVein, pv, pa);
            }
        }
        // Central stamen / pollen disk with Fibonacci-like stipples
        float coreA = 1.0 - smoothstep(rCore - 0.02, rCore + 0.02, r);
        float stipple = 0.5 + 0.5 * sin(r * 65.0) * cos(a * 16.0);
        vec3 petalCol = mix(cBase, cTip, smoothstep(0.15, 0.92, petalGrad));
        // Nectar throat highlight near center
        petalCol = mix(cVein * 0.85, petalCol, smoothstep(0.0, 0.28, petalGrad));
        petalCol *= (0.90 + 0.14 * petalVein);
        vec3 coreCol = cVein * (0.68 + 0.45 * stipple);

        alpha = max(petalA, coreA);
        vec3 col = mix(petalCol, coreCol, coreA);
        albedo = mix(cBase, col, smoothstep(0.05, 0.45, alpha)) + (bn1 - 0.5) * 0.02;
        height = mix(petalH, 0.72 + 0.26 * stipple, coreA);
        rough  = mix(F.surface.x, 0.65, coreA);
        transOrEmiss = ((F.flags & 1u) != 0u)
                     ? clamp(coreA * F.colVein.w + petalA * (1.0 - petalGrad) * 0.65 * F.colVein.w, 0.0, 1.0)
                     : clamp(mix(F.colTip.w, 0.15, coreA), 0.05, 0.95);

    } else if (F.family == 4u) {
        // FFAM_MUSHROOM_CAP: Radial mushroom / biolum alien umbrella cap with glowing spots & gills!
        vec2 p = (uv - 0.5) * 2.0;
        float r = length(p);
        float a = atan(p.y, p.x);
        float gills = 0.5 + 0.5 * sin(a * round(F.shape.z));
        // Ring of organic Voronoi-like cap warts/biolum spots
        vec2 gp = uv * F.layoutP.x;
        vec2 gi = floor(gp), gf = fract(gp);
        float dSpot = 1.0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec2 cc = gi + vec2(dx, dy);
                vec2 rnd = vec2(hash12(cc, F.seed + 31u), hash12(cc, F.seed + 57u));
                float dd = length(vec2(dx, dy) + 0.2 + 0.6 * rnd - gf);
                dSpot = min(dSpot, dd);
            }
        }
        float spot = (1.0 - smoothstep(0.14, 0.28, dSpot)) * step(0.15, r) * (1.0 - smoothstep(0.75, 0.98, r)) * F.surface.z;
        vec3 capCol = mix(cBase, cTip, smoothstep(0.15, 0.95, r) * 0.75 + bioN * 0.25);
        capCol *= (0.90 + 0.14 * gills);
        albedo = mix(capCol, cVein, spot) + (bn1 - 0.5) * 0.025;
        height = clamp(0.45 + 0.25 * (1.0 - r * 0.5) + 0.12 * gills + 0.25 * spot, 0.0, 1.0);
        rough  = clamp(F.surface.x - 0.14 * spot + (bn2 - 0.5) * 0.05, 0.16, 0.92);
        alpha  = 1.0; // Solid opaque cap UV
        transOrEmiss = ((F.flags & 1u) != 0u)
                     ? clamp((spot * 0.95 + smoothstep(0.65, 1.0, r) * 0.55) * F.colVein.w, 0.0, 1.0)
                     : F.colTip.w;
    } else {
        // FFAM_SUCCULENT_RIB: Either smooth faceted mineral crystal (flags&2) OR ribbed cactus/agave skin!
        if ((F.flags & 2u) != 0u) {
            // Natural mineral quartz/amethyst/ice crystal prism faces: horizontal growth striations + milky base!
            float stria = 0.5 + 0.5 * sin(uv.y * 140.0 + bioN * 4.0);
            float microF = vnoise(uv * vec2(12.0, 40.0), F.seed + 91u);
            float milky = smoothstep(0.55, 0.0, uv.y) * 0.45 + smoothstep(0.70, 0.95, microF) * 0.25;
            vec3 cryCol = mix(cBase, cTip, clamp(uv.y * 0.65 + milky * 0.55, 0.0, 1.0));
            cryCol = mix(cryCol, vec3(0.95, 0.97, 1.0), milky * 0.35);
            albedo = cryCol + (bn1 - 0.5) * 0.018;
            height = clamp(0.45 + 0.22 * stria + 0.25 * microF, 0.0, 1.0);
            rough  = clamp(0.08 + 0.16 * milky + (bn2 - 0.5) * 0.03, 0.06, 0.36);
            alpha  = 1.0;
            transOrEmiss = ((F.flags & 1u) != 0u) ? clamp((0.25 + 0.75 * uv.y) * F.colVein.w, 0.0, 1.0) : 0.45;
            nStr = 0.85;
        } else {
            // Organic cactus/agave skin: subtle waxy bloom + fine spine areoles (3D ribs are real geometry!)
            float ribs = max(4.0, round(F.shape.x));
            float ribWave = 0.5 + 0.5 * cos(uv.x * 6.2831853 * ribs);
            float spineGridX = abs(fract(uv.x * ribs) - 0.5);
            float spineGridY = abs(fract(uv.y * F.shape.z) - 0.5);
            float areole = (1.0 - smoothstep(0.04, 0.11, length(vec2(spineGridX, spineGridY)))) * F.surface.z;
            float waxy = vnoise(uv * 16.0, F.seed + 77u);
            vec3 body = mix(cBase, cTip, ribWave * 0.55 + waxy * 0.35 + bioN * 0.10);
            albedo = mix(body, cVein, areole * 0.85) + (bn1 - 0.5) * 0.025;
            height = clamp(0.32 + 0.46 * ribWave + 0.22 * areole, 0.0, 1.0);
            rough  = clamp(F.surface.x + 0.12 * waxy - 0.08 * ribWave, 0.34, 0.92);
            alpha  = 1.0;
            transOrEmiss = F.colTip.w;
        }
    }

    imageStore(imgA, px, vec4(clamp(albedo, 0.0, 1.0), clamp(height, 0.0, 1.0)));
    imageStore(imgB, px, vec4(clamp(rough, 0.05, 0.99), clamp(alpha, 0.0, 1.0), clamp(transOrEmiss, 0.0, 1.0), nStr));
}
)GLSL";

// -----------------------------------------------------------------------------
// GpuUniverseSynth: Zero-Copy GPU Parametric Material + Foliage Synthesizer
// -----------------------------------------------------------------------------
class GpuUniverseSynth {
public:
    void init(VkPhysicalDevice physDev, VkDevice dev, uint32_t queueFam, VkQueue q,
              int maxDim, VkImageView encScratchY0, VkImageView encScratchY1) {
        pd = physDev; device = dev; qFamily = queueFam; queue = q; maxRes = maxDim;

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qFamily;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmdBuf));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));

        create_img_f16(maxDim, maxDim, imgA, memA, viewA);
        create_img_f16(maxDim, maxDim, imgB, memB, viewB);
        create_ubo(256, uboBuf, uboMem);
        create_readback(uint64_t(maxDim) * uint64_t(maxDim) * 4ull, rbBuf, rbMem);

        // Transition imgA/imgB -> GENERAL once
        VkCommandBuffer cmd = begin_cmd();
        barrier_img(cmd, imgA, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        barrier_img(cmd, imgB, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
        end_submit_wait(cmd);

        VkDescriptorPoolSize ps[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 12},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 4; dpci.poolSizeCount = 2; dpci.pPoolSizes = ps;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));

        auto build_pipe = [&](const char* src, const char* name,
                              const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                              VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe, VkDescriptorSet& ds) {
            VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dci.bindingCount = uint32_t(bindings.size()); dci.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(device, &dci, nullptr, &dsl));
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
            plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
            VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pl));
            auto spv = procmat::compile_glsl_comp(src, name);
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
            VkShaderModule sm = VK_NULL_HANDLE;
            VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &sm));
            VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
            pci.layout = pl;
            VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));
            vkDestroyShaderModule(device, sm, nullptr);
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorPool = descPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
            VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &ds));
        };

        std::vector<VkDescriptorSetLayoutBinding> bP1 = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        build_pipe(SHADER_UNIV_MAT_PASS1,     "univ_mat_p1.comp", bP1, dslMat, plMat, pipeMat, dsMat);
        build_pipe(SHADER_UNIV_FOLIAGE_PASS1, "univ_fol_p1.comp", bP1, dslFol, plFol, pipeFol, dsFol);

        std::vector<VkDescriptorSetLayoutBinding> bP2 = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        build_pipe(SHADER_UNIV_MAT_PASS2, "univ_p2.comp", bP2, dslP2, plP2, pipeP2, dsP2);

        // Bind static descriptors
        VkDescriptorImageInfo iA{VK_NULL_HANDLE, viewA, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iB{VK_NULL_HANDLE, viewB, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bU{uboBuf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo iY0{VK_NULL_HANDLE, encScratchY0, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iY1{VK_NULL_HANDLE, encScratchY1, VK_IMAGE_LAYOUT_GENERAL};

        VkWriteDescriptorSet wm[3] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsMat, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsMat, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsMat, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
        };
        VkWriteDescriptorSet wf[3] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFol, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFol, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsFol, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},
        };
        VkWriteDescriptorSet w2[4] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP2, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iA, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP2, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iB, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP2, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY0, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsP2, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iY1, nullptr, nullptr},
        };
        vkUpdateDescriptorSets(device, 3, wm, 0, nullptr);
        vkUpdateDescriptorSets(device, 3, wf, 0, nullptr);
        vkUpdateDescriptorSets(device, 4, w2, 0, nullptr);
        initialized = true;
    }

    void destroy() {
        if (!initialized) return;
        vkDeviceWaitIdle(device);
        for (auto p : {pipeMat, pipeFol, pipeP2}) if (p) vkDestroyPipeline(device, p, nullptr);
        for (auto l : {plMat, plFol, plP2}) if (l) vkDestroyPipelineLayout(device, l, nullptr);
        for (auto d : {dslMat, dslFol, dslP2}) if (d) vkDestroyDescriptorSetLayout(device, d, nullptr);
        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        for (auto v : {viewA, viewB}) if (v) vkDestroyImageView(device, v, nullptr);
        for (auto i : {imgA, imgB}) if (i) vkDestroyImage(device, i, nullptr);
        for (auto m : {memA, memB}) if (m) vkFreeMemory(device, m, nullptr);
        if (uboBuf) vkDestroyBuffer(device, uboBuf, nullptr);
        if (uboMem) vkFreeMemory(device, uboMem, nullptr);
        if (rbBuf) vkDestroyBuffer(device, rbBuf, nullptr);
        if (rbMem) vkFreeMemory(device, rbMem, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        initialized = false;
    }

    // Synthesize any MaterialGenomeGPU straight into encoder scratch Y0/Y1! Returns GPU ms.
    double synthesize_material_into_scratch(const MaterialGenomeGPU& genome, int W, int H) {
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, uboMem, 0, sizeof(genome), 0, &p));
        std::memcpy(p, &genome, sizeof(genome));
        vkUnmapMemory(device, uboMem);
        return dispatch_two_pass(pipeMat, plMat, dsMat, W, H, /*wrapMode=*/1);
    }

    // Synthesize any FoliageGenomeGPU straight into encoder scratch Y0/Y1! Returns GPU ms.
    double synthesize_foliage_into_scratch(const FoliageGenomeGPU& genome, int W, int H) {
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, uboMem, 0, sizeof(genome), 0, &p));
        std::memcpy(p, &genome, sizeof(genome));
        vkUnmapMemory(device, uboMem);
        int wrap = (genome.family == FFAM_SUCCULENT_RIB) ? 1 : 0;
        return dispatch_two_pass(pipeFol, plFol, dsFol, W, H, wrap);
    }

    // Readback encoder scratch Y0/Y1 into a lit PBR swatch preview RGB image (for Taxonomy Catalog!)
    std::vector<uint8_t> readback_lit_swatch(VkImage srcY0, VkImage srcY1, int W, int H,
                                             bool isCutout, bool hasEmissive) {
        auto readPlane = [&](VkImage img) -> std::vector<uint8_t> {
            VkCommandBuffer cmd = begin_cmd();
            barrier_img(cmd, img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {uint32_t(W), uint32_t(H), 1};
            vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbBuf, 1, &r);
            barrier_img(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            end_submit_wait(cmd);
            std::vector<uint8_t> out(size_t(W) * size_t(H) * 4);
            void* ptr = nullptr;
            VK_CHECK(vkMapMemory(device, rbMem, 0, out.size(), 0, &ptr));
            std::memcpy(out.data(), ptr, out.size());
            vkUnmapMemory(device, rbMem);
            return out;
        };
        auto y0 = readPlane(srcY0);
        auto y1 = readPlane(srcY1);
        std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3);
        // Photorealistic GGX PBR + Fresnel + Heightfield Self-Shadowing + Warm Sun / Cool Sky + ACES!
        const float lx = 0.56f, ly = 0.52f, lz = 0.64f; // low raking studio sunlight to showcase 3D micro-relief!
        auto sampleH = [&](int x, int y) -> float {
            x = ((x % W) + W) % W; y = ((y % H) + H) % H;
            return y1[(y * W + x) * 4 + 3] / 255.0f;
        };
        auto aces = [](float x) -> float {
            return std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
        };
        for (int py = 0; py < H; ++py) {
            for (int px = 0; px < W; ++px) {
                int i = py * W + px;
                float r = y0[i * 4 + 0] / 255.0f;
                float g = y0[i * 4 + 1] / 255.0f;
                float b = y0[i * 4 + 2] / 255.0f;
                float nx = (y0[i * 4 + 3] / 255.0f) * 2.0f - 1.0f;
                float ny = (y1[i * 4 + 0] / 255.0f) * 2.0f - 1.0f;
                float nz = std::sqrt(std::max(1e-4f, 1.0f - nx * nx - ny * ny));
                float rough = std::clamp(y1[i * 4 + 1] / 255.0f, 0.06f, 0.99f);
                float ch6   = y1[i * 4 + 2] / 255.0f;
                float ch7   = y1[i * 4 + 3] / 255.0f;
                float met   = isCutout ? 0.0f : ch6;

                // Soft raymarched heightfield directional micro-shadowing for opaque surface swatches!
                float selfShad = 1.0f;
                if (!isCutout && !hasEmissive) {
                    float h0 = ch7;
                    float maxPen = 0.0f;
                    for (int st = 1; st <= 8; ++st) {
                        float t = float(st) * 1.45f;
                        float hs = sampleH(px + int(std::round(lx * t * 1.8f)), py + int(std::round(ly * t * 1.8f)));
                        float pen = (hs - h0) - t * 0.022f;
                        if (pen > maxPen) maxPen = pen;
                    }
                    selfShad = std::clamp(1.0f - maxPen * 3.8f, 0.22f, 1.0f);
                }

                // True GGX Cook-Torrance BRDF (matching our Vulkan world renderer!)
                float NdotL = std::max(0.0f, nx * lx + ny * ly + nz * lz);
                float NdotV = std::max(0.001f, nz);
                float hx = lx, hy = ly, hz = lz + 1.0f;
                float hl = std::sqrt(hx * hx + hy * hy + hz * hz);
                hx /= hl; hy /= hl; hz /= hl;
                float NdotH = std::max(0.0f, nx * hx + ny * hy + nz * hz);
                float VdotH = std::max(0.0f, hz);

                float f0r = 0.04f * (1.0f - met) + r * met;
                float f0g = 0.04f * (1.0f - met) + g * met;
                float f0b = 0.04f * (1.0f - met) + b * met;
                float f5  = std::pow(1.0f - VdotH, 5.0f);
                float fr  = f0r + (1.0f - f0r) * f5;
                float fg  = f0g + (1.0f - f0g) * f5;
                float fb  = f0b + (1.0f - f0b) * f5;

                float a = rough * rough, a2 = a * a;
                float den = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
                float D = a2 / std::max(3.14159265f * den * den, 1e-5f);
                float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
                float G = (NdotV / (NdotV * (1.0f - k) + k)) * (NdotL / (NdotL * (1.0f - k) + k));
                float specScale = (D * G) / std::max(4.0f * NdotV * NdotL, 1e-4f);

                // Warm sunlight + cool sky hemisphere fill + subtle grazing specular environment
                const float sunR = 2.65f, sunG = 2.48f, sunB = 2.22f;
                float skyW = 0.5f + 0.5f * ny;
                float ambR = 0.24f + 0.16f * (1.0f - skyW);
                float ambG = 0.27f + 0.14f * (1.0f - skyW);
                float ambB = 0.34f + 0.10f * (1.0f - skyW);

                float cr = ((1.0f - fr) * (1.0f - met) * r / 3.14159265f + fr * specScale) * sunR * NdotL * selfShad
                         + r * (1.0f - 0.7f * met) * ambR + fr * (1.0f - rough) * 0.45f;
                float cg = ((1.0f - fg) * (1.0f - met) * g / 3.14159265f + fg * specScale) * sunG * NdotL * selfShad
                         + g * (1.0f - 0.7f * met) * ambG + fg * (1.0f - rough) * 0.48f;
                float cb = ((1.0f - fb) * (1.0f - met) * b / 3.14159265f + fb * specScale) * sunB * NdotL * selfShad
                         + b * (1.0f - 0.7f * met) * ambB + fb * (1.0f - rough) * 0.54f;

                if (hasEmissive) {
                    cr += r * ch7 * 1.65f;
                    cg += g * ch7 * 1.65f;
                    cb += b * ch7 * 1.65f;
                }
                if (isCutout) {
                    float bg = 0.065f + 0.025f * (float(py) / float(H));
                    cr = bg * (1.0f - ch6) + cr * ch6;
                    cg = bg * (1.0f - ch6) + cg * ch6;
                    cb = (bg + 0.018f) * (1.0f - ch6) + cb * ch6;
                }
                auto toU8 = [&](float v) -> uint8_t {
                    v = std::pow(aces(std::max(0.0f, v)), 1.0f / 2.2f);
                    return uint8_t(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
                };
                rgb[i * 3 + 0] = toU8(cr);
                rgb[i * 3 + 1] = toU8(cg);
                rgb[i * 3 + 2] = toU8(cb);
            }
        }
        return rgb;
    }

private:
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t qFamily = 0;
    VkQueue queue = VK_NULL_HANDLE;
    int maxRes = 512;
    bool initialized = false;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkImage imgA = VK_NULL_HANDLE, imgB = VK_NULL_HANDLE;
    VkDeviceMemory memA = VK_NULL_HANDLE, memB = VK_NULL_HANDLE;
    VkImageView viewA = VK_NULL_HANDLE, viewB = VK_NULL_HANDLE;
    VkBuffer uboBuf = VK_NULL_HANDLE, rbBuf = VK_NULL_HANDLE;
    VkDeviceMemory uboMem = VK_NULL_HANDLE, rbMem = VK_NULL_HANDLE;

    VkDescriptorSetLayout dslMat = VK_NULL_HANDLE, dslFol = VK_NULL_HANDLE, dslP2 = VK_NULL_HANDLE;
    VkPipelineLayout plMat = VK_NULL_HANDLE, plFol = VK_NULL_HANDLE, plP2 = VK_NULL_HANDLE;
    VkPipeline pipeMat = VK_NULL_HANDLE, pipeFol = VK_NULL_HANDLE, pipeP2 = VK_NULL_HANDLE;
    VkDescriptorSet dsMat = VK_NULL_HANDLE, dsFol = VK_NULL_HANDLE, dsP2 = VK_NULL_HANDLE;

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
        throw std::runtime_error("GpuUniverseSynth: no matching memory type");
    }

    void create_img_f16(int w, int h, VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D; ci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        ci.extent = {uint32_t(w), uint32_t(h), 1}; ci.mipLevels = 1; ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_STORAGE_BIT; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(device, &ci, nullptr, &img));
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(device, img, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &mem));
        VK_CHECK(vkBindImageMemory(device, img, mem, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &view));
    }

    void create_ubo(uint64_t sz, VkBuffer& buf, VkDeviceMemory& mem) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &buf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &mem));
        VK_CHECK(vkBindBufferMemory(device, buf, mem, 0));
    }

    void create_readback(uint64_t sz, VkBuffer& buf, VkDeviceMemory& mem) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &buf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &mem));
        VK_CHECK(vkBindBufferMemory(device, buf, mem, 0));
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
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = srcA; b.dstAccessMask = dstA;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
    }

    double dispatch_two_pass(VkPipeline pipe1, VkPipelineLayout pl1, VkDescriptorSet ds1,
                             int W, int H, int wrapMode) {
        auto t0 = std::chrono::steady_clock::now();
        VkCommandBuffer cmd = begin_cmd();
        int pc1[4] = {W, H, 0, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe1);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl1, 0, 1, &ds1, 0, nullptr);
        vkCmdPushConstants(cmd, pl1, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc1);
        vkCmdDispatch(cmd, (W + 15) / 16, (H + 15) / 16, 1);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);

        int pc2[4] = {W, H, wrapMode, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeP2);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plP2, 0, 1, &dsP2, 0, nullptr);
        vkCmdPushConstants(cmd, plP2, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc2);
        vkCmdDispatch(cmd, (W + 15) / 16, (H + 15) / 16, 1);

        end_submit_wait(cmd);
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

} // namespace univ
