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

// Seamless Tileable Bifurcating Aeolian Sand-Ripple Field (Complex-Phasor Gabor/Phacelle Wavelets!)
// Summing overlapping randomly-phased oriented wavelets produces genuine topological Y-junction
// ripple forks, sinuous curving crests, wide wavelength variation & asymmetric leeward slip-faces!
vec2 aeolianRipplesTile(vec2 uv, ivec2 cellPer, float waveCycles, float flowAngle, uint seed) {
    vec2 p = uv * vec2(cellPer);
    ivec2 ip = ivec2(floor(p));
    vec2 fp = fract(p);
    vec2 sumCS = vec2(0.0);
    float sumW = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            ivec2 cell = ivec2(
                ((ip.x + dx) % cellPer.x + cellPer.x) % cellPer.x,
                ((ip.y + dy) % cellPer.y + cellPer.y) % cellPer.y
            );
            vec4 h1 = hash42p(cell, cellPer, seed);
            vec4 h2 = hash42p(cell, cellPer, seed + 19u);
            vec2 off = vec2(float(dx), float(dy)) + (0.14 + 0.72 * h1.xy) - fp;
            // Swirled per-packet crest orientation creates natural fanning & Y-junction bifurcations!
            float ang = flowAngle + (h1.z - 0.5) * 0.78;
            vec2 kDir = vec2(-sin(ang), cos(ang));
            vec2 tDir = vec2( cos(ang), sin(ang));
            float alongCrest = dot(off, tDir);
            float acrossWave = dot(off, kDir);
            float r2 = alongCrest * alongCrest * 0.68 + acrossWave * acrossWave * 1.25;
            float w = max(0.0, exp(-1.85 * r2) - 0.015);
            if (w > 0.0) {
                float kFreq = waveCycles * (0.68 + 0.70 * h2.x);
                float ph = acrossWave * kFreq * 6.2831853 + h1.w * 6.2831853;
                sumCS += vec2(cos(ph), sin(ph)) * w;
                sumW  += w;
            }
        }
    }
    float mag = length(sumCS) / max(sumW, 1e-4);
    float phi = atan(sumCS.y, sumCS.x);
    // Crisp asymmetric physical wind-ripple sawtooth (gentle windward ramp, steeper shadowed slip-face!)
    float asymWave = 0.5 + 0.5 * sin(phi + 0.58 * sin(phi) + 0.20 * sin(2.0 * phi));
    float forkAmp = smoothstep(0.05, 0.32, mag);
    return vec2(mix(0.42, asymWave, forkAmp), forkAmp);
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
        // MFAM_ROCK_CRYSTAL: Massive Chiseled Quarry Granite / Metamorphic Gneiss!
        //   NO mud-crack polygon nets — solid angular chiseled stone faces, sweeping pegmatite/quartz
        //   mineral bands, coarse interlocking feldspar/quartz/biotite crystals & sparse tectonic fissures!
        vec2 w1 = vec2(fbmTile(uv, ivec2(2, 2), 4, s + 9u) - 0.5,
                       fbmTile(uv, ivec2(2, 2), 4, s + 13u) - 0.5) * 0.26;
        vec2 w2 = vec2(fbmTile(fract(uv + w1), ivec2(6, 6), 3, s + 15u) - 0.5,
                       fbmTile(fract(uv + w1), ivec2(6, 6), 3, s + 17u) - 0.5) * 0.08;
        vec2 wuv = fract(uv + w1 + w2);

        // Chiseled multi-scale rock face facets & angular quarry ridges (NO dark outlines around Voronoi cells!)
        float rdgA  = ridgedTile(wuv, ivec2(3, 3), 5, s + 7u);
        float rdgB  = ridgedTile(fract(uv - w1 * 0.75 + w2), ivec2(7, 6), 4, s + 8u);
        float rdgC  = ridgedTile(fract(uv + w2 * 1.4), ivec2(14, 13), 3, s + 12u);
        vec4 vFacet = voronoiExactTile(wuv, ivec2(3, 3), s + 1u);
        float mac   = fbmTile(uv, ivec2(3, 3), 4, s + 10u);
        // Sweeping oblique metamorphic gneissic flow bands & quartz pegmatite swirls!
        float gneissFlow = fbmTile(fract(vec2(uv.x + uv.y * 0.35, uv.y - uv.x * 0.25) + w1 * 1.45), ivec2(2, 5), 4, s + 18u);
        float grit  = fbmTile(uv, ivec2(46, 46), 3, s + 11u);

        // Sparse jagged tectonic fracture lines (only 10-15% of surface, NEVER a honeycomb tile grid!)
        float fracField = ridgedTile(fract(uv + w1 * 0.9), ivec2(2, 3), 4, s + 2u);
        float fracMask  = smoothstep(0.50, 0.84, mac);
        float faultLine = smoothstep(0.88, 0.985, fracField) * fracMask;
        float hairCrack = smoothstep(0.91, 0.99, ridgedTile(fract(uv - w1 * 0.6), ivec2(5, 4), 3, s + 5u)) * 0.65 * (1.0 - mac * 0.4);
        float seam = clamp(max(faultLine, hairCrack), 0.0, 1.0);

        float rockFacet = clamp(0.42 * rdgA + 0.26 * rdgB + 0.18 * vFacet.w + 0.14 * rdgC, 0.0, 1.0);

        // Coarse interlocking 3-mineral crystalline matrix + sweeping pale quartz dikes + warm iron weathering!
        vec4 vCrys1 = voronoiExactTile(uv, ivec2(22, 22), s + 3u);
        vec4 vCrys2 = voronoiExactTile(uv, ivec2(46, 46), s + 4u);
        float isFeldspar = smoothstep(0.36, 0.76, vCrys1.z);
        float isQuartz   = step(0.72, vCrys1.z) * 0.7 + smoothstep(0.72, 0.92, gneissFlow) * 0.65;
        float isBiotite  = step(0.70, vCrys2.z) * smoothstep(0.50, 0.14, vCrys2.x);
        float ironStain  = smoothstep(0.52, 0.86, fbmTile(fract(uv + w1 * 0.5), ivec2(3, 4), 4, s + 19u));
        float darkBand   = smoothstep(0.18, 0.44, 1.0 - gneissFlow) * 0.42;
        float quartzDike = smoothstep(0.84, 0.96, ridgedTile(fract(uv + w1 * 1.2), ivec2(2, 3), 3, s + 20u));

        vec3 baseRock = mix(cB * 0.68, cA * 1.16, clamp(gneissFlow * 0.50 + isFeldspar * 0.30 + mac * 0.20, 0.0, 1.0));
        baseRock = mix(baseRock, cC * 0.52, darkBand * 0.55);
        vec3 col = mix(baseRock, mix(cA, vec3(0.90, 0.87, 0.82), 0.62), clamp(isQuartz * 0.52 + quartzDike * 0.58, 0.0, 0.88));
        col = mix(col, cC * 0.32, isBiotite * 0.86);
        col = mix(col, col * vec3(1.26, 0.90, 0.70), ironStain * 0.52);
        col *= (0.64 + 0.62 * rockFacet) * (0.88 + 0.24 * grit);
        col = mix(col, cC * 0.16, seam * 0.82);
        albedo = col + (bn1 - 0.5) * 0.018;

        height = clamp(0.12 + 0.34 * rdgA + 0.22 * rdgB + 0.16 * vFacet.w + 0.10 * rdgC + 0.06 * grit
                       - 0.44 * faultLine - 0.22 * hairCrack, 0.0, 1.0);
        rough = clamp(roughBase - roughVar * clamp(isQuartz, 0.0, 1.0) * 0.58 - 0.30 * isBiotite + 0.22 * seam
                      + 0.12 * (1.0 - rockFacet) + (bn2 - 0.5) * 0.04, 0.14, 0.96);
        met = mix(metBase, metVein, isBiotite * 0.78);
        nStr *= 1.85;
    } else if (G.family == 1u) {
        // MFAM_ROCK_FRACTURE: Rugged Volcanic Basalt / Spalled Cliff Stone!
        //   NO mud-crack polygon nets — jagged conchoidal lava-flow ridges, stepped broken cliff facets,
        //   rusty oxidized iron crust patches, ash-dusted crevices & clustered volcanic gas vesicles!
        vec2 w1 = vec2(fbmTile(uv, ivec2(2, 2), 4, s + 24u) - 0.5,
                       fbmTile(uv, ivec2(2, 2), 4, s + 25u) - 0.5) * 0.24;
        vec2 w2 = vec2(fbmTile(fract(uv + w1), ivec2(6, 6), 3, s + 31u) - 0.5,
                       fbmTile(fract(uv + w1), ivec2(6, 6), 3, s + 32u) - 0.5) * 0.07;
        vec2 wuv = fract(uv + w1 + w2);

        float rdg1  = ridgedTile(wuv, ivec2(3, 4), 5, s + 26u);
        float rdg2  = ridgedTile(fract(uv - w1 * 0.70), ivec2(7, 6), 4, s + 21u);
        float rdg3  = ridgedTile(fract(uv + w2 * 1.5), ivec2(14, 14), 3, s + 33u);
        vec4 vFacet = voronoiExactTile(wuv, ivec2(3, 3), s + 22u);
        float mac   = fbmTile(uv, ivec2(3, 3), 4, s + 27u);
        float fine  = fbmTile(uv, ivec2(48, 48), 3, s + 28u);

        // Clustered volcanic gas vesicles (dense on scoria flow zones, smooth matte on dense basalt!)
        float vesZone = smoothstep(0.30, 0.72, mac);
        vec4 ves1 = scatterShapesTile(uv, ivec2(15, 15), 0.48 * max(0.35, G.structure.w) * vesZone, 0.22, 0.17, 6.28, s + 23u);
        vec4 ves2 = scatterShapesTile(uv, ivec2(32, 32), 0.54 * max(0.35, G.structure.w) * vesZone, 0.18, 0.15, 6.28, s + 29u);
        float vesPit = clamp(max(ves1.x, ves2.x * 0.80), 0.0, 1.0) * max(0.45, G.structure.w);

        // Sparse jagged tectonic shear fissures (gated by ridged noise — real cliff fractures, NOT mud tiles!)
        float shear1 = smoothstep(0.86, 0.98, ridgedTile(fract(uv + w1 * 1.1), ivec2(2, 3), 4, s + 20u)) * max(0.55, G.structure.z);
        float shear2 = smoothstep(0.84, 0.97, 1.0 - rdg1) * 0.70;
        float crev   = clamp(max(shear1, shear2), 0.0, 1.0);
        float cliffH = clamp(0.38 * rdg1 + 0.26 * rdg2 + 0.22 * vFacet.w + 0.14 * rdg3, 0.0, 1.0);
        float rustPatch = smoothstep(0.52, 0.86, fbmTile(fract(uv + w1 * 0.5), ivec2(3, 4), 4, s + 30u));
        float ashDust   = smoothstep(0.56, 0.88, fbmTile(fract(uv - w1 * 0.6), ivec2(4, 3), 3, s + 34u)) * (1.0 - cliffH * 0.6);

        vec3 rock = mix(cA * 0.66, cB * 1.24, clamp(rdg1 * 0.45 + vFacet.z * 0.30 + fine * 0.25, 0.0, 1.0));
        rock = mix(rock, rock * vec3(1.34, 0.92, 0.72), rustPatch * 0.52); // Weathered iron-oxide basalt patina!
        rock = mix(rock, mix(cB, vec3(0.54, 0.52, 0.48), 0.55), ashDust * 0.45); // Pale volcanic ash pockets!
        rock *= (0.64 + 0.62 * cliffH);
        rock = mix(rock, cC * 0.26, crev * 0.80);
        rock *= (1.0 - 0.64 * vesPit);
        albedo = rock + (bn1 - 0.5) * 0.016;

        height = clamp(0.12 + 0.34 * rdg1 + 0.24 * rdg2 + 0.18 * vFacet.w + 0.10 * rdg3 + 0.06 * fine
                       - 0.46 * shear1 - 0.24 * shear2 - 0.38 * vesPit, 0.0, 1.0);
        rough = clamp(roughBase + 0.20 * crev + 0.18 * vesPit - 0.14 * rdg1 + 0.10 * ashDust + (bn2 - 0.5) * 0.04, 0.22, 0.97);
        met = metBase;
        nStr *= 1.85;
    } else if (G.family == 2u) {
        // MFAM_ROCK_STRATIFIED: Sculpted Canyon-Wall Navajo Sandstone & Cleft Banded Slate!
        //   ZERO straight horizontal stripes AND ZERO mud-crack Voronoi nets!
        //   Built from heavily domain-warped pinching 2D sedimentary rock lenses, diagonal Zion
        //   cross-bedding wedges, jagged spalled cliff overhangs, vertical dark desert-varnish streaks
        //   and rich mineralogical color variation across both X and Y!
        vec2 wBig = vec2(fbmTile(uv, ivec2(2, 2), 4, s + 31u) - 0.5,
                         fbmTile(uv, ivec2(2, 2), 4, s + 32u) - 0.5) * 0.30;
        vec2 wMed = vec2(fbmTile(fract(uv + wBig * 0.5), ivec2(5, 5), 4, s + 33u) - 0.5,
                         fbmTile(fract(uv + wBig * 0.5), ivec2(5, 5), 4, s + 39u) - 0.5) * 0.11;
        vec2 wuv  = fract(uv + wBig + wMed);

        // Organic rugged cliff spall & chiseled rock relief (NO polygon tile outlines!)
        float spall1 = ridgedTile(wuv, ivec2(3, 5), 5, s + 37u);
        float spall2 = ridgedTile(fract(uv - wBig * 0.55 + wMed), ivec2(7, 9), 4, s + 34u);
        float sandGrit = fbmTile(uv, ivec2(48, 48), 3, s + 40u);

        // Non-periodic pinching 2D sedimentary lenses + diagonal Zion aeolian cross-bedding!
        float dipField = (fbmTile(uv, ivec2(2, 2), 3, s + 41u) - 0.5) * 0.45;
        float yLocal   = fract(uv.y + wBig.y * 0.95 + wMed.y * 0.65 + uv.x * dipField * 0.35);
        int nBeds = max(5, int(round(G.structure.x * 1.25)));
        float strata2D = fbmTile(vec2(fract(uv.x + wBig.x * 0.85), yLocal), ivec2(3, nBeds), 4, s + 35u);
        float crossLam = ridgedTile(vec2(fract(uv.x * 1.2 + yLocal * 0.65 + wMed.x), yLocal), ivec2(3, nBeds * 2), 4, s + 38u);

        // Discontinuous weathered sandstone rock ledges (chip & pinch organically across X!)
        float bedQuant = floor(strata2D * 3.5) / 3.5;
        float bedFrac  = fract(strata2D * 3.5);
        float parting  = exp(-pow(min(bedFrac, 1.0 - bedFrac) / 0.048, 2.0)) * smoothstep(0.32, 0.82, spall1);
        float ledgeH   = smoothstep(0.05, 0.32, bedFrac) * (0.35 + 0.65 * bedQuant);

        // Sparse vertical tectonic joint fractures (ONLY 1-2 jagged vertical clefts, NOT a Voronoi tile grid!)
        float vertJoint = smoothstep(0.87, 0.985, ridgedTile(vec2(fract(uv.x + wBig.x * 0.5), uv.y * 0.5), ivec2(3, 2), 4, s + 45u))
                        * smoothstep(0.35, 0.78, fbmTile(uv, ivec2(3, 3), 3, s + 46u)) * max(0.55, G.structure.z);

        // Iconic vertical dark manganese desert-varnish rainwater streaks & pale mineral pockets!
        float varnish = smoothstep(0.50, 0.84, fbmTile(vec2(fract(uv.x + wMed.x * 0.6), uv.y * 0.35), ivec2(12, 2), 4, s + 42u))
                      * smoothstep(0.24, 0.78, fbmTile(uv, ivec2(3, 3), 3, s + 43u));
        float bleach  = smoothstep(0.56, 0.86, fbmTile(fract(uv - wBig * 0.6), ivec2(4, 3), 4, s + 44u));
        float ochrePatch = smoothstep(0.48, 0.84, fbmTile(fract(uv + wBig * 0.7), ivec2(3, 4), 3, s + 47u));

        // Rich multi-mineral canyon palette across BOTH horizontal & vertical axes!
        vec3 bedCol = mix(cB * 0.74, cA * 1.18, clamp(0.16 + 0.44 * bedQuant + 0.24 * strata2D + 0.16 * spall1, 0.0, 1.0));
        bedCol = mix(bedCol, cC * 1.10, smoothstep(0.48, 0.86, crossLam * 0.55 + ochrePatch * 0.45) * 0.54);
        bedCol = mix(bedCol, mix(cA, vec3(0.86, 0.78, 0.64), 0.50), bleach * 0.48);
        bedCol = mix(bedCol, cB * 0.30, varnish * 0.62); // Dark vertical manganese desert varnish!
        bedCol *= (0.68 + 0.54 * (0.58 * spall1 + 0.42 * spall2)) * (0.90 + 0.20 * sandGrit);
        bedCol *= (1.0 - 0.52 * vertJoint - 0.42 * parting);
        albedo = bedCol + (bn1 - 0.5) * 0.020;

        height = clamp(0.10 + 0.32 * spall1 + 0.24 * ledgeH + 0.18 * spall2 + 0.10 * crossLam + 0.06 * sandGrit
                       - 0.46 * vertJoint - 0.32 * parting, 0.0, 1.0);
        rough = clamp(roughBase + 0.18 * vertJoint + 0.14 * parting - 0.14 * varnish - 0.08 * spall1 + (bn2 - 0.5) * 0.04, 0.34, 0.98);
        met = mix(metBase, metVein, smoothstep(0.82, 0.96, crossLam) * 0.35);
        nStr *= 1.65;
    } else if (G.family == 3u) {
        // MFAM_MINERAL_ORE: High-Contrast Fractured Host Rock Cut by Asymmetric Hydrothermal Ore Lodes!
        //   Clean dark fractured rock slabs contrasted against bold diagonal mineral/quartz veins (not uniform web!)
        vec2 w1 = vec2(fbmTile(uv, ivec2(3, 3), 4, s + 43u) - 0.5,
                       fbmTile(uv, ivec2(3, 3), 4, s + 44u) - 0.5) * 0.22;
        vec2 wuv = fract(uv + w1);
        vec4 vHost = voronoiExactTile(wuv, ivec2(4, 4), s + 41u);
        float hostRdg = ridgedTile(wuv, ivec2(5, 5), 4, s + 47u);
        float fineR   = fbmTile(uv, ivec2(40, 40), 3, s + 48u);

        // Directional diagonal hydrothermal fracture corridor (creates bold thick main lode + clean rock islands!)
        float corridor = smoothstep(0.28, 0.74, fbmTile(fract(uv + w1 * 0.9), ivec2(2, 3), 4, s + 49u));
        int vf = max(2, int(round(G.veins.x * 0.75)));
        vec2 diagUV = fract(vec2(wuv.x + wuv.y * 0.55, wuv.y - wuv.x * 0.35));
        float vPath1 = ridgedTile(diagUV, ivec2(vf, vf), 4, s + 45u);
        float vPath2 = ridgedTile(fract(uv - w1 * 0.7), ivec2(vf * 2, vf * 2), 3, s + 46u);
        float thr    = 0.80 - clamp(G.veins.z, 0.15, 0.65) * 0.20;
        float mainLode = smoothstep(thr, 0.94, vPath1) * (0.35 + 0.65 * corridor);
        float subVein  = smoothstep(thr + 0.08, 0.97, vPath2) * 0.72 * corridor;
        float oreVein  = clamp(max(mainLode, subVein), 0.0, 1.0);
        float selvage  = smoothstep(thr - 0.14, thr + 0.02, vPath1) * (1.0 - oreVein) * corridor;

        vec4 vCry = voronoiExactTile(uv, ivec2(20, 20), s + 42u);
        float ore = clamp(oreVein, 0.0, 1.0);

        vec3 hostCol = mix(cA * 0.76, cB * 1.12, clamp(vHost.z * 0.48 + hostRdg * 0.36 + fineR * 0.16, 0.0, 1.0)) * (0.72 + 0.44 * vHost.w);
        hostCol = mix(hostCol, hostCol * 0.42, selvage * 0.80);
        vec3 oreCol  = cC * (0.62 + 0.78 * vCry.w);
        albedo = mix(hostCol, oreCol, ore) + (bn1 - 0.5) * 0.020;

        height = clamp(mix(0.18 + 0.34 * hostRdg + 0.22 * vHost.w + 0.06 * fineR,
                           0.62 + 0.38 * vCry.w, ore), 0.0, 1.0);
        rough  = clamp(mix(roughBase, 0.10 + 0.18 * (1.0 - vCry.w), ore) + (bn2 - 0.5) * 0.04, 0.08, 0.96);
        met    = mix(metBase, metVein, ore);
        if ((G.flags & 1u) != 0u) emissive = ore * G.colC.w;
        nStr *= 1.35;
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
        // MFAM_SOIL_RIPPLED: Bifurcating Non-Periodic Aeolian Sahara Sand / Volcanic Tephra!
        //   ZERO straight horizontal sine tracks! Uses complex-phasor Gabor/Phacelle wavelets with
        //   swirling wind-flow angle, sweeping smooth slip-faces, rich heavy-mineral trough streaks
        //   & clustered wind-lag grit/cinder deflation hollows!
        vec2 windWarp = vec2(fbmTile(uv, ivec2(2, 2), 4, s + 71u) - 0.5,
                             fbmTile(uv, ivec2(2, 2), 4, s + 74u) - 0.5) * 0.22;
        vec2 ruv = fract(uv + windWarp);
        // Sweeping wind-flow direction curve (±55 deg across the tile!)
        float flowAng = (fbmTile(uv, ivec2(2, 2), 3, s + 77u) - 0.5) * 1.65 + 0.24;

        // Primary bifurcating wind-ripples + secondary finer oblique cross-ripples!
        float cyc = clamp(G.structure.x * 0.22, 1.25, 2.20);
        vec2 rip1 = aeolianRipplesTile(ruv, ivec2(3, 4), cyc, flowAng, s + 70u);
        vec2 rip2 = aeolianRipplesTile(fract(uv - windWarp * 0.6), ivec2(5, 6), cyc * 1.45, flowAng + 0.42, s + 78u);
        // Smooth leeward slip-face patches where wind-blown sand drifts partly bury ripples!
        float driftSheet = smoothstep(0.18, 0.84, fbmTile(uv, ivec2(2, 3), 4, s + 79u));
        float macroUndul = fbmTile(fract(uv + windWarp * 0.4), ivec2(2, 2), 4, s + 80u);
        float crest = mix(rip1.x, rip2.x, 0.34 * (1.0 - rip1.y)) * (0.34 + 0.66 * driftSheet)
                    + (1.0 - driftSheet) * (0.28 + 0.24 * macroUndul);

        // Multi-scale silica/volcanic grain texture + wind-sorted heavy-mineral trough streaks & glints!
        float sandGrain1   = gradNoiseTile(uv, ivec2(84, 84), s + 73u);
        float sandGrain2   = gradNoiseTile(uv, ivec2(170, 170), s + 76u);
        float mineralDrift = fbmTile(fract(uv + windWarp * 0.75), ivec2(3, 5), 4, s + 81u);
        float darkStreak   = smoothstep(0.56, 0.88, fbmTile(fract(uv - windWarp * 0.5), ivec2(4, 3), 4, s + 82u));
        float glint        = step(0.950, gradNoiseTile(uv, ivec2(148, 148), s + 75u));

        // Clustered wind-lag gravel / volcanic scoria lapilli accumulating inside deflation hollows & troughs!
        float lagZone = smoothstep(0.32, 0.78, fbmTile(uv, ivec2(3, 3), 3, s + 85u));
        float pebProb = clamp(0.14 + (G.structure.w - 0.10) * 0.55, 0.12, 0.54) * (0.35 + 0.65 * lagZone);
        vec4 peb1 = scatterShapesTile(uv, ivec2(16, 16), pebProb * 0.65, 0.22, 0.16, 6.28, s + 72u);
        vec4 peb2 = scatterShapesTile(uv, ivec2(30, 30), pebProb, 0.18, 0.14, 6.28, s + 86u);
        float pebM = max(peb1.y, peb2.y * 0.88) * smoothstep(0.76, 0.16, crest);
        float pebH = max(peb1.x, peb2.x * 0.72);
        float pebId = (peb1.x >= peb2.x * 0.7) ? peb1.z : peb2.z;

        // Rich aeolian mineral sand palette: warm sun-lit golden/pale crests, deeper ochre/basalt troughs & wind-drifts!
        vec3 sandCol = mix(cB * 0.78, cA * 1.12, clamp(0.14 + 0.48 * crest + 0.22 * mineralDrift + 0.16 * macroUndul, 0.0, 1.0));
        sandCol = mix(sandCol, cC * 0.66, darkStreak * 0.32 * (1.0 - 0.45 * crest));
        sandCol *= (0.92 + 0.14 * sandGrain1 + 0.07 * sandGrain2);
        vec3 pebCol  = mix(cC * 0.44, cA * 0.92, pebId);
        albedo = mix(sandCol, pebCol, pebM) + vec3(0.09) * glint * (1.0 - pebM) + (bn1 - 0.5) * 0.014;
        height = clamp(0.18 + 0.44 * crest + 0.20 * macroUndul + 0.08 * sandGrain1 + 0.04 * sandGrain2 + 0.24 * pebH * pebM, 0.0, 1.0);
        rough  = clamp(roughBase - 0.10 * crest - 0.20 * pebM - 0.38 * glint + 0.08 * darkStreak + (bn2 - 0.5) * 0.04, 0.26, 0.96);
        nStr *= 1.12;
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
            // Deeply Fissured Hierarchical Plated Oak / Sequoia / Banyan Bark + Lichen Crusts & Moss!
            float warpX = (fbmTile(uv, ivec2(3, 4), 4, s + 91u) - 0.5) * max(0.10, G.structure.y * 1.15);
            float warpY = (fbmTile(uv, ivec2(4, 3), 3, s + 97u) - 0.5) * 0.04;
            vec2 buv = fract(uv + vec2(warpX, warpY));
            vec4 vFurrow = voronoiExactTile(buv, ivec2(max(7, int(round(G.scales.x * 0.82))), 3), s + 92u);
            vec4 vPlate  = voronoiExactTile(fract(buv + vec2(0.17, 0.31)), ivec2(max(12, int(round(G.scales.x * 1.45))), 6), s + 98u);
            float fiber1 = ridgedTile(buv, ivec2(28, 5), 3, s + 93u);
            float fiber2 = fbmTile(buv, ivec2(54, 14), 3, s + 96u);
            float crossCrk = smoothstep(0.74, 0.92, ridgedTile(buv, ivec2(6, 20), 3, s + 95u)) * 0.55;

            float fiss  = (1.0 - smoothstep(0.010, 0.125, vFurrow.y)) * G.structure.z;
            float subF  = (1.0 - smoothstep(0.008, 0.075, vPlate.y)) * 0.42 * G.structure.z;
            float plate = smoothstep(0.03, 0.18, vFurrow.y);
            float plateVar = 0.65 + 0.35 * vPlate.z;
            float hPl = clamp(0.08 + 0.44 * plate * (0.48 + 0.32 * vFurrow.w + 0.20 * vPlate.w) * plateVar
                              + 0.24 * fiber1 + 0.12 * fiber2 - 0.42 * fiss - 0.18 * subF - 0.18 * crossCrk * plate, 0.0, 1.0);

            // Velvety moss tucked in deep moist fissures + pale crustose lichen flecks on weathered convex plates!
            float moss = smoothstep(0.56 - G.micro.y * 0.34, 0.78 - G.micro.y * 0.24, fbmTile(uv, ivec2(6, 6), 3, s + 94u))
                       * smoothstep(0.54, 0.18, hPl);
            float lichenN = fbmTile(uv, ivec2(10, 10), 4, s + 99u);
            float lichen  = smoothstep(0.73, 0.85, lichenN) * smoothstep(0.45, 0.72, hPl) * (1.0 - moss);

            vec3 plateCol = mix(cA * 0.68, cA * 1.28, clamp(fiber1 * 0.42 + vPlate.z * 0.30 + vFurrow.w * 0.16 + fiber2 * 0.12, 0.0, 1.0));
            vec3 bark = mix(plateCol, cB * 0.52, clamp(fiss * 0.92 + subF * 0.52 + crossCrk * 0.48, 0.0, 0.96));
            bark = mix(bark, mix(vec3(0.56, 0.62, 0.50), cC, 0.30), lichen * 0.58);
            albedo = mix(bark, cC, moss * 0.85) + (bn1 - 0.5) * 0.020;
            height = hPl;
            rough  = clamp(roughBase + 0.16 * fiss + 0.08 * subF - 0.06 * fiber1 + (bn2 - 0.5) * 0.04, 0.58, 0.98);
            if ((G.flags & 1u) != 0u) emissive = moss * G.colC.w;
            nStr *= 1.22;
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
        // FFAM_BROADLEAF_SPRAY: SOTA 4 SpeedTree-Style 3-Level Bifurcating Woody Branch Cluster!
        //   Mode 0: 28-leaf multi-shoot oak/maple/birch branchlet + inter-leaf drop-shadow AO
        //   Mode 1: 26-leaflet compound pinnate acacia/locust/ash feather-twig
        //   Mode 2: 11-blade radiating palmate fan-spray (chestnut/exotic fan)
        //   Mode 3: 22-blade slender willow/olive/bamboo lance cascade
        int twigMode = int(mod(floor(F.layoutP.x + 0.5), 4.0));
        float twigX = (uv.x - 0.5) + 0.028 * sin(uv.y * 8.5 + float(F.seed));
        float dTwig = max(abs(twigX) - 0.011 * (1.25 - 0.78 * uv.y), max(0.02 - uv.y, uv.y - 0.90));
        // 4 curved bifurcating secondary woody shoots (L1, R1, L2, R2) + visible woody knots!
        vec2 pL1 = vec2((uv.x - 0.49) * 0.78 + (uv.y - 0.18) * 0.62, -(uv.x - 0.49) * 0.62 + (uv.y - 0.18) * 0.78);
        vec2 pR1 = vec2((uv.x - 0.51) * 0.78 - (uv.y - 0.22) * 0.62,  (uv.x - 0.51) * 0.62 + (uv.y - 0.22) * 0.78);
        vec2 pL2 = vec2((uv.x - 0.49) * 0.86 + (uv.y - 0.44) * 0.51, -(uv.x - 0.49) * 0.51 + (uv.y - 0.44) * 0.86);
        vec2 pR2 = vec2((uv.x - 0.51) * 0.86 - (uv.y - 0.48) * 0.51,  (uv.x - 0.51) * 0.51 + (uv.y - 0.48) * 0.86);
        float dS1 = min(max(abs(pL1.x) - 0.0075 * (1.0 - pL1.y), max(-pL1.y, pL1.y - 0.38)),
                        max(abs(pR1.x) - 0.0075 * (1.0 - pR1.y), max(-pR1.y, pR1.y - 0.38)));
        float dS2 = min(max(abs(pL2.x) - 0.0060 * (1.0 - pL2.y), max(-pL2.y, pL2.y - 0.30)),
                        max(abs(pR2.x) - 0.0060 * (1.0 - pR2.y), max(-pR2.y, pR2.y - 0.30)));
        float dWood = (twigMode == 2) ? max(abs(twigX) - 0.012, max(0.02 - uv.y, uv.y - 0.44))
                                      : min(dTwig, min(dS1, dS2));
        float bestA = 1.0 - smoothstep(-0.006, 0.006, dWood);
        float bestH = bestA * 0.38;
        float bestT = 0.05;
        vec3  bestC = mix(vec3(0.20, 0.14, 0.09), cBase * 0.38, 0.24) * (0.85 + 0.30 * bioN);
        float bestR = 0.82;

        int nLeaves = (twigMode == 0) ? 28 : ((twigMode == 1) ? 24 : ((twigMode == 2) ? 11 : 22));
        const vec4 kPos0[28] = vec4[28](
            // Outer lower & side shoots (back layer -> shadowed slightly by upper leaves!)
            vec4(0.24, 0.34, -1.18, 0.21), vec4(0.76, 0.36,  1.16, 0.21),
            vec4(0.18, 0.48, -0.84, 0.22), vec4(0.82, 0.50,  0.82, 0.22),
            vec4(0.28, 0.22, -1.42, 0.19), vec4(0.72, 0.24,  1.40, 0.19),
            vec4(0.36, 0.28, -0.96, 0.22), vec4(0.64, 0.30,  0.94, 0.22),
            vec4(0.22, 0.62, -0.52, 0.21), vec4(0.78, 0.64,  0.50, 0.21),
            // Mid bifurcated shoot sprays
            vec4(0.34, 0.44, -0.68, 0.23), vec4(0.66, 0.46,  0.66, 0.23),
            vec4(0.45, 0.38, -1.02, 0.22), vec4(0.55, 0.40,  1.00, 0.22),
            vec4(0.30, 0.56, -0.38, 0.22), vec4(0.70, 0.58,  0.36, 0.22),
            vec4(0.44, 0.54, -0.78, 0.23), vec4(0.56, 0.56,  0.76, 0.23),
            vec4(0.34, 0.70, -0.44, 0.21), vec4(0.66, 0.72,  0.42, 0.21),
            // Upper sunlit terminal shoot crown (foreground layer!)
            vec4(0.46, 0.68, -0.58, 0.22), vec4(0.54, 0.69,  0.56, 0.22),
            vec4(0.40, 0.78, -0.32, 0.20), vec4(0.60, 0.79,  0.30, 0.20),
            vec4(0.47, 0.80, -0.22, 0.20), vec4(0.53, 0.81,  0.20, 0.20),
            vec4(0.50, 0.84,  0.02, 0.21), vec4(0.50, 0.58,  0.06, 0.20)
        );
        for (int i = 0; i < 28; ++i) {
            if (i >= nLeaves) break;
            vec2 org;
            float ang, scl, asp = F.shape.x, lobes = F.shape.w;
            if (twigMode == 0) {
                org = kPos0[i].xy;
                ang = kPos0[i].z * clamp(F.layoutP.y, 0.76, 1.15);
                scl = kPos0[i].w;
            } else if (twigMode == 1) {
                // Compound pinnate acacia/locust leaflets along central + 2 diverging side petioles!
                int shoot = i / 8;
                int k = i % 8;
                float t = (float(k / 2) + 0.30) / 4.2;
                float side = (k % 2 == 0) ? -1.0 : 1.0;
                if (shoot == 0) {
                    org = vec2(0.50 + side * 0.02, 0.30 + t * 0.58);
                    ang = side * (0.98 - 0.36 * t);
                } else {
                    float sgn = (shoot == 1) ? -1.0 : 1.0;
                    org = vec2(0.50 + sgn * (0.07 + t * 0.32), 0.18 + t * 0.44);
                    ang = sgn * 0.54 + side * 0.86;
                }
                scl = 0.19 * (1.0 - 0.22 * t);
                asp = clamp(F.shape.x * 0.58, 0.16, 0.34);
                lobes = 1.0;
            } else if (twigMode == 2) {
                // Palmate radiating fan of 11 deeply veined blades!
                float fr = (float(i) / 10.0) - 0.5;
                org = vec2(0.50 + fr * 0.08, 0.40 - abs(fr) * 0.06);
                ang = fr * 2.65;
                scl = 0.44 * (1.0 - 0.36 * abs(fr));
                asp = clamp(F.shape.x * 0.48, 0.15, 0.30);
                lobes = 1.0;
            } else {
                // Graceful weeping narrow willow / bamboo lance cascade!
                float fr = float(i) / 21.0;
                float side = (i % 2 == 0) ? -1.0 : 1.0;
                org = vec2(0.50 + side * (0.03 + 0.16 * sin(fr * 3.14159)), 0.10 + 0.78 * fr);
                ang = side * (0.44 + 0.58 * (1.0 - fr));
                scl = 0.34 * (0.82 + 0.28 * sin(fr * 3.14159));
                asp = clamp(F.shape.x * 0.35, 0.11, 0.22);
                lobes = 1.0;
            }
            float jitterA = (hash12(vec2(float(i), 1.0), F.seed) - 0.5) * 0.28;
            ang += jitterA;
            scl *= (0.84 + 0.32 * hash12(vec2(float(i), 2.0), F.seed));
            vec2 d = (uv - org) / scl;
            float ca = cos(ang), sa = sin(ang);
            vec2 lp = vec2(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
            vec4 lf = evalParamLeaf(lp, float(i) * 0.19 + 0.11, asp, F.shape.y, F.shape.z, lobes);
            // Soft inter-leaf drop-shadow AO cast onto underlying leaves & woody branchlets!
            vec4 lfSh = evalParamLeaf(lp + vec2(0.05, 0.06), float(i) * 0.19 + 0.11, asp, F.shape.y, F.shape.z, lobes);
            if (lfSh.x > 0.05 && lf.x < 0.5) {
                bestC *= (1.0 - 0.28 * lfSh.x * bestA);
            }
            if (lf.x > 0.02) {
                float layerDepth = float(i) / float(nLeaves);
                float bl = clamp(lf.x, 0.0, 1.0);
                float leafVar = hash12(vec2(float(i), 3.0), F.seed);
                float warmFleck = smoothstep(0.84, 0.96, leafVar);
                // Natural SpeedTree-style per-leaf age/sunlight variation (deep inner AO -> bright sunlit outer tips!)
                vec3 lc = mix(cBase * (0.76 + 0.24 * layerDepth), cTip * 1.08,
                              clamp(lf.w * 0.52 + bioN * 0.20 + layerDepth * 0.24 + leafVar * 0.18, 0.0, 1.0));
                lc = mix(lc, lc * vec3(1.24, 1.04, 0.68), warmFleck * 0.65); // Occasional sun-kissed ochre leaf!
                lc *= (0.80 + 0.34 * leafVar);
                lc = mix(lc, cVein, smoothstep(0.45, 0.85, lf.y) * 0.46);
                bestC = mix(bestC, lc, bl);
                bestH = mix(bestH, lf.y * (0.72 + 0.28 * layerDepth), bl);
                bestT = mix(bestT, lf.z, bl);
                bestR = mix(bestR, F.surface.x + 0.16 * (1.0 - lf.y), bl);
                bestA = max(bestA, lf.x);
            }
        }
        albedo = mix(mix(cBase, cTip, 0.38), bestC, smoothstep(0.05, 0.45, bestA)) + (bn1 - 0.5) * 0.022;
        height = bestH; rough = bestR; alpha = bestA; transOrEmiss = bestT;

    } else if (F.family == 1u) {
        // FFAM_CONIFER_NEEDLES: Organic Asymmetric 9-Shoot Evergreen Pine/Redwood Bough
        //   with fine slender layered needles, deep inner shoot AO, and fresh sunlit shoot tips!
        float bestA = 0.0, bestH = 0.22;
        vec3 bestC = vec3(0.24, 0.16, 0.10);

        const vec4 kTwigs[9] = vec4[9](
            vec4(0.50, 0.03,  0.03, 0.88),
            vec4(0.49, 0.12, -0.78, 0.62),
            vec4(0.52, 0.15,  0.72, 0.65),
            vec4(0.48, 0.30, -0.56, 0.58),
            vec4(0.51, 0.34,  0.60, 0.56),
            vec4(0.49, 0.50, -0.44, 0.46),
            vec4(0.52, 0.52,  0.46, 0.44),
            vec4(0.32, 0.34, -0.26, 0.42),
            vec4(0.68, 0.36,  0.28, 0.42)
        );
        for (int tw = 0; tw < 9; ++tw) {
            float jA = (hash12(vec2(float(tw), 5.0), F.seed) - 0.5) * 0.20;
            float jL = 0.88 + 0.22 * hash12(vec2(float(tw), 6.0), F.seed);
            vec2 o = kTwigs[tw].xy;
            float a = kTwigs[tw].z + jA;
            float L = kTwigs[tw].w * jL;
            vec2 d = (uv - o) / L;
            float ca = cos(a), sa = sin(a);
            vec2 tp = vec2(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
            // Natural slight organic bow along each woody shoot
            tp.x += 0.035 * sin(tp.y * 4.2 + float(tw) * 1.7);
            float dt = max(abs(tp.x) - 0.015 * (1.15 - 0.65 * clamp(tp.y, 0.0, 1.0)), max(-tp.y, tp.y - 0.92));
            float ta = 1.0 - smoothstep(-0.010, 0.010, dt);
            if (ta > bestA) { bestC = vec3(0.26, 0.17, 0.10) * (0.85 + 0.30 * bioN); bestH = 0.38; bestA = ta; }

            if (tp.y > -0.04 && tp.y < 1.06 && abs(tp.x) < 0.44) {
                const float kPairs = 22.0;
                float yScaled = tp.y * kPairs;
                int baseI = int(floor(yScaled));
                for (int di = -2; di <= 2; ++di) {
                    int idx = baseI + di;
                    if (idx < 0 || idx > 22) continue;
                    float fy = (float(idx) + 0.42) / kPairs;
                    float env = 0.48 + 0.52 * sin(clamp(fy, 0.0, 1.0) * 2.75 + 0.25);
                    float nLen = 0.34 * env * (0.82 + 0.34 * hash12(vec2(float(idx), float(tw)), F.seed));
                    for (int side = -1; side <= 1; side += 2) {
                        float j = (hash12(vec2(float(idx + tw * 23), float(side + 2)), F.seed) - 0.5) * 0.36;
                        float na = float(side) * (0.42 + 0.40 * (1.0 - fy) + j);
                        vec2 nd = (tp - vec2(0.0, fy)) / max(nLen, 0.07);
                        float cn = cos(na), sn = sin(na);
                        vec2 np = vec2(cn * nd.x - sn * nd.y, sn * nd.x + cn * nd.y);
                        // Gentle natural needle curve + crisp slender needle taper!
                        np.x += 0.07 * np.y * np.y * float(side);
                        float nt = clamp(np.y, 0.0, 1.0);
                        float hw = 0.115 * (1.0 - 0.78 * nt);
                        float dn = max(abs(np.x) - hw, max(-np.y, np.y - 1.0));
                        float aN = 1.0 - smoothstep(-0.024, 0.024, dn);
                        if (aN > bestA * 0.72) {
                            float nVar = hash12(vec2(float(idx), float(tw * 5 + side)), F.seed);
                            float shootAO = 0.62 + 0.38 * smoothstep(0.05, 0.82, nt) * (0.68 + 0.32 * fy);
                            vec3 nc = mix(cBase * 0.76, cTip * 1.08, clamp(pow(nt, 0.85) * 0.68 + fy * 0.20 + nVar * 0.20, 0.0, 1.0));
                            nc *= shootAO * (0.82 + 0.34 * nVar);
                            bestC = mix(bestC, nc, aN);
                            bestH = mix(bestH, 0.34 + 0.58 * (1.0 - abs(np.x) / max(hw, 0.01)) * (0.7 + 0.3 * nt), aN);
                            bestA = max(bestA, aN);
                        }
                    }
                }
            }
        }
        albedo = mix(mix(cBase, cTip, 0.36), bestC, smoothstep(0.05, 0.42, bestA)) + (bn1 - 0.5) * 0.022;
        height = bestH; rough = F.surface.x; alpha = bestA; transOrEmiss = F.colTip.w * 0.82;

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
                float ang = float(side) * (1.14 - 0.38 * fy);
                vec2 d = (uv - vec2(ox, fy)) / max(len, 0.08);
                float ca = cos(ang), sa = sin(ang);
                vec2 lp = vec2(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
                // Natural arching droop along each fern pinna + delicate compound sub-pinnule serration!
                lp.x += 0.08 * lp.y * lp.y * float(side);
                float t = clamp(lp.y, 0.0, 1.0);
                float subLobe = 0.78 + 0.26 * pow(max(0.0, sin(t * 28.0)), 0.75);
                float hw = 0.155 * sin(pow(t, 0.65) * 3.14159) * (1.0 - 0.20 * t) * subLobe;
                float dl = max(abs(lp.x) - hw, max(-lp.y, lp.y - 1.0));
                float la = 1.0 - smoothstep(-0.014, 0.014, dl);
                if (la > bestA * 0.75) {
                    float rib = exp(-pow(lp.x / 0.022, 2.0));
                    float pinnaAO = 0.72 + 0.28 * smoothstep(0.05, 0.65, t);
                    vec3 lc = mix(cBase * 0.85, cTip * 1.06, clamp(t * 0.72 + bioN * 0.24, 0.0, 1.0)) * pinnaAO;
                    lc = mix(lc, cVein, rib * 0.48);
                    bestC = mix(bestC, lc, la);
                    bestH = mix(bestH, 0.28 + 0.54 * rib + 0.12 * subLobe, la);
                    bestA = max(bestA, la);
                }
            }
        }
        albedo = mix(mix(cBase, cTip, 0.45), bestC, smoothstep(0.05, 0.45, bestA)) + (bn1 - 0.5) * 0.02;
        height = bestH; rough = F.surface.x; alpha = bestA; transOrEmiss = F.colTip.w;

    } else if (F.family == 3u) {
        // FFAM_FLOWER_BLOSSOM: Organic Layered Double-Ring Ruffled Petals + Delicate Veins + Golden Pollen Stamen!
        vec2 p = (uv - 0.5) * 2.0; // [-1, 1]
        float r = length(p);
        float a = atan(p.y, p.x) + F.layoutP.y;
        float nP = max(4.0, round(F.layoutP.x));
        float rCore = clamp(F.layoutP.w, 0.08, 0.26);

        // Always render 2 staggered natural petal rings with per-petal organic length/ruffle asymmetry!
        float petalA = 0.0, petalH = 0.0, petalGrad = 0.0, petalVein = 0.0, petalShade = 1.0;
        for (int ring = 0; ring < 2; ++ring) {
            float phase = float(ring) * (3.14159265 / nP) + 0.12 * float(ring);
            float sector = 6.2831853 / nP;
            float aShifted = a + phase + 6.2831853;
            float pIdx = floor(aShifted / sector);
            float pRnd = hash12(vec2(pIdx, float(ring) * 7.0 + 3.0), F.seed);
            float angCell = mod(aShifted, sector) - sector * 0.5 + (pRnd - 0.5) * 0.08;
            float scaleR = ((ring == 0) ? 0.94 : 0.74) * (0.90 + 0.16 * pRnd);
            // Gentle wavy petal ruffle along the outer rim
            float ruffle = 0.038 * sin(angCell * nP * 3.5 + pRnd * 6.28) * smoothstep(0.45, 0.95, r / max(scaleR, 0.1));
            float halfSector = (sector * 0.5) * clamp(F.shape.x * 1.42, 0.42, 1.12);
            float rn = clamp((r - rCore * 0.48) / max(scaleR - rCore * 0.48, 0.1), 0.0, 1.18);
            float wProf = sin(pow(clamp(rn, 0.0, 1.0), clamp(F.shape.z, 0.35, 1.25)) * 3.14159265);
            float notch = F.shape.y * exp(-pow(angCell / max(halfSector * 0.28, 0.04), 2.0)) * smoothstep(0.62, 1.0, rn);
            float maxR = scaleR + ruffle - notch;
            float dAng = abs(angCell) - halfSector * wProf;
            float dRad = max(rCore * 0.36 - r, r - maxR);
            float pa = (1.0 - smoothstep(-0.024, 0.024, dAng)) * (1.0 - smoothstep(-0.024, 0.024, dRad));
            if (pa > 0.05 && (ring == 1 || petalA < 0.5)) {
                // Fine curved radiating translucent petal venation + delicate petal cupping!
                float vCoord = (angCell / max(halfSector * max(wProf, 0.15), 0.05)) * 5.0;
                float fineVein = 0.5 + 0.5 * cos(vCoord * 3.14159 + rn * 2.2);
                float midCrease = exp(-pow(angCell / max(halfSector * 0.12, 0.02), 2.0));
                float cupH = 0.30 + 0.34 * sin(clamp(rn, 0.0, 1.0) * 3.14159) + 0.16 * fineVein - 0.08 * midCrease + float(ring) * 0.16;
                float ringAO = (ring == 0) ? (0.76 + 0.24 * smoothstep(0.35, 0.85, rn)) : (0.86 + 0.14 * smoothstep(0.15, 0.70, rn));
                float bl = clamp(pa, 0.0, 1.0);
                petalA = max(petalA, pa);
                petalH = mix(petalH, cupH, bl);
                petalGrad = mix(petalGrad, clamp(rn, 0.0, 1.0), bl);
                petalVein = mix(petalVein, fineVein * 0.72 + midCrease * 0.28, bl);
                petalShade = mix(petalShade, ringAO * (0.90 + 0.18 * pRnd), bl);
            }
        }
        // Rich textured pollen disk + delicate radiating golden stamen filaments
        float coreA = 1.0 - smoothstep(rCore - 0.022, rCore + 0.022, r);
        float fibStipple = 0.5 + 0.5 * sin(r * 78.0 + a * 5.0) * cos(a * 13.0 - r * 36.0);
        float stamenRay = smoothstep(0.75, 0.96, cos(a * 18.0 + sin(r * 16.0)))
                        * smoothstep(rCore * 0.85, rCore * 1.15, r) * (1.0 - smoothstep(rCore * 1.25, rCore * 1.68, r));
        vec3 petalCol = mix(cBase, cTip, smoothstep(0.12, 0.92, petalGrad));
        // Soft luminous nectar throat near flower center
        petalCol = mix(mix(cVein, cBase * 0.72, 0.40), petalCol, smoothstep(0.0, 0.32, petalGrad));
        petalCol *= petalShade * (0.88 + 0.18 * petalVein);
        petalCol = mix(petalCol, cVein * 1.25, stamenRay * 0.75);
        vec3 coreCol = mix(cVein * 0.55, cVein * 1.32, smoothstep(0.18, 0.88, fibStipple)) * (0.72 + 0.35 * smoothstep(rCore, 0.0, r));

        alpha = max(petalA, coreA);
        vec3 col = mix(petalCol, coreCol, coreA);
        albedo = mix(cBase, col, smoothstep(0.05, 0.45, alpha)) + (bn1 - 0.5) * 0.02;
        height = mix(petalH, 0.74 + 0.24 * fibStipple, coreA);
        rough  = mix(F.surface.x, 0.68, coreA);
        transOrEmiss = ((F.flags & 1u) != 0u)
                     ? clamp(coreA * F.colVein.w + petalA * (1.0 - petalGrad) * 0.68 * F.colVein.w, 0.0, 1.0)
                     : clamp(mix(F.colTip.w, 0.14, coreA), 0.05, 0.95);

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
            // Organic cactus/agave skin: waxy glaucous ribs + raised fuzzy areole cushions + starburst spine tufts!
            float ribs = max(4.0, round(F.shape.x));
            float ribWave = 0.5 + 0.5 * cos(uv.x * 6.2831853 * ribs);
            vec2 cell = vec2(fract(uv.x * ribs) - 0.5, fract(uv.y * F.shape.z) - 0.5);
            float cr = length(cell);
            float ca = atan(cell.y, cell.x);
            float areole = (1.0 - smoothstep(0.035, 0.095, cr)) * F.surface.z;
            // Delicate radiating star-burst cactus spines emerging from each wool areole along the rib crest!
            float spineRays = pow(max(0.0, cos(ca * 7.0 + 0.6)), 10.0)
                            * smoothstep(0.03, 0.06, cr) * (1.0 - smoothstep(0.14, 0.28, cr)) * F.surface.z;
            float waxy = vnoise(uv * 16.0, F.seed + 77u);
            float speckles = vnoise(uv * 54.0, F.seed + 83u);
            vec3 body = mix(cBase * 0.84, cTip * 1.06, clamp(ribWave * 0.52 + waxy * 0.30 + speckles * 0.18, 0.0, 1.0));
            // Subtle dusty sage-blue waxy bloom tucked inside shaded rib valleys
            body = mix(body, body * vec3(0.88, 1.04, 1.08), (1.0 - ribWave) * waxy * 0.35);
            albedo = mix(body, cVein * 0.92, clamp(areole * 0.88 + spineRays * 0.72, 0.0, 1.0)) + (bn1 - 0.5) * 0.022;
            height = clamp(0.26 + 0.46 * ribWave + 0.26 * areole + 0.12 * spineRays, 0.0, 1.0);
            rough  = clamp(F.surface.x + 0.14 * waxy + 0.18 * areole - 0.10 * ribWave, 0.32, 0.94);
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
