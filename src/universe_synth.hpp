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
// GPU Compute Shader 1A: Unified Parametric Surface Material Synthesizer
//   Handles ALL 10 MaterialFamily archetypes continuously via MaterialGenomeGPU UBO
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

float valueNoiseTile(vec2 uv, ivec2 per, uint s) {
    vec2 g = uv * vec2(per);
    ivec2 i = ivec2(floor(g));
    vec2 f = fract(g);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash22p(i + ivec2(0,0), per, s).x;
    float b = hash22p(i + ivec2(1,0), per, s).x;
    float c = hash22p(i + ivec2(0,1), per, s).x;
    float d = hash22p(i + ivec2(1,1), per, s).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmTile(vec2 uv, ivec2 basePer, int oct, uint s) {
    float v = 0.0, a = 0.5, norm = 0.0;
    ivec2 per = max(basePer, ivec2(2));
    for (int o = 0; o < oct; ++o) {
        v += a * valueNoiseTile(uv, per, s + uint(o) * 19u);
        norm += a;
        per *= 2;
        a *= 0.5;
    }
    return v / max(norm, 1e-5);
}

// Tileable ridged multifractal fBM for sharp rock fractures, cliff strata, ice shear & bark fibers
float ridgedTile(vec2 uv, ivec2 basePer, int oct, uint s) {
    float v = 0.0, a = 0.5, norm = 0.0, w = 1.0;
    ivec2 per = max(basePer, ivec2(2));
    for (int o = 0; o < oct; ++o) {
        float n = 1.0 - abs(valueNoiseTile(uv, per, s + uint(o) * 31u) * 2.0 - 1.0);
        n = n * n * w;
        w = clamp(n * 1.7, 0.25, 1.0);
        v += a * n;
        norm += a;
        per *= 2;
        a *= 0.5;
    }
    return v / max(norm, 1e-5);
}

// Tileable Voronoi returning vec4(f1, f2-f1, cellId, facetSlope)
vec4 voronoiTile(vec2 uv, ivec2 per, uint s) {
    per = max(per, ivec2(2));
    vec2 g = uv * vec2(per);
    ivec2 ip = ivec2(floor(g));
    vec2 fp = fract(g);
    float d1 = 1e9, d2 = 1e9, cid = 0.0;
    vec2 bestD = vec2(0.0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            ivec2 cell = ip + ivec2(dx, dy);
            vec2 rnd = hash22p(cell, per, s);
            vec2 diff = vec2(dx, dy) + (0.12 + 0.76 * rnd) - fp;
            float d = dot(diff, diff);
            if (d < d1) {
                d2 = d1; d1 = d;
                cid = rnd.x * 0.618 + rnd.y * 0.382;
                bestD = diff;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    float f1 = sqrt(d1);
    float edge = sqrt(d2) - f1;
    float ang = cid * 6.2831853;
    float facet = clamp(0.5 + 0.5 * dot(bestD, vec2(cos(ang), sin(ang))), 0.0, 1.0);
    return vec4(f1, edge, cid, facet);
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
        // MFAM_ROCK_CRYSTAL: Monolithic fractured alpine granite / diorite / gneiss
        // Directional tectonic ridge planes + sparse natural shear fissures (NO uniform polygon cobbles!)
        vec2 wOff = vec2(fbmTile(uv, ivec2(4, 4), 4, s + 9u) - 0.5,
                         fbmTile(uv, ivec2(4, 4), 4, s + 13u) - 0.5) * 0.12;
        vec2 wuv  = fract(uv + wOff);
        float rdg1 = ridgedTile(wuv, ivec2(4, 5), 4, s + 7u);
        float rdg2 = ridgedTile(fract(uv - wOff * 0.65), ivec2(9, 7), 4, s + 8u);
        float mac  = fbmTile(uv, ivec2(5, 5), 4, s + 10u);
        float med  = fbmTile(wuv, ivec2(14, 14), 4, s + 11u);
        vec4 vBlk  = voronoiTile(wuv, anisoPer(max(3.0, G.scales.x * 0.42), clamp(ay, 0.5, 1.8)), s + 1u);
        vec4 vMin  = voronoiTile(uv, anisoPer(G.scales.z * 0.80, 1.0), s + 3u);

        // Sparse shear fractures ONLY where tectonic stress mask is high (natural jagged rock splits!)
        float stress  = smoothstep(0.42, 0.72, mac);
        float crack1  = (1.0 - smoothstep(0.005, 0.048, vBlk.y)) * stress;
        float shear   = smoothstep(0.76, 0.96, 1.0 - rdg1) * 0.75;
        float crev    = clamp(max(crack1, shear), 0.0, 1.0);
        float facet   = clamp(0.45 * rdg1 + 0.35 * rdg2 + 0.20 * vBlk.w, 0.0, 1.0);
        float edgeWear = smoothstep(0.68, 0.92, rdg1) * (1.0 - crev);

        // Natural coarse-to-fine granite/gneiss mineral composition (quartz, feldspar, dark biotite)
        float mSel = fract(vMin.z * 3.71 + med * 1.45);
        vec3 rockBase = mix(cA, cB, clamp(mac * 0.48 + rdg1 * 0.34 + vBlk.z * 0.18, 0.0, 1.0));
        vec3 grainCol = (mSel < 0.62) ? rockBase
                      : ((mSel < 0.84) ? mix(rockBase, cB * 1.20, 0.40) : mix(rockBase, cC * 0.82, 0.45));
        albedo = grainCol * (0.72 + 0.46 * facet);
        albedo = mix(albedo, albedo * 1.18 + vec3(0.03), edgeWear * 0.42);
        albedo = mix(albedo, cC * 0.34, crev * 0.68);
        albedo += (bn1 - 0.5) * 0.025;

        height = clamp(0.18 + 0.40 * rdg1 + 0.24 * rdg2 + 0.14 * med + 0.06 * vMin.w
                       - 0.32 * crack1 - 0.24 * shear, 0.0, 1.0);
        float isMica = step(0.86, mSel) * (1.0 - crev);
        rough = clamp(roughBase - roughVar * isMica * G.veins.w + 0.20 * crev - 0.08 * edgeWear + (bn2 - 0.5) * 0.05, 0.24, 0.97);
        met = mix(metBase, metVein, isMica);
        nStr *= 1.45;
    } else if (G.family == 1u) {
        // MFAM_ROCK_FRACTURE: Angular columnar volcanic basalt / stepped dark cliff blocks + vesicles
        vec2 wOff = vec2(fbmTile(uv, ivec2(5, 5), 4, s + 24u) - 0.5,
                         fbmTile(uv, ivec2(5, 5), 4, s + 25u) - 0.5) * 0.09;
        vec2 wuv  = fract(uv + wOff);
        vec4 v1 = voronoiTile(wuv, anisoPer(max(3.0, G.scales.x * 0.52), ay), s + 21u);
        vec4 v2 = voronoiTile(fract(uv + wOff * 0.4), anisoPer(G.scales.y * 0.70, ay), s + 22u);
        vec4 vP = voronoiTile(uv, ivec2(76, 76), s + 23u);
        float rdg = ridgedTile(wuv, ivec2(5, 5), 4, s + 26u);
        float mac = fbmTile(uv, ivec2(4, 4), 3, s + 27u);
        float stepFace = floor(v1.z * 4.0) / 4.0;

        // Clustered fracture joints instead of uniform cobble grid!
        float fMask = smoothstep(0.28, 0.68, mac);
        float crack = (1.0 - smoothstep(0.006, 0.062, v1.y)) * G.structure.z * (0.45 + 0.55 * fMask);
        float subCr = (1.0 - smoothstep(0.005, 0.042, v2.y)) * G.structure.z * 0.45 * fMask;
        float bevel = smoothstep(0.04, 0.12, v1.y) * (1.0 - smoothstep(0.12, 0.24, v1.y)) * (0.45 + 0.55 * fMask);
        float vesic = (1.0 - smoothstep(0.07, 0.21, vP.x)) * G.structure.w * 0.72;

        vec3 rock = mix(cA, cB, clamp(stepFace * 0.48 + rdg * 0.40 + mac * 0.12, 0.0, 1.0));
        rock *= (0.76 + 0.42 * (0.55 * rdg + 0.45 * v1.w));
        rock = mix(rock, rock * 1.26 + vec3(0.025), bevel * 0.48);
        albedo = mix(rock, cC * 0.38, clamp(0.75 * crack + 0.28 * subCr, 0.0, 0.90));
        albedo *= (1.0 - 0.36 * vesic);
        albedo += (bn1 - 0.5) * 0.024;

        height = clamp(0.16 + 0.32 * (0.4 + 0.6 * stepFace) * smoothstep(0.0, 0.08, v1.y)
                       + 0.28 * rdg + 0.16 * v1.w + 0.08 * v2.w
                       - 0.44 * crack - 0.18 * subCr - 0.20 * vesic, 0.0, 1.0);
        rough = clamp(roughBase + 0.24 * crack + 0.14 * vesic - roughVar * bevel - 0.08 * rdg + (bn2 - 0.5) * 0.05, 0.24, 0.97);
        met = metBase;
        nStr *= 1.45;
    } else if (G.family == 2u) {
        // MFAM_ROCK_STRATIFIED: Chiseled cross-bedded sandstone, weathered limestone & fractured slate!
        float w1 = fbmTile(uv, ivec2(4, 4), 4, s + 31u);
        float w2 = fbmTile(uv, ivec2(12, 12), 4, s + 32u);
        float warpY = G.structure.y * 0.70 * (w1 - 0.5) + G.structure.y * 0.25 * (w2 - 0.5);
        float yS = fract(uv.y + warpY);
        float freq = max(3.0, round(G.structure.x * 1.1));

        // Asymmetric terraced rock beds: crisp overhanging cap-lips + deeply recessed shale seams!
        float phase1 = yS * 6.2831853 * freq + (w1 - 0.5) * 2.2;
        float bedA   = 0.5 + 0.5 * sin(phase1 + 0.45 * sin(phase1));
        float bedLip = smoothstep(0.20, 0.85, bedA);
        float seam   = exp(-pow((bedA - 0.08) / 0.11, 2.0));
        float fineBed = 0.5 + 0.5 * sin(yS * 6.2831853 * freq * 3.0 + w2 * 3.0);
        float bandId  = valueNoiseTile(vec2(0.35, yS), ivec2(2, max(6, int(freq * 2.0))), s + 35u);

        // Jagged vertical & diagonal tectonic fracture joints breaking up the horizontal beds!
        vec2 jUV = fract(uv + vec2((w2 - 0.5) * 0.05, warpY * 0.6));
        vec4 vBlk = voronoiTile(jUV, ivec2(max(3, int(round(G.scales.x * 0.55))), max(4, int(round(freq * 0.85)))), s + 34u);
        float joint = (1.0 - smoothstep(0.008, 0.075, vBlk.y)) * max(0.45, G.structure.z);
        float chiseled = ridgedTile(jUV, ivec2(8, 12), 4, s + 36u);
        float grit = fbmTile(uv, ivec2(48, 48), 3, s + 37u);

        // Realistic sedimentary mineral banding (ochre, iron oxide, weathered shale)
        vec3 bandCol = mix(cB, cA, clamp(0.20 + 0.52 * bedLip + 0.28 * bandId, 0.0, 1.0));
        bandCol = mix(bandCol, cC, smoothstep(0.62, 0.92, bandId * 0.65 + fineBed * 0.35) * 0.55);
        bandCol *= (0.76 + 0.34 * vBlk.w) * (0.86 + 0.24 * grit);
        bandCol *= (1.0 - 0.48 * seam - 0.42 * joint);
        albedo = bandCol + (bn1 - 0.5) * 0.032;

        height = clamp(0.22 + 0.34 * bedLip + 0.12 * fineBed + 0.18 * chiseled + 0.14 * vBlk.w
                       - 0.34 * seam - 0.34 * joint + 0.06 * grit, 0.0, 1.0);
        rough = clamp(roughBase + 0.16 * seam + 0.18 * joint - 0.10 * bedLip + (bn2 - 0.5) * 0.05, 0.38, 0.98);
        met = mix(metBase, metVein, smoothstep(0.84, 0.96, fineBed) * 0.35);
        nStr *= 1.45;
    } else if (G.family == 3u) {
        // MFAM_MINERAL_ORE: Monolithic fractured bedrock split by blazing branching mineral veins!
        vec2 wOff = vec2(fbmTile(uv, ivec2(4, 4), 4, s + 43u) - 0.5,
                         fbmTile(uv, ivec2(4, 4), 4, s + 44u) - 0.5) * 0.13;
        vec2 wuv = fract(uv + wOff);
        float hostRdg = ridgedTile(wuv, ivec2(5, 5), 4, s + 41u);
        vec4  vCry    = voronoiTile(uv, anisoPer(max(12.0, G.scales.y * 0.95), 1.0), s + 42u);
        float rdgV1   = ridgedTile(wuv, ivec2(max(3, int(round(G.veins.x))), max(3, int(round(G.veins.x)))), 4, s + 45u);
        float rdgV2   = ridgedTile(fract(uv - wOff * 0.7), ivec2(max(5, int(round(G.veins.x * 1.6))), max(5, int(round(G.veins.x * 1.6)))), 3, s + 46u);
        float veinThr = 0.72 - clamp(G.veins.z, 0.15, 0.65) * 0.26;
        float veinCore = max(smoothstep(veinThr, 0.94, rdgV1), smoothstep(veinThr + 0.08, 0.96, rdgV2) * 0.85);
        float veinHalo = smoothstep(veinThr - 0.14, veinThr + 0.04, rdgV1) * (1.0 - veinCore);
        float ore = clamp(veinCore, 0.0, 1.0);

        float mac = fbmTile(uv, ivec2(6, 6), 4, s + 47u);
        vec3 hostCol = mix(cA, cB, mac * 0.55 + hostRdg * 0.45) * (0.72 + 0.42 * hostRdg);
        hostCol = mix(hostCol, hostCol * 0.55, veinHalo * 0.70);
        vec3 oreCol  = cC * (0.78 + 0.62 * vCry.w);
        albedo = mix(hostCol, oreCol, ore) + (bn1 - 0.5) * 0.026;

        height = clamp(mix(0.24 + 0.42 * hostRdg, 0.64 + 0.36 * vCry.w, ore), 0.0, 1.0);
        rough  = clamp(mix(roughBase, 0.12 + 0.18 * (1.0 - vCry.w), ore) + (bn2 - 0.5) * 0.04, 0.10, 0.96);
        met    = mix(metBase, metVein, ore);
        if ((G.flags & 1u) != 0u) emissive = ore * G.colC.w;
        nStr *= 1.35;
    } else if (G.family == 4u) {
        // MFAM_SOIL_ORGANIC: Rich humus soil crumbs, weathered pebbles, pine/twig litter & plush moss!
        float macro = fbmTile(uv, ivec2(5, 5), 4, s + 51u);
        float midN  = fbmTile(uv, ivec2(16, 16), 4, s + 54u);
        float fineN = fbmTile(uv, ivec2(48, 48), 4, s + 55u);
        float rdgM  = ridgedTile(uv, ivec2(12, 12), 4, s + 56u);
        vec4 vPeb   = voronoiTile(uv, ivec2(22, 22), s + 52u);
        vec4 vCrumb = voronoiTile(uv, ivec2(68, 68), s + 53u);

        float clump = macro * 0.48 + midN * 0.32 + rdgM * 0.20;
        float cover = smoothstep(0.60 - G.veins.z * 0.42, 0.78 - G.veins.z * 0.34, clump);
        float peb   = smoothstep(0.28, 0.12, vPeb.x) * step(0.80, vPeb.z) * (1.0 - cover * 0.85);
        // Subtle fine fallen organic twigs / grass-blade micro-fibers
        float fiber = smoothstep(0.76, 0.92, ridgedTile(uv, ivec2(18, 54), 2, s + 57u)) * 0.38;

        vec3 dirt = mix(cA * 0.78, cB * 1.05, clamp(midN * 0.45 + vCrumb.w * 0.35 + fineN * 0.20, 0.0, 1.0));
        dirt = mix(dirt, cB * 1.25 + vec3(0.05), peb * 0.72);
        dirt = mix(dirt, cA * 0.52, fiber * (1.0 - cover * 0.5));
        // Plush multi-depth moss tufts (dark root cavities + bright velvety sunlit moss crowns!)
        float mossDepth = clamp(fineN * 0.42 + rdgM * 0.36 + (1.0 - vCrumb.x) * 0.22, 0.0, 1.0);
        vec3 bio = mix(cC * 0.48, cC * 1.32, smoothstep(0.15, 0.88, mossDepth));
        albedo = mix(dirt, bio, cover) + (bn1 - 0.5) * 0.028;

        height = clamp(0.18 + 0.16 * midN + 0.14 * vCrumb.w + 0.28 * peb
                       + cover * (0.24 + 0.24 * rdgM + 0.14 * fineN), 0.0, 1.0);
        rough  = clamp(roughBase - 0.14 * peb - 0.04 * cover + (bn2 - 0.5) * 0.05, 0.62, 0.98);
        if ((G.flags & 1u) != 0u) emissive = cover * smoothstep(0.55, 0.92, rdgM) * G.colC.w;
        nStr *= 1.35;
    } else if (G.family == 5u) {
        // MFAM_SOIL_CRACKED: Hierarchical primary + secondary polygonal desiccation clay & salt crust!
        vec2 w1 = vec2(fbmTile(uv, ivec2(4, 4), 4, s + 61u) - 0.5,
                       fbmTile(uv, ivec2(4, 4), 4, s + 64u) - 0.5) * 0.085;
        vec2 wuv = fract(uv + w1);
        vec4 vPri = voronoiTile(wuv, anisoPer(max(4.0, G.scales.x * 0.60), 1.0), s + 62u);
        vec4 vSec = voronoiTile(fract(uv + w1 * 0.5), anisoPer(max(8.0, G.scales.x * 1.35), 1.0), s + 66u);
        float fineN = fbmTile(uv, ivec2(22, 22), 4, s + 63u);
        float grit  = fbmTile(uv, ivec2(64, 64), 3, s + 65u);

        float crk1 = (1.0 - smoothstep(0.008, 0.075, vPri.y)) * G.structure.z;
        float crk2 = (1.0 - smoothstep(0.005, 0.048, vSec.y)) * G.structure.z * 0.55 * step(0.35, vPri.z);
        float crack = clamp(max(crk1, crk2), 0.0, 1.0);
        // Realistic concave upturned dry clay plate rims!
        float rim = smoothstep(0.04, 0.14, vPri.y) * (1.0 - smoothstep(0.14, 0.42, vPri.y));
        vec3 plateCol = mix(cA, cB, clamp(vPri.z * 0.38 + fineN * 0.44 + grit * 0.18, 0.0, 1.0));
        plateCol = mix(plateCol, plateCol * 1.18 + vec3(0.04), rim * 0.65);
        albedo = mix(plateCol, cC * 0.48, clamp(crack * 0.92, 0.0, 1.0)) + (bn1 - 0.5) * 0.026;
        height = clamp(0.48 + 0.26 * rim + 0.14 * fineN + 0.06 * grit - 0.58 * crk1 - 0.26 * crk2, 0.0, 1.0);
        rough  = clamp(roughBase + 0.16 * crack - 0.12 * rim + (bn2 - 0.5) * 0.05, 0.46, 0.98);
        nStr *= 1.35;
    } else if (G.family == 6u) {
        // MFAM_SOIL_RIPPLED: Silky wind-rippled Sahara sand / volcanic tephra / lunar regolith!
        float warp1 = fbmTile(uv, ivec2(3, 6), 4, s + 71u);
        float warp2 = fbmTile(uv, ivec2(7, 14), 3, s + 74u);
        float rFreq = max(6.0, round(G.structure.x * 1.45));
        // Interfering bifurcating wind-ripples (natural soft silky crests, zero zebra striping!)
        float phA = (uv.y + uv.x * 0.16 + G.structure.y * 0.48 * (warp1 - 0.5)) * 6.2831853 * rFreq;
        float phB = (uv.y - uv.x * 0.10 + G.structure.y * 0.42 * (warp2 - 0.5)) * 6.2831853 * (rFreq + 2.0);
        float ripA = 0.5 + 0.5 * sin(phA + 0.42 * sin(phA));
        float ripB = 0.5 + 0.5 * sin(phB + 0.36 * sin(phB));
        float crest = pow(mix(ripA, ripB, smoothstep(0.30, 0.72, warp1) * 0.45), 0.85);
        float microSand = fbmTile(uv, ivec2(76, 76), 3, s + 73u);
        float glint = step(0.955, valueNoiseTile(uv, ivec2(128, 128), s + 75u));

        vec4 vPeb = voronoiTile(uv, anisoPer(max(14.0, G.scales.x * 1.15), 1.0), s + 72u);
        float pebProb = clamp((G.structure.w - 0.18) * 0.40, 0.0, 0.18);
        float peb = smoothstep(0.22, 0.10, vPeb.x) * step(1.0 - pebProb, vPeb.z) * (1.0 - crest * 0.65);

        vec3 sandCol = mix(cB * 0.95, cA * 1.03, clamp(0.26 + 0.58 * crest + 0.16 * microSand, 0.0, 1.0));
        vec3 pebCol  = mix(cC * 0.68, cC * 1.12, vPeb.w);
        albedo = mix(sandCol, pebCol, peb) + vec3(0.07) * glint * (1.0 - peb) + (bn1 - 0.5) * 0.020;
        height = clamp(0.32 + 0.42 * crest + 0.14 * microSand + 0.18 * peb * (1.0 - vPeb.x * 2.2), 0.0, 1.0);
        rough  = clamp(roughBase - 0.06 * crest - 0.16 * peb - 0.28 * glint + (bn2 - 0.5) * 0.04, 0.36, 0.96);
        nStr *= 0.85;
    } else if (G.family == 7u) {
        // MFAM_ICE_FROST: Translucent glacial blue ice with conchoidal shear fractures & windswept sastrugi!
        vec2 wOff = vec2(fbmTile(uv, ivec2(4, 4), 4, s + 83u) - 0.5,
                         fbmTile(uv, ivec2(4, 4), 4, s + 84u) - 0.5) * 0.12;
        vec2 wuv = fract(uv + wOff);
        // Sweeping wind-carved sastrugi snow/ice ridges (anisotropic, zero cobblestone grid!)
        float sastrugi = ridgedTile(wuv, ivec2(3, 8), 4, s + 81u);
        float shear    = ridgedTile(fract(uv - wOff * 0.8), ivec2(5, 5), 4, s + 82u);
        float drift    = fbmTile(uv, ivec2(6, 10), 4, s + 85u);
        float sparkle  = step(0.94, valueNoiseTile(uv, ivec2(112, 112), s + 86u));

        float crevasse = smoothstep(0.78, 0.96, shear) * G.structure.z;
        float snowCrust = smoothstep(0.32, 0.78, sastrugi * 0.55 + drift * 0.45);
        vec3 deepIce  = mix(cB * 0.78, cA, 0.35 + 0.65 * drift);
        vec3 iceCol   = mix(deepIce, cC, snowCrust * (0.55 + 0.35 * G.micro.y));
        iceCol = mix(iceCol, cB * 0.52, crevasse * 0.72); // deep sapphire glacial fracture shadow!
        albedo = iceCol + vec3(0.14) * sparkle + (bn1 - 0.5) * 0.020;

        height = clamp(0.26 + 0.44 * sastrugi + 0.22 * drift - 0.42 * crevasse, 0.0, 1.0);
        rough  = clamp(mix(roughBase * 0.75, 0.62, snowCrust) + 0.15 * crevasse - 0.35 * sparkle + (bn2 - 0.5) * 0.04, 0.08, 0.90);
        nStr *= 1.30;
    } else if (G.family == 8u) {
        // MFAM_TREE_BARK: Long vertically braided fibrous bark plates, deep fissures & flaking ridges!
        float warpX = (fbmTile(uv, ivec2(4, 3), 4, s + 91u) - 0.5) * max(0.08, G.structure.y);
        vec2 buv = fract(uv + vec2(warpX, 0.0));
        // Elongated vertical fibrous ridges + deep splitting furrows (no flat reptile scales!)
        float rdgMain = ridgedTile(buv, ivec2(max(8, int(round(G.scales.x * 0.95))), 3), 4, s + 92u);
        float rdgFine = ridgedTile(buv, ivec2(max(22, int(round(G.scales.y * 1.15))), 6), 3, s + 93u);
        float flake   = fbmTile(buv, ivec2(10, 24), 3, s + 95u);
        float fiss    = smoothstep(0.68, 0.92, 1.0 - rdgMain) * G.structure.z;
        float hPl     = clamp(0.14 + 0.54 * rdgMain + 0.22 * rdgFine + 0.10 * flake - 0.42 * fiss, 0.0, 1.0);
        float moss    = smoothstep(0.60 - G.micro.y * 0.35, 0.82 - G.micro.y * 0.25, fbmTile(uv, ivec2(6, 6), 3, s + 94u))
                      * smoothstep(0.55, 0.18, hPl);

        vec3 plateCol = mix(cA * 0.76, cA * 1.24, rdgMain * 0.60 + rdgFine * 0.28 + flake * 0.12);
        vec3 bark = mix(plateCol, cB * 0.65, clamp(fiss * 0.95, 0.0, 1.0));
        albedo = mix(bark, cC, moss * 0.85) + (bn1 - 0.5) * 0.026;
        height = hPl;
        rough  = clamp(roughBase + 0.14 * fiss - 0.06 * rdgMain + (bn2 - 0.5) * 0.05, 0.58, 0.98);
        if ((G.flags & 1u) != 0u) emissive = moss * G.colC.w;
        nStr *= 1.40;
    } else {
        // MFAM_WOOD_FIBER: Anisotropic elongated wood fibers, open vessel pores, medullary rays
        float f1 = fbmTile(uv, ivec2(64, 6), 3, s + 101u);
        float f2 = fbmTile(uv, ivec2(128, 12), 2, s + 102u);
        vec4 vPr = voronoiTile(uv, ivec2(96, 16), s + 103u);
        float ray = fbmTile(uv, ivec2(8, 48), 2, s + 104u);
        float pore = (1.0 - smoothstep(0.06, 0.22, vPr.x)) * G.structure.w;
        float rf   = smoothstep(0.68, 0.86, ray);

        vec3 wd = mix(cB, cA, f1 * 0.65 + f2 * 0.35);
        wd = mix(wd, cC, 0.72 * pore);
        wd = mix(wd, cA * 1.16, 0.22 * rf);
        albedo = wd + (bn1 - 0.5) * 0.024;
        height = clamp(0.55 + 0.24 * (f1 - 0.5) + 0.16 * (f2 - 0.5) - 0.40 * pore + 0.08 * rf, 0.0, 1.0);
        rough  = clamp(roughBase + 0.26 * pore - 0.10 * rf + (bn2 - 0.5) * 0.05, 0.28, 0.94);
    }

    float ch7 = ((G.flags & 1u) != 0u) ? clamp(emissive, 0.0, 1.0) : clamp(height, 0.0, 1.0);
    imageStore(imgA, px, vec4(clamp(albedo, 0.0, 1.0), clamp(height, 0.0, 1.0)));
    imageStore(imgB, px, vec4(clamp(rough, 0.05, 0.99), clamp(met, 0.0, 1.0), ch7, nStr));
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
        build_pipe(procmat::SHADER_PROCMAT_PASS2, "univ_p2.comp", bP2, dslP2, plP2, pipeP2, dsP2);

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
        // Clean studio directional light + ambient + rim to show off normals, roughness, metal, alpha & glow!
        float lx = 0.52f, ly = 0.62f, lz = 0.58f;
        for (int i = 0; i < W * H; ++i) {
            float r = y0[i * 4 + 0] / 255.0f;
            float g = y0[i * 4 + 1] / 255.0f;
            float b = y0[i * 4 + 2] / 255.0f;
            float nx = (y0[i * 4 + 3] / 255.0f) * 2.0f - 1.0f;
            float ny = (y1[i * 4 + 0] / 255.0f) * 2.0f - 1.0f;
            float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
            float rough = std::max(0.08f, y1[i * 4 + 1] / 255.0f);
            float ch6   = y1[i * 4 + 2] / 255.0f;
            float ch7   = y1[i * 4 + 3] / 255.0f;

            float ndl = std::max(0.0f, nx * lx + ny * ly + nz * lz);
            float hx = lx, hy = ly, hz = lz + 1.0f;
            float hl = std::sqrt(hx * hx + hy * hy + hz * hz);
            float ndh = std::max(0.0f, (nx * hx + ny * hy + nz * hz) / hl);
            float shin = std::pow(ndh, 2.0f + (1.0f - rough) * 96.0f) * (1.0f - rough * 0.85f);

            float met = isCutout ? 0.0f : ch6;
            float diff = 0.24f + 0.88f * ndl;
            float cr = r * (1.0f - 0.65f * met) * diff + (met * r + (1.0f - met) * 0.22f) * shin * 1.4f;
            float cg = g * (1.0f - 0.65f * met) * diff + (met * g + (1.0f - met) * 0.22f) * shin * 1.4f;
            float cb = b * (1.0f - 0.65f * met) * diff + (met * b + (1.0f - met) * 0.22f) * shin * 1.4f;
            if (hasEmissive) {
                cr += r * ch7 * 0.95f;
                cg += g * ch7 * 0.95f;
                cb += b * ch7 * 0.95f;
            }
            if (isCutout) {
                float bg = 0.08f + 0.03f * (float(i / W) / float(H));
                cr = bg * (1.0f - ch6) + cr * ch6;
                cg = bg * (1.0f - ch6) + cg * ch6;
                cb = (bg + 0.02f) * (1.0f - ch6) + cb * ch6;
            }
            auto toU8 = [](float v) -> uint8_t {
                v = v / (1.0f + 0.35f * v);
                v = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f);
                return uint8_t(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
            };
            rgb[i * 3 + 0] = toU8(cr);
            rgb[i * 3 + 1] = toU8(cg);
            rgb[i * 3 + 2] = toU8(cb);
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
