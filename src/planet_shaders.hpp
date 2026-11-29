#pragma once
// =============================================================================
// planet_shaders.hpp — Unified Runtime Vulkan Shaders for Planetary Terrain,
//                      Latent-Space Variance-Preserving Hex-Tiling, Biplanar
//                      3D Destructible Solids (Cut Rocks & Sawn Wood Planks),
//                      Trees/Leaves, and Atmospheric Sky
// =============================================================================

#include "planet_quadtree.hpp"
#include "proc_materials.hpp"

#include <string>

namespace planet_shaders {

// -----------------------------------------------------------------------------
// Shared GLSL: PBR Lighting, Atmospheric Sky/Haze, JTC-Direct-BC7 Decode,
//              and Latent-Space Variance-Preserving Translation-Only Hex-Tiling
// -----------------------------------------------------------------------------
inline const char* GLSL_PLANET_COMMON = R"GLSL(
struct PlanetMat {
    vec4 M0[8];
    vec4 M1[8];
    vec4 bias0;
    vec4 bias1;
    vec4 latMean0;
    vec4 latMean1;
    uint tex0Idx;
    uint tex1Idx;
    uint flags;
    uint pad;
};

struct PBRSample {
    vec3 albedo;
    vec3 normalTS; // tangent/local XY + reconstructed Z
    float rough;
    float metal;   // or alpha cutout for leaf atlas
    float ch7;     // height / microBiome / translucency
};

// Decode 8-channel PBR from two normalized [0,1] latent vectors (single 14-dot4 pass!)
PBRSample decodeDirectBC7(PlanetMat m, vec4 s0, vec4 s1) {
    PBRSample p;
    p.albedo.r = clamp(dot(m.M0[0], s0) + dot(m.M1[0], s1) + m.bias0.x, 0.0, 1.0);
    p.albedo.g = clamp(dot(m.M0[1], s0) + dot(m.M1[1], s1) + m.bias0.y, 0.0, 1.0);
    p.albedo.b = clamp(dot(m.M0[2], s0) + dot(m.M1[2], s1) + m.bias0.z, 0.0, 1.0);
    float nx   = clamp((dot(m.M0[3], s0) + dot(m.M1[3], s1) + m.bias0.w) * 2.0 - 1.0, -1.0, 1.0);
    float ny   = clamp((dot(m.M0[4], s0) + dot(m.M1[4], s1) + m.bias1.x) * 2.0 - 1.0, -1.0, 1.0);
    float nz   = sqrt(max(0.01, 1.0 - min(0.99, nx * nx + ny * ny)));
    p.normalTS = vec3(nx, ny, nz);
    p.rough    = clamp(dot(m.M0[5], s0) + dot(m.M1[5], s1) + m.bias1.y, 0.04, 1.0);
    p.metal    = clamp(dot(m.M0[6], s0) + dot(m.M1[6], s1) + m.bias1.z, 0.0, 1.0);
    p.ch7      = clamp(dot(m.M0[7], s0) + dot(m.M1[7], s1) + m.bias1.w, 0.0, 1.0);
    return p;
}

// Standard 2-plane RGBA8 decode (Uncompressed reference)
PBRSample decodeRawRGBA8(vec4 y0, vec4 y1) {
    PBRSample p;
    p.albedo = y0.rgb;
    float nx = y0.a * 2.0 - 1.0;
    float ny = y1.r * 2.0 - 1.0;
    float nz = sqrt(max(0.01, 1.0 - min(0.99, nx * nx + ny * ny)));
    p.normalTS = vec3(nx, ny, nz);
    p.rough = clamp(y1.g, 0.04, 1.0);
    p.metal = clamp(y1.b, 0.0, 1.0);
    p.ch7   = clamp(y1.a, 0.0, 1.0);
    return p;
}

// Standard 3-texture HW-BC1+BC5+BC1 decode
PBRSample decodeBCn(vec4 alb, vec4 nrm, vec4 rmh) {
    PBRSample p;
    p.albedo = alb.rgb;
    float nx = nrm.r * 2.0 - 1.0;
    float ny = nrm.g * 2.0 - 1.0;
    float nz = sqrt(max(0.01, 1.0 - min(0.99, nx * nx + ny * ny)));
    p.normalTS = vec3(nx, ny, nz);
    p.rough = clamp(rmh.r, 0.04, 1.0);
    p.metal = clamp(rmh.g, 0.0, 1.0);
    p.ch7   = clamp(rmh.b, 0.0, 1.0);
    return p;
}

vec2 hexHash2(vec2 p) {
    vec2 q = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return fract(sin(q) * 43758.5453);
}

// Triangular lattice coordinates for translation-only hex-tiling (Deliot & Heitz 2019)
// No rotation => tangent frames stay 100% aligned for normal maps AND 3 taps blend directly
// in compressed JTC-Direct-BC7 latent space before a single 14-dot4 decode!
void hexTriangleGrid(vec2 uv, out vec2 v1, out vec2 v2, out vec2 v3, out vec3 w) {
    vec2 p = uv * 3.4641016; // 2 * sqrt(3)
    const mat2 gridToSkewed = mat2(1.0, 0.0, -0.57735027, 1.15470054);
    vec2 skewed = gridToSkewed * p;
    vec2 baseId = floor(skewed);
    vec3 temp = vec3(fract(skewed), 0.0);
    temp.z = 1.0 - temp.x - temp.y;
    if (temp.z > 0.0) {
        w = vec3(temp.z, temp.y, temp.x);
        v1 = baseId;
        v2 = baseId + vec2(0.0, 1.0);
        v3 = baseId + vec2(1.0, 0.0);
    } else {
        w = vec3(-temp.z, 1.0 - temp.y, 1.0 - temp.x);
        v1 = baseId + vec2(1.0, 1.0);
        v2 = baseId + vec2(1.0, 0.0);
        v3 = baseId + vec2(0.0, 1.0);
    }
    // Sharpen weights gently for clean organic blending without ghostly halos
    w = pow(max(w, vec3(0.0)), vec3(3.0));
    w /= max(w.x + w.y + w.z, 1e-5);
}

// Height-based material blend weight (crisp natural crevices instead of muddy linear mix)
float heightBlendFactor(float hA, float hB, float t, float depth) {
    float ma = max(hA + (1.0 - t), hB + t) - depth;
    float bA = max(hA + (1.0 - t) - ma, 0.0);
    float bB = max(hB + t - ma, 0.0);
    return bB / max(bA + bB, 1e-4);
}

// Reoriented Normal Mapping (RNM) detail perturbation
vec3 blendNormalsRNM(vec3 nBase, vec3 nDetail, float strength) {
    vec3 t = vec3(nBase.xy, nBase.z + 1.0);
    vec3 u = vec3(-nDetail.xy * strength, nDetail.z);
    return normalize(t * dot(t, u) / max(t.z, 0.01) - u);
}

// Atmospheric sky gradient + sun disc
vec3 evalSky(vec3 rd, vec3 sunDir, float camAlt) {
    float orbitFade = smoothstep(260.0, 1500.0, camAlt);
    float up = clamp(rd.y, 0.0, 1.0);
    vec3 zenithGround = vec3(0.11, 0.25, 0.56);
    vec3 zenithOrbit  = vec3(0.008, 0.016, 0.045);
    vec3 horizonGround = vec3(0.58, 0.72, 0.88);
    vec3 horizonOrbit  = vec3(0.18, 0.38, 0.72);
    vec3 zenith = mix(zenithGround, zenithOrbit, orbitFade);
    vec3 horizon = mix(horizonGround, horizonOrbit, orbitFade);
    vec3 sky = mix(horizon, zenith, pow(up, 0.52));

    float sunDot = max(dot(rd, sunDir), 0.0);
    sky += vec3(1.0, 0.84, 0.62) * pow(sunDot, 24.0) * 0.35;
    sky += vec3(1.0, 0.95, 0.84) * smoothstep(0.9985, 0.9996, sunDot) * 4.5;
    return sky;
}

// PBR GGX Cook-Torrance shading + aerial perspective + ACES filmic tone map
vec3 shadePBR(vec3 worldPos, vec3 N, vec3 V, vec3 albedoSRGB, float rough, float metal,
              vec3 sunDir, vec3 sunCol, float camAlt, float translucency) {
    vec3 albedo = pow(max(albedoSRGB, vec3(0.0)), vec3(2.2));
    float NdotV = max(dot(N, V), 0.001);
    float NdotL = max(dot(N, sunDir), 0.0);
    vec3 H = normalize(V + sunDir);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metal);
    float a = rough * rough;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * denom * denom + 1e-6);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);

    vec3 kD = (1.0 - F) * (1.0 - metal);
    vec3 direct = (kD * albedo / 3.14159265 + (D * G * F) / max(4.0 * NdotV * NdotL, 0.001)) * sunCol * NdotL;

    // Subsurface sunlit leaf translucency (back-lit glow through foliage)
    if (translucency > 0.01) {
        float backLit = pow(clamp(dot(V, -sunDir + N * 0.35), 0.0, 1.0), 3.0);
        direct += albedo * vec3(1.15, 1.25, 0.55) * sunCol * translucency * (0.20 + 0.85 * backLit);
    }

    // Hemisphere ambient sky + warm ground bounce
    float skyW = N.y * 0.5 + 0.5;
    vec3 ambSky = mix(vec3(0.11, 0.10, 0.09), vec3(0.24, 0.36, 0.58), skyW);
    vec3 ambient = albedo * (1.0 - metal) * ambSky * 0.62;
    // Roughness-attenuated sky specular reflection
    vec3 R = reflect(-V, N);
    vec3 envSpec = evalSky(R, sunDir, camAlt) * (1.0 - rough) * (1.0 - rough) * 0.42;
    vec3 col = direct + ambient + F * envSpec;

    // Distance-based Rayleigh aerial perspective
    float dist = length(worldPos);
    float fogDensity = mix(0.00055, 0.00018, smoothstep(200.0, 1400.0, camAlt));
    float fog = 1.0 - exp(-dist * fogDensity);
    vec3 fogCol = mix(vec3(0.42, 0.56, 0.76), vec3(0.22, 0.40, 0.68), smoothstep(200.0, 1400.0, camAlt));
    col = mix(col, fogCol, clamp(fog * 0.78, 0.0, 0.85));

    // ACES Filmic Tone Mapping + sRGB gamma
    col *= 1.15;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    return col;
}
)GLSL";

// -----------------------------------------------------------------------------
// 1. Atmospheric Sky Fullscreen Shader
// -----------------------------------------------------------------------------
inline const char* SHADER_SKY_VERT = R"GLSL(
#version 460
layout(location = 0) out vec2 vNDC;
void main() {
    const vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    vNDC = pos[gl_VertexIndex];
    gl_Position = vec4(vNDC, 0.9999, 1.0);
}
)GLSL";

inline std::string build_shader_sky_frag() {
    std::string s = "#version 460\n";
    s += R"GLSL(
layout(location = 0) in vec2 vNDC;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 invViewProj;
    vec4 camPos;   // xyz = pos, w = altitude
    vec4 sunDir;   // xyz = dir, w = exposure
    vec4 sunCol;   // rgb = radiance, w = flags
    ivec4 modes;   // x=texMode(0:DirectBC7,1:Uncomp,2:BCn), y=hexEnable, z=liveProcTerrain, w=toksvigDiag
} ubo;
)GLSL";
    s += GLSL_PLANET_COMMON;
    s += R"GLSL(
void main() {
    vec4 pNear = ubo.invViewProj * vec4(vNDC, 0.0, 1.0);
    vec4 pFar  = ubo.invViewProj * vec4(vNDC, 1.0, 1.0);
    vec3 rd = normalize(pFar.xyz / pFar.w - pNear.xyz / pNear.w);
    vec3 col = evalSky(rd, normalize(ubo.sunDir.xyz), ubo.camPos.w);
    col *= 1.15;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
)GLSL";
    return s;
}

// -----------------------------------------------------------------------------
// 2. Planetary Quadtree Terrain Vertex & Fragment Shaders
//    - Vertex shader displaces reusable 64x64 + skirt grid directly from RG32F height tile!
//    - Fragment shader supports BOTH:
//        (a) Cached JTC-Direct-BC7 / Uncomp / BCn tile + close-range latent hex micro-grain
//        (b) Live-Procedural Compute Baseline (ubo.modes.z == 1) for Compute-vs-Cache timing!
// -----------------------------------------------------------------------------
inline const char* SHADER_TERRAIN_VERT = R"GLSL(
#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec2 inGridUV; // [0,1]^2 on interior; encoded skirt drop in inSkirt
layout(location = 1) in float inSkirt; // 0 on interior, 1 on 1-quad anti-crack skirt

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 invViewProj;
    vec4 camPos;
    vec4 sunDir;
    vec4 sunCol;
    ivec4 modes;
} ubo;

layout(set = 0, binding = 2) uniform sampler2D uHeightTiles[];

layout(push_constant) uniform TerrainPC {
    vec2 tileOrigin;
    float tileSize;
    uint heightIdx;
    uint tileMatIdx;
    uint numFeats;
    uint numEdits;
    uint pad;
} pc;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec2 vTileUV;
layout(location = 2) flat out uint vMatIdx;

void main() {
    // Map inner [0,1] into 256x256 tile with 4-texel gutter: [4/256 .. 252/256]
    vec2 texUV = (inGridUV * 248.0 + 4.0) / 256.0;
    float h = textureLod(uHeightTiles[nonuniformEXT(pc.heightIdx)], texUV, 0.0).r;
    h -= inSkirt * max(0.35, pc.tileSize * 0.015);
    vec2 wpXZ = pc.tileOrigin + inGridUV * pc.tileSize;
    vec3 wp = vec3(wpXZ.x, h, wpXZ.y);
    vWorldPos = wp;
    vTileUV = texUV;
    vMatIdx = pc.tileMatIdx;
    gl_Position = ubo.viewProj * vec4(wp, 1.0);
}
)GLSL";

inline std::string build_shader_terrain_frag() {
    std::string s = R"GLSL(
#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec2 vTileUV;
layout(location = 2) flat in uint vMatIdx;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 invViewProj;
    vec4 camPos;
    vec4 sunDir;
    vec4 sunCol;
    ivec4 modes; // x=texMode, y=hexEnable, z=liveProcTerrain, w=unused
} ubo;

)GLSL";
    s += procmat::GLSL_ANALYTICAL_BLUE_NOISE;
    s += planet::GLSL_PLANET_NOISE_AND_FEATURES;
    s += GLSL_PLANET_COMMON;
    s += R"GLSL(
layout(std430, set = 0, binding = 1) readonly buffer MatBuf   { PlanetMat mats[]; };
layout(set = 0, binding = 3) uniform sampler2D uTextures[];
layout(std430, set = 0, binding = 4) readonly buffer MacroBuf { MacroFeat feats[]; };
layout(std430, set = 0, binding = 5) readonly buffer EditBuf  { DynEdit   edits[]; };

layout(push_constant) uniform TerrainPC {
    vec2 tileOrigin;
    float tileSize;
    uint heightIdx;
    uint tileMatIdx;
    uint numFeats;
    uint numEdits;
    uint pad;
} pc;

// Sample a material (DirectBC7 / Uncomp / BCn) at continuous UV
PBRSample sampleMatDirect(uint matIdx, vec2 uv) {
    PlanetMat m = mats[matIdx];
    if (ubo.modes.x == 0) {
        vec4 s0 = texture(uTextures[nonuniformEXT(m.tex0Idx)], uv);
        vec4 s1 = texture(uTextures[nonuniformEXT(m.tex1Idx)], uv);
        return decodeDirectBC7(m, s0, s1);
    } else if (ubo.modes.x == 1) {
        vec4 y0 = texture(uTextures[nonuniformEXT(m.tex0Idx)], uv);
        vec4 y1 = texture(uTextures[nonuniformEXT(m.tex1Idx)], uv);
        return decodeRawRGBA8(y0, y1);
    } else {
        vec4 a = texture(uTextures[nonuniformEXT(m.tex0Idx)], uv);
        vec4 n = texture(uTextures[nonuniformEXT(m.tex1Idx)], uv);
        vec4 r = texture(uTextures[nonuniformEXT(m.pad)], uv);
        return decodeBCn(a, n, r);
    }
}

// Latent-Space Variance-Preserving Translation-Only Hex-Tiling!
PBRSample sampleMatHex(uint matIdx, vec2 uv, vec2 ddx, vec2 ddy) {
    PlanetMat m = mats[matIdx];
    if (ubo.modes.y == 0) {
        // Naive tiling (for diagnostic comparison)
        if (ubo.modes.x == 0) {
            vec4 s0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv, ddx, ddy);
            vec4 s1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv, ddx, ddy);
            return decodeDirectBC7(m, s0, s1);
        } else if (ubo.modes.x == 1) {
            vec4 y0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv, ddx, ddy);
            vec4 y1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv, ddx, ddy);
            return decodeRawRGBA8(y0, y1);
        } else {
            vec4 a = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv, ddx, ddy);
            vec4 n = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv, ddx, ddy);
            vec4 r = textureGrad(uTextures[nonuniformEXT(m.pad)], uv, ddx, ddy);
            return decodeBCn(a, n, r);
        }
    }

    vec2 v1, v2, v3;
    vec3 w;
    hexTriangleGrid(uv, v1, v2, v3, w);
    vec2 uv1 = uv + hexHash2(v1);
    vec2 uv2 = uv + hexHash2(v2);
    vec2 uv3 = uv + hexHash2(v3);
    float invNorm = inversesqrt(max(dot(w, w), 1e-4));

    if (ubo.modes.x == 0) {
        // Blend 3 taps directly in compressed BC7 latent space with variance preservation,
        // then run ONLY ONE 14-dot4 decode!
        vec4 a0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv1, ddx, ddy);
        vec4 b0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv2, ddx, ddy);
        vec4 c0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv3, ddx, ddy);
        vec4 a1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv1, ddx, ddy);
        vec4 b1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv2, ddx, ddy);
        vec4 c1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv3, ddx, ddy);
        vec4 s0 = clamp(m.latMean0 + (w.x * (a0 - m.latMean0) + w.y * (b0 - m.latMean0) + w.z * (c0 - m.latMean0)) * invNorm, 0.0, 1.0);
        vec4 s1 = clamp(m.latMean1 + (w.x * (a1 - m.latMean1) + w.y * (b1 - m.latMean1) + w.z * (c1 - m.latMean1)) * invNorm, 0.0, 1.0);
        return decodeDirectBC7(m, s0, s1);
    } else if (ubo.modes.x == 1) {
        vec4 a0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv1, ddx, ddy);
        vec4 b0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv2, ddx, ddy);
        vec4 c0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv3, ddx, ddy);
        vec4 a1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv1, ddx, ddy);
        vec4 b1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv2, ddx, ddy);
        vec4 c1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv3, ddx, ddy);
        vec4 y0 = clamp(m.latMean0 + (w.x * (a0 - m.latMean0) + w.y * (b0 - m.latMean0) + w.z * (c0 - m.latMean0)) * invNorm, 0.0, 1.0);
        vec4 y1 = clamp(m.latMean1 + (w.x * (a1 - m.latMean1) + w.y * (b1 - m.latMean1) + w.z * (c1 - m.latMean1)) * invNorm, 0.0, 1.0);
        return decodeRawRGBA8(y0, y1);
    } else {
        vec4 a = w.x * textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv1, ddx, ddy)
               + w.y * textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv2, ddx, ddy)
               + w.z * textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv3, ddx, ddy);
        vec4 n = w.x * textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv1, ddx, ddy)
               + w.y * textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv2, ddx, ddy)
               + w.z * textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv3, ddx, ddy);
        vec4 r = w.x * textureGrad(uTextures[nonuniformEXT(m.pad)], uv1, ddx, ddy)
               + w.y * textureGrad(uTextures[nonuniformEXT(m.pad)], uv2, ddx, ddy)
               + w.z * textureGrad(uTextures[nonuniformEXT(m.pad)], uv3, ddx, ddy);
        return decodeBCn(a, n, r);
    }
}

// Live-procedural multi-biome/feature height evaluation (Compute-vs-Cache benchmark baseline!)
vec4 evalLiveHeight(vec2 wp) {
    float h = 18.0 * snoise2(wp * 0.00045) + 9.0 * snoise2(wp * 0.00095 + vec2(37.2, -19.4));
    float volc = 0.0, crater = 0.0, editMask = 0.0;
    for (uint i = 0u; i < pc.numFeats; ++i) {
        vec2 mf = evalMacroFeature(feats[i], wp);
        h += mf.x;
        if (mf.y > 0.0) volc = max(volc, mf.y);
        if (mf.y < 0.0) crater = max(crater, -mf.y);
    }
    for (uint i = 0u; i < pc.numEdits; ++i) {
        vec2 de = evalDynEdit(edits[i], wp);
        h += de.x;
        editMask = max(editMask, de.y);
    }
    // 5 cascaded fBm octaves evaluated live per pixel
    h += 14.0 * snoise2(wp * 0.0022 + vec2(19.3, -11.7));
    h +=  7.2 * snoise2(wp * 0.0052 + vec2(38.6, -23.4));
    h +=  3.4 * snoise2(wp * 0.0115 + vec2(57.9, -35.1));
    h +=  1.45 * snoise2(wp * 0.026 + vec2(77.2, -46.8));
    h +=  0.55 * snoise2(wp * 0.062 + vec2(96.5, -58.5));
    return vec4(h, volc, crater, editMask);
}

void main() {
    vec3 V = normalize(ubo.camPos.xyz - vWorldPos);
    float dist = length(ubo.camPos.xyz - vWorldPos);

    vec3 albedo;
    vec3 N;
    float rough;
    float metal;
    float microBiome;

    if (ubo.modes.z == 1) {
        // LIVE-PROCEDURAL COMPUTE BASELINE: evaluates all features, edits, finite-diff normals,
        // and multi-biome strata LIVE per fragment (empirical Compute-vs-Cache benchmark!)
        vec2 wp = vWorldPos.xz;
        float eps = max(0.35, dist * 0.0025);
        vec4 c0 = evalLiveHeight(wp);
        float hR = evalLiveHeight(wp + vec2(eps, 0.0)).x;
        float hU = evalLiveHeight(wp + vec2(0.0, eps)).x;
        N = normalize(vec3(-(hR - c0.x) / eps, 1.0, -(hU - c0.x) / eps));
        float hC = c0.x;
        float slope = 1.0 - clamp(N.y, 0.0, 1.0);
        float nMacro = snoise2(wp * 0.0045) * 0.5 + 0.5;
        float nMeso  = snoise2(wp * 0.042 + vec2(11.3, -7.1)) * 0.5 + 0.5;
        float nFine  = snoise2(wp * 0.24 + vec2(-3.7, 19.2)) * 0.5 + 0.5;
        float strata = 0.5 + 0.5 * sin(hC * 0.36 + snoise2(wp * 0.018) * 2.2);

        vec3 colSand    = mix(vec3(0.56, 0.45, 0.31), vec3(0.66, 0.53, 0.37), nMeso * 0.6 + strata * 0.4);
        vec3 colMeadow  = mix(vec3(0.15, 0.28, 0.11), vec3(0.28, 0.39, 0.15), nMacro * 0.65 + nFine * 0.35);
        vec3 colGranite = mix(vec3(0.32, 0.31, 0.30), vec3(0.50, 0.46, 0.41), strata * 0.55 + nMeso * 0.45);
        vec3 colVolc    = mix(vec3(0.12, 0.115, 0.12), vec3(0.26, 0.20, 0.17), nMeso * 0.7 + nFine * 0.3);
        vec3 colSnow    = mix(vec3(0.76, 0.80, 0.86), vec3(0.88, 0.90, 0.94), nFine);
        vec3 colEjecta  = mix(vec3(0.42, 0.38, 0.33), vec3(0.54, 0.49, 0.43), nMeso);
        vec3 colScorch  = mix(vec3(0.09, 0.075, 0.07), vec3(0.34, 0.17, 0.10), smoothstep(0.35, 0.90, nFine) * 0.55);

        float wMeadow = smoothstep(-2.0, 14.0, hC) * (1.0 - smoothstep(78.0, 125.0, hC)) * (1.0 - smoothstep(0.12, 0.34, slope));
        float wCliff  = smoothstep(0.16, 0.42, slope);
        float wSnow   = smoothstep(115.0 + (nMacro - 0.5) * 28.0, 165.0, hC) * (1.0 - smoothstep(0.32, 0.58, slope));
        albedo = mix(colSand, colMeadow, wMeadow);
        albedo = mix(albedo, colGranite, clamp(wCliff + smoothstep(65.0, 118.0, hC) * 0.55, 0.0, 1.0));
        albedo = mix(albedo, colVolc, clamp(c0.y * (0.70 + 0.30 * nMeso), 0.0, 1.0));
        albedo = mix(albedo, colEjecta, clamp(c0.z * 0.65, 0.0, 1.0));
        albedo = mix(albedo, colSnow, wSnow);
        albedo = mix(albedo, colScorch, clamp(c0.w * 0.88, 0.0, 1.0));
        rough = clamp(mix(0.84, 0.46, wSnow) + (nFine - 0.5) * 0.10, 0.25, 0.98);
        metal = 0.0;
        microBiome = mix(0.05, 0.70, wCliff);
    } else {
        // CACHED QUADTREE TILE PATH: O(1) tile fetch regardless of feature/edit count!
        PBRSample tile = sampleMatDirect(vMatIdx, vTileUV);
        albedo = tile.albedo;
        // Reconstruct world terrain normal from packed (nx, nz)
        N = normalize(vec3(tile.normalTS.x, tile.normalTS.z, tile.normalTS.y));
        rough = tile.rough;
        metal = tile.metal;
        microBiome = tile.ch7;
    }

    // Close-range (< 70 m) latent-space hex-tiled micro-grain detail from palette (mats 0..4)!
    float detailFade = 1.0 - smoothstep(14.0, 72.0, dist);
    if (detailFade > 0.005) {
        vec2 microUV = vWorldPos.xz * 0.38;
        vec2 ddx = dFdx(microUV);
        vec2 ddy = dFdy(microUV);

        // Pick 2 adjacent palette materials based on microBiome selector in [0, 1]
        uint mA, mB;
        float t;
        if (microBiome < 0.35) {
            mA = 2u; mB = 4u; t = clamp(microBiome / 0.35, 0.0, 1.0); // sandstone -> moss/lichen
        } else if (microBiome < 0.70) {
            mA = 4u; mB = 0u; t = clamp((microBiome - 0.35) / 0.35, 0.0, 1.0); // moss -> granite
        } else {
            mA = 0u; mB = 1u; t = clamp((microBiome - 0.70) / 0.30, 0.0, 1.0); // granite -> basalt
        }

        PBRSample sA = sampleMatHex(mA, microUV, ddx, ddy);
        PBRSample sB = sampleMatHex(mB, microUV, ddx, ddy);
        float hb = heightBlendFactor(sA.ch7, sB.ch7, t, 0.22);

        vec3 dAlb = mix(sA.albedo, sB.albedo, hb);
        vec3 dNrm = normalize(mix(sA.normalTS, sB.normalTS, hb));
        float dRgh = mix(sA.rough, sB.rough, hb);

        // Modulate macro tile color with detail grain & RNM normal perturbation
        albedo = clamp(albedo * mix(vec3(1.0), dAlb * 1.95, 0.62 * detailFade), 0.0, 1.0);
        rough  = clamp(mix(rough, dRgh, 0.72 * detailFade), 0.08, 0.98);
        // Convert terrain N (Y-up) into Z-up for RNM, perturb, and swizzle back
        vec3 nZup = vec3(N.x, N.z, max(N.y, 0.05));
        vec3 nPert = blendNormalsRNM(nZup, dNrm, 0.75 * detailFade);
        N = normalize(vec3(nPert.x, max(nPert.z, 0.05), nPert.y));

        // On-demand pure-ALU analytical 3D blue-noise sub-texel grit (fwidth-faded, 0 VRAM!)
        float bn = blueNoise3DMicro(vWorldPos, 32.0);
        albedo = clamp(albedo + vec3(bn * 0.08 * detailFade), 0.0, 1.0);
        rough  = clamp(rough - bn * 0.14 * detailFade, 0.08, 0.98);
    }

    vec3 relPos = vWorldPos - ubo.camPos.xyz;
    vec3 col = shadePBR(relPos, N, V, albedo, rough, metal,
                        normalize(ubo.sunDir.xyz), ubo.sunCol.rgb, ubo.camPos.w, 0.0);
    outColor = vec4(col, 1.0);
}
)GLSL";
    return s;
}

// -----------------------------------------------------------------------------
// 3. 3D Destructible Solids & Foliage/Bark Shader
//    Vertex layout (48 bytes):
//      vec3 pos, vec3 normal, vec3 localPos, vec2 uv, float crustMask
//    Solid types (via push constant):
//      0 = Fractured/Cut Rock (3D strata/veins + biplanar weathered crust vs fresh granite interior + 3D blue-noise sparkle)
//      1 = Sawn Wood Plank / Cut Log (analytically band-limited 3D cylindrical rings + knots + biplanar wood fiber + outer bark)
//      2 = Tree Bark Trunk / Branches (cylindrical UV bark + stochastic instance offset)
//      3 = Tree Leaf Cluster Cards (alpha cutout in ch6 + sunlit subsurface translucency in ch7)
//      4 = Diagnostic Material Showcase Plane (for naive vs hex-tiling and box vs Toksvig mip sheets!)
// -----------------------------------------------------------------------------
inline const char* SHADER_SOLID_VERT = R"GLSL(
#version 460
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inLocalPos;
layout(location = 3) in vec2 inUV;
layout(location = 4) in float inCrustMask;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 invViewProj;
    vec4 camPos;
    vec4 sunDir;
    vec4 sunCol;
    ivec4 modes;
} ubo;

layout(push_constant) uniform SolidPC {
    mat4 model;
    uint solidType;
    uint matA;
    uint matB;
    float param0; // seed / uvScale
} pc;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vWorldNormal;
layout(location = 2) out vec3 vLocalPos;
layout(location = 3) out vec3 vLocalNormal;
layout(location = 4) out vec2 vUV;
layout(location = 5) out float vCrustMask;

void main() {
    vec4 wp = pc.model * vec4(inPos, 1.0);
    vWorldPos = wp.xyz;
    vWorldNormal = normalize(mat3(pc.model) * inNormal);
    vLocalPos = inLocalPos;
    vLocalNormal = normalize(inNormal);
    vUV = inUV;
    vCrustMask = inCrustMask;
    gl_Position = ubo.viewProj * wp;
}
)GLSL";

inline std::string build_shader_solid_frag() {
    std::string s = R"GLSL(
#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vWorldNormal;
layout(location = 2) in vec3 vLocalPos;
layout(location = 3) in vec3 vLocalNormal;
layout(location = 4) in vec2 vUV;
layout(location = 5) in float vCrustMask;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 invViewProj;
    vec4 camPos;
    vec4 sunDir;
    vec4 sunCol;
    ivec4 modes; // x=texMode, y=hexEnable, z=unused, w=toksvigDiag
} ubo;

)GLSL";
    s += procmat::GLSL_ANALYTICAL_BLUE_NOISE;
    s += planet::GLSL_PLANET_NOISE_AND_FEATURES;
    s += GLSL_PLANET_COMMON;
    s += R"GLSL(
layout(std430, set = 0, binding = 1) readonly buffer MatBuf { PlanetMat mats[]; };
layout(set = 0, binding = 3) uniform sampler2D uTextures[];

layout(push_constant) uniform SolidPC {
    mat4 model;
    uint solidType;
    uint matA;
    uint matB;
    float param0;
} pc;

PBRSample sampleMatHex(uint matIdx, vec2 uv, vec2 ddx, vec2 ddy) {
    PlanetMat m = mats[matIdx];
    if (ubo.modes.y == 0) {
        if (ubo.modes.x == 0) {
            vec4 s0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv, ddx, ddy);
            vec4 s1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv, ddx, ddy);
            return decodeDirectBC7(m, s0, s1);
        } else if (ubo.modes.x == 1) {
            vec4 y0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv, ddx, ddy);
            vec4 y1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv, ddx, ddy);
            return decodeRawRGBA8(y0, y1);
        } else {
            vec4 a = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv, ddx, ddy);
            vec4 n = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv, ddx, ddy);
            vec4 r = textureGrad(uTextures[nonuniformEXT(m.pad)], uv, ddx, ddy);
            return decodeBCn(a, n, r);
        }
    }

    vec2 v1, v2, v3;
    vec3 w;
    hexTriangleGrid(uv, v1, v2, v3, w);
    vec2 uv1 = uv + hexHash2(v1);
    vec2 uv2 = uv + hexHash2(v2);
    vec2 uv3 = uv + hexHash2(v3);
    float invNorm = inversesqrt(max(dot(w, w), 1e-4));

    if (ubo.modes.x == 0) {
        vec4 a0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv1, ddx, ddy);
        vec4 b0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv2, ddx, ddy);
        vec4 c0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv3, ddx, ddy);
        vec4 a1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv1, ddx, ddy);
        vec4 b1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv2, ddx, ddy);
        vec4 c1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv3, ddx, ddy);
        vec4 s0 = clamp(m.latMean0 + (w.x * (a0 - m.latMean0) + w.y * (b0 - m.latMean0) + w.z * (c0 - m.latMean0)) * invNorm, 0.0, 1.0);
        vec4 s1 = clamp(m.latMean1 + (w.x * (a1 - m.latMean1) + w.y * (b1 - m.latMean1) + w.z * (c1 - m.latMean1)) * invNorm, 0.0, 1.0);
        return decodeDirectBC7(m, s0, s1);
    } else if (ubo.modes.x == 1) {
        vec4 a0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv1, ddx, ddy);
        vec4 b0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv2, ddx, ddy);
        vec4 c0 = textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv3, ddx, ddy);
        vec4 a1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv1, ddx, ddy);
        vec4 b1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv2, ddx, ddy);
        vec4 c1 = textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv3, ddx, ddy);
        vec4 y0 = clamp(m.latMean0 + (w.x * (a0 - m.latMean0) + w.y * (b0 - m.latMean0) + w.z * (c0 - m.latMean0)) * invNorm, 0.0, 1.0);
        vec4 y1 = clamp(m.latMean1 + (w.x * (a1 - m.latMean1) + w.y * (b1 - m.latMean1) + w.z * (c1 - m.latMean1)) * invNorm, 0.0, 1.0);
        return decodeRawRGBA8(y0, y1);
    } else {
        vec4 a = w.x * textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv1, ddx, ddy)
               + w.y * textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv2, ddx, ddy)
               + w.z * textureGrad(uTextures[nonuniformEXT(m.tex0Idx)], uv3, ddx, ddy);
        vec4 n = w.x * textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv1, ddx, ddy)
               + w.y * textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv2, ddx, ddy)
               + w.z * textureGrad(uTextures[nonuniformEXT(m.tex1Idx)], uv3, ddx, ddy);
        vec4 r = w.x * textureGrad(uTextures[nonuniformEXT(m.pad)], uv1, ddx, ddy)
               + w.y * textureGrad(uTextures[nonuniformEXT(m.pad)], uv2, ddx, ddy)
               + w.z * textureGrad(uTextures[nonuniformEXT(m.pad)], uv3, ddx, ddy);
        return decodeBCn(a, n, r);
    }
}

// Inigo Quilez Biplanar Mapping (only 2 major projections instead of 3!) + Latent Hex-Tiling
PBRSample sampleBiplanar(uint matIdx, vec3 p, vec3 n, float scale) {
    vec3 ps = p * scale;
    vec3 dpdx = dFdx(ps);
    vec3 dpdy = dFdy(ps);
    vec3 an = abs(n);

    // Major axis (ma) and median axis (me)
    ivec3 ma = (an.x > an.y && an.x > an.z) ? ivec3(0, 1, 2) :
               (an.y > an.z)                ? ivec3(1, 2, 0) : ivec3(2, 0, 1);
    ivec3 mi = (an.x < an.y && an.x < an.z) ? ivec3(0, 1, 2) :
               (an.y < an.z)                ? ivec3(1, 2, 0) : ivec3(2, 0, 1);
    ivec3 me = ivec3(3) - mi - ma;

    vec2 uvA = vec2(ps[ma.y], ps[ma.z]);
    vec2 dxA = vec2(dpdx[ma.y], dpdx[ma.z]);
    vec2 dyA = vec2(dpdy[ma.y], dpdy[ma.z]);

    vec2 uvB = vec2(ps[me.y], ps[me.z]);
    vec2 dxB = vec2(dpdx[me.y], dpdx[me.z]);
    vec2 dyB = vec2(dpdy[me.y], dpdy[me.z]);

    PBRSample sA = sampleMatHex(matIdx, uvA, dxA, dyA);
    PBRSample sB = sampleMatHex(matIdx, uvB, dxB, dyB);

    vec2 w = vec2(an[ma.x], an[me.x]);
    w = clamp((w - 0.5773) / (1.0 - 0.5773), 0.0, 1.0);
    w = pow(w, vec2(4.0));
    float wSum = max(w.x + w.y, 1e-4);
    float tB = w.y / wSum;

    PBRSample outP;
    outP.albedo   = mix(sA.albedo, sB.albedo, tB);
    outP.normalTS = normalize(mix(sA.normalTS, sB.normalTS, tB));
    outP.rough    = mix(sA.rough, sB.rough, tB);
    outP.metal    = mix(sA.metal, sB.metal, tB);
    outP.ch7      = mix(sA.ch7, sB.ch7, tB);
    return outP;
}

// Compute screen-space cotangent frame for arbitrary UV/biplanar bump perturbation
vec3 perturbWorldNormal(vec3 N, vec3 p, vec2 uv, vec3 mapN, float str) {
    vec3 dp1 = dFdx(p);
    vec3 dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invMax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    mat3 TBN = mat3(T * invMax, B * invMax, N);
    vec3 nPert = normalize(vec3(mapN.xy * str, max(mapN.z, 0.15)));
    return normalize(TBN * nPert);
}

void main() {
    vec3 V = normalize(ubo.camPos.xyz - vWorldPos);
    vec3 N = normalize(vWorldNormal);
    vec3 LN = normalize(vLocalNormal);
    vec3 LP = vLocalPos;

    vec3 albedo = vec3(0.5);
    float rough = 0.7;
    float metal = 0.0;
    float translucency = 0.0;

    if (pc.solidType == 0u) {
        // =====================================================================
        // SOLID TYPE 0: Fractured / Cut Boulder (3D Destructible Rock)
        //   - Exterior crust (vCrustMask -> 1): weathered moss/basalt + lichen patina
        //   - Fresh cut interior (vCrustMask -> 0): crystalline granite + 3D strata +
        //     sinuous quartz mineral veins + analytical 3D blue-noise crystal sparkle!
        // =====================================================================
        PBRSample sInner = sampleBiplanar(pc.matA, LP, LN, 1.15); // PMAT_GRANITE_GRAIN
        PBRSample sCrust = sampleBiplanar(pc.matB, LP, LN, 0.95); // PMAT_BASALT / MOSS

        // Analytical 3D sedimentary strata & sinuous quartz veins (pure ALU, seamless across any cut!)
        float warp = snoise2(LP.xz * 1.4 + LP.y * 0.7 + vec2(pc.param0)) * 0.28
                   + snoise2(LP.xy * 3.1 - LP.z * 1.3) * 0.10;
        float strataPhase = (LP.y * 2.4 + LP.x * 0.55 + warp) * 6.2831853;
        float strataFw = fwidth(strataPhase);
        float strataBand = 0.5 + 0.5 * sin(strataPhase) * exp(-0.18 * strataFw * strataFw);

        // Crisp white quartz vein cutting through the 3D rock volume
        float veinCoord = LP.x * 0.85 - LP.y * 0.52 + LP.z * 0.35 + warp * 0.65;
        float veinDist = abs(fract(veinCoord * 0.75 + 0.5) - 0.5);
        float veinMask = 1.0 - smoothstep(0.012, 0.045, veinDist);

        // Fresh interior color & roughness
        vec3 innerAlb = sInner.albedo * mix(vec3(0.86, 0.84, 0.82), vec3(1.18, 1.13, 1.06), strataBand);
        innerAlb = mix(innerAlb, vec3(0.86, 0.84, 0.80), veinMask * 0.78);
        float innerRgh = mix(sInner.rough, 0.32, veinMask * 0.65);

        // Weathered exterior crust: moss clings on upward-facing exterior surfaces!
        float topMoss = smoothstep(0.35, 0.82, N.y) * smoothstep(0.45, 0.85, vCrustMask);
        vec3 crustAlb = mix(sCrust.albedo * vec3(0.75, 0.72, 0.68), vec3(0.24, 0.36, 0.14), topMoss * 0.55);
        float crustRgh = mix(sCrust.rough, 0.90, topMoss * 0.5);

        // Height-blended transition right along the fracture bevel!
        float hb = heightBlendFactor(sInner.ch7, sCrust.ch7, clamp(vCrustMask, 0.0, 1.0), 0.18);
        albedo = mix(innerAlb, crustAlb, hb);
        rough  = mix(innerRgh, crustRgh, hb);
        metal  = mix(sInner.metal, sCrust.metal, hb);

        // Biplanar detail normal perturbation
        vec3 dN = normalize(mix(sInner.normalTS, sCrust.normalTS, hb));
        vec2 domUV = (abs(LN.y) > abs(LN.x) && abs(LN.y) > abs(LN.z)) ? LP.xz :
                     (abs(LN.x) > abs(LN.z) ? LP.yz : LP.xy);
        N = perturbWorldNormal(N, vWorldPos, domUV * 1.15, dN, 0.85);

        // Analytical 3D blue-noise crystalline micro-sparkle (pure ALU, fwidth-faded!)
        float sparkle = blueNoise3DMicro(LP, 64.0);
        float freshMask = 1.0 - hb;
        albedo = clamp(albedo + vec3(sparkle * 0.12 * freshMask), 0.0, 1.0);
        rough  = clamp(rough - max(0.0, sparkle) * 0.32 * freshMask, 0.12, 0.96);
    } else if (pc.solidType == 1u) {
        // =====================================================================
        // SOLID TYPE 1: Sawn Wood Plank / Cut Log (3D Procedural Timber)
        //   - Analytically band-limited 3D cylindrical growth rings around log Y-axis
        //     + localized 3D knot warps + heartwood/sapwood gradient!
        //   - Combined with biplanar latent-hex-tiled PMAT_WOOD_FIBER (+ bark on outer shell)
        //     so oblique cuts automatically reveal cathedral grain arches!
        // =====================================================================
        vec3 pLog = LP; // Log axis runs along local Z (length); radial cross-section is XY!
        // Organic pith wander along log length
        vec2 pith = vec2(0.04 * sin(pLog.z * 1.1 + pc.param0), 0.03 * cos(pLog.z * 0.85 - pc.param0));
        vec2 rel = pLog.xy - pith;

        // Localized 3D wood knot warp (realistic branch whorl!)
        vec3 knotPos = vec3(0.08, 0.03, 0.35 * sin(pc.param0 + 1.2));
        float dKnot = length(pLog - knotPos);
        float knotPull = exp(-dKnot * dKnot * 24.0);
        float r = length(rel) + 0.065 * knotPull
                + 0.012 * snoise2(vec2(atan(rel.y, rel.x) * 2.5, pLog.z * 1.2 + pc.param0));

        // Analytically band-limited annual growth rings (zero aliasing via fwidth!)
        float ringFreq = 46.0;
        float ringPhase = r * ringFreq * 6.2831853;
        float ringFw = fwidth(ringPhase);
        float aa = exp(-0.16 * ringFw * ringFw);
        // Asymmetric latewood (dark dense winter band) vs earlywood (lighter porous spring band)
        float rawWave = sin(ringPhase) + 0.35 * sin(2.0 * ringPhase);
        float latewood = clamp(0.5 + 0.5 * rawWave * aa, 0.0, 1.0);
        latewood = smoothstep(0.32, 0.82, latewood);
        float knotCore = smoothstep(0.14, 0.04, dKnot);

        // Heartwood (rich amber-brown center) -> Sapwood (creamy golden outer rings)
        float sapwood = smoothstep(0.16, 0.34, r);
        vec3 colEarly = mix(vec3(0.62, 0.42, 0.24), vec3(0.79, 0.63, 0.41), sapwood);
        vec3 colLate  = mix(vec3(0.32, 0.19, 0.10), vec3(0.52, 0.35, 0.20), sapwood);
        vec3 ringCol  = mix(colEarly, colLate, latewood);
        ringCol = mix(ringCol, vec3(0.22, 0.12, 0.06), knotCore * 0.85);

        // Combine with biplanar JTC-Direct-BC7 wood fiber & pore micro-grain!
        // Stretch fiber UVs along log axis Z so tracheid pores run parallel to the grain
        vec3 fiberCoord = vec3(pLog.x * 2.4, pLog.y * 2.4, pLog.z * 0.75);
        PBRSample sFiber = sampleBiplanar(pc.matA, fiberCoord, LN, 1.0); // PMAT_WOOD_FIBER

        vec3 woodAlb = clamp(ringCol * (sFiber.albedo / vec3(0.58, 0.45, 0.31)), 0.0, 1.0);
        float woodRgh = clamp(mix(sFiber.rough, sFiber.rough * 0.72, latewood), 0.22, 0.92);
        vec3 woodN = sFiber.normalTS;

        // If vCrustMask > 0 (unbroken log exterior), blend seamlessly to PMAT_TREE_BARK!
        if (vCrustMask > 0.01) {
            vec2 barkUV = vec2(atan(rel.y, rel.x) * 0.48, pLog.z * 0.85);
            PBRSample sBark = sampleMatHex(pc.matB, barkUV, dFdx(barkUV), dFdy(barkUV));
            float mB = smoothstep(0.15, 0.85, vCrustMask);
            albedo = mix(woodAlb, sBark.albedo, mB);
            rough  = mix(woodRgh, sBark.rough, mB);
            woodN  = normalize(mix(woodN, sBark.normalTS, mB));
        } else {
            albedo = woodAlb;
            rough  = woodRgh;
        }
        vec2 domUV = (abs(LN.z) > 0.65) ? pLog.xy * 2.4 : vec2(pLog.x + pLog.y, pLog.z * 0.75);
        N = perturbWorldNormal(N, vWorldPos, domUV, woodN, 0.65);

        // Subtle analytical blue-noise micro-saw grain
        float bn = blueNoise3DMicro(LP, 80.0);
        albedo = clamp(albedo + vec3(bn * 0.04), 0.0, 1.0);
    } else if (pc.solidType == 2u) {
        // =====================================================================
        // SOLID TYPE 2: Tree Trunk & Branches (Cylindrical UV Bark)
        // =====================================================================
        vec2 uv = vUV + vec2(pc.param0 * 0.37, pc.param0 * 0.19);
        PBRSample s = sampleMatHex(pc.matA, uv, dFdx(uv), dFdy(uv));
        albedo = s.albedo;
        rough  = s.rough;
        metal  = s.metal;
        N = perturbWorldNormal(N, vWorldPos, uv, s.normalTS, 1.05);
    } else if (pc.solidType == 3u) {
        // =====================================================================
        // SOLID TYPE 3: Foliage Leaf Cluster Cards (Alpha Cutout + Translucency)
        // =====================================================================
        PlanetMat m = mats[pc.matA];
        PBRSample s;
        if (ubo.modes.x == 0) {
            vec4 s0 = texture(uTextures[nonuniformEXT(m.tex0Idx)], vUV);
            vec4 s1 = texture(uTextures[nonuniformEXT(m.tex1Idx)], vUV);
            s = decodeDirectBC7(m, s0, s1);
        } else if (ubo.modes.x == 1) {
            vec4 y0 = texture(uTextures[nonuniformEXT(m.tex0Idx)], vUV);
            vec4 y1 = texture(uTextures[nonuniformEXT(m.tex1Idx)], vUV);
            s = decodeRawRGBA8(y0, y1);
        } else {
            vec4 a = texture(uTextures[nonuniformEXT(m.tex0Idx)], vUV);
            vec4 n = texture(uTextures[nonuniformEXT(m.tex1Idx)], vUV);
            vec4 r = texture(uTextures[nonuniformEXT(m.pad)], vUV);
            s = decodeBCn(a, n, r);
        }
        // ch6 holds crisp alpha cutout!
        if (s.metal < 0.42) discard;
        if (!gl_FrontFacing) N = -N;
        albedo = s.albedo * (0.86 + 0.28 * fract(pc.param0 * 1.618));
        rough  = s.rough;
        metal  = 0.0;
        translucency = s.ch7; // ch7 holds backlit leaf translucency!
        N = perturbWorldNormal(N, vWorldPos, vUV, s.normalTS, 0.70);
    } else {
        // =====================================================================
        // SOLID TYPE 4: Diagnostic Plane (Naive vs Hex-Tiling / Box vs Toksvig Mip)
        // =====================================================================
        vec2 uv = vUV * pc.param0;
        PBRSample s = sampleMatHex(pc.matA, uv, dFdx(uv), dFdy(uv));
        albedo = s.albedo;
        rough  = s.rough;
        metal  = s.metal;
        N = perturbWorldNormal(N, vWorldPos, uv, s.normalTS, 1.0);
    }

    vec3 relPos = vWorldPos - ubo.camPos.xyz;
    vec3 col = shadePBR(relPos, N, V, albedo, rough, metal,
                        normalize(ubo.sunDir.xyz), ubo.sunCol.rgb, ubo.camPos.w, translucency);
    outColor = vec4(col, 1.0);
}
)GLSL";
    return s;
}

} // namespace planet_shaders
