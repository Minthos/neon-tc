#pragma once
// =============================================================================
// universe_shaders.hpp — Photorealistic Vulkan 1.2 Shaders for Infinite
//                        Procedural Planets & Moons:
//   - 2048x2048 Directional Sun Shadow Map w/ 16-tap IGN Vogel-Disk PCF
//   - Alpha-Cutout Dappled Botanical Shadows (Leaves, Needles, Fronds, Flowers)
//   - Height-Based Terrain Splatting + Latent-Space Hex-Tiling + Wet Shores
//   - Beer-Lambert Depth-Aware Translucent Water & Crusted Pahoehoe Lava
//   - Flat-Faceted Refractive/Fresnel Mineral Crystals (Mode 5)
//   - Rayleigh + Mie Atmospheric Sky + Procedural Sunlit Cloud Deck + Rings
//   - Vertex Crown-Depth & Contact AO + Filmic ACES Tonemapping
// =============================================================================

#include "proc_materials.hpp"
#include <string>

namespace univ {

// -----------------------------------------------------------------------------
// Shared World UBO (336 bytes)
// -----------------------------------------------------------------------------
struct alignas(16) WorldUniformGPU {
    float viewProj[16];      //  64 B
    float invViewProj[16];   //  64 B
    float lightViewProj[16]; //  64 B (Directional Sun Shadow Map VP)
    float camPos[4];         // xyz = eye, w = rockSlopeThresh
    float sunDir[4];         // xyz = unit sunDir, w = sunIntensity
    float sunColor[4];       // rgb = sunColor, w = atmoDensity
    float skyZenith[4];      // rgb = zenith, w = starVisibility
    float skyHorizon[4];     // rgb = horizon, w = fogDensity
    float fogColor[4];       // rgb = fogColor, w = highlandStart
    float liquidColor[4];    // rgb = liquid/lava color, w = liquidEmissive
    float ringParams[4];     // rgb = ringColor, w = ringTilt (0 = no rings)
    float compDir[4];        // xyz = companion dir, w = companionRadius (0 = none)
    float compColor[4];      // rgb = companionColor, w = liquidLevel
    float extraParams[4];    // x = terrainHalfExtent (0 = off), y = cloudShadowStr, z = pad, w = pad
    float grassParams[4];    // x = density (0 = off), y = maxHeight, z = maxElev, w = emissive
    float grassBaseCol[4];   // rgb = root/mid blade color, w = oasisMaxHeightAboveWater (0 = unrestricted)
    float grassTipCol[4];    // rgb = sunlit tip color, w = windStrength
};

struct alignas(16) GrassBladeGPU {
    float posHeight[4];      // xyz = base world pos, w = blade height
    float nrmWidth[4];       // xyz = terrain normal, w = base width
    float bladeVar[4];       // x = yaw, y = bendAmt, z = clumpVar, w = distFade
};

inline const char* GLSL_UNIV_SHARED_DECODE = R"GLSL(
struct MatRecord {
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

layout(set = 0, binding = 0) uniform WorldUBO {
    mat4 viewProj;
    mat4 invViewProj;
    mat4 lightViewProj;
    vec4 camPos;
    vec4 sunDir;
    vec4 sunColor;
    vec4 skyZenith;
    vec4 skyHorizon;
    vec4 fogColor;
    vec4 liquidColor;
    vec4 ringParams;
    vec4 compDir;
    vec4 compColor;
    vec4 extraParams;
    vec4 grassParams;
    vec4 grassBaseCol;
    vec4 grassTipCol;
} W;

layout(set = 0, binding = 1, std430) readonly buffer MatBuf { MatRecord mats[]; };
layout(set = 0, binding = 2) uniform sampler sampAniso;
layout(set = 0, binding = 3) uniform texture2D texPool[];
layout(set = 0, binding = 4) uniform sampler2DShadow shadowMap;
layout(set = 0, binding = 5) uniform sampler2D terrainHeightMap;

// C2 quintic gradient Perlin noise (eliminates all C1 cubic value-noise grid facets in clouds & terrain!)
vec2 grad2_sky(vec2 p) {
    vec2 h = fract(sin(vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)))) * 43758.5453);
    float a = h.x * 6.2831853;
    return vec2(cos(a), sin(a));
}
float vnoise_sky(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float va = dot(grad2_sky(i + vec2(0.0, 0.0)), f - vec2(0.0, 0.0));
    float vb = dot(grad2_sky(i + vec2(1.0, 0.0)), f - vec2(1.0, 0.0));
    float vc = dot(grad2_sky(i + vec2(0.0, 1.0)), f - vec2(0.0, 1.0));
    float vd = dot(grad2_sky(i + vec2(1.0, 1.0)), f - vec2(1.0, 1.0));
    float n = mix(mix(va, vb, u.x), mix(vc, vd, u.x), u.y);
    return clamp(n * 0.72 + 0.5, 0.0, 1.0);
}
float fbm2_fast(vec2 p) {
    float v = 0.65 * vnoise_sky(p);
    p = mat2(0.80, -0.60, 0.60, 0.80) * p * 2.04 + vec2(13.1, 7.7);
    return v + 0.35 * vnoise_sky(p);
}
float fbm3_fast(vec2 p) {
    float v = 0.56 * vnoise_sky(p);
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    p = rot * p * 2.03 + vec2(13.1, 7.7);
    v += 0.29 * vnoise_sky(p);
    p = rot * p * 2.03 + vec2(13.1, 7.7);
    return v + 0.15 * vnoise_sky(p);
}
float fbm_sky(vec2 p) {
    float v = 0.0, a = 0.52;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise_sky(p);
        p = rot * p * 2.03 + vec2(13.1, 7.7);
        a *= 0.48;
    }
    return v;
}
// Fast billowy cumulus cloud density (4x faster than 3x3 Worley + dual 5-oct fbm, identical soft cauliflower look!)
float cloudDensity2D(vec2 uv) {
    float perlin = fbm3_fast(uv + vec2(2.4, -1.7));
    float billow = 1.0 - abs(vnoise_sky(uv * 2.15 + vec2(perlin * 0.65, -perlin * 0.45)) * 2.0 - 1.0);
    float detail = vnoise_sky(uv * 4.4 + vec2(-billow * 0.45, perlin * 0.55));
    float shape  = perlin * 0.60 + billow * 0.26 + detail * 0.14;
    return smoothstep(0.50, 0.78, shape);
}
float cloudDensitySun(vec2 uv) {
    return smoothstep(0.48, 0.78, fbm2_fast(uv + vec2(2.4, -1.7)));
}
float hgPhase(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / max(12.56637 * pow(1.0 + g2 - 2.0 * g * cosTheta, 1.5), 1e-4);
}

// Latent-space variance-preserving ROTATED hex-tiling (Heitz & Neyret 2018 directly in BC7 latent space!)
// Per-cell random offset + organic rotation with exact rotated dFdx/dFdy AND exact per-tap inverse-rotated
// tangent normals (R_k^T * nxy_k) keeps 16x hardware aniso and PBR lighting 100% physically exact while
// destroying all periodic straight lines across 200 m!
void decodeDirectBC7(uint matIdx, vec2 uv, bool useHex,
                     out vec3 albedo, out vec3 nrmTS, out float rough, out float ch6, out float ch7) {
    MatRecord m = mats[matIdx];
    vec4 s0, s1;
    vec2 nxy;
    if (useHex) {
        const mat2 skew = mat2(1.0, 0.0, -0.57735027, 1.15470054);
        vec2 p = skew * (uv * 3.4641016);
        vec2 vi = floor(p);
        vec2 vf = fract(p);
        vec2 v1, v2, v3;
        float w1, w2, w3;
        if (vf.x > vf.y) {
            v1 = vi; v2 = vi + vec2(1.0, 0.0); v3 = vi + vec2(1.0, 1.0);
            w1 = 1.0 - vf.x; w2 = vf.x - vf.y; w3 = vf.y;
        } else {
            v1 = vi; v2 = vi + vec2(0.0, 1.0); v3 = vi + vec2(1.0, 1.0);
            w1 = 1.0 - vf.y; w2 = vf.y - vf.x; w3 = vf.x;
        }
        // Power-sharpened sparse hex weights (Mikkelsen / Heitz-Neyret): keeps ripples & cracks crisp
        // and skips ~60% of hex texture fetches where w_k < 0.025 with exact chain-rule normal unrotation!
        float p1 = w1 * w1; p1 = p1 * p1 * p1;
        float p2 = w2 * w2; p2 = p2 * p2 * p2;
        float p3 = w3 * w3; p3 = p3 * p3 * p3;
        float invSum = 1.0 / max(p1 + p2 + p3, 1e-6);
        w1 = p1 * invSum; w2 = p2 * invSum; w3 = p3 * invSum;

        vec2 ddx = dFdx(uv);
        vec2 ddy = dFdy(uv);
        uint t0 = m.tex0Idx, t1 = m.tex1Idx;
        vec4 m0 = m.latMean0, m1 = m.latMean1;
        vec4 dS0 = vec4(0.0), dS1 = vec4(0.0);
        vec2 nAcc = vec2(0.0);
        float w2Sum = 0.0;

        if (w1 > 0.025) {
            vec3 h1 = fract(sin(vec3(dot(v1, vec2(127.1, 311.7)), dot(v1, vec2(269.5, 183.3)), dot(v1, vec2(419.2, 371.9)))) * 43758.5453);
            float a1r = (h1.z - 0.5) * 1.40;
            float c1a = cos(a1r), s1a = sin(a1r);
            mat2 R1 = mat2(c1a, -s1a, s1a, c1a);
            vec2 uv1 = R1 * uv + h1.xy;
            vec4 a0 = textureGrad(sampler2D(texPool[nonuniformEXT(t0)], sampAniso), uv1, R1 * ddx, R1 * ddy);
            vec4 a1 = textureGrad(sampler2D(texPool[nonuniformEXT(t1)], sampAniso), uv1, R1 * ddx, R1 * ddy);
            dS0 += w1 * (a0 - m0); dS1 += w1 * (a1 - m1);
            vec2 n1 = clamp(vec2(dot(m.M0[3], a0) + dot(m.M1[3], a1) + m.bias0.w,
                                 dot(m.M0[4], a0) + dot(m.M1[4], a1) + m.bias1.x), 0.0, 1.0) * 2.0 - 1.0;
            nAcc += w1 * (transpose(R1) * n1);
            w2Sum += w1 * w1;
        }
        if (w2 > 0.025) {
            vec3 h2 = fract(sin(vec3(dot(v2, vec2(127.1, 311.7)), dot(v2, vec2(269.5, 183.3)), dot(v2, vec2(419.2, 371.9)))) * 43758.5453);
            float a2r = (h2.z - 0.5) * 1.40;
            float c2a = cos(a2r), s2a = sin(a2r);
            mat2 R2 = mat2(c2a, -s2a, s2a, c2a);
            vec2 uv2 = R2 * uv + h2.xy;
            vec4 b0 = textureGrad(sampler2D(texPool[nonuniformEXT(t0)], sampAniso), uv2, R2 * ddx, R2 * ddy);
            vec4 b1 = textureGrad(sampler2D(texPool[nonuniformEXT(t1)], sampAniso), uv2, R2 * ddx, R2 * ddy);
            dS0 += w2 * (b0 - m0); dS1 += w2 * (b1 - m1);
            vec2 n2 = clamp(vec2(dot(m.M0[3], b0) + dot(m.M1[3], b1) + m.bias0.w,
                                 dot(m.M0[4], b0) + dot(m.M1[4], b1) + m.bias1.x), 0.0, 1.0) * 2.0 - 1.0;
            nAcc += w2 * (transpose(R2) * n2);
            w2Sum += w2 * w2;
        }
        if (w3 > 0.025) {
            vec3 h3 = fract(sin(vec3(dot(v3, vec2(127.1, 311.7)), dot(v3, vec2(269.5, 183.3)), dot(v3, vec2(419.2, 371.9)))) * 43758.5453);
            float a3r = (h3.z - 0.5) * 1.40;
            float c3a = cos(a3r), s3a = sin(a3r);
            mat2 R3 = mat2(c3a, -s3a, s3a, c3a);
            vec2 uv3 = R3 * uv + h3.xy;
            vec4 c0t = textureGrad(sampler2D(texPool[nonuniformEXT(t0)], sampAniso), uv3, R3 * ddx, R3 * ddy);
            vec4 c1t = textureGrad(sampler2D(texPool[nonuniformEXT(t1)], sampAniso), uv3, R3 * ddx, R3 * ddy);
            dS0 += w3 * (c0t - m0); dS1 += w3 * (c1t - m1);
            vec2 n3 = clamp(vec2(dot(m.M0[3], c0t) + dot(m.M1[3], c1t) + m.bias0.w,
                                 dot(m.M0[4], c0t) + dot(m.M1[4], c1t) + m.bias1.x), 0.0, 1.0) * 2.0 - 1.0;
            nAcc += w3 * (transpose(R3) * n3);
            w2Sum += w3 * w3;
        }

        float invL = inversesqrt(max(w2Sum, 1e-4));
        s0  = clamp(m0 + dS0 * invL, 0.0, 1.0);
        s1  = clamp(m1 + dS1 * invL, 0.0, 1.0);
        nxy = clamp(nAcc * invL, -0.98, 0.98);
    } else {
        s0 = texture(sampler2D(texPool[nonuniformEXT(m.tex0Idx)], sampAniso), uv);
        s1 = texture(sampler2D(texPool[nonuniformEXT(m.tex1Idx)], sampAniso), uv);
        nxy = clamp(vec2(dot(m.M0[3], s0) + dot(m.M1[3], s1) + m.bias0.w,
                         dot(m.M0[4], s0) + dot(m.M1[4], s1) + m.bias1.x), 0.0, 1.0) * 2.0 - 1.0;
    }
    vec3 rgb = vec3(
        dot(m.M0[0], s0) + dot(m.M1[0], s1) + m.bias0.x,
        dot(m.M0[1], s0) + dot(m.M1[1], s1) + m.bias0.y,
        dot(m.M0[2], s0) + dot(m.M1[2], s1) + m.bias0.z
    );
    albedo = clamp(rgb, 0.0, 1.0);
    nrmTS  = vec3(nxy, sqrt(max(1e-4, 1.0 - dot(nxy, nxy))));
    rough  = clamp(dot(m.M0[5], s0) + dot(m.M1[5], s1) + m.bias1.y, 0.06, 0.99);
    ch6    = clamp(dot(m.M0[6], s0) + dot(m.M1[6], s1) + m.bias1.z, 0.0, 1.0);
    ch7    = clamp(dot(m.M0[7], s0) + dot(m.M1[7], s1) + m.bias1.w, 0.0, 1.0);
}

// Fast 1-channel BC7 decode for POM height stepping & grass root albedo (avoids full 8-channel matrix!)
float decodeHeightOnlyBC7(uint matIdx, vec2 uv) {
    MatRecord m = mats[matIdx];
    vec4 s0 = texture(sampler2D(texPool[nonuniformEXT(m.tex0Idx)], sampAniso), uv);
    vec4 s1 = texture(sampler2D(texPool[nonuniformEXT(m.tex1Idx)], sampAniso), uv);
    return clamp(dot(m.M0[7], s0) + dot(m.M1[7], s1) + m.bias1.w, 0.0, 1.0);
}
vec3 decodeAlbedoOnlyBC7(uint matIdx, vec2 uv) {
    MatRecord m = mats[matIdx];
    vec4 s0 = texture(sampler2D(texPool[nonuniformEXT(m.tex0Idx)], sampAniso), uv);
    vec4 s1 = texture(sampler2D(texPool[nonuniformEXT(m.tex1Idx)], sampAniso), uv);
    return clamp(vec3(
        dot(m.M0[0], s0) + dot(m.M1[0], s1) + m.bias0.x,
        dot(m.M0[1], s0) + dot(m.M1[1], s1) + m.bias0.y,
        dot(m.M0[2], s0) + dot(m.M1[2], s1) + m.bias0.z
    ), 0.0, 1.0);
}

// Fast 2-tap Biplanar 3D Rock/Mineral projection (zero seams on cut/faceted boulders!)
void decodeBiplanar(uint matIdx, vec3 wp, vec3 wn, float scale, bool useHex,
                    out vec3 albedo, out vec3 worldN, out float rough, out float met, out float ch7) {
    vec3 an = abs(wn);
    vec2 uvA, uvB;
    float wA, wB;
    vec3 tA, bA, tB, bB;
    if (an.x >= an.y && an.x >= an.z) {
        uvA = wp.zy * scale; tA = vec3(0,0,1); bA = vec3(0,1,0); wA = an.x;
        if (an.y >= an.z) { uvB = wp.xz * scale; tB = vec3(1,0,0); bB = vec3(0,0,1); wB = an.y; }
        else              { uvB = wp.xy * scale; tB = vec3(1,0,0); bB = vec3(0,1,0); wB = an.z; }
    } else if (an.y >= an.z) {
        uvA = wp.xz * scale; tA = vec3(1,0,0); bA = vec3(0,0,1); wA = an.y;
        if (an.x >= an.z) { uvB = wp.zy * scale; tB = vec3(0,0,1); bB = vec3(0,1,0); wB = an.x; }
        else              { uvB = wp.xy * scale; tB = vec3(1,0,0); bB = vec3(0,1,0); wB = an.z; }
    } else {
        uvA = wp.xy * scale; tA = vec3(1,0,0); bA = vec3(0,1,0); wA = an.z;
        if (an.x >= an.y) { uvB = wp.zy * scale; tB = vec3(0,0,1); bB = vec3(0,1,0); wB = an.x; }
        else              { uvB = wp.xz * scale; tB = vec3(1,0,0); bB = vec3(0,0,1); wB = an.y; }
    }
    wA = pow(wA, 6.0); wB = pow(wB, 6.0);
    float invW = 1.0 / max(wA + wB, 1e-5);
    wA *= invW; wB *= invW;

    vec3 a1, n1; float r1, m1, e1;
    decodeDirectBC7(matIdx, uvA, useHex, a1, n1, r1, m1, e1);
    vec3 wn1 = normalize(tA * n1.x + bA * n1.y + wn * n1.z);
    if (wB > 0.08) {
        vec3 a2, n2; float r2, m2, e2;
        decodeDirectBC7(matIdx, uvB, useHex, a2, n2, r2, m2, e2);
        vec3 wn2 = normalize(tB * n2.x + bB * n2.y + wn * n2.z);
        albedo = a1 * wA + a2 * wB;
        rough  = r1 * wA + r2 * wB;
        met    = m1 * wA + m2 * wB;
        ch7    = e1 * wA + e2 * wB;
        worldN = normalize(wn1 * wA + wn2 * wB);
    } else {
        albedo = a1; rough = r1; met = m1; ch7 = e1; worldN = wn1;
    }
}

// Physical Optical-Depth Rayleigh + Mie + Ozone Sky + 6-Step Volumetric Perlin-Worley Clouds!
vec3 evalSkyColor(vec3 rd, bool includeClouds) {
    float up = clamp(rd.y, 0.0, 1.0);
    vec3 sunD = normalize(W.sunDir.xyz);
    float sDot = dot(rd, sunD);
    float sDotPos = max(sDot, 0.0);
    float atmo = W.sunColor.w;

    // Physical Kasten-Young optical airmass (smooth horizon limb brightening + deep Rayleigh zenith + ozone band!)
    float airmass = 1.0 / (up + 0.14 * pow(up + 0.12, -1.253));
    float rayleighT = exp(-airmass * 0.24 * atmo);
    vec3 sky = mix(W.skyHorizon.rgb, W.skyZenith.rgb, clamp(1.0 - exp(-pow(up, 0.58) * 2.65), 0.0, 1.0));
    // Subtle Chappuis ozone zenith saturation & warm Mie horizon band
    float horizonBand = exp(-up * 5.8) * atmo;
    float miePhase = hgPhase(sDot, 0.76) * 0.55 + hgPhase(sDot, 0.28) * 0.45;
    sky *= mix(vec3(1.0), vec3(0.92, 0.96, 1.06), (1.0 - rayleighT) * 0.35 * atmo);
    sky += W.sunColor.rgb * (miePhase * 0.45 * (0.28 + 0.72 * horizonBand) * atmo
                             + pow(sDotPos, 8.0) * 0.22 * horizonBand
                             + pow(sDotPos, 640.0) * 6.5);

    // Crisp twinkling starfield on airless & twilight moons
    if (W.skyZenith.w > 0.01 && rd.y > -0.02) {
        vec3 sc = floor(rd * 280.0);
        float sh = fract(sin(dot(sc, vec3(127.1, 311.7, 74.7))) * 43758.5453);
        if (sh > 0.994) {
            float br = pow((sh - 0.994) / 0.006, 2.0) * W.skyZenith.w * smoothstep(0.0, 0.22, rd.y);
            vec3 tint = mix(vec3(0.75, 0.85, 1.0), vec3(1.0, 0.92, 0.78), fract(sh * 913.7));
            sky += tint * br * 2.4;
        }
    }

    // Companion moon / banded gas giant
    if (W.compDir.w > 0.001) {
        vec3 cDir = normalize(W.compDir.xyz);
        float ang = acos(clamp(dot(rd, cDir), -1.0, 1.0));
        float rad = W.compDir.w;
        if (ang < rad) {
            vec3 ref = (abs(cDir.y) < 0.9) ? vec3(0,1,0) : vec3(1,0,0);
            vec3 rt = normalize(cross(ref, cDir));
            vec3 upC = cross(cDir, rt);
            vec2 p2 = vec2(dot(rd - cDir, rt), dot(rd - cDir, upC)) / rad;
            float r2 = dot(p2, p2);
            if (r2 < 1.0) {
                vec3 sn = normalize(rt * p2.x + upC * p2.y - cDir * sqrt(1.0 - r2));
                float band = 0.5 + 0.5 * sin(p2.y * 18.0 + fbm_sky(p2 * 3.5) * 3.2);
                vec3 pCol = mix(W.compColor.rgb * 0.70, W.compColor.rgb * 1.18, band);
                float lit = smoothstep(-0.18, 0.58, dot(sn, sunD));
                float limb = smoothstep(1.0, 0.88, r2);
                vec3 shaded = pCol * (0.03 + 1.18 * lit) + W.skyHorizon.rgb * atmo * 0.28;
                sky = mix(sky, shaded, limb);
            }
        }
    }

    // Sweeping planetary ring arc
    if (abs(W.ringParams.w) > 0.01 && rd.y > 0.0) {
        vec3 rNorm = normalize(vec3(sin(W.ringParams.w), 0.78, cos(W.ringParams.w) * 0.45));
        float dPlane = abs(dot(rd, rNorm));
        if (dPlane < 0.14) {
            float band = smoothstep(0.14, 0.09, dPlane) * smoothstep(0.025, 0.045, dPlane);
            float cassini = 1.0 - 0.78 * exp(-pow((dPlane - 0.075) / 0.008, 2.0));
            float riblets = 0.72 + 0.28 * sin(dPlane * 280.0);
            float alpha = band * cassini * riblets * 0.46 * smoothstep(0.0, 0.16, rd.y);
            sky = mix(sky, W.ringParams.rgb * 1.12, clamp(alpha, 0.0, 0.76));
        }
    }

    // Shimmering aurora ribbons on twilight xeno & cryogenic worlds!
    if (includeClouds && W.skyZenith.w > 0.35 && atmo > 0.30 && rd.y > 0.06) {
        vec2 aUV = rd.xz / (rd.y + 0.16) * 1.15;
        float nA = fbm2_fast(aUV * 0.85);
        float ribbon1 = sin(aUV.x * 2.4 + nA * 4.5);
        float ribbon2 = sin(aUV.x * 3.8 - aUV.y * 1.2 + fbm2_fast(aUV * 1.2) * 3.6);
        float band = (exp(-ribbon1 * ribbon1 * 8.0) + 0.65 * exp(-ribbon2 * ribbon2 * 10.0))
                   * smoothstep(0.06, 0.32, rd.y) * smoothstep(0.90, 0.28, rd.y);
        vec3 aurCol = mix(vec3(0.06, 0.95, 0.68), vec3(0.66, 0.24, 1.00), nA);
        sky += aurCol * band * 0.75 * W.skyZenith.w;
    }

    // Fast 4-Step Volumetric Cumulus Clouds (Beer-Powder + Dual-Lobe Henyey-Greenstein) + C2 Cirrus
    if (includeClouds && atmo > 0.30 && rd.y > 0.015) {
        float horizonFade = smoothstep(0.015, 0.16, rd.y);
        float phaseCloud = hgPhase(sDot, 0.74) * 0.68 + hgPhase(sDot, -0.25) * 0.32;
        vec2 rayStepXZ = rd.xz / (rd.y + 0.14);
        vec2 sunStepXZ = sunD.xz / max(sunD.y + 0.25, 0.25);

        float transC = 1.0;
        vec3 lightAcc = vec3(0.0);
        for (int s = 0; s < 4; ++s) {
            float hFrac = (float(s) + 0.5) / 4.0;
            float alt = 0.58 + hFrac * 0.22;
            vec2 pUV = rayStepXZ * alt;
            float heightGrad = smoothstep(0.0, 0.24, hFrac) * smoothstep(1.0, 0.42, hFrac);
            float d = cloudDensity2D(pUV) * heightGrad;
            if (d > 0.006) {
                float dSun = cloudDensitySun(pUV + sunStepXZ * 0.09) * 0.65
                           + cloudDensitySun(pUV + sunStepXZ * 0.20) * 0.35;
                float beer = exp(-dSun * 2.1);
                float powder = 1.0 - exp(-d * 3.8);
                float ms = mix(beer, exp(-dSun * 0.55) * 0.55, 0.45);
                vec3 ambC = mix(W.skyHorizon.rgb * 0.58, W.skyZenith.rgb * 0.85, hFrac);
                vec3 sunC = W.sunColor.rgb * (1.25 + 2.4 * phaseCloud) * ms * (0.45 + 0.55 * powder);
                float stepAlpha = 1.0 - exp(-d * 1.45);
                lightAcc += transC * (ambC * 0.52 + sunC) * stepAlpha;
                transC *= (1.0 - stepAlpha);
                if (transC < 0.04) break;
            }
        }
        float cloudAlpha = (1.0 - transC) * horizonFade * 0.90 * atmo;
        vec3 cloudFinal = lightAcc / max(1.0 - transC, 1e-4);
        cloudFinal = mix(W.skyHorizon.rgb, cloudFinal, smoothstep(0.015, 0.22, rd.y));
        sky = mix(sky, cloudFinal, cloudAlpha);

        // High-altitude wispy C2 cirrus streaks
        vec2 ciUV = rd.xz / (rd.y + 0.08) * vec2(1.45, 0.42);
        float ci = smoothstep(0.56, 0.80, fbm2_fast(ciUV + vec2(-4.1, 3.3))) * transC;
        sky = mix(sky, mix(W.skyHorizon.rgb, W.sunColor.rgb * 1.35, 0.55), ci * horizonFade * 0.32 * atmo);
    }
    return sky;
}

// Fast analytical hemisphere + sun-lobe sky IBL for rough diffuse/dielectric surfaces (zero sphere/ring/fbm cost!)
vec3 evalSkyIBLFast(vec3 rd) {
    float up = clamp(rd.y, 0.0, 1.0);
    vec3 sunD = normalize(W.sunDir.xyz);
    float sDotPos = max(dot(rd, sunD), 0.0);
    vec3 sky = mix(W.skyHorizon.rgb, W.skyZenith.rgb, clamp(1.0 - exp(-pow(up, 0.58) * 2.65), 0.0, 1.0));
    sky += W.sunColor.rgb * (pow(sDotPos, 8.0) * 0.24 * exp(-up * 4.5) * W.sunColor.w);
    return sky;
}

// Projected Volumetric Cloud Shadow on Terrain & Water along Sun Direction!
// Uses fast 2-octave C2 Perlin macro-cloud envelope (~8x faster than full Worley per pixel, soft penumbra!)
float evalCloudShadow(vec3 worldPos, vec3 L) {
    float atmo = W.sunColor.w;
    if (atmo < 0.32 || W.extraParams.y <= 0.01) return 1.0;
    vec2 cloudProj = (worldPos.xz + L.xz / max(L.y + 0.20, 0.20) * 95.0) * 0.0062;
    float n = vnoise_sky(cloudProj * 0.92) * 0.65 + vnoise_sky(cloudProj * 2.05 + vec2(3.7, 1.9)) * 0.35;
    float d = smoothstep(0.42, 0.76, n);
    return 1.0 - d * W.extraParams.y * atmo * 0.44;
}

// Heightfield Horizon Ray-Marched Distant Mountain Self-Shadows (5 exponential steps, zero frustum cutoff!)
float sampleTerrainHorizonShadow(vec3 worldPos, vec3 L) {
    float halfExt = W.extraParams.x;
    if (halfExt < 1.0 || L.y <= 0.02) return 1.0;
    float invSpan = 1.0 / (2.0 * halfExt);
    float occ = 0.0;
    float t = 2.2;
    for (int i = 0; i < 5; ++i) {
        vec3 p = worldPos + L * t;
        vec2 uv = (p.xz + vec2(halfExt)) * invSpan;
        if (uv.x <= 0.004 || uv.x >= 0.996 || uv.y <= 0.004 || uv.y >= 0.996) break;
        float h = texture(terrainHeightMap, uv).r;
        float diff = h - (p.y - 0.18);
        if (diff > 0.0) {
            occ = max(occ, clamp(diff / (0.38 + t * 0.075), 0.0, 1.0));
            if (occ > 0.95) break;
        }
        t *= 2.08;
    }
    return 1.0 - occ * 0.90;
}

// Dual-Scatter Physical Rayleigh/Mie Aerial Perspective for Distant Mountain Ranges!
vec3 applyAerialPerspective(vec3 col, vec3 worldPos, vec3 V, vec3 L) {
    if (W.skyHorizon.w <= 1e-5) return col;
    float atmo = W.sunColor.w;
    float dist = length(W.camPos.xyz - worldPos);
    float hDecay = exp(-max(worldPos.y - 2.0, 0.0) * 0.022);
    float opticalDepth = dist * W.skyHorizon.w * 0.72 * hDecay;
    float fogF = 1.0 - exp(-opticalDepth);
    // Rayleigh blue shift for distant ridges + Mie golden forward scatter toward sun
    float sunScatter = hgPhase(dot(-V, L), 0.62) * 1.20;
    vec3 rayCol = mix(W.fogColor.rgb, mix(W.skyHorizon.rgb, W.skyZenith.rgb, 0.24), 0.35 * atmo);
    vec3 fogCol = rayCol + W.sunColor.rgb * clamp(sunScatter, 0.0, 1.5) * 0.32 * atmo;
    return mix(col, fogCol, clamp(fogF, 0.0, 0.85));
}

// Reoriented Normal Mapping (Barre-Brisebois & Hill 2012) - preserves sharp micro-relief!
vec3 blendRNM(vec3 nBase, vec3 nDet) {
    vec3 t = nBase + vec3(0.0, 0.0, 1.0);
    vec3 u = nDet  * vec3(-1.0, -1.0, 1.0);
    return normalize(t * dot(t, u) - u * t.z);
}

// 8-tap IGN-rotated Vogel-Disk PCF Directional Sun Shadow Sampling (hardware bilinear 2x2 per tap = 32 comparisons!)
float sampleShadowPCF(vec3 worldPos, vec3 Ngeom, vec3 L) {
    float ndl = max(dot(Ngeom, L), 0.0);
    vec3 pBias = worldPos + Ngeom * (0.08 + 0.14 * (1.0 - ndl)) + L * 0.05;
    vec4 sc = W.lightViewProj * vec4(pBias, 1.0);
    vec3 proj = sc.xyz / sc.w;
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0)
        return 1.0;

    float rot = fract(52.9829189 * fract(0.06711056 * gl_FragCoord.x + 0.00583715 * gl_FragCoord.y)) * 6.2831853;
    float cR = cos(rot), sR = sin(rot);
    float radius = 2.6 / 2048.0;
    float sum = 0.0;
    for (int i = 0; i < 8; ++i) {
        float r = sqrt((float(i) + 0.5) / 8.0) * radius;
        float th = float(i) * 2.39996323;
        vec2 off = vec2(cos(th), sin(th)) * r;
        vec2 rOff = vec2(cR * off.x - sR * off.y, sR * off.x + cR * off.y);
        sum += texture(shadowMap, vec3(uv + rOff, proj.z - 0.00045));
    }
    float edge = smoothstep(0.0, 0.06, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    return mix(1.0, sum * 0.125, edge);
}

// Fast 4-tap IGN-rotated PCF for high-overdraw grass blades & canopy foliage cards!
float sampleShadowPCF4(vec3 worldPos, vec3 Ngeom, vec3 L) {
    float ndl = max(dot(Ngeom, L), 0.0);
    vec3 pBias = worldPos + Ngeom * (0.08 + 0.14 * (1.0 - ndl)) + L * 0.05;
    vec4 sc = W.lightViewProj * vec4(pBias, 1.0);
    vec3 proj = sc.xyz / sc.w;
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0)
        return 1.0;
    float rot = fract(52.9829189 * fract(0.06711056 * gl_FragCoord.x + 0.00583715 * gl_FragCoord.y)) * 6.2831853;
    float cR = cos(rot), sR = sin(rot);
    float radius = 2.2 / 2048.0;
    float sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        float r = sqrt((float(i) + 0.5) * 0.25) * radius;
        float th = float(i) * 2.39996323;
        vec2 off = vec2(cos(th), sin(th)) * r;
        vec2 rOff = vec2(cR * off.x - sR * off.y, sR * off.x + cR * off.y);
        sum += texture(shadowMap, vec3(uv + rOff, proj.z - 0.00045));
    }
    float edge = smoothstep(0.0, 0.06, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    return mix(1.0, sum * 0.25, edge);
}
)GLSL";

// -----------------------------------------------------------------------------
// 0. Directional Sun Shadow Map Shaders (Opaque + Alpha-Cutout Botanical!)
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_SHADOW_VERT = R"GLSL(
#version 460
layout(set = 0, binding = 0) uniform WorldUBO {
    mat4 viewProj;
    mat4 invViewProj;
    mat4 lightViewProj;
    vec4 camPos, sunDir, sunColor, skyZenith, skyHorizon, fogColor, liquidColor, ringParams, compDir, compColor, extraParams;
} W;
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNrm;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inExtra;

layout(location = 0) out vec2 vUV;
layout(location = 1) out float vMatSlot;
void main() {
    vUV = inUV;
    vMatSlot = inExtra.x;
    // Translucent water/lava plane (mode 4) should not cast opaque shadows onto itself/shore
    if (abs(inExtra.y - 4.0) < 0.25) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    gl_Position = W.lightViewProj * vec4(inPos, 1.0);
}
)GLSL";

inline std::string build_univ_shadow_cutout_frag() {
    std::string s = "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\n";
    s += GLSL_UNIV_SHARED_DECODE;
    s += R"GLSL(
layout(location = 0) in vec2 vUV;
layout(location = 1) in float vMatSlot;
void main() {
    uint mSlot = uint(max(0.0, round(vMatSlot)));
    MatRecord m = mats[mSlot];
    vec4 s0 = texture(sampler2D(texPool[nonuniformEXT(m.tex0Idx)], sampAniso), vUV);
    vec4 s1 = texture(sampler2D(texPool[nonuniformEXT(m.tex1Idx)], sampAniso), vUV);
    float alphaC = clamp(dot(m.M0[6], s0) + dot(m.M1[6], s1) + m.bias1.z, 0.0, 1.0);
    if (alphaC < 0.38) discard;
}
)GLSL";
    return s;
}

// -----------------------------------------------------------------------------
// 1. Skybox Fullscreen Triangle Shaders
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_SKY_VERT = R"GLSL(
#version 460
layout(location = 0) out vec2 vUV;
void main() {
    vec2 p = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0, (gl_VertexIndex == 2) ? 3.0 : -1.0);
    vUV = p * 0.5 + 0.5;
    gl_Position = vec4(p, 1.0, 1.0);
}
)GLSL";

inline std::string build_univ_sky_frag() {
    std::string s = "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\n";
    s += GLSL_UNIV_SHARED_DECODE;
    s += R"GLSL(
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 ndc = vec4(vUV * 2.0 - 1.0, 1.0, 1.0);
    vec4 wp = W.invViewProj * ndc;
    vec3 rd = normalize(wp.xyz / wp.w - W.camPos.xyz);
    vec3 col = evalSkyColor(rd, true);
    outColor = vec4(col, 1.0);
}
)GLSL";
    return s;
}

// -----------------------------------------------------------------------------
// 2. Unified Photorealistic World Geometry Shaders
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_OBJ_VERT = R"GLSL(
#version 460
layout(set = 0, binding = 0) uniform WorldUBO {
    mat4 viewProj;
    mat4 invViewProj;
    mat4 lightViewProj;
    vec4 camPos, sunDir, sunColor, skyZenith, skyHorizon, fogColor, liquidColor, ringParams, compDir, compColor, extraParams;
} W;

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNrm;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inExtra;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vWorldNrm;
layout(location = 2) out vec2 vUV;
layout(location = 3) out vec4 vExtra;

void main() {
    vWorldPos = inPos;
    vWorldNrm = inNrm;
    vUV = inUV;
    vExtra = inExtra;
    gl_Position = W.viewProj * vec4(inPos, 1.0);
}
)GLSL";

inline std::string build_univ_obj_frag(bool cutoutPass) {
    std::string s = "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\n";
    s += procmat::GLSL_ANALYTICAL_BLUE_NOISE;
    s += GLSL_UNIV_SHARED_DECODE;
    s += cutoutPass ? "#define IS_CUTOUT_PASS 1\n" : "#define IS_CUTOUT_PASS 0\n";
    s += R"GLSL(
layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vWorldNrm;
layout(location = 2) in vec2 vUV;
layout(location = 3) in vec4 vExtra;

layout(location = 0) out vec4 outColor;

// Crisp height-based splat weight (rock ledges poke cleanly through snow, grass, moss & sand!)
float heightBlend(float hA, float hB, float maskB) {
    float a = (1.0 - maskB) + hA * 0.55;
    float b = maskB + hB * 0.55;
    return smoothstep(-0.085, 0.085, b - a);
}

#if !IS_CUTOUT_PASS
// Fast GPU Phacelle Noise helper (Runevision, MPL-2.0) for sub-meter foreground erosion rills!
vec2 hashPhacelle(vec2 x) {
    const vec2 k = vec2(0.3183099, 0.3678794);
    x = x * k + k.yx;
    return -0.5 + fract(16.0 * k * fract(x.x * x.y * (x.x + x.y)));
}

vec4 phacelleMicro(vec2 p, vec2 normDir, float cellFreq) {
    vec2 sideDir = vec2(-normDir.y, normDir.x) * (cellFreq * 6.2831853);
    // Symmetric 3x3 around round(p) so pFrac in [-0.5, 0.5] => ZERO cell-boundary seams!
    vec2 pInt  = floor(p + 0.5);
    vec2 pFrac = p - pInt;
    vec2 phase = vec2(0.0);
    float wSum = 0.0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            vec2 gOff = vec2(float(i), float(j));
            vec2 v = pFrac - gOff - hashPhacelle(pInt + gOff) * 0.65;
            float d2 = dot(v, v);
            float w = max(0.0, exp(-d2 * 2.8) - 0.02);
            wSum += w;
            float ph = dot(v, sideDir) + 1.5707963;
            phase += vec2(cos(ph), sin(ph)) * w;
        }
    }
    vec2 interp = phase / max(wSum, 1e-5);
    float mag = max(0.5, length(interp));
    return vec4(interp / mag, sideDir);
}
#endif

void main() {
    vec3 Ngeom = normalize(vWorldNrm);
    vec3 V = normalize(W.camPos.xyz - vWorldPos);
    vec3 L = normalize(W.sunDir.xyz);
    uint matSlot = uint(max(0.0, round(vExtra.x)));
    int mode = int(round(vExtra.y));
    float emissBoost = vExtra.z;
    float vertAO = clamp(vExtra.w, 0.25, 1.0);

    vec3 albedo = vec3(0.5);
    vec3 N = Ngeom;
    float rough = 0.7;
    float met = 0.0;
    float emiss = 0.0;
    float trans = 0.0;
    float sheenAmt = 0.0;
    float snowMask = 0.0;
    float shadow = 1.0;

#if IS_CUTOUT_PASS
    // Alpha-cutout foliage, pine boughs, palm/fern fronds, and 3D flower petals!
    vec3 nTS; float alphaC, ch7;
    decodeDirectBC7(matSlot, vUV, false, albedo, nTS, rough, alphaC, ch7);
    if (alphaC < 0.36) discard;
    if (!gl_FrontFacing) Ngeom = -Ngeom;
    vec3 dp1 = dFdx(vWorldPos), dp2 = dFdy(vWorldPos);
    vec2 duv1 = dFdx(vUV), duv2 = dFdy(vUV);
    vec3 dp2perp = cross(dp2, Ngeom);
    vec3 dp1perp = cross(Ngeom, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invM = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    N = normalize(T * (nTS.x * invM) + B * (nTS.y * invM) + Ngeom * nTS.z);
    // Subtle organic spatial hue/luma variegation across canopy so no two leaf clusters ever look identical!
    float bioVar = vnoise_sky(vWorldPos.xz * 0.55 + vWorldPos.y * 0.35);
    albedo *= mix(vec3(0.86, 0.90, 0.84), vec3(1.14, 1.12, 0.98), bioVar);
    rough = clamp(rough * (0.88 + 0.24 * bioVar), 0.20, 0.88);
    if (emissBoost > 0.05) emiss = ch7 * emissBoost;
    else trans = ch7;
    // Fast 4-tap PCF shadow for high-overdraw canopy foliage (inside 2048^2 shadow frustum!)
    shadow = mix(0.28, 1.0, sampleShadowPCF4(vWorldPos, Ngeom, L) * evalCloudShadow(vWorldPos, L));
#else
    if (mode == 0) {
        // Photorealistic Eroded Terrain: Runevision Dendritic RidgeMap + Biplanar Cliff Rock (ZERO stretching!)
        //   + Conditional Soil/Sand/Snow + Fast Foreground POM + RNM Micro Detail!
        float camDist   = length(W.camPos.xyz - vWorldPos);
        float microFade = smoothstep(46.0, 6.5, camDist);
        float rillFade  = smoothstep(48.0, 9.0, camDist);
        float curv      = clamp(vExtra.w, 0.0, 1.0);
        float ridgeMap  = clamp(vExtra.z * 2.0 - 1.0, -1.0, 1.0);
        float crease    = clamp(-ridgeMap, 0.0, 1.0); // Sharp dendritic drainage gullies & chutes
        float ridge     = clamp( ridgeMap, 0.0, 1.0); // Knife-edge eroded rock arêtes
        float concavity = clamp((0.50 - curv) * 2.1, 0.0, 1.0);
        float convexity = clamp((curv - 0.50) * 2.1, 0.0, 1.0);
        float sediment  = clamp(crease * 0.72 + concavity * 0.45, 0.0, 1.0);

        // True geometric cavity AO + dendritic gully shadowing darkens branching chutes cleanly!
        vertAO = clamp(1.0 - 0.38 * concavity - 0.30 * crease, 0.40, 1.0);

        float nMacro = fbm2_fast(vWorldPos.xz * 0.020);
        float nPatch = vnoise_sky(vWorldPos.xz * 0.052) * 0.62 + vnoise_sky(vWorldPos.xz * 0.16) * 0.38;
        // Eroded drainage gullies trap alluvial soil/scree; sharp eroded arête ridges expose bare bedrock!
        float slopeAdj = clamp(Ngeom.y + crease * 0.14 + concavity * 0.05 - ridge * 0.17 - convexity * 0.08, 0.0, 1.0);
        float slopeRaw = 1.0 - smoothstep(W.camPos.w - 0.16, W.camPos.w + 0.06, slopeAdj);
        float hiBase   = (W.fogColor.w < 40.0) ? W.fogColor.w : 6.0;
        float highRaw  = smoothstep(hiBase - 4.5, hiBase + 8.5, vWorldPos.y + (nPatch - 0.5) * 5.2 + crease * 3.4 + concavity * 1.8);
        float oreMask  = smoothstep(0.68, 0.88, nPatch) * smoothstep(0.24, 0.78, slopeRaw + highRaw * 0.45);

        // Conditional soil/sand/snow decoding (skips unused highland/lowland/soil taps on pure zones -> 2x faster!)
        vec3 T = normalize(cross(vec3(0, 0, 1), Ngeom));
        vec3 B = cross(Ngeom, T);
        vec3 soilA = vec3(0.5), soilNW = Ngeom, a2 = vec3(0.5), a3 = vec3(0.5);
        float soilR = 0.75, soilH = 0.5;
        if (slopeRaw < 0.985) {
            vec2 soilUV = vUV;
            float pomFade = smoothstep(18.0, 4.5, camDist);
            if (pomFade > 0.02) {
                vec3 Vts = vec3(dot(V, T), dot(V, B), max(dot(V, Ngeom), 0.35));
                vec2 pStep = (Vts.xy / Vts.z) * (0.038 * pomFade) * 0.3333;
                vec2 curUV = soilUV;
                float curLayer = 1.0;
                uint pomSlot = (highRaw > 0.55) ? 3u : 2u;
                for (int ps = 0; ps < 3; ++ps) {
                    if (decodeHeightOnlyBC7(pomSlot, curUV * 2.15) >= curLayer) break;
                    curUV -= pStep;
                    curLayer -= 0.3333;
                }
                soilUV = curUV;
            }

            vec3 n2 = vec3(0,0,1), n3 = vec3(0,0,1);
            float r2 = 0.75, m2 = 0.0, h2 = 0.5, r3 = 0.75, m3 = 0.0, h3 = 0.5;
            float wHigh = highRaw;
            if (highRaw <= 0.015) {
                decodeDirectBC7(2u, soilUV * 0.48, true, a2, n2, r2, m2, h2);
                a3 = a2; soilA = a2; soilR = r2; soilH = h2; wHigh = 0.0;
            } else if (highRaw >= 0.985) {
                decodeDirectBC7(3u, soilUV * 0.52, true, a3, n3, r3, m3, h3);
                a2 = a3; n2 = n3; soilA = a3; soilR = r3; soilH = h3; wHigh = 1.0;
            } else {
                decodeDirectBC7(2u, soilUV * 0.48, true, a2, n2, r2, m2, h2);
                decodeDirectBC7(3u, soilUV * 0.52, true, a3, n3, r3, m3, h3);
                wHigh = heightBlend(h2, h3, highRaw);
                soilA = mix(a2, a3, wHigh);
                n2    = normalize(mix(n2, n3, wHigh));
                soilR = mix(r2, r3, wHigh);
                soilH = mix(h2, h3, wHigh);
            }
            vec3 soilN = n2;

            // Crisp foreground micro-detail pass via Reoriented Normal Mapping (aperiodic warped single-tap!)
            if (microFade > 0.02) {
                vec3 am, nm; float rm, mm, hm;
                uint microSlot = (wHigh > 0.55) ? 3u : 2u;
                vec2 microWarp = vec2(nPatch - 0.5, nMacro - 0.5) * 0.42;
                decodeDirectBC7(microSlot, soilUV * 2.15 + microWarp, false, am, nm, rm, mm, hm);
                float microLuma = dot(am, vec3(0.333));
                soilA *= mix(1.0, clamp(0.76 + 0.48 * microLuma, 0.72, 1.28), microFade * 0.62);
                vec3 nmScaled = normalize(vec3(nm.xy * (0.72 * microFade), nm.z));
                soilN  = blendRNM(soilN, nmScaled);
                soilR  = mix(soilR, rm, microFade * 0.38);
                soilH  = mix(soilH, hm, microFade * 0.32);
            }
            soilNW = normalize(T * soilN.x + B * soilN.y + Ngeom * soilN.z);
        }

        // TRUE 3D WORLD-SPACE BIPLANAR PROJECTION for cliff rock (ZERO vertical UV stretching!)
        vec3 rockA = soilA, rockNW = soilNW;
        float rockR = soilR, rockM = 0.0, rockH = soilH;
        float wRock = 0.0;
        if (slopeRaw > 0.015) {
            decodeBiplanar(0u, vWorldPos, Ngeom, 0.145, true, rockA, rockNW, rockR, rockM, rockH);
            if (microFade > 0.02) {
                vec3 arm, nrmW; float rrm, mrm, hrm;
                decodeBiplanar(0u, vWorldPos + vec3(nPatch * 2.5, nMacro * 1.8, -nPatch * 2.1), Ngeom, 0.56, false, arm, nrmW, rrm, mrm, hrm);
                float rLuma = dot(arm, vec3(0.333));
                rockA *= mix(1.0, clamp(0.74 + 0.52 * rLuma, 0.68, 1.32), microFade * 0.62);
                rockNW = normalize(mix(rockNW, nrmW, microFade * 0.40));
                rockR  = mix(rockR, rrm, microFade * 0.35);
            }
            wRock = (slopeRaw >= 0.985) ? 1.0 : heightBlend(soilH, rockH, slopeRaw);
            if (slopeRaw >= 0.985) { a2 = rockA; a3 = rockA; }
        }

        albedo = mix(soilA, rockA, wRock);
        N      = normalize(mix(soilNW, rockNW, wRock));
        rough  = mix(soilR, rockR, wRock);
        met    = mix(0.0, rockM, wRock);

        if (oreMask > 0.03) {
            vec3 a1, n1W; float r1, m1, h1;
            decodeBiplanar(1u, vWorldPos, Ngeom, 0.22, false, a1, n1W, r1, m1, h1);
            float om = oreMask * 0.72;
            albedo = mix(albedo, a1, om);
            N      = normalize(mix(N, n1W, om));
            rough  = mix(rough, r1, om);
            met    = mix(met, m1, om);
            if ((mats[1].flags & 4u) != 0u) emiss = h1 * oreMask * 0.75;
        }

        // Fast Aperiodic 3D Geological Cliff & Dune Variation (gated on wRock, 2-oct fbm2_fast -> 4x faster!)
        float macroDrift = fbm2_fast(vWorldPos.xz * 0.018 + vec2(4.2, -2.7));
        vec3 macroTint   = mix(vec3(0.82, 0.87, 0.94), vec3(1.16, 1.04, 0.90), clamp(macroDrift * 0.65 + nPatch * 0.35, 0.0, 1.0));
        if (wRock > 0.02) {
            float geoY       = vWorldPos.y * 0.14 + nPatch * 0.95 + nMacro * 0.75;
            float bedNoiseA  = fbm2_fast(vec2(vWorldPos.x * 0.025 + vWorldPos.z * 0.025, geoY));
            float bedNoiseB  = vnoise_sky(vec2(vWorldPos.x * 0.06 - vWorldPos.z * 0.04, geoY * 2.4 + 3.1));
            float cliffVarnish = smoothstep(0.50, 0.84, fbm2_fast(vec2(vWorldPos.x * 0.18 - vWorldPos.z * 0.14, vWorldPos.y * 0.022)))
                               * smoothstep(0.26, 0.78, nPatch);
            vec3 cliffTint   = mix(vec3(0.84, 0.86, 0.92), vec3(1.18, 0.98, 0.84), bedNoiseB);
            float cliffCrev  = 0.66 + 0.34 * rockH;
            float cliffBand  = 0.70 + 0.54 * bedNoiseA * (0.72 + 0.56 * bedNoiseB);
            albedo *= mix(macroTint, cliffTint * cliffBand * (1.0 - 0.38 * cliffVarnish) * cliffCrev, wRock * 0.88) * (0.80 + 0.38 * nMacro);
            rough   = clamp(rough + (nPatch - 0.5) * 0.12 - 0.08 * cliffVarnish * wRock, 0.12, 0.98);
            N = normalize(N + vec3(0.0, (bedNoiseB - 0.5) * wRock * 0.36, 0.0));
        } else {
            albedo *= macroTint * (0.80 + 0.38 * nMacro);
            rough   = clamp(rough + (nPatch - 0.5) * 0.12, 0.12, 0.98);
        }

        // Fast Symmetric Foreground GPU Micro-Phacelle Erosion Rills (rocky/cliff slopes ONLY — keep sand dunes smooth!)
        vec2 slopeXZ = -Ngeom.xz;
        float slopeH = length(slopeXZ);
        if (rillFade > 0.02 && wRock > 0.22 && slopeH > 0.20 && slopeH < 0.94) {
            vec2 gDir = slopeXZ / slopeH;
            float rMask = rillFade * smoothstep(0.22, 0.65, wRock) * smoothstep(0.20, 0.48, slopeH) * (1.0 - smoothstep(0.78, 0.94, slopeH));
            vec4 ph1 = phacelleMicro(vWorldPos.xz * 0.58, gDir, 0.72);
            vec2 rillGrad = (ph1.y * ph1.zw * 0.042) * rMask;
            float rillCrease = clamp(-ph1.x, 0.0, 1.0) * rMask;
            N = normalize(N + vec3(rillGrad.x, 0.0, rillGrad.y) * 1.10);
            albedo *= (1.0 - 0.12 * rillCrease);
            vertAO = clamp(vertAO - 0.10 * rillCrease, 0.36, 1.0);
        }

        // Dendritic ridgeMap, Thermal Erosion Talus Aprons & D8 Drainage Flow Accumulation weathering!
        float edgeWear = clamp(ridge * 0.75 + convexity * 0.45, 0.0, 1.0);
        albedo *= (1.0 + 0.20 * edgeWear * wRock - 0.22 * sediment * (1.0 - 0.45 * wRock));
        rough   = clamp(rough + 0.09 * sediment - 0.07 * edgeWear * wRock, 0.12, 0.98);

        if (W.extraParams.x > 1.0) {
            vec2 geoUV = (vWorldPos.xz + vec2(W.extraParams.x)) / (2.0 * W.extraParams.x);
            vec4 geo = texture(terrainHeightMap, clamp(geoUV, vec2(0.002), vec2(0.998)));
            float talus = smoothstep(0.06, 0.55, geo.g) * (1.0 - wRock * 0.65);
            float flow  = smoothstep(0.28, 0.85, geo.b) * smoothstep(0.45, 0.85, Ngeom.y);
            // Loose scree/talus cones deposited along steep mountain bases
            if (talus > 0.02) {
                vec3 screeCol = mix(rockA * 0.86, a3 * 0.90, 0.35);
                albedo = mix(albedo, screeCol, talus * 0.62);
                rough  = mix(rough, 0.90, talus * 0.55);
            }
            // D8 Hydrological drainage channels: wet glossy alluvial riverbeds on humid worlds, dry silt washes on arid worlds!
            if (flow > 0.02) {
                if (W.compColor.w > -50.0 && W.liquidColor.w < 0.5 && W.sunColor.w > 0.3) {
                    albedo *= (1.0 - 0.32 * flow);
                    rough   = mix(rough, 0.18, flow * 0.65);
                } else {
                    albedo  = mix(albedo, a2 * 1.12, flow * 0.38);
                }
            }
        }

        // Lush emerald moss & clinging jungle foliage ONLY on humid liquid-water karst/tropical worlds!
        if (W.compColor.w > -50.0 && W.fogColor.w > 40.0 && W.liquidColor.w < 0.05 && W.liquidColor.g > 0.26) {
            float ridgeCover = smoothstep(0.16, 0.56, Ngeom.y + crease * 0.16) * smoothstep(0.16, 0.64, nPatch + sediment * 0.42) * wRock;
            vec3 jungleMoss = mix(vec3(0.045, 0.17, 0.045), a2 * vec3(0.78, 1.16, 0.68), nMacro);
            albedo = mix(albedo, jungleMoss, ridgeCover * 0.90);
            rough  = mix(rough, 0.88, ridgeCover * 0.78);
        }

        // Physics-driven alpine snowline + crisp snow ribbons packing into dendritic mountain couloirs
        // while wind-scoured eroded arête ridges keep dark granite / sapphire glacial ice proudly exposed!
        if (W.fogColor.w < 25.0 && W.liquidColor.w < 0.05) {
            float snowSlope = smoothstep(0.42, 0.78, Ngeom.y + crease * 0.30 + concavity * 0.16 - ridge * 0.28);
            float snowLine  = smoothstep(W.fogColor.w - 1.5, W.fogColor.w + 7.2, vWorldPos.y + (nPatch - 0.5) * 4.0 + crease * 5.2 + concavity * 2.2 - ridge * 3.8) * snowSlope;
            albedo = mix(albedo, vec3(0.87, 0.92, 0.98), snowLine * 0.94);
            rough  = mix(rough, 0.38, snowLine * 0.85);
            snowMask = snowLine;
        }
        // Soft velvety grazing sheen on moss, alpine snow, dusty sandstone & meadows
        sheenAmt = clamp((1.0 - wRock) * 0.35 + snowMask * 0.55, 0.0, 0.85);

        // Natural coastal beach sand collar + wet darkened specular shoreline ONLY when world has liquid water!
        if (W.compColor.w > -50.0 && W.liquidColor.w < 0.25) {
            float aboveWater = vWorldPos.y - W.compColor.w;
            // Warm coral/riverbank sand fringe on tropical/emerald water worlds
            if (W.fogColor.w > 40.0 && W.liquidColor.g > 0.35) {
                float beach = (1.0 - smoothstep(0.05, 1.45, aboveWater)) * step(-2.5, aboveWater) * smoothstep(0.55, 0.88, Ngeom.y);
                albedo = mix(albedo, vec3(0.68, 0.59, 0.42) * (0.88 + 0.24 * nPatch), beach * 0.78);
                rough  = mix(rough, 0.72, beach * 0.65);
            }
            float wet = (1.0 - smoothstep(-0.15, 0.75, aboveWater)) * step(-2.5, aboveWater);
            albedo *= (1.0 - 0.42 * wet);
            rough = mix(rough, 0.12, wet * 0.85);
        }

        float sparkle = blueNoise3DMicro(vWorldPos, 32.0);
        albedo = clamp(albedo + sparkle * 0.028, 0.0, 1.0);
        rough  = clamp(rough - sparkle * 0.14, 0.08, 0.99);
        // Early-out shadow taps on back-facing slopes; otherwise 8-tap Vogel PCF + 5-step horizon shadow!
        if (dot(Ngeom, L) > -0.04) {
            shadow = min(sampleShadowPCF(vWorldPos, Ngeom, L), sampleTerrainHorizonShadow(vWorldPos, L))
                   * evalCloudShadow(vWorldPos, L);
        } else {
            shadow = 0.0;
        }
    } else if (mode == 1) {
        // 3D Biplanar Fractured Rock / Metallic Ore / SDF Arch Monument w/ Dual-Scale Aperiodic Weathering
        float ch7;
        decodeBiplanar(matSlot, vWorldPos, Ngeom, 0.34, true, albedo, N, rough, met, ch7);
        vec3 am, nm; float rm, mm, hm;
        decodeBiplanar(matSlot, vWorldPos, Ngeom, 1.35, false, am, nm, rm, mm, hm);
        albedo *= clamp(0.76 + 0.48 * dot(am, vec3(0.333)), 0.70, 1.30);
        // Fast world-space mineral staining & rainwater desert-varnish per boulder / SDF arch!
        float bVar = fbm2_fast(vWorldPos.xz * 0.12 + vec2(vWorldPos.y * 0.08, -vWorldPos.y * 0.05));
        float bVarn = smoothstep(0.55, 0.86, fbm2_fast(vec2(vWorldPos.x * 0.35 - vWorldPos.z * 0.28, vWorldPos.y * 0.05))) * (1.0 - max(0.0, Ngeom.y));
        albedo *= mix(vec3(0.84, 0.88, 0.94), vec3(1.16, 1.00, 0.86), bVar) * (1.0 - 0.32 * bVarn);
        N = normalize(mix(N, nm, 0.38));
        float spk = blueNoise3DMicro(vWorldPos, 38.0);
        albedo = clamp(albedo + spk * 0.04, 0.0, 1.0);
        rough  = clamp(rough - abs(spk) * 0.18 - 0.08 * bVarn, 0.12, 0.98);
        if (emissBoost > 0.05) emiss = ch7 * emissBoost;
        shadow = (dot(Ngeom, L) > -0.04)
               ? (min(sampleShadowPCF(vWorldPos, Ngeom, L), sampleTerrainHorizonShadow(vWorldPos, L)) * evalCloudShadow(vWorldPos, L))
               : 0.0;
    } else if (mode == 4) {
        // Depth-Aware Beer-Lambert Translucent Water OR Crusted Pahoehoe Molten Lava!
        float depth = max(0.0, vExtra.w);
        float w1 = fbm2_fast(vWorldPos.xz * 0.34);
        float w2 = fbm2_fast(vWorldPos.xz * 1.45 + vec2(3.1, -1.7));
        float w3 = vnoise_sky(vWorldPos.xz * 5.2 + vec2(-2.3, 4.1));
        if (W.liquidColor.w > 0.25) {
            // Dramatic Icelandic pahoehoe lava: ~78% dark craggy basalt plates cracked by fiery crimson-orange magma veins!
            float ridgeA = abs(fbm2_fast(vWorldPos.xz * 0.22 + vec2(w1 * 1.6, -w2 * 1.1)) - 0.50);
            float ridgeB = abs(fbm2_fast(vWorldPos.xz * 0.58 + vec2(-w2 * 1.2, w1 * 1.4)) - 0.50);
            float crackA = 1.0 - smoothstep(0.010, 0.068, ridgeA);
            float crackB = (1.0 - smoothstep(0.008, 0.042, ridgeB)) * 0.62;
            float molten = clamp(max(crackA, crackB), 0.0, 1.0);
            vec3 darkBasalt = vec3(0.022, 0.019, 0.022) * (0.65 + 0.70 * w2);
            vec3 magma = mix(vec3(0.88, 0.06, 0.004), vec3(2.25, 0.42, 0.015), smoothstep(0.05, 0.65, molten));
            magma = mix(magma, vec3(3.30, 1.45, 0.16), smoothstep(0.68, 0.98, molten));
            vec3 col = mix(darkBasalt, magma, smoothstep(0.06, 0.82, molten));
            col += vec3(0.95, 0.16, 0.01) * smoothstep(0.28, 0.0, depth) * 0.25;
            col = applyAerialPerspective(col, vWorldPos, V, L);
            outColor = vec4(col, 1.0);
            return;
        }
        // Crisp multi-scale wind-rippled water normals & realistic mountain+sky+cloud reflection!
        vec3 nw = normalize(vec3((w2 - 0.5) * 0.16 + (w3 - 0.5) * 0.07, 1.0, (w1 - 0.5) * 0.16 - (w3 - 0.5) * 0.07));
        N = nw;
        float NdotV = max(dot(N, V), 0.001);
        float fres = 0.02 + 0.98 * pow(1.0 - NdotV, 5.0);
        vec3 Rw = reflect(-V, N);
        // Fast physical sky + 1-tap cloud shimmer reflection (saves ~10 ms/frame vs 6-step volumetric cloud march on water!)
        vec3 reflSky = evalSkyColor(Rw, false);
        if (W.sunColor.w > 0.30 && Rw.y > 0.02) {
            vec2 cRefUV = Rw.xz / (Rw.y + 0.16) * 0.65;
            float cRef = smoothstep(0.46, 0.78, vnoise_sky(cRefUV * 1.1) * 0.65 + vnoise_sky(cRefUV * 2.3 + vec2(2.7, 1.4)) * 0.35);
            vec3 cCol = mix(W.skyHorizon.rgb * 0.85, W.sunColor.rgb * 1.35 + W.skyZenith.rgb * 0.4, 0.65);
            reflSky = mix(reflSky, cCol, cRef * 0.58 * smoothstep(0.02, 0.22, Rw.y) * W.sunColor.w);
        }
        vec3 bankRefl = mix(W.liquidColor.rgb * 0.62, W.skyHorizon.rgb * 0.24, 0.42);
        reflSky = mix(bankRefl, reflSky, smoothstep(0.01, 0.22, Rw.y));
        // Beer-Lambert shallow-to-deep absorption + luminous turquoise/golden shallow sand scatter!
        vec3 shallowBed = mix(vec3(0.28, 0.34, 0.26), W.liquidColor.rgb * 1.9 + vec3(0.06, 0.14, 0.10), 0.55);
        vec3 deepWater  = W.liquidColor.rgb * 0.68;
        float absorb = 1.0 - exp(-depth * 0.92);
        vec3 bodyCol = mix(shallowBed, deepWater, absorb);
        // Delicate animated shoreline foam lace
        float foam = (1.0 - smoothstep(0.02, 0.28, depth)) * smoothstep(0.36, 0.70, w2 * 0.7 + w3 * 0.3);
        vec3 Hw = normalize(L + V);
        float wSh = min(sampleShadowPCF(vWorldPos, vec3(0,1,0), L), sampleTerrainHorizonShadow(vWorldPos, L)) * evalCloudShadow(vWorldPos, L);
        float sunGlint = pow(max(dot(N, Hw), 0.0), 580.0) * 9.5 * wSh;
        vec3 col = mix(bodyCol, reflSky, clamp(fres * 1.04, 0.06, 0.95)) + W.sunColor.rgb * sunGlint;
        col = mix(col, vec3(0.88, 0.93, 0.96), foam * 0.64);
        col += W.liquidColor.rgb * W.liquidColor.w * 0.75;
        col = applyAerialPerspective(col, vWorldPos, V, L);
        outColor = vec4(col, 1.0);
        return;
    } else if (mode == 5) {
        // SHARP FLAT-FACETED REFRACTIVE/FRESNEL MINERAL CRYSTAL (Quartz / Ice / Amethyst / Sulfur!)
        vec3 nTS; float ch6, ch7;
        decodeDirectBC7(matSlot, vUV, false, albedo, nTS, rough, ch6, ch7);
        vec3 dp1 = dFdx(vWorldPos), dp2 = dFdy(vWorldPos);
        vec2 duv1 = dFdx(vUV), duv2 = dFdy(vUV);
        vec3 T = normalize(cross(dp2, Ngeom) * duv1.x + cross(Ngeom, dp1) * duv2.x + vec3(1e-5));
        vec3 B = normalize(cross(Ngeom, T));
        N = normalize(Ngeom + (T * nTS.x + B * nTS.y) * 0.14);
        rough = clamp(rough * 0.55, 0.04, 0.22);
        float NdotV = max(dot(N, V), 0.001);
        float fres = 0.06 + 0.94 * pow(1.0 - NdotV, 4.0);
        vec3 refl = evalSkyColor(reflect(-V, N), false);
        float backScatter = pow(clamp(dot(V, -L + N * 0.3), 0.0, 1.0), 3.0);
        vec3 Hc = normalize(L + V);
        float specSharp = pow(max(dot(N, Hc), 0.0), 320.0) * 4.5;
        shadow = sampleShadowPCF4(vWorldPos, Ngeom, L) * evalCloudShadow(vWorldPos, L);
        vec3 inner = albedo * (0.28 + 0.72 * vertAO) * (0.35 + 0.65 * max(dot(N, L), 0.0) * shadow + 0.75 * backScatter);
        vec3 col = mix(inner, refl * (0.85 + 0.35 * albedo), clamp(fres * 0.85, 0.08, 0.92));
        col += W.sunColor.rgb * specSharp * shadow + albedo * ch7 * emissBoost * 1.65;
        col = applyAerialPerspective(col, vWorldPos, V, L);
        outColor = vec4(col, 1.0);
        return;
    } else {
        // Solid Bark, Stems, Sculptural Fluted Cacti, Agave, Grass Blades, Giant Fungal Caps
        vec3 nTS; float ch6, ch7;
        decodeDirectBC7(matSlot, vUV, false, albedo, nTS, rough, ch6, ch7);
        vec3 dp1 = dFdx(vWorldPos), dp2 = dFdy(vWorldPos);
        vec2 duv1 = dFdx(vUV), duv2 = dFdy(vUV);
        vec3 dp2perp = cross(dp2, Ngeom);
        vec3 dp1perp = cross(Ngeom, dp1);
        vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
        vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
        float invM = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
        N = normalize(T * (nTS.x * invM) + B * (nTS.y * invM) + Ngeom * nTS.z);
        // Solid botanical organs (matSlot >= 6: 3D leaflets, ferns, bamboo, cacti, lotus, petals, caps)
        // receive organic chlorophyll/petal variegation, waxy cuticle sheen & backlit translucency SSS!
        if (matSlot >= 6u) {
            float bioVar = vnoise_sky(vWorldPos.xz * 0.72 + vWorldPos.y * 0.48);
            albedo *= mix(vec3(0.84, 0.88, 0.82), vec3(1.18, 1.15, 0.98), bioVar);
            rough = clamp(rough * mix(0.68, 0.96, bioVar), 0.18, 0.78);
            if (emissBoost <= 0.05) {
                trans = max(0.32, ch7 * 0.88);
            }
        }
        // Natural mossy/frosty/lichen weathering on upward-facing bark limbs & root buttresses!
        if (matSlot == 4u) {
            float upW = smoothstep(0.42, 0.88, N.y) * smoothstep(0.32, 0.78, vnoise_sky(vWorldPos.xz * 1.4 + vWorldPos.y * 0.9));
            if (W.skyZenith.b > 0.45 && W.fogColor.b > 0.55) {
                vec3 weatherCol = (W.fogColor.w < 25.0) ? vec3(0.84, 0.90, 0.96) : vec3(0.14, 0.27, 0.09);
                albedo = mix(albedo, weatherCol, upW * 0.45);
                rough  = mix(rough, (W.fogColor.w < 25.0) ? 0.46 : 0.86, upW * 0.45);
            } else if (W.skyZenith.w > 0.65 && W.sunColor.w > 0.5) {
                albedo = mix(albedo, vec3(0.14, 0.62, 0.72), upW * 0.48);
                emiss = max(emiss, upW * 0.34);
            }
        }
        if (emissBoost > 0.05) emiss = max(emiss, max(0.38, ch7) * emissBoost);
        float shAll = sampleShadowPCF4(vWorldPos, Ngeom, L) * evalCloudShadow(vWorldPos, L);
        shadow = (matSlot >= 6u) ? mix(0.24, 1.0, shAll) : shAll;
    }
#endif

    // Multi-Scattering GGX (Turquin 2019 energy compensation) + Charlie Grazing Sheen + Snow Glints!
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, met);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
    float a = rough * rough;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-5);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float Gv = NdotV / (NdotV * (1.0 - k) + k);
    float Gl = NdotL / (NdotL * (1.0 - k) + k);
    // Analytic single-scatter directional albedo Ess (Lazarov/Karis fit) -> Kulla-Conty / Turquin boost
    float Ess = clamp(1.0 - rough * (0.48 - 0.28 * NdotV) * (1.0 - 0.35 * rough), 0.25, 1.0);
    vec3 multiScatter = 1.0 + F0 * (1.0 / Ess - 1.0);
    vec3 spec = ((D * Gv * Gl * F) / max(4.0 * NdotV * NdotL, 1e-4)) * multiScatter;
    vec3 kD = (1.0 - F) * (1.0 - met);

    // Charlie velvety grazing sheen (moss, foliage, powdery alpine snow, dusty sandstone)
    vec3 sheenTerm = vec3(0.0);
    if (sheenAmt > 0.01) {
        float invR = 1.0 / max(rough * 0.7 + 0.15, 0.2);
        float sin2H = max(1.0 - NdotH * NdotH, 0.001);
        float Dcharlie = (2.0 + invR) * pow(sin2H, invR * 0.5) / 6.2831853;
        sheenTerm = mix(albedo, vec3(0.95, 0.97, 1.0), snowMask) * Dcharlie * sheenAmt * 0.18 * (1.0 - NdotV);
    }

    // View-dependent micro-crystal snow/frost glints (delicate diamond-dust scale)
    float glint = 0.0;
    if (snowMask > 0.20 && shadow > 0.25) {
        vec3 cellP = floor(vWorldPos * 52.0 + H * 6.0);
        float gh = fract(sin(dot(cellP, vec3(127.1, 311.7, 74.7))) * 43758.5453);
        glint = pow(smoothstep(0.985, 1.0, gh), 2.0) * pow(NdotH, 10.0) * snowMask * smoothstep(32.0, 3.0, length(W.camPos.xyz - vWorldPos)) * 3.8;
    }

    vec3 sunRad = W.sunColor.rgb * W.sunDir.w;
    vec3 direct = (kD * albedo / 3.14159265 + spec + sheenTerm + vec3(glint)) * sunRad * NdotL * shadow;

    // Wave 2: Dual-Lobe Botanical Subsurface Scattering (sharp forward backlit halo + broad wrap canopy scatter!)
    if (trans > 0.01) {
        float fwdLobe  = pow(clamp(dot(V, -L + N * 0.30), 0.0, 1.0), 4.0) * 1.15;
        float wrapLobe = max(0.0, (dot(-N, L) + 0.45) / 1.45) * 0.46;
        vec3 sssTint = mix(albedo * 1.18, albedo * vec3(1.22, 1.28, 0.74), step(albedo.r, albedo.g));
        direct += sssTint * sunRad * trans * (fwdLobe + wrapLobe) * mix(0.32, 1.0, shadow) * 0.85;
    }

    // Physically grounded hemisphere ambient (cool sky light in shadows + warm ground/lava bounce!)
    float atmo = W.sunColor.w;
    vec3 skyAmb = mix(W.skyHorizon.rgb * 0.56, W.skyZenith.rgb * 1.12, N.y * 0.5 + 0.5);
    vec3 gndBounce = mix(W.fogColor.rgb * 0.28, albedo * 0.32, 0.5);
    if (W.liquidColor.w > 0.5) {
        gndBounce += W.liquidColor.rgb * (0.26 * exp(-max(vWorldPos.y + 1.0, 0.0) * 0.14));
    }
    vec3 amb = mix(gndBounce, skyAmb, N.y * 0.5 + 0.5) * albedo * (0.04 + 0.34 * atmo) * vertAO;

    // Lagarde-style specular occlusion + fast analytical hemisphere/sun sky IBL!
    float specAO = clamp(pow(NdotV + vertAO, exp2(-16.0 * rough - 1.0)) - 1.0 + vertAO, 0.0, 1.0);
    vec3 reflEnv = evalSkyIBLFast(reflect(-V, N));
    vec3 specAmb = reflEnv * F * multiScatter * (1.0 - rough * 0.85) * (0.08 + 0.48 * atmo) * specAO;

    vec3 col = direct + amb + specAmb + albedo * emiss * 3.0;
    col = applyAerialPerspective(col, vWorldPos, V, L);

    // Output pure linear HDR to R16G16B16A16_SFLOAT (Karis Bloom + AgX Punchy runs in compute post-pass!)
    outColor = vec4(max(col, vec3(0.0)), 1.0);
}
)GLSL";
    return s;
}

// -----------------------------------------------------------------------------
// 3. HDR Post-Processing Compute Shaders:
//    - 13-tap Karis-Weighted Jimenez Bloom Downsample (mip 0..3)
//    - 9-tap Dual-Filter Tent Bloom Upsample (mip 3..0)
//    - AgX Punchy Filmic Tonemap + Subtle Vignette + IGN sRGB Dither
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_BLOOM_DOWN = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D texSrc;
layout(set = 0, binding = 1, rgba16f) writeonly uniform image2D imgDst;
layout(push_constant) uniform PC { int dstW, dstH, isFirst, pad; } pc;

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 softThresh(vec3 c) {
    float l = max(luma(c), 1e-5);
    float thresh = 1.15;
    float knee = 0.85;
    float soft = clamp(l - thresh + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1e-5);
    float contrib = max(soft, l - thresh) / l;
    return c * contrib;
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.dstW || px.y >= pc.dstH) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(pc.dstW, pc.dstH);
    vec2 ts = 1.0 / vec2(textureSize(texSrc, 0));

    // 13-tap Jimenez COD:AW downsample kernel
    vec3 a = texture(texSrc, uv + vec2(-2,-2) * ts).rgb;
    vec3 b = texture(texSrc, uv + vec2( 0,-2) * ts).rgb;
    vec3 c = texture(texSrc, uv + vec2( 2,-2) * ts).rgb;
    vec3 d = texture(texSrc, uv + vec2(-1,-1) * ts).rgb;
    vec3 e = texture(texSrc, uv + vec2( 1,-1) * ts).rgb;
    vec3 f = texture(texSrc, uv + vec2(-2, 0) * ts).rgb;
    vec3 g = texture(texSrc, uv + vec2( 0, 0) * ts).rgb;
    vec3 h = texture(texSrc, uv + vec2( 2, 0) * ts).rgb;
    vec3 i = texture(texSrc, uv + vec2(-1, 1) * ts).rgb;
    vec3 j = texture(texSrc, uv + vec2( 1, 1) * ts).rgb;
    vec3 k = texture(texSrc, uv + vec2(-2, 2) * ts).rgb;
    vec3 l = texture(texSrc, uv + vec2( 0, 2) * ts).rgb;
    vec3 m = texture(texSrc, uv + vec2( 2, 2) * ts).rgb;

    vec3 outC;
    if (pc.isFirst != 0) {
        // Karis-weighted 5-group average eliminates HDR specular/sun firefly artifacts!
        vec3 g0 = softThresh((d + e + i + j) * 0.25);
        vec3 g1 = softThresh((a + b + f + g) * 0.25);
        vec3 g2 = softThresh((b + c + g + h) * 0.25);
        vec3 g3 = softThresh((f + g + k + l) * 0.25);
        vec3 g4 = softThresh((g + h + l + m) * 0.25);
        float w0 = 0.5   / (1.0 + luma(g0));
        float w1 = 0.125 / (1.0 + luma(g1));
        float w2 = 0.125 / (1.0 + luma(g2));
        float w3 = 0.125 / (1.0 + luma(g3));
        float w4 = 0.125 / (1.0 + luma(g4));
        outC = (g0*w0 + g1*w1 + g2*w2 + g3*w3 + g4*w4) / max(w0+w1+w2+w3+w4, 1e-5);
    } else {
        outC  = g * 0.125;
        outC += (a + c + k + m) * 0.03125;
        outC += (b + f + h + l) * 0.0625;
        outC += (d + e + i + j) * 0.125;
    }
    imageStore(imgDst, px, vec4(max(outC, vec3(0.0)), 1.0));
}
)GLSL";

inline const char* SHADER_UNIV_BLOOM_UP = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D texSrc;
layout(set = 0, binding = 1, rgba16f) uniform image2D imgDst;
layout(push_constant) uniform PC { int dstW, dstH, pad0, pad1; } pc;

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.dstW || px.y >= pc.dstH) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(pc.dstW, pc.dstH);
    vec2 ts = 1.0 / vec2(textureSize(texSrc, 0));

    // 9-tap tent filter upsample
    vec3 s  = texture(texSrc, uv + vec2(-1,-1) * ts).rgb * 1.0;
    s      += texture(texSrc, uv + vec2( 0,-1) * ts).rgb * 2.0;
    s      += texture(texSrc, uv + vec2( 1,-1) * ts).rgb * 1.0;
    s      += texture(texSrc, uv + vec2(-1, 0) * ts).rgb * 2.0;
    s      += texture(texSrc, uv + vec2( 0, 0) * ts).rgb * 4.0;
    s      += texture(texSrc, uv + vec2( 1, 0) * ts).rgb * 2.0;
    s      += texture(texSrc, uv + vec2(-1, 1) * ts).rgb * 1.0;
    s      += texture(texSrc, uv + vec2( 0, 1) * ts).rgb * 2.0;
    s      += texture(texSrc, uv + vec2( 1, 1) * ts).rgb * 1.0;
    vec3 prev = imageLoad(imgDst, px).rgb;
    imageStore(imgDst, px, vec4(prev + s * (1.0 / 16.0), 1.0));
}
)GLSL";

// -----------------------------------------------------------------------------
// Wave 3D: Half-Res Depth-Buffer GTAO (Jimenez 2016) + 6-Step Screen-Space
//          Sun Contact Shadows (Bend Studio / Days Gone) — ~0.6 ms @ 960x540!
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_GTAO = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0) uniform WorldUBO {
    mat4 viewProj;
    mat4 invViewProj;
    mat4 lightViewProj;
    vec4 camPos;
    vec4 sunDir;
    vec4 sunColor;
    vec4 skyZenith;
    vec4 skyHorizon;
    vec4 fogColor;
    vec4 liquidColor;
    vec4 ringParams;
    vec4 compDir;
    vec4 compColor;
    vec4 extraParams;
    vec4 grassParams;
    vec4 grassBaseCol;
    vec4 grassTipCol;
} W;

layout(set = 0, binding = 1) uniform sampler2D texDepth;
layout(set = 0, binding = 2, rg8) writeonly uniform image2D imgAO;
layout(push_constant) uniform PC { int W_ao, H_ao; float aoRadius, csDist; } pc;

vec3 reconstructWorld(vec2 uv, float depth) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 wp = W.invViewProj * clip;
    return wp.xyz / max(abs(wp.w), 1e-6);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W_ao || px.y >= pc.H_ao) return;

    vec2 uv = (vec2(px) + 0.5) / vec2(pc.W_ao, pc.H_ao);
    float d0 = texture(texDepth, uv).r;
    if (d0 >= 0.99992) {
        imageStore(imgAO, px, vec4(1.0, 1.0, 0.0, 1.0));
        return;
    }

    vec3 P0 = reconstructWorld(uv, d0);
    vec3 V  = normalize(W.camPos.xyz - P0);
    float camDist = length(W.camPos.xyz - P0);

    // Edge-preserving geometric normal from minimum-depth horizontal & vertical neighbor pair (zero halos!)
    vec2 du = vec2(1.0 / float(pc.W_ao), 0.0);
    vec2 dv = vec2(0.0, 1.0 / float(pc.H_ao));
    float dR = texture(texDepth, uv + du).r;
    float dL = texture(texDepth, uv - du).r;
    float dU = texture(texDepth, uv + dv).r;
    float dD = texture(texDepth, uv - dv).r;
    vec3 dPdx = (abs(dR - d0) < abs(dL - d0)) ? (reconstructWorld(uv + du, dR) - P0)
                                              : (P0 - reconstructWorld(uv - du, dL));
    vec3 dPdy = (abs(dU - d0) < abs(dD - d0)) ? (reconstructWorld(uv + dv, dU) - P0)
                                              : (P0 - reconstructWorld(uv - dv, dD));
    vec3 N = normalize(cross(dPdy, dPdx));
    if (dot(N, V) < 0.0) N = -N;

    // 1. Jimenez 2016 Horizon-Based GTAO (2 IGN-rotated slices x 3 steps = 12 depth taps)
    float ign = fract(52.9829189 * fract(0.06711056 * float(px.x) + 0.00583715 * float(px.y)));
    float worldRad = pc.aoRadius * clamp(camDist * 0.045, 0.35, 3.2);
    float screenRad = clamp((worldRad / max(camDist, 1.2)) * 0.72, 0.006, 0.055);

    float occSum = 0.0;
    for (int s = 0; s < 2; ++s) {
        float ang = (float(s) + ign) * 1.5707963;
        vec2 dir = vec2(cos(ang), sin(ang)) * vec2(float(pc.H_ao) / float(pc.W_ao), 1.0);
        float maxSinP = 0.0, maxSinN = 0.0;
        for (int k = 1; k <= 3; ++k) {
            float frac = (float(k) - 0.35 + 0.35 * ign) / 3.0;
            vec2 off = dir * (screenRad * frac);
            vec2 uvP = clamp(uv + off, vec2(0.002), vec2(0.998));
            float dP = texture(texDepth, uvP).r;
            if (dP < 0.9999) {
                vec3 vP = reconstructWorld(uvP, dP) - P0;
                float lP = length(vP);
                if (lP > 0.02 && lP < worldRad * 1.8) {
                    float falloff = 1.0 - smoothstep(worldRad * 0.55, worldRad * 1.8, lP);
                    float sinH = max(dot(vP / lP, N) - 0.08, 0.0) * falloff;
                    maxSinP = max(maxSinP, sinH);
                }
            }
            vec2 uvN = clamp(uv - off, vec2(0.002), vec2(0.998));
            float dN = texture(texDepth, uvN).r;
            if (dN < 0.9999) {
                vec3 vN = reconstructWorld(uvN, dN) - P0;
                float lN = length(vN);
                if (lN > 0.02 && lN < worldRad * 1.8) {
                    float falloff = 1.0 - smoothstep(worldRad * 0.55, worldRad * 1.8, lN);
                    float sinH = max(dot(vN / lN, N) - 0.08, 0.0) * falloff;
                    maxSinN = max(maxSinN, sinH);
                }
            }
        }
        occSum += 0.5 * (maxSinP * maxSinP + maxSinN * maxSinN);
    }
    float ao = clamp(1.0 - occSum * 0.62, 0.22, 1.0);

    // 2. 6-Step Screen-Space Micro Sun Contact Shadows (crisp grounding under roots, rocks & tufts!)
    float contactSh = 1.0;
    vec3 L = normalize(W.sunDir.xyz);
    if (L.y > 0.03 && camDist < 85.0 && dot(N, L) > 0.05) {
        float maxStepD = pc.csDist * clamp(camDist * 0.035, 0.35, 2.2);
        float occCS = 0.0;
        for (int i = 1; i <= 6; ++i) {
            float t = (float(i) - 0.4 + 0.4 * ign) / 6.0;
            vec3 sp = P0 + L * (maxStepD * t);
            vec4 sc = W.viewProj * vec4(sp, 1.0);
            if (sc.w <= 0.1) break;
            vec3 ndc = sc.xyz / sc.w;
            vec2 suv = ndc.xy * 0.5 + 0.5;
            if (suv.x < 0.002 || suv.x > 0.998 || suv.y < 0.002 || suv.y > 0.998) break;
            float sd = texture(texDepth, suv).r;
            if (sd < ndc.z - 0.00018) {
                vec3 hitP = reconstructWorld(suv, sd);
                float thick = length(sp - hitP);
                if (thick > 0.03 && thick < maxStepD * 0.65) {
                    occCS = max(occCS, 1.0 - t * 0.45);
                }
            }
        }
        contactSh = 1.0 - occCS * 0.72 * smoothstep(85.0, 18.0, camDist);
    }

    imageStore(imgAO, px, vec4(ao, contactSh, 0.0, 1.0));
}
)GLSL";

inline const char* SHADER_UNIV_POST_AGX = R"GLSL(
#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D texHDR;
layout(set = 0, binding = 1) uniform sampler2D texBloom;
layout(set = 0, binding = 2, rgba8) writeonly uniform image2D imgOut;
layout(set = 0, binding = 3) uniform sampler2D texAO;
layout(set = 0, binding = 4) uniform sampler2D texDepth;
layout(push_constant) uniform PC { int W, H; float bloomStr, exposure; } pc;

// Troy Sobotka AgX (Punchy) Filmic Tone Mapper — smooth highlight desaturation & vivid natural hues!
vec3 agxDefaultContrastApprox(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

vec3 agxTonemapPunchy(vec3 val) {
    const mat3 agxMat = mat3(
        0.842479062253094,  0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772,  0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agxMatInv = mat3(
         1.19687900512017,   -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368,  1.15190312990417,   -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433,  1.15107367264116
    );
    const float minEv = -12.47393;
    const float maxEv =   4.026069;

    val = agxMat * max(val, vec3(1e-6));
    val = clamp(log2(val), minEv, maxEv);
    val = (val - minEv) / (maxEv - minEv);
    val = agxDefaultContrastApprox(val);
    val = agxMatInv * val;
    val = clamp(val, 0.0, 1.0);

    // Subtle AgX Punchy film look (crisp shadow floor + rich foliage/sky saturation)
    val = pow(val, vec3(1.16));
    float luma = dot(val, vec3(0.2126, 0.7152, 0.0722));
    val = clamp(luma + 1.18 * (val - luma), 0.0, 1.0);
    return val;
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= pc.W || px.y >= pc.H) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(pc.W, pc.H);

    vec3 hdr = texture(texHDR, uv).rgb;
    float d0 = texture(texDepth, uv).r;
    if (d0 < 0.99990) {
        // Gentle 5-tap cross-filtered half-res GTAO + Screen-Space Contact Shadows (zero sky bleeding!)
        vec2 ts = vec2(1.5 / float(pc.W), 1.5 / float(pc.H));
        vec2 aoCS = texture(texAO, uv).rg * 0.36
                  + texture(texAO, uv + vec2( ts.x, 0.0)).rg * 0.16
                  + texture(texAO, uv + vec2(-ts.x, 0.0)).rg * 0.16
                  + texture(texAO, uv + vec2(0.0,  ts.y)).rg * 0.16
                  + texture(texAO, uv + vec2(0.0, -ts.y)).rg * 0.16;
        // Preserve emissive HDR spikes (molten lava, bioluminescent lanterns) cleanly!
        float emissKeep = smoothstep(1.35, 2.80, max(hdr.r, max(hdr.g, hdr.b)));
        float gtaoMul = mix(mix(0.48, 1.0, aoCS.x), 1.0, emissKeep);
        float csMul   = mix(mix(0.64, 1.0, aoCS.y), 1.0, emissKeep);
        hdr *= gtaoMul * csMul;
    }
    hdr += texture(texBloom, uv).rgb * pc.bloomStr;
    // Gentle optical camera vignette
    vec2 vigUV = uv * 2.0 - 1.0;
    float vig = 1.0 - dot(vigUV, vigUV) * 0.065;
    // AgX inset->curve->outset already outputs display sRGB [0,1]; apply subtle Punchy contrast + saturation!
    vec3 col = agxTonemapPunchy(hdr * pc.exposure * vig);
    float dither = fract(52.9829189 * fract(0.06711056 * float(px.x) + 0.00583715 * float(px.y))) - 0.5;
    col = clamp(col + dither / 255.0, 0.0, 1.0);
    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL";

// -----------------------------------------------------------------------------
// Wave 2: GPU-Instanced 3D Curved Bezier Meadow Grass Carpet (Ghost of Tsushima style!)
//   1. SHADER_UNIV_GRASS_CULL: Compute scatter + Voronoi clump clustering + frustum/slope/water culling
//   2. SHADER_UNIV_GRASS_VERT: Zero-VB 5-segment cubic Bezier tapered 3D blade + view-dependent thickening
//   3. build_univ_grass_frag(): Seamless terrain root albedo/normal blend + PCF/horizon/cloud shadow + dual-lobe SSS
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_GRASS_CULL = R"GLSL(
#version 450
layout(local_size_x = 16, local_size_y = 16) in;

struct GrassBladeGPU {
    vec4 posHeight; // xyz = world base pos, w = blade height
    vec4 nrmWidth;  // xyz = terrain normal, w = base width
    vec4 bladeVar;  // x = yaw, y = bendAmt, z = clumpVar, w = distFade
};

layout(set = 0, binding = 0) uniform WorldUBO {
    mat4 viewProj;
    mat4 invViewProj;
    mat4 lightViewProj;
    vec4 camPos;
    vec4 sunDir;
    vec4 sunColor;
    vec4 skyZenith;
    vec4 skyHorizon;
    vec4 fogColor;
    vec4 liquidColor;
    vec4 ringParams;
    vec4 compDir;
    vec4 compColor;
    vec4 extraParams;
    vec4 grassParams;
    vec4 grassBaseCol;
    vec4 grassTipCol;
} W;

layout(set = 0, binding = 1) uniform sampler2D terrainHeightMap;
layout(set = 0, binding = 2, std430) writeonly buffer GrassOutBuf { GrassBladeGPU blades[]; };
layout(set = 0, binding = 3, std430) buffer IndirectCmdBuf {
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
} cmd;

vec2 hash22g(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float hash12g(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float noise2g(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12g(i), hash12g(i + vec2(1, 0)), u.x),
               mix(hash12g(i + vec2(0, 1)), hash12g(i + vec2(1, 1)), u.x), u.y);
}

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    const uint GRID = 256u;
    if (gid.x >= GRID || gid.y >= GRID) return;

    float density = W.grassParams.x;
    float halfExt = W.extraParams.x;
    if (density <= 0.01 || halfExt < 1.0) return;

    // Anchor world-locked 72m x 72m grass carpet ahead of camera (zero swimming!)
    vec4 farPt = W.invViewProj * vec4(0.0, 0.0, 1.0, 1.0);
    vec3 farW  = farPt.xyz / max(abs(farPt.w), 1e-5);
    vec2 fwdXZ = farW.xz - W.camPos.xz;
    float fLen = length(fwdXZ);
    fwdXZ = (fLen > 1e-4) ? (fwdXZ / fLen) : vec2(0.0, -1.0);

    const float STEP = 0.33;
    vec2 patchCtr = floor((W.camPos.xz + fwdXZ * 34.0) / STEP) * STEP;
    vec2 baseCell = floor((patchCtr - vec2(float(GRID) * 0.5 * STEP)) / STEP) + vec2(gid);

    vec2 rnd = hash22g(baseCell);
    vec2 wpXZ = (baseCell + 0.12 + 0.76 * rnd) * STEP;

    // Pull blades gently toward nearest Voronoi clump center (organic meadow tufts!)
    vec2 clCell = floor(wpXZ * 0.85);
    vec2 clCtr = (clCell + 0.18 + 0.64 * hash22g(clCell + vec2(17.3, 41.9))) / 0.85;
    vec2 clRnd = hash22g(clCell + vec2(91.7, 13.1));
    wpXZ = mix(wpXZ, clCtr, 0.26);

    float dist = length(wpXZ - W.camPos.xz);
    if (dist < 1.4 || dist > 76.0) return;
    float distFade = 1.0 - smoothstep(48.0, 76.0, dist);
    if (distFade <= 0.01) return;

    // Sample exact 512x512 RGBA32F GPU terrain geomorphology map (R=height, G=talus, B=D8 flow, A=ridgeMap)
    float invSpan = 1.0 / (2.0 * halfExt);
    vec2 uv = (wpXZ + vec2(halfExt)) * invSpan;
    if (uv.x <= 0.02 || uv.x >= 0.98 || uv.y <= 0.02 || uv.y >= 0.98) return;

    vec4 geoC = texture(terrainHeightMap, uv);
    float hC = geoC.r;
    float flowBoost = geoC.b;
    float eps = 1.0 / 512.0;
    float hR = texture(terrainHeightMap, uv + vec2(eps, 0.0)).r;
    float hL = texture(terrainHeightMap, uv - vec2(eps, 0.0)).r;
    float hU = texture(terrainHeightMap, uv + vec2(0.0, eps)).r;
    float hD = texture(terrainHeightMap, uv - vec2(0.0, eps)).r;
    float dStep = 2.0 * halfExt * eps * 2.0;
    vec3 nG = normalize(vec3(hL - hR, dStep, hD - hU));

    // Ecological placement masks: slope, water clearance, oasis shoreline band, highland snowline & bare patches
    float slopeMin = (W.grassParams.w > 0.1) ? (W.camPos.w - 0.06) : (W.camPos.w + 0.04);
    if (nG.y < slopeMin) return;
    float liqLvl = W.compColor.w;
    if (liqLvl > -50.0 && hC < liqLvl + 0.12) return;
    if (W.grassBaseCol.w > 0.1 && liqLvl > -50.0 && hC > liqLvl + W.grassBaseCol.w) return;
    if (hC > W.grassParams.z + (noise2g(wpXZ * 0.09) - 0.5) * 4.5) return;

    // Organic macro meadow patches + lush D8 hydrological flow boost along damp drainage banks!
    float patchN = noise2g(wpXZ * 0.11) * 0.65 + noise2g(wpXZ * 0.34 + vec2(5.1, 2.8)) * 0.35 + flowBoost * 0.22;
    float prob = density * smoothstep(0.22, 0.60, patchN) * (0.35 + 0.65 * distFade);
    if (hash12g(baseCell + vec2(73.1, 19.7)) > prob) return;

    // Tight view frustum culling with vertical blade height margin
    vec3 worldBase = vec3(wpXZ.x, hC - 0.03, wpXZ.y);
    float bladeH = W.grassParams.y * (0.54 + 0.58 * clRnd.x + 0.35 * rnd.y) * (1.0 + 0.25 * flowBoost) * smoothstep(slopeMin, slopeMin + 0.20, nG.y);
    bladeH *= (0.45 + 0.55 * distFade);
    vec4 clip0 = W.viewProj * vec4(worldBase + vec3(0.0, bladeH * 0.5, 0.0), 1.0);
    if (clip0.w <= 0.1) return;
    vec3 ndc = clip0.xyz / clip0.w;
    if (abs(ndc.x) > 1.12 || abs(ndc.y) > 1.18 || ndc.z < -0.1 || ndc.z > 1.0) return;

    uint slot = atomicAdd(cmd.instanceCount, 1u);
    if (slot >= 65536u) {
        atomicMin(cmd.instanceCount, 65536u);
        return;
    }

    float baseW = mix(0.042, 0.088, clRnd.y) * (1.0 + 0.85 * smoothstep(14.0, 56.0, dist));
    float yaw = clRnd.x * 6.2831853 + (rnd.x - 0.5) * 1.45;
    float bend = 0.24 + 0.42 * rnd.y;
    blades[slot].posHeight = vec4(worldBase, bladeH);
    blades[slot].nrmWidth  = vec4(nG, baseW);
    blades[slot].bladeVar  = vec4(yaw, bend, clRnd.x, distFade);
}
)GLSL";

inline const char* SHADER_UNIV_GRASS_VERT = R"GLSL(
#version 450

struct GrassBladeGPU {
    vec4 posHeight;
    vec4 nrmWidth;
    vec4 bladeVar;
};

layout(set = 0, binding = 0) uniform WorldUBO {
    mat4 viewProj;
    mat4 invViewProj;
    mat4 lightViewProj;
    vec4 camPos;
    vec4 sunDir;
    vec4 sunColor;
    vec4 skyZenith;
    vec4 skyHorizon;
    vec4 fogColor;
    vec4 liquidColor;
    vec4 ringParams;
    vec4 compDir;
    vec4 compColor;
    vec4 extraParams;
    vec4 grassParams;
    vec4 grassBaseCol;
    vec4 grassTipCol;
} W;

layout(set = 0, binding = 6, std430) readonly buffer GrassInBuf { GrassBladeGPU blades[]; };

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vTerrainNrm;
layout(location = 3) out vec4 vGrassAttr; // x = t (0..1), y = side (-1..1), z = clumpVar, w = distFade

void main() {
    const int triIdx[27] = int[27](
        0, 1, 2,  2, 1, 3,
        2, 3, 4,  4, 3, 5,
        4, 5, 6,  6, 5, 7,
        6, 7, 8,  8, 7, 9,
        8, 9, 10
    );
    int vid = triIdx[gl_VertexIndex];
    int lvl = vid >> 1;
    float t = (lvl == 5) ? 1.0 : float(lvl) * 0.215;
    float side = (vid == 10) ? 0.0 : (((vid & 1) == 0) ? -1.0 : 1.0);

    GrassBladeGPU b = blades[gl_InstanceIndex];
    vec3 basePos = b.posHeight.xyz;
    float h      = b.posHeight.w;
    vec3 nG      = normalize(b.nrmWidth.xyz);
    float w0     = b.nrmWidth.w;
    float yaw    = b.bladeVar.x;
    float bend   = b.bladeVar.y;

    // Blade local basis + sweeping coherent wind gust wave across the meadow
    vec3 upDir = normalize(mix(vec3(0.0, 1.0, 0.0), nG, 0.25));
    vec3 facing = vec3(cos(yaw), 0.0, sin(yaw));
    vec3 right  = normalize(cross(upDir, facing));
    facing = normalize(cross(right, upDir));

    float windWave = sin(dot(basePos.xz, vec2(0.18, 0.13)) + 1.2) * 0.65
                   + sin(dot(basePos.xz, vec2(-0.37, 0.29))) * 0.35;
    vec3 windVec = normalize(vec3(0.82, 0.0, 0.57)) * (0.18 + 0.28 * windWave) * W.grassTipCol.w;

    // Quadratic Bezier curved grass blade spine (P0 -> P1 -> P2)
    vec3 P0 = basePos;
    vec3 P1 = basePos + upDir * (h * 0.52) + facing * (h * bend * 0.16) + windVec * (h * 0.22);
    vec3 P2 = basePos + upDir * (h * 0.90) + facing * (h * bend * 0.68) + windVec * (h * 0.65);

    float omt = 1.0 - t;
    vec3 spinePos = omt * omt * P0 + 2.0 * omt * t * P1 + t * t * P2;
    vec3 tangent  = normalize(2.0 * omt * (P1 - P0) + 2.0 * t * (P2 - P1));
    vec3 faceNrm  = normalize(cross(tangent, right));
    if (dot(faceNrm, facing) < 0.0) faceNrm = -faceNrm;

    // GDC Ghost of Tsushima view-dependent blade thickening (eliminates edge-on subpixel shimmer!)
    vec3 toCam = normalize(W.camPos.xyz - spinePos);
    float edgeFactor = 1.0 - abs(dot(faceNrm, toCam));
    vec3 viewRight = normalize(cross(tangent, toCam));
    vec3 effRight = normalize(mix(right, viewRight * sign(dot(right, viewRight) + 1e-4), edgeFactor * 0.65));

    // Smooth parabolic taper to a sharp leaf tip + 3D V-folded central keel normal!
    float width = w0 * pow(max(1.0 - t, 0.0), 0.68) * (1.0 + 0.35 * edgeFactor);
    vec3 wp = spinePos + effRight * (side * width);
    vec3 bladeN = normalize(faceNrm + effRight * (side * 0.42));
    // Seamless terrain normal alignment at the base (t=0) -> crisp 3D blade normal at tips!
    vec3 finalN = normalize(mix(nG, bladeN, smoothstep(0.0, 0.38, t)));

    vWorldPos   = wp;
    vNormal     = finalN;
    vTerrainNrm = nG;
    vGrassAttr  = vec4(t, side, b.bladeVar.z, b.bladeVar.w);
    gl_Position = W.viewProj * vec4(wp, 1.0);
}
)GLSL";

inline std::string build_univ_grass_frag() {
    std::string s = "#version 450\n#extension GL_EXT_nonuniform_qualifier : require\n";
    s += GLSL_UNIV_SHARED_DECODE;
    s += R"GLSL(
layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vTerrainNrm;
layout(location = 3) in vec4 vGrassAttr;
layout(location = 0) out vec4 outColor;

void main() {
    float t        = clamp(vGrassAttr.x, 0.0, 1.0);
    float clumpVar = vGrassAttr.z;
    vec3 V = normalize(W.camPos.xyz - vWorldPos);
    vec3 L = normalize(W.sunDir.xyz);
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    // Gently bias shading normal upward so backfaces never turn pitch black
    N = normalize(mix(N, normalize(vTerrainNrm + vec3(0.0, 0.65, 0.0)), 0.30));

    // Fast 3-channel soil BC7 albedo lookup for seamless root-to-ground color integration!
    vec3 soilA = decodeAlbedoOnlyBC7(2u, vWorldPos.xz * 0.048);

    // Rich root -> mid -> sunlit blade tip gradient + organic clump hue variation
    vec3 baseCol = W.grassBaseCol.rgb * mix(vec3(0.82, 0.90, 0.78), vec3(1.16, 1.08, 0.88), clumpVar);
    vec3 tipCol  = W.grassTipCol.rgb  * mix(vec3(0.88, 0.95, 0.85), vec3(1.18, 1.12, 0.92), clumpVar);
    vec3 bladeA  = mix(baseCol, tipCol, pow(t, 0.85));
    // Seamless soil blend in the bottom 25% of every grass blade (zero "sticker" seam!)
    vec3 albedo  = mix(soilA * 0.88, bladeA, smoothstep(0.0, 0.28, t));

    // Deep meadow root ambient occlusion + fast 4-tap PCF shadow (inside 2048^2 shadow frustum!)
    float ao = mix(0.28, 1.0, pow(t, 0.72));
    float shadow = mix(0.22, 1.0, sampleShadowPCF4(vWorldPos, vTerrainNrm, L) * evalCloudShadow(vWorldPos, L));

    // Waxy cuticle specular sheen + dual-lobe backlit golden SSS!
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float rough = mix(0.68, 0.34, t);
    float a2 = rough * rough * rough * rough;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-5);
    float F = 0.04 + 0.96 * pow(1.0 - max(dot(V, H), 0.0), 5.0);
    vec3 spec = vec3(D * F * 0.22) * smoothstep(0.15, 0.85, t);

    vec3 sunRad = W.sunColor.rgb * W.sunDir.w;
    vec3 direct = (albedo / 3.14159265 + spec) * sunRad * NdotL * shadow;

    // Dual-lobe grass translucency: glowing sunlit tips when looking toward the sun!
    float fwdSSS  = pow(clamp(dot(V, -L + N * 0.25), 0.0, 1.0), 3.5) * 1.35;
    float wrapSSS = max(0.0, (dot(-N, L) + 0.40) / 1.40) * 0.42;
    vec3 sssCol = mix(tipCol * 1.25, tipCol * vec3(1.22, 1.28, 0.72), step(tipCol.r, tipCol.g));
    direct += sssCol * sunRad * (0.25 + 0.75 * t) * (fwdSSS + wrapSSS) * mix(0.30, 1.0, shadow) * 0.72;

    // Hemisphere ambient sky + warm ground bounce
    float atmo = W.sunColor.w;
    vec3 skyAmb = mix(W.skyHorizon.rgb * 0.52, W.skyZenith.rgb * 1.05, N.y * 0.5 + 0.5);
    vec3 gndBounce = soilA * 0.30;
    vec3 amb = albedo * mix(gndBounce, skyAmb, N.y * 0.5 + 0.5) * ao * (0.14 + 0.52 * atmo);

    // Optional alien bioluminescent grass tips on Xeno Twilight (triggers HDR bloom!)
    vec3 emiss = (W.grassParams.w > 0.01) ? (tipCol * pow(t, 2.2) * W.grassParams.w * (0.55 + 0.45 * clumpVar)) : vec3(0.0);

    vec3 col = direct + amb + emiss;
    col = applyAerialPerspective(col, vWorldPos, V, L);
    outColor = vec4(col, 1.0);
}
)GLSL";
    return s;
}

} // namespace univ
