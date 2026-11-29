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
// Shared World UBO (320 bytes)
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
    float fogColor[4];       // rgb = fogColor, w = terrainAmp
    float liquidColor[4];    // rgb = liquid/lava color, w = liquidEmissive
    float ringParams[4];     // rgb = ringColor, w = ringTilt (0 = no rings)
    float compDir[4];        // xyz = companion dir, w = companionRadius (0 = none)
    float compColor[4];      // rgb = companionColor, w = liquidLevel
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
} W;

layout(set = 0, binding = 1, std430) readonly buffer MatBuf { MatRecord mats[]; };
layout(set = 0, binding = 2) uniform sampler sampAniso;
layout(set = 0, binding = 3) uniform texture2D texPool[];
layout(set = 0, binding = 4) uniform sampler2DShadow shadowMap;

float hash12_sky(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}
float vnoise_sky(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12_sky(i + vec2(0,0)), hash12_sky(i + vec2(1,0)), u.x),
               mix(hash12_sky(i + vec2(0,1)), hash12_sky(i + vec2(1,1)), u.x), u.y);
}
float fbm_sky(vec2 p) {
    float v = 0.0, a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 5; ++i) {
        v += a * vnoise_sky(p);
        p = rot * p * 2.04 + vec2(13.1, 7.7);
        a *= 0.5;
    }
    return v;
}

// Latent-space variance-preserving hex-tiling (Heitz & Neyret 2018 directly in BC7 latent space!)
void hexSampleLatent(uint t0, uint t1, vec2 uv, vec4 m0, vec4 m1, out vec4 s0, out vec4 s1) {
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
    vec2 ddx = dFdx(uv);
    vec2 ddy = dFdy(uv);
    vec2 o1 = fract(sin(vec2(dot(v1, vec2(127.1, 311.7)), dot(v1, vec2(269.5, 183.3)))) * 43758.5453);
    vec2 o2 = fract(sin(vec2(dot(v2, vec2(127.1, 311.7)), dot(v2, vec2(269.5, 183.3)))) * 43758.5453);
    vec2 o3 = fract(sin(vec2(dot(v3, vec2(127.1, 311.7)), dot(v3, vec2(269.5, 183.3)))) * 43758.5453);

    vec4 a0 = textureGrad(sampler2D(texPool[nonuniformEXT(t0)], sampAniso), uv + o1, ddx, ddy);
    vec4 b0 = textureGrad(sampler2D(texPool[nonuniformEXT(t0)], sampAniso), uv + o2, ddx, ddy);
    vec4 c0 = textureGrad(sampler2D(texPool[nonuniformEXT(t0)], sampAniso), uv + o3, ddx, ddy);
    vec4 a1 = textureGrad(sampler2D(texPool[nonuniformEXT(t1)], sampAniso), uv + o1, ddx, ddy);
    vec4 b1 = textureGrad(sampler2D(texPool[nonuniformEXT(t1)], sampAniso), uv + o2, ddx, ddy);
    vec4 c1 = textureGrad(sampler2D(texPool[nonuniformEXT(t1)], sampAniso), uv + o3, ddx, ddy);

    float invL = inversesqrt(max(w1*w1 + w2*w2 + w3*w3, 1e-4));
    s0 = clamp(m0 + (w1*(a0 - m0) + w2*(b0 - m0) + w3*(c0 - m0)) * invL, 0.0, 1.0);
    s1 = clamp(m1 + (w1*(a1 - m1) + w2*(b1 - m1) + w3*(c1 - m1)) * invL, 0.0, 1.0);
}

void decodeDirectBC7(uint matIdx, vec2 uv, bool useHex,
                     out vec3 albedo, out vec3 nrmTS, out float rough, out float ch6, out float ch7) {
    MatRecord m = mats[matIdx];
    vec4 s0, s1;
    if (useHex) {
        hexSampleLatent(m.tex0Idx, m.tex1Idx, uv, m.latMean0, m.latMean1, s0, s1);
    } else {
        s0 = texture(sampler2D(texPool[nonuniformEXT(m.tex0Idx)], sampAniso), uv);
        s1 = texture(sampler2D(texPool[nonuniformEXT(m.tex1Idx)], sampAniso), uv);
    }
    vec4 c0 = vec4(
        dot(m.M0[0], s0) + dot(m.M1[0], s1) + m.bias0.x,
        dot(m.M0[1], s0) + dot(m.M1[1], s1) + m.bias0.y,
        dot(m.M0[2], s0) + dot(m.M1[2], s1) + m.bias0.z,
        dot(m.M0[3], s0) + dot(m.M1[3], s1) + m.bias0.w
    );
    vec4 c1 = vec4(
        dot(m.M0[4], s0) + dot(m.M1[4], s1) + m.bias1.x,
        dot(m.M0[5], s0) + dot(m.M1[5], s1) + m.bias1.y,
        dot(m.M0[6], s0) + dot(m.M1[6], s1) + m.bias1.z,
        dot(m.M0[7], s0) + dot(m.M1[7], s1) + m.bias1.w
    );
    albedo = clamp(c0.rgb, 0.0, 1.0);
    vec2 nxy = clamp(vec2(c0.w, c1.x), 0.0, 1.0) * 2.0 - 1.0;
    nrmTS = vec3(nxy, sqrt(max(1e-4, 1.0 - dot(nxy, nxy))));
    rough = clamp(c1.y, 0.06, 0.99);
    ch6   = clamp(c1.z, 0.0, 1.0);
    ch7   = clamp(c1.w, 0.0, 1.0);
}

// Fast 2-tap Biplanar 3D Rock/Mineral projection (zero seams on cut/faceted boulders!)
void decodeBiplanar(uint matIdx, vec3 wp, vec3 wn, float scale,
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
    wA = pow(wA, 4.0); wB = pow(wB, 4.0);
    float invW = 1.0 / max(wA + wB, 1e-5);
    wA *= invW; wB *= invW;

    vec3 a1, n1, a2, n2; float r1, m1, e1, r2, m2, e2;
    decodeDirectBC7(matIdx, uvA, false, a1, n1, r1, m1, e1);
    decodeDirectBC7(matIdx, uvB, false, a2, n2, r2, m2, e2);
    albedo = a1 * wA + a2 * wB;
    rough  = r1 * wA + r2 * wB;
    met    = m1 * wA + m2 * wB;
    ch7    = e1 * wA + e2 * wB;
    vec3 wn1 = normalize(tA * n1.x + bA * n1.y + wn * n1.z);
    vec3 wn2 = normalize(tB * n2.x + bB * n2.y + wn * n2.z);
    worldN = normalize(wn1 * wA + wn2 * wB);
}

// Physically-inspired Rayleigh + Mie Sky + Procedural Sunlit Cloud Deck + Rings + Companion
vec3 evalSkyColor(vec3 rd, bool includeClouds) {
    float up = clamp(rd.y, 0.0, 1.0);
    vec3 sunD = normalize(W.sunDir.xyz);
    float sDot = max(dot(rd, sunD), 0.0);
    float atmo = W.sunColor.w;

    // Rayleigh vertical gradient + warm forward-scattered Mie horizon glow
    vec3 sky = mix(W.skyHorizon.rgb, W.skyZenith.rgb, pow(up, 0.48));
    float horizonBand = exp(-up * 6.5) * atmo;
    sky += W.sunColor.rgb * (pow(sDot, 6.0) * 0.32 * horizonBand + pow(sDot, 24.0) * 0.25 * atmo + pow(sDot, 520.0) * 4.5);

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
        float ribbon1 = sin(aUV.x * 2.4 + fbm_sky(aUV * 0.85) * 4.5);
        float ribbon2 = sin(aUV.x * 3.8 - aUV.y * 1.2 + fbm_sky(aUV * 1.2) * 3.6);
        float band = (exp(-ribbon1 * ribbon1 * 8.0) + 0.65 * exp(-ribbon2 * ribbon2 * 10.0))
                   * smoothstep(0.06, 0.32, rd.y) * smoothstep(0.90, 0.28, rd.y);
        vec3 aurCol = mix(vec3(0.06, 0.95, 0.68), vec3(0.66, 0.24, 1.00), fbm_sky(aUV * 1.4));
        sky += aurCol * band * 0.68 * W.skyZenith.w;
    }

    // Multi-layer procedural volumetric sunlit cumulus + high wispy cirrus clouds!
    if (includeClouds && atmo > 0.30 && rd.y > 0.015) {
        vec2 cUV = rd.xz / (rd.y + 0.12) * 0.62;
        float n1 = fbm_sky(cUV + vec2(2.4, -1.7));
        float n2 = fbm_sky(cUV * 2.3 + vec2(n1 * 1.05, -n1 * 0.72));
        float n3 = vnoise_sky(cUV * 5.6 + vec2(n2 * 0.8, n1 * 0.9));
        float shape = n1 * 0.56 + n2 * 0.30 + n3 * 0.14;
        float density = smoothstep(0.47, 0.74, shape);
        // Directional 2-step self-shadowing toward sun for sculpted 3D puffy silver-lined cumulus!
        vec2 sunStep = sunD.xz / max(rd.y + 0.22, 0.22) * 0.105;
        float nSun = fbm_sky(cUV + sunStep + vec2(2.4, -1.7)) * 0.68
                   + fbm_sky((cUV + sunStep) * 2.3 + vec2(n1 * 1.05, -n1 * 0.72)) * 0.32;
        float powder = 1.0 - exp(-density * 2.4);
        float lit = clamp(0.40 + 1.85 * (shape - nSun) + 0.65 * pow(sDot, 5.0) * powder, 0.08, 1.55);
        vec3 cloudDark = mix(W.skyZenith.rgb * 0.48, W.skyHorizon.rgb * 0.62, 0.48);
        vec3 cloudLit  = mix(vec3(0.95, 0.97, 1.00), W.sunColor.rgb * 1.65, 0.55);
        vec3 cloudCol  = mix(cloudDark, cloudLit, clamp(lit, 0.0, 1.0));
        cloudCol += W.sunColor.rgb * pow(sDot, 10.0) * (1.0 - density * 0.60) * 0.50;
        float horizonFade = smoothstep(0.015, 0.18, rd.y);
        sky = mix(sky, cloudCol, density * horizonFade * 0.86 * atmo);

        // High-altitude wispy cirrus streaks
        vec2 ciUV = rd.xz / (rd.y + 0.08) * vec2(1.45, 0.42);
        float ci = smoothstep(0.56, 0.82, fbm_sky(ciUV + vec2(-4.1, 3.3))) * (1.0 - density * 0.7);
        sky = mix(sky, mix(W.skyHorizon.rgb, W.sunColor.rgb * 1.45, 0.58), ci * horizonFade * 0.36 * atmo);
    }
    return sky;
}

// 16-tap IGN-rotated Vogel-Disk PCF Directional Sun Shadow Sampling!
float sampleShadowPCF(vec3 worldPos, vec3 Ngeom, vec3 L) {
    float ndl = max(dot(Ngeom, L), 0.0);
    // Normal-offset + slight receiver bias eliminates shadow acne cleanly without peter-panning
    vec3 pBias = worldPos + Ngeom * (0.08 + 0.14 * (1.0 - ndl)) + L * 0.05;
    vec4 sc = W.lightViewProj * vec4(pBias, 1.0);
    vec3 proj = sc.xyz / sc.w;
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0)
        return 1.0;

    float rot = fract(52.9829189 * fract(0.06711056 * gl_FragCoord.x + 0.00583715 * gl_FragCoord.y)) * 6.2831853;
    float cR = cos(rot), sR = sin(rot);
    float texel = 1.0 / 2048.0;
    float radius = 2.6 * texel;
    float sum = 0.0;
    for (int i = 0; i < 16; ++i) {
        float r = sqrt((float(i) + 0.5) / 16.0) * radius;
        float th = float(i) * 2.39996323;
        vec2 off = vec2(cos(th), sin(th)) * r;
        vec2 rOff = vec2(cR * off.x - sR * off.y, sR * off.x + cR * off.y);
        sum += texture(shadowMap, vec3(uv + rOff, proj.z - 0.00045));
    }
    // Smooth fade near shadow frustum edges
    float edge = smoothstep(0.0, 0.06, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    return mix(1.0, sum * (1.0 / 16.0), edge);
}

// Filmic ACES with slight contrast polish
vec3 acesTonemap(vec3 x) {
    x *= 1.08;
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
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
    vec4 camPos, sunDir, sunColor, skyZenith, skyHorizon, fogColor, liquidColor, ringParams, compDir, compColor;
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
    vec3 a, n; float r, alphaC, ch7;
    decodeDirectBC7(mSlot, vUV, false, a, n, r, alphaC, ch7);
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
    gl_Position = vec4(p, 0.9999, 1.0);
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
    col = pow(acesTonemap(col), vec3(1.0 / 2.2));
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
    vec4 camPos, sunDir, sunColor, skyZenith, skyHorizon, fogColor, liquidColor, ringParams, compDir, compColor;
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
    // Softened foliage shadow prevents harsh black self-shadowing while keeping deep canopy shade
    shadow = mix(0.28, 1.0, sampleShadowPCF(vWorldPos, Ngeom, L));
#else
    if (mode == 0) {
        // Photorealistic Terrain: Biplanar Cliff Rock (ZERO stretching!) + Dual-Scale Soil/Sand/Snow
        //                         + Baked Curvature Cavity AO & Erosion Deposition + 3D Strata Relief!
        float camDist  = length(W.camPos.xyz - vWorldPos);
        float microFade = smoothstep(52.0, 7.0, camDist);
        float curv     = clamp(vExtra.w, 0.0, 1.0);
        float sediment = clamp(vExtra.z, 0.0, 1.0);
        float concavity = clamp((0.50 - curv) * 2.1, 0.0, 1.0);
        float convexity = clamp((curv - 0.50) * 2.1, 0.0, 1.0);

        // True geometric cavity AO darkens gullies, canyon creases, crater bowls & boulder hollows!
        vertAO = clamp(1.0 - 0.50 * concavity, 0.46, 1.0);

        float nMacro = fbm_sky(vWorldPos.xz * 0.020);
        float nPatch = vnoise_sky(vWorldPos.xz * 0.052) * 0.62 + vnoise_sky(vWorldPos.xz * 0.16) * 0.38;
        // Erosion gullies collect alluvial soil/scree; exposed convex ridges reveal bare bedrock!
        float slopeAdj = clamp(Ngeom.y + sediment * 0.08 - convexity * 0.11, 0.0, 1.0);
        float slopeRaw = 1.0 - smoothstep(W.camPos.w - 0.16, W.camPos.w + 0.06, slopeAdj);
        float hiBase   = (W.fogColor.w < 40.0) ? W.fogColor.w : 6.0;
        float highRaw  = smoothstep(hiBase - 4.5, hiBase + 8.5, vWorldPos.y + (nPatch - 0.5) * 5.2 + concavity * 2.4);
        float oreMask  = smoothstep(0.68, 0.88, nPatch) * smoothstep(0.24, 0.78, slopeRaw + highRaw * 0.45);

        // Dual-scale soil/sand/snow: sweeping macro hex-tiled layer + crisp close-up micro detail!
        vec3 a2, n2, a3, n3;
        float r2, m2, h2, r3, m3, h3;
        decodeDirectBC7(2u, vUV * 0.48, true, a2, n2, r2, m2, h2);
        decodeDirectBC7(3u, vUV * 0.52, true, a3, n3, r3, m3, h3);

        // Height-based splat: highland scree/snow/crust settles into lowland crevices & gullies
        float wHigh = heightBlend(h2, h3, highRaw);
        vec3  soilA = mix(a2, a3, wHigh);
        vec3  soilN = normalize(mix(n2, n3, wHigh));
        float soilR = mix(r2, r3, wHigh);
        float soilH = mix(h2, h3, wHigh);

        // Crisp foreground micro-detail pass for nearby ground (sand ripples, soil crumbs, pebbles, frost!)
        if (microFade > 0.02) {
            vec3 am, nm; float rm, mm, hm;
            uint microSlot = (wHigh > 0.55) ? 3u : 2u;
            decodeDirectBC7(microSlot, vUV * 2.35, false, am, nm, rm, mm, hm);
            float microLuma = dot(am, vec3(0.333));
            soilA *= mix(1.0, clamp(0.76 + 0.48 * microLuma, 0.72, 1.28), microFade * 0.65);
            soilN  = normalize(vec3(soilN.xy + nm.xy * (0.68 * microFade), soilN.z));
            soilR  = mix(soilR, rm, microFade * 0.40);
            soilH  = mix(soilH, hm, microFade * 0.35);
        }

        // Convert planar soil tangent normal to world space cleanly
        vec3 T = normalize(cross(vec3(0, 0, 1), Ngeom));
        vec3 B = cross(Ngeom, T);
        vec3 soilNW = normalize(T * soilN.x + B * soilN.y + Ngeom * soilN.z);

        // TRUE 3D WORLD-SPACE BIPLANAR PROJECTION for cliff rock (ZERO vertical UV stretching!)
        vec3 rockA = soilA, rockNW = soilNW;
        float rockR = soilR, rockM = 0.0, rockH = soilH;
        float wRock = 0.0;
        if (slopeRaw > 0.015) {
            decodeBiplanar(0u, vWorldPos, Ngeom, 0.145, rockA, rockNW, rockR, rockM, rockH);
            if (microFade > 0.02) {
                vec3 arm, nrmW; float rrm, mrm, hrm;
                decodeBiplanar(0u, vWorldPos, Ngeom, 0.56, arm, nrmW, rrm, mrm, hrm);
                float rLuma = dot(arm, vec3(0.333));
                rockA *= mix(1.0, clamp(0.74 + 0.52 * rLuma, 0.68, 1.32), microFade * 0.65);
                rockNW = normalize(mix(rockNW, nrmW, microFade * 0.42));
                rockR  = mix(rockR, rrm, microFade * 0.35);
            }
            wRock = heightBlend(soilH, rockH, slopeRaw);
        }

        albedo = mix(soilA, rockA, wRock);
        N      = normalize(mix(soilNW, rockNW, wRock));
        rough  = mix(soilR, rockR, wRock);
        met    = mix(0.0, rockM, wRock);

        if (oreMask > 0.03) {
            vec3 a1, n1W; float r1, m1, h1;
            decodeBiplanar(1u, vWorldPos, Ngeom, 0.22, a1, n1W, r1, m1, h1);
            float om = oreMask * 0.72;
            albedo = mix(albedo, a1, om);
            N      = normalize(mix(N, n1W, om));
            rough  = mix(rough, r1, om);
            met    = mix(met, m1, om);
            if ((mats[1].flags & 4u) != 0u) emiss = h1 * oreMask * 0.75;
        }

        // 3D Geological cliff strata ledges (BOTH realistic color banding AND true 3D normal ledge tilt!)
        float strataPhase = vWorldPos.y * 1.45 + nPatch * 3.8 + nMacro * 2.8;
        float strata1     = 0.80 + 0.36 * sin(strataPhase);
        float strata2     = 0.90 + 0.20 * sin(vWorldPos.y * 4.8 + nPatch * 6.5);
        float strataGrad  = cos(strataPhase) * 0.55 + cos(vWorldPos.y * 4.8 + nPatch * 6.5) * 0.28;
        float cliffCrev   = mix(1.0, 0.68 + 0.32 * rockH, wRock);
        albedo *= (0.80 + 0.38 * nMacro) * mix(1.0, strata1 * strata2, wRock * 0.80) * cliffCrev;
        // Tilt normal vertically along sedimentary rock ledges so sunlight sculpts every stratum in 3D!
        N = normalize(N + vec3(0.0, strataGrad * wRock * 0.34, 0.0));

        // Curvature-driven geological weathering:
        //   - Convex rock ridges & cliff rims catch subtle sun-bleached edge wear
        //   - Concave drainage chutes & talus hollows darken with damp silt/detritus
        albedo *= (1.0 + 0.18 * convexity * wRock - 0.18 * sediment * (1.0 - 0.5 * wRock));
        rough   = clamp(rough + 0.08 * sediment - 0.06 * convexity * wRock, 0.12, 0.98);

        // Lush emerald moss & clinging jungle foliage ONLY on humid liquid-water karst/tropical worlds!
        if (W.compColor.w > -50.0 && W.fogColor.w > 40.0 && W.liquidColor.w < 0.05 && W.liquidColor.g > 0.26) {
            float ridgeCover = smoothstep(0.18, 0.58, Ngeom.y) * smoothstep(0.18, 0.66, nPatch + sediment * 0.35) * wRock;
            vec3 jungleMoss = mix(vec3(0.045, 0.17, 0.045), a2 * vec3(0.78, 1.16, 0.68), nMacro);
            albedo = mix(albedo, jungleMoss, ridgeCover * 0.90);
            rough  = mix(rough, 0.88, ridgeCover * 0.78);
        }

        // Physics-driven alpine snowline + snow collecting naturally inside concave mountain gullies!
        if (W.fogColor.w < 25.0 && W.liquidColor.w < 0.05) {
            float snowSlope = smoothstep(0.38, 0.74, Ngeom.y + concavity * 0.22);
            float snowLine  = smoothstep(W.fogColor.w - 1.0, W.fogColor.w + 6.5, vWorldPos.y + (nPatch - 0.5) * 4.5 + concavity * 3.5) * snowSlope;
            albedo = mix(albedo, vec3(0.86, 0.91, 0.98), snowLine * 0.95);
            rough  = mix(rough, 0.40, snowLine * 0.85);
        }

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
        shadow = sampleShadowPCF(vWorldPos, Ngeom, L);
    } else if (mode == 1) {
        // 3D Biplanar Fractured Rock / Metallic Ore / Luminous Vein Boulder w/ Dual-Scale Micro Detail
        float ch7;
        decodeBiplanar(matSlot, vWorldPos, Ngeom, 0.38, albedo, N, rough, met, ch7);
        vec3 am, nm; float rm, mm, hm;
        decodeBiplanar(matSlot, vWorldPos, Ngeom, 1.35, am, nm, rm, mm, hm);
        albedo *= clamp(0.78 + 0.44 * dot(am, vec3(0.333)), 0.72, 1.28);
        N = normalize(mix(N, nm, 0.38));
        float spk = blueNoise3DMicro(vWorldPos, 38.0);
        albedo = clamp(albedo + spk * 0.04, 0.0, 1.0);
        rough  = clamp(rough - abs(spk) * 0.18, 0.12, 0.98);
        if (emissBoost > 0.05) emiss = ch7 * emissBoost;
        shadow = sampleShadowPCF(vWorldPos, Ngeom, L);
    } else if (mode == 4) {
        // Depth-Aware Beer-Lambert Translucent Water OR Crusted Pahoehoe Molten Lava!
        float depth = max(0.0, vExtra.w);
        float w1 = fbm_sky(vWorldPos.xz * 0.34);
        float w2 = fbm_sky(vWorldPos.xz * 1.45 + vec2(3.1, -1.7));
        float w3 = vnoise_sky(vWorldPos.xz * 5.2 + vec2(-2.3, 4.1));
        if (W.liquidColor.w > 0.25) {
            // Dramatic Icelandic pahoehoe lava: ~78% dark craggy basalt plates cracked by fiery crimson-orange magma veins!
            float ridgeA = abs(fbm_sky(vWorldPos.xz * 0.22 + vec2(w1 * 1.6, -w2 * 1.1)) - 0.50);
            float ridgeB = abs(fbm_sky(vWorldPos.xz * 0.58 + vec2(-w2 * 1.2, w1 * 1.4)) - 0.50);
            float crackA = 1.0 - smoothstep(0.010, 0.068, ridgeA);
            float crackB = (1.0 - smoothstep(0.008, 0.042, ridgeB)) * 0.62;
            float molten = clamp(max(crackA, crackB), 0.0, 1.0);
            vec3 darkBasalt = vec3(0.022, 0.019, 0.022) * (0.65 + 0.70 * w2);
            vec3 magma = mix(vec3(0.88, 0.06, 0.004), vec3(2.25, 0.42, 0.015), smoothstep(0.05, 0.65, molten));
            magma = mix(magma, vec3(3.30, 1.45, 0.16), smoothstep(0.68, 0.98, molten));
            vec3 col = mix(darkBasalt, magma, smoothstep(0.06, 0.82, molten));
            col += vec3(0.95, 0.16, 0.01) * smoothstep(0.28, 0.0, depth) * 0.25;
            float dist = length(W.camPos.xyz - vWorldPos);
            float fogF = 1.0 - exp(-dist * W.skyHorizon.w);
            col = mix(col, W.fogColor.rgb, clamp(fogF, 0.0, 0.88));
            outColor = vec4(pow(acesTonemap(col), vec3(1.0 / 2.2)), 1.0);
            return;
        }
        // Crisp multi-scale wind-rippled water normals & realistic mountain+sky+cloud reflection!
        vec3 nw = normalize(vec3((w2 - 0.5) * 0.16 + (w3 - 0.5) * 0.07, 1.0, (w1 - 0.5) * 0.16 - (w3 - 0.5) * 0.07));
        N = nw;
        float NdotV = max(dot(N, V), 0.001);
        float fres = 0.02 + 0.98 * pow(1.0 - NdotV, 5.0);
        vec3 Rw = reflect(-V, N);
        vec3 reflSky = evalSkyColor(Rw, true);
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
        float sunGlint = pow(max(dot(N, Hw), 0.0), 580.0) * 8.5 * sampleShadowPCF(vWorldPos, vec3(0,1,0), L);
        vec3 col = mix(bodyCol, reflSky, clamp(fres * 1.04, 0.06, 0.95)) + W.sunColor.rgb * sunGlint;
        col = mix(col, vec3(0.88, 0.93, 0.96), foam * 0.64);
        col += W.liquidColor.rgb * W.liquidColor.w * 0.75;
        float dist = length(W.camPos.xyz - vWorldPos);
        float fogF = 1.0 - exp(-dist * W.skyHorizon.w);
        col = mix(col, W.fogColor.rgb, clamp(fogF, 0.0, 0.86));
        outColor = vec4(pow(acesTonemap(col), vec3(1.0 / 2.2)), 1.0);
        return;
    } else if (mode == 5) {
        // SHARP FLAT-FACETED REFRACTIVE/FRESNEL MINERAL CRYSTAL (Quartz / Ice / Amethyst / Sulfur!)
        vec3 nTS; float ch6, ch7;
        decodeDirectBC7(matSlot, vUV, false, albedo, nTS, rough, ch6, ch7);
        // Keep crisp flat geometric face normal with only delicate internal striation perturbation!
        vec3 dp1 = dFdx(vWorldPos), dp2 = dFdy(vWorldPos);
        vec2 duv1 = dFdx(vUV), duv2 = dFdy(vUV);
        vec3 T = normalize(cross(dp2, Ngeom) * duv1.x + cross(Ngeom, dp1) * duv2.x + vec3(1e-5));
        vec3 B = normalize(cross(Ngeom, T));
        N = normalize(Ngeom + (T * nTS.x + B * nTS.y) * 0.14);
        rough = clamp(rough * 0.55, 0.04, 0.22);
        // Glassy Fresnel sky reflection + translucent internal depth scatter!
        float NdotV = max(dot(N, V), 0.001);
        float fres = 0.06 + 0.94 * pow(1.0 - NdotV, 4.0);
        vec3 refl = evalSkyColor(reflect(-V, N), true);
        float backScatter = pow(clamp(dot(V, -L + N * 0.3), 0.0, 1.0), 3.0);
        vec3 Hc = normalize(L + V);
        float specSharp = pow(max(dot(N, Hc), 0.0), 320.0) * 4.2;
        shadow = sampleShadowPCF(vWorldPos, Ngeom, L);
        vec3 inner = albedo * (0.28 + 0.72 * vertAO) * (0.35 + 0.65 * max(dot(N, L), 0.0) * shadow + 0.75 * backScatter);
        vec3 col = mix(inner, refl * (0.85 + 0.35 * albedo), clamp(fres * 0.85, 0.08, 0.92));
        col += W.sunColor.rgb * specSharp * shadow + albedo * ch7 * emissBoost * 1.4;
        if (W.skyHorizon.w > 1e-5) {
            float dist = length(W.camPos.xyz - vWorldPos);
            float fogF = 1.0 - exp(-dist * W.skyHorizon.w * exp(-max(vWorldPos.y, 0.0) * 0.025));
            col = mix(col, W.fogColor.rgb, clamp(fogF, 0.0, 0.88));
        }
        outColor = vec4(pow(acesTonemap(col), vec3(1.0 / 2.2)), 1.0);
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
        shadow = (matSlot >= 6u) ? mix(0.24, 1.0, sampleShadowPCF(vWorldPos, Ngeom, L))
                                 : sampleShadowPCF(vWorldPos, Ngeom, L);
    }
#endif

    // GGX PBR Direct Sun (modulated by 2048x2048 PCF shadow!) + Hemisphere Sky/Ground Ambient + SSS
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
    vec3 spec = (D * Gv * Gl * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - met);

    vec3 sunRad = W.sunColor.rgb * W.sunDir.w;
    vec3 direct = (kD * albedo / 3.14159265 + spec) * sunRad * NdotL * shadow;

    // Backlit botanical subsurface scattering (leaves, pine needles & translucent petals glow when backlit!)
    if (trans > 0.01) {
        float back = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 2.5) * 0.72 + max(dot(-N, L), 0.0) * 0.42;
        direct += albedo * sunRad * trans * back * mix(0.35, 1.0, shadow) * 0.85;
    }

    // Physically grounded hemisphere ambient (cool sky light in shadows + warm ground/lava bounce!)
    float atmo = W.sunColor.w;
    vec3 skyAmb = mix(W.skyHorizon.rgb * 0.54, W.skyZenith.rgb * 1.05, N.y * 0.5 + 0.5);
    vec3 gndBounce = mix(W.fogColor.rgb * 0.28, albedo * 0.30, 0.5);
    if (W.liquidColor.w > 0.5) {
        // Fiery molten lava bounce illuminating undersides of dark volcanic basalt boulders!
        gndBounce += W.liquidColor.rgb * (0.22 * exp(-max(vWorldPos.y + 1.0, 0.0) * 0.14));
    }
    vec3 amb = mix(gndBounce, skyAmb, N.y * 0.5 + 0.5) * albedo * (0.04 + 0.32 * atmo) * vertAO;

    // Crisp specular sky reflection for wet shore, ice, metallic ores & glossy leaves
    vec3 reflEnv = evalSkyColor(reflect(-V, N), false);
    vec3 specAmb = reflEnv * F * (1.0 - rough) * (0.08 + 0.45 * atmo) * vertAO;

    vec3 col = direct + amb + specAmb + albedo * emiss * 2.5;

    // Height-dependent exponential aerial perspective fog with Mie sun in-scattering!
    if (W.skyHorizon.w > 1e-5) {
        float dist = length(W.camPos.xyz - vWorldPos);
        float hDecay = exp(-max(vWorldPos.y - 2.0, 0.0) * 0.022);
        float fogF = 1.0 - exp(-dist * W.skyHorizon.w * hDecay);
        float sunScatter = pow(max(dot(-V, L), 0.0), 5.0);
        vec3 fogCol = mix(W.fogColor.rgb, W.sunColor.rgb * 0.95 + W.skyHorizon.rgb * 0.45, sunScatter * 0.42 * atmo);
        col = mix(col, fogCol, clamp(fogF, 0.0, 0.88));
    }

    col = pow(acesTonemap(col), vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
)GLSL";
    return s;
}

} // namespace univ
