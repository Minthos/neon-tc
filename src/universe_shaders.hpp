#pragma once
// =============================================================================
// universe_shaders.hpp — Unified Vulkan 1.2 Shaders for Infinite Procedural
//                        Planets & Moons (JTC-Direct-BC7 + Latent Hex-Tiling +
//                        Zero-LUT Analytical Blue Noise + Procedural Sky/Rings)
// =============================================================================

#include "proc_materials.hpp"
#include <string>

namespace univ {

// -----------------------------------------------------------------------------
// Shared World UBO (192 bytes)
// -----------------------------------------------------------------------------
struct alignas(16) WorldUniformGPU {
    float viewProj[16];     // 64 B
    float invViewProj[16];  // 64 B
    float camPos[4];        // xyz = eye, w = rockSlopeThresh
    float sunDir[4];        // xyz = unit sunDir, w = sunIntensity
    float sunColor[4];      // rgb = sunColor, w = atmoDensity
    float skyZenith[4];     // rgb = zenith, w = starVisibility
    float skyHorizon[4];    // rgb = horizon, w = fogDensity
    float fogColor[4];      // rgb = fogColor, w = terrainAmp
    float liquidColor[4];   // rgb = liquid/lava color, w = liquidEmissive
    float ringParams[4];    // rgb = ringColor, w = ringTilt (0 = no rings)
    float compDir[4];       // xyz = companion moon/planet dir, w = companionRadius (0 = none)
    float compColor[4];     // rgb = companionColor, w = liquidLevel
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

vec3 evalSkyColor(vec3 rd) {
    float up = clamp(rd.y, 0.0, 1.0);
    vec3 sky = mix(W.skyHorizon.rgb, W.skyZenith.rgb, pow(up, 0.55));
    // Sun disc + Mie halo
    float sDot = max(dot(rd, normalize(W.sunDir.xyz)), 0.0);
    sky += W.sunColor.rgb * (pow(sDot, 12.0) * 0.28 * W.sunColor.w + pow(sDot, 420.0) * 3.5);

    // Crisp starfield (bright on airless & twilight moons!)
    if (W.skyZenith.w > 0.01 && rd.y > -0.02) {
        vec3 sc = floor(rd * 260.0);
        float sh = fract(sin(dot(sc, vec3(127.1, 311.7, 74.7))) * 43758.5453);
        if (sh > 0.9945) {
            float br = pow((sh - 0.9945) / 0.0055, 2.0) * W.skyZenith.w * smoothstep(0.0, 0.20, rd.y);
            vec3 tint = mix(vec3(0.75, 0.85, 1.0), vec3(1.0, 0.92, 0.78), fract(sh * 913.7));
            sky += tint * br * 2.2;
        }
    }

    // Companion planet / gas giant in the sky!
    if (W.compDir.w > 0.001) {
        vec3 cDir = normalize(W.compDir.xyz);
        float ang = acos(clamp(dot(rd, cDir), -1.0, 1.0));
        float rad = W.compDir.w;
        if (ang < rad) {
            // Sphere normal on companion disc
            vec3 ref = (abs(cDir.y) < 0.9) ? vec3(0,1,0) : vec3(1,0,0);
            vec3 rt = normalize(cross(ref, cDir));
            vec3 upC = cross(cDir, rt);
            vec2 p2 = vec2(dot(rd - cDir, rt), dot(rd - cDir, upC)) / rad;
            float r2 = dot(p2, p2);
            if (r2 < 1.0) {
                vec3 sn = normalize(rt * p2.x + upC * p2.y - cDir * sqrt(1.0 - r2));
                float band = 0.5 + 0.5 * sin(p2.y * 16.0 + sin(p2.x * 5.0) * 0.7);
                vec3 pCol = mix(W.compColor.rgb * 0.72, W.compColor.rgb * 1.18, band);
                float lit = smoothstep(-0.15, 0.55, dot(sn, normalize(W.sunDir.xyz)));
                float limb = smoothstep(1.0, 0.88, r2);
                vec3 shaded = pCol * (0.04 + 1.15 * lit) + W.skyHorizon.rgb * W.sunColor.w * 0.25;
                sky = mix(sky, shaded, limb);
            }
        }
    }

    // Sweeping planetary ring arc across the sky!
    if (abs(W.ringParams.w) > 0.01 && rd.y > 0.0) {
        vec3 rNorm = normalize(vec3(sin(W.ringParams.w), 0.78, cos(W.ringParams.w) * 0.45));
        float dPlane = abs(dot(rd, rNorm));
        if (dPlane < 0.14) {
            float band = smoothstep(0.14, 0.09, dPlane) * smoothstep(0.025, 0.045, dPlane);
            float Cassini = 1.0 - 0.75 * exp(-pow((dPlane - 0.075) / 0.008, 2.0));
            float riblets = 0.75 + 0.25 * sin(dPlane * 260.0);
            float alpha = band * Cassini * riblets * 0.48 * smoothstep(0.0, 0.18, rd.y);
            sky = mix(sky, W.ringParams.rgb * 1.15, clamp(alpha, 0.0, 0.78));
        }
    }
    return sky;
}

vec3 acesTonemap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}
)GLSL";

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
    vec3 col = evalSkyColor(rd);
    col = pow(acesTonemap(col), vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
)GLSL";
    return s;
}

// -----------------------------------------------------------------------------
// 2. Unified World Geometry Vertex + Fragment Shaders (Terrain, Rocks/Ores,
//    Bark/Stems/Mushrooms/Cacti/Crystals, Alpha-Cutout Foliage/Flowers, Liquid)
// -----------------------------------------------------------------------------
inline const char* SHADER_UNIV_OBJ_VERT = R"GLSL(
#version 460
layout(set = 0, binding = 0) uniform WorldUBO {
    mat4 viewProj;
    mat4 invViewProj;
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

float hash12f(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}
float vnoise2(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12f(i + vec2(0,0)), hash12f(i + vec2(1,0)), u.x),
               mix(hash12f(i + vec2(0,1)), hash12f(i + vec2(1,1)), u.x), u.y);
}

void main() {
    vec3 Ngeom = normalize(vWorldNrm);
    vec3 V = normalize(W.camPos.xyz - vWorldPos);
    vec3 L = normalize(W.sunDir.xyz);
    uint matSlot = uint(max(0.0, round(vExtra.x)));
    int mode = int(round(vExtra.y));
    float emissBoost = vExtra.z;

    vec3 albedo = vec3(0.5);
    vec3 N = Ngeom;
    float rough = 0.7;
    float met = 0.0;
    float emiss = 0.0;
    float trans = 0.0;

#if IS_CUTOUT_PASS
    // Alpha-cutout foliage, flower blossoms, palm/fern fronds!
    vec3 nTS; float alphaC, ch7;
    decodeDirectBC7(matSlot, vUV, false, albedo, nTS, rough, alphaC, ch7);
    if (alphaC < 0.36) discard;
    if (!gl_FrontFacing) Ngeom = -Ngeom;
    // Construct cotangent frame for crisp leaf-vein & petal normal perturbation
    vec3 dp1 = dFdx(vWorldPos), dp2 = dFdy(vWorldPos);
    vec2 duv1 = dFdx(vUV), duv2 = dFdy(vUV);
    vec3 dp2perp = cross(dp2, Ngeom);
    vec3 dp1perp = cross(Ngeom, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invM = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    N = normalize(T * (nTS.x * invM) + B * (nTS.y * invM) + Ngeom * nTS.z);
    if (emissBoost > 0.05) emiss = ch7 * emissBoost;
    else trans = ch7;
#else
    if (mode == 0) {
        // Parametric Planet Terrain: slope + altitude + patch-noise blend across
        // Slot 0 (bedrock), Slot 1 (ore/outcrop), Slot 2 (lowland soil), Slot 3 (highland soil/ash/frost)
        float nPatch = vnoise2(vWorldPos.xz * 0.045) * 0.65 + vnoise2(vWorldPos.xz * 0.14) * 0.35;
        float slopeRock = 1.0 - smoothstep(W.camPos.w - 0.14, W.camPos.w + 0.06, Ngeom.y);
        float highMask  = smoothstep(4.5, 16.0, vWorldPos.y + (nPatch - 0.5) * 6.0);
        float oreMask   = smoothstep(0.68, 0.88, nPatch) * smoothstep(0.25, 0.75, slopeRock + highMask * 0.5);

        vec3 a0, n0, a1, n1, a2, n2, a3, n3;
        float r0, m0, e0, r1, m1, e1, r2, m2, e2, r3, m3, e3;
        decodeDirectBC7(0u, vUV * 0.85, true, a0, n0, r0, m0, e0);
        decodeDirectBC7(2u, vUV * 0.95, true, a2, n2, r2, m2, e2);
        decodeDirectBC7(3u, vUV * 0.95, true, a3, n3, r3, m3, e3);
        decodeDirectBC7(1u, vUV * 0.75, false, a1, n1, r1, m1, e1);

        // Blend lowland soil (2) -> highland soil/crust (3) -> steep cliff rock (0) -> ore outcrop (1)
        vec3 soilA = mix(a2, a3, highMask);
        vec3 soilN = normalize(mix(n2, n3, highMask));
        float soilR = mix(r2, r3, highMask);

        albedo = mix(soilA, a0, slopeRock);
        vec3 nTS = normalize(mix(soilN, n0, slopeRock));
        rough  = mix(soilR, r0, slopeRock);
        met    = mix(0.0, m0, slopeRock);

        albedo = mix(albedo, a1, oreMask * 0.75);
        nTS    = normalize(mix(nTS, n1, oreMask * 0.75));
        rough  = mix(rough, r1, oreMask * 0.75);
        met    = mix(met, m1, oreMask * 0.75);
        if ((mats[1].flags & 4u) != 0u) emiss = e1 * oreMask * 0.75;

        // World-space TBN for terrain
        vec3 T = normalize(cross(vec3(0, 0, 1), Ngeom));
        vec3 B = cross(Ngeom, T);
        N = normalize(T * nTS.x + B * nTS.y + Ngeom * nTS.z);
        // Zero-LUT 3D analytical blue-noise micro-sparkle (sand/snow/mica glint!)
        float sparkle = blueNoise3DMicro(vWorldPos, 28.0);
        albedo = clamp(albedo + sparkle * 0.045, 0.0, 1.0);
        rough  = clamp(rough - sparkle * 0.14, 0.10, 0.99);
    } else if (mode == 1) {
        // 3D Biplanar Fractured Rock / Metallic Ore / Crystal Boulder!
        float ch7;
        decodeBiplanar(matSlot, vWorldPos, Ngeom, 0.42, albedo, N, rough, met, ch7);
        float spk = blueNoise3DMicro(vWorldPos, 36.0);
        albedo = clamp(albedo + spk * 0.055, 0.0, 1.0);
        rough  = clamp(rough - abs(spk) * 0.22, 0.10, 0.98);
        if (emissBoost > 0.05) emiss = ch7 * emissBoost;
    } else if (mode == 4) {
        // Liquid Water / Methane Sea / Molten Lava Plane
        float w1 = vnoise2(vWorldPos.xz * 0.45);
        float w2 = vnoise2(vWorldPos.xz * 1.35 + vec2(3.1, -1.7));
        vec3 nw = normalize(vec3((w1 - 0.5) * 0.14, 1.0, (w2 - 0.5) * 0.14));
        N = nw;
        float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
        vec3 reflSky = evalSkyColor(reflect(-V, N));
        if (W.liquidColor.w > 0.2) {
            // Molten lava crust + glowing magma cracks!
            float crust = smoothstep(0.32, 0.72, w1 * 0.65 + w2 * 0.35);
            vec3 darkCrust = vec3(0.08, 0.05, 0.04);
            vec3 magma = W.liquidColor.rgb * (1.2 + 1.8 * (1.0 - crust));
            vec3 col = mix(magma * W.liquidColor.w, darkCrust, crust * 0.88);
            float dist = length(W.camPos.xyz - vWorldPos);
            float fogF = 1.0 - exp(-dist * W.skyHorizon.w);
            col = mix(col, W.fogColor.rgb, clamp(fogF, 0.0, 0.92));
            outColor = vec4(pow(acesTonemap(col), vec3(1.0 / 2.2)), 1.0);
            return;
        }
        albedo = mix(W.liquidColor.rgb, reflSky, clamp(0.18 + 0.80 * fres, 0.0, 0.96));
        rough = vExtra.w;
        emiss = W.liquidColor.w * 0.35;
    } else {
        // Solid Bark, Stems, Giant Mushroom Caps, Cacti, Agave, Hexagonal Crystal Spires!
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
        if (emissBoost > 0.05) emiss = ch7 * emissBoost;
        // Crystalline sheen on mineral crystal spires
        if ((mats[matSlot].flags & 8u) != 0u) { met = 0.25; rough = min(rough, 0.26); }
    }
#endif

    // GGX PBR Direct Sun + Hemisphere Sky Ambient + Backlit Botanical Translucency + Bioluminescence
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
    vec3 direct = (kD * albedo / 3.14159265 + spec) * sunRad * NdotL;

    // Backlit subsurface scattering for leaves & flower petals!
    if (trans > 0.01) {
        float back = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0) * 0.65 + max(dot(-N, L), 0.0) * 0.45;
        direct += albedo * sunRad * trans * back * 0.85;
    }

    // Hemisphere ambient scaled by atmosphere density (harsh dark shadows on airless moons!)
    float atmo = W.sunColor.w;
    vec3 skyAmb = mix(W.skyHorizon.rgb * 0.35, W.skyZenith.rgb * 0.85, N.y * 0.5 + 0.5);
    vec3 gndBounce = mix(W.skyHorizon.rgb * 0.18, albedo * 0.30, 0.5);
    vec3 amb = mix(gndBounce, skyAmb, N.y * 0.5 + 0.5) * albedo * (0.04 + 0.42 * atmo);
    // Crisp specular IBL reflection for glossy ice / metallic ore / water
    vec3 reflEnv = evalSkyColor(reflect(-V, N));
    vec3 specAmb = reflEnv * F * (1.0 - rough) * (0.12 + 0.48 * atmo);

    vec3 col = direct + amb + specAmb + albedo * emiss * 2.4;

    // Atmospheric distance perspective fog
    if (W.skyHorizon.w > 1e-5) {
        float dist = length(W.camPos.xyz - vWorldPos);
        float fogF = 1.0 - exp(-dist * W.skyHorizon.w);
        vec3 fogCol = mix(W.fogColor.rgb, W.skyHorizon.rgb, clamp(0.35 + 0.4 * max(dot(-V, L), 0.0), 0.0, 1.0));
        col = mix(col, fogCol, clamp(fogF, 0.0, 0.90));
    }

    col = pow(acesTonemap(col), vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
)GLSL";
    return s;
}

} // namespace univ
