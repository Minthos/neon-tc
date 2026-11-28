#pragma once

namespace jtc {

// ---------------------------------------------------------------------------
// 1. Directional Sun Shadow Map Shaders (2048x2048 D32_SFLOAT)
// ---------------------------------------------------------------------------
inline const char* SHADER_SHADOW_VERT = R"GLSL(
#version 460
layout(location = 0) in vec4 inPosU;
layout(location = 1) in vec4 inNrmV;
layout(location = 2) in vec4 inTan;

layout(push_constant) uniform PC {
    mat4 lightVP;
    uint matId;
    uint isMasked;
} pc;

layout(location = 0) out vec2 vUv;
layout(location = 1) flat out uint vMatId;
layout(location = 2) flat out uint vMasked;

void main() {
    vUv = vec2(inPosU.w, inNrmV.w);
    vMatId = pc.matId;
    vMasked = pc.isMasked;
    gl_Position = pc.lightVP * vec4(inPosU.xyz, 1.0);
}
)GLSL";

inline const char* SHADER_SHADOW_FRAG = R"GLSL(
#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler2D texAlpha[];

layout(location = 0) in vec2 vUv;
layout(location = 1) flat in uint vMatId;
layout(location = 2) flat in uint vMasked;

void main() {
    if (vMasked != 0u) {
        if (texture(texAlpha[nonuniformEXT(vMatId)], vUv).r < 0.5) discard;
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// 2. Visibility Buffer Rasterizer (1920x1080 R32_UINT + D32_SFLOAT)
// Writes (globalTriId + 1) into vis buffer; 0 = sky
// ---------------------------------------------------------------------------
inline const char* SHADER_VIS_VERT = R"GLSL(
#version 460
layout(location = 0) in vec4 inPosU;
layout(location = 1) in vec4 inNrmV;
layout(location = 2) in vec4 inTan;

layout(push_constant) uniform PC {
    mat4 viewProj;
    uint firstTri;
    uint matId;
    uint isMasked;
} pc;

layout(location = 0) out vec2 vUv;
layout(location = 1) flat out uint vFirstTri;
layout(location = 2) flat out uint vMatId;
layout(location = 3) flat out uint vMasked;

void main() {
    vUv = vec2(inPosU.w, inNrmV.w);
    vFirstTri = pc.firstTri;
    vMatId = pc.matId;
    vMasked = pc.isMasked;
    gl_Position = pc.viewProj * vec4(inPosU.xyz, 1.0);
}
)GLSL";

inline const char* SHADER_VIS_FRAG = R"GLSL(
#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler2D texAlpha[];

layout(location = 0) in vec2 vUv;
layout(location = 1) flat in uint vFirstTri;
layout(location = 2) flat in uint vMatId;
layout(location = 3) flat in uint vMasked;

layout(location = 0) out uint outVis;

void main() {
    if (vMasked != 0u) {
        if (texture(texAlpha[nonuniformEXT(vMatId)], vUv).r < 0.5) discard;
    }
    outVis = vFirstTri + uint(gl_PrimitiveID) + 1u;
}
)GLSL";

// ---------------------------------------------------------------------------
// Shared GLSL snippet for Visibility-Buffer analytic perspective-correct
// barycentrics, UV + exact screen-space derivatives (dUV/dx, dUV/dy), and lighting!
// ---------------------------------------------------------------------------
inline const char* GLSL_VIS_COMMON = R"GLSL(
struct SceneVertex {
    vec4 posU;
    vec4 nrmV;
    vec4 tan;
};

struct FrameUniforms {
    mat4 viewProj;
    mat4 lightVP;
    vec4 camPos;
    vec4 sunDir;     // normalized toward sun
    vec4 sunColor;
    vec4 skyColor;
    vec4 groundColor;
    int screenW;
    int screenH;
    uint frameIdx;
    uint maxMissPerMip;
};

struct VisSample {
    vec3 worldPos;
    vec3 worldNrm;
    vec3 worldTan;
    float tanSign;
    vec2 uv;
    vec2 dUVdx;
    vec2 dUVdy;
};

VisSample reconstructVis(uint triId, vec2 pixCenter, FrameUniforms fu,
                         SceneVertex v0, SceneVertex v1, SceneVertex v2) {
    vec4 c0 = fu.viewProj * vec4(v0.posU.xyz, 1.0);
    vec4 c1 = fu.viewProj * vec4(v1.posU.xyz, 1.0);
    vec4 c2 = fu.viewProj * vec4(v2.posU.xyz, 1.0);

    float iw0 = 1.0 / max(abs(c0.w), 1e-6) * (c0.w >= 0.0 ? 1.0 : -1.0);
    float iw1 = 1.0 / max(abs(c1.w), 1e-6) * (c1.w >= 0.0 ? 1.0 : -1.0);
    float iw2 = 1.0 / max(abs(c2.w), 1e-6) * (c2.w >= 0.0 ? 1.0 : -1.0);

    vec2 p0 = c0.xy * iw0;
    vec2 p1 = c1.xy * iw1;
    vec2 p2 = c2.xy * iw2;

    // Pixel center in NDC [-1, 1]
    vec2 ndc = (pixCenter / vec2(fu.screenW, fu.screenH)) * 2.0 - 1.0;
    vec2 dNdcDx = vec2(2.0 / float(fu.screenW), 0.0);
    vec2 dNdcDy = vec2(0.0, 2.0 / float(fu.screenH));

    // Edge equations in NDC
    vec2 e1 = p1 - p0;
    vec2 e2 = p2 - p0;
    float det = e1.x * e2.y - e1.y * e2.x;
    float invDet = (abs(det) > 1e-12) ? (1.0 / det) : 0.0;

    // Screen-space barycentrics (l0, l1, l2) + exact partial derivatives
    vec2 d = ndc - p0;
    float l1 = (d.x * e2.y - d.y * e2.x) * invDet;
    float l2 = (e1.x * d.y - e1.y * d.x) * invDet;
    float l0 = 1.0 - l1 - l2;

    float dl1dx = (dNdcDx.x * e2.y) * invDet;
    float dl2dx = (-e1.y * dNdcDx.x) * invDet;
    float dl0dx = -dl1dx - dl2dx;

    float dl1dy = (-dNdcDy.y * e2.x) * invDet;
    float dl2dy = (e1.x * dNdcDy.y) * invDet;
    float dl0dy = -dl1dy - dl2dy;

    // Perspective-correct interpolation: f = (l0*iw0*f0 + l1*iw1*f1 + l2*iw2*f2) / (l0*iw0 + l1*iw1 + l2*iw2)
    float wSum = l0 * iw0 + l1 * iw1 + l2 * iw2;
    float invW = (abs(wSum) > 1e-12) ? (1.0 / wSum) : 1.0;
    vec3 bc = vec3(l0 * iw0, l1 * iw1, l2 * iw2) * invW;

    float dwDx = dl0dx * iw0 + dl1dx * iw1 + dl2dx * iw2;
    float dwDy = dl0dy * iw0 + dl1dy * iw1 + dl2dy * iw2;

    vec2 uv0 = vec2(v0.posU.w, v0.nrmV.w);
    vec2 uv1 = vec2(v1.posU.w, v1.nrmV.w);
    vec2 uv2 = vec2(v2.posU.w, v2.nrmV.w);

    vec2 uv = uv0 * bc.x + uv1 * bc.y + uv2 * bc.z;
    vec2 dNumDx = uv0 * (dl0dx * iw0) + uv1 * (dl1dx * iw1) + uv2 * (dl2dx * iw2);
    vec2 dNumDy = uv0 * (dl0dy * iw0) + uv1 * (dl1dy * iw1) + uv2 * (dl2dy * iw2);
    vec2 dUVdx = (dNumDx - uv * dwDx) * invW;
    vec2 dUVdy = (dNumDy - uv * dwDy) * invW;

    // Clamp extreme grazing derivatives on sub-pixel slivers
    dUVdx = clamp(dUVdx, vec2(-0.5), vec2(0.5));
    dUVdy = clamp(dUVdy, vec2(-0.5), vec2(0.5));

    VisSample s;
    s.worldPos = v0.posU.xyz * bc.x + v1.posU.xyz * bc.y + v2.posU.xyz * bc.z;
    s.worldNrm = normalize(v0.nrmV.xyz * bc.x + v1.nrmV.xyz * bc.y + v2.nrmV.xyz * bc.z);
    s.worldTan = normalize(v0.tan.xyz * bc.x + v1.tan.xyz * bc.y + v2.tan.xyz * bc.z);
    s.tanSign = (v0.tan.w < 0.0) ? -1.0 : 1.0;
    s.uv = uv;
    s.dUVdx = dUVdx;
    s.dUVdy = dUVdy;
    return s;
}
)GLSL";

// Shared MatMeta struct for GLSL (must match JTC8MatMetaGPU byte-for-byte!)
inline const char* GLSL_JTC8_META = R"GLSL(
struct MatMeta {
    vec4 meanLo;
    vec4 meanHi;
    vec4 invWeightLo;
    vec4 invWeightHi;
    vec4 invLo[8];
    vec4 invHi[8];
    vec4 latMinLo;
    vec4 latMaxLo;
    vec4 latMinHi;
    vec4 latMaxHi;

    uint width;
    uint height;
    uint baseW;
    uint baseH;

    uvec4 dirOffset;
    uvec4 payloadOffset;
    uvec4 vtileOffset;
    uvec4 tilesX;
    uvec4 tilesY;
    vec4 qMip; // [0]=q0, [1]=q1, [2]=q2, [3]=qSlope
    uint isAlphaMasked;
    uint baseTexIdx;
    uint pad0;
    uint pad1;
};

struct VTileInfo {
    uint matId;
    uint mip;
    uint tx;
    uint ty;
};
)GLSL";

// ---------------------------------------------------------------------------
// 2b. Fast O(1) Precomputed-Surface 4x MSAA Merging + 2-Pass Edge Compactor
// Uses CPU-precomputed `triSurf[triId]` (connected coplanar continuous-(pos,uv,nrm)
// patches -> exact barycentric continuity, zero UV-seam/crease/specular loss,
// and only 4 uint reads per edge pixel instead of 12 vertex buffer fetches!).
// ---------------------------------------------------------------------------
inline const char* GLSL_MSAA4_SURFACE_MERGE = R"GLSL(
const vec2 MSAA4_OFF[4] = vec2[4](
    vec2(-0.125, -0.375),
    vec2( 0.375, -0.125),
    vec2(-0.375,  0.125),
    vec2( 0.125,  0.375)
);

int gatherMsaa4Surfaces(ivec2 px, out uint outIds[4], out vec2 outOff[4], out float outW[4]) {
    uint v0 = texelFetch(texVisMS, px, 0).r;
    uint v1 = texelFetch(texVisMS, px, 1).r;
    uint v2 = texelFetch(texVisMS, px, 2).r;
    uint v3 = texelFetch(texVisMS, px, 3).r;

    if (v0 == v1 && v0 == v2 && v0 == v3) {
        outIds[0] = v0; outOff[0] = vec2(0.0); outW[0] = 1.0;
        return 1;
    }

    uint v[4] = uint[4](v0, v1, v2, v3);
    uint s[4] = uint[4](
        (v0 > 0u) ? triSurf[v0 - 1u] : 0u,
        (v1 > 0u) ? triSurf[v1 - 1u] : 0u,
        (v2 > 0u) ? triSurf[v2 - 1u] : 0u,
        (v3 > 0u) ? triSurf[v3 - 1u] : 0u
    );

    int nG = 0;
    for (int i = 0; i < 4; ++i) {
        uint si = s[i];
        bool seen = false;
        for (int j = 0; j < i; ++j) if (s[j] == si) { seen = true; break; }
        if (seen) continue;
        float totalCnt = 0.0;
        uint bestTri = v[i];
        float bestTriCnt = 0.0;
        vec2 bestTriOff = MSAA4_OFF[i];
        for (int j = i; j < 4; ++j) {
            if (s[j] != si) continue;
            totalCnt += 1.0;
            uint tj = v[j];
            float tc = 0.0;
            vec2 toff = vec2(0.0);
            for (int k = j; k < 4; ++k) {
                if (v[k] == tj) { tc += 1.0; toff += MSAA4_OFF[k]; }
            }
            if (tc > bestTriCnt) {
                bestTriCnt = tc;
                bestTri = tj;
                bestTriOff = toff / tc;
            }
        }
        outIds[nG] = bestTri;
        outOff[nG] = bestTriOff;
        outW[nG]   = totalCnt * 0.25;
        nG++;
    }
    return nG;
}
)GLSL";

// Fast 2-Pass Deferred MSAA Classifier & Workgroup-Batched Edge Compactor
// Splits screen into coherent 1x non-edge pixels (imgVis1x) + compacted indirect true-edge list (edgePixels[])!
inline std::string build_shader_msaa4_classify() {
    return std::string("#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n") + R"GLSL(
layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;
layout(std430, set = 0, binding = 1) readonly buffer TriSurfBuf { uint triSurf[]; };
layout(set = 0, binding = 2, r32ui) writeonly uniform uimage2D imgVis1x;
layout(std430, set = 0, binding = 3) buffer EdgeMeta {
    uint indX;
    uint indY;
    uint indZ;
    uint edgeCount;
    uint pureInteriorPx;
    uint mergedToOnePx;
    uint evalsPerTri;
    uint evalsPerSurf;
};
layout(std430, set = 0, binding = 4) writeonly buffer EdgePixels { uint edgePixels[]; };
layout(push_constant) uniform PC { uint w, h, collectStats, pad; } pc;

shared uint s_wgCount;
shared uint s_wgBase;

void main() {
    uint ltid = gl_LocalInvocationIndex;
    if (ltid == 0u) s_wgCount = 0u;
    barrier();

    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    bool inBounds = (px.x < int(pc.w) && px.y < int(pc.h));
    bool isEdge = false;
    uint localSlot = 0u;

    if (inBounds) {
        uint v0 = texelFetch(texVisMS, px, 0).r;
        uint v1 = texelFetch(texVisMS, px, 1).r;
        uint v2 = texelFetch(texVisMS, px, 2).r;
        uint v3 = texelFetch(texVisMS, px, 3).r;
        if (v0 == v1 && v0 == v2 && v0 == v3) {
            imageStore(imgVis1x, px, uvec4(v0, 0u, 0u, 0u));
            if (pc.collectStats != 0u) {
                atomicAdd(pureInteriorPx, 1u);
                atomicAdd(evalsPerTri, 1u);
                atomicAdd(evalsPerSurf, 1u);
            }
        } else {
            uint s0 = (v0 > 0u) ? triSurf[v0 - 1u] : 0u;
            uint s1 = (v1 > 0u) ? triSurf[v1 - 1u] : 0u;
            uint s2 = (v2 > 0u) ? triSurf[v2 - 1u] : 0u;
            uint s3 = (v3 > 0u) ? triSurf[v3 - 1u] : 0u;
            bool sameSurf = (s0 == s1 && s0 == s2 && s0 == s3);
            if (pc.collectStats != 0u) {
                uint v[4] = uint[4](v0, v1, v2, v3);
                uint s[4] = uint[4](s0, s1, s2, s3);
                uint nTri = 0u, nSurf = 0u;
                for (int i = 0; i < 4; ++i) {
                    bool seenT = false, seenS = false;
                    for (int j = 0; j < i; ++j) {
                        if (v[j] == v[i]) seenT = true;
                        if (s[j] == s[i]) seenS = true;
                    }
                    if (!seenT) nTri++;
                    if (!seenS) nSurf++;
                }
                atomicAdd(evalsPerTri, nTri);
                atomicAdd(evalsPerSurf, nSurf);
                if (sameSurf) atomicAdd(mergedToOnePx, 1u);
            }
            if (sameSurf) {
                uint rep = v0;
                uint c0 = 1u + uint(v1 == v0) + uint(v2 == v0) + uint(v3 == v0);
                uint c1 = uint(v1 != v0) * (1u + uint(v2 == v1) + uint(v3 == v1));
                uint c2 = uint(v2 != v0 && v2 != v1) * (1u + uint(v3 == v2));
                if (c1 > c0) { rep = v1; c0 = c1; }
                if (c2 > c0) { rep = v2; }
                imageStore(imgVis1x, px, uvec4(rep, 0u, 0u, 0u));
            } else {
                imageStore(imgVis1x, px, uvec4(0xFFFFFFFFu, 0u, 0u, 0u));
                isEdge = true;
                localSlot = atomicAdd(s_wgCount, 1u);
            }
        }
    }
    barrier();

    if (ltid == 0u && s_wgCount > 0u) {
        s_wgBase = atomicAdd(edgeCount, s_wgCount);
        atomicMax(indX, (s_wgBase + s_wgCount + 63u) >> 6u);
    }
    barrier();

    if (isEdge) {
        edgePixels[s_wgBase + localSlot] = uint(px.x) | (uint(px.y) << 16u);
    }
}
)GLSL";
}

// ---------------------------------------------------------------------------
// 3. Compute Pass 0: Visibility-Buffer Tile Discovery & LRU Timestamp Touch
// mode=1: 1x MSAA / coherent interior pass (skips 0xFFFFFFFFu edge sentinel)
// mode=2: compacted indirect 4x MSAA edge pass (local_size_x=64, 100% dense warps!)
// ---------------------------------------------------------------------------
inline std::string build_shader_lru_discover(int msaa = 1) {
    std::string hdr = (msaa == 2)
        ? "#version 460\nlayout(local_size_x = 64) in;\n"
        : "#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n";
    std::string visDecl = (msaa == 1)
        ? "layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;\n"
        : "layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\n"
          "layout(std430, set = 0, binding = 11) readonly buffer EdgeMeta { uint indX, indY, indZ, edgeCount; };\n"
          "layout(std430, set = 0, binding = 12) readonly buffer EdgePixels { uint edgePixels[]; };\n"
          "layout(std430, set = 0, binding = 13) readonly buffer TriSurfBuf { uint triSurf[]; };\n";
    std::string mainBody = (msaa != 1) ? (std::string(GLSL_MSAA4_SURFACE_MERGE) + R"GLSL(
void processVisSample(uint vis, vec2 screenPos) {
    if (vis == 0u) return;
    uint triId = vis - 1u;
    uint matId = triMat[triId];
    uint mw = metas[matId].width;
    uint mh = metas[matId].height;
    if (mw <= 64u && mh <= 64u) return;

    SceneVertex v0 = verts[indices[triId * 3u + 0u]];
    SceneVertex v1 = verts[indices[triId * 3u + 1u]];
    SceneVertex v2 = verts[indices[triId * 3u + 2u]];
    VisSample vs = reconstructVis(triId, screenPos, fu, v0, v1, v2);

    vec2 texSz = vec2(mw, mh);
    float lx = length(vs.dUVdx * texSz);
    float ly = length(vs.dUVdy * texSz);
    float majorL = max(lx, ly);
    float minorL = max(min(lx, ly), majorL * 0.125);
    float lod = max(0.0, log2(max(minorL, 1.0)));
    if (lod >= 3.0) return;

    int mip0 = int(floor(lod));
    float frac = lod - float(mip0);
    vec2 uvW = fract(vs.uv);

    if (frac <= 0.90 && mip0 < 3) touchAndRequestChain(matId, uvW, mip0);
    if (frac >= 0.10 && (mip0 + 1) < 3) touchAndRequestChain(matId, uvW, mip0 + 1);
}

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= edgeCount) return;
    uint packed = edgePixels[idx];
    ivec2 px = ivec2(int(packed & 0xFFFFu), int(packed >> 16u));

    uint uIds[4];
    vec2 uOff[4];
    float uW[4];
    int nU = gatherMsaa4Surfaces(px, uIds, uOff, uW);
    for (int k = 0; k < nU; ++k) {
        processVisSample(uIds[k], vec2(px) + 0.5 + uOff[k]);
    }
}
)GLSL") : std::string(R"GLSL(
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= fu.screenW || px.y >= fu.screenH) return;

    uint vis = imageLoad(imgVis, px).r;
    if (vis == 0u || vis == 0xFFFFFFFFu) return;

    uint triId = vis - 1u;
    uint matId = triMat[triId];
    uint mw = metas[matId].width;
    uint mh = metas[matId].height;
    if (mw <= 64u && mh <= 64u) return; // tiny solid-color material -> always uses base mip

    SceneVertex v0 = verts[indices[triId * 3u + 0u]];
    SceneVertex v1 = verts[indices[triId * 3u + 1u]];
    SceneVertex v2 = verts[indices[triId * 3u + 2u]];
    VisSample vs = reconstructVis(triId, vec2(px) + 0.5, fu, v0, v1, v2);

    vec2 texSz = vec2(mw, mh);
    float lx = length(vs.dUVdx * texSz);
    float ly = length(vs.dUVdy * texSz);
    // Anisotropic LOD matching hardware textureGrad (minor axis, capped at 8x aniso to match 4px border)
    float majorL = max(lx, ly);
    float minorL = max(min(lx, ly), majorL * 0.125);
    float lod = max(0.0, log2(max(minorL, 1.0)));
    if (lod >= 3.0) return;

    int mip0 = int(floor(lod));
    float frac = lod - float(mip0);
    vec2 uvW = fract(vs.uv);

    if (frac <= 0.90 && mip0 < 3) {
        touchAndRequestChain(matId, uvW, mip0);
    }
    if (frac >= 0.10 && (mip0 + 1) < 3) {
        touchAndRequestChain(matId, uvW, mip0 + 1);
    }
}
)GLSL");
    return hdr
        + GLSL_VIS_COMMON + GLSL_JTC8_META + "\n" + visDecl + R"GLSL(
layout(std430, set = 0, binding = 1) readonly buffer VertBuf { SceneVertex verts[]; };
layout(std430, set = 0, binding = 2) readonly buffer IdxBuf  { uint indices[]; };
layout(std430, set = 0, binding = 3) readonly buffer TriMatBuf { uint triMat[]; };
layout(std430, set = 0, binding = 4) readonly buffer MetaBuf { MatMeta metas[]; };
layout(std140, set = 0, binding = 5) uniform FrameU { FrameUniforms fu; };

layout(std430, set = 0, binding = 6) readonly buffer PageTable { uint pageTable[]; };
layout(std430, set = 0, binding = 7) buffer VTileLastUsed { uint vtileLastUsed[]; };
layout(std430, set = 0, binding = 8) buffer VTileQueued   { uint vtileQueued[]; };
layout(std430, set = 0, binding = 9) buffer MissCounts    { uint missCount[4]; };
layout(std430, set = 0, binding = 10) writeonly buffer MissQueues { uint missQueue[]; };

void touchAndRequestChain(uint matId, vec2 uvW, int startMip) {
    // Touch target mip; only walk parent chain if the child is currently NOT resident (needed for closed-loop decode!)
    for (int L = startMip; L <= 2; ++L) {
        uint tilesX = metas[matId].tilesX[L];
        uint tilesY = metas[matId].tilesY[L];
        uint tx = min(uint(uvW.x * float(tilesX)), tilesX - 1u);
        uint ty = min(uint(uvW.y * float(tilesY)), tilesY - 1u);
        uint vtile = metas[matId].vtileOffset[L] + ty * tilesX + tx;
        vtileLastUsed[vtile] = fu.frameIdx;
        if (pageTable[vtile] != 0xFFFFFFFFu) {
            // Already resident! No need to pin parent mips in the LRU cache.
            break;
        }
        if (atomicCompSwap(vtileQueued[vtile], 0u, 1u) == 0u) {
            uint idx = atomicAdd(missCount[L], 1u);
            if (idx < fu.maxMissPerMip) {
                missQueue[uint(L) * fu.maxMissPerMip + idx] = vtile;
            }
        }
    }
}
)GLSL" + mainBody;
}

// ---------------------------------------------------------------------------
// 4. Compute Pass 0b: Parallel 256-Thread GPU Persistent LRU Eviction & Allocator
// Zero CPU-GPU stalls, O(numSlots/256) parallel scan (~0.02 ms!), drives vkCmdDispatchIndirect!
// ---------------------------------------------------------------------------
inline const char* SHADER_LRU_ALLOC = R"GLSL(
#version 460
layout(local_size_x = 256) in;

layout(std430, set = 0, binding = 0) buffer PageTable     { uint pageTable[]; };
layout(std430, set = 0, binding = 1) readonly buffer VTileLastUsed { uint vtileLastUsed[]; };
layout(std430, set = 0, binding = 2) buffer VTileQueued   { uint vtileQueued[]; };
layout(std430, set = 0, binding = 3) buffer MissCounts    { uint missCount[4]; };
layout(std430, set = 0, binding = 4) readonly buffer MissQueues { uint missQueue[]; };

layout(std430, set = 0, binding = 5) buffer SlotOwners    { uint slotOwner[8192]; };
layout(std430, set = 0, binding = 6) buffer LruState {
    uint clockHand;
    uint frameMissesM2;
    uint frameMissesM1;
    uint frameMissesM0;
    uint frameEvictions;
    uint residentCount;
    uint pad0;
    uint pad1;
};

struct DecodeJob {
    uint vtile;
    uint slot;
};
layout(std430, set = 0, binding = 7) writeonly buffer DecodeJobs { DecodeJob decodeJobs[]; };
layout(std430, set = 0, binding = 8) writeonly buffer IndirectCmds { uvec4 indirectCmd[3]; };

layout(push_constant) uniform PC {
    uint frameIdx;
    uint maxMissPerMip;
    uint numSlots; // 8192
    uint pad;
} pc;

// 4 priority tiers for eviction:
//   0 = empty slot, 1 = very stale (age >= 8), 2 = stale (2 <= age < 8), 3 = last frame (age == 1)
// Active-this-frame slots (age == 0) are NEVER placed in any eviction tier!
shared uint s_tierCnt[4];
shared uint s_tierOff[4];
shared uint s_tierWrite[4];
shared uint s_availSlots[8192];
shared uint s_availCursor;
shared uint s_totalAvail;
shared uint s_evictCount;
shared uint s_newResident;
shared uint s_counts[3];

void main() {
    uint tid = gl_LocalInvocationID.x;
    if (tid < 4u) {
        s_tierCnt[tid] = 0u;
        s_tierWrite[tid] = 0u;
    }
    if (tid == 0u) {
        s_availCursor = 0u;
        s_evictCount = 0u;
        s_newResident = 0u;
    }
    barrier();

    // Pass 1: Parallel count of slots in each eviction priority tier (16 slots per thread)
    uint hand = clockHand;
    for (uint i = tid; i < pc.numSlots; i += 256u) {
        uint s = (hand + i) & (pc.numSlots - 1u);
        uint owner = slotOwner[s];
        if (owner == 0xFFFFFFFFu) {
            atomicAdd(s_tierCnt[0], 1u);
        } else {
            uint lastF = vtileLastUsed[owner];
            if (lastF < pc.frameIdx) {
                uint age = pc.frameIdx - lastF;
                uint tier = (age >= 8u) ? 1u : ((age >= 2u) ? 2u : 3u);
                atomicAdd(s_tierCnt[tier], 1u);
            }
        }
    }
    barrier();

    if (tid == 0u) {
        s_tierOff[0] = 0u;
        s_tierOff[1] = s_tierCnt[0];
        s_tierOff[2] = s_tierOff[1] + s_tierCnt[1];
        s_tierOff[3] = s_tierOff[2] + s_tierCnt[2];
        s_totalAvail = s_tierOff[3] + s_tierCnt[3];
    }
    barrier();

    // Pass 2: Parallel scatter of evictable slot indices sorted by priority tier
    for (uint i = tid; i < pc.numSlots; i += 256u) {
        uint s = (hand + i) & (pc.numSlots - 1u);
        uint owner = slotOwner[s];
        if (owner == 0xFFFFFFFFu) {
            uint pos = s_tierOff[0] + atomicAdd(s_tierWrite[0], 1u);
            s_availSlots[pos] = s;
        } else {
            uint lastF = vtileLastUsed[owner];
            if (lastF < pc.frameIdx) {
                uint age = pc.frameIdx - lastF;
                uint tier = (age >= 8u) ? 1u : ((age >= 2u) ? 2u : 3u);
                uint pos = s_tierOff[tier] + atomicAdd(s_tierWrite[tier], 1u);
                s_availSlots[pos] = s;
            }
        }
    }
    barrier();

    // Pass 3: Allocate missed tiles coarsest-first (mip 2 -> mip 1 -> mip 0) in parallel!
    for (int m = 2; m >= 0; --m) {
        uint n = min(missCount[m], pc.maxMissPerMip);
        uint baseOff = uint(m) * pc.maxMissPerMip;
        uint cur = s_availCursor;
        uint rem = (s_totalAvail > cur) ? (s_totalAvail - cur) : 0u;
        uint allocN = min(n, rem);

        for (uint i = tid; i < n; i += 256u) {
            uint vtile = missQueue[baseOff + i];
            vtileQueued[vtile] = 0u;
            if (i < allocN) {
                uint slot = s_availSlots[cur + i];
                uint oldOwner = slotOwner[slot];
                if (oldOwner != 0xFFFFFFFFu) {
                    pageTable[oldOwner] = 0xFFFFFFFFu;
                    atomicAdd(s_evictCount, 1u);
                } else {
                    atomicAdd(s_newResident, 1u);
                }
                pageTable[vtile] = slot;
                slotOwner[slot] = vtile;
                decodeJobs[baseOff + i] = DecodeJob(vtile, slot);
            }
        }
        barrier();

        if (tid == 0u) {
            s_availCursor = cur + allocN;
            s_counts[m] = allocN;
            indirectCmd[m] = uvec4(allocN * 36u, 1u, 1u, 0u);
            missCount[m] = 0u;
        }
        barrier();
    }

    if (tid == 0u) {
        clockHand = (hand + s_availCursor) & (pc.numSlots - 1u);
        frameEvictions = s_evictCount;
        residentCount += s_newResident;
        frameMissesM2 = s_counts[2];
        frameMissesM1 = s_counts[1];
        frameMissesM0 = s_counts[0];
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// 5. Compute Pass 1: 8-Channel JTC Variable-Rate Block Decoder -> Persistent LRU Atlas
// Dispatched via vkCmdDispatchIndirect (mip 2 -> barrier -> mip 1 -> barrier -> mip 0)
// Each 8x8 workgroup decodes 1 of the 36 covering 8x8 blocks of a 40x40 physical LRU tile!
// ---------------------------------------------------------------------------
inline std::string build_shader_jtc8_decode_tile() {
    return std::string("#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 8, local_size_y = 8) in;\n")
        + GLSL_JTC8_META + R"GLSL(

struct DecodeJob {
    uint vtile;
    uint slot;
};

layout(std430, set = 0, binding = 0) readonly buffer MetaBuf { MatMeta metas[]; };
layout(std430, set = 0, binding = 1) readonly buffer VTileInfoBuf { VTileInfo vtileInfos[]; };
layout(std430, set = 0, binding = 2) readonly buffer DirBuf { uint globalDir[]; };
layout(std430, set = 0, binding = 3) readonly buffer PayBuf { uint globalPayload[]; };
layout(std430, set = 0, binding = 4) readonly buffer PageTable { uint pageTable[]; };
layout(std430, set = 0, binding = 5) readonly buffer DecodeJobs { DecodeJob decodeJobs[]; };

layout(set = 0, binding = 6, rgba8) writeonly uniform image2D imgLru0;
layout(set = 0, binding = 7, rgba8) writeonly uniform image2D imgLru1;
layout(set = 0, binding = 8) uniform sampler2D texLru0; // read parent mip from LRU atlas!
layout(set = 0, binding = 9) uniform sampler2D texLru1;
layout(set = 0, binding = 10) uniform sampler2D texBase0[]; // bindless mip 3 base textures (lat 0..3)
layout(set = 0, binding = 11) uniform sampler2D texBase1[]; // bindless mip 3 base textures (lat 4..7)

layout(push_constant) uniform PC {
    uint mipLevel;
    uint maxMissPerMip;
} pc;

const float DCT_C[64] = float[64](
     0.35355339,  0.35355339,  0.35355339,  0.35355339,  0.35355339,  0.35355339,  0.35355339,  0.35355339,
     0.49039264,  0.41573481,  0.27778512,  0.09754516, -0.09754516, -0.27778512, -0.41573481, -0.49039264,
     0.46193977,  0.19134172, -0.19134172, -0.46193977, -0.46193977, -0.19134172,  0.19134172,  0.46193977,
     0.41573481, -0.09754516, -0.49039264, -0.27778512,  0.27778512,  0.49039264,  0.09754516, -0.41573481,
     0.35355339, -0.35355339, -0.35355339,  0.35355339,  0.35355339, -0.35355339, -0.35355339,  0.35355339,
     0.27778512, -0.49039264,  0.09754516,  0.41573481, -0.41573481, -0.09754516,  0.49039264, -0.27778512,
     0.19134172, -0.46193977,  0.46193977, -0.19134172, -0.19134172,  0.46193977, -0.46193977,  0.19134172,
     0.09754516, -0.27778512,  0.41573481, -0.49039264,  0.49039264, -0.41573481,  0.27778512, -0.09754516
);

const uint ZIGZAG[64] = uint[64](
     0u,  1u,  8u, 16u,  9u,  2u,  3u, 10u,
    17u, 24u, 32u, 25u, 18u, 11u,  4u,  5u,
    12u, 19u, 26u, 33u, 40u, 48u, 41u, 34u,
    27u, 20u, 13u,  6u,  7u, 14u, 21u, 28u,
    35u, 42u, 49u, 56u, 57u, 50u, 43u, 36u,
    29u, 22u, 15u, 23u, 30u, 37u, 44u, 51u,
    58u, 59u, 52u, 45u, 38u, 31u, 39u, 46u,
    53u, 60u, 61u, 54u, 47u, 55u, 62u, 63u
);

shared uint s_words[256];
shared vec4 s_dct0[64];
shared vec4 s_dct1[64];
shared vec4 s_tmp0[64];
shared vec4 s_tmp1[64];
shared uint s_activeMask;

uint rBitPos;
uint rNumWords;

uint peek16() {
    uint w = rBitPos >> 5u;
    uint b = rBitPos & 31u;
    uint w0 = (w < rNumWords) ? s_words[w] : 0u;
    uint w1 = (w + 1u < rNumWords) ? s_words[w + 1u] : 0u;
    uint v = w0 >> b;
    if (b > 16u) v |= (w1 << (32u - b));
    return v & 0xFFFFu;
}
uint readBits(uint n) {
    if (n == 0u) return 0u;
    uint w = rBitPos >> 5u;
    uint b = rBitPos & 31u;
    uint w0 = (w < rNumWords) ? s_words[w] : 0u;
    uint w1 = (w + 1u < rNumWords) ? s_words[w + 1u] : 0u;
    uint v = w0 >> b;
    if (b + n > 32u) v |= (w1 << (32u - b));
    rBitPos += n;
    return v & ((1u << n) - 1u);
}
uint readEG0() {
    uint p = peek16();
    uint m = uint(findLSB(p | 0x8000u));
    rBitPos += m + 1u;
    uint rem = (m > 0u) ? readBits(m) : 0u;
    return ((1u << m) | rem) - 1u;
}
uint readRiceCapped(uint k) {
    uint p = peek16();
    uint q = uint(findLSB((~p) | 0x2000u));
    rBitPos += q + 1u;
    if (q >= 12u) q = 12u + readEG0();
    uint r = (k > 0u) ? readBits(k) : 0u;
    return (q << k) | r;
}

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 8u + tx;

    uint jobIdx = gl_WorkGroupID.x / 36u;
    uint localBlk = gl_WorkGroupID.x % 36u;
    int lbx = int(localBlk % 6u);
    int lby = int(localBlk / 6u);

    DecodeJob job = decodeJobs[pc.mipLevel * pc.maxMissPerMip + jobIdx];
    VTileInfo vt = vtileInfos[job.vtile];
    MatMeta m = metas[vt.matId];

    uint mipW = max(1u, m.width >> vt.mip);
    uint mipH = max(1u, m.height >> vt.mip);
    uint blocksX = max(1u, mipW >> 3u);
    uint blocksY = max(1u, mipH >> 3u);

    // Coordinate relative to the 32x32 tile core: [-8..39], valid physical tile is [-4..35] -> [0..39]
    int relX = (lbx - 1) * 8 + int(tx);
    int relY = (lby - 1) * 8 + int(ty);
    int physX = relX + 4;
    int physY = relY + 4;
    bool inTile = (physX >= 0 && physX < 40 && physY >= 0 && physY < 40);

    // Wrapped virtual block coordinate
    int vbx = (int(vt.tx) * 4 + lbx - 1) & int(blocksX - 1u);
    int vby = (int(vt.ty) * 4 + lby - 1) & int(blocksY - 1u);
    uint dirIdx = m.dirOffset[vt.mip] + uint(vby) * blocksX + uint(vbx);
    uint entry = globalDir[dirIdx];
    uint nw = entry & 0xFFu;
    uint payOff = m.payloadOffset[vt.mip] + (entry >> 8u);

    // Fetch parent bilinear prediction (in continuous latent float space)
    vec4 pred0 = vec4(0.0);
    vec4 pred1 = vec4(0.0);
    if (inTile) {
        vec2 virtPix = vec2(int(vt.tx) * 32 + relX, int(vt.ty) * 32 + relY);
        vec4 u0, u1;
        if (vt.mip == 2u) {
            vec2 uv = (virtPix + 0.5) / vec2(mipW, mipH);
            u0 = textureLod(texBase0[nonuniformEXT(m.baseTexIdx)], uv, 0.0);
            u1 = textureLod(texBase1[nonuniformEXT(m.baseTexIdx)], uv, 0.0);
        } else {
            uint pmip = vt.mip + 1u;
            uint ptx = vt.tx >> 1u;
            uint pty = vt.ty >> 1u;
            uint pvtile = m.vtileOffset[pmip] + pty * m.tilesX[pmip] + ptx;
            uint pSlot = pageTable[pvtile];
            if (pSlot != 0xFFFFFFFFu) {
                uint psx = pSlot & 127u;
                uint psy = pSlot >> 7u;
                // Child pixel center in parent tile local coordinates (core = [0..32], border = [-4..36])
                vec2 pLocal = (virtPix + 0.5) * 0.5 - vec2(float(ptx * 32u), float(pty * 32u));
                vec2 pAtlasPx = vec2(float(psx * 40u + 4u), float(psy * 40u + 4u)) + pLocal;
                vec2 pUv = pAtlasPx / vec2(5120.0, 2560.0);
                u0 = textureLod(texLru0, pUv, 0.0);
                u1 = textureLod(texLru1, pUv, 0.0);
            } else {
                vec2 uv = (virtPix + 0.5) / vec2(mipW, mipH);
                u0 = textureLod(texBase0[nonuniformEXT(m.baseTexIdx)], uv, 0.0);
                u1 = textureLod(texBase1[nonuniformEXT(m.baseTexIdx)], uv, 0.0);
            }
        }
        pred0 = mix(m.latMinLo, m.latMaxLo, u0);
        pred1 = mix(m.latMinHi, m.latMaxHi, u1);
    }

    vec4 res0 = vec4(0.0);
    vec4 res1 = vec4(0.0);

    if (nw > 0u) {
        s_dct0[tid] = vec4(0.0);
        s_dct1[tid] = vec4(0.0);
        for (uint wi = tid; wi < nw; wi += 64u) {
            s_words[wi] = globalPayload[payOff + wi];
        }
        barrier();

        if (tid == 0u) {
            rBitPos = 0u;
            rNumWords = nw;
            uint am = readBits(8u);
            s_activeMask = am;
            float qBase = m.qMip[vt.mip];
            float qSlope = m.qMip[3];
            for (int c = 0; c < 8; ++c) {
                if (((am >> uint(c)) & 1u) == 0u) continue;
                uint nnz = readBits(6u) + 1u;
                uint k = readBits(2u);
                int zi = -1;
                for (uint i = 0u; i < nnz; ++i) {
                    uint run = readEG0();
                    zi += int(run) + 1;
                    uint mag = readRiceCapped(k) + 1u;
                    uint sign = readBits(1u);
                    if (zi < 64) {
                        uint idx = ZIGZAG[zi];
                        uint u = idx & 7u;
                        uint v = idx >> 3u;
                        float fv = (sign != 0u) ? -float(mag) : float(mag);
                        float val = fv * qBase * (1.0 + qSlope * float(u + v));
                        if (c < 4) s_dct0[idx][c] = val;
                        else       s_dct1[idx][c - 4] = val;
                    }
                }
            }
        }
        barrier();

        uint am = s_activeMask;
        // Skip IDCT half entirely if upper 4 channels are all-zero (common in smooth blocks!)
        if ((am & 0x0Fu) != 0u) {
            vec4 isum = vec4(0.0);
            for (uint k = 0u; k < 8u; ++k) isum += s_dct0[ty * 8u + k] * DCT_C[k * 8u + tx];
            s_tmp0[tid] = isum;
        }
        if ((am & 0xF0u) != 0u) {
            vec4 isum = vec4(0.0);
            for (uint k = 0u; k < 8u; ++k) isum += s_dct1[ty * 8u + k] * DCT_C[k * 8u + tx];
            s_tmp1[tid] = isum;
        }
        barrier();

        if ((am & 0x0Fu) != 0u) {
            vec4 ir = vec4(0.0);
            for (uint k = 0u; k < 8u; ++k) ir += DCT_C[k * 8u + ty] * s_tmp0[k * 8u + tx];
            res0 = ir;
        }
        if ((am & 0xF0u) != 0u) {
            vec4 ir = vec4(0.0);
            for (uint k = 0u; k < 8u; ++k) ir += DCT_C[k * 8u + ty] * s_tmp1[k * 8u + tx];
            res1 = ir;
        }
    }

    if (inTile) {
        vec4 lat0 = pred0 + res0;
        vec4 lat1 = pred1 + res1;
        vec4 q0 = clamp((lat0 - m.latMinLo) / (m.latMaxLo - m.latMinLo), 0.0, 1.0);
        vec4 q1 = clamp((lat1 - m.latMinHi) / (m.latMaxHi - m.latMinHi), 0.0, 1.0);

        uint sx = job.slot & 127u;
        uint sy = job.slot >> 7u;
        ivec2 dstPx = ivec2(int(sx * 40u) + physX, int(sy * 40u) + physY);
        imageStore(imgLru0, dstPx, q0);
        imageStore(imgLru1, dstPx, q1);
    }
}
)GLSL";
}

// ---------------------------------------------------------------------------
// Shared PBR + Shadow Map Lighting Function (100% identical across all 3 modes!)
// ---------------------------------------------------------------------------
inline const char* GLSL_PBR_SHADE_COMMON = R"GLSL(
float sampleShadowPCF(sampler2DShadow shadowMap, mat4 lightVP, vec3 worldPos, vec3 geomNrm, vec3 sunDir) {
    vec4 sc = lightVP * vec4(worldPos + geomNrm * 0.06, 1.0);
    vec3 proj = sc.xyz / sc.w;
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0)
        return 1.0;
    float bias = max(0.0015 * (1.0 - dot(geomNrm, sunDir)), 0.0005);
    float z = proj.z - bias;
    float sum = 0.0;
    vec2 texel = vec2(1.0 / 2048.0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            sum += texture(shadowMap, vec3(uv + vec2(dx, dy) * texel * 1.25, z));
        }
    }
    return sum * (1.0 / 9.0);
}

vec3 tonemapACES(vec3 col) {
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    return clamp(pow(max(col, vec3(0.0)), vec3(1.0 / 2.2)), 0.0, 1.0);
}

vec3 shadeScenePBRLinear(vec3 albSrgb, vec2 nxy, float rough, float metal, float ao,
                         VisSample vs, FrameUniforms fu, sampler2DShadow shadowMap) {
    vec3 alb = pow(clamp(albSrgb, 0.0, 1.0), vec3(2.2));
    nxy = clamp(nxy, vec2(-0.98), vec2(0.98));
    float nz = sqrt(max(0.001, 1.0 - dot(nxy, nxy)));
    vec3 T = normalize(vs.worldTan - vs.worldNrm * dot(vs.worldTan, vs.worldNrm));
    vec3 B = cross(vs.worldNrm, T) * vs.tanSign;
    vec3 N = normalize(T * nxy.x + B * nxy.y + vs.worldNrm * nz);
    vec3 V = normalize(fu.camPos.xyz - vs.worldPos);
    if (dot(N, V) < 0.0) N = -N;

    rough = clamp(rough, 0.06, 1.0);
    metal = clamp(metal, 0.0, 1.0);
    ao = clamp(ao, 0.2, 1.0);

    vec3 L = normalize(fu.sunDir.xyz);
    vec3 H = normalize(V + L);
    float NdotV = max(dot(N, V), 0.001);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);

    float shadow = (NdotL > 0.0) ? sampleShadowPCF(shadowMap, fu.lightVP, vs.worldPos, vs.worldNrm, L) : 0.0;

    float a = rough * rough;
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d + 1e-6);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    vec3 F0 = mix(vec3(0.04), alb, metal);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - HdotV, 5.0);
    vec3 spec = F * (D * G / (4.0 * NdotV * NdotL + 1e-5));
    vec3 diff = (1.0 - F) * (1.0 - metal) * alb / 3.14159265;

    // Warm sun + sky/ground hemisphere bounce IBL approximation
    vec3 sunLo = (diff + spec) * fu.sunColor.rgb * NdotL * shadow;
    float hemi = N.y * 0.5 + 0.5;
    vec3 envDiff = mix(fu.groundColor.rgb, fu.skyColor.rgb, hemi);
    vec3 R = reflect(-V, N);
    vec3 envSpec = mix(fu.groundColor.rgb * 0.7, fu.skyColor.rgb * 1.15, R.y * 0.5 + 0.5);
    vec3 kS_env = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - NdotV, 5.0);
    vec3 amb = (envDiff * alb * (1.0 - metal) * (1.0 - kS_env) + envSpec * kS_env * (1.0 - rough * 0.75)) * ao;
    return sunLo + amb;
}

vec3 shadeScenePBR(vec3 albSrgb, vec2 nxy, float rough, float metal, float ao,
                   VisSample vs, FrameUniforms fu, sampler2DShadow shadowMap) {
    return tonemapACES(shadeScenePBRLinear(albSrgb, nxy, rough, metal, ao, vs, fu, shadowMap));
}

vec3 evalSkyLinear(ivec2 px, FrameUniforms fu) {
    float v = 1.0 - float(px.y) / float(fu.screenH);
    return mix(fu.skyColor.rgb * 1.5, fu.skyColor.rgb * 0.65 + vec3(0.08, 0.18, 0.35), clamp(v, 0.0, 1.0));
}

vec3 evalSky(ivec2 px, FrameUniforms fu) {
    return tonemapACES(evalSkyLinear(px, fu));
}
)GLSL";

// ---------------------------------------------------------------------------
// 6. Compute Pass 2A: 1920x1080 Deferred Material Shade (JTC-8ch + Persistent LRU Atlas)
// Supports 1x and 4x MSAA (exact centroid-weighted linear HDR resolve on edge pixels!)
// ---------------------------------------------------------------------------
inline std::string build_shader_shade_jtc8_lru(int msaa = 1) {
    std::string hdr = (msaa == 2)
        ? "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 64) in;\n"
        : "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 16, local_size_y = 16) in;\n";
    std::string visDecl = (msaa == 1)
        ? "layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;\n"
        : "layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\n"
          "layout(std430, set = 0, binding = 13) readonly buffer EdgeMeta { uint indX, indY, indZ, edgeCount; };\n"
          "layout(std430, set = 0, binding = 14) readonly buffer EdgePixels { uint edgePixels[]; };\n"
          "layout(std430, set = 0, binding = 15) readonly buffer TriSurfBuf { uint triSurf[]; };\n";
    std::string mainBody = (msaa != 1) ? (std::string(GLSL_MSAA4_SURFACE_MERGE) + R"GLSL(
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= edgeCount) return;
    uint packed = edgePixels[idx];
    ivec2 px = ivec2(int(packed & 0xFFFFu), int(packed >> 16u));

    uint uIds[4];
    vec2 uOff[4];
    float uW[4];
    int nU = gatherMsaa4Surfaces(px, uIds, uOff, uW);

    vec3 hdrSum = vec3(0.0);
    for (int k = 0; k < nU; ++k) {
        uint id = uIds[k];
        vec3 lin = (id == 0u) ? evalSkyLinear(px, fu) : evalJtcTriLinear(id - 1u, vec2(px) + 0.5 + uOff[k]);
        hdrSum += lin * uW[k];
    }
    imageStore(imgOut, px, vec4(tonemapACES(hdrSum), 1.0));
}
)GLSL") : std::string(R"GLSL(
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= fu.screenW || px.y >= fu.screenH) return;

    uint vis = imageLoad(imgVis, px).r;
    if (vis == 0xFFFFFFFFu) return;
    if (vis == 0u) {
        imageStore(imgOut, px, vec4(evalSky(px, fu), 1.0));
        return;
    }
    vec3 lin = evalJtcTriLinear(vis - 1u, vec2(px) + 0.5);
    imageStore(imgOut, px, vec4(tonemapACES(lin), 1.0));
}
)GLSL");

    return hdr
        + GLSL_VIS_COMMON + GLSL_JTC8_META + GLSL_PBR_SHADE_COMMON + "\n" + visDecl + R"GLSL(
layout(std430, set = 0, binding = 1) readonly buffer VertBuf { SceneVertex verts[]; };
layout(std430, set = 0, binding = 2) readonly buffer IdxBuf  { uint indices[]; };
layout(std430, set = 0, binding = 3) readonly buffer TriMatBuf { uint triMat[]; };
layout(std430, set = 0, binding = 4) readonly buffer MetaBuf { MatMeta metas[]; };
layout(std140, set = 0, binding = 5) uniform FrameU { FrameUniforms fu; };

layout(std430, set = 0, binding = 6) readonly buffer PageTable { uint pageTable[]; };
layout(set = 0, binding = 7) uniform sampler2D texLru0;
layout(set = 0, binding = 8) uniform sampler2D texLru1;
layout(set = 0, binding = 9) uniform sampler2DShadow texShadow;
layout(set = 0, binding = 10, rgba8) writeonly uniform image2D imgOut;
layout(set = 0, binding = 11) uniform sampler2D texBase0[];
layout(set = 0, binding = 12) uniform sampler2D texBase1[];

void sampleLruMip(uint matId, uint mw, uint mh, vec2 uvW, vec2 rawUv, vec2 dUVdx, vec2 dUVdy, int wantMip, out vec4 u0, out vec4 u1) {
    if (!(mw <= 64u && mh <= 64u)) {
        for (int L = wantMip; L < 3; ++L) {
            uint tilesX = metas[matId].tilesX[L];
            uint tilesY = metas[matId].tilesY[L];
            uint tx = min(uint(uvW.x * float(tilesX)), tilesX - 1u);
            uint ty = min(uint(uvW.y * float(tilesY)), tilesY - 1u);
            uint vtile = metas[matId].vtileOffset[L] + ty * tilesX + tx;
            uint slot = pageTable[vtile];
            if (slot != 0xFFFFFFFFu) {
                uint sx = slot & 127u;
                uint sy = slot >> 7u;
                vec2 mipSz = vec2(max(1u, mw >> uint(L)), max(1u, mh >> uint(L)));
                vec2 localPx = uvW * mipSz - vec2(float(tx * 32u), float(ty * 32u));
                vec2 atlasUv = (vec2(float(sx * 40u + 4u), float(sy * 40u + 4u)) + localPx) / vec2(5120.0, 2560.0);

                // Clamp gradient length to <= 4.0 texels so hardware 8x aniso stays strictly inside the 4px tile border!
                vec2 dPx = dUVdx * mipSz;
                vec2 dPy = dUVdy * mipSz;
                float maxG = max(length(dPx), length(dPy));
                float gScale = (maxG > 4.0) ? (4.0 / maxG) : 1.0;
                vec2 gradX = (dPx * gScale) / vec2(5120.0, 2560.0);
                vec2 gradY = (dPy * gScale) / vec2(5120.0, 2560.0);

                u0 = textureGrad(texLru0, atlasUv, gradX, gradY);
                u1 = textureGrad(texLru1, atlasUv, gradX, gradY);
                return;
            }
        }
    }
    uint bIdx = metas[matId].baseTexIdx;
    u0 = textureGrad(texBase0[nonuniformEXT(bIdx)], rawUv, dUVdx, dUVdy);
    u1 = textureGrad(texBase1[nonuniformEXT(bIdx)], rawUv, dUVdx, dUVdy);
}

vec3 evalJtcTriLinear(uint triId, vec2 screenPos) {
    uint matId = triMat[triId];
    uint mw = metas[matId].width;
    uint mh = metas[matId].height;

    SceneVertex v0 = verts[indices[triId * 3u + 0u]];
    SceneVertex v1 = verts[indices[triId * 3u + 1u]];
    SceneVertex v2 = verts[indices[triId * 3u + 2u]];
    VisSample vs = reconstructVis(triId, screenPos, fu, v0, v1, v2);

    vec2 texSz = vec2(mw, mh);
    float lx = length(vs.dUVdx * texSz);
    float ly = length(vs.dUVdy * texSz);
    float majorL = max(lx, ly);
    float minorL = max(min(lx, ly), majorL * 0.125);
    float lod = max(0.0, log2(max(minorL, 1.0)));

    vec4 u0, u1;
    if (lod >= 3.0 || (mw <= 64u && mh <= 64u)) {
        uint bIdx = metas[matId].baseTexIdx;
        u0 = textureGrad(texBase0[nonuniformEXT(bIdx)], vs.uv, vs.dUVdx, vs.dUVdy);
        u1 = textureGrad(texBase1[nonuniformEXT(bIdx)], vs.uv, vs.dUVdx, vs.dUVdy);
    } else {
        int mip0 = int(floor(lod));
        float frac = lod - float(mip0);
        vec2 uvW = fract(vs.uv);
        if (frac < 0.10) {
            sampleLruMip(matId, mw, mh, uvW, vs.uv, vs.dUVdx, vs.dUVdy, mip0, u0, u1);
        } else if (frac > 0.90) {
            sampleLruMip(matId, mw, mh, uvW, vs.uv, vs.dUVdx, vs.dUVdy, mip0 + 1, u0, u1);
        } else {
            vec4 a0, a1, b0, b1;
            sampleLruMip(matId, mw, mh, uvW, vs.uv, vs.dUVdx, vs.dUVdy, mip0, a0, a1);
            sampleLruMip(matId, mw, mh, uvW, vs.uv, vs.dUVdx, vs.dUVdy, mip0 + 1, b0, b1);
            u0 = mix(a0, b0, frac);
            u1 = mix(a1, b1, frac);
        }
    }

    vec4 lat0 = mix(metas[matId].latMinLo, metas[matId].latMaxLo, u0);
    vec4 lat1 = mix(metas[matId].latMinHi, metas[matId].latMaxHi, u1);

    vec4 pbrLo = vec4(
        dot(metas[matId].invLo[0], lat0) + dot(metas[matId].invHi[0], lat1),
        dot(metas[matId].invLo[1], lat0) + dot(metas[matId].invHi[1], lat1),
        dot(metas[matId].invLo[2], lat0) + dot(metas[matId].invHi[2], lat1),
        dot(metas[matId].invLo[3], lat0) + dot(metas[matId].invHi[3], lat1)
    ) * metas[matId].invWeightLo + metas[matId].meanLo;

    vec4 pbrHi = vec4(
        dot(metas[matId].invLo[4], lat0) + dot(metas[matId].invHi[4], lat1),
        dot(metas[matId].invLo[5], lat0) + dot(metas[matId].invHi[5], lat1),
        dot(metas[matId].invLo[6], lat0) + dot(metas[matId].invHi[6], lat1),
        dot(metas[matId].invLo[7], lat0) + dot(metas[matId].invHi[7], lat1)
    ) * metas[matId].invWeightHi + metas[matId].meanHi;

    return shadeScenePBRLinear(pbrLo.rgb, vec2(pbrLo.a, pbrHi.r), pbrHi.g, pbrHi.b, 1.0, vs, fu, texShadow);
}
)GLSL" + mainBody;
}

// ---------------------------------------------------------------------------
// 7. Compute Pass 2B: 1920x1080 Deferred Material Shade (HW Uncompressed & HW BCn/BC7)
// Exact same Visibility Buffer + Shadow Map + GGX shader (1x and 4x MSAA!)
// ---------------------------------------------------------------------------
inline std::string build_shader_shade_hw_pbr(int msaa = 1) {
    std::string hdr = (msaa == 2)
        ? "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 64) in;\n"
        : "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 16, local_size_y = 16) in;\n";
    std::string visDecl = (msaa == 1)
        ? "layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;\n"
        : "layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\n"
          "layout(std430, set = 0, binding = 10) readonly buffer EdgeMeta { uint indX, indY, indZ, edgeCount; };\n"
          "layout(std430, set = 0, binding = 11) readonly buffer EdgePixels { uint edgePixels[]; };\n"
          "layout(std430, set = 0, binding = 12) readonly buffer TriSurfBuf { uint triSurf[]; };\n";
    std::string mainBody = (msaa != 1) ? (std::string(GLSL_MSAA4_SURFACE_MERGE) + R"GLSL(
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= edgeCount) return;
    uint packed = edgePixels[idx];
    ivec2 px = ivec2(int(packed & 0xFFFFu), int(packed >> 16u));

    uint uIds[4];
    vec2 uOff[4];
    float uW[4];
    int nU = gatherMsaa4Surfaces(px, uIds, uOff, uW);

    vec3 hdrSum = vec3(0.0);
    for (int k = 0; k < nU; ++k) {
        uint id = uIds[k];
        vec3 lin = (id == 0u) ? evalSkyLinear(px, fu) : evalHwTriLinear(id - 1u, vec2(px) + 0.5 + uOff[k]);
        hdrSum += lin * uW[k];
    }
    imageStore(imgOut, px, vec4(tonemapACES(hdrSum), 1.0));
}
)GLSL") : std::string(R"GLSL(
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= fu.screenW || px.y >= fu.screenH) return;

    uint vis = imageLoad(imgVis, px).r;
    if (vis == 0xFFFFFFFFu) return;
    if (vis == 0u) {
        imageStore(imgOut, px, vec4(evalSky(px, fu), 1.0));
        return;
    }
    vec3 lin = evalHwTriLinear(vis - 1u, vec2(px) + 0.5);
    imageStore(imgOut, px, vec4(tonemapACES(lin), 1.0));
}
)GLSL");

    return hdr
        + GLSL_VIS_COMMON + GLSL_PBR_SHADE_COMMON + "\n" + visDecl + R"GLSL(
layout(std430, set = 0, binding = 1) readonly buffer VertBuf { SceneVertex verts[]; };
layout(std430, set = 0, binding = 2) readonly buffer IdxBuf  { uint indices[]; };
layout(std430, set = 0, binding = 3) readonly buffer TriMatBuf { uint triMat[]; };
layout(std140, set = 0, binding = 4) uniform FrameU { FrameUniforms fu; };
layout(set = 0, binding = 5) uniform sampler2DShadow texShadow;
layout(set = 0, binding = 6, rgba8) writeonly uniform image2D imgOut;

layout(set = 0, binding = 7) uniform sampler2D texAlbedo[];
layout(set = 0, binding = 8) uniform sampler2D texNormal[];
layout(set = 0, binding = 9) uniform sampler2D texOrm[];

vec3 evalHwTriLinear(uint triId, vec2 screenPos) {
    uint matId = triMat[triId];
    SceneVertex v0 = verts[indices[triId * 3u + 0u]];
    SceneVertex v1 = verts[indices[triId * 3u + 1u]];
    SceneVertex v2 = verts[indices[triId * 3u + 2u]];
    VisSample vs = reconstructVis(triId, screenPos, fu, v0, v1, v2);

    vec3 albSrgb = textureGrad(texAlbedo[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy).rgb;
    vec2 nrm01   = textureGrad(texNormal[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy).rg;
    vec3 orm     = textureGrad(texOrm[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy).rgb;
    vec2 nxy = nrm01 * 2.0 - 1.0;
    return shadeScenePBRLinear(albSrgb, nxy, orm.g, orm.b, 1.0, vs, fu, texShadow);
}
)GLSL" + mainBody;
}

// ---------------------------------------------------------------------------
// 7b. JTC-Direct-BC7 Zero-Cache 2-Tap Linear KLT Shader (1x and 4x MSAA!)
//     ONLY 2 bindless BC7 textureGrad calls + 14 dot4 FMAs, ZERO LRU cache!
// ---------------------------------------------------------------------------
inline std::string build_shader_shade_direct_bc7(int msaa = 1) {
    std::string hdr = (msaa == 2)
        ? "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 64) in;\n"
        : "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 16, local_size_y = 16) in;\n";
    std::string visDecl = (msaa == 1)
        ? "layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;\n"
        : "layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\n"
          "layout(std430, set = 0, binding = 10) readonly buffer EdgeMeta { uint indX, indY, indZ, edgeCount; };\n"
          "layout(std430, set = 0, binding = 11) readonly buffer EdgePixels { uint edgePixels[]; };\n"
          "layout(std430, set = 0, binding = 12) readonly buffer TriSurfBuf { uint triSurf[]; };\n";
    std::string mainBody = (msaa != 1) ? (std::string(GLSL_MSAA4_SURFACE_MERGE) + R"GLSL(
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= edgeCount) return;
    uint packed = edgePixels[idx];
    ivec2 px = ivec2(int(packed & 0xFFFFu), int(packed >> 16u));

    uint uIds[4];
    vec2 uOff[4];
    float uW[4];
    int nU = gatherMsaa4Surfaces(px, uIds, uOff, uW);

    vec3 hdrSum = vec3(0.0);
    for (int k = 0; k < nU; ++k) {
        uint id = uIds[k];
        vec3 lin = (id == 0u) ? evalSkyLinear(px, fu) : evalDirectBC7TriLinear(id - 1u, vec2(px) + 0.5 + uOff[k]);
        hdrSum += lin * uW[k];
    }
    imageStore(imgOut, px, vec4(tonemapACES(hdrSum), 1.0));
}
)GLSL") : std::string(R"GLSL(
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= fu.screenW || px.y >= fu.screenH) return;

    uint vis = imageLoad(imgVis, px).r;
    if (vis == 0xFFFFFFFFu) return;
    if (vis == 0u) {
        imageStore(imgOut, px, vec4(evalSky(px, fu), 1.0));
        return;
    }
    vec3 lin = evalDirectBC7TriLinear(vis - 1u, vec2(px) + 0.5);
    imageStore(imgOut, px, vec4(tonemapACES(lin), 1.0));
}
)GLSL");

    return hdr
        + GLSL_VIS_COMMON + GLSL_PBR_SHADE_COMMON + "\n" + visDecl + R"GLSL(
struct DirectBC7Mat {
    vec4 M0[8];
    vec4 M1[8];
    vec4 biasLo;
    vec4 biasHi;
    uvec4 meta; // meta.x != 0 => Plane 1 is constant (skip texPlane1 fetch!)
};

layout(std430, set = 0, binding = 1) readonly buffer VertBuf { SceneVertex verts[]; };
layout(std430, set = 0, binding = 2) readonly buffer IdxBuf  { uint indices[]; };
layout(std430, set = 0, binding = 3) readonly buffer TriMatBuf { uint triMat[]; };
layout(std140, set = 0, binding = 4) uniform FrameU { FrameUniforms fu; };
layout(set = 0, binding = 5) uniform sampler2DShadow texShadow;
layout(set = 0, binding = 6, rgba8) writeonly uniform image2D imgOut;
layout(std430, set = 0, binding = 7) readonly buffer DirectMatBuf { DirectBC7Mat directMats[]; };
layout(set = 0, binding = 8) uniform sampler2D texPlane0[];
layout(set = 0, binding = 9) uniform sampler2D texPlane1[];

vec3 evalDirectBC7TriLinear(uint triId, vec2 screenPos) {
    uint matId = triMat[triId];
    SceneVertex v0 = verts[indices[triId * 3u + 0u]];
    SceneVertex v1 = verts[indices[triId * 3u + 1u]];
    SceneVertex v2 = verts[indices[triId * 3u + 2u]];
    VisSample vs = reconstructVis(triId, screenPos, fu, v0, v1, v2);

    DirectBC7Mat dm = directMats[matId];
    vec4 s0 = textureGrad(texPlane0[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy);
    vec4 s1 = (dm.meta.x != 0u) ? vec4(0.0) : textureGrad(texPlane1[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy);

    #define DROW(R) (dot(dm.M0[R], s0) + dot(dm.M1[R], s1))
    vec3 albSrgb = vec3(DROW(0), DROW(1), DROW(2)) + dm.biasLo.rgb;
    vec2 nxy     = (vec2(DROW(3), DROW(4)) + vec2(dm.biasLo.a, dm.biasHi.r)) * 2.0 - 1.0;
    float rough  = DROW(5) + dm.biasHi.g;
    float metal  = DROW(6) + dm.biasHi.b;
    return shadeScenePBRLinear(albSrgb, nxy, rough, metal, 1.0, vs, fu, texShadow);
}
)GLSL" + mainBody;
}

// ---------------------------------------------------------------------------
// 7c. NNTC (richgel999/nntc) Specialized Register-Only vec4 Shader (1x and 4x MSAA!)
//     c0=2 (BC5 @ 1x) + c1=4 (RGBA8 @ 1/4x, mipLodBias +2.0), zero local spill!
// ---------------------------------------------------------------------------
inline std::string build_shader_shade_nntc(int msaa = 1) {
    std::string hdr = (msaa == 2)
        ? "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 64) in;\n"
        : "#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 16, local_size_y = 16) in;\n";
    std::string visDecl = (msaa == 1)
        ? "layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;\n"
        : "layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\n"
          "layout(std430, set = 0, binding = 10) readonly buffer EdgeMeta { uint indX, indY, indZ, edgeCount; };\n"
          "layout(std430, set = 0, binding = 11) readonly buffer EdgePixels { uint edgePixels[]; };\n"
          "layout(std430, set = 0, binding = 12) readonly buffer TriSurfBuf { uint triSurf[]; };\n";
    std::string mainBody = (msaa != 1) ? (std::string(GLSL_MSAA4_SURFACE_MERGE) + R"GLSL(
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= edgeCount) return;
    uint packed = edgePixels[idx];
    ivec2 px = ivec2(int(packed & 0xFFFFu), int(packed >> 16u));

    uint uIds[4];
    vec2 uOff[4];
    float uW[4];
    int nU = gatherMsaa4Surfaces(px, uIds, uOff, uW);

    vec3 hdrSum = vec3(0.0);
    for (int k = 0; k < nU; ++k) {
        uint id = uIds[k];
        vec3 lin = (id == 0u) ? evalSkyLinear(px, fu) : evalNntcTriLinear(id - 1u, vec2(px) + 0.5 + uOff[k]);
        hdrSum += lin * uW[k];
    }
    imageStore(imgOut, px, vec4(tonemapACES(hdrSum), 1.0));
}
)GLSL") : std::string(R"GLSL(
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= fu.screenW || px.y >= fu.screenH) return;

    uint vis = imageLoad(imgVis, px).r;
    if (vis == 0xFFFFFFFFu) return;
    if (vis == 0u) {
        imageStore(imgOut, px, vec4(evalSky(px, fu), 1.0));
        return;
    }
    vec3 lin = evalNntcTriLinear(vis - 1u, vec2(px) + 0.5);
    imageStore(imgOut, px, vec4(tonemapACES(lin), 1.0));
}
)GLSL");

    return hdr
        + GLSL_VIS_COMMON + GLSL_PBR_SHADE_COMMON + "\n" + visDecl + R"GLSL(
struct NntcMat {
    vec4 lo0, hi0;
    vec4 lo1, hi1;
    vec4 W[36];     // 9 outputs x 4 vec4s (14 features per row)
    vec4 bias_[3];  // 9 biases
};

layout(std430, set = 0, binding = 1) readonly buffer VertBuf { SceneVertex verts[]; };
layout(std430, set = 0, binding = 2) readonly buffer IdxBuf  { uint indices[]; };
layout(std430, set = 0, binding = 3) readonly buffer TriMatBuf { uint triMat[]; };
layout(std140, set = 0, binding = 4) uniform FrameU { FrameUniforms fu; };
layout(set = 0, binding = 5) uniform sampler2DShadow texShadow;
layout(set = 0, binding = 6, rgba8) writeonly uniform image2D imgOut;
layout(std430, set = 0, binding = 7) readonly buffer NntcMatBuf { NntcMat nntcMats[]; };
layout(set = 0, binding = 8) uniform sampler2D texLat0[];
layout(set = 0, binding = 9) uniform sampler2D texLat1[];

vec3 evalNntcTriLinear(uint triId, vec2 screenPos) {
    uint matId = triMat[triId];
    SceneVertex v0 = verts[indices[triId * 3u + 0u]];
    SceneVertex v1 = verts[indices[triId * 3u + 1u]];
    SceneVertex v2 = verts[indices[triId * 3u + 2u]];
    VisSample vs = reconstructVis(triId, screenPos, fu, v0, v1, v2);

    vec2 s0 = textureGrad(texLat0[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy).rg;
    // texLat1 is bound with sampAniso16Bias2 (mipLodBias = +2.0 = log2(block)), which Vulkan applies to textureGrad!
    vec4 s1 = textureGrad(texLat1[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy);

    NntcMat nm = nntcMats[matId];
    vec2 z0 = nm.lo0.xy + s0 * (nm.hi0.xy - nm.lo0.xy);
    vec4 z1 = nm.lo1 + s1 * (nm.hi1 - nm.lo1);

    vec4 p0 = z1;
    vec4 p1 = vec4(z0.x, z0.y, z0.x * z1.x, z0.x * z1.y);
    vec4 p2 = vec4(z0.x * z1.z, z0.x * z1.w, z0.y * z1.x, z0.y * z1.y);
    vec2 p3 = vec2(z0.y * z1.z, z0.y * z1.w);

    #define NROW(R) (nm.bias_[(R)>>2][(R)&3] + dot(nm.W[(R)*4+0], p0) + dot(nm.W[(R)*4+1], p1) + dot(nm.W[(R)*4+2], p2) + dot(nm.W[(R)*4+3].xy, p3))
    vec3 albSrgb = clamp(vec3(NROW(0), NROW(1), NROW(2)), 0.0, 1.0);
    vec3 nrm01   = clamp(vec3(NROW(3), NROW(4), NROW(5)), 0.0, 1.0) * 2.0 - 1.0;
    float nlen = length(nrm01); if (nlen > 0.2) nrm01 /= nlen;
    float rough  = clamp(NROW(7), 0.0, 1.0);
    float metal  = clamp(NROW(8), 0.0, 1.0);
    return shadeScenePBRLinear(albSrgb, nrm01.xy, rough, metal, 1.0, vs, fu, texShadow);
}
)GLSL" + mainBody;
}

inline const char* SHADER_MARK_VISIBLE_MATS_1X = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;
layout(std430, set = 0, binding = 1) readonly buffer TriMatBuf { uint triMat[]; };
layout(std430, set = 0, binding = 2) buffer VisMats { uint matUsed[]; };
layout(push_constant) uniform PC { uint w, h; } pc;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    uint vis = imageLoad(imgVis, px).r;
    if (vis != 0u && vis != 0xFFFFFFFFu) {
        matUsed[triMat[vis - 1u]] = 1u;
    }
}
)GLSL";

inline const char* SHADER_MARK_VISIBLE_MATS_MS4 = R"GLSL(
#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;
layout(std430, set = 0, binding = 1) readonly buffer TriMatBuf { uint triMat[]; };
layout(std430, set = 0, binding = 2) buffer VisMats { uint matUsed[]; };
layout(push_constant) uniform PC { uint w, h; } pc;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    for (int s = 0; s < 4; ++s) {
        uint vis = texelFetch(texVisMS, px, s).r;
        if (vis != 0u) matUsed[triMat[vis - 1u]] = 1u;
    }
}
)GLSL";

// ---------------------------------------------------------------------------
// 8. Chunked Full-4K Ground-Truth 4x MSAA Accumulator & ACES Tonemap
// Renders exact Full-4K Uncompressed 4x MSAA Ground Truth on a 4 GB GPU in <= 1.2 GB VRAM batches!
// ---------------------------------------------------------------------------
inline std::string build_shader_shade_hw_chunk_msaa4() {
    return std::string("#version 460\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(local_size_x = 16, local_size_y = 16) in;\n")
        + GLSL_VIS_COMMON + GLSL_PBR_SHADE_COMMON + R"GLSL(

layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;
layout(std430, set = 0, binding = 1) readonly buffer VertBuf { SceneVertex verts[]; };
layout(std430, set = 0, binding = 2) readonly buffer IdxBuf  { uint indices[]; };
layout(std430, set = 0, binding = 3) readonly buffer TriMatBuf { uint triMat[]; };
layout(std140, set = 0, binding = 4) uniform FrameU { FrameUniforms fu; };
layout(set = 0, binding = 5) uniform sampler2DShadow texShadow;
layout(set = 0, binding = 6, rgba32f) uniform image2D imgHdrAccum;

layout(set = 0, binding = 7) uniform sampler2D texAlbedo[];
layout(set = 0, binding = 8) uniform sampler2D texNormal[];
layout(set = 0, binding = 9) uniform sampler2D texOrm[];

layout(push_constant) uniform PC {
    uint matStart;
    uint matEnd;
    uint addSky;
    uint finalizeOut;
} pc;

const vec2 MSAA4_OFF[4] = vec2[4](
    vec2(-0.125, -0.375),
    vec2( 0.375, -0.125),
    vec2(-0.375,  0.125),
    vec2( 0.125,  0.375)
);

vec3 evalHwTriLinear(uint triId, vec2 screenPos) {
    uint matId = triMat[triId];
    SceneVertex v0 = verts[indices[triId * 3u + 0u]];
    SceneVertex v1 = verts[indices[triId * 3u + 1u]];
    SceneVertex v2 = verts[indices[triId * 3u + 2u]];
    VisSample vs = reconstructVis(triId, screenPos, fu, v0, v1, v2);

    vec3 albSrgb = textureGrad(texAlbedo[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy).rgb;
    vec2 nrm01   = textureGrad(texNormal[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy).rg;
    vec3 orm     = textureGrad(texOrm[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy).rgb;
    vec2 nxy = nrm01 * 2.0 - 1.0;
    return shadeScenePBRLinear(albSrgb, nxy, orm.g, orm.b, 1.0, vs, fu, texShadow);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= fu.screenW || px.y >= fu.screenH) return;

    uint v[4];
    v[0] = texelFetch(texVisMS, px, 0).r;
    v[1] = texelFetch(texVisMS, px, 1).r;
    v[2] = texelFetch(texVisMS, px, 2).r;
    v[3] = texelFetch(texVisMS, px, 3).r;

    vec3 delta = vec3(0.0);
    if (v[0] == v[1] && v[0] == v[2] && v[0] == v[3]) {
        if (v[0] == 0u) {
            if (pc.addSky != 0u) delta = evalSkyLinear(px, fu);
        } else {
            uint mid = triMat[v[0] - 1u];
            if (mid >= pc.matStart && mid < pc.matEnd) {
                delta = evalHwTriLinear(v[0] - 1u, vec2(px) + 0.5);
            }
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            uint id = v[i];
            bool seen = false;
            for (int j = 0; j < i; ++j) if (v[j] == id) { seen = true; break; }
            if (seen) continue;
            vec2 offSum = vec2(0.0);
            float cnt = 0.0;
            for (int j = i; j < 4; ++j) {
                if (v[j] == id) { offSum += MSAA4_OFF[j]; cnt += 1.0; }
            }
            if (id == 0u) {
                if (pc.addSky != 0u) delta += evalSkyLinear(px, fu) * (cnt * 0.25);
            } else {
                uint mid = triMat[id - 1u];
                if (mid >= pc.matStart && mid < pc.matEnd) {
                    delta += evalHwTriLinear(id - 1u, vec2(px) + 0.5 + offSum / cnt) * (cnt * 0.25);
                }
            }
        }
    }

    vec4 prev = (pc.addSky != 0u) ? vec4(0.0) : imageLoad(imgHdrAccum, px);
    imageStore(imgHdrAccum, px, vec4(prev.rgb + delta, 1.0));
}
)GLSL";
}

inline std::string build_shader_tonemap_hdr() {
    return std::string("#version 460\nlayout(local_size_x = 16, local_size_y = 16) in;\n")
        + R"GLSL(
layout(set = 0, binding = 0, rgba32f) readonly uniform image2D imgHdr;
layout(set = 0, binding = 1, rgba8) writeonly uniform image2D imgOut;
layout(push_constant) uniform PC { uint w; uint h; } pc;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;
    vec3 col = imageLoad(imgHdr, px).rgb;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    col = clamp(pow(max(col, vec3(0.0)), vec3(1.0 / 2.2)), 0.0, 1.0);
    imageStore(imgOut, px, vec4(col, 1.0));
}
)GLSL";
}

} // namespace jtc
