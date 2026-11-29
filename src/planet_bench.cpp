// =============================================================================
// planet_bench.cpp — Unified Vulkan Demo & Benchmark for Planetary Procedural
//                    Texturing (Cascaded Quadtree + JTC-Direct-BC7) and
//                    3D Destructible Solids (Cut Rocks, Wood Planks, Trees)
//
// Zero external assets required. Renders at 1920x1080 with 16x Anisotropy,
// GPU timestamp queries, and exports quantitative benchmarks + visual sheets.
// =============================================================================

#include "bcn_ref.hpp"
#include "gpu_jtc_direct_enc.hpp"
#include "planet_quadtree.hpp"
#include "planet_shaders.hpp"
#include "proc_materials.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <shaderc/shaderc.hpp>
#include <vulkan/vulkan.h>

namespace {

constexpr uint32_t RENDER_W = 1920;
constexpr uint32_t RENDER_H = 1080;
constexpr int PALETTE_DIM   = 512;
constexpr int NUM_TIMED_FRAMES = 16;

// Minimal 4x4 column-major float matrix & 3D vector math
struct V3 {
    float x = 0, y = 0, z = 0;
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(float s) const { return {x * s, y * s, z * s}; }
};
inline float dotv(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 crossv(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float lenv(V3 a) { return std::sqrt(dotv(a, a)); }
inline V3 normv(V3 a) { float l = lenv(a); return (l > 1e-8f) ? a * (1.0f / l) : V3{0, 1, 0}; }

struct M4 {
    float m[16]{}; // column-major
    static M4 identity() {
        M4 r{}; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f; return r;
    }
    static M4 translate(V3 t) {
        M4 r = identity(); r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z; return r;
    }
    static M4 scale(V3 s) {
        M4 r{}; r.m[0] = s.x; r.m[5] = s.y; r.m[10] = s.z; r.m[15] = 1.0f; return r;
    }
    static M4 rotY(float a) {
        M4 r = identity(); float c = std::cos(a), s = std::sin(a);
        r.m[0] = c; r.m[2] = -s; r.m[8] = s; r.m[10] = c; return r;
    }
    static M4 rotX(float a) {
        M4 r = identity(); float c = std::cos(a), s = std::sin(a);
        r.m[5] = c; r.m[6] = s; r.m[9] = -s; r.m[10] = c; return r;
    }
    static M4 rotZ(float a) {
        M4 r = identity(); float c = std::cos(a), s = std::sin(a);
        r.m[0] = c; r.m[1] = s; r.m[4] = -s; r.m[5] = c; return r;
    }
    static M4 mul(const M4& a, const M4& b) {
        M4 r{};
        for (int col = 0; col < 4; ++col)
            for (int row = 0; row < 4; ++row)
                for (int k = 0; k < 4; ++k)
                    r.m[col * 4 + row] += a.m[k * 4 + row] * b.m[col * 4 + k];
        return r;
    }
    static M4 lookAt(V3 eye, V3 center, V3 up) {
        V3 f = normv(center - eye);
        V3 s = normv(crossv(f, up));
        V3 u = crossv(s, f);
        M4 r = identity();
        r.m[0] = s.x; r.m[4] = s.y; r.m[8]  = s.z; r.m[12] = -dotv(s, eye);
        r.m[1] = u.x; r.m[5] = u.y; r.m[9]  = u.z; r.m[13] = -dotv(u, eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] = dotv(f, eye);
        return r;
    }
    static M4 perspectiveVk(float fovYRad, float aspect, float zNear, float zFar) {
        float f = 1.0f / std::tan(fovYRad * 0.5f);
        M4 r{};
        r.m[0]  = f / aspect;
        r.m[5]  = -f; // Vulkan clip-space Y flip
        r.m[10] = zFar / (zNear - zFar);
        r.m[11] = -1.0f;
        r.m[14] = (zFar * zNear) / (zNear - zFar);
        return r;
    }
    static M4 invert(const M4& in) {
        double inv[16], m[16];
        for (int i = 0; i < 16; ++i) m[i] = double(in.m[i]);
        inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
        inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
        inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
        inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
        inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
        inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
        inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
        inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
        inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
        inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
        inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
        inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];
        inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
        inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
        inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
        inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];
        double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
        M4 out{};
        if (std::abs(det) < 1e-18) return identity();
        double id = 1.0 / det;
        for (int i = 0; i < 16; ++i) out.m[i] = float(inv[i] * id);
        return out;
    }
};

struct alignas(16) SceneUBO {
    float viewProj[16];
    float invViewProj[16];
    float camPos[4];
    float sunDir[4];
    float sunCol[4];
    int32_t modes[4]; // x=texMode, y=hexEnable, z=liveProc, w=unused
};

struct TerrainVert { float u, v, skirt; };
struct SolidVert {
    float px, py, pz;
    float nx, ny, nz;
    float lx, ly, lz;
    float u, v;
    float crustMask;
};

struct MeshData {
    std::vector<SolidVert> verts;
    std::vector<uint32_t>  idx;
};

struct PropInstance {
    int meshIdx = 0;
    M4 model = M4::identity();
    uint32_t solidType = 0;
    uint32_t matA = 0;
    uint32_t matB = 1;
    float param0 = 0.0f;
};

// -----------------------------------------------------------------------------
// Procedural Mesh Generators (Zero external assets!)
// -----------------------------------------------------------------------------
void build_terrain_grid(int N, std::vector<TerrainVert>& verts, std::vector<uint32_t>& idx) {
    verts.clear(); idx.clear();
    // Main (N+1)x(N+1) surface vertices
    for (int y = 0; y <= N; ++y)
        for (int x = 0; x <= N; ++x)
            verts.push_back({float(x) / float(N), float(y) / float(N), 0.0f});
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            uint32_t i00 = uint32_t(y * (N + 1) + x);
            uint32_t i10 = i00 + 1;
            uint32_t i01 = i00 + uint32_t(N + 1);
            uint32_t i11 = i01 + 1;
            idx.push_back(i00); idx.push_back(i01); idx.push_back(i10);
            idx.push_back(i10); idx.push_back(i01); idx.push_back(i11);
        }
    }
    // 1-quad downward anti-crack skirts on all 4 edges (eliminates quadtree T-junction cracks!)
    auto add_skirt = [&](int x0, int y0, int dx, int dy) {
        uint32_t base = uint32_t(verts.size());
        for (int k = 0; k <= N; ++k) {
            int gx = x0 + dx * k, gy = y0 + dy * k;
            verts.push_back({float(gx) / float(N), float(gy) / float(N), 1.0f});
        }
        for (int k = 0; k < N; ++k) {
            uint32_t t0 = uint32_t((y0 + dy * k) * (N + 1) + (x0 + dx * k));
            uint32_t t1 = uint32_t((y0 + dy * (k + 1)) * (N + 1) + (x0 + dx * (k + 1)));
            uint32_t b0 = base + uint32_t(k);
            uint32_t b1 = base + uint32_t(k + 1);
            idx.push_back(t0); idx.push_back(b0); idx.push_back(t1);
            idx.push_back(t1); idx.push_back(b0); idx.push_back(b1);
        }
    };
    add_skirt(0, 0, 1, 0);
    add_skirt(N, 0, 0, 1);
    add_skirt(N, N, -1, 0);
    add_skirt(0, N, 0, -1);
}

// Smooth organic rock radius deformation in 3D
float rock_disp(V3 dir, float seed) {
    float d = 1.0f;
    d += 0.16f * std::sin(dir.x * 3.1f + seed) * std::cos(dir.y * 2.7f - seed * 0.5f);
    d += 0.11f * std::sin(dir.z * 4.3f - dir.x * 2.2f + seed * 1.3f);
    d += 0.06f * std::cos(dir.y * 6.5f + dir.z * 5.1f + seed * 2.1f);
    d += 0.035f * std::sin((dir.x + dir.y - dir.z) * 9.0f + seed);
    return d;
}

// Build a fractured/cut 3D boulder: keeps the half where dot(p, cutN) <= cutD,
// projecting clipped vertices cleanly onto the slightly rough fracture plane with crustMask = 0.0!
MeshData make_cut_boulder(V3 radii, V3 cutN, float cutD, float seed, bool invertSide = false) {
    cutN = normv(cutN);
    if (invertSide) { cutN = cutN * -1.0f; cutD = -cutD; }

    MeshData md;
    const int stacks = 36, slices = 48;
    std::vector<V3> pos((stacks + 1) * (slices + 1));
    std::vector<float> crust((stacks + 1) * (slices + 1), 1.0f);

    for (int j = 0; j <= stacks; ++j) {
        float v = float(j) / float(stacks);
        float phi = v * 3.14159265f;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int i = 0; i <= slices; ++i) {
            float u = float(i) / float(slices);
            float th = u * 6.2831853f;
            V3 dir = {sp * std::cos(th), cp, sp * std::sin(th)};
            float r = rock_disp(dir, seed);
            V3 p = {dir.x * radii.x * r, dir.y * radii.y * r, dir.z * radii.z * r};

            float s = dotv(p, cutN) - cutD;
            float cm = 1.0f;
            if (s > 0.0f) {
                // Project onto the fracture plane with subtle realistic rock cleavage roughness!
                V3 q = p - cutN * s;
                float cleavage = 0.025f * std::sin(q.x * 7.5f + q.y * 5.2f + seed)
                               + 0.015f * std::cos(q.z * 11.0f - q.y * 8.0f);
                p = q + cutN * cleavage;
                // Smooth crust transition near fracture rim
                cm = std::clamp(1.0f - s * 14.0f, 0.0f, 1.0f);
                if (s > 0.06f) cm = 0.0f;
            } else {
                cm = std::clamp(-s * 10.0f + 0.35f, 0.25f, 1.0f);
            }
            pos[j * (slices + 1) + i] = p;
            crust[j * (slices + 1) + i] = cm;
        }
    }

    // Compute smooth area-weighted normals (crisp crease along fracture face!)
    std::vector<V3> nrm(pos.size(), {0, 0, 0});
    auto add_tri = [&](uint32_t a, uint32_t b, uint32_t c) {
        V3 e1 = pos[b] - pos[a];
        V3 e2 = pos[c] - pos[a];
        V3 fn = crossv(e1, e2);
        if (lenv(fn) < 1e-10f) return;
        md.idx.push_back(a); md.idx.push_back(b); md.idx.push_back(c);
        nrm[a] = nrm[a] + fn; nrm[b] = nrm[b] + fn; nrm[c] = nrm[c] + fn;
    };
    for (int j = 0; j < stacks; ++j) {
        for (int i = 0; i < slices; ++i) {
            uint32_t a = uint32_t(j * (slices + 1) + i);
            uint32_t b = a + 1;
            uint32_t c = a + uint32_t(slices + 1);
            uint32_t d = c + 1;
            add_tri(a, c, b);
            add_tri(b, c, d);
        }
    }

    md.verts.resize(pos.size());
    for (size_t k = 0; k < pos.size(); ++k) {
        V3 n = normv(nrm[k]);
        if (crust[k] < 0.05f) n = normv(n * 0.35f + cutN * 0.65f);
        md.verts[k] = {pos[k].x, pos[k].y, pos[k].z, n.x, n.y, n.z,
                       pos[k].x, pos[k].y, pos[k].z, 0.0f, 0.0f, crust[k]};
    }
    return md;
}

// Build a sawn wood plank whose 3D localPos is carved obliquely out of a cylindrical tree log!
// This makes the top face reveal dramatic cathedral growth-ring arches, sides show straight grain,
// and ends show crisp concentric rings!
MeshData make_sawn_plank(float width, float thick, float length, V3 logOffset, float sliceTiltRad) {
    MeshData md;
    const float hx = width * 0.5f, hy = thick * 0.5f, hz = length * 0.5f;
    float ct = std::cos(sliceTiltRad), st = std::sin(sliceTiltRad);
    auto toLogPos = [&](V3 p) -> V3 {
        // Tilt slightly along log length so rings intersect the top board face cleanly (cathedral arches!)
        V3 q = {p.x, p.y * ct - p.z * st, p.y * st + p.z * ct};
        return q + logOffset;
    };
    auto add_face = [&](V3 p0, V3 p1, V3 p2, V3 p3, V3 n, int subU, int subV) {
        uint32_t base = uint32_t(md.verts.size());
        for (int j = 0; j <= subV; ++j) {
            float fv = float(j) / float(subV);
            V3 a = p0 * (1 - fv) + p3 * fv;
            V3 b = p1 * (1 - fv) + p2 * fv;
            for (int i = 0; i <= subU; ++i) {
                float fu = float(i) / float(subU);
                V3 p = a * (1 - fu) + b * fu;
                V3 lp = toLogPos(p);
                md.verts.push_back({p.x, p.y, p.z, n.x, n.y, n.z, lp.x, lp.y, lp.z, fu, fv, 0.0f});
            }
        }
        for (int j = 0; j < subV; ++j) {
            for (int i = 0; i < subU; ++i) {
                uint32_t k0 = base + uint32_t(j * (subU + 1) + i);
                uint32_t k1 = k0 + 1;
                uint32_t k2 = k0 + uint32_t(subU + 1);
                uint32_t k3 = k2 + 1;
                md.idx.push_back(k0); md.idx.push_back(k1); md.idx.push_back(k2);
                md.idx.push_back(k1); md.idx.push_back(k3); md.idx.push_back(k2);
            }
        }
    };
    add_face({-hx,  hy, -hz}, { hx,  hy, -hz}, { hx,  hy,  hz}, {-hx,  hy,  hz}, { 0,  1,  0}, 4, 8); // top
    add_face({-hx, -hy,  hz}, { hx, -hy,  hz}, { hx, -hy, -hz}, {-hx, -hy, -hz}, { 0, -1,  0}, 4, 8); // bottom
    add_face({ hx, -hy, -hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, { hx,  hy, -hz}, { 1,  0,  0}, 4, 2); // +X
    add_face({-hx, -hy,  hz}, {-hx, -hy, -hz}, {-hx,  hy, -hz}, {-hx,  hy,  hz}, {-1,  0,  0}, 4, 2); // -X
    add_face({-hx, -hy,  hz}, {-hx,  hy,  hz}, { hx,  hy,  hz}, { hx, -hy,  hz}, { 0,  0,  1}, 2, 2); // +Z endgrain
    add_face({ hx, -hy, -hz}, { hx,  hy, -hz}, {-hx,  hy, -hz}, {-hx, -hy, -hz}, { 0,  0, -1}, 2, 2); // -Z endgrain
    return md;
}

// Build a sawn & split cylindrical timber log:
//   - Outer cylindrical shell has crustMask = 1.0 (furrowed tree bark!)
//   - Flat sawn end caps & longitudinal wedge-split plane have crustMask = 0.0 (growth rings + wood fiber!)
MeshData make_split_log(float radius, float length, bool halfSplit) {
    MeshData md;
    const int segs = 40;
    const float hz = length * 0.5f;
    const float angStart = halfSplit ? 0.0f : 0.0f;
    const float angEnd   = halfSplit ? 3.14159265f : 6.2831853f;

    // Bark outer curved shell (crustMask = 1.0)
    uint32_t base = uint32_t(md.verts.size());
    for (int j = 0; j <= 1; ++j) {
        float z = (j == 0) ? -hz : hz;
        for (int i = 0; i <= segs; ++i) {
            float t = float(i) / float(segs);
            float a = angStart + t * (angEnd - angStart);
            float x = std::cos(a) * radius;
            float y = std::sin(a) * radius;
            V3 n = {std::cos(a), std::sin(a), 0.0f};
            md.verts.push_back({x, y, z, n.x, n.y, n.z, x, y, z, t, float(j), 1.0f});
        }
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t a = base + uint32_t(i);
        uint32_t b = a + 1;
        uint32_t c = a + uint32_t(segs + 1);
        uint32_t d = c + 1;
        md.idx.push_back(a); md.idx.push_back(c); md.idx.push_back(b);
        md.idx.push_back(b); md.idx.push_back(c); md.idx.push_back(d);
    }

    // End-grain caps (crustMask = 0.0 -> reveals full concentric annual growth rings!)
    for (int end = 0; end < 2; ++end) {
        float z = (end == 0) ? -hz : hz;
        float nz = (end == 0) ? -1.0f : 1.0f;
        uint32_t cIdx = uint32_t(md.verts.size());
        md.verts.push_back({0, 0, z, 0, 0, nz, 0, 0, z, 0.5f, 0.5f, 0.0f});
        for (int i = 0; i <= segs; ++i) {
            float t = float(i) / float(segs);
            float a = angStart + t * (angEnd - angStart);
            float x = std::cos(a) * radius;
            float y = std::sin(a) * radius;
            md.verts.push_back({x, y, z, 0, 0, nz, x, y, z, 0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a), 0.0f});
        }
        for (int i = 0; i < segs; ++i) {
            if (end == 1) {
                md.idx.push_back(cIdx); md.idx.push_back(cIdx + 1 + uint32_t(i)); md.idx.push_back(cIdx + 2 + uint32_t(i));
            } else {
                md.idx.push_back(cIdx); md.idx.push_back(cIdx + 2 + uint32_t(i)); md.idx.push_back(cIdx + 1 + uint32_t(i));
            }
        }
    }

    // Longitudinal split plane y = 0 (crustMask = 0.0 -> reveals heartwood-to-sapwood longitudinal grain!)
    if (halfSplit) {
        uint32_t b = uint32_t(md.verts.size());
        md.verts.push_back({-radius, 0, -hz, 0, -1, 0, -radius, 0, -hz, 0, 0, 0.0f});
        md.verts.push_back({ radius, 0, -hz, 0, -1, 0,  radius, 0, -hz, 1, 0, 0.0f});
        md.verts.push_back({ radius, 0,  hz, 0, -1, 0,  radius, 0,  hz, 1, 1, 0.0f});
        md.verts.push_back({-radius, 0,  hz, 0, -1, 0, -radius, 0,  hz, 0, 1, 0.0f});
        md.idx.push_back(b); md.idx.push_back(b + 1); md.idx.push_back(b + 2);
        md.idx.push_back(b); md.idx.push_back(b + 2); md.idx.push_back(b + 3);
    }
    return md;
}

// Build a procedural tree: tapered bark trunk + forked branches (meshBark) and lush crossed leaf spray cards (meshLeaves)
void make_tree_meshes(MeshData& meshBark, MeshData& meshLeaves, uint32_t seed) {
    auto rnd = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return float((seed >> 8) & 0xFFFFu) / 65535.0f;
    };
    auto add_tube = [&](V3 p0, V3 p1, float r0, float r1, int segs, int rings, float uvScaleV) {
        V3 axis = p1 - p0;
        float len = lenv(axis);
        V3 dir = normv(axis);
        V3 up = (std::abs(dir.y) < 0.9f) ? V3{0, 1, 0} : V3{1, 0, 0};
        V3 right = normv(crossv(up, dir));
        V3 fwd   = crossv(dir, right);
        uint32_t base = uint32_t(meshBark.verts.size());
        for (int j = 0; j <= rings; ++j) {
            float tv = float(j) / float(rings);
            V3 c = p0 + axis * tv;
            // Subtle organic trunk sway
            c.x += 0.12f * std::sin(tv * 3.14159f) * (r0 * 1.4f);
            float r = r0 * (1.0f - tv) + r1 * tv;
            if (j == 0 && p0.y < 0.2f) r *= 1.38f; // flared roots at base
            for (int i = 0; i <= segs; ++i) {
                float tu = float(i) / float(segs);
                float a = tu * 6.2831853f;
                V3 n = normv(right * std::cos(a) + fwd * std::sin(a));
                V3 p = c + n * r;
                meshBark.verts.push_back({p.x, p.y, p.z, n.x, n.y, n.z, p.x, p.y, p.z, tu * 2.0f, tv * len * uvScaleV, 1.0f});
            }
        }
        for (int j = 0; j < rings; ++j) {
            for (int i = 0; i < segs; ++i) {
                uint32_t a = base + uint32_t(j * (segs + 1) + i);
                uint32_t b = a + 1;
                uint32_t c = a + uint32_t(segs + 1);
                uint32_t d = c + 1;
                meshBark.idx.push_back(a); meshBark.idx.push_back(c); meshBark.idx.push_back(b);
                meshBark.idx.push_back(b); meshBark.idx.push_back(c); meshBark.idx.push_back(d);
            }
        }
    };

    // Main trunk
    add_tube({0, -0.35f, 0}, {0.15f, 4.4f, -0.08f}, 0.34f, 0.14f, 14, 8, 0.45f);

    // 5 primary branches + canopy leaf clusters around each branch tip & crown!
    std::vector<V3> crownCenters;
    crownCenters.push_back({0.15f, 5.1f, -0.08f});
    for (int b = 0; b < 5; ++b) {
        float ang = float(b) * (6.2831853f / 5.0f) + 0.35f * (rnd() - 0.5f);
        float startY = 2.3f + float(b) * 0.42f;
        float bLen = 1.65f + 0.55f * rnd();
        V3 p0 = {0.06f, startY, -0.03f};
        V3 dir = normv({std::cos(ang) * 0.78f, 0.52f + 0.25f * rnd(), std::sin(ang) * 0.78f});
        V3 p1 = p0 + dir * bLen;
        add_tube(p0, p1, 0.13f, 0.045f, 8, 4, 0.6f);
        crownCenters.push_back(p1);
        crownCenters.push_back(p0 + dir * (bLen * 0.65f) + V3{0, 0.45f, 0});
    }

    // Lush crossed foliage spray cards around every crown cluster (solidType = 3)
    for (const V3& ctr : crownCenters) {
        for (int c = 0; c < 11; ++c) {
            V3 off = {(rnd() - 0.5f) * 1.45f, (rnd() - 0.45f) * 1.15f, (rnd() - 0.5f) * 1.45f};
            V3 p = ctr + off;
            float sz = 0.75f + 0.45f * rnd();
            float yaw = rnd() * 6.2831853f;
            float pitch = (rnd() - 0.5f) * 1.1f;
            V3 r = {std::cos(yaw), std::sin(pitch) * 0.5f, std::sin(yaw)};
            r = normv(r);
            V3 u = normv(crossv(r, V3{-std::sin(yaw), 0.7f, std::cos(yaw)}));
            V3 n = normv(crossv(r, u));
            uint32_t base = uint32_t(meshLeaves.verts.size());
            V3 c0 = p - r * sz - u * sz;
            V3 c1 = p + r * sz - u * sz;
            V3 c2 = p + r * sz + u * sz;
            V3 c3 = p - r * sz + u * sz;
            meshLeaves.verts.push_back({c0.x, c0.y, c0.z, n.x, n.y, n.z, c0.x, c0.y, c0.z, 0, 0, 0});
            meshLeaves.verts.push_back({c1.x, c1.y, c1.z, n.x, n.y, n.z, c1.x, c1.y, c1.z, 1, 0, 0});
            meshLeaves.verts.push_back({c2.x, c2.y, c2.z, n.x, n.y, n.z, c2.x, c2.y, c2.z, 1, 1, 0});
            meshLeaves.verts.push_back({c3.x, c3.y, c3.z, n.x, n.y, n.z, c3.x, c3.y, c3.z, 0, 1, 0});
            meshLeaves.idx.push_back(base); meshLeaves.idx.push_back(base + 1); meshLeaves.idx.push_back(base + 2);
            meshLeaves.idx.push_back(base); meshLeaves.idx.push_back(base + 2); meshLeaves.idx.push_back(base + 3);
        }
    }
}

MeshData make_diag_plane(float halfSize) {
    MeshData md;
    md.verts = {
        {-halfSize, 0, -halfSize, 0, 1, 0, -halfSize, 0, -halfSize, 0, 0, 0},
        { halfSize, 0, -halfSize, 0, 1, 0,  halfSize, 0, -halfSize, 1, 0, 0},
        { halfSize, 0,  halfSize, 0, 1, 0,  halfSize, 0,  halfSize, 1, 1, 0},
        {-halfSize, 0,  halfSize, 0, 1, 0, -halfSize, 0,  halfSize, 0, 1, 0},
    };
    md.idx = {0, 2, 1, 0, 3, 2};
    return md;
}

// -----------------------------------------------------------------------------
// Vulkan Image/Buffer Helpers & PPM / PSNR Utilities
// -----------------------------------------------------------------------------
struct VkBuf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; size_t sz = 0; };
struct VkTex { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; uint64_t bytes = 0; };

void write_ppm(const std::string& path, int W, int H, const std::vector<uint8_t>& rgba) {
    std::ofstream ofs(path, std::ios::binary);
    ofs << "P6\n" << W << " " << H << "\n255\n";
    std::vector<uint8_t> rgb(size_t(W) * H * 3);
    for (size_t i = 0; i < size_t(W) * H; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    ofs.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
}

double compute_psnr_rgba(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double mse = 0.0;
    size_t n = a.size() / 4;
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            double d = double(a[i * 4 + c]) - double(b[i * 4 + c]);
            mse += d * d;
        }
    }
    mse /= double(n * 3);
    if (mse < 1e-10) return 99.99;
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

// Generate full mip pyramid for RGBA8 Uncomp (with optional exact Toksvig normal-to-roughness filtering!)
// plus matching HW-BC1+BC5+BC1 mip chains directly from raw Mip-0 RGBA8 planes!
struct RawMipChain {
    int W = 0, H = 0, numMips = 0;
    std::vector<std::vector<uint8_t>> y0Mips, y1Mips;
    float mean0[4]{}, mean1[4]{};
};

RawMipChain build_raw_mips_toksvig(int W, int H, const std::vector<uint8_t>& y0_0,
                                   const std::vector<uint8_t>& y1_0, bool toksvig) {
    RawMipChain r;
    r.W = W; r.H = H;
    r.numMips = 1;
    while ((W >> r.numMips) >= 4 && (H >> r.numMips) >= 4) ++r.numMips;
    r.y0Mips.resize(r.numMips);
    r.y1Mips.resize(r.numMips);
    r.y0Mips[0] = y0_0;
    r.y1Mips[0] = y1_0;

    // Exact normalized mean of Mip 0 for variance-preserving hex-tiling in Uncomp mode!
    double s0[4]{}, s1[4]{};
    size_t n0 = size_t(W) * H;
    for (size_t i = 0; i < n0; ++i) {
        for (int c = 0; c < 4; ++c) {
            s0[c] += y0_0[i * 4 + c] / 255.0;
            s1[c] += y1_0[i * 4 + c] / 255.0;
        }
    }
    for (int c = 0; c < 4; ++c) { r.mean0[c] = float(s0[c] / n0); r.mean1[c] = float(s1[c] / n0); }

    // Track averaged (nx, ny, nz, rough0) per mip for exact Toksvig normal-length shrinkage
    std::vector<std::array<float, 4>> curTok(n0);
    for (size_t i = 0; i < n0; ++i) {
        float nx = y0_0[i * 4 + 3] / 255.0f * 2.0f - 1.0f;
        float ny = y1_0[i * 4 + 0] / 255.0f * 2.0f - 1.0f;
        float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
        curTok[i] = {nx, ny, nz, y1_0[i * 4 + 1] / 255.0f};
    }

    for (int m = 0; m + 1 < r.numMips; ++m) {
        int sw = W >> m;
        int dw = W >> (m + 1), dh = H >> (m + 1);
        r.y0Mips[m + 1].resize(size_t(dw) * dh * 4);
        r.y1Mips[m + 1].resize(size_t(dw) * dh * 4);
        std::vector<std::array<float, 4>> nextTok(size_t(dw) * dh);
        const auto& a0 = r.y0Mips[m];
        const auto& a1 = r.y1Mips[m];
        auto& b0 = r.y0Mips[m + 1];
        auto& b1 = r.y1Mips[m + 1];
        for (int y = 0; y < dh; ++y) {
            for (int x = 0; x < dw; ++x) {
                size_t i00 = size_t(y * 2) * sw + (x * 2);
                size_t i10 = i00 + 1;
                size_t i01 = size_t(y * 2 + 1) * sw + (x * 2);
                size_t i11 = i01 + 1;
                size_t di  = size_t(y) * dw + x;
                for (int c = 0; c < 4; ++c) {
                    b0[di * 4 + c] = uint8_t((int(a0[i00*4+c]) + a0[i10*4+c] + a0[i01*4+c] + a0[i11*4+c] + 2) >> 2);
                    b1[di * 4 + c] = uint8_t((int(a1[i00*4+c]) + a1[i10*4+c] + a1[i01*4+c] + a1[i11*4+c] + 2) >> 2);
                }
                if (toksvig) {
                    std::array<float, 4> t{};
                    for (int c = 0; c < 4; ++c)
                        t[c] = 0.25f * (curTok[i00][c] + curTok[i10][c] + curTok[i01][c] + curTok[i11][c]);
                    nextTok[di] = t;
                    float L = std::clamp(std::sqrt(t[0]*t[0] + t[1]*t[1] + t[2]*t[2]), 0.05f, 1.0f);
                    float varN = std::clamp((1.0f - L) / std::max(L, 0.25f), 0.0f, 1.0f);
                    float rTok = std::clamp(std::sqrt(t[3]*t[3] + 0.55f * varN), 0.0f, 1.0f);
                    b1[di * 4 + 1] = uint8_t(std::clamp(int(std::round(rTok * 255.0f)), 0, 255));
                }
            }
        }
        curTok = std::move(nextTok);
    }
    return r;
}

std::vector<uint32_t> compile_glsl_stage(const std::string& src, shaderc_shader_kind kind, const char* name) {
    shaderc::Compiler comp;
    shaderc::CompileOptions opts;
    opts.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
    opts.SetOptimizationLevel(shaderc_optimization_level_performance);
    auto res = comp.CompileGlslToSpv(src, kind, name, opts);
    if (res.GetCompilationStatus() != shaderc_compilation_status_success) {
        throw std::runtime_error(std::string("GLSL compile error in ") + name + ":\n" + res.GetErrorMessage());
    }
    return {res.cbegin(), res.cend()};
}

// -----------------------------------------------------------------------------
// Main Vulkan Application Context
// -----------------------------------------------------------------------------
struct PlanetApp {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    uint32_t qFam = 0;
    VkQueue queue = VK_NULL_HANDLE;
    double tsPeriodNs = 1.0;
    std::string gpuName;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool tsPool = VK_NULL_HANDLE;

    VkSampler sampAniso16 = VK_NULL_HANDLE;
    VkSampler sampClampLinear = VK_NULL_HANDLE;

    // Render targets (1920x1080 RGBA8 + D32F)
    VkTex rtColor{}, rtDepth{};
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkBuf bufReadback{}, bufStage{}, bufSceneUBO{};
    void* uboPtr = nullptr;

    // Graphics pipelines
    VkDescriptorSetLayout dslScene = VK_NULL_HANDLE;
    VkPipelineLayout plSky = VK_NULL_HANDLE, plTerrain = VK_NULL_HANDLE, plSolid = VK_NULL_HANDLE;
    VkPipeline pipeSky = VK_NULL_HANDLE, pipeTerrain = VK_NULL_HANDLE, pipeSolid = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;

    // 3 Texture/Material banks: 0=DirectBC7, 1=Uncomp RGBA8, 2=HW-BC1+BC5+BC1
    struct FormatBank {
        std::vector<VkTex> ownedTex;
        std::vector<VkImageView> texViews;
        std::vector<procmat::PlanetMatGPU> mats;
        VkBuf bufMats{};
        VkDescriptorSet ds = VK_NULL_HANDLE;
        uint64_t paletteVram = 0;
        uint64_t terrainVram = 0;
    };
    FormatBank banks[3];

    // Core GPU procedural systems
    jtc::JtcDirectBC7GpuEncoder     encoder;
    procmat::GpuProcMaterialSynth   matSynth;
    planet::PlanetQuadtree          quadtree;

    // GPU Meshes
    struct GpuMesh { VkBuf vb, ib; uint32_t idxCount = 0; };
    GpuMesh terrainMesh;
    std::vector<GpuMesh> solidMeshes;
    std::vector<PropInstance> props;
    std::vector<int> leafTileIds; // maps leaf index -> quadtree.tiles index

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags propsFlags) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & propsFlags) == propsFlags) return i;
        throw std::runtime_error("PlanetApp: no matching memory type");
    }

    VkBuf create_buf(size_t sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags mprops) const {
        VkBuf b{}; b.sz = sz;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = sz; ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &ci, nullptr, &b.buf));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, mprops);
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        return b;
    }

    void destroy_buf(VkBuf& b) const {
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = {};
    }

    VkTex create_tex(uint32_t w, uint32_t h, uint32_t mips, VkFormat fmt, VkImageUsageFlags usage,
                     VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) const {
        VkTex t{};
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D; ci.format = fmt; ci.extent = {w, h, 1};
        ci.mipLevels = mips; ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.usage = usage; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(dev, &ci, nullptr, &t.img));
        VkMemoryRequirements mr{}; vkGetImageMemoryRequirements(dev, t.img, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &t.mem));
        VK_CHECK(vkBindImageMemory(dev, t.img, t.mem, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = t.img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = fmt;
        vi.subresourceRange = {aspect, 0, mips, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &vi, nullptr, &t.view));
        t.bytes = mr.size;
        return t;
    }

    void destroy_tex(VkTex& t) const {
        if (t.view) vkDestroyImageView(dev, t.view, nullptr);
        if (t.img)  vkDestroyImage(dev, t.img, nullptr);
        if (t.mem)  vkFreeMemory(dev, t.mem, nullptr);
        t = {};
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
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    void barrier_img(VkCommandBuffer cmd, VkImage img, uint32_t mips,
                     VkImageLayout oldL, VkImageLayout newL, VkAccessFlags srcA, VkAccessFlags dstA,
                     VkImageAspectFlags asp = VK_IMAGE_ASPECT_COLOR_BIT) const {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcA; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img; b.subresourceRange = {asp, 0, mips, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }

    void upload_to_buf(VkBuf& dst, const void* data, size_t bytes) const {
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, bufStage.mem, 0, bytes, 0, &p));
        std::memcpy(p, data, bytes);
        vkUnmapMemory(dev, bufStage.mem);
        VkCommandBuffer cmd = begin_cmd();
        VkBufferCopy c{0, 0, bytes};
        vkCmdCopyBuffer(cmd, bufStage.buf, dst.buf, 1, &c);
        end_submit_wait(cmd);
    }

    // Readback current GpuJtcDirectEncoder scratch images (RGBA8) once to populate Uncomp & BCn reference banks
    void readback_encoder_scratch(int W, int H, std::vector<uint8_t>& outY0, std::vector<uint8_t>& outY1) const {
        size_t planeBytes = size_t(W) * H * 4;
        VkCommandBuffer cmd = begin_cmd();
        barrier_img(cmd, encoder.scratch_y0_image(), 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        barrier_img(cmd, encoder.scratch_y1_image(), 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r0{}, r1{};
        r0.bufferOffset = 0; r0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; r0.imageExtent = {uint32_t(W), uint32_t(H), 1};
        r1 = r0; r1.bufferOffset = planeBytes;
        vkCmdCopyImageToBuffer(cmd, encoder.scratch_y0_image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bufStage.buf, 1, &r0);
        vkCmdCopyImageToBuffer(cmd, encoder.scratch_y1_image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bufStage.buf, 1, &r1);
        barrier_img(cmd, encoder.scratch_y0_image(), 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        barrier_img(cmd, encoder.scratch_y1_image(), 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        end_submit_wait(cmd);

        outY0.resize(planeBytes); outY1.resize(planeBytes);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, bufStage.mem, 0, planeBytes * 2, 0, &p));
        std::memcpy(outY0.data(), p, planeBytes);
        std::memcpy(outY1.data(), static_cast<uint8_t*>(p) + planeBytes, planeBytes);
        vkUnmapMemory(dev, bufStage.mem);
    }

    VkTex upload_mips_rgba8(int W, int H, const std::vector<std::vector<uint8_t>>& mips) const {
        VkTex tex = create_tex(uint32_t(W), uint32_t(H), uint32_t(mips.size()), VK_FORMAT_R8G8B8A8_UNORM,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        size_t off = 0;
        std::vector<VkBufferImageCopy> copies;
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, bufStage.mem, 0, bufStage.sz, 0, &p));
        for (size_t m = 0; m < mips.size(); ++m) {
            std::memcpy(static_cast<uint8_t*>(p) + off, mips[m].data(), mips[m].size());
            VkBufferImageCopy c{};
            c.bufferOffset = off;
            c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
            c.imageExtent = {uint32_t(W >> m), uint32_t(H >> m), 1};
            copies.push_back(c);
            off += (mips[m].size() + 15) & ~size_t(15);
        }
        vkUnmapMemory(dev, bufStage.mem);
        VkCommandBuffer cmd = begin_cmd();
        barrier_img(cmd, tex.img, uint32_t(mips.size()), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(cmd, bufStage.buf, tex.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(copies.size()), copies.data());
        barrier_img(cmd, tex.img, uint32_t(mips.size()), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        end_submit_wait(cmd);
        tex.bytes = off;
        return tex;
    }

    // Encode RawMipChain into 3 hardware textures: BC1 (albedo), BC5 (nx, ny), BC1 (rough, metal, ch7)
    void build_bcn_textures(const RawMipChain& raw, VkTex& outAlb, VkTex& outNrm, VkTex& outRmh) const {
        const int M = raw.numMips;
        outAlb = create_tex(uint32_t(raw.W), uint32_t(raw.H), uint32_t(M), VK_FORMAT_BC1_RGB_UNORM_BLOCK,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        outNrm = create_tex(uint32_t(raw.W), uint32_t(raw.H), uint32_t(M), VK_FORMAT_BC5_UNORM_BLOCK,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        outRmh = create_tex(uint32_t(raw.W), uint32_t(raw.H), uint32_t(M), VK_FORMAT_BC1_RGB_UNORM_BLOCK,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, bufStage.mem, 0, bufStage.sz, 0, &p));
        uint8_t* dst = static_cast<uint8_t*>(p);
        size_t off = 0;
        std::vector<VkBufferImageCopy> cpA, cpN, cpR;
        uint64_t bytesA = 0, bytesN = 0, bytesR = 0;

        for (int m = 0; m < M; ++m) {
            int mw = raw.W >> m, mh = raw.H >> m;
            int bw = mw / 4, bh = mh / 4;
            size_t szBC1 = size_t(bw) * bh * 8;
            size_t szBC5 = size_t(bw) * bh * 16;
            auto* blkA = reinterpret_cast<jtc::BC1Block*>(dst + off); size_t offA = off; off += (szBC1 + 15) & ~size_t(15);
            auto* blkN = reinterpret_cast<jtc::BC4Block*>(dst + off); size_t offN = off; off += (szBC5 + 15) & ~size_t(15);
            auto* blkR = reinterpret_cast<jtc::BC1Block*>(dst + off); size_t offR = off; off += (szBC1 + 15) & ~size_t(15);
            bytesA += szBC1; bytesN += szBC5; bytesR += szBC1;

            const auto& y0 = raw.y0Mips[m];
            const auto& y1 = raw.y1Mips[m];
            for (int by = 0; by < bh; ++by) {
                for (int bx = 0; bx < bw; ++bx) {
                    jtc::Vec3 pAlb[16], pRmh[16];
                    float pNx[16], pNy[16];
                    for (int ty = 0; ty < 4; ++ty) {
                        for (int tx = 0; tx < 4; ++tx) {
                            int k = ty * 4 + tx;
                            size_t pi = size_t(by * 4 + ty) * mw + (bx * 4 + tx);
                            pAlb[k] = {y0[pi*4+0]/255.0f, y0[pi*4+1]/255.0f, y0[pi*4+2]/255.0f};
                            pNx[k]  = y0[pi*4+3] / 255.0f;
                            pNy[k]  = y1[pi*4+0] / 255.0f;
                            pRmh[k] = {y1[pi*4+1]/255.0f, y1[pi*4+2]/255.0f, y1[pi*4+3]/255.0f};
                        }
                    }
                    size_t bi = size_t(by) * bw + bx;
                    blkA[bi] = jtc::encode_bc1_block(pAlb);
                    blkN[bi * 2 + 0] = jtc::encode_bc4_block(pNx);
                    blkN[bi * 2 + 1] = jtc::encode_bc4_block(pNy);
                    blkR[bi] = jtc::encode_bc1_block(pRmh);
                }
            }
            VkBufferImageCopy ca{}; ca.bufferOffset = offA; ca.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1}; ca.imageExtent = {uint32_t(mw), uint32_t(mh), 1};
            VkBufferImageCopy cn = ca; cn.bufferOffset = offN;
            VkBufferImageCopy cr = ca; cr.bufferOffset = offR;
            cpA.push_back(ca); cpN.push_back(cn); cpR.push_back(cr);
        }
        vkUnmapMemory(dev, bufStage.mem);

        VkCommandBuffer cmd = begin_cmd();
        barrier_img(cmd, outAlb.img, uint32_t(M), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        barrier_img(cmd, outNrm.img, uint32_t(M), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        barrier_img(cmd, outRmh.img, uint32_t(M), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(cmd, bufStage.buf, outAlb.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cpA.size()), cpA.data());
        vkCmdCopyBufferToImage(cmd, bufStage.buf, outNrm.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cpN.size()), cpN.data());
        vkCmdCopyBufferToImage(cmd, bufStage.buf, outRmh.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(cpR.size()), cpR.data());
        barrier_img(cmd, outAlb.img, uint32_t(M), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        barrier_img(cmd, outNrm.img, uint32_t(M), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        barrier_img(cmd, outRmh.img, uint32_t(M), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        end_submit_wait(cmd);
        outAlb.bytes = bytesA; outNrm.bytes = bytesN; outRmh.bytes = bytesR;
    }

    void init_vulkan() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "planet_bench"; ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t nDev = 0; vkEnumeratePhysicalDevices(inst, &nDev, nullptr);
        std::vector<VkPhysicalDevice> pds(nDev);
        vkEnumeratePhysicalDevices(inst, &nDev, pds.data());
        pd = pds[0];
        for (auto p : pds) {
            VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(p, &pr);
            if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = p; break; }
        }
        VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(pd, &props);
        gpuName = props.deviceName;
        tsPeriodNs = double(props.limits.timestampPeriod);

        uint32_t nQ = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nQ, nullptr);
        std::vector<VkQueueFamilyProperties> qps(nQ);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nQ, qps.data());
        for (uint32_t i = 0; i < nQ; ++i) {
            if ((qps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) { qFam = i; break; }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qFam; qci.queueCount = 1; qci.pQueuePriorities = &prio;

        VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        feat12.runtimeDescriptorArray = VK_TRUE;
        feat12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        feat12.descriptorBindingPartiallyBound = VK_TRUE;

        VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        feat2.pNext = &feat12;
        feat2.features.samplerAnisotropy = VK_TRUE;

        std::vector<const char*> devExts;
        {
            uint32_t ec = 0; vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr);
            std::vector<VkExtensionProperties> eps(ec);
            vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, eps.data());
            for (const auto& ep : eps) {
                if (std::strcmp(ep.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
                    devExts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
                    break;
                }
            }
        }

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &feat2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = uint32_t(devExts.size());
        dci.ppEnabledExtensionNames = devExts.empty() ? nullptr : devExts.data();
        VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qFam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qFam; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdPool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmdBuf));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 4;
        VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &tsPool));

        // 16x Anisotropic repeat sampler + clamp linear height sampler
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.anisotropyEnable = VK_TRUE; sci.maxAnisotropy = 16.0f; sci.maxLod = 16.0f;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampAniso16));

        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.anisotropyEnable = VK_FALSE; sci.maxAnisotropy = 1.0f;
        VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampClampLinear));

        // Buffers
        bufStage    = create_buf(32ull * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        bufReadback = create_buf(size_t(RENDER_W) * RENDER_H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        bufSceneUBO = create_buf(sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkMapMemory(dev, bufSceneUBO.mem, 0, sizeof(SceneUBO), 0, &uboPtr));

        // Render targets + render pass
        rtColor = create_tex(RENDER_W, RENDER_H, 1, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        rtDepth = create_tex(RENDER_W, RENDER_H, 1, VK_FORMAT_D32_SFLOAT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);

        VkAttachmentDescription atts[2]{};
        atts[0].format = VK_FORMAT_R8G8B8A8_UNORM; atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; atts[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        atts[1].format = VK_FORMAT_D32_SFLOAT; atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; atts[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference cRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{}; sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1; sp.pColorAttachments = &cRef; sp.pDepthStencilAttachment = &dRef;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 2; rpci.pAttachments = atts; rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        VK_CHECK(vkCreateRenderPass(dev, &rpci, nullptr, &rp));

        VkImageView fbViews[2] = {rtColor.view, rtDepth.view};
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp; fbci.attachmentCount = 2; fbci.pAttachments = fbViews;
        fbci.width = RENDER_W; fbci.height = RENDER_H; fbci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, nullptr, &fb));

        // Descriptor set layout (bindless textures + height tiles + material SSBO + macro/edit SSBOs)
        constexpr uint32_t MAX_HEIGHTS = 128;
        constexpr uint32_t MAX_TEX     = 512;
        VkDescriptorSetLayoutBinding bindings[6] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_HEIGHTS, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_TEX, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        VkDescriptorBindingFlags bFlags[6] = {0, 0, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
                                              VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0};
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        bfci.bindingCount = 6; bfci.pBindingFlags = bFlags;
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.pNext = &bfci; dslci.bindingCount = 6; dslci.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dslScene));

        VkDescriptorPoolSize poolSz[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (MAX_HEIGHTS + MAX_TEX) * 4},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 8; dpci.poolSizeCount = 3; dpci.pPoolSizes = poolSz;
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &descPool));

        // Build graphics pipelines: Sky, Terrain, Solids
        auto make_gfx = [&](const std::string& vsSrc, const std::string& fsSrc, const char* tag,
                            uint32_t pcBytes, VkShaderStageFlags pcStages,
                            const std::vector<VkVertexInputBindingDescription>& vBind,
                            const std::vector<VkVertexInputAttributeDescription>& vAttr,
                            bool depthWrite, VkCullModeFlags cull,
                            VkPipelineLayout& outPL, VkPipeline& outPipe) {
            VkPushConstantRange pcr{pcStages, 0, pcBytes};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1; plci.pSetLayouts = &dslScene;
            plci.pushConstantRangeCount = pcBytes ? 1u : 0u; plci.pPushConstantRanges = pcBytes ? &pcr : nullptr;
            VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &outPL));

            auto vsSpv = compile_glsl_stage(vsSrc, shaderc_glsl_vertex_shader, (std::string(tag) + ".vert").c_str());
            auto fsSpv = compile_glsl_stage(fsSrc, shaderc_glsl_fragment_shader, (std::string(tag) + ".frag").c_str());
            VkShaderModule vsMod, fsMod;
            VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sm.codeSize = vsSpv.size() * 4; sm.pCode = vsSpv.data(); VK_CHECK(vkCreateShaderModule(dev, &sm, nullptr, &vsMod));
            sm.codeSize = fsSpv.size() * 4; sm.pCode = fsSpv.data(); VK_CHECK(vkCreateShaderModule(dev, &sm, nullptr, &fsMod));

            VkPipelineShaderStageCreateInfo stages[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vsMod, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fsMod, "main", nullptr},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            vi.vertexBindingDescriptionCount = uint32_t(vBind.size()); vi.pVertexBindingDescriptions = vBind.data();
            vi.vertexAttributeDescriptionCount = uint32_t(vAttr.size()); vi.pVertexAttributeDescriptions = vAttr.data();
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkViewport vp{0, 0, float(RENDER_W), float(RENDER_H), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {RENDER_W, RENDER_H}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = cull;
            rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = depthWrite ? VK_TRUE : VK_FALSE;
            ds.depthWriteEnable = depthWrite ? VK_TRUE : VK_FALSE;
            ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = 1; cb.pAttachments = &cba;

            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            pci.stageCount = 2; pci.pStages = stages;
            pci.pVertexInputState = &vi; pci.pInputAssemblyState = &ia; pci.pViewportState = &vps;
            pci.pRasterizationState = &rs; pci.pMultisampleState = &ms; pci.pDepthStencilState = &ds;
            pci.pColorBlendState = &cb; pci.layout = outPL; pci.renderPass = rp;
            VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &outPipe));
            vkDestroyShaderModule(dev, vsMod, nullptr);
            vkDestroyShaderModule(dev, fsMod, nullptr);
        };

        make_gfx(planet_shaders::SHADER_SKY_VERT, planet_shaders::build_shader_sky_frag(), "sky",
                 0, 0, {}, {}, false, VK_CULL_MODE_NONE, plSky, pipeSky);

        make_gfx(planet_shaders::SHADER_TERRAIN_VERT, planet_shaders::build_shader_terrain_frag(), "terrain",
                 32, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                 {{0, sizeof(TerrainVert), VK_VERTEX_INPUT_RATE_VERTEX}},
                 {{0, 0, VK_FORMAT_R32G32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32_SFLOAT, 8}},
                 true, VK_CULL_MODE_NONE, plTerrain, pipeTerrain);

        make_gfx(planet_shaders::SHADER_SOLID_VERT, planet_shaders::build_shader_solid_frag(), "solid",
                 80, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                 {{0, sizeof(SolidVert), VK_VERTEX_INPUT_RATE_VERTEX}},
                 {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
                  {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
                  {2, 0, VK_FORMAT_R32G32B32_SFLOAT, 24},
                  {3, 0, VK_FORMAT_R32G32_SFLOAT, 36},
                  {4, 0, VK_FORMAT_R32_SFLOAT, 44}},
                 true, VK_CULL_MODE_NONE, plSolid, pipeSolid);

        // Initialize GPU encoder, material synthesizer, and planetary quadtree!
        encoder.init(pd, dev, qFam, queue, 1024);
        matSynth.init(pd, dev, qFam, queue, 1024, encoder.scratch_y0_view(), encoder.scratch_y1_view());
        quadtree.init(pd, dev, qFam, queue, encoder.scratch_y0_view(), encoder.scratch_y1_view());
    }

    void update_bank_descriptors(int bIdx) {
        auto& b = banks[bIdx];
        if (!b.ds) {
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorPool = descPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dslScene;
            VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &b.ds));
        }
        size_t matBytes = std::max<size_t>(1, b.mats.size()) * sizeof(procmat::PlanetMatGPU);
        if (!b.bufMats.buf || b.bufMats.sz < matBytes) {
            destroy_buf(b.bufMats);
            b.bufMats = create_buf(matBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        upload_to_buf(b.bufMats, b.mats.data(), matBytes);

        VkDescriptorBufferInfo bUbo{bufSceneUBO.buf, 0, sizeof(SceneUBO)};
        VkDescriptorBufferInfo bMat{b.bufMats.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bF{quadtree.feats_buffer(), 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bE{quadtree.edits_buffer(), 0, VK_WHOLE_SIZE};

        std::vector<VkDescriptorImageInfo> hInfos;
        for (int tid : leafTileIds)
            hInfos.push_back({sampClampLinear, quadtree.tiles[tid].heightView, VK_IMAGE_LAYOUT_GENERAL});

        std::vector<VkDescriptorImageInfo> tInfos;
        tInfos.reserve(b.texViews.size());
        for (auto v : b.texViews)
            tInfos.push_back({sampAniso16, v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});

        VkWriteDescriptorSet w[6] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, b.ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bUbo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, b.ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMat, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, b.ds, 2, 0, uint32_t(hInfos.size()), VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, hInfos.data(), nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, b.ds, 3, 0, uint32_t(tInfos.size()), VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, tInfos.data(), nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, b.ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bF, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, b.ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bE, nullptr},
        };
        vkUpdateDescriptorSets(dev, 6, w, 0, nullptr);
    }

    // Helper: append one material's Uncomp + BCn textures from currently synthesized encoder scratch
    void append_ref_banks_from_scratch(int W, int H, bool toksvig, bool isTerrain) {
        std::vector<uint8_t> y0, y1;
        readback_encoder_scratch(W, H, y0, y1);
        RawMipChain raw = build_raw_mips_toksvig(W, H, y0, y1, toksvig);

        // Bank 1: Uncompressed RGBA8
        {
            VkTex t0 = upload_mips_rgba8(W, H, raw.y0Mips);
            VkTex t1 = upload_mips_rgba8(W, H, raw.y1Mips);
            procmat::PlanetMatGPU mg{};
            for (int c = 0; c < 4; ++c) { mg.latMean0[c] = raw.mean0[c]; mg.latMean1[c] = raw.mean1[c]; }
            mg.tex0Idx = uint32_t(banks[1].texViews.size()); banks[1].texViews.push_back(t0.view);
            mg.tex1Idx = uint32_t(banks[1].texViews.size()); banks[1].texViews.push_back(t1.view);
            banks[1].mats.push_back(mg);
            banks[1].ownedTex.push_back(t0); banks[1].ownedTex.push_back(t1);
            if (isTerrain) banks[1].terrainVram += t0.bytes + t1.bytes;
            else           banks[1].paletteVram += t0.bytes + t1.bytes;
        }
        // Bank 2: HW-BC1+BC5+BC1
        {
            VkTex ta{}, tn{}, tr{};
            build_bcn_textures(raw, ta, tn, tr);
            procmat::PlanetMatGPU mg{};
            mg.tex0Idx = uint32_t(banks[2].texViews.size()); banks[2].texViews.push_back(ta.view);
            mg.tex1Idx = uint32_t(banks[2].texViews.size()); banks[2].texViews.push_back(tn.view);
            mg.pad     = uint32_t(banks[2].texViews.size()); banks[2].texViews.push_back(tr.view);
            banks[2].mats.push_back(mg);
            banks[2].ownedTex.push_back(ta); banks[2].ownedTex.push_back(tn); banks[2].ownedTex.push_back(tr);
            if (isTerrain) banks[2].terrainVram += ta.bytes + tn.bytes + tr.bytes;
            else           banks[2].paletteVram += ta.bytes + tn.bytes + tr.bytes;
        }
    }

    // Bake all 8 procedural materials (+ Box-mip granite diagnostic @ index 8) zero-copy on GPU!
    void bake_material_palette(double rdLambda, double& outAvgSynthMs, double& outAvgEncMs) {
        double sumSynth = 0.0, sumEnc = 0.0;
        const int totalMats = procmat::PMAT_COUNT + 1; // index 8 = Granite w/ Box mipmaps (Toksvig OFF)
        for (int i = 0; i < totalMats; ++i) {
            int matId = (i < procmat::PMAT_COUNT) ? i : int(procmat::PMAT_GRANITE_GRAIN);
            bool useToksvig = (i < procmat::PMAT_COUNT) && (matId != procmat::PMAT_LEAF_ATLAS);
            double sMs = matSynth.synthesize_to_encoder_scratch(PALETTE_DIM, PALETTE_DIM, matId, 1337 + matId * 7);

            // Capture Uncomp & BCn reference banks from same scratch (exclude index 8 from primary VRAM tally)
            if (i < procmat::PMAT_COUNT) {
                append_ref_banks_from_scratch(PALETTE_DIM, PALETTE_DIM, useToksvig, false);
            } else {
                // Keep bank indices aligned for diagnostic slot 8
                banks[1].mats.push_back(banks[1].mats[0]);
                banks[2].mats.push_back(banks[2].mats[0]);
            }

            // Zero-copy GPU encode -> JTC-Direct-BC7!
            auto te0 = std::chrono::steady_clock::now();
            VkTex p0{}, p1{};
            int chosenDiv = 2;
            procmat::PlanetMatGPU mg{};
            auto allocMat = [&](int div, int mips0, int w1, int h1, int mips1,
                                VkImage& im0, VkImageView& v0, VkImage& im1, VkImageView& v1) {
                chosenDiv = div;
                p0 = create_tex(PALETTE_DIM, PALETTE_DIM, uint32_t(mips0), VK_FORMAT_BC7_UNORM_BLOCK,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
                p1 = create_tex(uint32_t(w1), uint32_t(h1), uint32_t(mips1), VK_FORMAT_BC7_UNORM_BLOCK,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
                im0 = p0.img; v0 = p0.view; im1 = p1.img; v1 = p1.view;
            };
            uint64_t bc7Bytes = encoder.encode_from_gpu_images_adaptive(
                PALETTE_DIM, PALETTE_DIM, /*hasCh7=*/true, rdLambda, allocMat,
                mg.M0, mg.M1, mg.bias, &chosenDiv, useToksvig, mg.latMean0, mg.latMean1);
            auto te1 = std::chrono::steady_clock::now();
            double eMs = std::chrono::duration<double, std::milli>(te1 - te0).count();

            mg.tex0Idx = uint32_t(banks[0].texViews.size()); banks[0].texViews.push_back(p0.view);
            mg.tex1Idx = uint32_t(banks[0].texViews.size()); banks[0].texViews.push_back(p1.view);
            mg.flags = 1u | (matId == procmat::PMAT_LEAF_ATLAS ? 2u : 0u);
            banks[0].mats.push_back(mg);
            banks[0].ownedTex.push_back(p0); banks[0].ownedTex.push_back(p1);

            if (i < procmat::PMAT_COUNT) {
                banks[0].paletteVram += bc7Bytes;
                sumSynth += sMs;
                sumEnc += eMs;
                double bpp = double(bc7Bytes * 8ull) / double(PALETTE_DIM * PALETTE_DIM);
                std::printf("  [Palette %d] %-16s 512x512 | synth=%5.2f ms | JTC-Direct-BC7=%5.2f ms | div=1/%d | %.2f bpp (w/mips)\n",
                            i, procmat::proc_mat_name(matId), sMs, eMs, chosenDiv == 0 ? 99 : chosenDiv, bpp);
            }
        }
        outAvgSynthMs = sumSynth / double(procmat::PMAT_COUNT);
        outAvgEncMs = sumEnc / double(procmat::PMAT_COUNT);
    }

    // Bake entire planetary quadtree (initial full bake + ref banks)
    planet::RebakeStats bake_planet_initial(double rdLambda) {
        leafTileIds.clear();
        for (const auto& t : quadtree.tiles)
            if (t.isLeaf) leafTileIds.push_back(t.id);

        auto hook = [&](planet::QuadTile&) {
            append_ref_banks_from_scratch(planet::TILE_TEX_RES, planet::TILE_TEX_RES, /*toksvig=*/true, /*isTerrain=*/true);
        };
        auto st = quadtree.bake_dirty_tiles(encoder, rdLambda, /*toksvig=*/true, hook);

        // Register DirectBC7 tile views & mats into Bank 0
        for (int tid : leafTileIds) {
            auto& t = quadtree.tiles[tid];
            t.texSlotP0 = int(banks[0].texViews.size()); banks[0].texViews.push_back(t.bc7P0View);
            t.texSlotP1 = int(banks[0].texViews.size()); banks[0].texViews.push_back(t.bc7P1View);
            t.matGPU.tex0Idx = uint32_t(t.texSlotP0);
            t.matGPU.tex1Idx = uint32_t(t.texSlotP1);
            banks[0].mats.push_back(t.matGPU);
            banks[0].terrainVram += t.bc7Bytes;
        }
        for (int b = 0; b < 3; ++b) update_bank_descriptors(b);
        return st;
    }

    // Sync active tile views (either hot uncompressed scratch slot or compacted JTC-Direct-BC7!) into Bank 0!
    void sync_rebaked_tiles_to_bank0() {
        const size_t baseMat = procmat::PMAT_COUNT + 1;
        for (size_t i = 0; i < leafTileIds.size(); ++i) {
            int tid = leafTileIds[i];
            auto& t = quadtree.tiles[tid];
            banks[0].texViews[t.texSlotP0] = quadtree.tile_active_view_p0(tid);
            banks[0].texViews[t.texSlotP1] = quadtree.tile_active_view_p1(tid);
            t.matGPU.tex0Idx = uint32_t(t.texSlotP0);
            t.matGPU.tex1Idx = uint32_t(t.texSlotP1);
            banks[0].mats[baseMat + i] = t.matGPU;
        }
        update_bank_descriptors(0);
    }

    GpuMesh upload_solid_mesh(const MeshData& md) const {
        GpuMesh gm{};
        gm.idxCount = uint32_t(md.idx.size());
        size_t vbSz = md.verts.size() * sizeof(SolidVert);
        size_t ibSz = md.idx.size() * sizeof(uint32_t);
        gm.vb = create_buf(vbSz, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        gm.ib = create_buf(ibSz, VK_BUFFER_USAGE_INDEX_BUFFER_BIT  | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        upload_to_buf(gm.vb, md.verts.data(), vbSz);
        upload_to_buf(gm.ib, md.idx.data(), ibSz);
        return gm;
    }

    void build_scene_geometry() {
        // 1. Reusable 64x64 + skirt terrain tile mesh
        std::vector<TerrainVert> tv; std::vector<uint32_t> ti;
        build_terrain_grid(64, tv, ti);
        terrainMesh.idxCount = uint32_t(ti.size());
        terrainMesh.vb = create_buf(tv.size() * sizeof(TerrainVert), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        terrainMesh.ib = create_buf(ti.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        upload_to_buf(terrainMesh.vb, tv.data(), tv.size() * sizeof(TerrainVert));
        upload_to_buf(terrainMesh.ib, ti.data(), ti.size() * sizeof(uint32_t));

        // Readback finest leaf tiles around (0, 0) so ground props sit 100% flush on the GPU heightfield!
        std::vector<std::vector<float>> leafH(quadtree.tiles.size());
        for (int tid : leafTileIds) {
            const auto& t = quadtree.tiles[tid];
            if (t.level >= 4) leafH[tid] = quadtree.readback_tile_heights(tid);
        }
        auto hAt = [&](float x, float z) { return quadtree.sample_world_height(x, z, leafH); };

        // 2. Build 3D Destructible Solids & Foliage meshes
        //   0: Split boulder half A (main cut face facing camera!)
        //   1: Split boulder half B (matching split half shifted aside!)
        //   2: Wedge-sliced mossy boulder
        //   3: Sawn wood plank (cathedral arches!)
        //   4: Split cylindrical timber log (bark + rings + longitudinal cut!)
        //   5: Full sawn round log
        //   6: Tree bark trunk + branches
        //   7: Tree foliage leaf spray canopy
        //   8: Diagnostic plane (36m x 36m)
        solidMeshes.push_back(upload_solid_mesh(make_cut_boulder({1.55f, 1.15f, 1.35f}, {0.35f, 0.35f, 0.87f}, 0.10f, 1.7f, false)));
        solidMeshes.push_back(upload_solid_mesh(make_cut_boulder({1.55f, 1.15f, 1.35f}, {0.35f, 0.35f, 0.87f}, 0.10f, 1.7f, true)));
        solidMeshes.push_back(upload_solid_mesh(make_cut_boulder({1.25f, 0.95f, 1.15f}, {-0.55f, 0.45f, 0.70f}, 0.05f, 4.3f, false)));
        solidMeshes.push_back(upload_solid_mesh(make_sawn_plank(0.58f, 0.10f, 2.85f, {0.09f, 0.07f, 0.0f}, 0.14f)));
        solidMeshes.push_back(upload_solid_mesh(make_split_log(0.42f, 2.35f, true)));
        solidMeshes.push_back(upload_solid_mesh(make_split_log(0.36f, 2.15f, false)));

        MeshData treeBark, treeLeaves;
        make_tree_meshes(treeBark, treeLeaves, 4242u);
        solidMeshes.push_back(upload_solid_mesh(treeBark));
        solidMeshes.push_back(upload_solid_mesh(treeLeaves));
        solidMeshes.push_back(upload_solid_mesh(make_diag_plane(28.0f)));

        // 3. Place the Ground-Level Procedural Prop Showcase around (0, 0)!
        props.clear();
        // Hero Split Granite Boulder (left-foreground): both halves parted side-by-side so BOTH
        // fresh crystalline cut faces (3D strata, white quartz veins, blue-noise sparkle) face the sunlit camera!
        {
            float bx = -1.95f, bz = 0.35f, by = hAt(bx, bz) + 0.72f;
            props.push_back({0, M4::mul(M4::translate({bx, by, bz}), M4::rotY(-0.22f)), 0, procmat::PMAT_GRANITE_GRAIN, procmat::PMAT_MOSS_LICHEN, 1.2f});
            float bx2 = -3.35f, bz2 = 1.35f, by2 = hAt(bx2, bz2) + 0.56f;
            props.push_back({1, M4::mul(M4::translate({bx2, by2, bz2}), M4::mul(M4::rotY(2.55f), M4::rotX(0.22f))), 0, procmat::PMAT_GRANITE_GRAIN, procmat::PMAT_MOSS_LICHEN, 1.2f});
        }
        // Secondary Wedge-Cut Basalt/Granite Boulder (right-midground)
        {
            float bx = 3.25f, bz = -1.35f, by = hAt(bx, bz) + 0.62f;
            props.push_back({2, M4::mul(M4::translate({bx, by, bz}), M4::rotY(-0.45f)), 0, procmat::PMAT_GRANITE_GRAIN, procmat::PMAT_BASALT_FRACTURE, 3.7f});
        }
        // Sawn Timber Showcase (center-right foreground):
        //   - Split half-log rotated to face the camera so you see dark furrowed bark + concentric end-grain + flat split heartwood!
        //   - Sawn planks leaning/stacked at oblique angles showing cathedral grain arches & knots!
        {
            float lx = 1.45f, lz = 1.15f, ly = hAt(lx, lz) + 0.36f;
            props.push_back({4, M4::mul(M4::translate({lx, ly, lz}), M4::mul(M4::rotY(-0.55f), M4::rotZ(2.35f))), 1, procmat::PMAT_WOOD_FIBER, procmat::PMAT_TREE_BARK, 0.7f});
            float lx2 = 2.35f, lz2 = 0.55f, ly2 = hAt(lx2, lz2) + 0.34f;
            props.push_back({5, M4::mul(M4::translate({lx2, ly2, lz2}), M4::rotY(-0.32f)), 1, procmat::PMAT_WOOD_FIBER, procmat::PMAT_TREE_BARK, 2.1f});

            // 3 sawn planks showing cathedral arches cleanly toward camera
            float px1 = 0.15f, pz1 = 1.65f, py1 = hAt(px1, pz1) + 0.22f;
            props.push_back({3, M4::mul(M4::translate({px1, py1, pz1}), M4::mul(M4::rotY(0.32f), M4::rotX(0.38f))), 1, procmat::PMAT_WOOD_FIBER, procmat::PMAT_TREE_BARK, 1.1f});
            float px2 = 0.65f, pz2 = 2.15f, py2 = hAt(px2, pz2) + 0.12f;
            props.push_back({3, M4::mul(M4::translate({px2, py2, pz2}), M4::mul(M4::rotY(-0.18f), M4::rotZ(0.08f))), 1, procmat::PMAT_WOOD_FIBER, procmat::PMAT_TREE_BARK, 2.8f});
            float px3 = -0.35f, pz3 = 2.25f, py3 = hAt(px3, pz3) + 0.08f;
            props.push_back({3, M4::mul(M4::translate({px3, py3, pz3}), M4::mul(M4::rotY(0.75f), M4::rotX(0.16f))), 1, procmat::PMAT_WOOD_FIBER, procmat::PMAT_TREE_BARK, 4.4f});
        }
        // 7 Procedural Trees framing the ground clearing (bark trunks + backlit translucent alpha-cutout canopies!)
        const float treeLocs[7][3] = {
            {-6.2f, -4.5f, 1.05f},
            { 6.4f, -3.8f, 1.12f},
            {-9.5f,  2.2f, 1.18f},
            { 9.2f,  3.5f, 0.96f},
            {-1.8f, -8.8f, 1.25f},
            { 3.8f, -9.6f, 1.08f},
            {-12.5f,-10.5f, 1.32f},
        };
        for (int t = 0; t < 7; ++t) {
            float tx = treeLocs[t][0], tz = treeLocs[t][1], sc = treeLocs[t][2];
            float ty = hAt(tx, tz);
            M4 tm = M4::mul(M4::translate({tx, ty, tz}), M4::mul(M4::rotY(float(t) * 1.17f), M4::scale({sc, sc, sc})));
            props.push_back({6, tm, 2, procmat::PMAT_TREE_BARK, 0, float(t) * 1.3f});
            props.push_back({7, tm, 3, procmat::PMAT_LEAF_ATLAS, 0, float(t) * 1.7f});
        }
    }

    // Render one full 1920x1080 frame and return GPU timestamp duration in ms
    double render_frame(int bankIdx, const M4& view, const M4& proj, V3 camPos,
                        bool hexEnable, bool liveProcTerrain, bool diagMode = false,
                        uint32_t diagMatIdx = 0, float diagUvScale = 16.0f,
                        std::vector<uint8_t>* outPixels = nullptr) {
        M4 vp = M4::mul(proj, view);
        M4 ivp = M4::invert(vp);
        SceneUBO ubo{};
        std::memcpy(ubo.viewProj, vp.m, sizeof(vp.m));
        std::memcpy(ubo.invViewProj, ivp.m, sizeof(ivp.m));
        ubo.camPos[0] = camPos.x; ubo.camPos[1] = camPos.y; ubo.camPos[2] = camPos.z; ubo.camPos[3] = camPos.y;
        V3 sdir = normv({0.62f, 0.44f, 0.65f});
        if (diagMode) sdir = normv({0.0f, 0.30f, -0.95f}); // Low forward sun for crystal-clear Toksvig specular diagnostic!
        ubo.sunDir[0] = sdir.x; ubo.sunDir[1] = sdir.y; ubo.sunDir[2] = sdir.z; ubo.sunDir[3] = 1.0f;
        ubo.sunCol[0] = 3.2f; ubo.sunCol[1] = 2.95f; ubo.sunCol[2] = 2.55f; ubo.sunCol[3] = 1.0f;
        ubo.modes[0] = bankIdx;
        ubo.modes[1] = hexEnable ? 1 : 0;
        ubo.modes[2] = liveProcTerrain ? 1 : 0;
        ubo.modes[3] = diagMode ? 1 : 0;
        std::memcpy(uboPtr, &ubo, sizeof(ubo));

        VkCommandBuffer cmd = begin_cmd();
        vkCmdResetQueryPool(cmd, tsPool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsPool, 0);

        VkClearValue clr[2]{};
        clr[0].color = {{0.05f, 0.08f, 0.14f, 1.0f}};
        clr[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fb;
        rpbi.renderArea = {{0, 0}, {RENDER_W, RENDER_H}};
        rpbi.clearValueCount = 2; rpbi.pClearValues = clr;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        // 1. Atmospheric sky dome
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeSky);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plSky, 0, 1, &banks[bankIdx].ds, 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        if (diagMode) {
            // Diagnostic showcase ground plane (Naive vs Hex-Tiling / Box vs Toksvig Mip)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeSolid);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plSolid, 0, 1, &banks[bankIdx].ds, 0, nullptr);
            const auto& gm = solidMeshes[8];
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &gm.vb.buf, &off);
            vkCmdBindIndexBuffer(cmd, gm.ib.buf, 0, VK_INDEX_TYPE_UINT32);
            struct SolidPC { float model[16]; uint32_t stype, ma, mb; float p0; } pc{};
            M4 idm = M4::identity();
            std::memcpy(pc.model, idm.m, sizeof(idm.m));
            pc.stype = 4u; pc.ma = diagMatIdx; pc.mb = 0u; pc.p0 = diagUvScale;
            vkCmdPushConstants(cmd, plSolid, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDrawIndexed(cmd, gm.idxCount, 1, 0, 0, 0);
        } else {
            // 2. All 64 resident leaf quadtree terrain tiles
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeTerrain);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plTerrain, 0, 1, &banks[bankIdx].ds, 0, nullptr);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &terrainMesh.vb.buf, &off);
            vkCmdBindIndexBuffer(cmd, terrainMesh.ib.buf, 0, VK_INDEX_TYPE_UINT32);
            const uint32_t baseTileMat = uint32_t(procmat::PMAT_COUNT + 1);
            for (size_t i = 0; i < leafTileIds.size(); ++i) {
                const auto& t = quadtree.tiles[leafTileIds[i]];
                struct TerrainPC { float ox, oz, sz; uint32_t hIdx, mIdx, nF, nE, pad; } pc{};
                pc.ox = t.originX; pc.oz = t.originZ; pc.sz = t.size;
                pc.hIdx = uint32_t(i);
                pc.mIdx = baseTileMat + uint32_t(i);
                pc.nF = quadtree.num_feats();
                pc.nE = quadtree.num_edits();
                vkCmdPushConstants(cmd, plTerrain, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdDrawIndexed(cmd, terrainMesh.idxCount, 1, 0, 0, 0);
            }

            // 3. 3D Destructible Solids & Procedural Trees
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeSolid);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plSolid, 0, 1, &banks[bankIdx].ds, 0, nullptr);
            for (const auto& pr : props) {
                const auto& gm = solidMeshes[pr.meshIdx];
                vkCmdBindVertexBuffers(cmd, 0, 1, &gm.vb.buf, &off);
                vkCmdBindIndexBuffer(cmd, gm.ib.buf, 0, VK_INDEX_TYPE_UINT32);
                struct SolidPC { float model[16]; uint32_t stype, ma, mb; float p0; } pc{};
                std::memcpy(pc.model, pr.model.m, sizeof(pr.model.m));
                pc.stype = pr.solidType; pc.ma = pr.matA; pc.mb = pr.matB; pc.p0 = pr.param0;
                vkCmdPushConstants(cmd, plSolid, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdDrawIndexed(cmd, gm.idxCount, 1, 0, 0, 0);
            }
        }

        vkCmdEndRenderPass(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 1);

        if (outPixels) {
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {RENDER_W, RENDER_H, 1};
            vkCmdCopyImageToBuffer(cmd, rtColor.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, bufReadback.buf, 1, &r);
        }
        end_submit_wait(cmd);

        uint64_t ts[2]{};
        vkGetQueryPoolResults(dev, tsPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        double gpuMs = double(ts[1] - ts[0]) * tsPeriodNs * 1e-6;

        if (outPixels) {
            outPixels->resize(size_t(RENDER_W) * RENDER_H * 4);
            void* p = nullptr;
            VK_CHECK(vkMapMemory(dev, bufReadback.mem, 0, outPixels->size(), 0, &p));
            std::memcpy(outPixels->data(), p, outPixels->size());
            vkUnmapMemory(dev, bufReadback.mem);
        }
        return gpuMs;
    }

    double benchmark_view(int bankIdx, const M4& view, const M4& proj, V3 camPos,
                          bool hexEnable, bool liveProcTerrain, std::vector<uint8_t>* outPixels = nullptr) {
        // Warmup 2 frames
        render_frame(bankIdx, view, proj, camPos, hexEnable, liveProcTerrain);
        render_frame(bankIdx, view, proj, camPos, hexEnable, liveProcTerrain);
        double sum = 0.0;
        for (int i = 0; i < NUM_TIMED_FRAMES; ++i) {
            sum += render_frame(bankIdx, view, proj, camPos, hexEnable, liveProcTerrain,
                                false, 0, 16.0f, (i == NUM_TIMED_FRAMES - 1) ? outPixels : nullptr);
        }
        return sum / NUM_TIMED_FRAMES;
    }

    void destroy() {
        vkDeviceWaitIdle(dev);
        quadtree.destroy();
        matSynth.destroy();
        encoder.destroy();
        for (auto& b : banks) {
            for (auto& t : b.ownedTex) destroy_tex(t);
            destroy_buf(b.bufMats);
        }
        destroy_buf(terrainMesh.vb); destroy_buf(terrainMesh.ib);
        for (auto& gm : solidMeshes) { destroy_buf(gm.vb); destroy_buf(gm.ib); }
        if (uboPtr) vkUnmapMemory(dev, bufSceneUBO.mem);
        destroy_buf(bufSceneUBO); destroy_buf(bufReadback); destroy_buf(bufStage);
        vkDestroyPipeline(dev, pipeSky, nullptr); vkDestroyPipelineLayout(dev, plSky, nullptr);
        vkDestroyPipeline(dev, pipeTerrain, nullptr); vkDestroyPipelineLayout(dev, plTerrain, nullptr);
        vkDestroyPipeline(dev, pipeSolid, nullptr); vkDestroyPipelineLayout(dev, plSolid, nullptr);
        vkDestroyDescriptorPool(dev, descPool, nullptr);
        vkDestroyDescriptorSetLayout(dev, dslScene, nullptr);
        vkDestroyFramebuffer(dev, fb, nullptr);
        vkDestroyRenderPass(dev, rp, nullptr);
        destroy_tex(rtColor); destroy_tex(rtDepth);
        vkDestroySampler(dev, sampAniso16, nullptr);
        vkDestroySampler(dev, sampClampLinear, nullptr);
        vkDestroyQueryPool(dev, tsPool, nullptr);
        vkDestroyFence(dev, fence, nullptr);
        vkDestroyCommandPool(dev, cmdPool, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(inst, nullptr);
    }
};

} // namespace

int main() {
    try {
        PlanetApp app;
        app.init_vulkan();
        std::printf("=========================================================================\n");
        std::printf("  Planetary Procedural Texturing & 3D Destructible Solids Benchmark\n");
        std::printf("  GPU: %s | Resolution: %ux%u | 16x Aniso | Zero-LUT Blue Noise\n",
                    app.gpuName.c_str(), RENDER_W, RENDER_H);
        std::printf("=========================================================================\n\n");

        const double rdLambda = 5e-5; // Balanced adaptive BC7 (~10-12 bpp w/ mips)

        std::printf("[1/5] Baking 8 Procedural PBR Materials (512x512, Zero-Copy GPU -> JTC-Direct-BC7 + Toksvig)...\n");
        double avgMatSynthMs = 0.0, avgMatEncMs = 0.0;
        app.bake_material_palette(rdLambda, avgMatSynthMs, avgMatEncMs);
        std::printf("  -> Palette avg: synth=%.2f ms/mat | JTC-Direct-BC7=%.2f ms/mat | total=%.2f ms/mat\n\n",
                    avgMatSynthMs, avgMatEncMs, avgMatSynthMs + avgMatEncMs);

        std::printf("[2/5] Baking Cascaded 5-Level Planetary Quadtree (64 Leaf Tiles @ 256x256 + 4px Gutter)...\n");
        auto qtStats = app.bake_planet_initial(rdLambda);
        double avgTileH = qtStats.heightMs / std::max(1, qtStats.tilesBaked);
        double avgTileS = qtStats.synthMs  / std::max(1, qtStats.tilesBaked);
        double avgTileE = qtStats.encMs    / std::max(1, qtStats.tilesBaked);
        std::printf("  -> %d leaf tiles baked: height=%.2f ms/tile | synth=%.2f ms/tile | JTC-Direct-BC7=%.2f ms/tile | total=%.2f ms/tile\n",
                    qtStats.tilesBaked, avgTileH, avgTileS, avgTileE, avgTileH + avgTileS + avgTileE);
        std::printf("  -> VRAM Summary (Palette + 64 Terrain Tiles, w/ Full Mips):\n");
        const char* bankNames[3] = {"JTC-Direct-BC7(Adaptive)", "Uncomp-RGBA8", "HW-BC1+BC5+BC1"};
        for (int b = 0; b < 3; ++b) {
            double pMB = double(app.banks[b].paletteVram) / (1024.0 * 1024.0);
            double tMB = double(app.banks[b].terrainVram) / (1024.0 * 1024.0);
            std::printf("     %-25s: Palette = %5.2f MB | Terrain(64 tiles) = %5.2f MB | Total = %5.2f MB\n",
                        bankNames[b], pMB, tMB, pMB + tMB);
        }
        std::printf("\n");

        std::printf("[3/5] Building Procedural 3D Solids (Cut Boulders, Sawn Planks, Split Logs, Trees)...\n");
        app.build_scene_geometry();

        // Query ground elevation near (0, 0) for accurate camera framing
        std::vector<std::vector<float>> leafH(app.quadtree.tiles.size());
        for (int tid : app.leafTileIds)
            if (app.quadtree.tiles[tid].level >= 4) leafH[tid] = app.quadtree.readback_tile_heights(tid);
        float gY = app.quadtree.sample_world_height(0.0f, 0.0f, leafH);
        std::printf("  -> Ground showcase plateau elevation at (0, 0) = %.2f m\n\n", gY);

        struct CamDef { const char* name; V3 eye, target; float zNear, zFar, fovDeg; };
        std::vector<CamDef> cams = {
            {"orbit",         {  580.0f, 1520.0f, 1480.0f}, {-120.0f,   40.0f, -140.0f}, 2.0f, 9000.0f, 48.0f},
            {"descent",       { -190.0f,  345.0f,  340.0f}, {-260.0f,  110.0f, -260.0f}, 1.0f, 6000.0f, 50.0f},
            {"plateau",       {   34.0f, gY + 34.0f, 54.0f}, {  -4.0f, gY + 4.0f, -16.0f}, 0.4f, 4500.0f, 50.0f},
            {"ground_solids", {    0.2f, gY + 2.15f,  6.2f}, {   0.2f, gY + 1.05f,  0.4f}, 0.1f, 3500.0f, 46.0f},
        };

        std::printf("[4/5] Running 1080p Benchmarks (3 Texture Formats + Live-Procedural Compute vs Cache)...\n");
        struct ViewResult {
            std::string name;
            double msUncomp = 0, msBCn = 0, msDirect = 0, msLiveProc = 0;
            double psnrBCn = 0, psnrDirect = 0;
        };
        std::vector<ViewResult> results;
        const float aspect = float(RENDER_W) / float(RENDER_H);

        for (const auto& c : cams) {
            M4 view = M4::lookAt(c.eye, c.target, {0, 1, 0});
            M4 proj = M4::perspectiveVk(c.fovDeg * 3.14159265f / 180.0f, aspect, c.zNear, c.zFar);
            std::vector<uint8_t> pxUncomp, pxBCn, pxDirect;

            ViewResult vr{}; vr.name = c.name;
            vr.msUncomp   = app.benchmark_view(1, view, proj, c.eye, true, false, &pxUncomp);
            vr.msBCn      = app.benchmark_view(2, view, proj, c.eye, true, false, &pxBCn);
            vr.msDirect   = app.benchmark_view(0, view, proj, c.eye, true, false, &pxDirect);
            vr.msLiveProc = app.benchmark_view(0, view, proj, c.eye, true, true,  nullptr);

            vr.psnrBCn    = compute_psnr_rgba(pxUncomp, pxBCn);
            vr.psnrDirect = compute_psnr_rgba(pxUncomp, pxDirect);
            results.push_back(vr);

            write_ppm(std::string("results/planet_") + c.name + "_direct.ppm", RENDER_W, RENDER_H, pxDirect);
            if (std::string(c.name) == "ground_solids" || std::string(c.name) == "plateau") {
                write_ppm(std::string("results/planet_") + c.name + "_uncomp.ppm", RENDER_W, RENDER_H, pxUncomp);
                write_ppm(std::string("results/planet_") + c.name + "_bcn.ppm", RENDER_W, RENDER_H, pxBCn);
            }

            std::printf("  %-14s | Uncomp=%5.2fms | BCn=%5.2fms (%.2fdB) | DirectBC7=%5.2fms (%.2fdB) | LiveProc=%5.2fms (Cache %.2fx faster!)\n",
                        c.name, vr.msUncomp, vr.msBCn, vr.psnrBCn, vr.msDirect, vr.psnrDirect,
                        vr.msLiveProc, vr.msLiveProc / std::max(0.01, vr.msDirect));
        }

        // [5/5] Live Dynamic Edit Benchmark + Diagnostic Side-by-Side Renders!
        std::printf("\n[5/5] Running Live Dynamic Terrain Edit Benchmark & Diagnostic Renders...\n");
        V3 editEye = {46.0f, gY + 34.0f, 18.0f};
        V3 editTgt = {10.0f, gY + 1.0f, -20.0f};
        M4 editView = M4::lookAt(editEye, editTgt, {0, 1, 0});
        M4 editProj = M4::perspectiveVk(48.0f * 3.14159265f / 180.0f, aspect, 0.3f, 4000.0f);

        std::vector<uint8_t> pxPreEdit, pxPostEdit;
        app.render_frame(0, editView, editProj, editEye, true, false, false, 0, 16.0f, &pxPreEdit);
        write_ppm("results/planet_edit_pre.ppm", RENDER_W, RENDER_H, pxPreEdit);

        // Inject fresh meteor impact crater + excavation trench live!
        int marked1 = app.quadtree.add_dynamic_edit({16.0f, -22.0f, 18.0f, 7.2f, 0.96f, 1.0f, 0.0f, planet::EDIT_IMPACT_CRATER});
        int marked2 = app.quadtree.add_dynamic_edit({-10.0f, -18.0f, 10.0f, 3.4f, 0.85f, 0.82f, 0.57f, planet::EDIT_EXCAVATE});
        auto editStats = app.quadtree.bake_dirty_tiles(app.encoder, rdLambda, /*toksvig=*/true, nullptr);
        app.sync_rebaked_tiles_to_bank0();

        app.render_frame(0, editView, editProj, editEye, true, false, false, 0, 16.0f, &pxPostEdit);
        write_ppm("results/planet_edit_post.ppm", RENDER_W, RENDER_H, pxPostEdit);
        std::printf("  -> Dynamic Edit (Crater + Trench): marked=(%d,%d), rebaked=%d leaf tiles in %.2f ms (%.2f ms/tile: H=%.2f, S=%.2f, BC7=%.2f)\n",
                    marked1, marked2, editStats.tilesBaked, editStats.totalMs,
                    editStats.totalMs / std::max(1, editStats.tilesBaked),
                    editStats.heightMs / std::max(1, editStats.tilesBaked),
                    editStats.synthMs  / std::max(1, editStats.tilesBaked),
                    editStats.encMs    / std::max(1, editStats.tilesBaked));

        // Diagnostic 1: Naive Tiling vs. Latent-Space Variance-Preserving Hex-Tiling (on Granite/Basalt plane)
        {
            V3 dEye = {0.0f, 5.4f, 14.5f};
            V3 dTgt = {0.0f, 0.0f, -8.0f};
            M4 dv = M4::lookAt(dEye, dTgt, {0, 1, 0});
            M4 dp = M4::perspectiveVk(46.0f * 3.14159265f / 180.0f, aspect, 0.1f, 300.0f);
            std::vector<uint8_t> pxNaive, pxHex;
            app.render_frame(0, dv, dp, dEye, /*hex=*/false, false, true, procmat::PMAT_MOSS_LICHEN, 16.0f, &pxNaive);
            app.render_frame(0, dv, dp, dEye, /*hex=*/true,  false, true, procmat::PMAT_MOSS_LICHEN, 16.0f, &pxHex);
            write_ppm("results/planet_diag_naive.ppm", RENDER_W, RENDER_H, pxNaive);
            write_ppm("results/planet_diag_hex.ppm",   RENDER_W, RENDER_H, pxHex);
        }

        // Diagnostic 2: Naive Box Mipmap (slot 8) vs. Toksvig Normal-to-Roughness Mipmap (slot 0) at grazing sunlit angle!
        {
            V3 dEye = {0.0f, 1.25f, 13.5f};
            V3 dTgt = {0.0f, 0.0f, -18.0f};
            M4 dv = M4::lookAt(dEye, dTgt, {0, 1, 0});
            M4 dp = M4::perspectiveVk(38.0f * 3.14159265f / 180.0f, aspect, 0.1f, 300.0f);
            std::vector<uint8_t> pxBox, pxTok;
            app.render_frame(0, dv, dp, dEye, /*hex=*/true, false, true, uint32_t(procmat::PMAT_COUNT), 28.0f, &pxBox);
            app.render_frame(0, dv, dp, dEye, /*hex=*/true, false, true, uint32_t(procmat::PMAT_GRANITE_GRAIN), 28.0f, &pxTok);
            write_ppm("results/planet_diag_mip_box.ppm",     RENDER_W, RENDER_H, pxBox);
            write_ppm("results/planet_diag_mip_toksvig.ppm", RENDER_W, RENDER_H, pxTok);
        }

        // Write comprehensive CSV summary
        {
            std::ofstream csv("results/planet_summary.csv");
            csv << "section,name,val1,val2,val3,val4,val5,val6\n";
            csv << std::fixed << std::setprecision(4);
            csv << "bake,palette_512x512," << avgMatSynthMs << "," << avgMatEncMs << "," << (avgMatSynthMs + avgMatEncMs) << ",0,0,0\n";
            csv << "bake,terrain_tile_256x256," << avgTileH << "," << avgTileS << "," << avgTileE << "," << (avgTileH + avgTileS + avgTileE) << "," << qtStats.tilesBaked << ",0\n";
            csv << "bake,dynamic_edit_rebake," << editStats.heightMs << "," << editStats.synthMs << "," << editStats.encMs << "," << editStats.totalMs << "," << editStats.tilesBaked << "," << (editStats.totalMs / std::max(1, editStats.tilesBaked)) << "\n";
            for (int b = 0; b < 3; ++b) {
                double pMB = double(app.banks[b].paletteVram) / (1024.0 * 1024.0);
                double tMB = double(app.banks[b].terrainVram) / (1024.0 * 1024.0);
                csv << "vram," << bankNames[b] << "," << pMB << "," << tMB << "," << (pMB + tMB) << ",0,0,0\n";
            }
            for (const auto& vr : results) {
                csv << "view," << vr.name << "," << vr.msUncomp << "," << vr.msBCn << "," << vr.msDirect
                    << "," << vr.msLiveProc << "," << vr.psnrBCn << "," << vr.psnrDirect << "\n";
            }
        }

        // =====================================================================
        // [6/6] 60-Frame Real-Time Pacing Benchmark:
        //       Synchronous BC7 Baking vs. Uncompressed Pool + Opportunistic
        //       Idle-Budget BC7 Compaction (Target: 16.67 ms / 60 FPS)
        // =====================================================================
        std::printf("\n[6/6] Running 60-Frame Pacing Benchmark (Sync BC7 vs. Opportunistic Deferred Compaction)...\n");
        constexpr int N_FRAMES = 60;
        constexpr double TARGET_FRAME_MS = 16.67;
        const double palMB = double(app.banks[0].paletteVram) / (1024.0 * 1024.0);

        // Deterministic 60-frame camera path:
        //   0..15:  Rapid descent with 4-tile quadtree split bursts (on frames 2, 6, 10, 14)
        //   16..37: Ground-level live sculpting right by the solids clearing (~9-11 ms render load!)
        //   38..59: Calm exploration glide as opportunistic compactor drains raw slots to 0!
        auto frame_cam = [&](int f, V3& outEye, M4& outView, M4& outProj) {
            if (f < 16) {
                float t = float(f) / 15.0f;
                outEye = {120.0f * (1 - t) + 1.5f * t, (gY + 260.0f) * (1 - t) + (gY + 4.2f) * t, 220.0f * (1 - t) + 8.5f * t};
                V3 tgt = {-40.0f * (1 - t) + 4.0f * t, gY + 10.0f * (1 - t) + 1.2f * t, -80.0f * (1 - t) - 10.0f * t};
                outView = M4::lookAt(outEye, tgt, {0, 1, 0});
                outProj = M4::perspectiveVk(48.0f * 3.14159265f / 180.0f, aspect, 0.2f, 5000.0f);
            } else if (f <= 37) {
                float u = float(f - 16) / 21.0f;
                outEye = {0.4f + 3.5f * std::sin(u * 1.4f), gY + 3.6f, 7.6f - 1.2f * std::cos(u * 1.4f)};
                V3 tgt = {2.5f, gY + 0.8f, -12.0f};
                outView = M4::lookAt(outEye, tgt, {0, 1, 0});
                outProj = M4::perspectiveVk(46.0f * 3.14159265f / 180.0f, aspect, 0.15f, 3500.0f);
            } else {
                float u = float(f - 38) / 21.0f;
                outEye = {3.8f + 36.0f * u, gY + 3.6f + 26.0f * u, 7.5f + 16.0f * u};
                V3 tgt = {8.0f, gY + 1.0f, -18.0f};
                outView = M4::lookAt(outEye, tgt, {0, 1, 0});
                outProj = M4::perspectiveVk(48.0f * 3.14159265f / 180.0f, aspect, 0.2f, 4000.0f);
            }
        };

        // Select 16 leaf tiles to simulate 4-tile quadtree split bursts on frames 2, 6, 10, 14
        std::vector<int> streamOrder;
        for (int tid : app.leafTileIds)
            if (app.quadtree.tiles[tid].level >= 4) streamOrder.push_back(tid);
        if (streamOrder.size() < 16) {
            for (int tid : app.leafTileIds)
                if (app.quadtree.tiles[tid].level == 3 && streamOrder.size() < 16) streamOrder.push_back(tid);
        }
        auto trigger_stream_burst = [&](int f) {
            if (f == 2 || f == 6 || f == 10 || f == 14) {
                int base = ((f - 2) / 4) * 4;
                for (int k = 0; k < 4; ++k)
                    if (base + k < int(streamOrder.size()))
                        app.quadtree.mark_tile_dirty(streamOrder[base + k]);
            }
        };

        // Scripted live digging edits on even frames 16, 18, ..., 36 (11 continuous sculpting strokes!)
        auto frame_edit = [&](int f, planet::DynamicEditGPU& outE) -> bool {
            if (f < 16 || f > 36 || (f % 2) != 0) return false;
            int k = (f - 16) / 2;
            float a = float(k) * 0.58f;
            outE = {10.0f + 12.0f * std::cos(a), -20.0f + 10.0f * std::sin(a),
                    7.5f + float(k % 3) * 1.5f, 3.2f, 0.88f, std::cos(a), std::sin(a),
                    (k % 3 == 0) ? planet::EDIT_IMPACT_CRATER : planet::EDIT_EXCAVATE};
            return true;
        };

        struct FrameTelemetry {
            const char* phase = "";
            double syncRenderMs = 0, syncBakeMs = 0, syncTotalMs = 0, syncVramMB = 0;
            int syncEncodes = 0;
            double optRenderMs = 0, optSynthMs = 0, optCompactMs = 0, optTotalMs = 0, optVramMB = 0;
            int rawSlotsUsed = 0, optCompacted = 0, optCoalesced = 0;
        };
        std::vector<FrameTelemetry> pacing(N_FRAMES);

        // --- Pass A: Synchronous BC7 Baking ---
        app.quadtree.clear_dynamic_edits_and_mark_all_clean_bc7();
        app.quadtree.bake_dirty_tiles(app.encoder, rdLambda, true, nullptr);
        app.sync_rebaked_tiles_to_bank0();

        int totalSyncEncodes = 0, syncOverBudget = 0;
        double syncMaxMs = 0.0;
        std::vector<uint8_t> pxSyncEnd;
        for (int f = 0; f < N_FRAMES; ++f) {
            pacing[f].phase = (f < 16) ? "stream" : ((f <= 37) ? "digging" : "idle");
            trigger_stream_burst(f);
            planet::DynamicEditGPU de{};
            if (frame_edit(f, de)) app.quadtree.add_dynamic_edit(de);

            auto bs = app.quadtree.bake_dirty_tiles(app.encoder, rdLambda, true, nullptr);
            if (bs.tilesBaked > 0) app.sync_rebaked_tiles_to_bank0();

            V3 eye; M4 view, proj;
            frame_cam(f, eye, view, proj);
            double rMs = app.render_frame(0, view, proj, eye, true, false, false, 0, 16.0f,
                                          (f == N_FRAMES - 1) ? &pxSyncEnd : nullptr);

            pacing[f].syncRenderMs = rMs;
            pacing[f].syncBakeMs   = bs.totalMs;
            pacing[f].syncTotalMs  = rMs + bs.totalMs;
            pacing[f].syncVramMB   = palMB + double(app.quadtree.active_terrain_vram_bytes()) / (1024.0 * 1024.0);
            pacing[f].syncEncodes  = bs.tilesBaked;
            totalSyncEncodes += bs.tilesBaked;
            syncMaxMs = std::max(syncMaxMs, pacing[f].syncTotalMs);
            if (pacing[f].syncTotalMs > TARGET_FRAME_MS) ++syncOverBudget;
        }

        // --- Pass B: Dynamic VRAM-Driven Uncompressed Pool + Opportunistic Idle-Budget BC7 Compaction ---
        app.quadtree.clear_dynamic_edits_and_mark_all_clean_bc7();
        app.quadtree.bake_dirty_tiles(app.encoder, rdLambda, true, nullptr);
        app.sync_rebaked_tiles_to_bank0();
        app.quadtree.reclaim_free_raw_slots(0);

        auto vbStart = app.quadtree.query_vram_budget();
        int totalOptEncodes = 0, totalCoalesced = 0, optOverBudget = 0, peakRawSlots = 0;
        double optMaxMs = 0.0, peakOptVramMB = 0.0;
        std::vector<uint8_t> pxOptEnd;
        for (int f = 0; f < N_FRAMES; ++f) {
            trigger_stream_burst(f);
            planet::DynamicEditGPU de{};
            if (frame_edit(f, de)) app.quadtree.add_dynamic_edit(de);

            // Fast sub-ms uncompressed bake into dynamic VRAM-driven pool (NO arbitrary slot cap!)
            auto us = app.quadtree.bake_dirty_tiles_uncompressed(app.encoder, rdLambda, uint64_t(f), true);
            if (us.tilesBaked > 0 || us.forcedEvictions > 0) app.sync_rebaked_tiles_to_bank0();

            V3 eye; M4 view, proj;
            frame_cam(f, eye, view, proj);
            double rMs = app.render_frame(0, view, proj, eye, true, false, false, 0, 16.0f,
                                          (f == N_FRAMES - 1) ? &pxOptEnd : nullptr);

            // Spend ONLY genuine spare frame-time headroom on background BC7 compaction
            // (skip compaction on active burst/edit frames unless actual GPU VRAM is pressured!)
            planet::CompactStats cs{};
            double spareMs = std::max(0.0, TARGET_FRAME_MS - (rMs + us.totalMs) - 1.5);
            bool vramPressured = app.quadtree.is_vram_pressured();
            if (us.tilesBaked == 0 || vramPressured) {
                cs = app.quadtree.compact_opportunistic(app.encoder, rdLambda, spareMs,
                                                        uint64_t(f), /*cooldownFrames=*/4, true,
                                                        /*maxTiles=*/(spareMs > 8.5 ? 2 : 1));
                if (cs.tilesCompacted > 0) {
                    app.sync_rebaked_tiles_to_bank0();
                    // Reclaim raw VRAM back to GPU driver once descriptors point to BC7
                    app.quadtree.reclaim_free_raw_slots(app.quadtree.active_raw_slots() == 0 ? 0 : 2);
                }
            }

            double totMs = rMs + us.totalMs + cs.compactMs;
            double vMB = palMB + double(app.quadtree.active_terrain_vram_bytes()) / (1024.0 * 1024.0);
            int rSlots = app.quadtree.active_raw_slots();

            pacing[f].optRenderMs  = rMs;
            pacing[f].optSynthMs   = us.totalMs;
            pacing[f].optCompactMs = cs.compactMs;
            pacing[f].optTotalMs   = totMs;
            pacing[f].optVramMB    = vMB;
            pacing[f].rawSlotsUsed = rSlots;
            pacing[f].optCompacted = cs.tilesCompacted + us.forcedEvictions;
            pacing[f].optCoalesced = us.coalescedHot;

            totalOptEncodes += pacing[f].optCompacted;
            totalCoalesced  += us.coalescedHot;
            peakRawSlots     = std::max(peakRawSlots, rSlots);
            peakOptVramMB    = std::max(peakOptVramMB, vMB);
            optMaxMs         = std::max(optMaxMs, totMs);
            if (totMs > TARGET_FRAME_MS) ++optOverBudget;
        }

        double endPsnr = compute_psnr_rgba(pxSyncEnd, pxOptEnd);
        double endVramMB = pacing.back().optVramMB;
        std::printf("  -> Live GPU VRAM Budget (%s): %.0f MB free / %.0f MB total (safety reserve %.0f MB — no arbitrary slot cap!)\n",
                    vbStart.hasMemoryBudgetExt ? "VK_EXT_memory_budget" : "device-local heap",
                    double(vbStart.freeBytes) / (1024.0 * 1024.0),
                    double(vbStart.budgetBytes) / (1024.0 * 1024.0),
                    double(vbStart.reserveBytes) / (1024.0 * 1024.0));
        std::printf("  -> Sync BC7 Baking:          max=%5.2f ms | >16.67ms frames=%2d/%d | BC7 encodes=%2d | steady VRAM=%.2f MB\n",
                    syncMaxMs, syncOverBudget, N_FRAMES, totalSyncEncodes, pacing.back().syncVramMB);
        std::printf("  -> Opportunistic Deferred:   max=%5.2f ms | >16.67ms frames=%2d/%d | BC7 encodes=%2d (saved %d coalesced!) | peak=%d raw (%.2f MB) -> final=%.2f MB (%d raw, %d alloc)\n",
                    optMaxMs, optOverBudget, N_FRAMES, totalOptEncodes, totalCoalesced,
                    peakRawSlots, peakOptVramMB, endVramMB, pacing.back().rawSlotsUsed,
                    app.quadtree.allocated_raw_slots());
        std::printf("  -> End-of-sequence visual parity (Opportunistic vs Sync): %.2f dB PSNR\n", endPsnr);

        {
            std::ofstream pcsv("results/planet_pacing.csv");
            pcsv << "frame,phase,sync_render_ms,sync_bake_ms,sync_total_ms,sync_vram_mb,sync_encodes,"
                 << "opt_render_ms,opt_synth_ms,opt_compact_ms,opt_total_ms,opt_vram_mb,raw_slots,opt_compacted,opt_coalesced\n";
            pcsv << std::fixed << std::setprecision(4);
            for (int f = 0; f < N_FRAMES; ++f) {
                const auto& p = pacing[f];
                pcsv << f << "," << p.phase << ","
                     << p.syncRenderMs << "," << p.syncBakeMs << "," << p.syncTotalMs << "," << p.syncVramMB << "," << p.syncEncodes << ","
                     << p.optRenderMs << "," << p.optSynthMs << "," << p.optCompactMs << "," << p.optTotalMs << "," << p.optVramMB << ","
                     << p.rawSlotsUsed << "," << p.optCompacted << "," << p.optCoalesced << "\n";
            }
        }

        std::printf("\nAll renders, results/planet_summary.csv & results/planet_pacing.csv written successfully!\n");
        app.destroy();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
