#pragma once

// ---------------------------------------------------------------------------
// NNTC (richgel999/nntc) Scene Encoder / Disk-Cache Loader for 3D Scenes
// Encodes visible textured materials using /tmp/nntc/build/nntc_encode
// (c0=2, c1=4, BC5 + 1/4x RGBA8 = 13.34 bpp) with 4x parallel workers and
// persistent caching in /tmp/nntc_scene_cache/<scene>/!
// ---------------------------------------------------------------------------

#include "pbr_gen.hpp"
#include "/tmp/nntc/shared/dds.h"
#include "/tmp/nntc/shared/nntc_json.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace jtc {

struct alignas(16) NntcMatGPU {
    float lo0[4];       // .xy = lo for z0[0..1]
    float hi0[4];       // .xy = hi for z0[0..1]
    float lo1[4];       // .xyzw = lo for z1[0..3]
    float hi1[4];       // .xyzw = hi for z1[0..3]
    float W[36][4];     // 9 outputs x 4 vec4s (14 features per row: z1(4), z0(2), z0*z1(8))
    float bias[3][4];   // 9 biases packed in 3 vec4s (0..3, 4..7, 8)
};

struct NntcSceneMatEncoded {
    NntcMatGPU gpu{};
    uint32_t w0 = 0, h0 = 0;
    uint32_t w1 = 0, h1 = 0;
    VkFormat fmt0 = VK_FORMAT_BC5_UNORM_BLOCK;
    VkFormat fmt1 = VK_FORMAT_R8G8B8A8_UNORM;
    std::vector<std::vector<uint8_t>> mips0;
    std::vector<std::vector<uint8_t>> mips1;
    uint64_t total_bytes = 0;
    bool ran_solver = false;
};

inline VkFormat nntc_dxgi_to_vk(int dxgi) {
    switch (dxgi) {
        case 61: return VK_FORMAT_R8_UNORM;
        case 49: return VK_FORMAT_R8G8_UNORM;
        case 28: return VK_FORMAT_R8G8B8A8_UNORM;
        case 80: return VK_FORMAT_BC4_UNORM_BLOCK;
        case 83: return VK_FORMAT_BC5_UNORM_BLOCK;
        default: return VK_FORMAT_R8G8B8A8_UNORM;
    }
}

inline void nntc_write_ppm_rgb(const std::string& path, int w, int h, const std::vector<uint8_t>& rgb) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
}

inline bool nntc_parse_cached_asset(const std::string& jsonPath, NntcSceneMatEncoded& out) {
    std::string txt = dds_read_file(jsonPath);
    if (txt.empty()) return false;
    JParser parser(txt);
    JVal root = parser.parse();
    if (!parser.ok) return false;

    std::string dir = ".";
    auto sl = jsonPath.find_last_of("/\\");
    if (sl != std::string::npos) dir = jsonPath.substr(0, sl);

    const JVal* texs = root.get("textures");
    const JVal* dec = root.get("decoder");
    if (!texs || texs->arr.size() < 2 || !dec) return false;
    const JVal* lv0 = &texs->arr[0];
    const JVal* lv1 = &texs->arr[1];

    std::memset(&out.gpu, 0, sizeof(out.gpu));
    auto readArr4 = [](const JVal* a, float dst[4]) {
        if (!a) return;
        for (size_t i = 0; i < std::min<size_t>(4, a->arr.size()); ++i) dst[i] = float(a->arr[i].num);
    };
    if (const JVal* dq0 = lv0->get("dequantise")) {
        readArr4(dq0->get("lo"), out.gpu.lo0);
        readArr4(dq0->get("hi"), out.gpu.hi0);
    }
    if (const JVal* dq1 = lv1->get("dequantise")) {
        readArr4(dq1->get("lo"), out.gpu.lo1);
        readArr4(dq1->get("hi"), out.gpu.hi1);
    }

    if (const JVal* layers = dec->get("layers")) {
        if (!layers->arr.empty()) {
            const JVal& L0 = layers->arr[0];
            int rows = int(L0.number("rows"));
            int cols = int(L0.number("cols"));
            if (const JVal* W = L0.get("weights")) {
                for (int r = 0; r < std::min(9, rows); ++r) {
                    for (int c = 0; c < std::min(14, cols); ++c) {
                        size_t idx = size_t(r) * cols + c;
                        if (idx < W->arr.size()) {
                            out.gpu.W[r * 4 + (c >> 2)][c & 3] = float(W->arr[idx].num);
                        }
                    }
                }
            }
            if (const JVal* B = L0.get("bias")) {
                for (int r = 0; r < std::min<int>(9, int(B->arr.size())); ++r) {
                    out.gpu.bias[r >> 2][r & 3] = float(B->arr[r].num);
                }
            }
        }
    }

    std::string f0 = dir + "/" + lv0->string("file");
    std::string f1 = dir + "/" + lv1->string("file");
    DdsImage d0, d1;
    if (!dds_read(f0, d0) || !dds_read(f1, d1)) return false;

    out.w0 = uint32_t(d0.W); out.h0 = uint32_t(d0.H);
    out.w1 = uint32_t(d1.W); out.h1 = uint32_t(d1.H);
    out.fmt0 = nntc_dxgi_to_vk(d0.dxgi);
    out.fmt1 = nntc_dxgi_to_vk(d1.dxgi);
    out.mips0.resize(d0.mips);
    out.mips1.resize(d1.mips);
    out.total_bytes = sizeof(NntcMatGPU);
    for (int m = 0; m < d0.mips; ++m) {
        out.mips0[m].assign(d0.bytes.begin() + d0.levels[m].offset,
                            d0.bytes.begin() + d0.levels[m].offset + d0.levels[m].size);
        out.total_bytes += out.mips0[m].size();
    }
    for (int m = 0; m < d1.mips; ++m) {
        out.mips1[m].assign(d1.bytes.begin() + d1.levels[m].offset,
                            d1.bytes.begin() + d1.levels[m].offset + d1.levels[m].size);
        out.total_bytes += out.mips1[m].size();
    }
    return true;
}

inline void nntc_make_constant_asset(const PBRTexture& pbr, NntcSceneMatEncoded& out) {
    std::memset(&out.gpu, 0, sizeof(out.gpu));
    const size_t n = size_t(pbr.width) * pbr.height;
    double mean[7]{};
    for (size_t i = 0; i < n; ++i) {
        mean[0] += pbr.ch[0][i]; mean[1] += pbr.ch[1][i]; mean[2] += pbr.ch[2][i];
        mean[3] += pbr.ch[3][i] * 0.5 + 0.5;
        mean[4] += pbr.ch[4][i] * 0.5 + 0.5;
        mean[5] += pbr.ch[5][i];
        mean[6] += pbr.ch[6][i];
    }
    for (int c = 0; c < 7; ++c) mean[c] /= double(std::max<size_t>(1, n));
    float nx = float(mean[3] * 2.0 - 1.0), ny = float(mean[4] * 2.0 - 1.0);
    float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny)) * 0.5f + 0.5f;

    out.gpu.bias[0][0] = float(mean[0]);
    out.gpu.bias[0][1] = float(mean[1]);
    out.gpu.bias[0][2] = float(mean[2]);
    out.gpu.bias[0][3] = float(mean[3]);
    out.gpu.bias[1][0] = float(mean[4]);
    out.gpu.bias[1][1] = nz;
    out.gpu.bias[1][2] = 1.0f;
    out.gpu.bias[1][3] = float(mean[5]);
    out.gpu.bias[2][0] = float(mean[6]);

    // Allocate exact NNTC c0=2 (BC5 @ 1x) + c1=4 (RGBA8 @ 1/4x) mip chain so VRAM accounting is 100% exact!
    out.w0 = uint32_t(pbr.width);
    out.h0 = uint32_t(pbr.height);
    out.w1 = std::max(1u, out.w0 / 4u);
    out.h1 = std::max(1u, out.h0 / 4u);
    out.fmt0 = VK_FORMAT_BC5_UNORM_BLOCK;
    out.fmt1 = VK_FORMAT_R8G8B8A8_UNORM;

    out.mips0.clear(); out.mips1.clear();
    out.total_bytes = sizeof(NntcMatGPU);
    uint32_t cw0 = out.w0, ch0 = out.h0, cw1 = out.w1, ch1 = out.h1;
    while (true) {
        size_t sz0 = size_t((cw0 + 3) / 4) * ((ch0 + 3) / 4) * 16;
        size_t sz1 = size_t(cw1) * ch1 * 4;
        out.mips0.emplace_back(sz0, 0);
        out.mips1.emplace_back(sz1, 0);
        out.total_bytes += sz0 + sz1;
        if (cw0 <= 8 || ch0 <= 8 || (cw1 == 1 && ch1 == 1)) break;
        cw0 = std::max(1u, cw0 >> 1); ch0 = std::max(1u, ch0 >> 1);
        cw1 = std::max(1u, cw1 >> 1); ch1 = std::max(1u, ch1 >> 1);
    }
    out.ran_solver = false;
}

inline bool nntc_is_uniform_pbr(const PBRTexture& pbr) {
    const size_t n = size_t(pbr.width) * pbr.height;
    if (n <= 1) return true;
    for (int c = 0; c < 7; ++c) {
        float mn = pbr.ch[c][0], mx = pbr.ch[c][0];
        for (size_t i = 1; i < n; ++i) {
            float v = pbr.ch[c][i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (mx - mn > (1.5f / 255.0f)) return false;
    }
    return true;
}

inline std::vector<NntcSceneMatEncoded> encode_scene_nntc(const std::string& sceneName,
                                                          const std::vector<const PBRTexture*>& mats,
                                                          const std::vector<uint8_t>& matVisible,
                                                          bool defaultPreset = false) {
    const uint32_t numMats = uint32_t(mats.size());
    std::vector<NntcSceneMatEncoded> out(numMats);
    std::string cacheDir = "/tmp/nntc_scene_cache/" + sceneName + (defaultPreset ? "_default" : "");
    std::filesystem::create_directories(cacheDir);

    std::vector<uint32_t> todo;
    uint32_t nCached = 0, nConst = 0, nOffscreen = 0;

    for (uint32_t mi = 0; mi < numMats; ++mi) {
        const PBRTexture& p = *mats[mi];
        if (!matVisible.empty() && !matVisible[mi]) {
            nntc_make_constant_asset(p, out[mi]);
            ++nOffscreen;
            continue;
        }
        if (p.width < 16 || p.height < 16 || nntc_is_uniform_pbr(p)) {
            nntc_make_constant_asset(p, out[mi]);
            ++nConst;
            continue;
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "mat_%03u", mi);
        std::string jsonPath = cacheDir + "/" + buf + "_nntc.json";
        if (std::filesystem::exists(jsonPath) && nntc_parse_cached_asset(jsonPath, out[mi])) {
            out[mi].ran_solver = true;
            ++nCached;
            continue;
        }
        todo.push_back(mi);
    }

    std::cout << "    NNTC scene prep: " << todo.size() << " to encode, " << nCached
              << " cached, " << nConst << " uniform/tiny, " << nOffscreen << " offscreen\n" << std::flush;

    if (!todo.empty()) {
        // Detect if nntc_encode has working CUDA support on this GPU (1 GPU worker avoids 4GB VRAM contention)
        bool useCuda = (std::system("/tmp/nntc/build/nntc_encode --help-advanced 2>&1 | grep -q -- --backend") == 0)
                    && (std::system("nvidia-smi >/dev/null 2>&1") == 0);
        std::atomic<size_t> nextIdx{0};
        std::atomic<size_t> doneCnt{0};
        const int nWorkers = useCuda ? 1 : std::min<int>(4, int(todo.size()));
        const int threadsPerWorker = std::max(1, int(std::thread::hardware_concurrency()) / nWorkers);
        std::vector<std::thread> workers;

        const auto tBatch0 = std::chrono::steady_clock::now();
        for (int w = 0; w < nWorkers; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t k = nextIdx.fetch_add(1);
                    if (k >= todo.size()) break;
                    uint32_t mi = todo[k];
                    const PBRTexture& p = *mats[mi];
                    const int W = p.width, H = p.height;
                    const size_t n = size_t(W) * H;

                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "mat_%03u", mi);
                    std::string prefix = cacheDir + "/" + buf;
                    std::string fAlb = prefix + "_alb.ppm";
                    std::string fNrm = prefix + "_nrm.ppm";
                    std::string fOrm = prefix + "_orm.ppm";

                    std::vector<uint8_t> alb(n * 3), nrm(n * 3), orm(n * 3);
                    for (size_t i = 0; i < n; ++i) {
                        alb[i * 3 + 0] = uint8_t(std::clamp(int(std::lround(p.ch[0][i] * 255.0f)), 0, 255));
                        alb[i * 3 + 1] = uint8_t(std::clamp(int(std::lround(p.ch[1][i] * 255.0f)), 0, 255));
                        alb[i * 3 + 2] = uint8_t(std::clamp(int(std::lround(p.ch[2][i] * 255.0f)), 0, 255));
                        float nx = std::clamp(p.ch[3][i], -1.0f, 1.0f);
                        float ny = std::clamp(p.ch[4][i], -1.0f, 1.0f);
                        float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
                        nrm[i * 3 + 0] = uint8_t(std::clamp(int(std::lround((nx * 0.5f + 0.5f) * 255.0f)), 0, 255));
                        nrm[i * 3 + 1] = uint8_t(std::clamp(int(std::lround((ny * 0.5f + 0.5f) * 255.0f)), 0, 255));
                        nrm[i * 3 + 2] = uint8_t(std::clamp(int(std::lround((nz * 0.5f + 0.5f) * 255.0f)), 0, 255));
                        orm[i * 3 + 0] = 255;
                        orm[i * 3 + 1] = uint8_t(std::clamp(int(std::lround(p.ch[5][i] * 255.0f)), 0, 255));
                        orm[i * 3 + 2] = uint8_t(std::clamp(int(std::lround(p.ch[6][i] * 255.0f)), 0, 255));
                    }
                    nntc_write_ppm_rgb(fAlb, W, H, alb);
                    nntc_write_ppm_rgb(fNrm, W, H, nrm);
                    nntc_write_ppm_rgb(fOrm, W, H, orm);

                    std::string presetArgs = defaultPreset ? "" : " --rounds 8 --k 0 --bc-refine 1 --bc-outer 1";
                    std::string cmd = "/tmp/nntc/build/nntc_encode " + fAlb + " " + fNrm + " " + fOrm
                        + " -o " + prefix + "_nntc.json --c0 2 --c1 4" + presetArgs
                        + (useCuda ? " --backend cuda" : (" --backend cpu -j " + std::to_string(threadsPerWorker)))
                        + " --quiet";
                    int rc = std::system(cmd.c_str());
                    std::filesystem::remove(fAlb);
                    std::filesystem::remove(fNrm);
                    std::filesystem::remove(fOrm);

                    std::string jsonPath = prefix + "_nntc.json";
                    if (rc != 0 || !nntc_parse_cached_asset(jsonPath, out[mi])) {
                        nntc_make_constant_asset(p, out[mi]);
                    } else {
                        out[mi].ran_solver = true;
                    }
                    size_t d = doneCnt.fetch_add(1) + 1;
                    if (defaultPreset || d % 5 == 0 || d == todo.size()) {
                        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tBatch0).count();
                        std::printf("      NNTC%s encoded %zu / %zu visible materials (%.1fs elapsed, %dx%d, %s)...\n",
                                    defaultPreset ? "-Default" : "", d, todo.size(), el, W, H, useCuda ? "CUDA" : "CPU");
                        std::fflush(stdout);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
    }
    return out;
}

} // namespace jtc
