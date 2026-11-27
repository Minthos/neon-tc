#include "bcn_ref.hpp"
#include "jtc_cpu.hpp"
#include "pbr_gen.hpp"
#include "vk_bench.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace jtc;

int main(int argc, char** argv) {
    bool skip_gpu = false;
    bool gpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--cpu-only") skip_gpu = true;
        if (std::string(argv[i]) == "--gpu-only") gpu_only = true;
    }

    std::cout << "====================================================================\n";
    std::cout << "  JTC (Joint Transform Compression) - Procedural 8-ch PBR Benchmark\n";
    std::cout << "====================================================================\n\n";

    std::vector<MaterialType> mats = {
        MaterialType::BrickWall,
        MaterialType::BrushedMetalPanel,
        MaterialType::MossyCobblestone,
        MaterialType::WoodPlanks
    };

    std::cout << "[1/3] Generating 4 procedural 1024x1024 8-channel PBR materials...\n";
    std::vector<PBRTexture> textures;
    for (auto mt : mats) {
        auto t0 = std::chrono::steady_clock::now();
        textures.push_back(generate_procedural_pbr(mt, 1024, 1024));
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "  - " << std::left << std::setw(14) << textures.back().name
                  << " (1024x1024 x 8ch) generated in " << std::fixed << std::setprecision(1) << ms << " ms\n";

        // Print KLT eigenvalue energy capture for insight!
        KLTTransform klt = fit_klt(textures.back(), 8, true);
        double tot = 0.0;
        for (int c = 0; c < 8; ++c) tot += klt.eigenvalues[c];
        double cum = 0.0;
        std::cout << "      KLT energy captured: ";
        for (int c = 0; c < 8; ++c) {
            cum += klt.eigenvalues[c];
            if (c == 1 || c == 3 || c == 5 || c == 7) {
                std::cout << (c + 1) << "ch=" << std::setprecision(1) << (100.0 * cum / tot) << "%  ";
            }
        }
        std::cout << "\n";
    }

    if (!gpu_only) {
    std::cout << "\n[2/3] Running Rate-Distortion, Ablation & BCn Baseline Benchmarks...\n";
    std::ofstream rd_csv("results/rd_curves.csv");
    rd_csv << "material,method,param,total_bpp,payload_bpp,dir_bpp,base_mip_bpp,"
           << "albedo_psnr,normal_psnr,normal_deg_mean,normal_deg_p95,orm_psnr,lit_pbr_psnr,all_psnr\n";

    auto log_row = [&](const std::string& mat, const std::string& method, double param,
                       double tot_bpp, double pay_bpp, double dir_bpp, double base_bpp,
                       const QualityMetrics& qm) {
        rd_csv << mat << "," << method << "," << std::fixed << std::setprecision(4) << param << ","
               << tot_bpp << "," << pay_bpp << "," << dir_bpp << "," << base_bpp << ","
               << qm.albedo_psnr << "," << qm.normal_psnr << "," << qm.normal_deg_mean << ","
               << qm.normal_deg_p95 << "," << qm.orm_psnr << "," << qm.lit_pbr_psnr << ","
               << qm.all_psnr << "\n";
    };

    const std::vector<float> q_sweep = {0.14f, 0.09f, 0.06f, 0.04f, 0.025f, 0.015f};
    const std::vector<int> fixed_k_sweep = {2, 4, 6, 10, 16, 24};

    for (size_t mi = 0; mi < textures.size(); ++mi) {
        const auto& tex = textures[mi];
        std::cout << "\n  Material: " << tex.name << "\n";
        std::cout << "  -----------------------------------------------------------------------------------------\n";
        std::cout << "  Method              TotalBPP  PayBPP  AlbPSNR  NrmDeg  ORM_PSNR  LitPSNR  AllPSNR\n";
        std::cout << "  -----------------------------------------------------------------------------------------\n";

        // Hardware BCn baselines
        BCnEncoded bcn = compress_bcn_baselines(tex);
        QualityMetrics qm_bc151 = evaluate_quality(tex, bcn.decoded_bc1_bc5_bc1);
        QualityMetrics qm_bc4 = evaluate_quality(tex, bcn.decoded_bc4_all);
        // BC1(4) + BC5(8) + BC1(4) = 16 bpp raw -> 21.333 bpp with full mip chain
        log_row(tex.name, "BC1+BC5+BC1", 0, 21.3333, 21.3333, 0, 0, qm_bc151);
        // BC4 x 8 = 32 bpp raw -> 42.667 bpp with full mip chain (proxy upper bound for BC7+BC5+BC7=32 bpp w/ mips)
        log_row(tex.name, "BC4x8_HQ", 0, 42.6667, 42.6667, 0, 0, qm_bc4);

        auto print_line = [](const std::string& label, double tbpp, double pbpp, const QualityMetrics& qm) {
            std::printf("  %-19s %7.2f  %6.2f   %6.2f   %5.2f°   %6.2f    %6.2f   %6.2f\n",
                        label.c_str(), tbpp, pbpp, qm.albedo_psnr, qm.normal_deg_mean,
                        qm.orm_psnr, qm.lit_pbr_psnr, qm.all_psnr);
        };
        print_line("BC1+BC5+BC1 (+mip)", 21.3333, 21.3333, qm_bc151);
        print_line("BC4x8 HQ (+mip)", 42.6667, 42.6667, qm_bc4);

        // Save reference & BC1+BC5+BC1 previews for brick_wall and metal_panel
        if (mi == 0 || mi == 1) {
            save_pbr_preview_ppms(tex, "results/" + tex.name + "_ref");
            save_pbr_preview_ppms(bcn.decoded_bc1_bc5_bc1, "results/" + tex.name + "_bcn");
        }

        // Sweep JTC-4ch (KLT 8->4 + Laplacian + Variable-Rate)
        for (float qb : q_sweep) {
            JTCConfig cfg;
            cfg.num_latents = 4; cfg.use_klt = true; cfg.use_laplacian = true; cfg.variable_rate = true;
            cfg.q_base = qb; cfg.q_slope = 0.14f;
            PBRTexture dec;
            JTCEncoded enc = jtc_encode_cpu(tex, cfg, &dec);
            QualityMetrics qm = evaluate_quality(tex, dec);
            log_row(tex.name, "JTC-4ch", qb, enc.total_bpp(), enc.payload_bpp(), enc.directory_bpp(), enc.base_mip_bpp(), qm);
            if (qb == 0.06f || qb == 0.025f) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "JTC-4ch (q=%.3f)", qb);
                print_line(lbl, enc.total_bpp(), enc.payload_bpp(), qm);
            }
            if ((mi == 0 || mi == 1) && qb == 0.04f) {
                save_pbr_preview_ppms(dec, "results/" + tex.name + "_jtc4");
            }
        }

        // Sweep JTC-6ch (KLT 8->6 + Laplacian + Variable-Rate)
        for (float qb : q_sweep) {
            JTCConfig cfg;
            cfg.num_latents = 6; cfg.use_klt = true; cfg.use_laplacian = true; cfg.variable_rate = true;
            cfg.q_base = qb; cfg.q_slope = 0.14f;
            PBRTexture dec;
            JTCEncoded enc = jtc_encode_cpu(tex, cfg, &dec);
            QualityMetrics qm = evaluate_quality(tex, dec);
            log_row(tex.name, "JTC-6ch", qb, enc.total_bpp(), enc.payload_bpp(), enc.directory_bpp(), enc.base_mip_bpp(), qm);
            if (qb == 0.06f || qb == 0.025f) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "JTC-6ch (q=%.3f)", qb);
                print_line(lbl, enc.total_bpp(), enc.payload_bpp(), qm);
            }
        }

        // Sweep JTC-8ch (Full KLT 8->8, zero PCA truncation — VR drops low-energy dims!)
        for (float qb : q_sweep) {
            JTCConfig cfg;
            cfg.num_latents = 8; cfg.use_klt = true; cfg.use_laplacian = true; cfg.variable_rate = true;
            cfg.q_base = qb; cfg.q_slope = 0.14f;
            PBRTexture dec;
            JTCEncoded enc = jtc_encode_cpu(tex, cfg, &dec);
            QualityMetrics qm = evaluate_quality(tex, dec);
            log_row(tex.name, "JTC-8ch", qb, enc.total_bpp(), enc.payload_bpp(), enc.directory_bpp(), enc.base_mip_bpp(), qm);
            if (qb == 0.06f || qb == 0.025f) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "JTC-8ch (q=%.3f)", qb);
                print_line(lbl, enc.total_bpp(), enc.payload_bpp(), qm);
            }
            if ((mi == 0 || mi == 1) && qb == 0.04f) {
                save_pbr_preview_ppms(dec, "results/" + tex.name + "_jtc8");
            }
        }

        // Ablation 1: No-KLT (8 independent channels + Laplacian + VR)
        for (float qb : q_sweep) {
            JTCConfig cfg;
            cfg.num_latents = 8; cfg.use_klt = false; cfg.use_laplacian = true; cfg.variable_rate = true;
            cfg.q_base = qb; cfg.q_slope = 0.14f;
            PBRTexture dec;
            JTCEncoded enc = jtc_encode_cpu(tex, cfg, &dec);
            QualityMetrics qm = evaluate_quality(tex, dec);
            log_row(tex.name, "Abl-NoKLT", qb, enc.total_bpp(), enc.payload_bpp(), enc.directory_bpp(), enc.base_mip_bpp(), qm);
            if (qb == 0.06f || qb == 0.025f) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "No-KLT  (q=%.3f)", qb);
                print_line(lbl, enc.total_bpp(), enc.payload_bpp(), qm);
            }
        }

        // Ablation 2: No-Laplacian (KLT-8ch + Independent Mips + VR)
        for (float qb : q_sweep) {
            JTCConfig cfg;
            cfg.num_latents = 8; cfg.use_klt = true; cfg.use_laplacian = false; cfg.variable_rate = true;
            cfg.q_base = qb; cfg.q_slope = 0.14f;
            PBRTexture dec;
            JTCEncoded enc = jtc_encode_cpu(tex, cfg, &dec);
            QualityMetrics qm = evaluate_quality(tex, dec);
            log_row(tex.name, "Abl-NoLaplacian", qb, enc.total_bpp(), enc.payload_bpp(), enc.directory_bpp(), enc.base_mip_bpp(), qm);
            if (qb == 0.06f || qb == 0.025f) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "No-Lapl (q=%.3f)", qb);
                print_line(lbl, enc.total_bpp(), enc.payload_bpp(), qm);
            }
        }

        // Ablation 3: Fixed-Rate (KLT-4ch + Laplacian + Fixed Top-K per block)
        for (int fk : fixed_k_sweep) {
            JTCConfig cfg;
            cfg.num_latents = 4; cfg.use_klt = true; cfg.use_laplacian = true; cfg.variable_rate = false;
            cfg.fixed_k_per_ch = fk; cfg.q_base = 0.025f; cfg.q_slope = 0.14f;
            PBRTexture dec;
            JTCEncoded enc = jtc_encode_cpu(tex, cfg, &dec);
            QualityMetrics qm = evaluate_quality(tex, dec);
            log_row(tex.name, "Abl-FixedRate4ch", fk, enc.total_bpp(), enc.payload_bpp(), enc.directory_bpp(), enc.base_mip_bpp(), qm);
            if (fk == 4 || fk == 10) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "Fixed4c (K=%2d)", fk);
                print_line(lbl, enc.total_bpp(), enc.payload_bpp(), qm);
            }
        }
    }
    rd_csv.close();
    }

    if (!skip_gpu) {
        std::cout << "\n[3/3] Generating 2048x2048 texture & running Real Vulkan GPU Benchmarks...\n";
        PBRTexture brick2k = generate_procedural_pbr(MaterialType::BrickWall, 2048, 2048);

        auto gpu_res = run_vulkan_benchmarks(textures[0], brick2k, 0.04f, 0.14f, true);

        std::ofstream gpu_csv("results/gpu_bench.csv");
        gpu_csv << "device,type,enc_cov_ms,enc_klt_ms,enc_mip_ms,enc_m2_ms,enc_m1_ms,enc_m0_ms,"
                << "enc_total_1k_ms,enc_total_2k_ms,gpu_enc_bpp,gpu_rt_lit_psnr,gpu_rt_alb_psnr,gpu_rt_nrm_deg,"
                << "dec_256_ms,dec_1024_ms,dec_4096_ms,dec_16384_ms,dec_65536_ms,"
                << "frag_1tap_ms,frag_4tap_ms,comp_aniso4_ms,comp_aniso8_ms,comp_aniso16_ms,"
                << "hw_latent16x_ms,hw_bcn16x_ms,hw_rgba8_16x_ms\n";

        for (const auto& r : gpu_res) {
            gpu_csv << "\"" << r.device_name << "\",\"" << r.device_type << "\","
                    << r.enc_cov_ms << "," << r.enc_klt_ms << "," << r.enc_mip_ms << ","
                    << r.enc_dct_pack_m2_ms << "," << r.enc_dct_pack_m1_ms << "," << r.enc_dct_pack_m0_ms << ","
                    << r.enc_total_1k_ms << "," << r.enc_total_2k_ms << ","
                    << r.gpu_enc_bpp << "," << r.gpu_roundtrip_lit_psnr << "," << r.gpu_roundtrip_albedo_psnr << "," << r.gpu_roundtrip_normal_deg << ","
                    << r.dec_256_blk_ms << "," << r.dec_1024_blk_ms << "," << r.dec_4096_blk_ms << ","
                    << r.dec_16384_blk_ms << "," << r.dec_65536_blk_ms << ","
                    << r.shade_frag_direct_1tap_ms << "," << r.shade_frag_direct_4tap_ms << ","
                    << r.shade_compute_aniso4_ms << "," << r.shade_compute_aniso8_ms << "," << r.shade_compute_aniso16_ms << ","
                    << r.shade_hw_latent_16x_ms << "," << r.shade_hw_bcn_16x_ms << "," << r.shade_hw_rgba8_16x_ms << "\n";

            std::printf("\n--- GPU Results: %s (%s) ---\n", r.device_name.c_str(), r.device_type.c_str());
            std::printf("  GPU Roundtrip Verified: %.2f bpp | Lit PBR PSNR: %.2f dB | Albedo: %.2f dB | Normal: %.2f deg\n",
                        r.gpu_enc_bpp, r.gpu_roundtrip_lit_psnr, r.gpu_roundtrip_albedo_psnr, r.gpu_roundtrip_normal_deg);
            std::printf("  [In-Game Procedural Encode (1024x1024 x 8ch + full mip chain)]\n");
            std::printf("    Covariance Reduce : %6.3f ms\n", r.enc_cov_ms);
            std::printf("    KLT Projection    : %6.3f ms\n", r.enc_klt_ms);
            std::printf("    Mip Pyramid (0..3): %6.3f ms\n", r.enc_mip_ms);
            std::printf("    DCT+VR Pack Mip 2 : %6.3f ms\n", r.enc_dct_pack_m2_ms);
            std::printf("    DCT+VR Pack Mip 1 : %6.3f ms\n", r.enc_dct_pack_m1_ms);
            std::printf("    DCT+VR Pack Mip 0 : %6.3f ms\n", r.enc_dct_pack_m0_ms);
            std::printf("    TOTAL 1024x1024   : %6.3f ms  (%.0f Mtexels/s)\n", r.enc_total_1k_ms, 1.048576 / (r.enc_total_1k_ms * 1e-3));
            std::printf("    TOTAL 2048x2048   : %6.3f ms  (%.0f Mtexels/s)\n", r.enc_total_2k_ms, 4.194304 / (r.enc_total_2k_ms * 1e-3));

            std::printf("  [Compute Pass 1: Variable-Rate Block Decode -> 4-ch Latent Tile Pool]\n");
            std::printf("    256 blocks  (LRU steady-state ~1.5%%): %6.3f ms\n", r.dec_256_blk_ms);
            std::printf("    1024 blocks (Heavy pan ~6%%)         : %6.3f ms\n", r.dec_1024_blk_ms);
            std::printf("    4096 blocks (Per-frame scratch 25%%) : %6.3f ms\n", r.dec_4096_blk_ms);
            std::printf("    16384 blks  (Full 1024x1024 mip 0)  : %6.3f ms  (%.0f Mtexels/s)\n",
                        r.dec_16384_blk_ms, 1.048576 / (r.dec_16384_blk_ms * 1e-3));
            std::printf("    65536 blks  (Full 2048x2048 mip 0)  : %6.3f ms  (%.0f Mtexels/s)\n",
                        r.dec_65536_blk_ms, 4.194304 / (r.dec_65536_blk_ms * 1e-3));

            std::printf("  [1920x1080 Filtering + PBR Shading (2.07M px, grazed perspective plane)]\n");
            std::printf("    Direct Frag DCT (1-tap stochastic)  : %6.3f ms\n", r.shade_frag_direct_1tap_ms);
            std::printf("    Direct Frag DCT (4-tap bilinear)    : %6.3f ms\n", r.shade_frag_direct_4tap_ms);
            std::printf("    Compute Pass 2 Borderless Aniso 4x  : %6.3f ms\n", r.shade_compute_aniso4_ms);
            std::printf("    Compute Pass 2 Borderless Aniso 8x  : %6.3f ms\n", r.shade_compute_aniso8_ms);
            std::printf("    Compute Pass 2 Borderless Aniso 16x : %6.3f ms\n", r.shade_compute_aniso16_ms);
            std::printf("    HW TMU 16x on 4-ch Latent + KLT     : %6.3f ms\n", r.shade_hw_latent_16x_ms);
            std::printf("    HW TMU 16x on 3x BC1+BC5+BC1 (21bpp): %6.3f ms\n", r.shade_hw_bcn_16x_ms);
            std::printf("    HW TMU 16x on 3x RGBA8/RG8  (85bpp) : %6.3f ms\n", r.shade_hw_rgba8_16x_ms);
        }
        gpu_csv.close();
    }

    std::cout << "\nDone! CSV results saved to results/rd_curves.csv and results/gpu_bench.csv.\n";
    return 0;
}
