# JTC-Direct-BC7 — Hardware-Native Linear Joint Texture Compression for PBR Materials

JTC-Direct-BC7 is a random-access joint PBR texture compression format and Vulkan Compute GPU encoder.

In a typical 3D renderer, each PBR material stores Albedo (RGB), Normal (XY), and Roughness/Metallic as separate block-compressed textures (for example `BC1 + BC5 + BC1`, 16 bpp base / 21.3 bpp with mipmaps). Because those maps share the same underlying surface geometry—cracks, mortar, wood grain, scratches—compressing them independently pays for the same spatial structure three times. Neural material codecs such as NVIDIA RTX NTC exploit that cross-channel correlation to reach very low bitrates, but they rely on per-texel nonlinear MLP decoders that add shader overhead, require specialized hardware for best speed, break exact hardware anisotropic filtering, and take tens of seconds per material to encode.

JTC-Direct-BC7 takes a strictly linear, hardware-native approach designed to work on any DX11/Vulkan/Metal GPU and encode fast enough for runtime procedural texture generation:

- Joint packing into standard BC7: a per-material 8x8 linear transform (KLT/PCA) decorrelates all 7–8 PBR channels and packs them into one or two standard `VK_FORMAT_BC7_UNORM_BLOCK` mip chains ("Plane 0" at full resolution and an optional reduced- or full-resolution "Plane 1") plus a 304-byte per-material decode matrix.
- Exact hardware 16x anisotropic filtering: because the runtime decoder is purely affine (`M0 * s0 + M1 * s1 + b`, 14 `dot4` instructions), it commutes with linear filtering. The GPU's fixed-function TMU handles BC7 decompression, mipmapping, and 16x anisotropic filtering with zero cache or indirection.
- Fast GPU encoding: a pure-`fp32` Vulkan Compute encoder compresses and uploads an entire scene in milliseconds per material—fast enough for asset pipelines, interactive authoring, or baking procedurally generated textures at runtime.

Summary on an NVIDIA GeForce GTX 1650 (1920x1080, 16x anisotropic filtering):

- Encode speed: 0.15–0.23 s for all 26 Sponza materials (6–9 ms/material) and 1.0–1.4 s for all 196 Amazon Lumberyard Bistro materials (5.1–7.1 ms/material, 5x faster than uploading uncompressed RGBA8 over PCIe and 5,700x–8,200x faster than upstream NNTC-Default CUDA on the same GPU).
- Quality and VRAM: in rate-distortion adaptive mode (`Adaptive`, default), Bistro uses 265.0 MB (13.19 bpp — 40% less VRAM than `BC1+BC5+BC1` and 5.4% less than `NNTC`), scores 50.10–50.18 dB rendered PSNR (+3.7 dB over `BC1+BC5+BC1`, +5.9 to +6.1 dB over `NNTC`), and shades faster than both.
- Higher- and lower-bitrate operating points: a fixed `1x+1/4x` mode (11.93–12.34 bpp) still beats both `NNTC` and `BC1+BC5+BC1` in rendered PSNR at 45% less VRAM than `BCn`; a fixed `1x+1x` mode (21.93–22.34 bpp, matching `BC1+BC5+BC1` VRAM) reaches 49.90 dB on Sponza and 53.74–53.78 dB on Bistro (+4.7 to +7.4 dB over `BC1+BC5+BC1`).

---

## 1. Upstream Credits & Attribution

This project builds on ideas, baselines, assets, and libraries from the graphics community:

- NNTC ([`richgel999/nntc`](https://github.com/richgel999/nntc) by Richard Geldreich, Jr.): inspiration for multi-scale latent-plane PBR material packing (`c0=2` full-res BC5 + `c1=4` quarter-res RGBA8) and the reference CPU/CUDA encoder (`nntc_encode`) used for head-to-head benchmarks.
- Random-Access Neural Compression of Material Textures (NTC) (Karthik Vaidyanathan, Marco Salvi, Bartlomiej Wronski, Tomas Akenine-Möller, Pontus Ebelin, Aaron Lefohn — NVIDIA Research, *ACM SIGGRAPH 2023*): foundational work on joint random-access compression of multi-channel PBR material sets.
- Multi-channel PBR correlation & PCA analysis: Sebastian Aaltonen (for emphasizing cross-channel PBR correlation in practical texture compression) and Bart Wronski (2020 analysis of PCA/SVD on PBR texture sets and the cross-channel block-contention pitfalls of feeding decorrelated channels into GPU block formats).
- Procedural Terrain Erosion: Rune Skovbo Johansen ([Fast and Gorgeous Erosion Filter](https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html), March 2026, MPL-2.0) — Phacelle Noise and the stateless, stacked-fade Advanced Terrain Erosion Filter used for dendritic mountain gullies, ridge/crease rounding, and parallel `ridgeMap` shading in `universe_bench`.
- Procedural Botany, Volumetric Geology & Ecosystems:
  - Adam Runions, Brendan Lane & Przemyslaw Prusinkiewicz (*Eurographics Workshop on Natural Phenomena 2007* — *Modeling Trees with a Space Colonization Algorithm*) and Wojciech Palubicki et al. (*ACM SIGGRAPH 2009* — *Self-Organizing Tree Models for Image Synthesis*) for multi-lobe 3D space colonization and Leonardo da Vinci's pipe model ($r^{2.35} = \sum r_i^{2.35}$).
  - Tao Ju, Frank Losasso, Scott Schaefer & Joe Warren (*ACM SIGGRAPH 2002* — *Dual Contouring of Hermite Data*) for QEF sharp-feature 3D volumetric SDF extraction of natural sandstone arches, karst sea-bridges, lava-tube arches, glacial ice arches, and Worley `F2-F1` fractured stratified cliff outcrops.
  - Brendan Lane & Przemyslaw Prusinkiewicz (*Graphics Interface 2002*) and Ubisoft Montreal (*GDC 2018 — Procedural World Generation of Far Cry 5*) for abiotic terrain viability scoring, multi-generation self-thinning ecological succession, and priority-radius understory layering.
- 3D Benchmark Scenes:
  - Sponza (glTF 2.0 PBR): originally modeled by Frank Meinl (Crytek), PBR glTF conversion via the Khronos Group glTF Sample Assets.
  - Amazon Lumberyard Bistro: originally created by Amazon Lumberyard and distributed via NVIDIA ORCA (CC-BY 4.0).
- Third-Party Libraries & Toolchains:
  - [`stb_image.h`](https://github.com/nothings/stb) by Sean Barrett (public domain / MIT).
  - [`cgltf.h`](https://github.com/jkuhlmann/cgltf) by Johannes Kuhlmann (MIT).
  - Vulkan 1.2 and Google `shaderc` (`libshaderc`) for runtime GLSL-to-SPIR-V shader compilation.
  - NVIDIA CUDA Toolkit (optional; used only to compile and benchmark upstream `nntc_encode --backend cuda`).

---

## 2. Algorithm & Optimizations (Expert Overview)

### 2.1 Core Formulation: Hardware-Commutative Linear Latent Compression

Let a material's PBR texel vector at coordinate $\mathbf{x}$ be

$$
\mathbf{y}(\mathbf{x}) \in [0, 1]^8 = \bigl[R, G, B,\; \tfrac{n_x + 1}{2},\; \tfrac{n_y + 1}{2},\; \text{Roughness},\; \text{Metallic},\; \text{Aux}\bigr]^T,
$$

with perceptual/shading channel weights $\mathbf{w} = [1.15,\, 1.15,\, 1.15,\, 1.35,\, 1.35,\, 1.0,\, 1.0,\, w_7]^T$ ($w_7 = 0$ when only 7 channels are active).

JTC-Direct-BC7 restricts the runtime decoder to an affine transform over two hardware-compressed `VK_FORMAT_BC7_UNORM_BLOCK` mip chains—Plane 0 (`s0`) at full resolution and Plane 1 (`s1`) at an operating-point-dependent resolution:

$$
\hat{\mathbf{y}}(\mathbf{u}) = \mathbf{M}_0\,\mathbf{s}_0(\mathbf{u}) + \mathbf{M}_1\,\mathbf{s}_1(\mathbf{u}) + \mathbf{b},
$$

where $\mathbf{s}_0(\mathbf{u}), \mathbf{s}_1(\mathbf{u}) \in [0, 1]^4$ are returned directly by hardware `textureGrad()` with 16x anisotropic trilinear filtering.

Key properties on GPU hardware:

1. Exact anisotropic commutation: because any linear operator $L$ commutes with convex filter kernels $K$ ($L(K * \mathbf{s}) = K * L(\mathbf{s})$), the GPU's fixed-function TMU performs full 16x anisotropic and trilinear filtering before decoding with zero filtering distortion and zero multi-tap shader reconstruction.
2. Zero cache, zero indirection, zero register spill: unlike virtual-texturing codecs (such as the companion `JTC-8ch+LRU` codec included in this repo for comparison), there is no page table, no LRU cache, no tile-discovery pass, and no software decode pass.
3. Single-fetch fast path and 14 `dot4` instructions: each material stores a 304-byte `DirectBC7Mat` SSBO record (`vec4 M0[8]`, `vec4 M1[8]`, `vec4 biasLo`, `vec4 biasHi`, `uvec4 meta`). Dequantization (`lo`, `hi - lo`) and the inverse KLT transform are pre-baked into $(\mathbf{M}_0, \mathbf{M}_1, \mathbf{b})$. When a material's Plane 1 is constant (`1x1`, signaled by `meta.x != 0u`), the shader skips the second texture fetch completely and shades the entire PBR stack from a single BC7 lookup:

```glsl
DirectBC7Mat dm = directMats[matId];
vec4 s0 = textureGrad(texPlane0[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy);
vec4 s1 = (dm.meta.x != 0u) ? vec4(0.0) : textureGrad(texPlane1[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy);

#define DROW(R) (dot(dm.M0[R], s0) + dot(dm.M1[R], s1))
vec3 albSrgb = vec3(DROW(0), DROW(1), DROW(2)) + dm.biasLo.rgb;
vec2 nxy     = (vec2(DROW(3), DROW(4)) + vec2(dm.biasLo.a, dm.biasHi.r)) * 2.0 - 1.0;
float rough  = DROW(5) + dm.biasHi.g;
float metal  = DROW(6) + dm.biasHi.b;
```

Four operating points are supported:

- `JTC-Direct-BC7 (1x+1/4x)`: Plane 0 at 1x (8 bpp) + Plane 1 at 1/4x (0.5 bpp) = 8.5 bpp base / 11.33 bpp with mips (11.93–12.34 bpp effective when 1-bit alpha masks are present).
- `JTC-Direct-BC7 (1x+1/2x)`: Plane 0 at 1x (8 bpp) + Plane 1 at 1/2x (2 bpp) = 10.0 bpp base / 13.33 bpp with mips (13.93–14.34 bpp effective, an exact VRAM match to `NNTC c0=2, c1=4`).
- `JTC-Direct-BC7 (Adaptive)` (default): selects Plane 1 resolution per material among 1x1 (8 bpp, single fetch), 1/4x (8.5 bpp), 1/2x (10 bpp), and 1x (16 bpp) via a multi-mip Lagrangian rate-distortion model (`--adaptive-lambda`, default `1.5e-5`). On Bistro (196 materials), this allocates 149x 1x1, 16x 1/4x, 0x 1/2x, and 31x 1x (13.19 bpp effective — smaller and faster than fixed `1x+1/2x` while gaining nearly +1 dB).
- `JTC-Direct-BC7 (1x+1x)`: both planes at 1x = 16.0 bpp base / 21.33 bpp with mips (21.93–22.34 bpp effective, matching `HW-BC1+BC5+BC1` VRAM).

### 2.2 Solving PCA + Block-Compression Contention

A known obstacle with applying PCA/KLT directly before GPU block compression is that formats like BC7 pack 4 channels into shared 4x4 block endpoints and interpolation indices, so uncorrelated latent channels compete for bit budget. JTC-Direct-BC7 addresses this with four coupled mechanisms:

1. Spatial-frequency-aware Eckart–Young subspace split (`1x+1/2x`, `1x+1/4x`, `Adaptive`): in Pass 1 (`STATS`), the GPU computes the total weighted covariance $\boldsymbol{\Sigma}_w$, the within-4x4-block high-frequency covariance $\boldsymbol{\Sigma}_{\text{hi},4}$, and (for `1/4x` / `Adaptive`) the within-8x8-block covariance $\boldsymbol{\Sigma}_{\text{hi},8}$. When Plane 1 is subsampled, Plane 0's 4-channel basis is taken from the top-4 eigenvectors of the high-pass covariance so fine edges stay at full resolution, while Plane 1 carries the complementary orthogonal subspace whose energy is predominantly low-frequency. Within each 4-channel plane, we diagonalize the within-4x4-block covariance so BC7's local block endpoints see uncorrelated ramps.
2. Exact GPU 35-partition channel solver for `1x+1x` (`SHADER_DIR_ENC_PART35`): when both planes are full resolution, placing two high-energy independent modes (such as albedo luminance and normal X) inside the same 4-channel BC7 block causes severe endpoint contention. Rather than using a fixed channel assignment, a compute shader evaluates all $\binom{8}{4}/2 = 35$ complementary 4+4 partitions directly on sampled 4x4 blocks and picks the split that minimizes combined BC7 block rank-1 residual across both planes.
3. RD-optimal outlier clipping via $O(N)$ `std::nth_element`: each latent channel $z_k$ is mapped to $[0, 1]$ over an RD-optimal quantile interval $[\text{lo}_k, \text{hi}_k]$ that balances tail clipping error against interior BC7 quantization precision, computed in linear time on strided GPU samples.
4. Exact PBR-space BC7 distortion weights: a unit quantization error $\Delta u_k$ in normalized latent channel $k$ induces weighted PBR MSE proportional to

$$
\omega_k = \left\|\mathbf{D}_w \mathbf{W}_{:,k}\right\|_2^2 \cdot \bigl(\text{hi}[k] - \text{lo}[k]\bigr)^2.
$$

Passing $\omega_k$ into every BC7 mode, rotation, partition, and endpoint error check ensures that BC7 Modes 1/3/4/5/6/7 allocate precision directly according to reconstructed PBR error.

### 2.3 Multi-Mip Hardware-TMU 9x9 Ridge Regression Refit

Instead of keeping the analytic inverse-KLT matrix $\mathbf{W}$ after encoding, we sample the live hardware-decoded BC7 `VkImage`s through `sampLinearClamp` across Mips 0, 1, and 2 simultaneously (computing exact 2x2 and 4x4 box-filtered ground truth in shared memory) and accumulate the 9x9 normal equations for $\boldsymbol{\phi}(\mathbf{x}) = [\mathbf{s}_0(\mathbf{x}),\, \mathbf{s}_1(\mathbf{x}),\, 1]^T$:

$$
\left(\frac{1}{N}\sum_{\mathbf{x}} \boldsymbol{\phi}(\mathbf{x})\boldsymbol{\phi}(\mathbf{x})^T + \lambda \mathbf{I}_9\right) \mathbf{A}^T = \frac{1}{N}\sum_{\mathbf{x}} \boldsymbol{\phi}(\mathbf{x})\mathbf{y}(\mathbf{x})^T, \qquad \lambda = 10^{-6}.
$$

A single-workgroup GPU reduction (`SHADER_DIR_ENC_REDUCE`) collapses all workgroup sums into a 480-byte host readback, and the host solves the 9x9 `fp64` linear system in under 0.1 ms. This closed-form calibration simultaneously compensates for BC7 quantization bias, outlier clipping, and half/quarter-res bilinear upsampling across the mip chain, adding zero runtime cost.

### 2.4 Vulkan Compute GPU Encoder (`src/gpu_jtc_direct_enc.hpp`)

All encoding executes in pure `fp32` Vulkan Compute across three command submissions per material, using pre-allocated reusable scratch resources (averaging 5.6 ms/material on Bistro Adaptive on a GTX 1650):

1. Staging and `STATS` (Submit 1): PBR inputs are packed as two `RGBA8_UNORM` textures into a persistently mapped double-buffered staging slot, overlapping the next material's CPU pack asynchronously while the GPU runs Submit 3. Pass 1 (`STATS`) strides 16x16 tiles over a ~256x256 spatial budget for large textures and collapses all covariance sums on-GPU into a sub-1 KB host readback for the 8x8 eigendecomposition and RD-Adaptive resolution decision.
2. `PART35` and `PROJECT` (Submit 2): for `1x+1x` materials, `SHADER_DIR_ENC_PART35` finds the exact optimal 4+4 channel partition across all 35 splits on GPU; `PROJECT` then writes the full-resolution `RGBA16F` latent planes and strided samples for `nth_element` quantile bounds.
3. Fused `DOWNSAMPLE` → `BC7` → `CopyBufferToImage` → `RIDGE` (Submit 3):
   - `DOWNSAMPLE` builds the box-filtered latent mip pyramid on GPU (Plane 1 reuses mip `m + divShift` directly).
   - `BC7` evaluates weighted BC7 Modes 1, 3, 4, 5, 6, and 7 per 4x4 block with lossless Mode-6 flat-block early-out, Mode-4/7 error gating, and deduplicated 3D/1D least-squares line fits across Mode 5 and Mode 4 rotations. For 2-subset modes (Modes 1, 3, 7), the 32 primary BC7 partitions are traversed via a precomputed minimum-Hamming Hamiltonian walk (`BC7_P2_WALK32`) requiring 72 incremental pixel add/remove flips (vs 466 naive, 6.5x fewer ops) to screen all 32 partitions before refining the top 2 candidates.
   - `vkCmdCopyBufferToImage` copies all encoded BC7 mips directly into the caller's target `VkImage`s with no CPU round-trip.
   - `RIDGE` samples the live hardware BC7 images across Mips 0/1/2 and reduces the 9x9 system to a single 480-byte host readback.

![Vulkan Compute GPU Encoder Performance & Bistro Pareto Frontier](results/gpu_encoder_performance.png)

### 2.5 Positioning Relative to Other Texture Compression Approaches

- Classic `BC1+BC5+BC1` (16 bpp base / 21.3 bpp w/ mips): universal hardware support and exact 16x aniso, but compresses each map blindly. JTC-Direct-BC7 matches or exceeds its shading speed while delivering either 36–40% less VRAM at higher PSNR (`1x+1/2x`, `Adaptive`) or +4.7 to +7.4 dB higher PSNR at equal VRAM (`1x+1x`).
- Upstream `richgel999/nntc` (`c0=2, c1=4`, 10 bpp base / 13.3 bpp w/ mips): also runs on standard GPUs without MLPs, but uses nonlinear cross-scale decoding (degrading grazing-angle anisotropic filtering and increasing shading cost) and slow iterative encoding. At the same VRAM, JTC-Direct-BC7 is +3.8 to +5.1 dB higher in 3D rendered PSNR, shades 23–38% faster, and encodes several orders of magnitude faster on GPU.
- Neural material codecs (NVIDIA RTX NTC / OpenNTC, 1.6–8 bpp base): reach much lower VRAM than any BC7-backed format (2x–5x smaller than `1x+1/2x`), making them the strongest option when extreme VRAM reduction is required on RTX 40/50-series GPUs with Cooperative Vectors and TAA. JTC-Direct-BC7 targets the practical 8.5–16 bpp production band on all GPUs where zero runtime overhead, exact hardware anisotropic filtering, and millisecond GPU encoding matter.
- Companion `JTC-8ch + LRU` (`src/jtc8_codec.hpp`, `src/gpu_jtc8_enc.hpp`): included in this repository as a lower-bitrate (4.4–9.8 bpp compressed + 105 MB tile cache) variable-rate KLT virtual-texturing codec to contrast tile-cached software decoding against zero-cache hardware BC7 decoding in the same 3D scenes.

### 2.6 3D Benchmark Pipeline

- Visibility-buffer deferred shading (`src/scene_bench.cpp`, `src/scene_shaders.hpp`): renders 1920x1080 60-frame flythroughs with 16x anisotropic filtering, 2048x2048 hardware shadow maps, and exact screen-space UV partial derivatives (`dUVdx`, `dUVdy`) reconstructed from triangle vertices.
- 4x MSAA coplanar surface-merging: compacts multi-sample visibility edges into an indirect-dispatched compute pass (`vkCmdDispatchIndirect`) while merging coplanar samples sharing a material/normal surface so interior pixels shade at 1x and edge pixels only shade unique surfaces.

---

## 3. Build & Benchmark Commands

### Prerequisites

- OS / compiler: Linux with `g++` supporting C++20 (`-std=c++20 -O3 -march=native`).
- Vulkan: Vulkan 1.2 driver and headers (`libvulkan-dev`) and Google `shaderc` (`libshaderc-dev`).
- Python 3 (optional, for asset downloads and plots): `numpy` and `Pillow` (`PIL`) for plotting (`download_assets.py` uses stdlib only).
- Optional 3D scene assets (excluded from git): fetched on demand via `scripts/download_assets.py` into `assets/sponza/` (~51 MB) and `assets/bistro/` (~2.1 GB). Standalone `./jtc_bench` requires no external assets.
- Optional (for NNTC head-to-head comparison): clone and build [`richgel999/nntc`](https://github.com/richgel999/nntc) at `/tmp/nntc/build/nntc_encode`.

### Building

```bash
# Build all targets (jtc_bench, scene_bench, planet_bench, universe_bench)
make all

# Or build individual targets
make scene_bench
make universe_bench
make planet_bench
```

### Downloading Optional 3D Scene Assets

`scene_bench` skips any scene whose assets are not present on disk:

```bash
# Khronos Sponza (~51 MB)
python3 scripts/download_assets.py --sponza

# Amazon Lumberyard Bistro (~2.1 GB)
python3 scripts/download_assets.py --bistro

# Both (~2.15 GB)
python3 scripts/download_assets.py --all
```

### Running the 3D Scene Benchmarks

```bash
# Default comparison on Sponza & Bistro (1x, 1920x1080, 16x Aniso) including Adaptive, 1x+1/2x, 1x+1x
./scene_bench

# Include the 1x+1/4x operating point as well
./scene_bench --direct-quarter

# Sponza only
./scene_bench --sponza-only --direct-quarter --csv results/scene_summary.csv

# Bistro 4x MSAA full comparison (all 8 modes)
./scene_bench --bistro-only --msaa4 --direct-quarter --csv results/scene_summary_msaa4.csv

# Sponza comparison against NNTC's DEFAULT preset (20 rounds, k=4, bc-refine=4)
./scene_bench --sponza-only --nntc-default --csv results/scene_summary_sponza_nntc_default.csv

# JTC-Direct-BC7 GPU-only run (skip NNTC and JTC-8ch)
./scene_bench --direct-only --direct-quarter

# Tune RD-Adaptive lambda (smaller = higher quality / more 1x mats; larger = lower VRAM / more 1x1 mats)
./scene_bench --direct-only --adaptive-lambda 1.5e-5

# Force CPU encoder for JTC-Direct-BC7
./scene_bench --direct-only --cpu-direct
```

CLI flags:

- `--sponza-only`, `--bistro-only`: run a single scene.
- `--msaa4`: enable 4x MSAA 2-pass visibility buffer with coplanar surface-merging.
- `--direct-only`, `--nntc-only`, `--bcn-only`, `--jtc-only`: isolate specific codec(s) against the Uncompressed reference.
- `--direct-quarter`: also benchmark `JTC-Direct-BC7 (1x+1/4x)`.
- `--direct-adaptive`, `--adaptive-lambda <val>` (default `1.5e-5`): configure RD-Adaptive Plane-1 resolution selection.
- `--no-direct`, `--no-nntc`, `--no-jtc`, `--skip-uncomp`: skip individual modes.
- `--cpu-direct`: use the multi-threaded CPU encoder instead of the default Vulkan Compute GPU encoder for `JTC-Direct-BC7`.
- `--nntc-default`: run NNTC with its full default solver preset (cached separately in `/tmp/nntc_scene_cache/<scene>_default`).
- `--frames N` (default `60`), `--max-dim N` (default `1024`), `--csv <path>`.

### Optional: Building Upstream `nntc_encode` with CUDA on Turing (`sm_75`)

Upstream `richgel999/nntc` defaults to CUDA 12.4 and `sm_80+`. On CUDA 12.0 + GTX 1650 (`sm_75`):

1. In `/tmp/nntc/CMakeLists.txt`, set `find_package(CUDAToolkit 12.0 REQUIRED)` and `CUDA_ARCHITECTURES "75"`.
2. In `/tmp/nntc/src/init.cu`, change the device capability check from `prop.major >= 8` to `(prop.major > 7) || (prop.major == 7 && prop.minor >= 5)`.
3. Configure and build:
   ```bash
   cmake -S /tmp/nntc -B /tmp/nntc/build -DCMAKE_BUILD_TYPE=Release
   cmake --build /tmp/nntc/build -j
   ```

`src/nntc_scene_helper.hpp` auto-detects CUDA support via `nntc_encode --help-advanced` and `nvidia-smi`, running `--backend cuda` with 1 GPU worker to avoid 4 GB VRAM contention and falling back to 4 parallel `--backend cpu` workers when CUDA is unavailable.

### Regenerating Charts & Visual Diff Sheets

```bash
# Multi-scene 8-mode dashboard & 7-mode visual comparison sheets (Sponza 1x, Bistro 1x & 4x MSAA)
python3 scripts/plot_scene_direct.py

# Sponza GPU-to-GPU (JTC-Direct-BC7 Vulkan vs NNTC-Fast/Default CUDA) chart & Frame-30 error strip
python3 scripts/plot_sponza_gpu_vs_nntc.py

# Vulkan Compute GPU encoder performance, Bistro Pareto & pipeline breakdown
python3 scripts/plot_gpu_encoder_profile.py

# Procedural universe 32-asset taxonomy, 9-world gallery & 12-species botany showcase
./universe_bench && python3 scripts/plot_universe_bench.py

# Orbit-to-ground procedural planet quadtree & dynamic-edit pacing charts
./planet_bench && python3 scripts/plot_planet_bench.py
```

---

## 4. Benchmark Results & Screenshots

All measurements below were captured on an NVIDIA GeForce GTX 1650 (`sm_75`, 4 GB VRAM) + AMD Ryzen 7 5800HS (16 threads) at 1920x1080, 16x anisotropic filtering, 60-frame camera flythroughs. Frame times are medians over steady-state frames 1–59. Rendered PSNR and MAE (0–255) are averaged over frames 0, 30, and 59 against `Uncompressed-RGBA8`.

### 4.1 Same-GPU Encode Speed (GTX 1650)

| Codec & Backend | Bitrate (w/ mips) | Per-Material Avg | Full Sponza (26 mats, 25.2 Mpx) | Full Bistro (196 mats, 160.8 Mpx) | Speed vs NNTC-Default |
|---|---:|---:|---:|---:|---:|
| JTC-Direct-BC7 (1x+1/4x), Vulkan GPU | 11.93–12.34 bpp | 5.1 ms (Bistro) / 5.7 ms (Sponza) | 0.15 s | 1.0 s | ~8,750x |
| JTC-Direct-BC7 (1x+1/2x), Vulkan GPU | 13.93–14.34 bpp | 5.4 ms (Bistro) / 6.2 ms (Sponza) | 0.16 s | 1.1 s | ~8,200x |
| JTC-Direct-BC7 (Adaptive), Vulkan GPU | 13.19–16.92 bpp | 5.6 ms (Bistro) / 9.0 ms (Sponza) | 0.23 s | 1.1 s | ~5,700x |
| JTC-Direct-BC7 (1x+1x), Vulkan GPU | 21.93–22.34 bpp | 7.1 ms (Bistro) / 8.7 ms (Sponza) | 0.23 s | 1.4 s | ~5,700x |
| Uncompressed-RGBA8 (raw upload only) | 107.26–107.67 bpp | 28.6 ms | 0.7 s | 5.6 s | — |
| HW-BC1+BC5+BC1 (CPU encode + upload) | 21.93–22.33 bpp | 41.3 ms | 1.2 s | 8.1 s | — |
| JTC-Direct-BC7 (1x+1/2x), 16-thr CPU | 13.93 bpp | 631 ms | — | 123.7 s | ~87x |
| NNTC-Fast (`--rounds 8 --k 0`), CUDA | 14.34 bpp | 6,623 ms (6.62 s) | ~159 s | — | ~8.3x |
| NNTC-Default (`--rounds 20 --k 4`), CUDA | 14.34 bpp | 54,700 ms (54.7 s) | 1,313.3 s (21.9 min) | — | 1.0x |

Upstream `nntc_encode` performs iterative conjugate-gradient / sparse solves and multi-round BC5 analysis-by-synthesis with substantial `fp64` arithmetic (where consumer Turing GPUs run `fp64` at 1/32 rate). JTC-Direct-BC7 is a closed-form `fp32` Vulkan Compute pipeline with a single sub-0.1 ms `fp64` 9x9 host solve. Because compressed BC7 mip chains are 8x smaller than uncompressed `RGBA8` mip chains, encoding and uploading on the GPU finishes roughly 5x faster than uploading raw uncompressed textures over PCIe.

### 4.2 Sponza (1920x1080, 1x, 16x Aniso — 26 PBR Materials)

| Mode | VRAM (MB) | Eff. bpp | Encode Time (GTX 1650) | Steady Frame (Vis + Shade) | Avg Render PSNR (f0 / f30 / f59) | Render MAE |
|---|---:|---:|---:|---:|---:|---:|
| Uncompressed-RGBA8 | 338.8 | 107.67 | 0.7 s upload | 1.66 ms (0.49 + 1.15) | Reference | 0.00 |
| HW-BC1+BC5+BC1 | 70.3 | 22.33 | 1.2 s CPU+up | 1.54 ms (0.48 + 1.05) | 45.22 dB (45.86 / 45.04 / 44.74) | 0.94 |
| NNTC-Fast (c0=2, c1=4) | 45.1 | 14.34 | ~159 s CUDA | 1.72 ms (0.46 + 1.25) | 41.33 dB (40.80 / 40.80 / 42.40) | 1.21 |
| NNTC-Default (c0=2, c1=4) | 45.1 | 14.34 | 1,313.3 s CUDA | 2.00 ms (0.48 + 1.52) | 41.85 dB (41.00 / 40.99 / 43.55) | 1.13 |
| JTC-Direct-BC7 (1x+1/4x) | 38.8 | 12.34 | 0.15 s GPU | 1.40 ms (0.46 + 0.92) | 45.34 dB (44.70 / 45.67 / 45.66) | 0.76 |
| JTC-Direct-BC7 (1x+1/2x) | 45.1 | 14.34 | 0.16 s GPU | 1.40 ms (0.46 + 0.94) | 45.64 dB (44.98 / 46.03 / 45.91) | 0.72 |
| **JTC-Direct-BC7 (Adaptive)** | 53.2 | 16.92 | 0.23 s GPU | 1.38 ms (0.45 + 0.92) | 46.00 dB (45.56 / 46.72 / 45.73) | 0.72 |
| JTC-Direct-BC7 (1x+1x) | 70.3 | 22.34 | 0.23 s GPU | 1.44 ms (0.46 + 0.95) | 49.90 dB (49.94 / 49.61 / 50.14) | 0.43 |
| JTC-8ch + LRU | 135.7 (30.9+104.9) | 9.82 | 1.5 s | 3.97 ms (Shade 1.67) | 44.11 dB (44.85 / 43.23 / 44.24) | 0.97 |

![Sponza 3D Full GPU-to-GPU Comparison](results/sponza_gpu_vs_nntc_default.png)

![Sponza Frame 30 Visual & Error Map Comparison](results/sponza_visual_diff_nntc_default_vs_direct.png)

![Crytek Sponza 7-Mode PBR Visual Comparison](results/scene_direct_sponza.png)

### 4.3 Bistro (1920x1080, 1x and 4x MSAA, 16x Aniso — 196 PBR Materials)

#### Bistro 1x

| Mode | VRAM (MB) | Eff. bpp | Encode Time (GTX 1650) | Steady Frame (Vis + Shade) | Avg Render PSNR (f0 / f30 / f59) | Render MAE |
|---|---:|---:|---:|---:|---:|---:|
| Uncompressed-RGBA8 | 2,155.6 | 107.26 | 5.6 s upload | 3.60 ms (2.44 + 1.16) | Reference | 0.00 |
| HW-BC1+BC5+BC1 | 440.7 | 21.93 | 8.1 s CPU+up | 3.48 ms (2.43 + 1.02) | 46.39 dB (46.50 / 44.03 / 48.65) | 0.75 |
| NNTC (c0=2, c1=4) | 280.0 | 13.93 | cached | 3.85 ms (2.42 + 1.43) | 44.03 dB (50.36 / 37.06 / 44.66) | 0.74 |
| JTC-Direct-BC7 (1x+1/4x) | 239.8 | 11.93 | 1.0 s GPU | 3.49 ms (2.44 + 1.06) | 49.11 dB (50.71 / 45.62 / 50.99) | 0.39 |
| JTC-Direct-BC7 (1x+1/2x) | 279.9 | 13.93 | 1.1 s GPU | 3.51 ms (2.41 + 1.09) | 49.14 dB (50.73 / 45.62 / 51.07) | 0.38 |
| **JTC-Direct-BC7 (Adaptive)** | 265.0 | 13.19 | 1.1 s GPU | 3.41 ms (2.42 + 1.01) | 50.10 dB (50.66 / 47.67 / 51.99) | 0.36 |
| JTC-Direct-BC7 (1x+1x) | 440.7 | 21.93 | 1.4 s GPU | 3.50 ms (2.41 + 1.09) | 53.74 dB (55.61 / 50.72 / 54.91) | 0.20 |
| JTC-8ch + LRU | 225.2 (120.4+104.9) | 5.99 | 9.7 s | 4.93 ms (Shade 1.49) | 45.32 dB (47.39 / 42.01 / 46.56) | 0.62 |

#### Bistro 4x MSAA (Surface-Merged Visibility Buffer)

| Mode | VRAM (MB) | Eff. bpp | Encode Time (GTX 1650) | Steady Frame (Vis + Shade) | Avg Render PSNR (f0 / f30 / f59) | Render MAE |
|---|---:|---:|---:|---:|---:|---:|
| Uncompressed-RGBA8 | 2,155.6 | 107.26 | 5.5 s upload | 5.49 ms (3.39 + 2.05) | Reference | 0.00 |
| HW-BC1+BC5+BC1 | 440.7 | 21.93 | 7.8 s CPU+up | 5.06 ms (3.37 + 1.66) | 46.42 dB (46.50 / 44.19 / 48.57) | 0.75 |
| NNTC (c0=2, c1=4) | 280.0 | 13.93 | cached | 5.86 ms (3.41 + 2.47) | 44.26 dB (50.37 / 37.59 / 44.83) | 0.73 |
| JTC-Direct-BC7 (1x+1/4x) | 239.8 | 11.93 | 1.0 s GPU | 5.25 ms (3.40 + 1.87) | 49.16 dB (50.72 / 45.83 / 50.92) | 0.38 |
| JTC-Direct-BC7 (1x+1/2x) | 279.9 | 13.93 | 1.0 s GPU | 5.33 ms (3.40 + 1.90) | 49.19 dB (50.74 / 45.83 / 51.01) | 0.38 |
| **JTC-Direct-BC7 (Adaptive)** | 265.0 | 13.19 | 1.1 s GPU | 5.14 ms (3.32 + 1.81) | 50.18 dB (50.66 / 47.81 / 52.07) | 0.36 |
| JTC-Direct-BC7 (1x+1x) | 440.7 | 21.93 | 1.4 s GPU | 5.35 ms (3.41 + 1.92) | 53.78 dB (55.61 / 50.73 / 54.99) | 0.20 |
| JTC-8ch + LRU | 225.2 (120.4+104.9) | 5.99 | 10.9 s | 8.21 ms (Shade 3.43) | 45.56 dB (47.39 / 42.49 / 46.79) | 0.61 |

![Multi-Scene 8-Mode Dashboard](results/scene_direct_dashboard.png)

![Bistro 1x Visual Comparison](results/scene_direct_bistro.png)

![Bistro 4x MSAA Visual Comparison](results/scene_direct_bistro_msaa4.png)

---

## 5. Runtime Procedural Content Generation (`universe_bench` & `planet_bench`)

Because the Vulkan Compute JTC-Direct-BC7 encoder compresses a 512x512 8-channel PBR texture directly from GPU storage images in ~2–3 ms with zero CPU readback, it doubles as a **runtime procedural texture baker** for infinite procedural worlds. Every rock, mineral, soil, bark, leaf atlas, eroded landscape, and 3D plant in `universe_bench` and `planet_bench` is synthesized on-GPU from compact 64-bit seeds (~0.4–3.0 KB of DNA per entire planet) and immediately compressed into hardware BC7 mip chains (~3.33 MB VRAM per 10-material world vs. 26.7 MB uncompressed).

### 5.1 Zero-Copy GPU PBR Material & Foliage Synthesizer (`src/universe_synth.hpp`)

All procedural textures are generated by a 2-pass Vulkan Compute synthesizer (`SHADER_UNIV_MAT_PASS1` + `SHADER_UNIV_MAT_PASS2`) straight into `RGBA8_UNORM` GPU images and fed zero-copy into `GpuJtcDirectEncoder::encode_gpu_image()` with Toksvig normal-to-roughness mip filtering:

- **Aperiodic GPU material synthesis (`aeolianRipplesTile`, `gradNoiseTile`, `voronoiExactTile`):** periodic C2 quintic gradient Perlin noise, 2-pass exact border-distance Voronoi, and a tileable **complex-phasor Gabor/Phacelle wavelet ripple field** (`aeolianRipplesTile`) generate bifurcating curving desert sand ripples with smooth leeward slip-faces, chiseled granite/gneiss/basalt cliff faces, pinching 2D Navajo-style cross-bedded sandstone with vertical manganese desert varnish, hydrothermal ore lodes, and mud desiccation cracks without periodic ruler banding.
- **Physical micro-element scatterer (`scatterShapesTile`):** scatters 3D pebbles, pine needles, twigs, dead leaves, clustered volcanic vesicles, and birch bark lenticels across the tileable heightfield with deterministic depth sorting.
- **Multi-scale heightfield derivatives & baked Horizon AO (Pass 2):** derives tangent normals via multi-scale Scharr filters (`±1, ±2, ±5 px`), computes 8-direction × 4-step heightfield Horizon AO (`HBAO`) plus Laplacian edge-wear curvature directly into albedo and roughness, and writes 8 channels (`RGB` albedo, `XY` normal, roughness, metallic/alpha-cutout, height/emissive/translucency).
- **Botanical foliage & blossom atlases:** synthesizes alpha-cutout broadleaf twigs, conifer pine boughs, serrated fern/palm fronds, and veined flower petals with subsurface translucency masks in the same 2-pass pipeline (`~2.27 ms/asset` average at 256x256; `~30–33 ms` warm bake to synthesize and BC7-encode all 10 512x512 world materials).

![32-Asset Procedural PBR Taxonomy Catalog](results/universe_taxonomy_catalog.png)

### 5.2 Runevision Phacelle Noise & Advanced Terrain Erosion (`src/universe_flora.hpp`, `src/universe_shaders.hpp`)

To give procedural worlds realistic branching mountain geology without iterative hydraulic simulation, `src/universe_flora.hpp` implements Rune Skovbo Johansen's stateless **Phacelle Noise & Advanced Terrain Erosion Filter** (March 2026, MPL-2.0):

- **Phacelle Noise (`phacelle_noise_cpu`):** evaluates a `4x4` jittered Worley cell neighborhood with Gaussian bell blending (`max(0, exp(-2r^2) - 0.01111)`), aligning cosine (height) and sine (derivative) stripes orthogonal to the local downhill gradient, with partial unit-circle normalization (`max(1 - normalization, length)`) to maintain crisp gully amplitudes without loopy cancellation spikes.
- **Stacked Fading, Straight Gullies & Parallel Ridge Map (`apply_runevision_erosion`):**
  - Feeds smooth C2 quintic gradient Perlin massifs (`grad_noise2_cpu` / `smooth_fbm2_cpu`) + rivers + calderas into 4–5 octaves of scale-invariant erosion (`strength * scale`, `lacunarity = 2.0`, `gain = 0.5`).
  - Uses altitude-mapped `fadeTarget` (`-1` in valleys, `+1` on peaks) with `ease_out` and `pow_inv(combiMask, detail)` stacked fading, separate ridge vs. crease edge rounding (`smooth_start`), unmasked `sign(sin)` straight-gully slope propagation for clean tributary branching, and `gullyWeight` peak sharpening.
  - Emits a parallel dendritic `ridgeMap` (`[-1, +1]`, `-1` in drainage creases, `+1` on exposed arêtes) without rounding or `gullyWeight`.
  - Applies geological shapers in physical order: pre-strata erosion on `Red Rock Mesa` cuts branching canyons straight through horizontal sandstone caprock benches, while wind-swept `Sahara Oasis` dunes and `Airless Ore` impact craters disable hydraulic erosion (`erosionStrength = 0`).
- **Multithreaded `512x512` Geomorphology & Camera-Warped Mesh:** `build_terrain_mesh` evaluates the `512x512` Phacelle-eroded heightfield across CPU threads, runs 6 sweeps of angle-of-repose **thermal erosion** to deposit realistic cliff-base talus/scree cones, and computes an `O(N)` bucket-sorted **D8 hydrological flow accumulation** map—packing `(height, talusNorm, flowNorm, ridgeMap01)` into a `512x512` `RGBA32F` GPU terrain map (`terrainHeightMap`). The rendered `512x512` mesh applies a smooth monotonic coordinate warp focused on the foreground/midground (~2.4× denser vertex spacing at zero extra triangle cost).
- **Material & Micro-Relief Shading (`mode == 0`):** `ridgeMap`, thermal `talusNorm`, and D8 `flowNorm` drive dendritic cavity AO, cliff-base scree aprons, wet glossy alluvial stream beds (or dry arid washes), alpine snow couloirs, and bare arête crests—paired with **3-step fast single-channel foreground Parallax Occlusion Mapping (`decodeHeightOnlyBC7`)**, Reoriented Normal Mapping (`blendRNM`), power-sharpened sparse rotated hex-tiling with exact chain-rule normal unrotation, zero-stretch 3D world-space biplanar cliff projection (`decodeBiplanar`), aperiodic 2D/3D cliff stratigraphy & vertical desert varnish, and a seamless symmetric `3x3` foreground GPU `phacelleMicro` pass for sub-meter rain rills on rocky slopes (`wRock > 0.22`).

### 5.3 SOTA Procedural Content: Space Colonization Trees, 3D SDF Dual-Contouring Geology & Self-Thinning Ecology (`src/universe_flora.hpp`, `src/universe_evolution.hpp`, `src/universe_synth.hpp`)

All Earth and extrapolated exoplanet flora are generated by one unified morphogenetic engine (`build_morpho_organism`) driven by compact `BotanyDNA` stage descriptors (`422–818 bytes/species`), derived continuously from `PlanetPhysics` (`insolation`, `hydrosphere`, `atmosphere`, `tectonics`, `wind`, `gravity`, `xenobiology`, `magmaHeat`):

- **3D Space Colonization + Leonardo da Vinci Pipe Model (`ORG_SPACE_COLONIZE`, Runions 2007 / Palubicki SIGGRAPH 2009):** broadleaf oaks, sprawling banyan mangroves, and weeping willows grow iteratively toward attraction points seeded across 5 asymmetric overlapping crown lobes, apply node relocation smoothing, compute structurally exact branch diameters bottom-up via Leonardo da Vinci's pipe law ($r^{2.35} = \sum r_{\text{child}}^{2.35}$), and sweep twist-free **Parallel-Transport generalized cylinder bark tubes** with terrain-conforming buttress roots. Terminal and intermediate twigs automatically receive 4-card cupped `ORG_SPRAY_CLUMP` foliage clouds, weeping curtains, or blossoms with **spherical volumetric canopy shape normals**, shell/height depth AO, and **dual-lobe botanical SSS**. Conifers grow real 3D drooping-to-upturned wooden primary boughs clothed in irregular needle pads.
- **3D Volumetric SDF + QEF Sharp-Feature Dual Contouring Geology (`build_sdf_monument`, Ju et al. SIGGRAPH 2002):** extracts genuine non-heightfield 3D rock formations via a `46×30×22` 3D SDF grid with secant edge refinement, 5-iteration clamped Gauss-Seidel QEF sharp-feature vertex placement, Worley `F2-F1` blocky fracture cleavage, and baked 3D volumetric cavity AO—creating hollow **Monument Valley stratified sandstone arches**, **undercut limestone karst bridges**, **chiseled basalt lava-tube arches**, **faceted sapphire glacial ice arches**, and **Houdini-style overhanging stratified cliff outcrops**, paired with Giant's Causeway **hexagonal basalt columns**, **sandstone hoodoos**, and **fallen nurse logs**.
- **Abiotic Viability & Self-Thinning Ecological Succession (`populate_planet_ecosystem`, Lane & Prusinkiewicz 2002 / Far Cry 5 GDC):** scores every terrain coordinate by slope, `ridgeMap` valley moisture, sun-aspect warmth, snowline altitude, and water proximity; runs a 3-generation plant community simulation (ancient old-growth champions → self-thinning mature stands → young forest-edge saplings), then layers shade-tolerant ferns, nurse-log halos, and sunlit meadow wildflowers using separate canopy-competition and trunk-exclusion priority radii.
- **SpeedTree-Style GPU Branch-Cluster & Material Atlases (`src/universe_synth.hpp`):** synthesizes 3-level bifurcating woody broadleaf branchlets with 28 overlapping varied leaves + inter-leaf drop-shadow AO, 9-shoot asymmetric feathered conifer boughs, sub-serrated compound ferns, double-ring ruffled veined blossoms, hierarchical lichen-plated bark, and starburst-spined cactus areoles at `2.29 ms/asset` on GPU.
- **Zero-CPU-geometry GPU Bézier meadow grass (`SHADER_UNIV_GRASS_CULL` / `SHADER_UNIV_GRASS_VERT`):** a compute pass scatters up to 65,536 world-locked candidate blades across an `84 m × 84 m` patch ahead of the camera using `terrainHeightMap`, clustering them into Voronoi tufts and culling by frustum, slope, water level, oasis shore band, snowline, and D8 drainage moisture (`vkCmdDrawIndirect`). The vertex shader procedurally evaluates a 5-segment tapered cubic Bézier 3D blade with wind sway, V-folded keel normals, and view-dependent blade thickening; the fragment shader blends root color seamlessly into the underlying BC7 terrain soil (`decodeAlbedoOnlyBC7`) with fast 4-tap PCF + cloud shadows and dual-lobe SSS.

![12-Species Unified-Grammar 3D Botany Showcase](results/universe_flora_showcase.png)

### 5.4 HDR Atmosphere, Shadows, PBR & Post-Processing (`src/universe_shaders.hpp`, `src/universe_bench.cpp`)

All worlds render into a linear **`R16G16B16A16_SFLOAT` HDR** target with full physical lighting and compute post-processing:

- **Early-Z depth pre-pass & VRAM mesh staging:** All scene vertex/index buffers are staged into `DEVICE_LOCAL` GDDR5 VRAM, opaque geometry fills the depth buffer via a vertex-only pre-pass (`pipeDepthPrepass`, `EQUAL` shade pass), and the volumetric skybox draws last with `LESS_OR_EQUAL` at `z = 1.0` so hardware Early-Z culls ~70% of occluded cloud pixels.
- **Volumetric clouds & Rayleigh/Mie sky:** 4-step billowy cumulus clouds (Beer-Powder + dual-lobe Henyey-Greenstein scattering with fast 2-octave sun optical depth), physical Rayleigh/Mie aerial perspective on distant ridges, and projected terrain/water cloud shadows (`evalCloudShadow`).
- **Combined 3-tier shadowing:** 2048×2048 IGN-rotated Vogel-Disk PCF shadow map (8-tap on terrain/boulders with backface early-out, 4-tap on high-overdraw grass & canopy foliage) + 5-step exponential GPU heightfield horizon ray-marched distant mountain self-shadows (`sampleTerrainHorizonShadow`) + 6-step screen-space micro sun contact shadows.
- **Energy-conserving PBR & sparse rotated hex-tiling:** Turquin 2019 Multi-Scattering GGX energy compensation, Lagarde specular AO, Charlie velvety grazing sheen, power-sharpened sparse `±40°` rotated hex-tiling with exact chain-rule normal unrotation, and analytical hemisphere/sun sky IBL.
- **Compute Post-Processing Pipeline:** Half-resolution (`960×540`) Jimenez 2016 horizon-based **GTAO + screen-space contact shadows** (`SHADER_UNIV_GTAO`) -> 4-mip Karis-weighted Jimenez COD:AW HDR Bloom pyramid (`SHADER_UNIV_BLOOM_DOWN` / `UP`) -> **AgX Punchy** filmic tonemapping with optical vignette and 1/255 IGN sRGB dithering (`SHADER_UNIV_POST_AGX`).

### 5.5 Nine Earth-to-Exoplanet Worlds (`universe_bench`, GTX 1650 @ 1920x1080)

All 9 worlds share the same geomorphology terrain engine, botany interpreter, GPU Bézier grass carpet, HDR AgX/Bloom/GTAO pipeline, and 10-material zero-copy JTC-Direct-BC7 material system (`3.33 MB` BC7 VRAM vs. `26.7 MB` uncompressed):

| World | Biome / Geomorphology & 3D SDF Landmarks | Warm Bake (10×512² Synth + BC7) | 1080p HDR Render (GTX 1650) | Scene Tris (+GPU Grass) | Total Planet DNA |
|---|---|---:|---:|---:|---:|
| Alpine Valley | Eroded glacial valley, self-thinning redwood/oak stands & nurse logs | 126.5 ms (cold) / ~32 ms | 19.90 ms (50 FPS) | 1,309k + grass | 2,906 B |
| Guilin Karst | Eroded limestone monoliths, SDF karst sea-arch, bamboo & space-colonized willows | 31.9 ms | 9.74 ms (103 FPS) | 1,550k + grass | 1,824 B |
| Red Rock Mesa | Pre-strata canyons, 3D SDF sandstone arch, hoodoos & Worley strata outcrops | 32.6 ms | 11.14 ms (90 FPS) | 726k + grass | 1,798 B |
| Sahara Oasis | Barchan sand dunes, desert yardangs, palm oasis & shoreline reeds | 31.7 ms | 10.65 ms (94 FPS) | 869k + reeds | 1,112 B |
| Mangrove Atoll | Coastal creek erosion, water-wading space-colonized banyans & palms | 31.0 ms | 10.16 ms (98 FPS) | 1,712k + grass | 2,352 B |
| Basalt Caldera | 3D SDF basalt lava-tube arch, hexagonal basalt columns & obsidian crystals | 32.1 ms | 7.45 ms (134 FPS) | 704k + sedge | 1,402 B |
| Cryo Glacier | Eroded methane-ice valley, faceted 3D SDF glacier ice arch & seracs | 30.0 ms | 9.45 ms (106 FPS) | 556k | 426 B |
| Xeno Twilight | Bioluminescent karst, 3D SDF grotto arch, goblet-lanterns & crystal reefs | 32.2 ms | 10.45 ms (96 FPS) | 1,189k + grass | 2,352 B |
| Airless Ore | Multi-scale impact craters, Worley fractured breccia & quartz outcrops | 32.4 ms | 6.47 ms (155 FPS) | 566k | 426 B |

![9-World Earth-to-Exoplanet Eroded Procedural Gallery](results/universe_worlds_gallery.png)

### 5.6 Orbit-to-Ground Quadtree Terrain & Procedural Solids (`planet_bench`)

`planet_bench` (`src/planet_quadtree.hpp`, `src/planet_shaders.hpp`, `src/proc_materials.hpp`) benchmarks streaming on-demand JTC-Direct-BC7 tile baking and runtime terrain deformation from orbit down to ground level:

- **Streaming tile pool & dynamic edit rebake:** bakes 52 visible `256x256` terrain tiles on demand at `1.85 ms/tile` (`0.09 ms` height/splat synth + `0.12 ms` GPU upload + `1.65 ms` JTC-Direct-BC7 encode) and rebakes 4 crater-deformed tiles in `8.99 ms` (`2.25 ms/tile`), using `7.90 MB` VRAM total (`3.10 MB` 512² palette + `4.80 MB` tile pool) vs. `56.0 MB` uncompressed (`7.1x` smaller) and `14.0 MB` `BC1+BC5+BC1`.
- **Latent-space variance-preserving hex-tiling & biplanar solids:** tiles BC7 materials in linear latent space (preserving exact hardware anisotropic filtering) and renders cut 3D rock/wood solids with analytical blue-noise micro-grain at 46–50 dB rendered PSNR vs. uncompressed ground truth (`1.15–2.97 ms` orbit-to-plateau, `12.48 ms` close-up ground solids at 1080p).

![Orbit-to-Ground Procedural Planet Showcase](results/planet_descent_showcase.png)

---

## 6. More about how it works

If you have written a shader that samples an albedo map, a normal map, and a roughness/metallic map, you have all the background needed to understand how JTC-Direct-BC7 works.

### Compressing PBR Textures Separately Wastes Space

In a standard renderer, one material (say a brick wall) is stored as three separate compressed textures:

- Albedo (RGB) in BC1 (4 bpp) — prone to banding and blocky edges.
- Normal (XY) in BC5 (8 bpp) — two high-precision channels.
- Roughness + Metallic in BC1 or BC5 (4–8 bpp) — often mostly constant or tightly tied to the brick/mortar pattern.

That totals 16–20+ bpp before mipmaps, and each texture compressor works blind to the other two. On real materials, wherever brick meets mortar, albedo, normal, and roughness all change at the same pixels. Storing that same edge layout in three independent block-compressed textures spends a large share of the VRAM budget repeating the same geometry.

### Rotating Channels Together with PCA / KLT

Think of each texel as an 8-number point `(R, G, B, Nx, Ny, Roughness, Metallic, Aux)`. Just as JPEG converts RGB to YCbCr (one brightness channel plus two lower-energy color-difference channels), PCA / KLT computes the best custom 8x8 rotation matrix for each individual material.

After rotating the 8 correlated PBR channels into 8 uncorrelated latent channels `L0..L7`:

- `L0..L3` capture almost all of the sharp visual detail (typically 96–99% of total variance).
- `L4..L7` contain mostly gentle residual detail—and on simpler materials (painted plaster, glass, monotone metal), `L4..L7` are close to zero.

We pack `L0..L3` into one standard 4-channel BC7 texture ("Plane 0", 8 bpp) and `L4..L7` into a second BC7 texture ("Plane 1") whose resolution matches how much detail is actually left in `L4..L7`:

- 1x1 constant (8 bpp base): `L4..L7` carry almost no detail, so Plane 1 is dropped and the shader skips the second texture fetch altogether (149 of 196 Bistro materials qualify).
- 1/4x (8.5 bpp base) or 1/2x (10 bpp base): `L4..L7` vary smoothly across the surface, so Plane 1 is stored at quarter or half resolution.
- 1x (16 bpp base): complex multi-material surfaces get full resolution on both planes (31 of 196 Bistro materials).

### A Linear Decoder Works Well on GPUs

To turn the 8 latent values `(s0, s1)` back into `(R, G, B, Nx, Ny, Rough, Metal)` inside the shader, you could use a small neural network (like NTC) or a nonlinear polynomial (like NNTC). The tradeoff is how GPUs filter textures.

A GPU's Texture Mapping Unit (TMU) performs 16x anisotropic and trilinear filtering in dedicated hardware, averaging up to 32 neighboring texels before returning a single `vec4`. With a nonlinear decoder, `decode(average(texels)) != average(decode(texels))`, so hardware filtering in latent space introduces artifacts at grazing angles unless you switch to stochastic filtering plus TAA or pay for multiple shader decodes per pixel.

With a purely linear decoder (`output = M0 * s0 + M1 * s1 + bias`), filtering and decoding commute exactly:

$$
M \cdot \bigl(\text{avg}(s)\bigr) + b \;=\; \text{avg}\bigl(M \cdot s + b\bigr).
$$

The shader issues one or two ordinary `textureGrad()` calls—getting full hardware BC7 decompression, mipmapping, and 16x anisotropic filtering—and reconstructs all PBR channels in 14 `dot()` instructions. On Sponza and Bistro 1x, `JTC-Direct-BC7 (Adaptive)` shades faster than standard `BC1+BC5+BC1` (0.92 ms vs 1.05 ms on Sponza; 1.01 ms vs 1.02 ms on Bistro) because most materials issue 1–2 texture fetches instead of 3 and read 40% less VRAM.

### Optimizations

1. Spatial-frequency subspace split and GPU 35-partition search: instead of splitting `L0..L3` vs `L4..L7` by global variance alone, the encoder measures within-4x4-block variance so sharp edges always land in full-res Plane 0 while smooth gradients go to Plane 1. For full-res `1x+1x` materials, `SHADER_DIR_ENC_PART35` tests all 35 ways to divide 8 channels into two 4-channel BC7 blocks so loud independent modes (like albedo brightness and normal X) do not fight over the same BC7 block endpoints.
2. PBR-space weighted BC7 with a 72-flip Hamiltonian walk: inside a BC7 block, `L0` typically has far more visual impact than `L3`. Passing each latent channel's exact PBR sensitivity weight $\omega_k$ into the BC7 encoder (Modes 1, 3, 4, 5, 6, 7) directs endpoints and index bits toward channels that matter visually. To keep 2-subset BC7 modes (Modes 1, 3, 7) fast on GPU, the 32 primary 2-region partition patterns are traversed in minimum-Hamming order (`BC7_P2_WALK32`), flipping on average 2 pixels per step (72 flips total vs 466 naive, 6.5x fewer ops).
3. Multi-mip hardware-TMU ridge regression refit: immediately after compressing the textures to BC7, a compute pass samples the live BC7 `VkImage`s through the hardware bilinear sampler across Mips 0, 1, and 2 and solves a 9x9 least-squares (ridge) system on the host (< 0.1 ms) for the optimal `(M0, M1, bias)` matrix. This cleans up systematic BC7 quantization, outlier clipping, and upsampling bias across the mip chain at zero runtime cost.
4. RD-Adaptive per-material resolution: a lightweight multi-mip rate-distortion formula predicts the error and VRAM cost of 1x1, 1/4x, 1/2x, and 1x Plane 1 directly from the Pass-1 covariance stats before BC7 encoding begins, automatically dropping Plane 1 on simple materials and reserving full `1x+1x` for complex ones.
5. Fast `fp32` Vulkan Compute encoder (5–7 ms/material): packing inputs as `RGBA8_UNORM` with double-buffered async CPU prefetch (overlapping the next material's pack with the current GPU encode), reducing `STATS`/`RIDGE` on-GPU to sub-1 KB readbacks, using linear-time `nth_element` quantile clipping, and copying encoded BC7 blocks directly into target `VkImage`s keeps the entire Bistro scene at 1.0–1.4 s on a GTX 1650.

### Repository Map

| File | Role |
|---|---|
| `src/jtc_direct.hpp` | `JTC-Direct-BC7` CPU reference encoder, weighted KLT, BC4/BC5/BC7 packing, and ridge refit |
| `src/bc7_fast.hpp` | Weighted hardware-exact BC7 CPU encoder & decoder (Modes 1, 3, 4, 5, 6, 7) |
| `src/gpu_jtc_direct_enc.hpp` | Vulkan Compute GPU encoder (RD-Adaptive, `STATS`, `PART35`, `PROJECT`, `DOWNSAMPLE`, 72-flip `BC7`, multi-mip `RIDGE`) |
| `src/scene_bench.cpp` | 3D Sponza & Bistro visibility-buffer benchmark (1x & 4x MSAA, 8 modes) |
| `src/scene_shaders.hpp` | GLSL shaders for visibility pass, 4x MSAA surface merging, Uncompressed, BCn, `JTC-Direct-BC7` (w/ single-fetch fast path), NNTC, and `JTC-8ch+LRU` |
| `src/nntc_scene_helper.hpp` | Upstream `nntc_encode` (CUDA/CPU) scene harness, disk caching, and DDS/JSON loader |
| `src/jtc8_codec.hpp`, `src/gpu_jtc8_enc.hpp` | Companion ultra-low-bitrate `JTC-8ch` virtual-texturing codec & Vulkan GPU encoder |
| `src/universe_genomes.hpp`, `src/universe_evolution.hpp` | Physics-driven `PlanetPhysics`, `TerrainDNA` (with Runevision erosion controls), `MaterialGenome`, and `BotanyDNA` evolution |
| `src/universe_synth.hpp` | 2-pass Vulkan Compute PBR material & foliage synthesizer (C2 Perlin, exact Voronoi, micro-scatter, Scharr normals, HBAO) |
| `src/universe_flora.hpp` | Runevision Phacelle Noise & Advanced Terrain Erosion Filter, parallel `512x512` terrain mesh builder, and single-grammar 3D botany engine |
| `src/universe_shaders.hpp`, `src/universe_bench.cpp` | 1080p planetary renderer (biplanar cliffs, `ridgeMap` dendritic shading, GPU `phacelleMicro`, pahoehoe lava, clouds/auroras) & 9-world benchmark |
| `src/proc_materials.hpp`, `src/planet_quadtree.hpp`, `src/planet_shaders.hpp`, `src/planet_bench.cpp` | Orbit-to-ground quadtree terrain tile baker, dynamic edit rebaker, variance-preserving latent hex-tiling, and 3D procedural solids benchmark |
| `scripts/download_assets.py` | Optional on-demand downloader for Khronos Sponza (~51 MB) and Amazon Lumberyard Bistro (~2.1 GB) |
| `scripts/plot_scene_direct.py`, `scripts/plot_sponza_gpu_vs_nntc.py`, `scripts/plot_gpu_encoder_profile.py` | Pure-PIL benchmark dashboards, GPU encoder breakdown & visual error-map generators |
| `scripts/plot_universe_bench.py`, `scripts/plot_planet_bench.py` | Pure-PIL procedural taxonomy, 9-world gallery, 12-species botany showcase, and orbit-to-ground planet benchmark plotters |
