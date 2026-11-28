# JTC-Direct-BC7 — Hardware-Native Linear Joint Texture Compression for PBR Materials

**JTC-Direct-BC7** is a zero-cache, random-access joint PBR texture compression codec and high-speed Vulkan Compute GPU encoder. It compresses an entire 7–8 channel PBR material stack (`Albedo RGB`, `Normal XY`, `Roughness`, `Metallic`, optional `AO/Height`) into **two standard `VK_FORMAT_BC7_UNORM_BLOCK` mip chains** (or **a single `1×` BC7 chain** for low-rank materials in RD-Adaptive mode) plus a **304-byte per-material affine decode record**, decoded inline in the fragment/compute shader via **14 `dot4` instructions** with full hardware `16×` anisotropic and trilinear filtering.

On an **NVIDIA GeForce GTX 1650** (`1920×1080`, `16×` anisotropic filtering):
- **Ultra-Fast Vulkan Compute GPU Encoding**: Encodes and uploads all **26 Sponza materials in `0.15–0.23 s`** (`6–9 ms/mat` — **`5,700×` to `8,200×` faster** than upstream `NNTC-Default` CUDA `1,313.3 s` on the exact same GPU) and all **196 Amazon Lumberyard Bistro materials (`160.8 Mpx`) in `1.0–1.4 s`** (`5.1–7.1 ms/mat` — **`112×` faster than 16-thread CPU** and **`5.1×` faster than uploading uncompressed RGBA8 (`5.6 s`)**!).
- **RD-Adaptive Per-Material Resolution (`JTC-Direct-BC7 Adaptive`)**: Automatically chooses `1x1` (single-fetch!), `1/4x`, `1/2x`, or `1x` for Plane 1 per material via a multi-mip rate-distortion model. On Bistro `1×` & `4× MSAA`, **Adaptive uses `265.0 MB` (`13.19 bpp` — `5.4%` LESS VRAM than NNTC)** while beating `NNTC (c0=2, c1=4)` by **`+5.92` to `+6.07 dB`** (`50.10–50.18 dB` vs `44.03–44.26 dB`), shading **`27–29%` faster**, and beating `HW-BC1+BC5+BC1` (`440.7 MB`) by **`+3.71` to `+3.76 dB`** with **`39.9%` less VRAM**.
- **Strict Pareto Dominance Across All Bitrates**:
  - **`1x+1/4x` (`11.93–12.34 bpp`)**: Beats `NNTC` (`13.93–14.34 bpp`) by **`+4.01` to `+5.08 dB`** while using **`14.0–14.4%` LESS VRAM**, and even beats `HW-BC1+BC5+BC1` (`22 bpp`) at **45% less VRAM**.
  - **`1x+1/2x` (`13.93–14.34 bpp`, exact VRAM match to NNTC)**: Beats `NNTC-Default` by **`+3.79 dB`** on Sponza and `NNTC` by **`+4.93` to `+5.11 dB`** on Bistro, shading **`23–38%` faster**.
  - **`1x+1x` (`21.93–22.34 bpp`, exact VRAM match to `HW-BC1+BC5+BC1`)**: Reaches **`49.90 dB`** on Sponza and **`53.74–53.78 dB`** on Bistro (`+4.68` to **`+7.36 dB`** over `HW-BC1+BC5+BC1`).

---

## 1. Upstream Credits & Attribution

This project builds directly upon ideas, baselines, assets, and libraries from the graphics community:

- **NNTC — Non-Neural / Neural-Inspired Multi-Scale Texture Compression** ([`richgel999/nntc`](https://github.com/richgel999/nntc) by **Richard Geldreich, Jr.**): Primary inspiration for multi-scale latent-plane PBR material packing (`c0=2` full-res BC5 + `c1=4` quarter-res RGBA8) and the reference CPU/CUDA encoder (`nntc_encode`) used for all head-to-head comparisons in this repository.
- **Random-Access Neural Compression of Material Textures (NTC)** (**Karthik Vaidyanathan, Marco Salvi, Bartlomiej Wronski, Tomas Akenine-Möller, Pontus Ebelin, Aaron Lefohn** — NVIDIA Research, *ACM SIGGRAPH 2023*): Foundational work demonstrating joint random-access compression of multi-channel PBR material sets with per-material learned decoders.
- **3D Benchmark Scenes**:
  - **Sponza (glTF 2.0 PBR)**: Originally modeled by **Frank Meinl (Crytek)**, PBR glTF conversion via the **Khronos Group glTF Sample Assets**.
  - **Amazon Lumberyard Bistro**: Originally created by **Amazon Lumberyard** and distributed via **NVIDIA ORCA** (Open Research Content Archive, CC-BY 4.0).
- **Third-Party Libraries & Toolchains**:
  - [`stb_image.h`](https://github.com/nothings/stb) by **Sean Barrett** (public domain / MIT).
  - [`cgltf.h`](https://github.com/jkuhlmann/cgltf) by **Johannes Kuhlmann** (MIT).
  - **Vulkan 1.2** and **Google `shaderc` (`libshaderc`)** for runtime GLSL-to-SPIR-V shader compilation.
  - **NVIDIA CUDA Toolkit** (optional; used only to compile and benchmark upstream `nntc_encode --backend cuda`).

---

## 2. Algorithm & Optimizations (Expert Overview)

### 2.1 Core Formulation: Hardware-Commutative Linear Latent Compression

Let a material's PBR texel vector at coordinate $\mathbf{x}$ be

$$
\mathbf{y}(\mathbf{x}) \in [0, 1]^8 = \bigl[R, G, B,\; \tfrac{n_x + 1}{2},\; \tfrac{n_y + 1}{2},\; \text{Roughness},\; \text{Metallic},\; \text{Aux}\bigr]^T,
$$

with perceptual/shading channel weights $\mathbf{w} = [1.15,\, 1.15,\, 1.15,\, 1.35,\, 1.35,\, 1.0,\, 1.0,\, w_7]^T$ (`w_7 = 0` when only 7 channels are active).

Unlike nonlinear neural decoders (e.g., NTC's per-texel MLPs) or nonlinear cross-scale selectors (e.g., NNTC's `c0`/`c1` bilinear/quadratic interactions), **JTC-Direct-BC7** restricts the runtime decoder to a **purely affine transform** over two hardware-compressed `VK_FORMAT_BC7_UNORM_BLOCK` texture planes:

$$
\hat{\mathbf{y}}(\mathbf{u}) = \mathbf{M}_0\,\mathbf{s}_0(\mathbf{u}) + \mathbf{M}_1\,\mathbf{s}_1(\mathbf{u}) + \mathbf{b},
$$

where $\mathbf{s}_0(\mathbf{u}), \mathbf{s}_1(\mathbf{u}) \in [0, 1]^4$ are returned directly by hardware `textureGrad()` with `16×` anisotropic trilinear filtering.

**Why linearity matters on GPU hardware:**
1. **Exact Anisotropic Commutation**: Because any linear operator $L$ commutes with convex filter kernels $K$ ($L(K * \mathbf{s}) = K * L(\mathbf{s})$), the GPU's fixed-function TMU performs full `16×` anisotropic and trilinear filtering *before* decoding with zero filtering artifacts and zero multi-tap shader reconstruction.
2. **Zero Cache, Zero Indirection, Zero Register Spill**: Unlike tile-based virtual-texturing codecs (such as our companion `JTC-8ch+LRU` in `src/jtc8_codec.hpp`), there is no page table, no LRU cache, no tile-discovery pass, and no software decode pass.
3. **Single-Fetch Fast Path + 14 `dot4`s Total Shader Cost**: Each material stores a 304-byte `DirectBC7Mat` SSBO record (`vec4 M0[8]`, `vec4 M1[8]`, `vec4 biasLo`, `vec4 biasHi`, `uvec4 meta`). Dequantization (`lo`, `hi - lo`) and the inverse KLT transform are completely pre-baked into $(\mathbf{M}_0, \mathbf{M}_1, \mathbf{b})$. When `Adaptive` selects a `1×1` constant Plane 1 (`meta.x != 0u`), the runtime shader **skips the `texPlane1` fetch completely**, shading the entire 7–8 channel PBR material from a **single BC7 texture lookup**:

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
- **`JTC-Direct-BC7 (1x+1/4x)`**: Plane 0 at `1×` (`8 bpp`) + Plane 1 at `1/4×` (`0.5 bpp`) = **`8.5 bpp` base / `11.33 bpp` with mips** (`11.93–12.34 bpp` effective with 1-bit alpha masks).
- **`JTC-Direct-BC7 (1x+1/2x)`**: Plane 0 at `1×` (`8 bpp`) + Plane 1 at `1/2×` (`2 bpp`) = **`10.0 bpp` base / `13.33 bpp` with mips** (`13.93–14.34 bpp` effective — exact VRAM match to `NNTC c0=2, c1=4`).
- **`JTC-Direct-BC7 (Adaptive)`** *(default flagship)*: Automatically chooses `1x1` (`8 bpp`), `1/4x` (`8.5 bpp`), `1/2x` (`10 bpp`), or `1x` (`16 bpp`) per material via Lagrangian RD optimization (`--adaptive-lambda`, default `1.5e-5`). On Bistro (`196` mats), this splits into `149× 1x1, 16× 1/4x, 0× 1/2x, 31× 1x` (`13.19 bpp` effective — smaller and faster than `1x+1/2x`, yet **`+0.96` to `+0.99 dB` higher PSNR**!).
- **`JTC-Direct-BC7 (1x+1x)`**: Both planes at `1×` = **`16.0 bpp` base / `21.33 bpp` with mips** (`21.93–22.34 bpp` effective — exact VRAM match to `HW-BC1+BC5+BC1`).

### 2.2 Subspace Geometry, Channel Partitioning & Exact PBR-Space BC7 Weights

1. **Spatial-Frequency-Aware Eckart–Young Subspace Split (`1x+1/2x`, `1x+1/4x`, `Adaptive`)**:
   - In Pass 1 (`STATS`), the GPU simultaneously computes the total weighted covariance $\boldsymbol{\Sigma}_w$, the within-$4\times 4$-block high-frequency covariance $\boldsymbol{\Sigma}_{\text{hi},4}$, and (for `1/4x` / `Adaptive`) the within-$8\times 8$-block covariance $\boldsymbol{\Sigma}_{\text{hi},8}$.
   - For reduced-resolution Plane 1 modes (`1/2x` or `1/4x`), Plane 0's 4-channel basis is chosen as the top-4 eigenvectors of the spatial-frequency high-pass covariance (maximizing fine-detail preservation at full resolution), while Plane 1 carries the complementary orthogonal subspace whose energy lives primarily at low spatial frequencies!
   - Furthermore, within each 4-channel subspace, we diagonalize the within-$4\times 4$-block covariance so BC7's shared block endpoints see uncorrelated local ramps.
2. **Exact GPU 35-Partition Solver for `1x+1x` (`SHADER_DIR_ENC_PART35`)**:
   - When both planes are full resolution (`1x+1x` or `Adaptive` choosing `1x`), putting two loud, uncorrelated modes in the *same* 4-channel BC7 block forces them to fight over shared endpoints/indices.
   - Instead of a fixed `[0,2,4,6] / [1,3,5,7]` interleave, a dedicated GPU compute shader evaluates **all $\binom{8}{4}/2 = 35$ complementary 4+4 channel partitions** directly from sampled $4\times 4$ blocks and selects the exact partition minimizing combined BC7 block rank-1 residual across both planes — 100% on GPU with zero CPU pixel reads.
3. **RD-Optimal Outlier Clipping via $O(N)$ Tail `std::nth_element`**:
   - Each latent channel $z_k$ is normalized to $[0, 1]$ using an RD-optimal quantile range $[\text{lo}_k, \text{hi}_k]$ that balances tail clipping distortion against interior BC7 quantization step size, computed in linear time via `std::nth_element` over strided GPU samples (replacing full sorts).
4. **Exact PBR-Space BC7 Error Metric**:
   - A unit quantization error $\Delta u_k$ in normalized latent channel $k$ induces weighted PBR MSE proportional to:

$$
\omega_k = \left\|\mathbf{D}_w \mathbf{W}_{:,k}\right\|_2^2 \cdot \bigl(\text{hi}[k] - \text{lo}[k]\bigr)^2.
$$

   - Passing $\omega_k$ directly into every BC7 mode/endpoint/partition error evaluation turns every $4\times 4$ block decision into direct weighted PBR-space distortion minimization.

### 2.3 Multi-Mip Hardware-TMU `9×9` Ridge Regression Refit

After encoding all mips to `VK_FORMAT_BC7_UNORM_BLOCK` and copying them directly into the target GPU images, we sample the **live hardware-decoded BC7 images** through `sampLinearClamp` across **Mips 0, 1, and 2** simultaneously (computing exact $2\times 2$ and $4\times 4$ box-filtered ground truth in shared memory on the fly) and accumulate the `9×9` normal equations for $\boldsymbol{\phi}(\mathbf{x}) = [\mathbf{s}_0(\mathbf{x}),\, \mathbf{s}_1(\mathbf{x}),\, 1]^T$:

$$
\left(\frac{1}{N}\sum_{\mathbf{x}} \boldsymbol{\phi}(\mathbf{x})\boldsymbol{\phi}(\mathbf{x})^T + \lambda \mathbf{I}_9\right) \mathbf{A}^T = \frac{1}{N}\sum_{\mathbf{x}} \boldsymbol{\phi}(\mathbf{x})\mathbf{y}(\mathbf{x})^T, \qquad \lambda = 10^{-6}.
$$

A single-workgroup GPU reduction (`SHADER_DIR_ENC_REDUCE`) collapses all workgroup sums into a **single 480-byte host readback**, and the host solves the `9×9` `fp64` system in `< 0.1 ms`. This simultaneously cancels BC7 quantization bias, outlier clipping bias, and half/quarter-res bilinear upsampling bias across all mip levels — recovering ~`0.5–1.2 dB` with zero runtime cost.

### 2.4 High-Speed Vulkan Compute GPU Encoder (`src/gpu_jtc_direct_enc.hpp`)

Our pure-`fp32` Vulkan Compute pipeline underwent 9 systematic optimization stages, accelerating full-Bistro (`196` materials, `160.8 Mpx`) `Adaptive` encoding on GTX 1650 from **`15.4 s` → `1.1 s`** (`14.0×` GPU speedup, **`112×` faster than 16-thread CPU**, and **`5.1×` faster than uploading uncompressed RGBA8 (`5.6 s`)**):

1. **`RGBA8_UNORM` Input Staging + Double-Buffered Async CPU Prefetch**: Packing PBR inputs as `2 × RGBA8_UNORM` (halving upload bandwidth and shader VRAM reads) and overlapping the next material's CPU pack into a persistently mapped second staging slot *while* the GPU executes Submit 3 cuts CPU pack stalls from `162 ms → 2 ms`.
2. **Strided Multi-Mip `STATS` + Single-Workgroup GPU Reduction**: Striding $16\times 16$ tiles to a fixed `~256×256` spatial budget for large textures and collapsing workgroup accumulators on-GPU shrinks host readbacks to `< 1 KB` (`sub1: 1,100 ms → 236 ms`).
3. **100% GPU 35-Partition Solver (`PART35`) + Fused `PROJECT`**: Runs exact 35-partition search inside Submit 2 with zero CPU pixel reads (`sub2: 900 ms → 61 ms`).
4. **72-Flip Minimum-Hamming Hamiltonian Walk BC7 Shader (Modes 1, 3, 4, 5, 6, 7)**:
   - Evaluates **Modes 1, 3, 4, 5, 6, and 7** per $4\times 4$ block with lossless Mode-6 flat-block early-out and smart Mode-4/7 error gating.
   - Replaces brute-force 64-partition subset recomputation with a **32-partition minimum-Hamming Hamiltonian walk (`BC7_P2_WALK32`)** requiring only **72 incremental pixel add/remove flips** (vs 466 naive = **`6.5×` fewer operations**) to screen all primary 2-subset partitions before refining only the top 2 candidates across Modes 1, 3, and 7!
   - Deduplicates 4-level and 8-level 3D/1D least-squares line fits across Mode 5 and Mode 4 rotations.
   - Copies all encoded BC7 mips directly into target `VK_FORMAT_BC7_UNORM_BLOCK` `VkImage`s via `vkCmdCopyBufferToImage` (zero CPU round-trip).
   - Cuts the Bistro BC7 compute pass from **`9,500 ms → 465 ms` (`20.4×` faster!)**.
5. **Multi-Mip `RIDGE` + Single-Row 480 B Readback**: Runs in the same Submit 3 command buffer right after `vkCmdCopyBufferToImage` (`63 ms` total across all 196 Bistro materials).

![Vulkan Compute GPU Encoder Optimization & Bistro Pareto Frontier](results/gpu_encoder_speedup.png)

### 2.5 3D Benchmark Pipeline & Companion Codecs

- **Visibility-Buffer Deferred Shading (`src/scene_bench.cpp`, `src/scene_shaders.hpp`)**: Renders `1920×1080` 60-frame flythroughs with `16×` anisotropic filtering, hardware shadow maps, and exact screen-space UV partial derivatives (`dUVdx`, `dUVdy`) reconstructed from triangle vertices.
- **4× MSAA Coplanar Surface-Merging**: Compacts multi-sample visibility edges into an indirect-dispatched compute pass (`vkCmdDispatchIndirect`) while merging coplanar triangle samples sharing a material/normal surface so interior pixels shade at `1×` and edge pixels only shade unique surfaces.
- **Companion `JTC-8ch + LRU` Codec (`src/jtc8_codec.hpp`, `src/gpu_jtc8_enc.hpp`)**: Ultra-low-bitrate (`4.4–9.8 bpp`) 8-channel KLT + tile-entropy + GPU LRU virtual-texturing codec (`2.31 ms` per `1024×1024` material on GTX 1650 GPU) for contrasting zero-cache hardware-BC7 decoding against tile-cached virtual texturing.

---

## 3. Build & Benchmark Commands

### Prerequisites

- **OS / Compiler**: Linux with `g++` supporting C++20 (`-std=c++20 -O3 -march=native`).
- **Vulkan**: Vulkan 1.2 driver + headers (`libvulkan-dev`) and Google `shaderc` (`libshaderc-dev`).
- **Python 3** (for optional asset downloads, charts & visual comparisons): `numpy`, `Pillow` (`PIL`) for plotting (`download_assets.py` uses Python stdlib only).
- **Optional 3D Scene Assets** (excluded from git so cloning stays lightweight): fetched on demand via `scripts/download_assets.py` into `assets/sponza/` (~51 MB) and `assets/bistro/` (~2.1 GB). Standalone `./jtc_bench` requires **no external assets** (it generates procedural PBR materials).
- **Optional (for NNTC head-to-head comparison)**: Clone and build [`richgel999/nntc`](https://github.com/richgel999/nntc) at `/tmp/nntc/build/nntc_encode`.

### Building `jtc_bench` and `scene_bench`

```bash
# Build both standalone micro-benchmark (jtc_bench) and full 3D scene benchmark (scene_bench)
make all

# Or build just the 3D scene benchmark
make scene_bench
```

### Downloading Optional 3D Scene Assets

`scene_bench` automatically skips any scene whose assets are not present on disk:

```bash
# Lightweight quick start: Khronos Sponza (~51 MB)
python3 scripts/download_assets.py --sponza

# Full benchmark suite: add Amazon Lumberyard Bistro (~2.1 GB)
python3 scripts/download_assets.py --bistro

# Or download both at once (~2.15 GB)
python3 scripts/download_assets.py --all
```

### Running the 3D Scene Benchmarks

```bash
# Full comparison on Sponza & Bistro (1x, 1920x1080, 16x Aniso) including Adaptive, 1x+1/2x, 1x+1x
./scene_bench

# Include 1x+1/4x ultra-low-VRAM operating point as well
./scene_bench --direct-quarter

# Sponza only
./scene_bench --sponza-only --direct-quarter --csv results/scene_summary.csv

# Bistro 4x MSAA full comparison (all 8 modes)
./scene_bench --bistro-only --msaa4 --direct-quarter --csv results/scene_summary_msaa4.csv

# Sponza full comparison against NNTC's high-quality DEFAULT preset (20 rounds, k=4, bc-refine=4)
./scene_bench --sponza-only --nntc-default --csv results/scene_summary_sponza_nntc_default.csv

# Fast JTC-Direct-BC7 GPU-only run (skip NNTC and JTC-8ch)
./scene_bench --direct-only --direct-quarter

# Sweep RD-Adaptive lambda (smaller = higher quality / more 1x mats; larger = lower VRAM / more 1x1 mats)
./scene_bench --direct-only --adaptive-lambda 1.5e-5

# Force CPU encoder for JTC-Direct-BC7 (for CPU vs Vulkan Compute GPU encode speedup measurement)
./scene_bench --direct-only --cpu-direct
```

**Available `scene_bench` CLI flags:**
- `--sponza-only`, `--bistro-only`: Run a single scene.
- `--msaa4`: Enable 4× MSAA 2-pass visibility buffer with coplanar surface-merging.
- `--direct-only`, `--nntc-only`, `--bcn-only`, `--jtc-only`: Isolate specific codec(s) against the Uncompressed reference.
- `--direct-quarter`: Also benchmark `JTC-Direct-BC7 (1x+1/4x)`.
- `--direct-adaptive`, `--adaptive-lambda <val>` (default `1.5e-5`): Configure RD-Adaptive Plane-1 resolution selection.
- `--no-direct`, `--no-nntc`, `--no-jtc`, `--skip-uncomp`: Skip individual modes.
- `--cpu-direct`: Use the multi-threaded CPU encoder instead of the default Vulkan Compute GPU encoder for `JTC-Direct-BC7`.
- `--nntc-default`: Run NNTC with its full default solver preset (cached separately in `/tmp/nntc_scene_cache/<scene>_default`).
- `--frames N` (default `60`), `--max-dim N` (default `1024`), `--csv <path>`.

### Optional: Building Upstream `nntc_encode` with CUDA on Turing (`sm_75`, e.g., GTX 1650)

Upstream `richgel999/nntc` defaults to CUDA `12.4` and `sm_80+`. On CUDA `12.0` + GTX 1650 (`sm_75`):
1. In `/tmp/nntc/CMakeLists.txt`, set `find_package(CUDAToolkit 12.0 REQUIRED)` and `CUDA_ARCHITECTURES "75"`.
2. In `/tmp/nntc/src/init.cu`, change the device capability check from `prop.major >= 8` to `(prop.major > 7) || (prop.major == 7 && prop.minor >= 5)`.
3. Configure & build:
   ```bash
   cmake -S /tmp/nntc -B /tmp/nntc/build -DCMAKE_BUILD_TYPE=Release
   cmake --build /tmp/nntc/build -j
   ```
`src/nntc_scene_helper.hpp` automatically detects CUDA support via `nntc_encode --help-advanced` + `nvidia-smi` and runs `--backend cuda` (1 GPU worker to avoid 4 GB VRAM contention), falling back to 4 parallel `--backend cpu` workers when CUDA is unavailable.

### Regenerating Charts & Visual Diff Sheets

```bash
# Multi-scene 8-mode dashboard & 7-mode per-scene visual comparison sheets (Sponza 1x, Bistro 1x & 4x MSAA)
python3 scripts/plot_scene_direct.py

# Sponza GPU-to-GPU (JTC-Direct-BC7 Vulkan vs NNTC-Fast/Default CUDA) chart & Frame-30 error strip
python3 scripts/plot_sponza_gpu_vs_nntc.py

# Vulkan Compute GPU encoder speedup progression, Bistro Pareto & 1.09 s pipeline breakdown
python3 scripts/plot_gpu_encoder_opt.py
```

---

## 4. Benchmark Results & Screenshots

All measurements below were captured on an **NVIDIA GeForce GTX 1650** (`sm_75`, 4 GB VRAM) + **AMD Ryzen 7 5800HS** (16 threads) at **`1920×1080`**, **`16×` anisotropic filtering**, 60-frame camera flythroughs. Frame times are medians over steady-state frames `1..59`. Rendered PSNR and MAE (`0..255`) are averaged over frames `0`, `30`, and `59` against `Uncompressed-RGBA8`.

### 4.1 Same-GPU Encode Speed (`NVIDIA GeForce GTX 1650`)

| Codec & Backend | Bitrate (w/ mips) | Per-Material Avg | Full Sponza (`26` mats, `25.2 Mpx`) | Full Bistro (`196` mats, `160.8 Mpx`) | Speed vs `NNTC-Default` |
|---|---:|---:|---:|---:|---:|
| **`JTC-Direct-BC7 (1x+1/4x)` (Vulkan GPU)** | **`11.93–12.34 bpp`** | **`5.1 ms`** (Bistro) / **`5.7 ms`** (Sponza) | **`0.15 s`** | **`1.0 s`** | **`~8,750×` faster** |
| **`JTC-Direct-BC7 (1x+1/2x)` (Vulkan GPU)** | **`13.93–14.34 bpp`** | **`5.4 ms`** (Bistro) / **`6.2 ms`** (Sponza) | **`0.16 s`** | **`1.1 s`** | **`~8,200×` faster** |
| **`JTC-Direct-BC7 (Adaptive)` (Vulkan GPU)** | **`13.19–16.92 bpp`** | **`5.6 ms`** (Bistro) / **`9.0 ms`** (Sponza) | **`0.23 s`** | **`1.1 s`** | **`~5,700×` faster** |
| **`JTC-Direct-BC7 (1x+1x)` (Vulkan GPU)** | `21.93–22.34 bpp` | **`7.1 ms`** (Bistro) / **`8.7 ms`** (Sponza) | **`0.23 s`** | **`1.4 s`** | **`~5,700×` faster** |
| `Uncompressed-RGBA8` (Raw Upload Only) | `107.26–107.67 bpp` | `28.6 ms` | `0.7 s` | `5.6 s` | — |
| `HW-BC1+BC5+BC1` (CPU Encode + Upload) | `21.93–22.33 bpp` | `41.3 ms` | `1.2 s` | `8.1 s` | — |
| `JTC-Direct-BC7 (1x+1/2x)` (16-thr CPU) | `13.93 bpp` | `631 ms` | — | `123.7 s` | `~87×` |
| `NNTC-Fast` (`--rounds 8 --k 0`, CUDA) | `14.34 bpp` | `6,623 ms` (`6.62 s`) | `~159 s` | — | `~8.3×` |
| `NNTC-Default` (`--rounds 20 --k 4`, CUDA) | `14.34 bpp` | `54,700 ms` (`54.7 s`) | **`1,313.3 s` (`21.9 min`)** | — | `1.0×` |

> **Why is `JTC-Direct-BC7` >5,700× faster than NNTC CUDA (and 5× faster than uploading uncompressed textures!)?** Upstream `nntc_encode` performs iterative conjugate-gradient / sparse solves and multi-round BC5 analysis-by-synthesis with heavy `fp64` arithmetic (where consumer Turing GPUs have `1/32` `fp64` rate). `JTC-Direct-BC7` is a closed-form, pure-`fp32` Vulkan Compute pipeline with `RGBA8_UNORM` double-buffered staging, a 72-flip Hamiltonian-walk BC7 shader, direct BC7→`VkImage` GPU copies, and a single `< 0.1 ms` `fp64` `9×9` host ridge solve. Because compressed BC7 mipmaps are `8×` smaller than `RGBA8` mipmaps, encoding + uploading on the GPU finishes **5× faster** than transferring raw uncompressed textures over PCIe!

### 4.2 Sponza (`1920×1080`, `1×`, `16×` Aniso — 26 PBR Materials)

| Mode | VRAM (MB) | Eff. bpp | Encode Time (GTX 1650) | Steady Frame (Vis + Shade) | Avg Render PSNR (`f0 / f30 / f59`) | Render MAE |
|---|---:|---:|---:|---:|---:|---:|
| `Uncompressed-RGBA8` | `338.8` | `107.67` | `0.7 s` upload | `1.66 ms` (`0.49 + 1.15`) | Reference | `0.00` |
| `HW-BC1+BC5+BC1` | `70.3` | `22.33` | `1.2 s` CPU+up | `1.54 ms` (`0.48 + 1.05`) | `45.22 dB` (`45.86 / 45.04 / 44.74`) | `0.94` |
| `NNTC-Fast (c0=2, c1=4)` | `45.1` | `14.34` | `~159 s` CUDA | `1.72 ms` (`0.46 + 1.25`) | `41.33 dB` (`40.80 / 40.80 / 42.40`) | `1.21` |
| `NNTC-Default (c0=2, c1=4)` | `45.1` | `14.34` | `1,313.3 s` CUDA | `2.00 ms` (`0.48 + 1.52`) | `41.85 dB` (`41.00 / 40.99 / 43.55`) | `1.13` |
| **`JTC-Direct-BC7 (1x+1/4x)`** | **`38.8`** | **`12.34`** | **`0.15 s` GPU** | **`1.40 ms` (`0.46 + 0.92`)** | **`45.34 dB` (`44.70 / 45.67 / 45.66`)** | **`0.76`** |
| **`JTC-Direct-BC7 (1x+1/2x)`** | **`45.1`** | **`14.34`** | **`0.16 s` GPU** | **`1.40 ms` (`0.46 + 0.94`)** | **`45.64 dB` (`44.98 / 46.03 / 45.91`)** | **`0.72`** |
| **`JTC-Direct-BC7 (Adaptive)`** | **`53.2`** | **`16.92`** | **`0.23 s` GPU** | **`1.38 ms` (`0.45 + 0.92`)** | **`46.00 dB` (`45.56 / 46.72 / 45.73`)** | **`0.72`** |
| **`JTC-Direct-BC7 (1x+1x)`** | **`70.3`** | **`22.34`** | **`0.23 s` GPU** | **`1.44 ms` (`0.46 + 0.95`)** | **`49.90 dB` (`49.94 / 49.61 / 50.14`)** | **`0.43`** |
| `JTC-8ch + LRU` | `135.7` (`30.9+104.9`) | `9.82` | `1.5 s` | `3.97 ms` (`Shade 1.67`) | `44.11 dB` (`44.85 / 43.23 / 44.24`) | `0.97` |

![Sponza 3D Full GPU-to-GPU Comparison](results/sponza_gpu_vs_nntc_default.png)

![Sponza Frame 30 Visual & Error Map Comparison](results/sponza_visual_diff_nntc_default_vs_direct.png)

![Crytek Sponza 7-Mode PBR Visual Comparison](results/scene_direct_sponza.png)

### 4.3 Bistro (`1920×1080`, `1×` and `4× MSAA`, `16×` Aniso — 196 PBR Materials)

#### Bistro `1×`
| Mode | VRAM (MB) | Eff. bpp | Encode Time (GTX 1650) | Steady Frame (Vis + Shade) | Avg Render PSNR (`f0 / f30 / f59`) | Render MAE |
|---|---:|---:|---:|---:|---:|---:|
| `Uncompressed-RGBA8` | `2,155.6` | `107.26` | `5.6 s` upload | `3.60 ms` (`2.44 + 1.16`) | Reference | `0.00` |
| `HW-BC1+BC5+BC1` | `440.7` | `21.93` | `8.1 s` CPU+up | `3.48 ms` (`2.43 + 1.02`) | `46.39 dB` (`46.50 / 44.03 / 48.65`) | `0.75` |
| `NNTC (c0=2, c1=4)` | `280.0` | `13.93` | cached | `3.85 ms` (`2.42 + 1.43`) | `44.03 dB` (`50.36 / 37.06 / 44.66`) | `0.74` |
| **`JTC-Direct-BC7 (1x+1/4x)`** | **`239.8`** | **`11.93`** | **`1.0 s` GPU** | **`3.49 ms` (`2.44 + 1.06`)** | **`49.11 dB` (`50.71 / 45.62 / 50.99`)** | **`0.39`** |
| **`JTC-Direct-BC7 (1x+1/2x)`** | **`279.9`** | **`13.93`** | **`1.1 s` GPU** | **`3.51 ms` (`2.41 + 1.09`)** | **`49.14 dB` (`50.73 / 45.62 / 51.07`)** | **`0.38`** |
| **`JTC-Direct-BC7 (Adaptive)`** | **`265.0`** | **`13.19`** | **`1.1 s` GPU** | **`3.41 ms` (`2.42 + 1.01`)** | **`50.10 dB` (`50.66 / 47.67 / 51.99`)** | **`0.36`** |
| **`JTC-Direct-BC7 (1x+1x)`** | **`440.7`** | **`21.93`** | **`1.4 s` GPU** | **`3.50 ms` (`2.41 + 1.09`)** | **`53.74 dB` (`55.61 / 50.72 / 54.91`)** | **`0.20`** |
| `JTC-8ch + LRU` | `225.2` (`120.4+104.9`) | `5.99` | `9.7 s` | `4.93 ms` (`Shade 1.49`) | `45.32 dB` (`47.39 / 42.01 / 46.56`) | `0.62` |

#### Bistro `4× MSAA` (Surface-Merged Visibility Buffer)
| Mode | VRAM (MB) | Eff. bpp | Encode Time (GTX 1650) | Steady Frame (Vis + Shade) | Avg Render PSNR (`f0 / f30 / f59`) | Render MAE |
|---|---:|---:|---:|---:|---:|---:|
| `Uncompressed-RGBA8` | `2,155.6` | `107.26` | `5.5 s` upload | `5.49 ms` (`3.39 + 2.05`) | Reference | `0.00` |
| `HW-BC1+BC5+BC1` | `440.7` | `21.93` | `7.8 s` CPU+up | `5.06 ms` (`3.37 + 1.66`) | `46.42 dB` (`46.50 / 44.19 / 48.57`) | `0.75` |
| `NNTC (c0=2, c1=4)` | `280.0` | `13.93` | cached | `5.86 ms` (`3.41 + 2.47`) | `44.26 dB` (`50.37 / 37.59 / 44.83`) | `0.73` |
| **`JTC-Direct-BC7 (1x+1/4x)`** | **`239.8`** | **`11.93`** | **`1.0 s` GPU** | **`5.25 ms` (`3.40 + 1.87`)** | **`49.16 dB` (`50.72 / 45.83 / 50.92`)** | **`0.38`** |
| **`JTC-Direct-BC7 (1x+1/2x)`** | **`279.9`** | **`13.93`** | **`1.0 s` GPU** | **`5.33 ms` (`3.40 + 1.90`)** | **`49.19 dB` (`50.74 / 45.83 / 51.01`)** | **`0.38`** |
| **`JTC-Direct-BC7 (Adaptive)`** | **`265.0`** | **`13.19`** | **`1.1 s` GPU** | **`5.14 ms` (`3.32 + 1.81`)** | **`50.18 dB` (`50.66 / 47.81 / 52.07`)** | **`0.36`** |
| **`JTC-Direct-BC7 (1x+1x)`** | **`440.7`** | **`21.93`** | **`1.4 s` GPU** | **`5.35 ms` (`3.41 + 1.92`)** | **`53.78 dB` (`55.61 / 50.73 / 54.99`)** | **`0.20`** |
| `JTC-8ch + LRU` | `225.2` (`120.4+104.9`) | `5.99` | `10.9 s` | `8.21 ms` (`Shade 3.43`) | `45.56 dB` (`47.39 / 42.49 / 46.79`) | `0.61` |

![Multi-Scene 8-Mode Dashboard](results/scene_direct_dashboard.png)

![Bistro 1x Visual Comparison](results/scene_direct_bistro.png)

![Bistro 4x MSAA Visual Comparison](results/scene_direct_bistro_msaa4.png)

---

## 5. Deep Dive for Intermediate Programmers

If you've written a shader that samples an albedo map, a normal map, and a roughness/metallic map, you already have all the background needed to understand how `JTC-Direct-BC7` works and why every optimization in it matters.

### Step 1: Why Compressing PBR Textures Separately Wastes Space

In a standard game engine, a single brick wall material is stored as **three separate compressed textures**:
- **Albedo (RGB)** in `BC1` (4 bpp) — loses subtle color gradients and gets blocky around edges.
- **Normal (XY)** in `BC5` (8 bpp) — stores two high-precision channels.
- **Roughness + Metallic** in `BC1` or `BC5` (4–8 bpp) — often mostly constant or tightly correlated with the brick/mortar pattern.

Total: **16 to 20+ bpp** (before mipmaps), and each compressor works **blind** to the other textures! Yet look at any real material: wherever the brick ends and the mortar begins, **albedo, normal, and roughness all change at the exact same pixels**. Storing that same mortar edge three separate times in three separate block-compressed textures wastes a huge fraction of your VRAM budget.

### Step 2: Rotating Channels Together with PCA / KLT — And Choosing Plane 1 Resolution Per Material

Think of each texel as an **8-number point** `(R, G, B, Nx, Ny, Roughness, Metallic, Aux)`.
If you've ever heard of converting `RGB` to `YCbCr` (brightness + two color-difference channels) in JPEG, **PCA / KLT (Karhunen–Loève Transform)** is the exact same idea—except instead of using a fixed `RGB -> YCbCr` formula, we compute the **best custom 8×8 rotation matrix for each individual material**.

What happens after we rotate our 8 correlated PBR channels into 8 uncorrelated "latent" channels `L0..L7`?
- **`L0, L1, L2, L3`** capture almost all of the sharp visual detail (usually ~96–99% of the material's total variance: the main brick/mortar luminance, dominant normal relief, primary hue axis, and roughness contrast).
- **`L4, L5, L6, L7`** contain mostly gentle, low-energy residual detail (tiny color shifts, minor roughness variation, subtle secondary normal variation)—and for many materials (like simple painted plaster, glass, or monotone metal), **`L4..L7` are practically zero!**

In **RD-Adaptive mode**, the encoder checks how much energy actually lives in `L4..L7` for each material and automatically picks one of four Plane 1 sizes:
- **`1×1` (constant, `8 bpp` base)**: `L4..L7` carry almost no detail—store *no* Plane 1 texture at all, and skip the second texture fetch in the shader! (149 of 196 Bistro materials qualify!)
- **`1/4×` (`8.5 bpp` base)** or **`1/2×` (`10 bpp` base)**: `L4..L7` vary gently across space—store Plane 1 at quarter or half resolution.
- **`1×` (`16 bpp` base)**: Complex multi-material surfaces (like ornate tiles or rich cobblestone) get full resolution on both planes (`31` of `196` Bistro materials), spending bits exactly where the eye notices them.

### Step 3: Why a *Linear* Decoder Is a GPU Superpower

To turn the 8 latent numbers `(s0, s1)` back into `(R, G, B, Nx, Ny, Rough, Metal)` inside your fragment/compute shader, you might ask: *"Why not use a small neural network (MLP) like NTC, or a nonlinear polynomial like NNTC?"*

Here is the catch with GPUs: **GPU Texture Mapping Units (TMUs) are insanely fast at `16×` anisotropic and trilinear filtering**, which averages up to 32 neighboring texels in dedicated silicon before returning a single `vec4`.
- If your decoder is **nonlinear** (say, a neural network with `ReLU` activations), then `decode(average(texels)) != average(decode(texels))`. Filtering in latent space creates shimmer or wrong colors, AND you have to run dozens of shader instructions per pixel (which slows down shading and increases register pressure).
- If your decoder is **purely linear** (`output = M0 * s0 + M1 * s1 + bias`), then **math works in your favor**:

$$
M \cdot \bigl(\text{avg}(s)\bigr) + b \;=\; \text{avg}\bigl(M \cdot s + b\bigr).
$$
  You just issue **one or two ordinary `textureGrad()` calls**—the GPU's hardware TMU handles BC7 decompression, mipmap selection, and `16×` anisotropic filtering at full speed—and then **14 `dot()` instructions** reconstruct the entire PBR material! On Sponza and Bistro `1×`, `JTC-Direct-BC7 (Adaptive)` actually shades **faster than standard `BC1+BC5+BC1`** (`0.92 ms` vs `1.05 ms` on Sponza; `1.01 ms` vs `1.02 ms` on Bistro), because most materials need only **1 or 2 texture fetches** instead of **3** (`Albedo` + `Normal` + `Rough/Metal`) and read **40% less VRAM**.

### Step 4: Five Key Optimizations That Deliver Both +6 dB Quality and 1.1 s GPU Encoding

1. **Spatial-Frequency Subspace Split & Exact GPU 35-Partition Search**:
   Instead of splitting `L0..L3` vs `L4..L7` by global variance alone, we measure *within-4×4-block* high-frequency variance so sharp edges always land in full-res Plane 0 while smooth gradients go to Plane 1. For full-res `1x+1x` materials, a GPU compute shader tests all **35 ways** to split 8 channels into two 4-channel BC7 blocks (`SHADER_DIR_ENC_PART35`) so independent loud channels (like albedo brightness and normal X) never fight over the same BC7 block endpoints.

2. **PBR-Space Weighted BC7 Encoding with a 72-Flip Hamiltonian Walk**:
   Not all 4 channels inside a `BC7` block are equally important! We compute the exact visual sensitivity weight $\omega_k$ of each latent channel and pass it into our BC7 encoder (`Modes 1, 3, 4, 5, 6, 7`). To keep 2-subset BC7 modes (`Modes 1, 3, 7`) blazingly fast on the GPU, we pre-ordered the 32 primary BC7 2-region partition patterns into a **minimum-Hamming Hamiltonian walk**: stepping from one pattern to the next flips on average only **2 pixels** instead of re-summing all 16 (`72` flips total vs `466` naive — a **`6.5×` speedup** inside the inner loop!).

3. **Multi-Mip Hardware-TMU Ridge Regression Refit (Closed-Form Calibration)**:
   Right after compressing the textures to BC7, we ask the GPU to sample the *actual compressed BC7 textures* through its real hardware bilinear sampler across **Mips 0, 1, and 2** and solve a tiny `9×9` least-squares (ridge regression) system to find the **single best decoding matrix `(M0, M1, bias)`** that minimizes error against the uncompressed ground truth. It takes `< 0.1 ms` on the host, adds **zero** runtime shader cost, and cleans up systematic BC7 quantization and upsampling bias across the whole mip chain.

4. **RD-Adaptive Per-Material Resolution & Single-Fetch Fast Path**:
   A lightweight multi-mip rate-distortion formula predicts the exact error and VRAM cost of `1x1`, `1/4x`, `1/2x`, and `1x` Plane 1 directly from the Pass-1 covariance stats—before a single BC7 block is encoded! Simple materials drop Plane 1 entirely, saving both VRAM and a runtime texture fetch, while hero textures automatically get full `1x+1x` quality.

5. **1.1 s Pure-`fp32` Vulkan Compute Pipeline (`5×` Faster Than Raw Texture Upload)**:
   Combining `RGBA8_UNORM` double-buffered async CPU prefetch (overlapping the next material's staging pack while the GPU encodes the current one), strided `STATS`/`RIDGE` reductions collapsing to a **480-byte** host readback, linear-time `nth_element` outlier clipping, and direct `vkCmdCopyBufferToImage` BC7 uploads brings all **196 Bistro materials** down to **`1.0–1.4 s`** (`5.1–7.1 ms/material`) on a mid-range GTX 1650!

### Repository Map

| File | Role |
|---|---|
| `src/jtc_direct.hpp` | `JTC-Direct-BC7` CPU reference encoder, weighted KLT, BC4/BC5/BC7 packing, and ridge refit |
| `src/bc7_fast.hpp` | Weighted hardware-exact BC7 CPU encoder & decoder (Modes 1, 3, 4, 5, 6, 7) |
| `src/gpu_jtc_direct_enc.hpp` | High-speed Vulkan Compute GPU encoder (RD-Adaptive, `STATS`, `PART35`, `PROJECT`, `DOWNSAMPLE`, 72-flip `BC7`, multi-mip `RIDGE`) |
| `src/scene_bench.cpp` | 3D Sponza & Bistro visibility-buffer benchmark (1× & 4× MSAA, 8 modes) |
| `src/scene_shaders.hpp` | GLSL shaders for visibility pass, 4× MSAA surface merging, Uncompressed, BCn, `JTC-Direct-BC7` (w/ single-fetch fast path), NNTC, and `JTC-8ch+LRU` |
| `src/nntc_scene_helper.hpp` | Upstream `nntc_encode` (CUDA/CPU) scene harness, disk caching, and DDS/JSON loader |
| `src/jtc8_codec.hpp`, `src/gpu_jtc8_enc.hpp` | Companion ultra-low-bitrate `JTC-8ch` virtual-texturing codec & Vulkan GPU encoder |
| `scripts/download_assets.py` | Optional on-demand downloader for Khronos Sponza (~51 MB) and Amazon Lumberyard Bistro (~2.1 GB) |
| `scripts/plot_scene_direct.py`, `scripts/plot_sponza_gpu_vs_nntc.py`, `scripts/plot_gpu_encoder_opt.py` | Pure-PIL benchmark dashboards, GPU encoder breakdown & visual error-map generators |
