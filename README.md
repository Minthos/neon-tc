# JTC-Direct-BC7 — Hardware-Native Linear Joint Texture Compression for PBR Materials

**JTC-Direct-BC7** is a zero-cache, random-access joint PBR texture compression codec and Vulkan Compute GPU encoder. It compresses an entire 7–8 channel PBR material stack (`Albedo RGB`, `Normal XY`, `Roughness`, `Metallic`, optional `AO/Height`) into **two standard `VK_FORMAT_BC7_UNORM_BLOCK` mip chains** plus a **288-byte per-material affine decode matrix**, decoded inline in the fragment/compute shader via **14 `dot4` instructions** with full hardware `16×` anisotropic and trilinear filtering.

On an **NVIDIA GeForce GTX 1650** (`1920×1080`, `16×` anisotropic filtering):
- At **identical VRAM** (`14.34 bpp`, `45.1 MB` on Sponza / `279.9 MB` on Bistro), **`JTC-Direct-BC7 (1x+1/2x)`** outperforms upstream **NNTC (`c0=2, c1=4`)** by **`+3.67 dB`** (Sponza vs NNTC-Default) to **`+5.08 dB`** (Bistro 4× MSAA), shades **35–39% faster**, and encodes **`1,094×` faster on the same GPU** (`1.2 s` Vulkan Compute vs `1,313.3 s` / `21.9 min` CUDA `sm_75`).
- Compared to standard **`HW-BC1+BC5+BC1`** (`22.33 bpp`), **`JTC-Direct-BC7 (1x+1/2x)`** uses **`35.8%` less VRAM** while delivering **higher rendered PSNR** (`+0.30 dB` on Sponza, `+2.92 dB` on Bistro 4× MSAA) and **faster or comparable shading**. At matching **`22.34 bpp`** VRAM, **`JTC-Direct-BC7 (1x+1x)`** reaches **`49.74–53.46 dB`** (`+4.5` to `+7.0 dB` over `HW-BC1+BC5+BC1`).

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
3. **14 `dot4`s Total Shader Cost**: Each material stores only a 288-byte `DirectBC7Mat` SSBO record (`vec4 M0[8]`, `vec4 M1[8]`, `vec4 biasLo`, `vec4 biasHi`). Dequantization (`lo`, `hi - lo`) and the inverse KLT transform are completely pre-baked into $(\mathbf{M}_0, \mathbf{M}_1, \mathbf{b})$:

```glsl
vec4 s0 = textureGrad(texPlane0[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy);
vec4 s1 = textureGrad(texPlane1[nonuniformEXT(matId)], vs.uv, vs.dUVdx, vs.dUVdy);

DirectBC7Mat dm = directMats[matId];
#define DROW(R) (dot(dm.M0[R], s0) + dot(dm.M1[R], s1))
vec3 albSrgb = vec3(DROW(0), DROW(1), DROW(2)) + dm.biasLo.rgb;
vec2 nxy     = (vec2(DROW(3), DROW(4)) + vec2(dm.biasLo.a, dm.biasHi.r)) * 2.0 - 1.0;
float rough  = DROW(5) + dm.biasHi.g;
float metal  = DROW(6) + dm.biasHi.b;
```

Two bandwidth/quality operating points are supported:
- **`JTC-Direct-BC7 (1x+1/2x)`**: Plane 0 at `1×` (`8 bpp` base) + Plane 1 at `1/2×` (`2 bpp` base) = **`10.0 bpp` base / `13.33 bpp` with full mip chain** (`14.34 bpp` effective on Sponza including 1-bit alpha masks) — an exact VRAM match to `NNTC (c0=2, c1=4)`.
- **`JTC-Direct-BC7 (1x+1x)`**: Both planes at `1×` = **`16.0 bpp` base / `21.33 bpp` with full mip chain** — matching `HW-BC1+BC5+BC1` VRAM (`22.34 bpp` effective on Sponza).

### 2.2 Weighted 8×8 KLT, Mode Interleaving, and Exact PBR-Space BC7 Weights

1. **Weighted Full-Rank KLT**: On Mip 0, we compute the mean $\boldsymbol{\mu}$ and weighted covariance $\boldsymbol{\Sigma}_w = \mathbf{D}_w \boldsymbol{\Sigma} \mathbf{D}_w$ (with $\mathbf{D}_w = \operatorname{diag}(\mathbf{w})$), extract all 8 orthonormal eigenvectors $\{\mathbf{v}_k\}_{k=0}^7$ via Jacobi eigendecomposition, and form the forward projection $\mathbf{F}_k = \mathbf{v}_k^T \mathbf{D}_w^2$ and synthesis columns $\mathbf{W}_{:,k} = \mathbf{v}_k$.
2. **BC7 Channel-Partitioning Layout**:
   - In **`1x+1/2x`** mode, the top 4 eigenvectors `[0, 1, 2, 3]` are packed into full-resolution Plane 0, while the lower-energy tail `[4, 5, 6, 7]` are box-downsampled to half-resolution Plane 1.
   - In **`1x+1x`** mode, eigenvectors are **interleaved** `[0, 2, 4, 6]` in Plane 0 and `[1, 3, 5, 7]` in Plane 1. Because BC7 Modes 4/5/6/7 share endpoint/index budgets across 4 channels within a $4\times 4$ block, separating the top two orthogonal high-energy modes (typically Albedo Luma and Normal X/Y) across *different* BC7 blocks eliminates cross-channel endpoint contention and yields a substantial PSNR jump (`+0.8` to `+1.5 dB`).
3. **Robust Percentile Normalization**: Each latent channel $z_k$ is mapped to $[0, 1]$ using the `[0.05%, 99.95%]` empirical quantiles (`lo[k]`, `hi[k]`) estimated over up to `65,536` strided texels, preventing isolated texel outliers from collapsing BC7 quantization precision.
4. **Exact PBR-Space BC7 Error Metric**: Because BC7 operates on normalized $[0,1]^4$ planes, a unit quantization error $\Delta u_k$ in latent channel $k$ induces weighted PBR MSE proportional to:

$$
\omega_k = \left\|\mathbf{D}_w \mathbf{W}_{:,k}\right\|_2^2 \cdot \bigl(\text{hi}[k] - \text{lo}[k]\bigr)^2.
$$

   Passing $\omega_k$ directly into the BC7 mode/endpoint/index error evaluator turns every $4\times 4$ block decision into a direct weighted PBR-space distortion minimization.

### 2.3 Closed-Form Hardware-TMU `9×9` Ridge Regression Refit

After encoding all mips to `VK_FORMAT_BC7_UNORM_BLOCK` and copying them directly into the target GPU images, we do **not** keep the analytic inverse-KLT matrix $\mathbf{W}$. Instead, we sample the **live hardware-decoded BC7 images** through `sampLinearClamp` (capturing exact BC7 hardware interpolation, percentile clamping, and half-res bilinear upsampling of Plane 1 simultaneously) and accumulate the `9×9` normal equations for $\boldsymbol{\phi}(\mathbf{x}) = [\mathbf{s}_0(\mathbf{x}),\, \mathbf{s}_1(\mathbf{x}),\, 1]^T$:

$$
\left(\frac{1}{N}\sum_{\mathbf{x}} \boldsymbol{\phi}(\mathbf{x})\boldsymbol{\phi}(\mathbf{x})^T + \lambda \mathbf{I}_9\right) \mathbf{A}^T = \frac{1}{N}\sum_{\mathbf{x}} \boldsymbol{\phi}(\mathbf{x})\mathbf{y}(\mathbf{x})^T, \qquad \lambda = 10^{-6}.
$$

Solving this `9×9` system in `fp64` on the host takes `< 0.15 ms` and yields the globally optimal post-quantization affine decoder $(\mathbf{M}_0, \mathbf{M}_1, \mathbf{b})$, recovering ~`0.5–1.2 dB` over analytic KLT inversion with zero runtime cost.

### 2.4 5-Pass Vulkan Compute GPU Encoder (`src/gpu_jtc_direct_enc.hpp`)

All encoding runs in pure `fp32` Vulkan Compute in **3 command submissions per material** (pre-allocated reusable scratch images/buffers, 4-thread CPU staging pack, `HOST_CACHED` readback):

1. **Submit 1 — `STATS`**: `16×16` workgroup shared-memory tree reduction computing all 8 channel sums + 36 upper-triangular outer products (`44 floats/WG`). Host finishes the `8×8` covariance & Jacobi eigendecomposition in `< 0.1 ms`.
2. **Submit 2 — `PROJECT`**: Projects `imgY0`/`imgY1` (`RGBA16_UNORM`) into full-resolution `imgLat0`/`imgLat1` (`RGBA16F`) and writes `65,536` strided samples for `[0.05%, 99.95%]` quantile bounds.
3. **Submit 3 (single fused command buffer)** — **4 chained stages**:
   - **Pass 3 (`DOWNSAMPLE`)**: Generates the complete box-filtered mip chain for both latent planes on GPU (Plane 1 directly reuses mip `m + divShift` of `imgLat1`, eliminating duplicate downsampling).
   - **Pass 4 (`BC7`)**: Hardware-exact weighted BC7 compute encoder evaluating **Modes 4, 5, 6, and 7** per $4\times 4$ block:
     - *Lossless Mode-6 early-out*: Detects constant/near-flat blocks and emits an exact Mode-6 block immediately.
     - *Deduplicated line fits*: Computes 4-level and 8-level 3D/1D least-squares endpoint fits once per rotation (`rot ∈ {0..3}`) and reuses them across Mode 5 and both Mode 4 index modes (`idxMode ∈ {0, 1}`).
     - *64-partition algebraic variance screening for Mode 7*: Scores all 64 BC7 2-subset partitions using fast per-subset weighted variance bounds and runs full Mode-7 endpoint refinement only on the top candidates.
   - **Direct `vkCmdCopyBufferToImage`**: Copies every encoded BC7 mip directly from `bufBc7Out` into the caller's target `VK_FORMAT_BC7_UNORM_BLOCK` `VkImage`s — zero CPU staging round-trip.
   - **Pass 5 (`RIDGE`)**: Samples the just-uploaded hardware BC7 images via the TMU and reduces the 45-entry Gram upper triangle + 72-entry RHS cross-terms (`120 floats/WG`) into a `HOST_CACHED` readback buffer for the `< 0.15 ms` `fp64` `9×9` refit.

On Bistro (`196` materials, GTX 1650), this cuts total encoding time from **`123.7 s` (16-thread CPU)** to **`7.1 s` (Vulkan GPU, `36 ms/mat`, `17.4×` faster)** for `1x+1/2x`, and from **`177.4 s`** to **`9.2 s` (`47 ms/mat`, `19.3×` faster)** for `1x+1x`.

### 2.5 3D Benchmark Pipeline & Companion Codecs

- **Visibility-Buffer Deferred Shading (`src/scene_bench.cpp`, `src/scene_shaders.hpp`)**: Renders `1920×1080` 60-frame flythroughs with `16×` anisotropic filtering, hardware shadow maps, and exact screen-space UV partial derivatives (`dUVdx`, `dUVdy`) reconstructed from triangle vertices.
- **4× MSAA Coplanar Surface-Merging**: Compacts multi-sample visibility edges into an indirect-dispatched compute pass (`vkCmdDispatchIndirect`) while merging coplanar triangle samples sharing a material/normal surface so interior pixels shade at `1×` and edge pixels only shade unique surfaces.
- **Companion `JTC-8ch + LRU` Codec (`src/jtc8_codec.hpp`, `src/gpu_jtc8_enc.hpp`)**: Also included in the repo is an ultra-low-bitrate (`4.4–9.8 bpp`) 8-channel KLT + tile-entropy + GPU LRU virtual-texturing codec (`2.31 ms` per `1024×1024` material on GTX 1650 GPU) for contrasting random-access hardware-BC7 decoding against tile-cached virtual texturing.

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
# Full 6-mode comparison on Sponza & Bistro (1x, 1920x1080, 16x Aniso)
./scene_bench

# Sponza only (Uncompressed, HW BC1+BC5+BC1, JTC-Direct-BC7 GPU, NNTC-Fast, JTC-8ch+LRU)
./scene_bench --sponza-only --csv results/scene_summary.csv

# Bistro 4x MSAA full comparison
./scene_bench --bistro-only --msaa4 --csv results/scene_summary_msaa4.csv

# Sponza full comparison against NNTC's high-quality DEFAULT preset (20 rounds, k=4, bc-refine=4)
./scene_bench --sponza-only --nntc-default --csv results/scene_summary_sponza_nntc_default.csv

# Fast JTC-Direct-BC7 GPU-only run (skip NNTC and JTC-8ch)
./scene_bench --direct-only

# Force CPU encoder for JTC-Direct-BC7 (for CPU vs Vulkan Compute GPU encode speedup measurement)
./scene_bench --direct-only --cpu-direct
```

**Available `scene_bench` CLI flags:**
- `--sponza-only`, `--bistro-only`: Run a single scene.
- `--msaa4`: Enable 4× MSAA 2-pass visibility buffer with coplanar surface-merging.
- `--direct-only`, `--nntc-only`, `--bcn-only`, `--jtc-only`: Isolate specific codec(s) against the Uncompressed reference.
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
# Multi-scene 6-mode dashboard & per-scene visual comparison sheets
python3 scripts/plot_scene_direct.py

# Sponza GPU-to-GPU (JTC-Direct-BC7 Vulkan vs NNTC-Fast/Default CUDA) chart & Frame-30 error strip
python3 scripts/plot_sponza_gpu_vs_nntc.py
```

---

## 4. Benchmark Results & Screenshots

All measurements below were captured on an **NVIDIA GeForce GTX 1650** (`sm_75`, 4 GB VRAM) + **AMD Ryzen 7 5800HS** (16 threads) at **`1920×1080`**, **`16×` anisotropic filtering**, 60-frame camera flythroughs. Frame times are medians over steady-state frames `1..59` at cool GPU clocks. Rendered PSNR and MAE (`0..255`) are averaged over frames `0`, `30`, and `59` against `Uncompressed-RGBA8`.

### 4.1 Same-GPU Encode Speed (`NVIDIA GeForce GTX 1650`)

| Codec & Backend | Bitrate (w/ mips) | Per-Material (`1024×1024`) | Full Sponza (`26` mats / `24` vis) | Full Bistro (`196` mats) | Relative Speed vs `NNTC-Default` |
|---|---:|---:|---:|---:|---:|
| **`JTC-8ch` (Vulkan Compute GPU)** | `4.42 bpp` base | **`2.31 ms`** | — | — | `~23,600×` |
| **`JTC-Direct-BC7 (1x+1/2x)` (Vulkan GPU)** | **`14.34 bpp`** | **`46 ms`** (Sponza) / **`36 ms`** (Bistro) | **`1.2 s`** | **`7.1 s`** | **`1,094×` faster** |
| **`JTC-Direct-BC7 (1x+1x)` (Vulkan GPU)** | `22.34 bpp` | **`58 ms`** (Sponza) / **`47 ms`** (Bistro) | **`1.5 s`** | **`9.2 s`** | **`876×` faster** |
| **`JTC-Direct-BC7 (1x+1/2x)` (16-thr CPU)** | `14.34 bpp` | `~631 ms` | — | `123.7 s` | `~87×` |
| **`NNTC-Fast` (`--rounds 8 --k 0 --bc-refine 1 --bc-outer 1`, CUDA)** | **`14.34 bpp`** | `6,623 ms` (`6.62 s`) | `~159 s` | — | `~8.3×` |
| **`NNTC-Default` (`--rounds 20 --k 4 --bc-refine 4 --bc-outer 2`, CUDA)** | **`14.34 bpp`** | `54,700 ms` (`54.7 s`) | **`1,313.3 s` (`21.9 min`)** | — | `1.0×` |

> **Why is NNTC CUDA ~1,000× slower on GTX 1650?** Upstream `nntc_encode` performs iterative conjugate-gradient / sparse solves and multi-round BC5 analysis-by-synthesis with substantial `fp64` arithmetic (where consumer Turing GPUs have `1/32` `fp64` rate across 14 SMs). `JTC-Direct-BC7` is a closed-form, pure-`fp32` Vulkan Compute pipeline with a single `< 0.15 ms` `fp64` `9×9` solve on the host.

### 4.2 Sponza (`1920×1080`, `1×`, `16×` Aniso — 26 PBR Materials)

| Mode | VRAM (MB) | Eff. bpp | Encode Time (GTX 1650) | Steady Frame (Vis + Shade) | Avg Render PSNR (`f0 / f30 / f59`) | Render MAE |
|---|---:|---:|---:|---:|---:|---:|
| `Uncompressed-RGBA8` | `338.8` | `107.67` | `0.8 s` upload | `1.66 ms` (`0.49 + 1.15`) | Reference | `0.00` |
| `HW-BC1+BC5+BC1` | `70.3` | `22.33` | `1.2 s` CPU+up | `1.56 ms` (`0.49 + 1.06`) | `45.22 dB` (`45.86 / 45.04 / 44.74`) | `0.94` |
| `NNTC-Fast (c0=2, c1=4)` | `45.1` | `14.34` | `~159 s` CUDA | `1.78 ms` (`0.46 + 1.32`) | `41.33 dB` (`40.80 / 40.80 / 42.40`) | `1.21` |
| `NNTC-Default (c0=2, c1=4)` | `45.1` | `14.34` | `1,313.3 s` CUDA | `2.00 ms` (`0.48 + 1.52`) | `41.85 dB` (`41.00 / 40.99 / 43.55`) | `1.13` |
| **`JTC-Direct-BC7 (1x+1/2x)`** | **`45.1`** | **`14.34`** | **`1.2 s` GPU** | **`1.39 ms` (`0.46 + 0.92`)** | **`45.52 dB` (`44.87 / 45.80 / 45.90`)** | **`0.74`** |
| **`JTC-Direct-BC7 (1x+1x)`** | **`70.3`** | **`22.34`** | **`1.5 s` GPU** | **`1.40 ms` (`0.45 + 0.93`)** | **`49.74 dB` (`49.76 / 49.41 / 50.06`)** | **`0.44`** |
| `JTC-8ch + LRU` | `135.7` (`30.9+104.9`) | `9.82` | `10.3 s` CPU | `3.73 ms` (`Shade 1.52`) | `44.11 dB` (`44.85 / 43.23 / 44.24`) | `0.97` |

![Sponza 3D Full GPU-to-GPU Comparison](results/sponza_gpu_vs_nntc_default.png)

![Sponza Frame 30 Visual & Error Map Comparison](results/sponza_visual_diff_nntc_default_vs_direct.png)

### 4.3 Bistro (`1920×1080`, `1×` and `4× MSAA`, `16×` Aniso — 196 PBR Materials)

#### Bistro `1×`
| Mode | VRAM (MB) | Eff. bpp | Steady Frame (Vis + Shade) | Avg Render PSNR (`f0 / f30 / f59`) | Render MAE |
|---|---:|---:|---:|---:|---:|
| `Uncompressed-RGBA8` | `2,155.6` | `107.26` | `3.58 ms` (`2.57 + 1.15`) | Reference | `0.00` |
| `HW-BC1+BC5+BC1` | `440.7` | `21.93` | `3.46 ms` (`2.42 + 1.02`) | `46.39 dB` (`46.50 / 44.03 / 48.65`) | `0.75` |
| `NNTC (c0=2, c1=4)` | `280.0` | `13.93` | `3.88 ms` (`2.44 + 1.43`) | `44.03 dB` (`50.36 / 37.06 / 44.66`) | `0.74` |
| **`JTC-Direct-BC7 (1x+1/2x)`** | **`279.9`** | **`13.93`** | **`3.53 ms` (`2.45 + 1.08`)** | **`49.23 dB` (`50.87 / 45.52 / 51.31`)** | **`0.38`** |
| **`JTC-Direct-BC7 (1x+1x)`** | **`440.7`** | **`21.93`** | **`3.53 ms` (`2.45 + 1.08`)** | **`53.37 dB` (`55.31 / 49.96 / 54.83`)** | **`0.21`** |
| `JTC-8ch + LRU` | `225.2` (`120.4+104.9`) | `5.99` | `4.93 ms` (`Shade 1.49`) | `45.31 dB` (`47.39 / 41.99 / 46.56`) | `0.62` |

*(With the Vulkan Compute GPU encoder on Bistro, `JTC-Direct-BC7 (1x+1/2x)` finishes all 196 materials in **`7.1 s`** with `f30 = 45.77 dB`, `f59 = 51.37 dB`; `1x+1x` finishes in **`9.2 s`** with `f30 = 50.83 dB`, `f59 = 55.03 dB`.)*

#### Bistro `4× MSAA` (Surface-Merged Visibility Buffer)
| Mode | VRAM (MB) | Eff. bpp | Steady Frame (Vis + Shade) | Avg Render PSNR (`f0 / f30 / f59`) | Render MAE |
|---|---:|---:|---:|---:|---:|
| `Uncompressed-RGBA8` | `2,155.6` | `107.26` | `5.49 ms` (`3.41 + 2.05`) | Reference | `0.00` |
| `HW-BC1+BC5+BC1` | `440.7` | `21.93` | `5.02 ms` (`3.35 + 1.68`) | `46.42 dB` (`46.50 / 44.19 / 48.57`) | `0.75` |
| `NNTC (c0=2, c1=4)` | `280.0` | `13.93` | `5.89 ms` (`3.39 + 2.47`) | `44.26 dB` (`50.37 / 37.59 / 44.83`) | `0.73` |
| **`JTC-Direct-BC7 (1x+1/2x)`** | **`279.9`** | **`13.93`** | **`5.20 ms` (`3.40 + 1.81`)** | **`49.34 dB` (`50.87 / 45.81 / 51.33`)** | **`0.38`** |
| **`JTC-Direct-BC7 (1x+1x)`** | **`440.7`** | **`21.93`** | **`5.19 ms` (`3.39 + 1.83`)** | **`53.46 dB` (`55.31 / 50.27 / 54.81`)** | **`0.21`** |
| `JTC-8ch + LRU` | `225.2` (`120.4+104.9`) | `5.99` | `8.23 ms` (`Shade 3.42`) | `45.56 dB` (`47.39 / 42.49 / 46.79`) | `0.61` |

![Multi-Scene 6-Mode Dashboard](results/scene_direct_dashboard.png)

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

### Step 2: Rotating Channels Together with PCA / KLT

Think of each texel as an **8-number point** `(R, G, B, Nx, Ny, Roughness, Metallic, Aux)`.
If you've ever heard of converting `RGB` to `YCbCr` (brightness + two color-difference channels) in JPEG, **PCA / KLT (Karhunen–Loève Transform)** is the exact same idea—except instead of using a fixed `RGB -> YCbCr` formula, we compute the **best custom 8×8 rotation matrix for each individual material**.

What happens after we rotate our 8 correlated PBR channels into 8 uncorrelated "latent" channels `L0..L7`?
- **`L0, L1, L2, L3`** capture almost all of the sharp visual detail (usually ~96–99% of the material's total variance: the main brick/mortar luminance, dominant normal relief, primary hue axis, and roughness contrast).
- **`L4, L5, L6, L7`** contain mostly gentle, low-energy residual detail (tiny color shifts, minor roughness variation, subtle secondary normal variation).

Because `L4..L7` carry so little high-frequency energy, we can store:
- **`Plane 0` (`L0..L3`)** at **full resolution (`1×`)** in one 4-channel `BC7` texture (`8 bpp`).
- **`Plane 1` (`L4..L7`)** at **half resolution (`1/2×`)** in a second 4-channel `BC7` texture (`2 bpp`, because half width × half height = `1/4` the pixels!).

Together, `8 + 2 = 10 bpp` base (`13.33 bpp` with full mipmaps)—**36% smaller than `BC1+BC5+BC1`**, yet every single texel still has all 8 latent dimensions available!

### Step 3: Why a *Linear* Decoder Is a GPU Superpower

To turn the 8 latent numbers `(s0, s1)` back into `(R, G, B, Nx, Ny, Rough, Metal)` inside your fragment/compute shader, you might ask: *"Why not use a small neural network (MLP) like NTC, or a nonlinear polynomial like NNTC?"*

Here is the catch with GPUs: **GPU Texture Mapping Units (TMUs) are insanely fast at `16×` anisotropic and trilinear filtering**, which averages up to 32 neighboring texels in dedicated silicon before returning a single `vec4`.
- If your decoder is **nonlinear** (say, a neural network with `ReLU` activations), then `decode(average(texels)) != average(decode(texels))`. Filtering in latent space creates shimmer or wrong colors, AND you have to run dozens of shader instructions per pixel (which slows down shading and increases register pressure).
- If your decoder is **purely linear** (`output = M0 * s0 + M1 * s1 + bias`), then **math works in your favor**:

$$
M \cdot \bigl(\text{avg}(s)\bigr) + b \;=\; \text{avg}\bigl(M \cdot s + b\bigr).
$$
  You just issue **two ordinary `textureGrad()` calls**—the GPU's hardware TMU handles BC7 decompression, mipmap selection, and `16×` anisotropic filtering at full speed—and then **14 `dot()` instructions** reconstruct the entire PBR material! On Sponza, that actually shades **faster than standard `BC1+BC5+BC1`** (`0.92 ms` vs `1.06 ms`), because `JTC-Direct-BC7` issues only **2 texture fetches** (`Plane 0` + `Plane 1`) instead of **3** (`Albedo` + `Normal` + `Rough/Metal`) and reads **36% less memory**.

### Step 4: Four Key Optimizations That Unlock the Extra +3 to +5 dB

Plain PCA + BC7 gets you partway there, but four targeted optimizations push quality past both classic `BCn` and neural/NNTC baselines:

1. **PBR-Space Weighted BC7 Encoding**:
   Not all 4 channels inside a `BC7` block are equally important! `L0` might have `10×` larger dynamic range and `5×` more impact on the final shaded pixel than `L3`. A generic BC7 encoder treats `R, G, B, A` equally, wasting precious bits on quiet channel `L3` while starving `L0`.
   We compute the exact sensitivity weight of each latent channel—how much final PBR error 1 unit of BC7 error in channel `k` causes—and pass those 4 weights into our BC7 encoder (`src/bc7_fast.hpp` / `src/gpu_jtc_direct_enc.hpp`). Now BC7 automatically spends its highest-precision endpoints and index bits on the channels that actually matter visually.

2. **Mode Interleaving for `1x+1x` (`[0,2,4,6]` and `[1,3,5,7]`)**:
   Inside a single `4×4` BC7 block, channels share interpolation indices. If you put the two loudest, completely independent channels (`L0` = albedo brightness and `L1` = normal X) in the *same* BC7 block, one ramp of 4-bit indices can't accurately track two unrelated patterns at once. In `1x+1x` mode (where both planes are full resolution), putting even modes `[0,2,4,6]` in Plane 0 and odd modes `[1,3,5,7]` in Plane 1 separates those top independent channels into different BC7 blocks—a completely free quality boost!

3. **Hardware-TMU Ridge Regression Refit (Closed-Form Post-Compression Calibration)**:
   Even a great BC7 block has tiny quantization errors, and upsampling half-res Plane 1 with bilinear filtering introduces slight smoothing. Instead of accepting those errors, **right after compressing the textures to BC7**, we ask the GPU to sample the *actual compressed BC7 textures* through its real bilinear hardware sampler and solve a tiny `9×9` least-squares (ridge regression) system to find the **single best decoding matrix `(M0, M1, bias)`** that minimizes error against the uncompressed ground truth.
   Think of it like calibrating a lens after manufacturing: it takes `< 0.2 ms` per material, adds **zero** runtime shader cost, and cleans up systematic quantization and upsampling bias across the whole texture.

4. **5-Pass Pure-`fp32` Vulkan Compute GPU Encoder (`1,094×` Faster than NNTC CUDA)**:
   Encoding BC7 on the CPU took `123.7 s` for Bistro's 196 materials. Moving the entire encoder to Vulkan Compute (`src/gpu_jtc_direct_enc.hpp`) dropped Bistro to **`7.1 s`** (`36 ms/material`):
   - **Pass 1 (`STATS`)**: Every `16×16` workgroup sums channel means and outer products in fast shared memory (`s_red[256]`) instead of slow global atomics.
   - **Pass 2 (`PROJECT`)**: Projects all pixels into latent space in parallel and grabs `65,536` evenly-spaced samples so the CPU can compute robust `[0.05%, 99.95%]` bounds without sorting millions of pixels.
   - **Pass 3 (`DOWNSAMPLE`)**: Builds the entire mipmap pyramid on GPU, and Plane 1 simply reads mip `m + 1` of the same pyramid.
   - **Pass 4 (`BC7`)**: Each GPU thread encodes one `4×4` block to BC7 (`Modes 4, 5, 6, 7`):
     - Flat blocks exit immediately via an exact **Mode-6 early-out**.
     - Shared line-fitting math is computed once and reused between **Mode 5** and **Mode 4**.
     - For **Mode 7** (which has 64 possible 2-region split patterns), instead of running expensive endpoint fitting 64 times per block, we use fast variance math to rank all 64 splits and only run full refinement on the best few.
     - The finished BC7 bytes are copied directly into the GPU's `VkImage` via `vkCmdCopyBufferToImage`—never bouncing back to CPU RAM.
   - **Pass 5 (`RIDGE`)**: In the exact same GPU submission, a final compute pass samples the live BC7 `VkImage`s through the TMU and sums the `9×9` ridge matrix blocks, transferring only a few kilobytes back to the host for the instant `9×9` solve.

### Repository Map

| File | Role |
|---|---|
| `src/jtc_direct.hpp` | `JTC-Direct-BC7` CPU reference encoder, weighted KLT, BC4/BC5/BC7 packing, and ridge refit |
| `src/bc7_fast.hpp` | Weighted hardware-exact BC7 CPU encoder & decoder (Modes 4, 5, 6, 7) |
| `src/gpu_jtc_direct_enc.hpp` | 5-pass Vulkan Compute GPU encoder for `JTC-Direct-BC7` |
| `src/scene_bench.cpp` | 3D Sponza & Bistro visibility-buffer benchmark (1× & 4× MSAA, 6 modes) |
| `src/scene_shaders.hpp` | GLSL shaders for visibility pass, 4× MSAA surface merging, Uncompressed, BCn, `JTC-Direct-BC7`, NNTC, and `JTC-8ch+LRU` |
| `src/nntc_scene_helper.hpp` | Upstream `nntc_encode` (CUDA/CPU) scene harness, disk caching, and DDS/JSON loader |
| `src/jtc8_codec.hpp`, `src/gpu_jtc8_enc.hpp` | Companion ultra-low-bitrate `JTC-8ch` virtual-texturing codec & Vulkan GPU encoder |
| `scripts/download_assets.py` | Optional on-demand downloader for Khronos Sponza (~51 MB) and Amazon Lumberyard Bistro (~2.1 GB) |
| `scripts/plot_scene_direct.py`, `scripts/plot_sponza_gpu_vs_nntc.py` | Pure-PIL benchmark dashboard & visual error-map generators |
