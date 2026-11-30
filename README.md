# JTC-Direct-BC7 — Runtime GPU Joint PBR Texture Compression & Procedural Planetary Worlds

JTC-Direct-BC7 is a random-access joint PBR texture compression format and Vulkan Compute GPU encoder, paired with a runtime procedural world engine built on top of it.

In a typical 3D renderer, each PBR material stores Albedo (RGB), Normal (XY), and Roughness/Metallic as separate block-compressed textures (for example `BC1 + BC5 + BC1`, 16 bpp base / 21.3 bpp with mipmaps). Because those maps share the same underlying surface geometry—cracks, mortar, wood grain, scratches—compressing them independently pays for the same spatial structure three times. Neural material codecs such as NVIDIA RTX NTC exploit that cross-channel correlation to reach very low bitrates, but they rely on per-texel nonlinear MLP decoders that add shader overhead, require specialized hardware for best speed, break exact hardware anisotropic filtering, and take tens of seconds per material to encode.

JTC-Direct-BC7 takes a strictly linear, hardware-native approach designed to run on any DX11/Vulkan/Metal GPU and encode fast enough for runtime procedural generation:

- Joint packing into standard BC7: a per-material 8x8 linear transform (KLT/PCA) decorrelates all 7–8 PBR channels and packs them into one or two standard `VK_FORMAT_BC7_UNORM_BLOCK` mip chains ("Plane 0" at full resolution and an optional reduced- or full-resolution "Plane 1") plus a 304-byte per-material decode matrix.
- Exact hardware 16x anisotropic filtering: because the runtime decoder is purely affine (`M0 * s0 + M1 * s1 + b`, 14 `dot4` instructions), it commutes with linear filtering. The GPU's fixed-function TMU handles BC7 decompression, mipmapping, and anisotropic filtering with zero cache or indirection—and linear latent space also allows variance-preserving hex-tiling directly on the compressed planes.
- Millisecond GPU encoding for runtime procedural worlds: a pure-`fp32` Vulkan Compute encoder compresses and uploads materials in 2–7 ms each with zero CPU readback. That makes it practical to synthesize PBR materials, streaming orbit-to-ground planet heightfields, dynamic crater edits, and complete procedural worlds directly on the GPU at runtime.

Summary on an NVIDIA GeForce GTX 1650 (1920x1080):

- Texture compression (`scene_bench`, 16x aniso): encodes all 26 Sponza materials in 0.15–0.23 s (6–9 ms/material) and all 196 Amazon Lumberyard Bistro materials in 1.0–1.4 s (5.1–7.1 ms/material—5x faster than uploading uncompressed RGBA8 over PCIe and 5,700x–8,200x faster than upstream NNTC-Default CUDA on the same GPU). In rate-distortion adaptive mode (`Adaptive`, default), Bistro uses 265.0 MB (13.19 bpp—40% less VRAM than `BC1+BC5+BC1` and 5.4% less than `NNTC`), scores 50.10–50.18 dB rendered PSNR (+3.7 dB over `BC1+BC5+BC1`, +5.9 to +6.1 dB over `NNTC`), and shades faster than both.
- Streaming procedural planets (`planet_bench`): bakes `256x256` quadtree terrain tiles on demand in 1.85 ms/tile (7.90 MB total VRAM vs. 56.0 MB uncompressed), rebakes 4 crater-deformed tiles in 8.99 ms, and uses an opportunistic idle-budget BC7 compactor to hold 60-frame interactive edit pacing under 11.7 ms/frame (vs. 19.5 ms synchronous).
- Seed-driven procedural worlds (`universe_bench`): synthesizes and BC7-encodes 10 `512x512` 8-channel PBR materials per planet in 30–33 ms warm (3.33 MB BC7 VRAM vs. 26.7 MB uncompressed) from 0.4–2.9 KB of planet/botany DNA, rendering 9 Earth-to-exoplanet worlds (0.56M–1.71M tris plus GPU Bézier grass) at 50–155 FPS in 1080p HDR.

---

## 1. Upstream Credits & Attribution

This project builds on ideas, baselines, assets, and libraries from the graphics community:

- Texture compression:
  - NNTC ([`richgel999/nntc`](https://github.com/richgel999/nntc) by Richard Geldreich, Jr.): inspiration for multi-scale latent-plane PBR packing (`c0=2` full-res BC5 + `c1=4` quarter-res RGBA8) and the reference CPU/CUDA encoder (`nntc_encode`) used for head-to-head benchmarks.
  - Random-Access Neural Compression of Material Textures (NTC) (Karthik Vaidyanathan, Marco Salvi, Bartlomiej Wronski, Tomas Akenine-Möller, Pontus Ebelin, Aaron Lefohn — NVIDIA Research, *ACM SIGGRAPH 2023*): foundational work on joint random-access compression of multi-channel PBR material sets.
  - Multi-channel PBR correlation and PCA analysis: Sebastian Aaltonen (cross-channel PBR correlation in practical texture compression) and Bart Wronski (2020 analysis of PCA/SVD on PBR texture sets and block-contention pitfalls in GPU block formats).
  - Variance-preserving hex-tiling: Eric Heitz & Fabrice Neyret (*High-Performance By-Example Noise using a Histogram-Preserving Blending Operator*, 2018) and Morten Mikkelsen (power-sharpened hex blending).
- Procedural terrain, geology, botany & shading:
  - Rune Skovbo Johansen ([Fast and Gorgeous Erosion Filter](https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html), March 2026, MPL-2.0): Phacelle Noise and the stateless, stacked-fade Advanced Terrain Erosion Filter used for dendritic mountain gullies, ridge/crease rounding, and parallel `ridgeMap` shading in `universe_bench`.
  - Adam Runions, Brendan Lane & Przemyslaw Prusinkiewicz (*EG Workshop on Natural Phenomena 2007*) and Wojciech Palubicki et al. (*ACM SIGGRAPH 2009*): 3D space colonization tree crowns and Leonardo da Vinci's pipe model ($r^{2.35} = \sum r_i^{2.35}$).
  - Tao Ju, Frank Losasso, Scott Schaefer & Joe Warren (*ACM SIGGRAPH 2002*): QEF sharp-feature Dual Contouring for 3D volumetric SDF rock arches, sea-bridges, and overhanging cliff outcrops.
  - Brendan Lane & Przemyslaw Prusinkiewicz (*Graphics Interface 2002*) and Ubisoft Montreal (*GDC 2018, Far Cry 5*): abiotic terrain viability scoring and multi-generation self-thinning ecological succession.
- 3D benchmark scenes & toolchains:
  - Sponza (glTF 2.0 PBR): Frank Meinl (Crytek), PBR glTF conversion via the Khronos Group glTF Sample Assets.
  - Amazon Lumberyard Bistro: Amazon Lumberyard, distributed via NVIDIA ORCA (CC-BY 4.0).
  - [`stb_image.h`](https://github.com/nothings/stb) (Sean Barrett), [`cgltf.h`](https://github.com/jkuhlmann/cgltf) (Johannes Kuhlmann), Vulkan 1.2, Google `shaderc` (`libshaderc`), and optional NVIDIA CUDA Toolkit (used only to compile and benchmark upstream `nntc_encode --backend cuda`).

---

## 2. Architecture & Algorithms

### 2.1 JTC-Direct-BC7 Joint PBR Texture Compression

#### Core Linear Latent Formulation

Let a material's PBR texel vector at coordinate $\mathbf{x}$ be

$$
\mathbf{y}(\mathbf{x}) \in [0, 1]^8 = \bigl[R, G, B,\; \tfrac{n_x + 1}{2},\; \tfrac{n_y + 1}{2},\; \text{Roughness},\; \text{Metallic},\; \text{Aux}\bigr]^T,
$$

with perceptual/shading channel weights $\mathbf{w} = [1.15,\, 1.15,\, 1.15,\, 1.35,\, 1.35,\, 1.0,\, 1.0,\, w_7]^T$ ($w_7 = 0$ when only 7 channels are active; channel 7 carries height, emissive, or botanical translucency in procedural worlds).

JTC-Direct-BC7 restricts the runtime decoder to an affine transform over two hardware-compressed `VK_FORMAT_BC7_UNORM_BLOCK` mip chains—Plane 0 (`s0`) at full resolution and Plane 1 (`s1`) at an operating-point-dependent resolution:

$$
\hat{\mathbf{y}}(\mathbf{u}) = \mathbf{M}_0\,\mathbf{s}_0(\mathbf{u}) + \mathbf{M}_1\,\mathbf{s}_1(\mathbf{u}) + \mathbf{b},
$$

where $\mathbf{s}_0(\mathbf{u}), \mathbf{s}_1(\mathbf{u}) \in [0, 1]^4$ are returned directly by hardware `textureGrad()` with anisotropic trilinear filtering.

Key properties on GPU hardware:

1. Exact anisotropic commutation: because any linear operator $L$ commutes with convex filter kernels $K$ ($L(K * \mathbf{s}) = K * L(\mathbf{s})$), the GPU's fixed-function TMU performs full anisotropic and trilinear filtering before decoding with zero filtering distortion and zero multi-tap shader reconstruction.
2. Zero cache, zero indirection: unlike tile-based virtual-texturing codecs (such as the companion `JTC-8ch+LRU` codec included in this repository for comparison), there is no page table, no LRU cache, no tile-discovery pass, and no software decode pass.
3. Single-fetch fast path and 14 `dot4` instructions: each material stores a 304-byte `DirectBC7Mat` SSBO record (`vec4 M0[8]`, `vec4 M1[8]`, `vec4 biasLo`, `vec4 biasHi`, `uvec4 meta`) with dequantization and the inverse KLT pre-baked into $(\mathbf{M}_0, \mathbf{M}_1, \mathbf{b})$. When Plane 1 is constant (`1x1`, signaled by `meta.x != 0u`), the shader skips the second texture fetch and shades the entire PBR stack from a single BC7 lookup:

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
- `JTC-Direct-BC7 (1x+1/2x)`: Plane 0 at 1x (8 bpp) + Plane 1 at 1/2x (2 bpp) = 10.0 bpp base / 13.33 bpp with mips (13.93–14.34 bpp effective, matching `NNTC c0=2, c1=4`).
- `JTC-Direct-BC7 (Adaptive)` (default): selects Plane 1 resolution per material among 1x1 (8 bpp, single fetch), 1/4x (8.5 bpp), 1/2x (10 bpp), and 1x (16 bpp) via a multi-mip Lagrangian rate-distortion model (`--adaptive-lambda`, default `1.5e-5`). On Bistro (196 materials), this allocates 149x 1x1, 16x 1/4x, 0x 1/2x, and 31x 1x (13.19 bpp effective).
- `JTC-Direct-BC7 (1x+1x)`: both planes at 1x = 16.0 bpp base / 21.33 bpp with mips (21.93–22.34 bpp effective, matching `HW-BC1+BC5+BC1` VRAM).

#### Solving PCA + Block-Compression Contention

Applying PCA/KLT naively before BC7 causes uncorrelated latent channels inside the same 4x4 block to fight over shared endpoints and interpolation indices. JTC-Direct-BC7 addresses this with four coupled mechanisms:

1. Spatial-frequency-aware Eckart–Young subspace split (`1x+1/2x`, `1x+1/4x`, `Adaptive`): in Pass 1 (`STATS`), the GPU computes the total weighted covariance $\boldsymbol{\Sigma}_w$, the within-4x4-block high-frequency covariance $\boldsymbol{\Sigma}_{\text{hi},4}$, and (for `1/4x` / `Adaptive`) the within-8x8-block covariance $\boldsymbol{\Sigma}_{\text{hi},8}$. When Plane 1 is subsampled, Plane 0 takes the top-4 eigenvectors of the high-pass covariance so fine edges stay at full resolution, while Plane 1 carries the complementary low-frequency subspace. Within each 4-channel plane, the within-4x4-block covariance is diagonalized so BC7 endpoints see uncorrelated ramps.
2. Exact GPU 35-partition channel solver for `1x+1x` (`SHADER_DIR_ENC_PART35`): when both planes are full resolution, a compute shader evaluates all $\binom{8}{4}/2 = 35$ complementary 4+4 channel splits on sampled 4x4 blocks and picks the partition minimizing combined BC7 block rank-1 residual across both planes.
3. RD-optimal outlier clipping via $O(N)$ `std::nth_element`: each latent channel $z_k$ is mapped to $[0, 1]$ over a quantile interval $[\text{lo}_k, \text{hi}_k]$ balancing tail clipping against interior BC7 quantization precision, computed in linear time on strided GPU samples.
4. Exact PBR-space BC7 distortion weights: a unit quantization error $\Delta u_k$ in normalized latent channel $k$ induces weighted PBR MSE proportional to

$$
\omega_k = \left\|\mathbf{D}_w \mathbf{W}_{:,k}\right\|_2^2 \cdot \bigl(\text{hi}[k] - \text{lo}[k]\bigr)^2.
$$

Passing $\omega_k$ into every BC7 mode, rotation, partition, and endpoint error check ensures that BC7 Modes 1/3/4/5/6/7 allocate precision directly according to reconstructed PBR error.

#### Multi-Mip Hardware-TMU 9x9 Ridge Regression Refit

Instead of keeping the analytic inverse-KLT matrix $\mathbf{W}$ after encoding, we sample the live hardware-decoded BC7 `VkImage`s through `sampLinearClamp` across Mips 0, 1, and 2 simultaneously (computing exact 2x2 and 4x4 box-filtered ground truth in shared memory) and accumulate the 9x9 normal equations for $\boldsymbol{\phi}(\mathbf{x}) = [\mathbf{s}_0(\mathbf{x}),\, \mathbf{s}_1(\mathbf{x}),\, 1]^T$:

$$
\left(\frac{1}{N}\sum_{\mathbf{x}} \boldsymbol{\phi}(\mathbf{x})\boldsymbol{\phi}(\mathbf{x})^T + \lambda \mathbf{I}_9\right) \mathbf{A}^T = \frac{1}{N}\sum_{\mathbf{x}} \boldsymbol{\phi}(\mathbf{x})\mathbf{y}(\mathbf{x})^T, \qquad \lambda = 10^{-6}.
$$

A single-workgroup GPU reduction (`SHADER_DIR_ENC_REDUCE`) collapses all workgroup sums into a 480-byte host readback, and the host solves the 9x9 `fp64` system in under 0.1 ms. This closed-form calibration simultaneously compensates for BC7 quantization bias, outlier clipping, and half/quarter-res bilinear upsampling across the mip chain at zero runtime cost.

#### Vulkan Compute GPU Encoder (`src/gpu_jtc_direct_enc.hpp`)

Encoding executes in pure `fp32` Vulkan Compute across three command submissions per material using pre-allocated scratch resources (5.6 ms/material average on Bistro Adaptive on a GTX 1650; ~2.0–3.1 ms per `512x512` procedural texture via zero-copy `encode_gpu_image()` with optional Toksvig normal-to-roughness mip filtering):

1. Staging and `STATS` (Submit 1): for host textures, inputs are packed as two `RGBA8_UNORM` textures into a persistently mapped double-buffered staging slot, overlapping the next material's CPU pack asynchronously while the GPU runs Submit 3. For procedural textures, the synthesizer writes directly into the encoder's GPU scratch images with zero CPU readback. Pass 1 (`STATS`) strides 16x16 tiles over a ~256x256 budget and collapses covariance sums on-GPU into a sub-1 KB readback for the 8x8 eigendecomposition and RD-Adaptive resolution choice.
2. `PART35` and `PROJECT` (Submit 2): for `1x+1x` materials, `SHADER_DIR_ENC_PART35` selects the optimal 4+4 channel split on GPU; `PROJECT` then writes full-resolution `RGBA16F` latent planes and strided samples for quantile bounds.
3. Fused `DOWNSAMPLE` → `BC7` → `CopyBufferToImage` → `RIDGE` (Submit 3):
   - `DOWNSAMPLE` builds the box-filtered latent mip pyramid on GPU (Plane 1 reuses mip `m + divShift`).
   - `BC7` evaluates weighted BC7 Modes 1, 3, 4, 5, 6, and 7 per 4x4 block with lossless Mode-6 flat-block early-out, Mode-4/7 error gating, and deduplicated 3D/1D least-squares line fits across Mode 5 and Mode 4 rotations. For 2-subset modes (Modes 1, 3, 7), the 32 primary BC7 partitions are traversed via a precomputed minimum-Hamming Hamiltonian walk (`BC7_P2_WALK32`) requiring 72 incremental pixel add/remove flips (vs. 466 naive, 6.5x fewer ops) before refining the top 2 candidates.
   - `vkCmdCopyBufferToImage` copies all encoded BC7 mips directly into the caller's target `VkImage`s.
   - `RIDGE` samples the live hardware BC7 images across Mips 0/1/2 and reduces the 9x9 system to a 480-byte host readback.

![Vulkan Compute GPU Encoder Performance & Bistro Pareto Frontier](results/gpu_encoder_performance.png)

#### Positioning Relative to Other Texture Compression Approaches

- Classic `BC1+BC5+BC1` (16 bpp base / 21.3 bpp w/ mips): universal hardware support and exact 16x aniso, but compresses each map independently. JTC-Direct-BC7 matches or exceeds its shading speed while delivering either 36–40% less VRAM at higher PSNR (`1x+1/2x`, `Adaptive`) or +4.7 to +7.4 dB higher PSNR at equal VRAM (`1x+1x`).
- Upstream `richgel999/nntc` (`c0=2, c1=4`, 10 bpp base / 13.3 bpp w/ mips): also runs on standard GPUs without MLPs, but uses nonlinear cross-scale decoding (degrading grazing-angle anisotropic filtering and increasing shading cost) and slow iterative encoding. At the same VRAM, JTC-Direct-BC7 scores +3.8 to +5.1 dB higher in 3D rendered PSNR, shades 23–38% faster, and encodes several orders of magnitude faster on GPU.
- Neural material codecs (NVIDIA RTX NTC / OpenNTC, 1.6–8 bpp base): achieve much lower VRAM than any BC7-backed format (2x–5x smaller than `1x+1/2x`), making them the strongest choice when extreme VRAM reduction is required on RTX 40/50-series GPUs with Cooperative Vectors and TAA. JTC-Direct-BC7 targets the practical 8.5–16 bpp band on all GPUs where zero runtime overhead, exact hardware anisotropic filtering, and millisecond GPU encoding matter.
- Companion `JTC-8ch + LRU` (`src/jtc8_codec.hpp`, `src/gpu_jtc8_enc.hpp`): included in this repository as a lower-bitrate (4.4–9.8 bpp compressed + 105 MB tile cache) variable-rate KLT virtual-texturing codec to contrast tile-cached software decoding against zero-cache hardware BC7 decoding in the same 3D scenes (`scene_bench` uses a 1920x1080 visibility-buffer deferred pipeline with 4x MSAA coplanar surface-merging and reconstructed UV derivatives).

---

### 2.2 Streaming Procedural Planets & Destructible Solids (`planet_bench`)

Pre-generating unique textures for every square meter of an entire planet is infeasible, while naive texture tiling looks repetitive at planetary scale. `planet_bench` (`src/planet_quadtree.hpp`, `src/planet_shaders.hpp`, `src/proc_materials.hpp`, `src/planet_bench.cpp`) implements a deterministic caching-vs-on-demand architecture powered by runtime JTC-Direct-BC7 baking:

1. Separating cached vs. on-demand detail: expensive multi-pass PBR material palettes (rock, basalt, sand, grass, wood interior/bark) and hierarchical terrain tiles are synthesized once on GPU and cached as BC7 mip chains, while cheap high-frequency micro-grain is evaluated analytically in the fragment shader via hash-based 3D blue noise (`blueNoise3DMicro`) with zero texture lookups.
2. Bicubic quadtree heightfield with 1 octave per level: each terrain tile samples its parent tile with bicubic Catmull-Rom upsampling and adds one octave of simplex noise, giving an amortized synthesis cost of 1.33 tiles of noise plus one filtered texture sample per tile. Deliberate macro features (continents, mountain ridges, valleys, volcanoes, impact craters) and runtime player/disaster edits deform the heightfield and rebake only the affected `256x256` tiles on demand.
3. Uncompressed scratch pool & opportunistic idle-budget BC7 compaction: because BC7 encoding (~1.65 ms/tile) dominates procedural tile synthesis (~0.09 ms/tile), newly generated or edited tiles render immediately from an uncompressed `RGBA8` scratch pool sized lazily against live `VK_EXT_memory_budget` VRAM. Repeated edits to the same tile coalesce in place without re-encoding, and an opportunistic compactor compresses dirty tiles to JTC-Direct-BC7 only within spare GPU frame budget during calm frames.
4. Latent-space variance-preserving hex-tiling & 3D solid interiors: because the JTC-Direct-BC7 decoder is linear, rotated variance-preserving hex-tiling (Heitz & Neyret 2018) runs directly on the BC7 latent planes before the 14-instruction matrix decode, eliminating planetary-scale repetition while keeping exact hardware anisotropic filtering. Destructible 3D solids (cut boulders, split wood planks) use world-space biplanar/triplanar projection so freshly exposed rock and wood interiors show coherent internal mineral veins and growth rings without UV seams.

---

### 2.3 Seed-Driven Procedural Worlds & Morphogenetic Flora (`universe_bench`)

`universe_bench` (`src/universe_genomes.hpp`, `src/universe_evolution.hpp`, `src/universe_synth.hpp`, `src/universe_flora.hpp`, `src/universe_shaders.hpp`, `src/universe_bench.cpp`) extends the runtime BC7 baking pipeline into a full seed-driven world generator that produces Earth biomes and extrapolated exoplanets from 0.4–2.9 KB of physical parameters and DNA:

1. Zero-copy GPU PBR material & foliage synthesizer (`src/universe_synth.hpp`): a 2-pass Vulkan Compute pipeline writes directly into the JTC-Direct-BC7 encoder's scratch images (zero CPU readback, with Toksvig normal-to-roughness mip filtering). Pass 1 combines tileable C2 quintic gradient Perlin noise (`gradNoiseTile`), 2-pass exact border-distance Voronoi (`voronoiExactTile`), a complex-phasor Gabor/Phacelle wavelet field (`aeolianRipplesTile`) for curving bifurcating wind ripples with smooth leeward slip-faces, chiseled non-periodic granite/basalt/sandstone/ore generators (with diagonal cross-bedding and vertical manganese desert varnish), a depth-sorted micro-element scatterer (`scatterShapesTile` for pebbles, needles, dead leaves, clustered volcanic vesicles, and bark lenticels), and procedural foliage/blossom cutout atlases (bifurcating broadleaf branchlets with inter-leaf AO, conifer boughs, compound fronds, veined blossoms, cactus ribs). Pass 2 computes multi-scale Scharr normals (`±1, ±2, ±5 px`), 8-direction × 4-step heightfield Horizon AO, and Laplacian edge-wear curvature into 8 channels (`RGB`, `Nxy`, roughness, metallic/alpha, height/emissive/translucency).
2. Eroded terrain geomorphology & 3D SDF landmarks (`src/universe_flora.hpp`): evaluates Rune Skovbo Johansen's stateless Phacelle Noise & Advanced Terrain Erosion Filter (`phacelle_noise_cpu`, `apply_runevision_erosion`) across CPU threads over a `512x512` grid with stacked fading, ridge/crease rounding, straight-gully tributary propagation, and a parallel `ridgeMap`, followed by 6 sweeps of angle-of-repose thermal erosion (talus cones) and `O(N)` bucket-sorted D8 hydrological flow accumulation—packed into an `RGBA32F` GPU geomorphology map (`height, talus, flow, ridgeMap`) and rendered on a foreground-focused camera-warped mesh. Non-heightfield overhangs and landmarks (sandstone arches, karst sea-bridges, basalt lava-tube arches, glacial ice arches, and fractured cliff outcrops) are extracted from a `46×30×22` 3D volumetric SDF via 5-iteration clamped Gauss-Seidel QEF Dual Contouring (`build_sdf_monument`) with Worley `F2-F1` fracture cleavage and baked 3D cavity AO, alongside hexagonal basalt columns, hoodoos, and fallen nurse logs.
3. Physics-driven morphogenetic botany & self-thinning ecosystems (`src/universe_genomes.hpp`, `src/universe_evolution.hpp`, `src/universe_flora.hpp`): continuous `PlanetPhysics` (`insolation`, `hydrosphere`, `atmosphere`, `tectonics`, `wind`, `gravity`, `xenobiology`, `magmaHeat`) evolve compact `BotanyDNA` stage descriptors (`422–818 bytes/species`) executed by a single unified organism builder (`build_morpho_organism`). Broadleaf trees, banyan mangroves, and weeping willows grow via 3D space colonization across 5 overlapping crown lobes with Leonardo da Vinci pipe-model radii ($r^{2.35} = \sum r_{\text{child}}^{2.35}$), twist-free parallel-transport bark tubes, buttress roots, and cupped multi-card foliage clouds with spherical canopy normals and dual-lobe SSS. `populate_planet_ecosystem` scores abiotic terrain viability (slope, `ridgeMap` moisture, aspect, snowline, water distance) and runs a 3-generation self-thinning succession pass with separate canopy-competition and trunk-exclusion radii. Up to 65,536 world-locked curved Bézier grass blades are scattered and frustum-culled in compute (`vkCmdDrawIndirect`) with seamless BC7 soil root blending.
4. Real-time 1080p HDR Vulkan renderer (`src/universe_shaders.hpp`, `src/universe_bench.cpp`): stages all scene meshes into `DEVICE_LOCAL` GDDR5 VRAM, runs a vertex-only Early-Z depth pre-pass before `EQUAL`-tested opaque shading to eliminate terrain/foliage overdraw, and draws the volumetric skybox last at `z = 1.0` (`LESS_OR_EQUAL`) so Early-Z culls ~70% of occluded 4-step cloud pixels. Terrain shading uses power-sharpened sparse `±40°` rotated hex-tiling with exact chain-rule normal unrotation, conditional lowland/highland/cliff decoding, zero-stretch 3D biplanar cliffs, fast single-channel 3-step foreground POM, aperiodic cliff stratigraphy and desert varnish, and rocky-slope GPU `phacelleMicro` rain rills. Lighting combines Turquin multi-scattering GGX, Charlie grazing sheen, analytical hemisphere sky IBL, 8/4-tap IGN-rotated Vogel-disk PCF shadows (with backface early-out), 5-step heightfield horizon self-shadows, half-res (`960x540`) Jimenez GTAO + screen-space contact shadows, 4-mip Karis HDR bloom, and AgX filmic tonemapping.

---

## 3. Build & Benchmark Commands

### Prerequisites

- OS / compiler: Linux with `g++` supporting C++20 (`-std=c++20 -O3 -march=native`).
- Vulkan: Vulkan 1.2 driver and headers (`libvulkan-dev`) and Google `shaderc` (`libshaderc-dev`).
- Python 3 (optional, for asset downloads and plots): `numpy` and `Pillow` (`PIL`) for plotting (`download_assets.py` uses stdlib only).
- Optional 3D scene assets (needed only for `scene_bench`; excluded from git): fetched on demand via `scripts/download_assets.py` into `assets/sponza/` (~51 MB) and `assets/bistro/` (~2.1 GB). `jtc_bench`, `planet_bench`, and `universe_bench` require no external assets.
- Optional (for NNTC head-to-head comparison): clone and build [`richgel999/nntc`](https://github.com/richgel999/nntc) at `/tmp/nntc/build/nntc_encode`.

### Building

```bash
# Build all targets (jtc_bench, scene_bench, planet_bench, universe_bench)
make all

# Or build individual targets
make scene_bench
make planet_bench
make universe_bench
```

### Running the Procedural World Benchmarks (No External Assets Required)

```bash
# 32-asset GPU PBR taxonomy, 9 Earth-to-exoplanet 1080p HDR worlds & 12-species botany showcase
./universe_bench && python3 scripts/plot_universe_bench.py

# Orbit-to-ground quadtree planet, dynamic crater rebake, opportunistic BC7 pacing & cut solids
./planet_bench && python3 scripts/plot_planet_bench.py
```

### Running the 3D Scene Compression Benchmarks (`scene_bench`)

Fetch optional Sponza and/or Bistro assets (`scene_bench` skips any scene not present on disk):

```bash
python3 scripts/download_assets.py --sponza   # Khronos Sponza (~51 MB)
python3 scripts/download_assets.py --bistro   # Amazon Lumberyard Bistro (~2.1 GB)
python3 scripts/download_assets.py --all      # Both (~2.15 GB)
```

Run benchmarks:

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

CLI flags for `scene_bench`:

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

### Regenerating Scene Compression Charts

```bash
python3 scripts/plot_scene_direct.py          # Multi-scene 8-mode dashboard & 7-mode visual comparisons
python3 scripts/plot_sponza_gpu_vs_nntc.py    # Sponza GPU-to-GPU chart & Frame-30 error strip
python3 scripts/plot_gpu_encoder_profile.py   # Vulkan GPU encoder performance, Bistro Pareto & breakdown
```

---

## 4. Benchmark Results & Screenshots

All measurements below were captured on an NVIDIA GeForce GTX 1650 (`sm_75`, 4 GB VRAM) + AMD Ryzen 7 5800HS (16 threads) at 1920x1080. For `scene_bench`, frame times are medians over steady-state frames 1–59 (16x anisotropic filtering), and rendered PSNR and MAE (0–255) are averaged over frames 0, 30, and 59 against `Uncompressed-RGBA8`.

### 4.1 Same-GPU Encode Speed (`scene_bench`, GTX 1650)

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

### 4.4 Streaming Procedural Planet & Destructible Solids (`planet_bench`, GTX 1650 @ 1920x1080)

- Streaming tile bake & VRAM: bakes 52 visible `256x256` quadtree terrain tiles on demand at 1.85 ms/tile (0.09 ms height/splat synthesis + 0.12 ms upload + 1.65 ms JTC-Direct-BC7 encode) and 512x512 material palettes at 3.15 ms/material, using 7.90 MB total VRAM (3.10 MB palette + 4.80 MB tile pool) vs. 56.0 MB uncompressed (7.1x smaller) and 14.0 MB `BC1+BC5+BC1`.
- Dynamic crater rebake & opportunistic pacing: rebaking 4 crater-deformed tiles synchronously takes 8.99 ms (2.25 ms/tile). Across a 60-frame rapid-edit and flight test, synchronous BC7 encoding spikes to 19.47 ms/frame (p95: 19.16 ms, 44 encodes), whereas the opportunistic idle-budget compactor renders immediately from uncompressed scratch slots (peaking at 8 raw slots, coalescing 25 repeated edits, draining to 0 during calm frames) and caps worst-case frame time at 11.71 ms (p95: 11.29 ms).
- Render time & fidelity: 1.15–2.97 ms orbit-to-plateau and 12.48 ms close-up cut 3D solids at 1080p, scoring 46.0–50.2 dB rendered PSNR on planetary views against uncompressed ground truth.

![Orbit-to-Ground Procedural Planet Showcase](results/planet_descent_showcase.png)

### 4.5 Procedural Material Taxonomy, Botany & 9-World Benchmarks (`universe_bench`, GTX 1650 @ 1920x1080)

GPU material and foliage synthesis averages 2.27 ms/asset across the 32-asset taxonomy at `256x256`, and 30.0–32.6 ms warm to synthesize and BC7-encode all 10 `512x512` 8-channel materials for a planet (`3.33 MB` BC7 VRAM vs. `26.7 MB` uncompressed).

![32-Asset Procedural PBR Taxonomy Catalog](results/universe_taxonomy_catalog.png)

![12-Species Unified-Grammar 3D Botany Showcase](results/universe_flora_showcase.png)

| World | Biome / Geomorphology & 3D SDF Landmarks | Warm Bake (10x512² Synth + BC7) | 1080p HDR Render (GTX 1650) | Scene Tris (+GPU Grass) | Total Planet DNA |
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

---

## 5. More about how it works

If you have written a shader that samples an albedo map, a normal map, and a roughness/metallic map, you have all the background needed to understand both the texture codec and how the procedural world engine uses it.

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

The shader issues one or two ordinary `textureGrad()` calls—getting full hardware BC7 decompression, mipmapping, and anisotropic filtering—and reconstructs all PBR channels in 14 `dot()` instructions. On Sponza and Bistro 1x, `JTC-Direct-BC7 (Adaptive)` shades faster than standard `BC1+BC5+BC1` (0.92 ms vs. 1.05 ms on Sponza; 1.01 ms vs. 1.02 ms on Bistro) because most materials issue 1–2 texture fetches instead of 3 and read 40% less VRAM.

### Why Linear Compression Unlocks Runtime Procedural Worlds

Two properties of JTC-Direct-BC7 directly solve the hardest problems of procedural planets:

1. Caching vs. on-demand computation: because everything procedural is deterministic, caching is simply a tradeoff between generation cost and storage cost. Expensive multi-pass material textures (wavelet sand ripples, cross-bedded sandstone, Horizon AO, foliage branch atlases) and bicubic quadtree heightfield tiles are synthesized once on GPU and compressed straight into BC7 mip chains in 2–3 ms with zero CPU readback—cutting planetary VRAM by 7–8x without frame hitches (and falling back to an uncompressed scratch pool with idle-time BC7 compaction during rapid edits). Cheap sub-centimeter surface micro-grain is computed on the fly in the fragment shader from analytical 3D blue noise instead of burning VRAM.
2. Tile-free surfaces directly in compressed space: because linear decoding commutes with weighted blending, variance-preserving hex-tiling blends rotated tile samples directly on the compressed BC7 latent vectors before expanding to PBR. Paired with exact chain-rule normal unrotation and 3D biplanar projection for cliffs and cut rock interiors, a single 3.33 MB BC7 material palette can cover an entire eroded planet without visible grid repetition.

### Key Encoder Optimizations

1. Spatial-frequency subspace split and GPU 35-partition search: measures within-4x4-block variance so sharp edges always land in full-res Plane 0 while smooth gradients go to Plane 1. For full-res `1x+1x` materials, `SHADER_DIR_ENC_PART35` tests all 35 ways to divide 8 channels into two 4-channel BC7 blocks so loud independent modes (like albedo brightness and normal X) do not fight over the same BC7 block endpoints.
2. PBR-space weighted BC7 with a 72-flip Hamiltonian walk: passing each latent channel's exact PBR sensitivity weight $\omega_k$ into the BC7 encoder (Modes 1, 3, 4, 5, 6, 7) directs endpoints and index bits toward channels that matter visually. To keep 2-subset BC7 modes (Modes 1, 3, 7) fast on GPU, the 32 primary 2-region partition patterns are traversed in minimum-Hamming order (`BC7_P2_WALK32`), flipping on average 2 pixels per step (72 flips total vs. 466 naive, 6.5x fewer ops).
3. Multi-mip hardware-TMU ridge regression refit: immediately after compressing to BC7, a compute pass samples the live BC7 `VkImage`s through the hardware bilinear sampler across Mips 0, 1, and 2 and solves a 9x9 least-squares (ridge) system on the host (< 0.1 ms) for the optimal `(M0, M1, bias)` matrix, cleaning up systematic BC7 quantization, outlier clipping, and upsampling bias across the mip chain at zero runtime cost.
4. RD-Adaptive per-material resolution: a lightweight multi-mip rate-distortion formula predicts the error and VRAM cost of 1x1, 1/4x, 1/2x, and 1x Plane 1 directly from the Pass-1 covariance stats before BC7 encoding begins, automatically dropping Plane 1 on simple materials and reserving full `1x+1x` for complex ones.
5. Fast `fp32` Vulkan Compute pipeline (5–7 ms/material): packing inputs as `RGBA8_UNORM` with double-buffered async CPU prefetch (or writing procedural outputs directly into GPU scratch images), reducing `STATS`/`RIDGE` on-GPU to sub-1 KB readbacks, using linear-time `nth_element` quantile clipping, and copying encoded BC7 blocks directly into target `VkImage`s keeps the entire Bistro scene at 1.0–1.4 s and a 10-material procedural planet bake at ~31 ms on a GTX 1650.

### Repository Map

| File | Role |
|---|---|
| `src/jtc_direct.hpp` | `JTC-Direct-BC7` CPU reference encoder, weighted KLT, BC4/BC5/BC7 packing, and ridge refit |
| `src/bc7_fast.hpp` | Weighted hardware-exact BC7 CPU encoder & decoder (Modes 1, 3, 4, 5, 6, 7) |
| `src/gpu_jtc_direct_enc.hpp` | Vulkan Compute GPU encoder (RD-Adaptive, zero-copy `encode_gpu_image`, `STATS`, `PART35`, `PROJECT`, `DOWNSAMPLE`, 72-flip `BC7`, multi-mip `RIDGE`) |
| `src/scene_bench.cpp` | 3D Sponza & Bistro visibility-buffer benchmark (1x & 4x MSAA, 8 modes) |
| `src/scene_shaders.hpp` | GLSL shaders for visibility pass, 4x MSAA surface merging, Uncompressed, BCn, `JTC-Direct-BC7` (w/ single-fetch fast path), NNTC, and `JTC-8ch+LRU` |
| `src/nntc_scene_helper.hpp` | Upstream `nntc_encode` (CUDA/CPU) scene harness, disk caching, and DDS/JSON loader |
| `src/jtc8_codec.hpp`, `src/gpu_jtc8_enc.hpp` | Companion lower-bitrate `JTC-8ch` virtual-texturing codec & Vulkan GPU encoder |
| `src/proc_materials.hpp`, `src/planet_quadtree.hpp`, `src/planet_shaders.hpp`, `src/planet_bench.cpp` | Streaming bicubic quadtree planet, dynamic crater rebaking, opportunistic `VK_EXT_memory_budget` BC7 compactor, latent hex-tiling, and 3D cut solids benchmark |
| `src/universe_genomes.hpp`, `src/universe_evolution.hpp` | Physics-driven `PlanetPhysics`, `TerrainDNA`, `MaterialGenome`, and `BotanyDNA` evolution |
| `src/universe_synth.hpp` | 2-pass zero-copy Vulkan Compute PBR material & foliage synthesizer (`aeolianRipplesTile`, C2 Perlin, exact Voronoi, micro-scatter, Scharr normals, HBAO) |
| `src/universe_flora.hpp` | Runevision Phacelle terrain erosion, thermal talus, D8 flow, 3D SDF QEF Dual Contouring landmarks, 3D space colonization trees, and self-thinning ecosystems |
| `src/universe_shaders.hpp`, `src/universe_bench.cpp` | 1080p HDR planetary renderer (Early-Z depth pre-pass, VRAM mesh staging, sparse rotated hex-tiling, biplanar cliffs, GPU Bézier grass, clouds/shadows/GTAO/AgX) & 9-world benchmark |
| `scripts/download_assets.py` | Optional on-demand downloader for Khronos Sponza (~51 MB) and Amazon Lumberyard Bistro (~2.1 GB) |
| `scripts/plot_scene_direct.py`, `scripts/plot_sponza_gpu_vs_nntc.py`, `scripts/plot_gpu_encoder_profile.py` | Pure-PIL compression benchmark dashboards, GPU encoder breakdown & visual error-map generators |
| `scripts/plot_universe_bench.py`, `scripts/plot_planet_bench.py` | Pure-PIL procedural taxonomy, 9-world gallery, 12-species botany showcase, and orbit-to-ground planet plotters |
