# Fragment shader compression format

## User

Jpeg is block compression. Would it make sense to write a compression format similar to jpeg that's optimized for decoding in a fragment shader?

### Tool Glob File Search

```
{"globPattern":"*"}
```

## Assistant

**Yes, in specific niches—and no, as a general replacement for BCn/ASTC.**

The core reason is a fundamental split between what makes JPEG compress well and what makes GPU texture sampling fast.

---

### 1. Why vanilla JPEG doesn't work in a fragment shader

JPEG has three stages: **8×8 DCT → Quantization → Entropy coding (RLE + Huffman + DC delta coding)**.

The DCT itself is fine on a GPU. The killer is the third stage:
* **No random access:** Variable-length Huffman coding and delta-encoded DC coefficients mean you can't decode block `(bx, by)` without decoding every block before it.
* **Warp divergence:** Even with a lookup table pointing to each block's bitstream offset, neighboring pixels in a 32/64-thread warp that land on different blocks will run different loop counts and bit-unpacking paths.

So a fragment-shader format has to replace the entropy stage with either a **fixed-rate block layout** or a **bounded, table-indexed variable-rate layout**.

---

### 2. The biggest advantage: you don't decode the whole 8×8 block

A full 8×8 2D IDCT outputs 64 pixels. A fragment shader only needs **one pixel `(u, v)`** inside the block:

\[
f(u, v) = \sum_{x=0}^{7} \sum_{y=0}^{7} C_{x,y} \cos\!\left(\frac{(2u+1)x\pi}{16}\right) \cos\!\left(\frac{(2v+1)y\pi}{16}\right)
\]

You don't need an 8×8 butterfly network or shared memory—just a dot product over the non-zero/stored coefficients using an 8-entry cosine LUT. If you only store, say, 8–16 coefficients per block, that's a small fixed-trip-count FMA loop with zero control-flow divergence.

Even better: because the DCT basis is continuous, evaluating `(u, v)` at fractional coordinates gives **smooth intra-block interpolation for free**—you only hit discontinuities at block borders.

---

### 3. The three hard tradeoffs (where it loses to hardware formats)

1. **Filtering multiplies decode cost dramatically.**
   Hardware formats (BC1–BC7, ETC2, ASTC) are decoded by fixed-function silicon before the L1 texture cache, so bilinear, trilinear, and 16× anisotropic filtering are essentially free. In a fragment shader:
   * **Nearest:** 1 block decode
   * **Bilinear (near a border/corner):** up to **4** block decodes
   * **Trilinear:** up to **8** block decodes
   * **Anisotropic:** impractical without decoding to an intermediate texture cache first

2. **Fixed-rate DCT gives up a lot of JPEG's compression ratio.**
   Most of JPEG's magic comes from *quantization + zero-run Huffman* spending 2 bytes on flat sky blocks and 40 bytes on foliage. If every 8×8 block has a fixed budget (say 128 bits = 2 bpp), you waste bits on flat areas and starve detailed ones.

3. **Bandwidth vs. ALU tradeoff.**
   Modern GPUs are often bandwidth-bound, which *helps* shader decoding—trading fewer memory bytes for extra FMA instructions is frequently a win when warps have spatial coherence (many threads hitting the same 8×8 block stay in L1 cache). Under heavy minification or poor UV coherence, however, both cache locality and ALU efficiency collapse.

---

### 4. Where it *actually* makes sense

A shader-decoded JPEG-like format is genuinely compelling for:
* **Screen-space / 2D / UI / video / skyboxes / equirectangular panoramas / lightmaps:** Smooth photographic or low-frequency signals where you need 0.5–2 bpp, rarely need anisotropic filtering, and have high warp coherence.
* **WebGL / cross-platform delivery without transcoding:** No BC7 vs. ASTC vs. ETC2 matrix to juggle—just upload raw packed `RGBA32UI` textures or SSBOs and run one shader everywhere.
* **Replacing ASTC/BC1 at very low bitrates:** Smooth gradients (lightmaps, diffuse albedo, heightfields) look much better under a 1–2 bpp DCT than under 4×4 endpoint interpolation (which bands badly).

Where it usually makes **less** sense:
* **General 3D PBR materials (albedo/normal/roughness with anisotropic mipmapping):** If you want JPEG-class compression ratios for 3D scenes, the usual winning architecture is **compute-shader decode-to-cache** (decode visible tiles into a virtual texture atlas or transcode once on upload like Basis Universal / KTX2, then sample with hardware filtering).

---

### 5. What a well-designed "Shader-JPEG" looks like

If you were to design one specifically for fragment shaders, the sweet spot looks quite different from ISO JPEG:

* **Color space:** `YCoCg` (cheaper, integer-friendly) with 4:2:0 subsampling (e.g. four 8×8 Y blocks + one 8×8 Co + one 8×8 Cg per 16×16 macroblock, or 8×8 Y + 4×4 Co/Cg in one self-contained block).
* **Block size & alignment:** Pack each block into 64-bit (`uvec2`), 128-bit (`uvec4`), or 256-bit aligned chunks so one `texelFetch` grabs the entire block in a single coalesced load.
* **Coefficient representation (3 good options):**
  1. **Truncated low-frequency triangle (simplest, fastest):** Always store DC + the first `N` zigzag AC coefficients (e.g. 10 or 15) with fixed per-frequency bit widths (more bits for DC/low-freq, fewer for high-freq) + a 2-bit per-block mode flag (e.g. smooth / horizontal / vertical / high-contrast quantization scale).
  2. **Fixed-`K` sparse DCT (best quality for fixed-rate):** Store DC + the `K` largest AC coefficients in the block, each as `(6-bit freq index, signed quantized value)`. Constant loop count, zero divergence, and handles sharp diagonal/high-frequency edges far better than a fixed low-frequency triangle.
  3. **Tile-indexed variable-rate (closest to real JPEG compression ratios):** Keep a small `uint32` offset+count texture (one entry per 8×8 block) pointing into a packed coefficient buffer. Flat blocks store 1 coefficient (DC only); busy blocks store 16–32. Still `O(1)` random access, at the cost of a small indirection table and mild warp divergence.
* **Basis choice:** Standard 8×8 DCT is best for visual quality; **4×4 DCT** is much cheaper for bilinear border taps (and closer to BCn's granularity); **Walsh-Hadamard (WHT)** replaces multiplies with `±1` signs if ALU is tight, at the cost of blockier artifacts.

If you're thinking of prototyping this in `/home/minthos/koding/tc`, let me know your target use case (e.g., 2D images, lightmaps, 3D textures, target bpp, WebGPU/Vulkan/GLSL) and we can put together a concrete format spec, encoder, and fragment-shader benchmark.

## User

Textures for 3d rendering. I want variable rate for good compression ratio. Sebasian Aaltonen mentioned that combining multiple channels (albedo, normal, material properties) into one texture improves compression ratios because the channels have a lot of correlation with each other. I also wonder if we can bake mipmapping into the compression format to save a little more space. With deferred shading maybe we can amortize some of the performance downsides.

## Assistant

Yes—now you've landed squarely on the exact combination of ideas that makes shader-decoded 3D textures genuinely viable. In fact, the three pieces you just named (joint multi-channel compression, integrated mip hierarchy, and deferred shading) reinforce each other in ways that solve most of the problems of naive "JPEG in a fragment shader."

Here is how each piece plays out technically, where the real wins are, and where the traps are.

---

### 1. Multi-channel PBR correlation (the biggest compression win)

Sebastian Aaltonen's point is huge, and it's also why NVIDIA's Neural Texture Compression (NTC) beats BC7/ASTC by ~4× at equal quality: in a PBR material (albedo RGB + normal XY + roughness + metalness + AO + height = 7–9 channels), **spatial structure is massively correlated across channels**. Cracks, bricks, wood grain, and scratches occur at the same `(u, v)` locations everywhere. BCn/ASTC encodes each texture separately, paying the bit budget for spatial layout 3–4 times over.

In a non-neural, transform-based shader format, there are **three concrete ways** to exploit this:

1. **Per-material (or per-tile) cross-channel decorrelation (generalized `YCoCg`):**
   * Just as `RGB -> YCoCg` concentrates energy into luma so chroma can be heavily quantized or subsampled, you can compute a **PCA / KLT orthogonal matrix** across all 8–9 PBR channels during encoding (one tiny `C×C` matrix per material, stored in the header).
   * Principal component `P0` captures the dominant material variation (e.g., mortar vs. brick across albedo/roughness/AO simultaneously); `P1..P2` capture secondary color/material variation; `P5..P8` hold tiny residuals that compress almost to zero or can be stored at 1/4 spatial resolution.
   * **Decoder cost:** One small matrix multiply per pixel after decoding the spatial transform.

2. **Joint sparsity / shared spatial basis (saves both bits *and* ALU):**
   * Instead of independent DCT coefficient lists per channel, compress a block of `C` channels into **`R` latent spatial channels** (e.g., `R = 2..4` DCT blocks) plus a tiny per-block `C × R` mixing matrix (essentially per-block low-rank SVD + DCT).
   * You only run the DCT evaluation on `R = 2..4` channels instead of `8–9`, and every variable-rate frequency index / mode flag is paid **once** across all PBR channels.
   * Because variable-rate pointer overhead (say, a 32-bit `offset + count` per 8×8 block = 0.5 bpp total) is amortized across 8 channels, the indirection overhead drops to **~0.06 bpp per channel**—practically free.

3. **The normal-map subtlety (and a neat trick):**
   * Tangent-space normals `(Nx, Ny)` are the **spatial derivative** of surface height, so pixel-for-pixel they don't correlate linearly with albedo (an edge in albedo is symmetric; its derivative is antisymmetric).
   * However, if you evaluate a continuous DCT basis:
     \[
     H(u,v) = \sum_{x,y} c_{x,y} \cos(\omega_x u)\cos(\omega_y v)
     \]
     its analytical derivatives \(\frac{\partial H}{\partial u}\) and \(\frac{\partial H}{\partial v}\) use the **exact same coefficients** with \(\cos \to -\omega \sin\). That lets a single height/structure latent channel generate the bulk of `(Nx, Ny)` for free, leaving only a tiny, low-bitrate residual normal for non-integrable artist-painted details.

---

### 2. Baking mipmapping into the format

Standard mipmaps cost **+33.3% memory** (`1 + 1/4 + 1/16 + ...`) because coarse mips duplicate the low frequencies already present in mip 0. A multiresolution transform eliminates that redundancy completely—**if** you avoid one major GPU memory trap.

#### The trap: cache pollution at high mip levels
If an 8×8 block stores mip 0..3 together in one contiguous variable-rate chunk, then sampling a distant surface at mip 3 still drags a full 64–128 byte cache line packed with mip 0 high-frequency coefficients into L1/L2 cache and throws 95% of it away. Memory bandwidth collapses under minification.

#### The solution: band-separated (progressive) hierarchy
Separate the frequency bands into distinct mip buffers—essentially a **Laplacian / frequency-band pyramid**:

* **Coarse tail (`mip ≥ 3`, i.e. 1/8 resolution and smaller):** Only 1/64th the pixels (~1.6% of total size). Store this as a **normal hardware-sampled texture** (uncompressed or BC7). Distant objects pay **zero** shader decode cost and get 100% free hardware trilinear + 16× anisotropic filtering.
* **Mid detail band (`mip 1..2`):** Variable-rate DCT (or wavelet) **residual** added on top of the bilinear-upsampled `mip 3` base.
* **Fine detail band (`mip 0`):** Variable-rate DCT **residual** added on top of `mip 1`.

Why this layout is so strong:
* **Zero mip redundancy** (actually *negative* overhead, since residuals around zero quantize and compress tighter than absolute values).
* **Zero cache pollution:** Sampling at mip 2 never touches the mip 0 buffer.
* **Free texture streaming:** You can render immediately using `mip 3` + mid band while the fine band streams in from disk.
* **Free normal-to-roughness (Toksvig) mipmapping:** In an orthonormal DCT, by Parseval's theorem, the sum of squared dropped high-frequency coefficients directly gives you the sub-pixel normal variance at any LOD—so you can widen roughness analytically as you truncate high frequencies instead of losing specular highlights at a distance.

---

### 3. Deferred shading: classic G-Buffer vs. Visibility Buffer

Deferred shading helps, **especially** when combined with multi-channel textures, because you unpack all 8–9 PBR channels in one shot. But the exact flavor of deferred matters a lot:

* **Classic G-Buffer deferred shading:**
  * *Helps:* Lighting never touches the compressed textures, and all channels are decoded together once per G-Buffer write.
  * *Still hurts:* You decode textures during the geometry pass, so you still pay for **overdraw** (unless you run a Z-prepass first) and **2×2 fragment quad helper lanes** on dense meshes (up to 50–75% wasted decodes on small triangles).

* **Visibility Buffer (deferred texturing / compute material pass) — the ideal match:**
  * Geometry pass writes only a tiny `triangleID + instanceID` (32–64 bits). Zero texture decoding during rasterization, zero overdraw waste, zero helper-lane waste.
  * The material pass evaluates **at most 1 visible pixel per screen pixel** and shades straight to HDR—trading G-Buffer write/read bandwidth *and* texture bandwidth for ALU, which is the exact trade modern GPUs want to make.
  * **Material-binned compute tiles:** Bin screen tiles by material ID so every thread in a 32/64-wide warp decodes the **same** material (same KLT matrix, same descriptors, coherent L1 hits on the variable-rate coefficient buffer).
  * **Warp/shared-memory cooperation:** On close-up surfaces (where mip 0 is active and decode cost is highest), an 8×8 tile of screen pixels often lands inside only 1–4 texture blocks. A compute shader can cooperatively unpack the variable-rate block(s) into LDS/shared memory once and let all threads evaluate their `(u, v)` from it—dramatically amortizing the variable-rate bit-unpacking and eliminating warp divergence.

---

### 4. The remaining boss fight: filtering (bilinear, trilinear, anisotropic)

Even in a Visibility Buffer, naive multi-tap filtering (`4 bilinear × 2 trilinear × 4–8 aniso`) will multiply your shader decode cost by 8–32×. There are two genuinely practical ways around this:

1. **Stochastic texture filtering + TAA/TSR/DLSS (the modern cheat code):**
   * Instead of taking 4–16 decoded taps per pixel, jitter `(u, v)` and `lod` within the pixel's anisotropic filter footprint using blue noise, perform **exactly 1 single block decode per pixel**, and let temporal accumulation resolve bilinear/trilinear/anisotropic filtering.
   * This is exactly how NVIDIA makes Neural Texture Compression fast enough for real-time 3D—it completely eliminates bilinear block-border penalties and trilinear double-decodes.
2. **Frequency-domain prefiltering (for intra-block smoothness without jitter):**
   * For a continuous DCT block, multiplying each frequency coefficient \(C_{x,y}\) by a directional Gaussian/sinc attenuation factor derived from the UV Jacobian `[dUV/dx, dUV/dy]` gives you smooth intra-block filtering (including mild anisotropy!) in a **single** block evaluation. You only need extra taps (or stochastic jitter) when the footprint crosses block boundaries.

---

### Verdict

As a **general drop-in replacement for forward-rendered single-channel textures**, a variable-rate shader JPEG is hard to justify against BC7/ASTC.

As a **joint multi-channel PBR material format with band-separated mip residuals, decoded in a Visibility Buffer (ideally with stochastic filtering + TAA)**, it makes a *ton* of sense—you can realistically target **~1–2 bpp total for an entire 7–9 channel PBR material** (vs. ~16–24 bpp for separate BC7 albedo + BC5 normal + BC7 ORM/AO maps with +33% mipmaps) while keeping ALU and cache behavior very manageable.

If you'd like to turn this into a concrete prototype/benchmark in `/home/minthos/koding/tc` (e.g., an encoder + error/bpp evaluation + shader decoder), let me know what stack and scope you have in mind and we can put a plan together.

## User

A third way to do anisotropic filtering is to add another compute pass over the decoded texture data

## Assistant

Yes—that actually flips the entire economics of the format in your favor, provided the compute pass operates over **texture-space** decoded blocks (rather than screen-space pixels, since screen space is already aliased below Nyquist at grazing angles and can't recover true anisotropic footprints).

Once you split **block decode** from **filtering/shading** into two passes, several huge advantages unlock at once:

---

### 1. The two-pass pipeline (Visibility Buffer → Tile Decode → Filter/Shade)

1. **Visibility pass:** Rasterize `triangleID + instanceID`.
2. **Tile discovery:** Compute which `(materialID, mip, blockX, blockY)` blocks are touched by the screen—including the neighboring blocks needed for anisotropic footprints—and deduplicate them into a compact list of unique blocks.
3. **Compute Pass 1 (Block Decode):** One threadgroup/warp decodes each needed block into a decoded tile pool (either a per-frame scratch buffer or a persistent LRU cache).
4. **Compute Pass 2 (Anisotropic Filter + Shade):** Samples the decoded tile pool over each pixel's anisotropic UV footprint and shades the pixel.

---

### 2. Why this makes compression *much* better

Decoding whole blocks in Compute Pass 1 removes the two biggest constraints of fragment-shader decoding:

* **Real entropy coding is back on the table:** You don't have to decode a single pixel at a time anymore. A thread/subgroup decoding a whole 8×8 or 16×16 block amortizes the bit-stream unpack over 64–256 texels. You can use **Rice/Golomb, Huffman, or interleaved rANS** with per-block offsets—getting real JPEG/AVIF-class variable-rate compression instead of compromised fixed-structure approximations.
* **Fast separable IDCT:** Instead of an \(O(K)\) dot product per pixel, a compute shader runs a fast 1D-rows → 1D-columns butterfly IDCT in registers/LDS (roughly 4–8× fewer ops per texel).
* **Zero duplicate work on anisotropy:** A block touched by 16 anisotropic taps across 40 screen pixels is decoded **once**, not 640 times.

---

### 3. The key design choice: Compute aniso pass vs. Hardware TMU sampling

Once the blocks are decoded into memory, you have two choices for Pass 2:

* **Option A: Dedicated compute anisotropic filter over an atlas of exact 8×8 / 16×16 blocks (no borders)**
  * *Why compute wins over hardware TMU here:* Hardware anisotropic filtering needs contiguous neighboring texels, which forces **border padding** on every tile in a virtual texture atlas. For 16× anisotropy, you need up to an 8-texel border on each side. On a 16×16 tile, an 8px border turns it into 32×32 (**75% wasted memory and decode work!**).
  * A compute anisotropic pass can walk the elliptical footprint and look up neighboring blocks directly via a tiny hash/page table—**zero border padding**, works natively with tiny 8×8 JPEG blocks, and lets you compute **exact analytical Toksvig / normal-variance roughness** over the anisotropic ellipse at the same time.
  * *Downside:* You pay shader ALU and texture/buffer fetch instructions for the manual anisotropic taps (typically 4–8 bilinear taps along the major axis, or fewer with EWA).

* **Option B: Decode larger tiles (e.g. 64×64 + border) into an LRU image atlas + Hardware TMU**
  * *Why hardware TMU wins:* 16× anisotropic + trilinear filtering is essentially free fixed-function silicon.
  * *Downside:* At 64×64, a single grazing pixel pulls in 4096 texels (plus borders) even if only a narrow strip is visible, which hurts worst-case decode spikes.

---

### 4. Killer optimization: Decode into *latent* space, filter, then expand to PBR

This pairs directly with your multi-channel PBR idea.

Suppose your encoder projects 8–9 PBR channels (linear albedo RGB, unnormalized normal XY, linear roughness, metalness, AO) into **4 latent channels** via a per-material PCA/KLT matrix \(M\) (`8×4`). Because anisotropic filtering is a weighted linear average, **it commutes with the linear matrix multiply**:

\[
\sum_i w_i (M z_i) = M \left(\sum_i w_i z_i\right)
\]

So:
1. **Compute Pass 1** only decodes and writes **4 latent channels** per texel (e.g., 4 bytes/texel `RGBA8_SNORM` or 8 bytes `RGBA16F`) into the decoded tile cache—**half the memory footprint and half the write bandwidth** of decoding full PBR.
2. **Compute Pass 2** runs the anisotropic filter on just those **4 channels** (half the read bandwidth and filtering ALU).
3. Only **once per final screen pixel** do you multiply by `M` to reconstruct all 8–9 PBR channels (and normalize the averaged normal, using its shortened length `1 - |N|` to boost roughness).

*(Note: linear albedo, unnormalized normals, roughness, metalness, and AO all filter cleanly in linear space; only sRGB conversion has to happen before encoding/after decoding.)*

---

### 5. Per-frame scratch vs. Persistent LRU cache

| Approach | Memory | Frame-to-frame decode cost | Complexity |
| :--- | :--- | :--- | :--- |
| **Per-frame scratch pool** | Small, bounded by screen resolution (only visible blocks) | Re-decodes all visible blocks every frame | Low (no eviction, no cross-frame state) |
| **Persistent LRU cache** | Moderate fixed pool (e.g. 64–128 MB) | Only decodes newly visible / disoccluded blocks (~1–5% per frame) | Medium (page table + LRU eviction + mip fallback on budget overrun) |

With a **persistent LRU cache**, even a heavy variable-rate entropy decoder (rANS + multi-channel KLT + DCT + Laplacian mip residuals) costs almost nothing on steady-state frames, while keeping VRAM usage tiny compared to storing full BC7/BC5 mip chains for an entire scene.

---

### Summary of the full architecture

Put together, what you've converged on is essentially a **modernized, multi-channel, latent-space Virtual Texture Compression system**:
1. **Storage (VRAM):** Joint multi-channel PBR materials compressed via KLT/PCA → band-separated mip residuals → 8×8 DCT → variable-rate entropy coding (~1–2 bpp total for all PBR channels, zero +33% mip overhead).
2. **Cache (VRAM):** Small decoded tile pool storing only the **latent channels** (persistent LRU or per-frame scratch).
3. **Runtime:** Visibility Buffer → unique visible block list → Compute Pass 1 (full-block entropy + separable IDCT into latent cache) → Compute Pass 2 (borderless compute anisotropic filter over latent tiles → per-pixel KLT expansion to PBR → shade).

That is a legitimately coherent, research-grade real-time graphics architecture—not a gimmick. If you want to design and prototype this in `/home/minthos/koding/tc`, let me know what part you'd like to tackle first (e.g., offline multi-channel encoder + compression-ratio/PSNR benchmark on real PBR material sets, or a live GPU shader prototype in Vulkan/WebGPU/WGSL/GLSL).

## User

Actually most of my textures will be procedurally generated so I need the compression to also be done in the game. There is of course an endless rabbit hole of things we can do with procedurally generated textures but first I want you to benchmark this texture compression format.

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/rd_and_ablation.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/gpu_timings.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/visual_comparison.png"}
```

### Tool Run Terminal Command V2

## Assistant

I built an end-to-end **C++20 + Vulkan 1.2 compute benchmark** (`jtc_bench`) in `/home/minthos/koding/tc` implementing this format (**JTC — Joint Transform Compression**) and benchmarked both **compression quality/ablations** across 4 procedural 8-channel PBR materials (`Albedo RGB + Normal XY + Roughness + Metalness + AO`) and **real GPU runtime performance** (in-game procedural encoding, visibility-buffer tile decoding, borderless compute anisotropic filtering, and hardware TMU baselines) using `VK_QUERY_TYPE_TIMESTAMP` on both of your physical GPUs (**NVIDIA GeForce GTX 1650** and **AMD Radeon RADV Renoir**).

### Format Benchmarked
- **Joint cross-channel decorrelation:** Per-material 8×8 covariance reduction + Jacobi PCA/KLT (`src/jtc_cpu.hpp`, `SHADER_COV_REDUCE`, `SHADER_KLT_PROJECT`)
- **Baked closed-loop mip hierarchy:** `mip ≥ 3` (`128×128` for 1K) stored as an 8-bit base texture; `mip 2 → 1 → 0` encoded as closed-loop Laplacian residuals on top of bilinear-upsampled reconstructed parent mips
- **Transform + GPU-friendly variable-rate entropy coding:** Separable 8×8 orthonormal DCT + frequency-weighted quantization + loop-free `findLSB` Exp-Golomb-0 zero-run & adaptive Golomb-Rice(`k`) packing into 32-bit aligned blocks allocated in one pass via `atomicAdd` (`uint32` block directory per 8×8 block)
- **Full bit accounting:** Every bpp number below includes **payload + block directory + `mip ≥ 3` tail (×1.333) + header**, divided by `mip 0` pixels, for **all 8 PBR channels combined**.

---

### 1. Compression Ratio, Quality & Ablation Results

![Rate-Distortion and Ablation Study](/home/minthos/koding/tc/results/rd_and_ablation.png)

At **matched GGX Lit PBR PSNR** against real measured hardware `BC1 (Albedo) + BC5 (Normal) + BC1 (ORM)` (**21.33 bpp** with mipmaps):

| Procedural Material (1024² × 8 ch) | HW `BC1+BC5+BC1` (21.3 bpp) | `JTC-8ch` (iso-PSNR) | `JTC-6ch` (iso-PSNR) | `No-KLT` ablation | `No-Laplacian` ablation | Compression vs. `BC1+BC5+BC1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `brick_wall` | 41.46 dB | **3.89 bpp** | 3.92 bpp | 5.04 bpp | 5.58 bpp | **5.5× smaller** |
| `metal_panel` | 37.03 dB | **4.75 bpp** | 5.02 bpp | 5.49 bpp | 6.48 bpp | **4.5× smaller** |
| `mossy_rock` | 42.16 dB | 3.69 bpp | **3.37 bpp** | 4.07 bpp | 5.61 bpp | **5.8–6.3× smaller** |
| `wood_planks` | 42.35 dB | 3.26 bpp | **2.87 bpp** | 4.01 bpp | 4.75 bpp | **6.6–7.4× smaller** |

**Four key findings from the ablations:**
1. **Do *not* hard-truncate KLT to 4 channels (`JTC-4ch`) globally.** Because tangent-space `Nx` and `Ny` are spatial derivatives orthogonal to albedo/ORM, they consume 2 of the 4 principal components by themselves—leaving only 2 axes for Albedo RGB + Roughness + Metalness + AO. On `metal_panel` (yellow hazard stripes + rust + teal/olive paint + metalness), `JTC-4ch` hits a hard ceiling at **~26 dB** and desaturates minority colors (clearly visible below). Keeping **6–8 KLT axes** (`JTC-8ch`) and letting variable-rate coding spend **0 bits** on low-energy axes in quiet blocks fixes this completely—matching `BC4×8 HQ` (~49–52 dB, 42.7 bpp) at just **5–7 bpp**.
2. **Joint KLT decorrelation saves ~15–23% bitrate at iso-PSNR** (up to **+3–4 dB** at matched bitrate on correlated materials like `wood_planks` and `brick_wall`).
3. **Baked closed-loop Laplacian mip residuals are a huge win:** they cut **~30–34% total bitrate** vs. independent mip chains (`No-Laplacian`) while *increasing* PSNR slightly—more than eliminating standard mipmaps' +33.3% penalty.
4. **Variable-rate coding vs. fixed-rate (`Fixed4c`):** at equal quality, fixed-rate top-K DCT is **2.3–3.0× larger** than variable-rate Rice coding.

---

### 2. Visual Quality Comparison & 1080p Anisotropic Render

![Visual Quality Comparison](/home/minthos/koding/tc/results/visual_comparison.png)

- **`JTC-8ch` (~5.5 bpp total w/ mips)** is visually indistinguishable from the 96 bpp uncompressed reference—including sharp mortar seams, rivets, rust, and yellow hazard stripes—at **4× smaller memory than `BC1+BC5+BC1` (21.3 bpp)**.
- **`JTC-4ch` (~4.4 bpp)** shows exactly why hard 4-channel PCA truncation fails on rich materials: the yellow hazard stripes and orange rust on `metal_panel` wash out.
- **Bottom panel (1920×1080 grazed perspective plane):** Compute borderless 16× anisotropic filtering over the decoded latent tile pool (left) matches hardware 16× anisotropic `RGBA8` TMU sampling (right) all the way to the horizon with zero block border seams.

---

### 3. Real Vulkan GPU Performance (GTX 1650 & AMD Renoir)

![Vulkan GPU Benchmark Timings](/home/minthos/koding/tc/results/gpu_timings.png)

All GPU runs were verified end-to-end (GPU encode → GPU decode roundtrip verified at `4.42 bpp`, `37.96 dB` Lit PBR PSNR, `0.94°` mean normal error for the 4-ch Vulkan prototype).

| Benchmark Stage | NVIDIA GTX 1650 (dGPU) | AMD RADV Renoir (iGPU) | Notes |
| :--- | :---: | :---: | :--- |
| **In-Game Procedural Encode (1024² × 8ch + mips)** | **2.31 ms** (454 Mtex/s) | **5.00 ms** (210 Mtex/s) | Cov `0.16ms` + KLT `0.15ms` + Mips `0.09ms` + DCT/VR `1.91ms` |
| **In-Game Procedural Encode (2048² × 8ch + mips)** | **6.44 ms** (651 Mtex/s) | **15.97 ms** (263 Mtex/s) | Scales cleanly (~2.8× for 4× pixels); 8-ch KLT is ~1.5–1.8× |
| **Pass 1 Decode: 256 blocks (LRU steady ~1.5%)** | **0.027 ms** | **0.051 ms** | Virtually free per frame with persistent LRU tile cache |
| **Pass 1 Decode: 1,024 blocks (heavy pan ~6%)** | **0.059 ms** | **0.119 ms** | |
| **Pass 1 Decode: 4,096 blocks (scratch 25%)** | **0.201 ms** | **0.424 ms** | Viable even without a persistent LRU cache |
| **Pass 1 Decode: Full 1024² (16,384 blocks)** | **0.754 ms** (1.39 Gtex/s) | **1.638 ms** (640 Mtex/s) | Full 2048² (65,536 blks): `1.93 ms` GTX / `3.18 ms` AMD |
| **1080p Shade: Direct Frag DCT (1-tap stoch.)** | 4.60 ms | 10.78 ms | Per-pixel stream unpack + dot product |
| **1080p Shade: Direct Frag DCT (4-tap bilinear)** | 14.36 ms | 40.62 ms | Unviable without tile decode or stochastic+TAA |
| **1080p Shade: Compute Borderless Aniso 4× / 8× / 16×** | **1.53 / 2.08 / 2.15 ms** | **4.81 / 7.86 / 8.07 ms** | Zero border padding, 8×8 page-table tile pool |
| **1080p Shade: HW TMU 16× on 1× 4ch Latent + KLT** | **0.40 ms** | **1.95 ms** | **1.7× faster than 3× BCn** on GTX 1650! |
| **1080p Shade: HW TMU 16× on 3× BC1+BC5+BC1** | **0.70 ms** | **1.99 ms** | Real Vulkan `BC1` + `BC5` + `BC1` hardware textures |
| **1080p Shade: HW TMU 16× on 3× RGBA8/RG8** | **0.77 ms** | **2.75 ms** | Uncompressed hardware baseline |

---

### Bottom-Line Engineering Takeaways

1. **In-game procedural encoding is genuinely fast enough.** After parallelizing non-zero coefficient detection with a 64-bit LDS bitmask (`atomicOr` + `findLSB` in `src/shaders.hpp`), compressing a full **1024×1024 × 8-channel procedural PBR material + full mip chain** takes **2.31 ms** on a 2019 GTX 1650 (`6.44 ms` for 2048×2048)—faster than high-quality GPU BC7 encoders while giving **4.5–7.4× better compression than `BC1+BC5+BC1`**.
2. **Two-pass compute decode completely crushes fragment-shader decoding.** Decoding 4,096 visible 8×8 blocks takes just **0.20 ms** (vs. **4.6–14.4 ms** for direct fragment-shader DCT at 1080p), and with an LRU cache (`256` miss blocks/frame) decode drops to **0.03 ms**.
3. **Pass 2 filtering insight — hardware TMU on latent tiles beats manual compute aniso by 5×:**
   - **Manual compute borderless 16× aniso** over 8×8 tiles avoids border padding, but costs **2.15 ms** at 1080p on GTX 1650 (**8.07 ms** on Renoir iGPU)—about **3× slower** than hardware BCn sampling (`0.70 ms`).
   - **Decoding into a latent LRU tile atlas (e.g., 32×32 or 64×64 tiles with small 2–4 px borders for 4×–8× aniso) and using hardware TMU sampling + per-pixel KLT expansion** ran in **0.40 ms** (faster than 3-texture hardware `BC1+BC5+BC1` at `0.70 ms`!).
   - And because **6–8 KLT channels** are needed to avoid chroma loss on complex materials, a great practical sweet spot is **two `RGBA8_SNORM` latent cache textures (up to 8 latent channels, 2 HW TMU fetches instead of 3)**—preserving full 8-channel fidelity while still being faster than 3-texture BCn and ~5× smaller in VRAM.

### Reproducing / Extending
All code and raw CSV data are in `/home/minthos/koding/tc`:
- `src/pbr_gen.hpp` — procedural 8-ch PBR generators & GGX quality evaluator
- `src/bcn_ref.hpp` — BC1/BC4/BC5 encoders & decoders
- `src/jtc_cpu.hpp` — reference JTC codec with all ablation toggles
- `src/shaders.hpp` & `src/vk_bench.hpp` — Vulkan 1.2 compute shaders & timestamp harness
- `scripts/plot_results.py` — generates the three PNG charts in `results/`
- Run `make && ./jtc_bench` (or `./jtc_bench --gpu-only` / `--cpu-only`) to re-run at any time.

## User

Let's render some common test scenes such as sponza and bistro using 8 channel with LRU and compare it to uncompressed and hardware compressed

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Get Mcp Tools

```
{"server":"cursor","toolName":"WebSearch","toolCallId":"0_tool_ac13381c-911e-434d-831f-61bb95881"}
```

### Tool Web Search

```
{"searchTerm":"\"Bistro_v5_2.zip\" OR \"BistroExterior\" gltf download github OR nvidia orca","toolCallId":"0_tool_99458fc2-7d7f-4fa8-a3ee-f55c74c08"}
```

### Tool Web Search

```
{"searchTerm":"\"BistroExterior.glb\" OR \"Bistro_v5_2.zip\" OR \"bistro.glb\" download direct link","toolCallId":"0_tool_c8167448-d972-4045-bf13-8f66ad2c5"}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705590.txt"}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":180,"limit":160}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":330,"limit":95}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_sponza_uncomp.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_sponza_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_sponza_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_sponza_bcn.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":520,"limit":65}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":625,"limit":65}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":740,"limit":110}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":830,"limit":60}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1020,"limit":65}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1095,"limit":65}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1545,"limit":65}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/flythrough_sponza.csv","offset":1,"limit":35}
```

### Tool Ripgrep Raw Search

```
{"pattern":"2560|4096|LRU_GRID|LRU_ATLAS|LRU_MAX_SLOTS|63u|>> 6u","path":"/home/minthos/koding/tc/src","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_4916a4d1-8327-4bb0-894b-75758e49a","offset":0}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":755,"limit":30}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1160,"limit":40}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1345,"limit":45}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":990,"limit":30}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/flythrough_sponza.csv","offset":1,"limit":65}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_uncomp.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_bcn.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":480,"limit":45}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":400,"limit":65}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/flythrough_bistro.csv","offset":1,"limit":35}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":975,"limit":25}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_uncomp.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_jtc8.png"}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_uncomp.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/scene_summary.csv"}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/scene_visual_sponza.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/scene_visual_bistro.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/scene_metrics_and_lru.png"}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/scene_metrics_and_lru.png"}
```

## Assistant

We built a real-time **1920×1080 Vulkan 1.2 Visibility-Buffer PBR renderer** (`scene_bench`) with a live, 100% GPU-driven **8-channel JTC + Persistent LRU tile cache** (`src/jtc8_codec.hpp`, `src/gltf_scene.hpp`, `src/scene_shaders.hpp`, `src/scene_bench.cpp`), and benchmarked it head-to-head against **Uncompressed RGBA8** and **Hardware BC1+BC5+BC1** across 60-frame camera flythroughs on **Khronos Sponza** and **Amazon Lumberyard Bistro** on the **NVIDIA GeForce GTX 1650 (4 GB VRAM)**.

---

### Visual Comparisons (1920×1080, Frame 30 + Zoomed Crops + 8× Error Heatmaps)

![Khronos Sponza 3-way visual comparison](/home/minthos/koding/tc/results/scene_visual_sponza.png)

![Amazon Lumberyard Bistro 3-way visual comparison](/home/minthos/koding/tc/results/scene_visual_bistro.png)

---

### Telemetry, VRAM Scaling & 60-Frame Live GPU LRU Behavior

![Sponza and Bistro VRAM, Frame Time Breakdown, and Live LRU Telemetry](/home/minthos/koding/tc/results/scene_metrics_and_lru.png)

---

### Measured Results on NVIDIA GeForce GTX 1650 (1920×1080, 60-Frame Flythrough)

All three modes render the exact same **2048² PCF shadow map**, **Visibility Buffer** (`R32_UINT` + `D32_SFLOAT` with alpha cutout), and **Cook-Torrance GGX + hemisphere IBL + ACES tonemap** shader. Both scenes are capped at `max_tex_dim = 1024` so all three modes fit sequentially in the GTX 1650's 4 GB VRAM; native 4K/2K Bistro VRAM scaling is shown in Panel A.

**Khronos Sponza** — `262,267` triangles, `26` unique PBR materials (`25.2 Mpx` mip 0):
- **Uncompressed RGBA8:** `338.8 MB` VRAM (`107.7 bpp`) | Steady: **`1.66 ms`** (`Vis 0.49` + `Shade 1.15`) | Reference
- **HW BC1+BC5+BC1:** `70.3 MB` VRAM (`22.3 bpp`) | Steady: **`1.59 ms`** (`Vis 0.49` + `Shade 1.01`) | Render PSNR: **`45.86 / 45.04 / 44.74 dB`** (`f0/f30/f59`, MAE `0.94 / 255`)
- **JTC-8ch + Persistent LRU (`q=0.045`):**
  - **VRAM:** **`30.9 MB`** compressed (`9.82 bpp`, **2.27× smaller than HW BCn**, **11.0× smaller than Uncompressed**) + `104.9 MB` fixed LRU pool = `135.7 MB` total
  - **GPU Time:** Cold Frame 0: **`34.37 ms`** (`4,010` tiles decoded in `29.75 ms`); Steady (median `f1..59`): **`3.49 ms` (287 FPS)** = `Vis 0.45` + `Discover/LRU 0.41` + `Decode 1.37` + `Shade 1.36`
  - **1080p Quality vs. Uncompressed:** **`44.85 / 43.23 / 44.24 dB`** (`f0/f30/f59`, MAE **`0.97 / 255`** — within `0.03 LSB` of hardware BCn!)

**Amazon Lumberyard Bistro** — `4,209,006` triangles, `196` unique PBR materials (`327` real BC7 `.dds` source textures, `160.8 Mpx` mip 0):
- **Uncompressed RGBA8:** `2,155.6 MB` VRAM (`107.3 bpp`) | Steady: **`3.58 ms`** (`Vis 2.57` + `Shade 1.16`) | Reference
- **HW BC1+BC5+BC1:** `440.7 MB` VRAM (`21.9 bpp`) | Steady: **`3.47 ms`** (`Vis 2.42` + `Shade 1.03`) | Render PSNR: **`46.50 / 44.03 / 48.65 dB`** (`f0/f30/f59`, MAE `0.75 / 255`)
- **JTC-8ch + Persistent LRU (`q=0.045`):**
  - **VRAM:** **`120.4 MB`** compressed (`5.99 bpp`, **3.66× smaller than HW BCn**, **17.9× smaller than Uncompressed**) + `104.9 MB` fixed LRU pool = **`225.2 MB` total** (**1.96× smaller than HW BCn** and **9.57× smaller than Uncompressed**, *including* the entire cache!)
  - **GPU Time:** Cold Frame 0: **`9.41 ms`** (`1,655` tiles decoded in `3.85 ms`); Steady (median `f1..59`): **`4.94 ms` (203 FPS)** = `Vis 2.39` + `Discover/LRU 0.43` + `Decode 0.65` + `Shade 1.49`
  - **1080p Quality vs. Uncompressed:** **`47.39 / 42.01 / 46.56 dB`** (`f0/f30/f59`, MAE **`0.62 / 255`** — **lower mean absolute pixel error than hardware BC1+BC5+BC1's `0.75 / 255`!**)

---

### Key Engineering Findings from Real 3D Scenes

1. **The fixed-size LRU pool flips from overhead to massive win as scene complexity scales:**
   - Our persistent GPU LRU atlas is `8,192` physical `40×40` tiles (`32×32` core + `4px` wrapped border for hardware 8× anisotropic filtering) across `2 × 5120×2560 RGBA8_UNORM` textures = **`104.9 MB` fixed VRAM**, completely independent of scene texture count.
   - On tiny **Sponza** (`26` materials), that fixed `104.9 MB` cache makes total VRAM (`135.7 MB`) slightly larger than `HW-BC1+BC5+BC1` (`70.3 MB`), even though the compressed textures are `30.9 MB` vs `70.3 MB`.
   - On **Bistro (1K)** (`196` materials), total VRAM (`225.2 MB`) is already **half of `HW-BC1+BC5+BC1` (`440.7 MB`)** and **9.6× smaller than Uncompressed (`2.16 GB`)**.
   - At **Bistro's native 4K/2K resolutions** (`1.016 Gpx` mip 0 across 230 textured materials), Uncompressed needs **`13.55 GB`** and native `HW-BC7×3` needs **`4.06 GB`** (exceeding a 4 GB GTX 1650), while `JTC-8ch + 105 MB LRU` needs only **`~865 MB` total** (`~760 MB` compressed + `105 MB` LRU — **15.7× smaller than Uncompressed, 4.7× smaller than BC7×3**).

2. **Three architectural details that made real-time 8-channel LRU work cleanly at 200+ FPS:**
   - **Parallel 256-thread GPU LRU allocator (`SHADER_LRU_ALLOC`):** Our first single-threaded clock-scan allocator spent `623 ms/frame` scanning global memory when the cache filled. Replacing it with a single 256-thread workgroup doing a 4-tier age bucket scatter in shared memory dropped LRU eviction + `vkCmdDispatchIndirect` generation to **`0.04 ms/frame`** (a **>15,000× speedup**) with zero CPU-GPU stalls.
   - **Don't pin closed-loop parent mips once a child is resident:** `SHADER_LRU_DISCOVER` only walks up the parent mip chain (`mip + 1 .. 2`) when a tile *misses* (so the closed-loop Laplacian decoder has its bilinear parent ready); once resident, parent slots naturally age out and get reclaimed.
   - **Latent-space trilinear filtering:** Because per-material 8×8 KLT is linear, blending `mip0` and `mip0 + 1` in 8-channel latent space (`mix(a, b, frac)`) before a single KLT inverse expansion is mathematically identical to PBR-space trilinear filtering and matches hardware `textureGrad` smoothly (`0.62–0.97 / 255` MAE) with zero visible tile seams.

3. **Real-world streaming spikes are visible and well-bounded:**
   - Look at Frame 13 in Bistro (Panels C & D): when the camera rounds a building corner and suddenly uncovers the Parisian boulevard + Bistro facade + Vespa, the LRU absorbs `~850` simultaneous misses in a single `~9 ms` decode burst (`~10 ms` total frame), then settles immediately back to `~0.65 ms` decode / `4.94 ms` total (`>200 FPS`). In a production engine, capping per-frame decode budget (e.g., 256 tiles/frame) with our existing graceful `mip+1 -> mip 2 -> baseMip3` fallback eliminates even that single-frame corner spike completely.

---

### Artifacts & How to Re-Run
- Renderer & codec: `src/jtc8_codec.hpp`, `src/gltf_scene.hpp`, `src/scene_shaders.hpp`, `src/scene_bench.cpp`
- Plotting script: `scripts/plot_scene_results.py`
- Raw data: `results/scene_summary.csv`, `results/flythrough_sponza.csv`, `results/flythrough_bistro.csv`
- Re-run: `make scene_bench && ./scene_bench` (flags: `--sponza-only`, `--bistro-only`, `--q <float>`, `--frames <N>`, `--max-dim <N>`)

## User

<timestamp>Friday, Nov 27, 2026, 8:17 PM (UTC+1)</timestamp>
<system_notification>
The following task has finished. If you were already aware, ignore this notification and do not restate prior responses.

<task>
kind: shell
status: success
task_id: 705590
title: Download Amazon Lumberyard Bistro glTF geometry and DDS PBR textures
tool_call_id: 0_tool_7c7310d4-c2e7-47f5-a478-27d235315
output_path: /home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705590.txt
</task>
</system_notification>
<user_query>Briefly inform the user about the task result and perform any follow-up actions (if needed).</user_query>

## Assistant

The Amazon Lumberyard Bistro asset download (`bistro.gltf`, `bistro.bin`, and all 343 `.dds` textures) completed cleanly and was already used in the Sponza & Bistro benchmark above—no further action is needed unless you'd like to run additional sweeps (e.g., native 2K/4K textures, per-frame decode budget caps, or testing on the AMD Renoir GPU).

## User

Show me the command to render bistro with the full texture resolution compressed

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1560,"limit":70}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1070,"limit":60}
```

### Tool Run Terminal Command V2

## Assistant

With the current `scene_bench` binary, the command to uncap Bistro to its full native 4K (`4096×4096`) texture resolution is:

```bash
./scene_bench --bistro-only --max-dim 4096
```

*(You can also pass `--q 0.045` to tune JTC quality/bitrate or `--frames 60` for flythrough length.)*

**Two caveats before running it as-is on your GTX 1650 (4 GB VRAM / 31 GB free RAM):**
1. **No `--jtc-only` / `--skip-uncomp` flag yet:** `run_scene_benchmark` (`src/scene_bench.cpp:1081`) currently always runs `Uncompressed-RGBA8` and `HW-BC1+BC5+BC1` before `JTC-8ch+LRU`. At `--max-dim 4096`, `Uncompressed-RGBA8` will try to allocate **~13.5 GB VRAM** and hit `VK_ERROR_OUT_OF_DEVICE_MEMORY` before reaching the compressed modes (and even `HW-BC1+BC5+BC1` is ~2.8 GB VRAM).
2. **Peak host RAM during load:** `load_gltf_scene` currently holds all 196 decoded materials in RAM simultaneously as `float32 × 8` (~28–32 GB at full 4K/2K), which is right at your 31 GB free RAM ceiling with 0 swap.

If you'd like, I can add `--jtc-only` / `--bcn-only` flags and stream-encode materials one at a time (freeing each `float[8]` material right after encoding) so you can run full native 4K Bistro compressed cleanly in < 2 GB RAM and < 1 GB VRAM on the GTX 1650.

## User

Yes do that

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gltf_scene.hpp","offset":430,"limit":135}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gltf_scene.hpp","offset":375,"limit":60}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gltf_scene.hpp","offset":175,"limit":75}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":660,"limit":50}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":625,"limit":38}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":560,"limit":48}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gltf_scene.hpp","offset":45,"limit":30}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gltf_scene.hpp","offset":330,"limit":45}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gltf_scene.hpp","offset":90,"limit":55}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":505,"limit":65}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1465,"limit":70}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1,"limit":30}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_4k_jtc8.png"}
```

## Assistant

Done — added `--jtc-only`, `--bcn-only`, and `--skip-uncomp` flags plus bounded streaming JTC-8ch encoding during `load_gltf_scene` (`src/gltf_scene.hpp` & `src/scene_bench.cpp`) so each uncompressed `float32×8` material is freed immediately after encoding (keeping host RAM under ~2.5 GB even at 4K).

### Command to Render Full Native 4K Bistro (Compressed)

```bash
./scene_bench --bistro-only --jtc-only --max-dim 4096
```

*(Optional flags: `--q 0.045` for quality/bitrate, `--frames 60` for flythrough length; output saved to `results/render_bistro_jtc8.ppm` and `results/flythrough_bistro.csv`.)*

---

### Verified Run on NVIDIA GeForce GTX 1650 (4 GB VRAM)

We rebuilt and ran the exact command above across all **196 unique PBR materials** (`4,209,006` triangles, **`819.8 Mpx`** mip-0 texels, **`1,050,786`** virtual `32×32` tiles) at full native 4K/2K texture resolution:

- **VRAM:** **`591.3 MB`** compressed (**`5.77 bpp`** — `317.0 MB` payload + `67.2 MB` block dir + `136.6 MB` mip≥3 base + `70.5 MB` alpha/meta) + **`104.9 MB`** fixed 8,192-slot LRU atlas = **`696.2 MB` total VRAM**
  - Compare on the exact same `819.8 Mpx` scene: **`~10.95 GB`** Uncompressed RGBA8 (**15.7× larger**, OOMs a 4 GB GPU), **`~3.28 GB`** native HW BC7×3 (**4.7× larger**), **`~2.25 GB`** HW BC1+BC5+BC1 (**3.2× larger**).
- **1920×1080 GPU Performance:**
  - **Cold Frame 0 (empty cache):** **`14.70 ms`** (`2,690` tiles decoded in `8.03 ms`)
  - **Steady-State (median `f1..59`):** **`5.03 ms` (199 FPS)** — `Vis 2.56 ms` + `Discover/LRU 0.41 ms` + `Decode 0.68 ms` (`321` misses/frame) + `Shade 1.45 ms` — only **`+0.09 ms`** slower than the 1K Bistro run (`4.94 ms`) despite **5.1× more source texels**.
- **Stream-load + CPU JTC encode time:** `122.4 s` (3-worker bounded stream).

![Full native 4K Bistro rendered with JTC-8ch + Persistent GPU LRU on GTX 1650](/home/minthos/koding/tc/results/render_bistro_4k_jtc8.png)

## User

CPU encoding is silly when we have a GPU that can do it. I also want to see a performance and quality comparison with 4x msaa between the uncompressed half resolution scene and the compressed full resolution scene.

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":455,"limit":75}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":580,"limit":90}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc8_codec.hpp","offset":170,"limit":95}
```

### Tool Edit File V2

### Tool Ripgrep Raw Search

```
{"pattern":"(create_sampler|create_buffer|destroy_buffer|upload_buf|download_buf|destroy_pipe|create_compute_pipeline)","path":"/home/minthos/koding/tc/src/vk_bench.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_ba422659-e420-4183-ab51-86158bd75","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/vk_bench.hpp","offset":245,"limit":70}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gltf_scene.hpp","offset":655,"limit":65}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":730,"limit":120}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":850,"limit":95}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":945,"limit":60}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":710,"limit":50}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":1185,"limit":60}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":235,"limit":85}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":350,"limit":40}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":525,"limit":85}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Ripgrep Raw Search

```
{"pattern":"struct Pipe","path":"/home/minthos/koding/tc/src/vk_bench.hpp","outputMode":"content","contextAfter":8,"caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_c8b85536-5542-44e7-aa48-4fd07ad93","offset":0}
```

### Tool Ripgrep Raw Search

```
{"pattern":"(struct KLT|jacobi)","path":"/home/minthos/koding/tc/src/jtc_cpu.hpp","outputMode":"content","contextAfter":6,"caseInsensitive":false,"multiline":false,"toolCallId":"1_tool_c8b85536-5542-44e7-aa48-4fd07ad93","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_cpu.hpp","offset":110,"limit":65}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc8_codec.hpp","offset":285,"limit":70}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc8_codec.hpp","offset":350,"limit":40}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_4k_gpuenc_check.png"}
```

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":660,"limit":65}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":160,"limit":45}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1660,"limit":105}
```

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":375,"limit":90}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":680,"limit":90}
```

### Tool Run Terminal Command V2

### Tool Ripgrep Raw Search

```
{"pattern":"struct LruStateReadback|misses_m2 =","path":"/home/minthos/koding/tc/src/scene_bench.cpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_1bc83e0b-dc60-4032-8662-7bc1f9ee7","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":95,"limit":16}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_4k_msaa4_gt.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_half_msaa4_uncomp.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_4k_msaa4_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_half_msaa4_uncomp.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_bistro_4k_msaa4_jtc8.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":1320,"limit":110}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":840,"limit":120}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":955,"limit":110}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":900,"limit":60}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":580,"limit":75}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":450,"limit":95}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":315,"limit":110}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1070,"limit":95}
```

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":255,"limit":70}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_half_msaa4_uncomp.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/render_sponza_4k_msaa4_gt.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_sponza_half_msaa4_uncomp.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_sponza_4k_msaa4_jtc8.png"}
```

### Tool Ripgrep Raw Search

```
{"pattern":"build_camera_path","path":"/home/minthos/koding/tc/src/scene_bench.cpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_992be40d-c248-46c8-86c8-8ec3c3a1e","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":494,"limit":32}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":450,"limit":90}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":340,"limit":65}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":950,"limit":36}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1985,"limit":35}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2345,"limit":35}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2490,"limit":30}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2600,"limit":65}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Glob File Search

```
{"globPattern":"scripts/*.py"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/scripts/plot_scene_results.py","offset":1,"limit":45}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/msaa4_visual_comparison.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/msaa4_perf_and_encode.png"}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/msaa4_perf_and_encode.png"}
```

## Assistant

Both parts are implemented and benchmarked on your **NVIDIA GeForce GTX 1650 (4 GB VRAM)** at `1920×1080`:

---

### 1. Full GPU-Accelerated 8-Channel JTC Encoder (`src/gpu_jtc8_enc.hpp`)

Replaced CPU encoding with a complete Vulkan compute pipeline (`GpuJtc8Encoder`):
- Hardware `VK_FORMAT_BC7_UNORM_BLOCK` texture sampling directly from `.dds` files (or `RGBA8` for `.png/.jpg`), packing all 8 PBR channels (`RGBA16F`) and collecting strided per-workgroup covariance statistics (`SHADER_ENC_PACK_STATS`).
- Host 8×8 Jacobi KLT eigensolver (`< 0.05 ms`/material), followed by GPU KLT projection + atomic sortable-uint global min/max (`SHADER_ENC_KLT_MINMAX`), GPU latent mip pyramid + quantized `BaseMip3` (`SHADER_ENC_DOWNSAMPLE`), and closed-loop Laplacian 8×8 DCT + parallel 8-channel Golomb-Rice parameter search + atomic variable-rate bitstream packing (`SHADER_ENC_JTC8_MIP`) bit-compatible with `SHADER_JTC8_DECODE_TILE`.
- Eliminated 768 bytes/thread of local-memory register spilling in `SHADER_ENC_JTC8_MIP` (parallelizing channel Rice cost estimation across threads `0..7` and shared buffer zeroing across all 64 threads) and reused a persistent 68 MB mapped staging buffer, cutting pure GPU compute from `14.26 s` to **`3.47 s`**.

| Scene | Textures / Mip-0 Pixels | CPU Encoder | GPU Wall Time (incl. disk I/O) | Pure GPU Compute | Speedup |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Bistro (Native 4K)** | 196 mats / `819.8 Mpx` (2.1 GB `.dds`) | `122.4 s` | **`11.63 s`** | **`3.47 s`** (`236 Mpx/s`) | **10.5× wall / 35.3× compute** |
| **Sponza (Native 1K)** | 26 mats / `25.2 Mpx` | — | **`1.49 s`** | **`0.24 s`** (`106 Mpx/s`) | sub-second compute |

*(Verified bit-compatibility: GPU-encoded vs. CPU-encoded 1080p 4K Bistro renders match at **55.13 dB PSNR**, MAE `0.13 / 255`.)*

---

### 2. 4× MSAA Comparison: Uncompressed Half-Res vs. JTC-8ch Full-Res

Implemented 4× MSAA visibility-buffer rendering (`VK_SAMPLE_COUNT_4_BIT` `R32_UINT` visbuffer + `D32_SFLOAT` depth) with centroid-weighted linear HDR resolve and single-call-site register-optimized compute shaders (`src/scene_shaders.hpp`, `run_compare_4k_msaa4` in `src/scene_bench.cpp`, invoked via `./scene_bench --compare-4k-msaa`).

To score **Bistro 4K** objectively on a 4 GB GPU (where Full-4K Uncompressed needs `10,950 MB` and OOMs), a chunked `RGBA32F` HDR ground-truth accumulator (`build_shader_shade_hw_chunk_msaa4` + `build_shader_tonemap_hdr`) renders the exact Full-4K Uncompressed 4× MSAA reference in 12 VRAM-safe batches (`≤ 900 MB` each). Also ensured Half-Res downsamples cleanly via hardware 2×2 box filtering from DDS mip 0 (avoiding pre-baked alpha darkening in Bistro's DDS mip 1).

#### Measured Results (`1920×1080`, 4× MSAA, 60-frame flythrough, GTX 1650 4 GB)

| Scene | Mode | VRAM Total | Steady Frame Time (FPS) | Pass Breakdown (`Vis / Disc / Dec / Shade`) | PSNR vs. Full-Res 4× MSAA GT (`f0 / f30 / f59`) | Avg MAE |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| **Bistro (4.21M tris, 4K)** | Uncomp Half-Res (2K) | `2,799.6 MB` | **`5.25 ms` (190 FPS)** | `3.28 / — / — / 1.97 ms` | `52.52 / 60.23 / 58.45 dB` | `0.11 / 255` |
| **Bistro (4.21M tris, 4K)** | **JTC-8ch Full-4K + LRU** | **`696.6 MB`** (`591.8 + 104.9`) | **`8.38 ms` (119 FPS)** | `3.21 / 0.83 / 0.68 / 3.81 ms` | `46.16 / 45.54 / 48.71 dB` | `0.60 / 255` |
| **Sponza (262K tris, 1K)** | Uncomp Half-Res (512) | `87.1 MB` | **`2.39 ms` (418 FPS)** | `0.96 / — / — / 1.39 ms` | `40.13 / 41.78 / 39.82 dB` | `0.95 / 255` |
| **Sponza (262K tris, 1K)** | **JTC-8ch Full-1K + LRU** | `135.7 MB` (`30.8 + 104.9`) | **`6.39 ms` (156 FPS)** | `0.94 / 0.75 / 1.36 / 3.34 ms` | **`43.28 / 42.09 / 42.54 dB`** | `1.20 / 255` |

![GPU Encoding & 4x MSAA Performance/Quality Dashboard](/home/minthos/koding/tc/results/msaa4_perf_and_encode.png)

![4x MSAA Visual Quality Comparison — Bistro 4K & Sponza 1K](/home/minthos/koding/tc/results/msaa4_visual_comparison.png)

#### Key Takeaways
1. **VRAM Efficiency:** On Bistro, **JTC-8ch Full-4K + LRU uses `696.6 MB` total VRAM** — **4.02× less than Uncompressed Half-Res (`2,800 MB`)** and **15.7× less than Full-4K Uncompressed (`10,950 MB`)**, keeping full 4K mip-0 assets comfortably inside a 4 GB card.
2. **Quality Depends on Whether Mip 0 Is Screen-Visible:**
   - **Sponza (mip-0 bound at 1080p, `1K` vs `512`):** Half-Res visibly blurs the foreground stone arches, frieze carvings, and woven curtains (Crops C & D), so **JTC-8ch Full-Res wins by `+0.3` to `+3.15 dB`** across all frames.
   - **Bistro wide street view at 1080p (`4K` vs `2K`):** Because most 4K facade surfaces are 8–18 m away and sampled around mip ≥ 1, Half-Res (`2K`, which equals native mip 1) achieves `52.5–60.2 dB` on the wide view, while JTC-8ch Full-4K holds `45.5–48.7 dB` (`0.60/255` MAE — visually indistinguishable in Crops A & B) at **1/4 the VRAM** while retaining full 4K detail for close-ups / 4K displays.
3. **4× MSAA Performance Cost:** Moving JTC-8ch Full-4K Bistro from 1× MSAA (`5.03 ms`, 199 FPS) to 4× MSAA (`8.38 ms`, 119 FPS) adds `+3.35 ms` (`+0.65 ms` visbuffer raster, `+0.42 ms` edge discovery, `+2.36 ms` multi-sample shading; tile decode stays flat at `0.68 ms`). Eliminating `MatMeta` struct-by-value copies and double-inlining in the 4× MSAA shade shaders brought Bistro JTC-8ch 4× MSAA down from `10.76 ms` to **`8.38 ms` (119 FPS)** — well inside a 60–120 FPS budget, with Uncompressed Half-Res running at **`5.25 ms` (190 FPS)** (`1.60×` faster in steady state, at `4.02×` the VRAM cost).

#### Artifacts Generated
- `src/gpu_jtc8_enc.hpp`, `src/scene_shaders.hpp`, `src/scene_bench.cpp`, `scripts/plot_4k_msaa_compare.py`
- `results/msaa4_compare_summary.csv`, `results/flythrough_bistro_4k_msaa4.csv`, `results/flythrough_sponza_4k_msaa4.csv`
- `results/msaa4_perf_and_encode.png`, `results/msaa4_visual_comparison.png`

## User

The multisampled shading, does it also multisample fragments that belong to the same surface by any chance? MSAA should only antialias edges, since AF handles texture multisampling.

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":900,"limit":65}
```

### Tool Run Terminal Command V2

```
{"command":"python3 -c '\nimport json\nfor name, path in [(\"sponza\", \"assets/sponza/Sponza.gltf\"), (\"bistro\", \"assets/bistro/bistro.gltf\")]:\n    with open(path) as f:\n        g = json.load(f)\n    total_v = sum(g[\"accessors\"][p[\"attributes\"][\"POSITION\"]][\"count\"] for m in g[\"meshes\"] for p in m[\"primitives\"])\n    total_i = sum(g[\"accessors\"][p[\"indices\"]][\"count\"] for m in g[\"meshes\"] for p in m[\"primitives\"] if \"indices\" in p)\n    print(f\"{name:8s}: total_verts={total_v:,}  total_indices={total_i:,}  tris={total_i//3:,}  indices/vert={total_i/max(1,total_v):.2f}\")\n'","workingDirectory":"","timeout":30000,"toolCallId":"0_tool_47f3dd8b-148e-4243-b2c7-e21905615","simpleCommands":["python3"],"hasInputRedirect":false,"hasOutputRedirect":false,"parsingResult":{"parsingFailed":false,"executableCommands":[{"name":"python3","args":[{"type":"word","value":"-c"},{"type":"raw_string","value":"'\nimport json\nfor name, path in [(\"sponza\", \"assets/sponza/Sponza.gltf\"), (\"bistro\", \"assets/bistro/bistro.gltf\")]:\n    with open(path) as f:\n        g = json.load(f)\n    total_v = sum(g[\"accessors\"][p[\"attributes\"][\"POSITION\"]][\"count\"] for m in g[\"meshes\"] for p in m[\"primitives\"])\n    total_i = sum(g[\"accessors\"][p[\"indices\"]][\"count\"] for m in g[\"meshes\"] for p in m[\"primitives\"] if \"indices\" in p)\n    print(f\"{name:8s}: total_verts={total_v:,}  total_indices={total_i:,}  tris={total_i//3:,}  indices/vert={total_i/max(1,total_v):.2f}\")\n'"}],"fullText":"python3 -c '\nimport json\nfor name, path in [(\"sponza\", \"assets/sponza/Sponza.gltf\"), (\"bistro\", \"assets/bistro/bistro.gltf\")]:\n    with open(path) as f:\n        g = json.load(f)\n    total_v = sum(g[\"accessors\"][p[\"attributes\"][\"POSITION\"]][\"count\"] for m in g[\"meshes\"] for p in m[\"primitives\"])\n    total_i = sum(g[\"accessors\"][p[\"indices\"]][\"count\"] for m in g[\"meshes\"] for p in m[\"primitives\"] if \"indices\" in p)\n    print(f\"{name:8s}: total_verts={total_v:,}  total_indices={total_i:,}  tris={total_i//3:,}  indices/vert={total_i/max(1,total_v):.2f}\")\n'"}],"hasRedirects":false,"hasCommandSubstitution":false,"redirects":[]},"requestedSandboxPolicy":{"type":"TYPE_WORKSPACE_READWRITE","networkAccess":false,"additionalReadwritePaths":["/home/minthos/koding/tc"],"additionalReadonlyPaths":[],"enableSharedBuildCache":true,"readBoundary":"READ_BOUNDARY_MODE_UNSPECIFIED","additionalReadPaths":[]},"fileOutputThresholdBytes":"40000","isBackground":false,"skipApproval":false,"timeoutBehavior":"TIMEOUT_BEHAVIOR_BACKGROUND","hardTimeout":86400000,"description":"Check vertex sharing ratio in Sponza and Bistro glTF meshes","closeStdin":true,"conversationId":"e2738945-dd85-43e0-97fc-f18f5481f74d","adminCommandDenylist":[],"requestId":"78a3890d-f8dd-498b-9e6b-74929dee41f8"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1840,"limit":65}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":245,"limit":95}
```

### Tool Ripgrep Raw Search

```
{"pattern":"mat4_persp_vk\\(","path":"/home/minthos/koding/tc/src/scene_bench.cpp","outputMode":"content","contextAfter":12,"caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_353bf54e-0db5-4d56-8e14-6701e43a1","offset":0}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","streamContent":"// ---------------------------------------------------------------------------\n// 2b. Shared 4x MSAA Surface-Merge Classifier\n// Merges internal mesh edges on the SAME continuous surface (same material,\n// continuous linear depth <= 2%, smooth normal |dot| > 0.90) so MSAA only\n// multisamples TRUE silhouette, material, self-occlusion, and crease edges!\n// ---------------------------------------------------------------------------\ninline const char* GLSL_MSAA4_SURFACE_MERGE = R\"GLSL(\nconst vec2 MSAA4_OFF[4] = vec2[4](\n    vec2(-0.125, -0.375),\n    vec2( 0.375, -0.125),\n    vec2(-0.375,  0.125),\n    vec2( 0.125,  0.375)\n);\n\nfloat linearizeDepth(float d) {\n    return 37.5 / max(1e-4, 250.0 - d * 249.85);\n}\n\nint gatherMsaa4Surfaces(ivec2 px, out uint outIds[4], out vec2 outOff[4], out float outW[4]) {\n    uint v0 = texelFetch(texVisMS, px, 0).r;\n    uint v1 = texelFetch(texVisMS, px, 1).r;\n    uint v2 = texelFetch(texVisMS, px, 2).r;\n    uint v3 = texelFetch(texVisMS, px, 3).r;\n\n    if (v0 == v1 && v0 == v2 && v0 == v3) {\n        outIds[0] = v0; outOff[0] = vec2(0.0); outW[0] = 1.0;\n        return 1;\n    }\n\n    uint v[4] = uint[4](v0, v1, v2, v3);\n    float d[4] = float[4](\n        linearizeDepth(texelFetch(texDepthMS, px, 0).r),\n        linearizeDepth(texelFetch(texDepthMS, px, 1).r),\n        linearizeDepth(texelFetch(texDepthMS, px, 2).r),\n        linearizeDepth(texelFetch(texDepthMS, px, 3).r)\n    );\n\n    uint tIds[4];\n    uint tMat[4];\n    vec2 tOff[4];\n    float tCnt[4];\n    float tZ[4];\n    vec3 tNrm[4];\n    int nT = 0;\n    for (int i = 0; i < 4; ++i) {\n        uint id = v[i];\n        bool seen = false;\n        for (int j = 0; j < i; ++j) if (v[j] == id) { seen = true; break; }\n        if (seen) continue;\n        vec2 oSum = vec2(0.0);\n        float zSum = 0.0;\n        float cnt = 0.0;\n        for (int j = i; j < 4; ++j) {\n            if (v[j] == id) { oSum += MSAA4_OFF[j]; zSum += d[j]; cnt += 1.0; }\n        }\n        tIds[nT] = id;\n        tOff[nT] = oSum / cnt;\n        tCnt[nT] = cnt;\n        tZ[nT]   = zSum / cnt;\n        if (id > 0u) {\n            uint tid = id - 1u;\n            tMat[nT] = triMat[tid];\n            vec3 p0 = verts[indices[tid * 3u + 0u]].pos.xyz;\n            vec3 p1 = verts[indices[tid * 3u + 1u]].pos.xyz;\n            vec3 p2 = verts[indices[tid * 3u + 2u]].pos.xyz;\n            vec3 fn = cross(p1 - p0, p2 - p0);\n            float fl = length(fn);\n            tNrm[nT] = (fl > 1e-8) ? (fn / fl) : verts[indices[tid * 3u + 0u]].nrm.xyz;\n        } else {\n            tMat[nT] = 0xFFFFFFFFu;\n            tNrm[nT] = vec3(0.0);\n        }\n        nT++;\n    }\n\n    int nG = 0;\n    float gBestCnt[4];\n    uint gMat[4];\n    float gZ[4];\n    vec3 gNrm[4];\n    for (int i = 0; i < nT; ++i) {\n        int merged = -1;\n        if (tIds[i] > 0u) {\n            for (int g = 0; g < nG; ++g) {\n                if (outIds[g] == 0u || gMat[g] != tMat[i]) continue;\n                float zTol = 0.02 * min(gZ[g], tZ[i]);\n                if (abs(gZ[g] - tZ[i]) <= zTol && abs(dot(gNrm[g], tNrm[i])) > 0.90) {\n                    merged = g;\n                    break;\n                }\n            }\n        }\n        if (merged >= 0) {\n            outW[merged] += tCnt[i] * 0.25;\n            if (tCnt[i] > gBestCnt[merged]) {\n                gBestCnt[merged] = tCnt[i];\n                outIds[merged] = tIds[i];\n                outOff[merged] = tOff[i];\n            }\n        } else {\n            outIds[nG] = tIds[i];\n            outOff[nG] = tOff[i];\n            outW[nG]   = tCnt[i] * 0.25;\n            gBestCnt[nG] = tCnt[i];\n            gMat[nG] = tMat[i];\n            gZ[nG]   = tZ[i];\n            gNrm[nG] = tNrm[i];\n            nG++;\n        }\n    }\n    return nG;\n}\n)GLSL\";\n\n// Diagnostic pass: measures exact pixel & shading-eval reduction from same-surface merging\ninline std::string build_shader_msaa4_edge_stats() {\n    return std::string(\"#version 460\\nlayout(local_size_x = 16, local_size_y = 16) in;\\n\")\n        + GLSL_VIS_COMMON + R\"GLSL(\nlayout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\nlayout(set = 0, binding = 1) uniform sampler2DMS texDepthMS;\nlayout(std430, set = 0, binding = 2) readonly buffer VertBuf { SceneVertex verts[]; };\nlayout(std430, set = 0, binding = 3) readonly buffer IdxBuf  { uint indices[]; };\nlayout(std430, set = 0, binding = 4) readonly buffer TriMatBuf { uint triMat[]; };\nlayout(std430, set = 0, binding = 5) buffer StatsBuf {\n    uint totalPixels;\n    uint pureInteriorPx;\n    uint mergedToOnePx;\n    uint trueEdgePx;\n    uint evalsPerTri;\n    uint evalsPerSurf;\n};\nlayout(push_constant) uniform PC { uint w, h; } pc;\n)GLSL\" + GLSL_MSAA4_SURFACE_MERGE + R\"GLSL(\nvoid main() {\n    ivec2 px = ivec2(gl_GlobalInvocationID.xy);\n    if (px.x >= int(pc.w) || px.y >= int(pc.h)) return;\n    atomicAdd(totalPixels, 1u);\n\n    uint v0 = texelFetch(texVisMS, px, 0).r;\n    uint v1 = texelFetch(texVisMS, px, 1).r;\n    uint v2 = texelFetch(texVisMS, px, 2).r;\n    uint v3 = texelFetch(texVisMS, px, 3).r;\n    if (v0 == v1 && v0 == v2 && v0 == v3) {\n        atomicAdd(pureInteriorPx, 1u);\n        atomicAdd(evalsPerTri, 1u);\n        atomicAdd(evalsPerSurf, 1u);\n        return;\n    }\n\n    uint v[4] = uint[4](v0, v1, v2, v3);\n    uint nTri = 0u;\n    for (int i = 0; i < 4; ++i) {\n        bool seen = false;\n        for (int j = 0; j < i; ++j) if (v[j] == v[i]) { seen = true; break; }\n        if (!seen) nTri++;\n    }\n    uint ids[4]; vec2 offs[4]; float ws[4];\n    int nSurf = gatherMsaa4Surfaces(px, ids, offs, ws);\n    if (nSurf == 1) atomicAdd(mergedToOnePx, 1u);\n    else            atomicAdd(trueEdgePx, 1u);\n    atomicAdd(evalsPerTri, nTri);\n    atomicAdd(evalsPerSurf, uint(nSurf));\n}\n)GLSL\";\n}\n\n// ---------------------------------------------------------------------------\n// 3. Compute Pass 0: Visibility-Buffer Tile Discovery & LRU Timestamp Touch\n// ---------------------------------------------------------------------------\ninline std::string build_shader_lru_discover(int msaa = 1) {\n    std::string visDecl = (msaa == 4)\n        ? \"layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\\nlayout(set = 0, binding = 11) uniform sampler2DMS texDepthMS;\\n\"\n        : \"layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;\\n\";\n    std::string mainBody = (msaa == 4) ? (std::string(GLSL_MSAA4_SURFACE_MERGE) + R\"GLSL(\nvoid processVisSample(uint vis, vec2 screenPos) {\n    if (vis == 0u) return;\n    uint triId = vis - 1u;\n    uint matId = triMat[triId];\n    uint mw = metas[matId].width;\n    uint mh = metas[matId].height;\n    if (mw <= 64u && mh <= 64u) return;\n\n    SceneVertex v0 = verts[indices[triId * 3u + 0u]];\n    SceneVertex v1 = verts[indices[triId * 3u + 1u]];\n    SceneVertex v2 = verts[indices[triId * 3u + 2u]];\n    VisSample vs = reconstructVis(triId, screenPos, fu, v0, v1, v2);\n\n    vec2 texSz = vec2(mw, mh);\n    float lx = length(vs.dUVdx * texSz);\n    float ly = length(vs.dUVdy * texSz);\n    float majorL = max(lx, ly);\n    float minorL = max(min(lx, ly), majorL * 0.125);\n    float lod = max(0.0, log2(max(minorL, 1.0)));\n    if (lod >= 3.0) return;\n\n    int mip0 = int(floor(lod));\n    float frac = lod - float(mip0);\n    vec2 uvW = fract(vs.uv);\n\n    if (frac <= 0.90 && mip0 < 3) touchAndRequestChain(matId, uvW, mip0);\n    if (frac >= 0.10 && (mip0 + 1) < 3) touchAndRequestChain(matId, uvW, mip0 + 1);\n}\n\nvoid main() {\n    ivec2 px = ivec2(gl_GlobalInvocationID.xy);\n    if (px.x >= fu.screenW || px.y >= fu.screenH) return;\n\n    uint uIds[4];\n    vec2 uOff[4];\n    float uW[4];\n    int nU = gatherMsaa4Surfaces(px, uIds, uOff, uW);\n    for (int k = 0; k < nU; ++k) {\n        processVisSample(uIds[k], vec2(px) + 0.5 + uOff[k]);\n    }\n}\n)GLSL\") : std::string(R\"GLSL("}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":495,"limit":30}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","streamContent":"    if (frac >= 0.10 && (mip0 + 1) < 3) {\n        touchAndRequestChain(matId, uvW, mip0 + 1);\n    }\n}\n)GLSL\");"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","streamContent":"inline std::string build_shader_shade_jtc8_lru(int msaa = 1) {\n    std::string visDecl = (msaa == 4)\n        ? \"layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\\nlayout(set = 0, binding = 13) uniform sampler2DMS texDepthMS;\\n\"\n        : \"layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;\\n\";\n    std::string mainBody = (msaa == 4) ? (std::string(GLSL_MSAA4_SURFACE_MERGE) + R\"GLSL(\nvoid main() {\n    ivec2 px = ivec2(gl_GlobalInvocationID.xy);\n    if (px.x >= fu.screenW || px.y >= fu.screenH) return;\n\n    uint uIds[4];\n    vec2 uOff[4];\n    float uW[4];\n    int nU = gatherMsaa4Surfaces(px, uIds, uOff, uW);\n\n    vec3 hdrSum = vec3(0.0);\n    for (int k = 0; k < nU; ++k) {\n        uint id = uIds[k];\n        vec3 lin = (id == 0u) ? evalSkyLinear(px, fu) : evalJtcTriLinear(id - 1u, vec2(px) + 0.5 + uOff[k]);\n        hdrSum += lin * uW[k];\n    }\n    imageStore(imgOut, px, vec4(tonemapACES(hdrSum), 1.0));\n}\n)GLSL\") : std::string(R\"GLSL(\nvoid main() {\n    ivec2 px = ivec2(gl_GlobalInvocationID.xy);\n    if (px.x >= fu.screenW || px.y >= fu.screenH) return;\n\n    uint vis = imageLoad(imgVis, px).r;\n    if (vis == 0u) {\n        imageStore(imgOut, px, vec4(evalSky(px, fu), 1.0));\n        return;\n    }\n    vec3 lin = evalJtcTriLinear(vis - 1u, vec2(px) + 0.5);\n    imageStore(imgOut, px, vec4(tonemapACES(lin), 1.0));\n}\n)GLSL\");"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","streamContent":"inline std::string build_shader_shade_hw_pbr(int msaa = 1) {\n    std::string visDecl = (msaa == 4)\n        ? \"layout(set = 0, binding = 0) uniform usampler2DMS texVisMS;\\nlayout(set = 0, binding = 10) uniform sampler2DMS texDepthMS;\\n\"\n        : \"layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D imgVis;\\n\";\n    std::string mainBody = (msaa == 4) ? (std::string(GLSL_MSAA4_SURFACE_MERGE) + R\"GLSL(\nvoid main() {\n    ivec2 px = ivec2(gl_GlobalInvocationID.xy);\n    if (px.x >= fu.screenW || px.y >= fu.screenH) return;\n\n    uint uIds[4];\n    vec2 uOff[4];\n    float uW[4];\n    int nU = gatherMsaa4Surfaces(px, uIds, uOff, uW);\n\n    vec3 hdrSum = vec3(0.0);\n    for (int k = 0; k < nU; ++k) {\n        uint id = uIds[k];\n        vec3 lin = (id == 0u) ? evalSkyLinear(px, fu) : evalHwTriLinear(id - 1u, vec2(px) + 0.5 + uOff[k]);\n        hdrSum += lin * uW[k];\n    }\n    imageStore(imgOut, px, vec4(tonemapACES(hdrSum), 1.0));\n}\n)GLSL\") : std::string(R\"GLSL(\nvoid main() {\n    ivec2 px = ivec2(gl_GlobalInvocationID.xy);\n    if (px.x >= fu.screenW || px.y >= fu.screenH) return;\n\n    uint vis = imageLoad(imgVis, px).r;\n    if (vis == 0u) {\n        imageStore(imgOut, px, vec4(evalSky(px, fu), 1.0));\n        return;\n    }\n    vec3 lin = evalHwTriLinear(vis - 1u, vec2(px) + 0.5);\n    imageStore(imgOut, px, vec4(tonemapACES(lin), 1.0));\n}\n)GLSL\");"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1830,"limit":55}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2120,"limit":60}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2205,"limit":80}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2440,"limit":55}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"    auto imgDepthMS = vk.create_img(SW, SH, VK_FORMAT_D32_SFLOAT,\n                                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,\n                                    1, VK_IMAGE_ASPECT_DEPTH_BIT, VK_SAMPLE_COUNT_4_BIT);"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"        ads[1].format = VK_FORMAT_D32_SFLOAT; ads[1].samples = VK_SAMPLE_COUNT_4_BIT;\n        ads[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ads[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;\n        ads[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ads[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"    int snapIdx[3] = {0, num_frames / 2, num_frames - 1};\n    std::array<std::vector<uint8_t>, 3> jtcFrames, halfFrames, gtFrames;\n    SceneSummaryRow rowJtc{}, rowHalf{};\n\n    // Quick 1-frame 4x MSAA edge-classification diagnostic on f30 (measures exact overshading avoided!)\n    {\n        VkDescriptorSetLayout dslSt; VkPipelineLayout plSt; VkPipeline pipeSt;\n        make_comp(build_shader_msaa4_edge_stats(), \"msaa4_edge_stats.comp\", {\n            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n        }, 8, dslSt, plSt, pipeSt);\n        auto bufSt = vk.create_buf(24, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,\n                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);\n        uint32_t z6[6] = {};\n        vk.upload_buf(bufSt, z6, sizeof(z6));\n        VkDescriptorSet dsSt;\n        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};\n        ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslSt;\n        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsSt));\n        VkDescriptorImageInfo iV{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n        VkDescriptorImageInfo iD{sampLinear, imgDepthMS.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};\n        VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE}, bI{bufInds.buf, 0, VK_WHOLE_SIZE};\n        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE}, bS{bufSt.buf, 0, 24};\n        VkWriteDescriptorSet w[6] = {\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSt, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iV, nullptr, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSt, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iD, nullptr, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSt, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSt, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSt, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsSt, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bS, nullptr},\n        };\n        vkUpdateDescriptorSets(vk.device, 6, w, 0, nullptr);\n        auto fu30 = make_frame_u(snapIdx[1]);\n        vk.upload_buf(bufFrameU, &fu30, sizeof(fu30));\n        VkCommandBuffer cmd = vk.begin_cmd();\n        record_vis_ms(cmd, fu30);\n        VkContext::compute_barrier(cmd);\n        struct { uint32_t w, h; } pc{uint32_t(SW), uint32_t(SH)};\n        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSt);\n        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plSt, 0, 1, &dsSt, 0, nullptr);\n        vkCmdPushConstants(cmd, plSt, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);\n        vkCmdDispatch(cmd, (SW + 15) / 16, (SH + 15) / 16, 1);\n        vk.end_submit_wait(cmd);\n        uint32_t st[6] = {};\n        vk.download_buf(bufSt, st, sizeof(st));\n        double tot = std::max(1.0, double(st[0]));\n        std::printf(\"  [4x MSAA Edge Classification f30]\\n\");\n        std::printf(\"    Pure 1-tri interior:          %6.2f%% (%u px)\\n\", 100.0 * st[1] / tot, st[1]);\n        std::printf(\"    Same-surface internal edges:  %6.2f%% (%u px) -> merged from 2-4x to 1x!\\n\", 100.0 * st[2] / tot, st[2]);\n        std::printf(\"    True silhouette/mat/creases:  %6.2f%% (%u px) -> kept multisampled!\\n\", 100.0 * st[3] / tot, st[3]);\n        std::printf(\"    Avg shade evals/pixel:        %.3fx (per-tri) -> %.3fx (surface-merged, %.1f%% fewer extra evals)\\n\",\n                    double(st[4]) / tot, double(st[5]) / tot,\n                    100.0 * (1.0 - double(st[5] - st[0]) / std::max(1.0, double(st[4] - st[0]))));\n        vkFreeDescriptorSets(vk.device, vk.descPool, 1, &dsSt);\n        vkDestroyPipeline(vk.device, pipeSt, nullptr); vkDestroyPipelineLayout(vk.device, plSt, nullptr); vkDestroyDescriptorSetLayout(vk.device, dslSt, nullptr);\n        vk.destroy_buf(bufSt);\n    }"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"        make_comp(build_shader_lru_discover(4), \"lru_disc_msaa4.comp\", {\n            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n        }, 0, dslDisc, plDisc, pipeDisc);"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"        make_comp(build_shader_shade_jtc8_lru(4), \"shade_jtc8_msaa4.comp\", {\n            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n        }, 0, dslShade, plShade, pipeShade);"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"        VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n        VkDescriptorImageInfo iDepthMS{sampLinear, imgDepthMS.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"        {\n            VkWriteDescriptorSet w[12] = {\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bLU, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bQ, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMC, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMQ, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsDisc, 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iDepthMS, nullptr, nullptr},\n            };\n            vkUpdateDescriptorSets(vk.device, 12, w, 0, nullptr);\n        }"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"        {\n            VkWriteDescriptorSet w[14] = {\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bMeta, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bPT, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru0An, nullptr, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iLru1An, nullptr, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 11, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB0A.data(), nullptr, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 12, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iB1A.data(), nullptr, nullptr},\n                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsShade, 13, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iDepthMS, nullptr, nullptr},\n            };\n            vkUpdateDescriptorSets(vk.device, 14, w, 0, nullptr);\n        }"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"        make_comp(build_shader_shade_hw_pbr(4), \"shade_hw_msaa4.comp\", {\n            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, numMats, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n            {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},\n        }, 0, dslHw, plHw, pipeHw);\n\n        VkDescriptorSet dsHw;\n        {\n            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};\n            ai.descriptorPool = vk.descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dslHw;\n            VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &dsHw));\n        }\n        std::vector<VkDescriptorImageInfo> iA(numMats), iN(numMats), iO(numMats);\n        for (uint32_t i = 0; i < numMats; ++i) {\n            iA[i] = {sampAniso16, imAlb[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n            iN[i] = {sampAniso16, imNrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n            iO[i] = {sampAniso16, imOrm[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n        }\n        VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n        VkDescriptorImageInfo iDepthMS{sampLinear, imgDepthMS.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};\n        VkDescriptorImageInfo iSh{sampShadow, imgShadow.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};\n        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};\n        VkDescriptorBufferInfo bV{bufVerts.buf, 0, VK_WHOLE_SIZE}, bI{bufInds.buf, 0, VK_WHOLE_SIZE};\n        VkDescriptorBufferInfo bM{bufTriMat.buf, 0, VK_WHOLE_SIZE}, bU{bufFrameU.buf, 0, sizeof(FrameUniformsGPU)};\n        VkWriteDescriptorSet w[11] = {\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iVisMS, nullptr, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bV, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bI, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bM, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 4, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bU, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iSh, nullptr, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iOut, nullptr, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 7, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iA.data(), nullptr, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 8, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iN.data(), nullptr, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 9, 0, numMats, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, iO.data(), nullptr, nullptr},\n            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsHw, 10, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &iDepthMS, nullptr, nullptr},\n        };\n        vkUpdateDescriptorSets(vk.device, 11, w, 0, nullptr);"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","streamContent":"        VkDescriptorImageInfo iVisMS{sampLinear, imgVisMS.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n        VkDescriptorImageInfo iDepthMS{sampLinear, imgDepthMS.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};\n        VkDescriptorImageInfo iOut{VK_NULL_HANDLE, imgOut.view, VK_IMAGE_LAYOUT_GENERAL};"}
```

### Tool Run Terminal Command V2

```
{"command":"make scene_bench","workingDirectory":"","timeout":30000,"toolCallId":"0_tool_16a99892-8ffc-42e6-b9f7-39f5c4724","simpleCommands":["make"],"hasInputRedirect":false,"hasOutputRedirect":false,"parsingResult":{"parsingFailed":false,"executableCommands":[{"name":"make","args":[{"type":"word","value":"scene_bench"}],"fullText":"make scene_bench"}],"hasRedirects":false,"hasCommandSubstitution":false,"redirects":[]},"requestedSandboxPolicy":{"type":"TYPE_WORKSPACE_READWRITE","networkAccess":false,"additionalReadwritePaths":["/home/minthos/koding/tc"],"additionalReadonlyPaths":[],"enableSharedBuildCache":true,"readBoundary":"READ_BOUNDARY_MODE_UNSPECIFIED","additionalReadPaths":[]},"fileOutputThresholdBytes":"40000","isBackground":false,"skipApproval":false,"timeoutBehavior":"TIMEOUT_BEHAVIOR_BACKGROUND","hardTimeout":86400000,"description":"Build scene_bench with surface-merged 4x MSAA shading and edge classifier stats","closeStdin":true,"conversationId":"e2738945-dd85-43e0-97fc-f18f5481f74d","adminCommandDenylist":[],"requestId":"78a3890d-f8dd-498b-9e6b-74929dee41f8"}
```

### Tool Run Terminal Command V2

```
{"command":"./scene_bench --compare-4k-msaa","workingDirectory":"","timeout":180000,"toolCallId":"0_tool_b93dcefc-8e31-4c00-975f-d1c97d0d8","simpleCommands":["./scene_bench"],"hasInputRedirect":false,"hasOutputRedirect":false,"parsingResult":{"parsingFailed":false,"executableCommands":[{"name":"./scene_bench","args":[{"type":"word","value":"--compare-4k-msaa"}],"fullText":"./scene_bench --compare-4k-msaa"}],"hasRedirects":false,"hasCommandSubstitution":false,"redirects":[]},"requestedSandboxPolicy":{"type":"TYPE_INSECURE_NONE","additionalReadwritePaths":[],"additionalReadonlyPaths":[],"enableSharedBuildCache":true,"readBoundary":"READ_BOUNDARY_MODE_UNSPECIFIED","additionalReadPaths":[]},"fileOutputThresholdBytes":"40000","isBackground":false,"skipApproval":true,"timeoutBehavior":"TIMEOUT_BEHAVIOR_BACKGROUND","hardTimeout":86400000,"description":"Measure 4x MSAA same-surface edge stats, speedup, and quality on GTX 1650","closeStdin":true,"conversationId":"e2738945-dd85-43e0-97fc-f18f5481f74d","adminCommandDenylist":[],"requestId":"78a3890d-f8dd-498b-9e6b-74929dee41f8"}
```

### Tool Edit File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","streamContent":"            vec3 p0 = verts[indices[tid * 3u + 0u]].posU.xyz;\n            vec3 p1 = verts[indices[tid * 3u + 1u]].posU.xyz;\n            vec3 p2 = verts[indices[tid * 3u + 2u]].posU.xyz;\n            vec3 fn = cross(p1 - p0, p2 - p0);\n            float fl = length(fn);\n            tNrm[nT] = (fl > 1e-8) ? (fn / fl) : verts[indices[tid * 3u + 0u]].nrmV.xyz;"}
```

### Tool Run Terminal Command V2

```
{"command":"make scene_bench && ./scene_bench --compare-4k-msaa","workingDirectory":"","timeout":180000,"toolCallId":"0_tool_292abba5-e6bd-4811-8699-a02d0b742","simpleCommands":["make","./scene_bench"],"hasInputRedirect":false,"hasOutputRedirect":false,"parsingResult":{"parsingFailed":false,"executableCommands":[{"name":"make","args":[{"type":"word","value":"scene_bench"}],"fullText":"make scene_bench"},{"name":"./scene_bench","args":[{"type":"word","value":"--compare-4k-msaa"}],"fullText":"./scene_bench --compare-4k-msaa"}],"hasRedirects":false,"hasCommandSubstitution":false,"redirects":[]},"requestedSandboxPolicy":{"type":"TYPE_INSECURE_NONE","additionalReadwritePaths":[],"additionalReadonlyPaths":[],"enableSharedBuildCache":true,"readBoundary":"READ_BOUNDARY_MODE_UNSPECIFIED","additionalReadPaths":[]},"fileOutputThresholdBytes":"40000","isBackground":false,"skipApproval":true,"timeoutBehavior":"TIMEOUT_BEHAVIOR_BACKGROUND","hardTimeout":86400000,"description":"Rebuild and run 4x MSAA surface-merged benchmark on GTX 1650","closeStdin":true,"conversationId":"e2738945-dd85-43e0-97fc-f18f5481f74d","adminCommandDenylist":[],"requestId":"78a3890d-f8dd-498b-9e6b-74929dee41f8"}
```

### Tool Run Terminal Command V2

```
{"command":"python3 -c '\nfrom PIL import Image\nimport numpy as np\ngt = np.array(Image.open(\"results/render_bistro_4k_msaa4_gt.ppm\"), dtype=np.float32)\nhf = np.array(Image.open(\"results/render_bistro_half_msaa4_uncomp.ppm\"), dtype=np.float32)\ndiff = np.abs(gt - hf).mean(axis=2)\nys, xs = np.where(diff > 15.0)\nprint(f\"Pixels with >15/255 error: {len(xs)} ({100*len(xs)/diff.size:.3f}%)\")\nif len(xs):\n    print(f\"  x range: {xs.min()}..{xs.max()}, y range: {ys.min()}..{ys.max()}, max err={diff.max():.1f}\")\nImage.open(\"results/diff_bistro_half_msaa4_uncomp.ppm\").save(\"results/diff_bistro_half_msaa4_merged.png\")\n'","workingDirectory":"","timeout":30000,"toolCallId":"0_tool_99328683-f8ad-4c1e-98ae-75700b4f7","simpleCommands":["python3"],"hasInputRedirect":false,"hasOutputRedirect":false,"parsingResult":{"parsingFailed":false,"executableCommands":[{"name":"python3","args":[{"type":"word","value":"-c"},{"type":"raw_string","value":"'\nfrom PIL import Image\nimport numpy as np\ngt = np.array(Image.open(\"results/render_bistro_4k_msaa4_gt.ppm\"), dtype=np.float32)\nhf = np.array(Image.open(\"results/render_bistro_half_msaa4_uncomp.ppm\"), dtype=np.float32)\ndiff = np.abs(gt - hf).mean(axis=2)\nys, xs = np.where(diff > 15.0)\nprint(f\"Pixels with >15/255 error: {len(xs)} ({100*len(xs)/diff.size:.3f}%)\")\nif len(xs):\n    print(f\"  x range: {xs.min()}..{xs.max()}, y range: {ys.min()}..{ys.max()}, max err={diff.max():.1f}\")\nImage.open(\"results/diff_bistro_half_msaa4_uncomp.ppm\").save(\"results/diff_bistro_half_msaa4_merged.png\")\n'"}],"fullText":"python3 -c '\nfrom PIL import Image\nimport numpy as np\ngt = np.array(Image.open(\"results/render_bistro_4k_msaa4_gt.ppm\"), dtype=np.float32)\nhf = np.array(Image.open(\"results/render_bistro_half_msaa4_uncomp.ppm\"), dtype=np.float32)\ndiff = np.abs(gt - hf).mean(axis=2)\nys, xs = np.where(diff > 15.0)\nprint(f\"Pixels with >15/255 error: {len(xs)} ({100*len(xs)/diff.size:.3f}%)\")\nif len(xs):\n    print(f\"  x range: {xs.min()}..{xs.max()}, y range: {ys.min()}..{ys.max()}, max err={diff.max():.1f}\")\nImage.open(\"results/diff_bistro_half_msaa4_uncomp.ppm\").save(\"results/diff_bistro_half_msaa4_merged.png\")\n'"}],"hasRedirects":false,"hasCommandSubstitution":false,"redirects":[]},"requestedSandboxPolicy":{"type":"TYPE_WORKSPACE_READWRITE","networkAccess":false,"additionalReadwritePaths":["/home/minthos/koding/tc"],"additionalReadonlyPaths":[],"enableSharedBuildCache":true,"readBoundary":"READ_BOUNDARY_MODE_UNSPECIFIED","additionalReadPaths":[]},"fileOutputThresholdBytes":"40000","isBackground":false,"skipApproval":false,"timeoutBehavior":"TIMEOUT_BEHAVIOR_BACKGROUND","hardTimeout":86400000,"description":"Inspect where surface merging caused >15/255 diff on Bistro f30","closeStdin":true,"conversationId":"e2738945-dd85-43e0-97fc-f18f5481f74d","adminCommandDenylist":[],"requestId":"78a3890d-f8dd-498b-9e6b-74929dee41f8"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_half_msaa4_merged.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":245,"limit":130}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":960,"limit":45}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1210,"limit":45}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1050,"limit":35}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2045,"limit":75}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2345,"limit":95}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2515,"limit":85}
```

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2190,"limit":75}
```

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2500,"limit":45}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2555,"limit":155}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2905,"limit":35}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2945,"limit":25}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Glob File Search

```
{"globPattern":"results/*bistro*f30*"}
```

### Tool Glob File Search

```
{"globPattern":"results/*.png"}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/diff_bistro_exact_merge.png"}
```

### Tool Ripgrep Raw Search

```
{"pattern":"build_shader_msaa4_classify","path":"/home/minthos/koding/tc/src/scene_shaders.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_2e0739d9-1457-4941-811c-a7f0cc380","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":315,"limit":150}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":790,"limit":110}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1290,"limit":130}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1230,"limit":65}
```

### Tool Ripgrep Raw Search

```
{"pattern":"record_classify|bufEdgeMeta|vkCmdDispatchIndirect","path":"/home/minthos/koding/tc/src/scene_bench.cpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_dc69c2a9-65d2-409d-873c-c5eaf856c","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2098,"limit":30}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2685,"limit":50}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":275,"limit":60}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2060,"limit":35}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":250,"limit":110}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":455,"limit":90}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1120,"limit":85}
```

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":245,"limit":20}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1095,"limit":30}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1825,"limit":30}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2060,"limit":85}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2245,"limit":110}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2620,"limit":80}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2210,"limit":40}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2350,"limit":75}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2450,"limit":70}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1775,"limit":55}
```

### Tool Ripgrep Raw Search

```
{"pattern":"struct SceneVertex","path":"/home/minthos/koding/tc/src/scene_loader.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_3d94a380-55be-4505-9690-6c65570d3","offset":0}
```

### Tool Ripgrep Raw Search

```
{"pattern":"struct SceneVertex","path":"/home/minthos/koding/tc/src","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_37f195c6-a84b-4409-97a8-d9da8b47b","offset":0}
```

### Tool Ripgrep Raw Search

```
{"pattern":"struct.*Vertex","path":"/home/minthos/koding/tc/src","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_294fc727-5522-4921-89ae-acb4a611a","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gltf_scene.hpp","offset":30,"limit":20}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1715,"limit":30}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":1705,"limit":18}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":155,"limit":90}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2705,"limit":55}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2810,"limit":65}
```

### Tool Run Terminal Command V2

### Tool Ripgrep Raw Search

```
{"pattern":"evalSky","path":"/home/minthos/koding/tc/src/scene_shaders.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_34f46163-6bdc-46b1-8f3e-c0fd0819b","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2880,"limit":75}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2230,"limit":30}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_bench.cpp","offset":2955,"limit":65}
```

### Tool Run Terminal Command V2

### Tool Ripgrep Raw Search

```
{"pattern":"bistro.*gltf","path":"/home/minthos/koding/tc/src/scene_bench.cpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_fcfe854e-2f8a-45b7-9764-c300ab936","offset":0}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1340,"limit":65}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/msaa4_perf_and_encode.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/scripts/plot_4k_msaa_compare.py","offset":160,"limit":80}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/scripts/plot_4k_msaa_compare.py","offset":240,"limit":95}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/msaa4_perf_and_encode.png"}
```

## Assistant

**Yes — it did.** Great catch!

Previously, the 4× MSAA shaders deduplicated samples strictly by exact `triId` (`v0 == v1 && v0 == v2 && v0 == v3`), just like hardware forward MSAA shades once per triangle rather than once per surface. As a result, any pixel straddling an **internal mesh diagonal** between two adjacent triangles on the same surface was evaluated `2×–4×` even though anisotropic filtering (`textureGrad`) already filters the texture footprint.

I profiled this on the GTX 1650 across both Sponza and Bistro, uncovered **three subtle engineering traps**, and fixed it with **precomputed coplanar surface IDs + 2-pass compacted indirect deferred MSAA**.

---

### 1. What We Found Empirically (and 3 Non-Obvious Pitfalls)

When measuring `f30` at 1920×1080:
- **Sponza (`262K` tris):** `86.64%` single-triangle interior, `13.36%` multi-triangle (`1.151×` evals/pixel).
- **Bistro (`4.21M` tris):** `73.21%` single-triangle interior, `26.79%` multi-triangle (`1.375×` evals/pixel).

However, fixing this naively hit three real hardware/geometry pitfalls:

1. **Warp-divergence trap in a monolithic shader:**
   Even if only `10%–20%` of pixels are true edges, in a 32-thread warp \(1 - (1 - 0.15)^{32} \approx 99.4\%\) of warps still contain at least one edge pixel — so a single monolithic shader still runs `2–4×` iterations across nearly every warp while non-edge lanes sit idle (and inline surface-classification bloated register pressure from `8.38 ms` to `9.87 ms`).
2. **Naive screen-space merging (`matId` + depth + normal) breaks trim sheets & thin geometry:**
   Testing `matId` + `2%` depth tolerance + `|dot(N)| > 0.90` falsely merged parallel window mullions/balcony bars and adjacent coplanar triangles across **trim-sheet UV seams**, dropping Bistro `f30` Half-Res from `60.23 dB` to `40.62 dB`.
3. **High-curvature sub-pixel bevels look geometrically flat, but have huge Phong normal gradients:**
   Even restricting merges to shared `(pos, uv, normal)` edges with coplanar face normals (`dot(fnA, fnB) > 0.999`, `< 2.5°`), Bistro `f30` still dropped to `44.52 dB`. Inspecting the exact worst pixels (e.g. Bistro `tri 450516` on a 6 mm shutter bevel) showed that a single geometrically flat triangle had interpolated vertex normals swinging **70° across 6 mm** (`ny: -0.29 -> +0.78`)! Merging across that internal edge caused severe specular/shading aliasing — the classic distinction between **geometric-edge MSAA** and **shading-rate / specular antialiasing**.

---

### 2. Implemented Fix (`src/scene_bench.cpp` & `src/scene_shaders.hpp`)

1. **Load-time `build_coplanar_surface_ids()` (`src/scene_bench.cpp`):**
   - Works identically on indexed (`Sponza.gltf`) and nearly unindexed (`bistro.gltf`) meshes by hashing quantized `(pos, uv, normal)` vertices to canonical smooth-vertex IDs.
   - Unions triangles into a shared `triSurf[triId]` **only when**:
     - They share a continuous `(pos, uv, normal)` edge (preserves UV seams, trim sheets, hard creases, and self-occluding mullions/wires),
     - Same `matId` and coplanar face normals (`dot > 0.998` against the component seed normal — prevents wrap-around on cylinders), and
     - Each triangle's own interpolated vertex normals are flat (`dot(n_i, n_j) > 0.995`), so high-curvature sub-pixel bevels/wires keep full MSAA specular antialiasing.
   - Uploads a compact `uint32_t triSurf[]` buffer (`1 MB` Sponza / `16.8 MB` Bistro), turning GPU classification into an **`O(1)` 4-`uint` lookup** (`~0.14 ms` total for 1080p) instead of fetching 12 vertices per edge pixel (`~2.6 ms`).

2. **2-Pass Compacted Deferred 4× MSAA (`build_shader_msaa4_classify` + split `1x` / `edges` passes in `src/scene_shaders.hpp`):**
   - **Classify & Compact (`16×16` WG, workgroup-batched atomics):** Writes single-surface pixels (both 1-triangle interior and same-surface merged internal edges) into `imgVis1x` (`R32_UINT`), and packs true silhouette/material/crease/bevel edges into a dense `edgePixels[]` list + indirect dispatch args (`EdgeMeta`).
   - **Pass 1 (`mode == 1`, coherent 1×):** Full-screen `16×16` pass over `imgVis1x` (skips `0xFFFFFFFFu` edge sentinel) — zero MSAA loop, zero warp divergence, minimal register pressure.
   - **Pass 2 (`mode == 2`, `vkCmdDispatchIndirect`, `local_size_x = 64`):** 100%-dense warps shading only compacted true edge pixels, grouping samples by `triSurf[]` via `gatherMsaa4Surfaces`.

---

### 3. Before vs. After Results on GTX 1650 (1920×1080)

#### Exact Pixel Classification (`f30`)
| Scene | Pure 1-Tri Interior | Merged Flat Same-Surface Internal Edges | Compacted True Edges (4× MSAA) | Avg Shade Evals / Pixel |
|---|---:|---:|---:|---:|
| **Sponza** | `86.64%` | **`3.03%`** (`62,755 px` -> 1×) | `10.33%` (`3,347` WGs) | `1.151× -> 1.117×` (`-22.8%` extra evals) |
| **Bistro** | `73.21%` | **`6.29%`** (`130,420 px` -> 1×) | `20.50%` (`6,644` WGs) | `1.375× -> 1.284×` (`-24.1%` extra evals) |

*(Note: Without the flat-vertex-normal guard, merging smooth curved surfaces eliminates `42.9%` / `42.6%` of extra evals and drops JTC-8ch even further to `5.25 ms` Sponza / `7.41 ms` Bistro, at the cost of specular aliasing on curved bevels/wires.)*

#### Steady-State Frame Time & Quality vs. Exact Unmerged Full-4K 4× MSAA Ground Truth
| Benchmark (GTX 1650, 1080p) | Monolithic Per-Tri 4× MSAA | **2-Pass Compacted + Exact Surface Merge** | Delta |
|---|---|---|---|
| **Sponza — JTC-8ch Full-1K + LRU** (`136 MB`) | `6.39 ms` (`156 FPS`, Shade `3.34 ms`) | **`5.55 ms` (`180 FPS`, Shade `2.28 ms`)** | **`-0.84 ms` (`Shade -31.7%`, `+15% FPS`)** |
| **Bistro — JTC-8ch Full-4K + LRU** (`697 MB`) | `8.38 ms` (`119 FPS`, Shade `3.81 ms`) | **`7.83 ms` (`128 FPS`, Shade `3.04 ms`)** | **`-0.55 ms` (`Shade -20.2%`, `+7.6% FPS`)** |
| **Sponza — JTC-8ch PSNR** (`f0 / f30 / f59`) | `43.28 / 42.09 / 42.54 dB` (`MAE 1.21`) | **`43.21 / 42.02 / 42.51 dB` (`MAE 1.21`)** | **`-0.05 dB`** (indistinguishable) |
| **Bistro — JTC-8ch PSNR** (`f0 / f30 / f59`) | `46.16 / 45.54 / 48.71 dB` (`MAE 0.60`) | **`46.16 / 45.03 / 48.32 dB` (`MAE 0.61`)** | **`+0.01/255` MAE** |
| **Bistro — Half-Res Uncomp** (`2,800 MB`) | `5.25 ms`, `52.52 / 60.23 / 58.45 dB` (`MAE 0.11`) | **`5.63 ms`**, **`52.52 / 54.13 / 56.26 dB` (`MAE 0.13`)** | Lightweight HW shade (`1.97 ms`) pays `+0.38 ms` classify/split overhead; heavy JTC-8ch shader wins big from warp compaction |

![Updated 4x MSAA Performance and Quality Dashboard](/home/minthos/koding/tc/results/msaa4_perf_and_encode.png)

## User

Now benchmark this compression and compare it https://github.com/richgel999/nntc/

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/tmp/nntc/README.md","offset":1,"limit":250}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/README.md","offset":251,"limit":250}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/tmp/nntc/docs/RESULTS.md","offset":1,"limit":200}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/examples/pavingstones141_1k_source_material.json","offset":1,"limit":100}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/examples/m1_m4_source_material.json","offset":1,"limit":100}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/Makefile","offset":1,"limit":100}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/tmp/nntc/docs/RESULTS.md","offset":1,"limit":150}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/tmp/nntc/viewer_vk/README.md","offset":1,"limit":120}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/tmp/nntc/viewer_vk/bin/view.frag","offset":1,"limit":160}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc8_codec.hpp","offset":1,"limit":120}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/tools/dds_decode.py","offset":1,"limit":100}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":1,"limit":110}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc8_codec.hpp","offset":180,"limit":130}
```

### Tool Ripgrep Raw Search

```
{"pattern":"DEFAULT_CH_WEIGHTS|compress_bcn|encode_bcn","path":"/home/minthos/koding/tc/src","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_495f5b0a-9586-4006-9421-6db8d794b","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_cpu.hpp","offset":1,"limit":60}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/pbr_gen.hpp","offset":1,"limit":65}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":1095,"limit":140}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/shared/nntc_json.h","offset":1,"limit":130}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/shared/dds.h","offset":1,"limit":130}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/gpu_jtc8_enc.hpp","offset":960,"limit":105}
```

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":1,"limit":60}
```

### Tool Ripgrep Raw Search

```
{"pattern":"struct VkContext|create_img|upload_img|create_buf|create_sampler|begin_cmd|end_submit_wait","path":"/home/minthos/koding/tc/src/vk_bench.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_61d15b1e-2d73-46e6-8464-5e70417ec","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/vk_bench.hpp","offset":250,"limit":75}
```

### Tool Ripgrep Raw Search

```
{"pattern":"inline .*decode_|BitReader","path":"/home/minthos/koding/tc/src/jtc_cpu.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"1_tool_92148dba-62a7-406e-9f1e-dbe7b8729","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_cpu.hpp","offset":650,"limit":80}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc8_codec.hpp","offset":145,"limit":35}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt"}
```

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/agent-tools/6fbee7ee-672b-456b-81a0-c38ea2e9d0ec.txt","offset":1,"limit":50}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Ripgrep Raw Search

```
{"pattern":"PBRTexture.*\\(","path":"src/jtc_cpu.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_f1212c53-401c-416b-83df-ccb525382","offset":0}
```

### Tool Ripgrep Raw Search

```
{"pattern":"struct BCnEncoded|PBRTexture","path":"src/bcn_ref.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"1_tool_f1212c53-401c-416b-83df-ccb525382","offset":0}
```

### Tool Ripgrep Raw Search

```
{"pattern":"gpu_compute|total_gpu|double .*ms|void .*destroy|cleanup","path":"src/gpu_jtc8_enc.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"2_tool_f1212c53-401c-416b-83df-ccb525382","offset":0}
```

### Tool Ripgrep Raw Search

```
{"pattern":"download_image|alloc_ds|cleanup|destroy","path":"src/vk_bench.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"3_tool_f1212c53-401c-416b-83df-ccb525382","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/vk_bench.hpp","offset":155,"limit":45}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/vk_bench.hpp","offset":120,"limit":40}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/vk_bench.hpp","offset":210,"limit":30}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":60,"limit":60}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/Makefile"}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":65,"limit":50}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/tools/dds_decode.py","offset":1,"limit":160}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705594.txt","offset":30,"limit":100}
```

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":75,"limit":60}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/examples/pavingstones141_1k_c0_4_nntc.json","offset":1,"limit":90}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/tmp/nntc/examples/pavingstones141_1k_c0_4_nntc.json","offset":88,"limit":95}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/examples/pavingstones141_1k_c0_4_nntc.json","offset":230,"limit":65}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/examples/pavingstones141_1k_c0_4_nntc.json","offset":615,"limit":30}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":75,"limit":60}
```

### Tool Read File V2

```
{"path":"/tmp/nntc/viewer_vk/bin/view.frag","offset":60,"limit":65}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":85,"limit":60}
```

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705595.txt"}
```

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":90,"limit":60}
```

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":108,"limit":50}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt","offset":118,"limit":40}
```

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/jtc_vs_nntc_dashboard.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/jtc_vs_nntc_visual.png"}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/jtc_vs_nntc_dashboard.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/jtc_vs_nntc_visual.png"}
```

## Assistant

I cloned and built [`richgel999/nntc`](https://github.com/richgel999/nntc/) (Release CPU backend on Ryzen 7 5800HS + Vulkan GPU shaders on NVIDIA GeForce GTX 1650) and ran a full head-to-head benchmark against **JTC-8ch** and **Hardware BCn** across:

1. **NNTC's own official test materials** (`PavingStones141` `1024×1024`, 8 channels; `m1_m4` `512×512`, 7 active channels) **plus a real game-scene PBR material** (`Sponza mat_17` `1024×1024`, 7 active channels).
2. **Both NNTC's official 5-texture layout AND an optimized 3-texture packed PBR layout** (`[Rough, AO, Disp]` packed into RGB, reducing NNTC's outputs from 15 → 9 so NNTC gets its strongest possible showing).
3. **Real GTX 1650 Vulkan 1920×1080 8× anisotropic perspective PBR shading**, testing **both** NNTC's shipped `view.frag` shader AND a hand-specialized zero-spill register-only `vec4` dot-product NNTC shader (so compiler local-memory spilling doesn't penalize NNTC).

![JTC-8ch vs NNTC vs HW BCn Dashboard](/home/minthos/koding/tc/results/jtc_vs_nntc_dashboard.png)

![Visual Comparison on PavingStones141](/home/minthos/koding/tc/results/jtc_vs_nntc_visual.png)

---

### 1. Rate–Distortion Comparison (Total Mip-Chain `bpp` vs. Exact 8-bit Unweighted PSNR)

All bitrates below include the **full mip chain + metadata** (`lat0 + lat1 + json` for NNTC; `payload + dir + base_mips + MatMeta` for JTC-8ch). Every NNTC asset was independently decoded from its `.dds` + `.json` using NNTC's own `/tmp/nntc/tools/dds_decode.py` and verified to match `nntc_encode`'s reported PSNRs to `0.01 dB`.

#### A. `PavingStones141` (`1024×1024`, 8 unique channels — NNTC's showcase material)

| Codec & Config | Total bpp (w/ mips) | Albedo RGB (dB) | Normal XY (dB) | Normal Ang Err | Rough (dB) | AO (dB) | Disp (dB) | **Avg 8-ch Mip 0** | **Mip 1 / 2 / 3** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **JTC-8ch `q=0.140`** | **6.33** | **29.63** | **29.60** | **4.82°** | 30.46 | 27.63 | 30.32 | **29.48 dB** | 29.8 / 31.2 / 54.9 |
| NNTC `c0=1, c1=2` | 6.72 | 26.10 | 22.22 | 11.12° | 31.21 | 31.29 | 34.42 | 25.76 dB | 26.4 / 27.2 / 27.5 |
| NNTC `c0=1, c1=4` | 8.06 | 26.10 | 25.71 | 7.41° | 32.11 | 31.75 | 37.14 | 27.51 dB | 27.8 / 28.0 / 27.6 |
| **JTC-8ch `q=0.090`** | **8.74** | **31.71** | **31.90** | **3.76°** | 31.79 | 29.28 | 31.63 | **31.36 dB** | 31.7 / 33.0 / 54.9 |
| NNTC `c0=2, c1=4` (5-tex default) | 13.40 | 28.40 | 26.57 | 6.62° | 32.83 | 33.25 | 36.65 | 29.05 dB | 29.2 / 29.8 / 29.9 |
| NNTC `c0=2, c1=4` (3-tex packed) | 13.39 | 33.19 | 27.25 | 6.14° | 31.19 | 29.67 | 33.50 | 30.28 dB | 30.3 / 30.3 / 29.9 |
| **JTC-8ch `q=0.045`** | **14.19** | **35.52** | **36.38** | **2.39°** | **34.50** | 32.90 | 34.47 | **35.00 dB** | **35.5 / 36.7 / 54.9** |
| NNTC `c0=3, c1=4` | 18.74 | 34.69 | 26.93 | 6.34° | 35.29 | 38.07 | 41.70 | 31.56 dB | 31.5 / 31.4 / 30.9 |
| **JTC-8ch `q=0.022`** | **21.96** | **39.94** | **41.73** | **1.52°** | **38.42** | 37.66 | 38.71 | **39.54 dB** | **40.2 / 41.4 / 54.9** |
| NNTC `c0=4, c1=4` (max) | 24.13 | 35.85 | 29.97 | 4.09° | 35.92 | **39.00** | **42.27** | 33.93 dB | 33.2 / 33.2 / 32.7 |
| HW `BC1+BC5+BC1` | 21.33 | 33.11 | 42.92 | 1.25° | 35.64 | 34.05 | 35.87 | 35.06 dB | — |
| HW `BC7+BC5+BC7`* | 32.00 | 41.91 | 42.92 | 1.25° | 46.38 | 42.88 | 49.76 | 43.23 dB | — |

#### B. `Sponza mat_17` (`1024×1024`, 7 active channels, packed 3-texture PBR) & `m1_m4` (`512×512`)

| Material | Codec & Config | Total bpp | Albedo (dB) | Normal XY (dB) | Normal Ang Err | **Avg Active-Ch Mip 0** | **Mip 1 / 2 / 3** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Sponza mat_17`** | NNTC `c0=1, c1=4` | 8.05 | 29.14 | 23.72 | 9.05° | 26.72 dB | 26.6 / 29.5 / 30.0 |
| **`Sponza mat_17`** | **JTC-8ch `q=0.115`** | **8.34** | 27.88 | **29.85** | **4.69°** | **28.73 dB (+2.01)** | **30.7 / 35.3 / 54.8** |
| **`Sponza mat_17`** | NNTC `c0=2, c1=4` | 13.39 | 30.27 | 27.85 | 5.40° | 29.12 dB | 27.2 / 29.6 / 30.1 |
| **`Sponza mat_17`** | **JTC-8ch `q=0.065`** | **12.29** | **30.68** | **34.07** | **2.92°** | **31.84 dB (+2.72)** | **33.7 / 37.6 / 54.8** |
| **`Sponza mat_17`** | NNTC `c0=3, c1=4` | 18.73 | 32.69 | 30.48 | 4.04° | 31.21 dB | 27.6 / 29.8 / 30.2 |
| **`Sponza mat_17`** | **JTC-8ch `q=0.032`** | **19.40** | **35.49** | **39.25** | **1.67°** | **36.53 dB (+5.32)** | **38.0 / 41.0 / 54.8** |
| **`m1_m4` (512²)** | NNTC `c0=2, c1=4` | 13.56 | 34.45 | 23.46 | 9.36° | 28.09 dB | 27.9 / 29.0 / 28.9 |
| **`m1_m4` (512²)** | **JTC-8ch `q=0.045`** | **14.79** | **34.72** | **35.89** | **3.63°** | **35.00 dB (+6.91)** | **36.0 / 37.4 / 54.3** |
| **`m1_m4` (512²)** | NNTC `c0=4, c1=4` | 24.29 | 36.28 | 37.65 | 2.13° | 36.76 dB | 32.2 / 32.6 / 32.2 |
| **`m1_m4` (512²)** | **JTC-8ch `q=0.022`** | **22.23** | **39.48** | **41.29** | **2.73°** | **39.70 dB (+2.94)** | **40.7 / 42.1 / 54.3** |

**Key RD takeaways:**
- **JTC-8ch delivers `+3.0 to +6.9 dB` higher overall PSNR at matched bitrate** — and achieves `35.0 dB` (`2.39°` normal error) on `PavingStones141` at `14.2 bpp`, beating NNTC's maximum `24.1 bpp` mode (`33.9 dB`, `4.09°`) at **41% less bitrate**.
- **Normal maps are NNTC's biggest weakness at `c0 ≤ 3`:** Because NNTC compresses all high-frequency detail across Albedo + Normal + Scalar maps through just `1–3` BC4/BC5 full-res channels (`z0`), high-frequency normal detail gets starved (`6.1°–11.1°` mean angular error at `c0=1..2`, clearly visible as smoothed-out stone micro-relief in Row 2 of the visual sheet). Conversely, NNTC's bilinear coarse field (`z1`, 1/4 res) is very good at smooth low-frequency maps like `AO` and `Displacement` (where NNTC `c0=4` hits `39.0 / 42.3 dB`).
- **Mip chain quality diverges sharply (`+6 to +25 dB` for JTC-8ch at Mip 1–3):** JTC-8ch's closed-loop Laplacian pyramid encodes exact residuals down to a near-lossless 8-bit base at Mip 3 (`~54.8 dB`), whereas NNTC's single shared affine decoder `W` must compromise across all mip levels simultaneously (`29–33 dB` at Mip 1–3).

---

### 2. Real GTX 1650 Runtime Shader & 8× Anisotropic Filtering (`1920×1080` Perspective PBR Floor)

Measured with Vulkan GPU timestamps (median of 80 runs after 20 warmup frames) on `PavingStones141` (`1024×1024`) with analytical UV derivatives and 8× hardware anisotropic filtering:

| Mode | GPU Shader Time (1080p) | Throughput | **Anisotropic PBR PSNR vs. Uncomp GT** | Notes |
|---|---:|---:|---:|---|
| HW Uncompressed (`3× RGBA8`) | `0.952 ms` | `2.18 Gpx/s` | GT (ref) | 3 hardware `textureGrad` calls |
| **NNTC `c0=2, c1=4` (fast `vec4`, `bias+2`, 5-tex)** | **`0.566 ms`** | **`3.66 Gpx/s`** | `30.34 dB` | Specialized zero-spill register FMA! |
| **NNTC `c0=2, c1=4` (fast `vec4`, `bias+2`, 3-tex)** | **`0.571 ms`** | **`3.63 Gpx/s`** | `33.64 dB` | **Fastest shader overall** (`1.25 B/texel` read) |
| **JTC-8ch `q=0.090` (`8.7 bpp`, LRU Hit)** | `0.704 ms` | `2.94 Gpx/s` | **`37.98 dB`** | `+4.34 dB` vs NNTC 3-tex at `1.5×` less bpp |
| **JTC-8ch `q=0.045` (`14.2 bpp`, LRU Hit)** | `0.705 ms` | `2.94 Gpx/s` | **`42.27 dB`** | **`+8.63 dB` vs NNTC 3-tex, `+6.93 dB` vs NNTC 24 bpp!** |
| **NNTC `c0=4, c1=4` (fast `vec4`, `bias+2`)** | `0.824 ms` | `2.52 Gpx/s` | `35.34 dB` | 3 `textureGrad` (`BC5+BC5+RGBA8`) + `24×8` FMA |
| NNTC `c0=1..4` (shipped `view.frag` loop) | `2.80 – 13.84 ms` | `0.15 – 0.74 Gpx/s` | `27.36 – 32.41 dB` | Dynamic array `phi[c]` spills to local memory |

**Two crucial engineering discoveries here:**
1. **NNTC's specialized `vec4` shader is *blazingly* fast (`0.566 ms` at `c0=2, c1=4`)** — actually **24% faster than JTC-8ch's steady-state LRU-hit shader (`0.705 ms`)** and **1.68× faster than uncompressed `3× RGBA8` (`0.952 ms`)**, because `BC5 + 1/4-res RGBA8` touches only `1.25 bytes/texel` in L1/L2 cache vs. JTC-8ch's `2× RGBA8` (`8 bytes/texel`) in the LRU atlas. *(Note: NNTC's shipped generic `view.frag` is `8×–16×` slower due to dynamic `phi[c]` indexing spilling registers; any production engine should specialize per `(C0, C1)`.)*
2. **JTC-8ch wins anisotropic filtering quality by `+6.9 to +8.6 dB` (`42.27 dB` vs. `33.64–35.34 dB`)** for a fundamental mathematical reason: JTC-8ch's inverse KLT is **strictly linear/affine**, so hardware 8× anisotropic filtering in latent space **commutes identically** with decoding (`Decode(Aniso(Lat)) == Aniso(Decode(Lat))`). NNTC's bilinear product terms (`z0_i * z1_j`) do **not** commute with filtering (`E[z0]·E[z1] ≠ E[z0·z1]`), and `z0`/`z1` sit on `4:1` mismatched texel grids. Also, NVIDIA sampler `mipLodBias = +2.0` gained `+2.0 to +2.9 dB` over NNTC's portable `gradScale 4×` under oblique anisotropy.

---

### 3. Encoder Throughput & Full-Scene 4K Bistro Scale

| Dimension | JTC-8ch (Vulkan GPU) | NNTC (`richgel999/nntc`) |
|---|---|---|
| **1K Material Encode Time** | **`13.6 – 45.4 ms`** pure GTX 1650 GPU compute (`23–77 Mpx/s`); `~143–179 ms` wall incl. PNG I/O | **`79 – 160 s`** on 16-thread Ryzen 7 5800HS CPU (`~6,000×` slower); `~5–8 s` est. on RTX 5090 CUDA |
| **4K Material Encode Time** | **`~70 ms`** pure GTX 1650 GPU compute (`236 Mpx/s` sustained across 196-mat 4K Bistro = **`3.47 s` GPU / `11.6 s` wall**) | `~60 s` per 4K material on RTX 5090 CUDA (from NNTC `README.md`), i.e. **`~20–60+ min`** for 196-mat 4K Bistro |
| **4K Bistro Total VRAM (`196` mats, `819.8 Mpx`)** | **`697 MB`** (`592 MB` bitstreams @ `5.77 bpp` + `105 MB` fixed LRU pool) | `782 MB` (`c0=1, c1=4` @ `8.0 bpp`) / **`1.30 GB`** (`c0=2, c1=4` @ `13.3 bpp`) / **`2.35 GB`** (`c0=4, c1=4` @ `24.0 bpp`) |
| **Small Scene VRAM (e.g., 10× 1K mats)** | `~120 MB` (dominated by fixed LRU pool) | **`~17 MB`** (`c0=2, c1=4`) — **zero cache overhead** |

---

### 4. Objective Engineering Verdict: When Each Codec Wins

| Criterion | Winner | Why |
|---|---|---|
| **Compression Efficiency (PSNR / bpp & Normal Fidelity)** | **JTC-8ch** | `+3 to +7 dB` across the entire curve; `2.39°` vs `6.14°–6.62°` normal error at `~14 bpp`; continuous variable bitrate (`5–28 bpp`) |
| **Anisotropic & Mip-Chain Quality** | **JTC-8ch** | Strictly linear inverse PCA commutes exactly with 8× HW aniso (`42.3 dB` vs `33.6–35.3 dB`) + closed-loop Laplacian mips |
| **Encoder Speed** | **JTC-8ch** | `236 Mpx/s` on a 2019 GTX 1650 (real-time / asset-import speeds) vs iterative alternating-least-squares + BC4/5 block refit |
| **Large-Scene VRAM (100+ 4K PBR mats)** | **JTC-8ch** | Fixed `105 MB` LRU pool amortizes to `<0.1 bpp`; `697 MB` total for 4K Bistro vs `1.30–2.35 GB` for NNTC |
| **Zero-Cache Simplicity & Engine Integration** | **NNTC** | Drop-in `.dds` (BC4/BC5 + RGBA8) textures, direct random access (`textureGrad`), **zero LRU atlas, zero tile-decode pass, zero feedback buffer, zero camera-panning decode latency** |
| **Peak Fragment/Compute Shader Throughput** | **NNTC** *(specialized)* | `0.566 ms` (`3.66 Gpx/s`) at `c0=2, c1=4` via `1.25 B/texel` BC5+quarter-res reads — faster than both JTC-8ch (`0.705 ms`) and uncompressed (`0.952 ms`) |
| **Small-Scene / Per-Asset Memory Overhead** | **NNTC** | Zero fixed LRU pool; better total VRAM whenever total compressed bitstreams are smaller than JTC-8ch's cache pool |

**Benchmark artifacts saved in workspace:**
- Harness: `src/nntc_compare.cpp` (compiled as `./nntc_compare`)
- Evaluator & figure generator: `scripts/score_and_plot_nntc.py`
- Raw data CSVs: `results/nntc_vs_jtc_jtc_rd.csv`, `results/nntc_vs_jtc_nntc_rd.csv`, `results/nntc_vs_jtc_runtime.csv`
- Figures: `results/jtc_vs_nntc_dashboard.png`, `results/jtc_vs_nntc_visual.png`

## User

<timestamp>Saturday, Nov 28, 2026, 1:14 AM (UTC+1)</timestamp>
<system_notification>
The following task has finished. If you were already aware, ignore this notification and do not restate prior responses.

<task>
kind: shell
status: error
task_id: 705592
title: Compile nntc_compare binary
tool_call_id: 0_tool_7cf7eb24-b2e2-4a87-a5a2-800c39849
detail: exit_code=1
output_path: /home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705592.txt
</task>
</system_notification>

## User

<timestamp>Saturday, Nov 28, 2026, 1:14 AM (UTC+1)</timestamp>
<system_notification>
The following task has finished. If you were already aware, ignore this notification and do not restate prior responses.

<task>
kind: shell
status: success
task_id: 705593
title: Compile nntc_compare with libshaderc
tool_call_id: 0_tool_c437a14f-44f6-4d41-b6a3-80b9f97b2
output_path: /home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705593.txt
</task>
</system_notification>

## User

<timestamp>Saturday, Nov 28, 2026, 1:14 AM (UTC+1)</timestamp>
<system_notification>
The following task has finished. If you were already aware, ignore this notification and do not restate prior responses.

<task>
kind: shell
status: success
task_id: 705594
title: Run JTC-8ch vs NNTC GPU benchmark on GTX 1650
tool_call_id: 1_tool_eb183983-a82f-419d-8351-94096aebc
output_path: /home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705594.txt
</task>
</system_notification>

## User

<timestamp>Saturday, Nov 28, 2026, 1:14 AM (UTC+1)</timestamp>
<system_notification>
The following task has finished. If you were already aware, ignore this notification and do not restate prior responses.

<task>
kind: shell
status: success
task_id: 705595
title: Recompile nntc_compare with fixed NNTC JSON loader
tool_call_id: 0_tool_84e2eed4-78bc-4682-af1d-cd342e03f
output_path: /home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705595.txt
</task>
</system_notification>

## User

<timestamp>Saturday, Nov 28, 2026, 1:14 AM (UTC+1)</timestamp>
<system_notification>
The following task has finished. If you were already aware, ignore this notification and do not restate prior responses.

<task>
kind: shell
status: success
task_id: 705591
title: Run NNTC CPU encoding sweep across m1_m4, PavingStones141, and Sponza mat_17
tool_call_id: 0_tool_4fc2f874-686e-49f5-96f6-9c50c91f8
output_path: /home/minthos/.cursor/projects/home-minthos-koding-tc/terminals/705591.txt
</task>
</system_notification>
<user_query>Briefly inform the user about the task result and perform any follow-up actions (if needed).</user_query>

## Assistant

All background compilation and NNTC sweep jobs have finished, and all of their results are already included in the benchmark report, CSVs, and charts above. No further actions are needed—let me know if you want to explore any follow-up experiments (such as adding a live NNTC mode to `scene_bench` or testing NNTC's quantized `c0` bit-depth options).

## User

Got any ideas for further optimizations? Speed is important, it would be cool to get NNTC's speed with better quality/compression ratio.

### Tool Ripgrep Raw Search

```
{"pattern":"JTC8MatMeta|decode_jtc|sampleJtc|invLo|latMin|LRU|tile|RGBA8|R16|BC5","path":"src/scene_shaders.hpp","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_bcd7daf8-bc2e-4576-9765-187e0aa43","offset":0}
```

### Tool Read File V2

```
{"path":"src/jtc8_codec.hpp","offset":1,"limit":90}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/scene_shaders.hpp","offset":1110,"limit":110}
```

## Assistant

Yes — our GTX 1650 numbers actually pinpoint *exactly* why specialized NNTC hit **`0.566 ms`** while JTC-8ch LRU-hit hit **`0.705 ms`**, and they point directly to both **immediate speedups for JTC-8ch** and a **zero-cache hybrid architecture** that can match NNTC's `~0.55 ms` speed while keeping JTC's superior quality, linear anisotropic filtering, and fast GPU encoding.

Here is the diagnosis and a prioritized roadmap of optimizations.

---

### Why NNTC (`0.566 ms`) Beat JTC-8ch LRU-Hit (`0.705 ms`) in the Shader

Looking directly at `src/scene_shaders.hpp` (`evalJtcTriLinear`, lines `1117–1208`), JTC-8ch pays three avoidable runtime taxes that NNTC doesn't:

1. **Texture-cache bandwidth (`6.4×` higher per texel):**
   - NNTC `c0=2, c1=4` reads `BC5` (`1.0 B/texel`) + `¼-res RGBA8` (`0.25 B/texel`) = **`1.25 B/texel`**.
   - JTC-8ch stores its LRU atlas as **`2× RGBA8_UNORM` (`8.0 B/texel`)** — and **`16 B/texel`** on trilinear pixels (80% of the screen in `evalJtcTriLinear`, where `frac ∈ [0.10, 0.90]` issues **4** `textureGrad` calls + **2** `pageTable[]` lookups).
2. **Redundant SSBO metadata loads & ALU:**
   - Every shaded pixel loads **24 `vec4`s (384 B)** from `metas[matId]` (`mean`, `invWeight`, `latMin`, `latMax`, `invLo[0..7]`, `invHi[0..7]`), runs `mix()` + `8×8` FP32 dot products + `* invWeight + mean`, and even computes channel 7 (`pbrHi.a`) when unused.
3. **Tile-decode & LRU overhead in full scenes:**
   - Full-scene `scene_bench` also runs tile discovery + LRU allocation + block decode passes on cache misses.

---

### Tier 1 — Immediate Zero-Architecture-Change Speedups for JTC-8ch

1. **Pre-bake `latMin/Max` and `invWeight` into the `8×8` matrix + `FP16` (`f16vec4`) decode**
   - Algebraically fold `mix(latMin, latMax, u)` and `* invWeight + mean` into one affine transform on CPU/upload:
     \[
     \text{pbr}_r = \underbrace{\left(\text{mean}_r + \tfrac{1}{w_r}\sum_c \text{inv}_{r,c}\,\text{latMin}_c\right)}_{\text{bias}_r} + \sum_c \underbrace{\left(\tfrac{1}{w_r}\,\text{inv}_{r,c}\,(\text{latMax}_c - \text{latMin}_c)\right)}_{M_{r,c}} u_c
     \]
   - Drops per-pixel `metas[matId]` loads from **24 `vec4`s → 14 `vec4`s** (for 7 active PBR outputs, **−42% SSBO traffic**), removes `mix()` and `* invWeight`, and in **`f16vec4`** (`VK_KHR_shader_float16_int8`, 2× FP16 rate on Turing/GTX 1650) shrinks the entire per-material matrix to **128 bytes** (fits in 2 cache lines).
2. **Stochastic / Blue-Noise LOD Selection in `evalJtcTriLinear`**
   - Replacing two-mip software trilinear (`sampleLruMip(mip0)` + `sampleLruMip(mip0+1)`) with `int mip = int(floor(lod + blueNoise(px)))` cuts **`textureGrad` calls and `pageTable[]` reads in half** (2 taps instead of 4), and 4× MSAA / TAA resolves the dither cleanly. Expected full-scene shading speedup: **~25–35%**.

---

### Tier 2 — Cut JTC-8ch LRU Bandwidth 2–4× & Boost Compression Ratio

3. **Subsampled Tail Latents (`4:2:0` / `4:1:1` in KLT Space)**
   - PCA/KLT packs ~85–95% of high-frequency energy into `lat0..lat3`; `lat4..lat7` are mostly smooth low-frequency residuals.
   - Store `lat0..lat3` at full resolution (`RGBA8`, `4 B/texel`) and `lat4..lat7` at **½-res or ¼-res** (`1.0` or `0.25 B/texel`) in the LRU atlas:
     - **LRU atlas VRAM drops ~40–47%** (`105 MB → 56–65 MB`).
     - **TMU cache bandwidth drops nearly 2×** (`8.0 → 4.25 B/texel`).
     - **Compression ratio improves ~15–25%** for free (Mip-0 DCT blocks for `lat4..lat7` are never even encoded or decoded!).
4. **On-the-Fly GPU `BC5` / `BC4` Packing Inside the LRU Tile-Decode Shader**
   - In `build_shader_jtc8_decode_tile()`, the 8×8 workgroup *already* holds the decoded 8×8 latent block in shared memory/registers.
   - Encoding four 4×4 blocks to `BC4`/`BC5` (min/max endpoints + 3-bit selectors) takes ~25 ALU ops in registers and writes directly to a block-compressed LRU atlas via `VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT`.
   - **Impact:** LRU atlas drops to **`2–4 B/texel`** (`52 MB` total, or `26 MB` combined with half-res `lat4..lat7`), pushing JTC-8ch's `textureGrad` speed straight into **NNTC's `~0.50–0.55 ms` range** while preserving **exact linear filtering**!
5. **Better Bitrate / Quality Without Slowing Decode (Codec-Side Gains)**
   - **In-tile DC DPCM prediction:** Predict each 8×8 block's DC coefficient from its left/top neighbor within the 32×32 tile (zero cross-tile dependency) → saves **`~0.6–1.2 bpp`**.
   - **Per-channel zero-block bitmask (`uint8_t activeMask`) + Normal-weighted KLT (`1.3×` on `Nx, Ny`):** Skips all-zero tail latent blocks in 1 bit and shifts bits toward high-frequency normals where shading error is most visible.
   - **Warp-parallel 8-lane rANS (or 2-table Golomb-Rice + significance run-length):** Recovers `~0.8–1.5 bpp` over basic fixed-`k` Rice coding while staying branch-light in GPU compute.

---

### Tier 3 — The "Best of Both Worlds" Architecture: **`JTC-Direct` (Multi-Scale Linear KLT in Pure Hardware BC5 `.dds`)**

If the goal is **NNTC's zero-cache `~0.55 ms` speed with *significantly* better quality, exact linear anisotropic filtering, and `<50 ms` GPU encoding**, you can build a **zero-LRU hybrid** that fixes NNTC's two fundamental bottlenecks:

**Why NNTC loses `-4 to -8 dB` on normals & anisotropic PBR:**
1. It squeezes all high-frequency channels into `C0 = 1..2` full-res BC4/BC5 channels, starving normal maps.
2. Its bilinear product features `z0_i * z1_j` are **nonlinear**, so hardware anisotropic filtering does not commute (`E[z0·z1] ≠ E[z0]·E[z1]`), and its alternating-least-squares solver takes `~100 s` CPU / `~10–60 s` RTX 5090.

**How `JTC-Direct` solves both in pure `.dds` (zero LRU cache, zero tile-decode pass):**
- Compute the 8×8 KLT of `[Alb.rgb, Nrm.xy, Rough, AO/Metal, Disp]` → 8 orthogonal **strictly linear** channels `L0..L7`, ordered by eigenvalue.
- Pack them directly into **3 mipmapped hardware `.dds` textures at tiered resolutions** (matched to their KLT spectral energy):

| Tier | KLT Channels | Resolution | Format | Base `bpp` | Total `bpp` (w/ mips) |
|---|---|---|---|---:|---:|
| **Fine** | `L0, L1` (top 2 modes) | Full (`1×`) | `BC5_UNORM` | `8.00` | `10.67` |
| **Mid** | `L2, L3` (high-freq normal/chroma!) | Half (`½×`) | `BC5_UNORM` | `2.00` | `2.67` |
| **Coarse** | `L4..L7` (smooth residuals) | Quarter (`¼×`) | `RGBA8` or `2×BC5` | `2.00` / `1.00` | `2.67` / `1.33` |
| **Total (Balanced)** | **All 8 KLT channels** | **Multi-scale** | **Pure HW `.dds`** | **`11.0–12.0`** | **`14.7–16.0` (or `9.3 bpp` w/ `L0` BC4!)** |

- **2-step closed-form GPU encode (`< 30–50 ms` on GTX 1650!):**
  1. Downsample & BC5-encode `L2..L3` (`½×`) and `L4..L7` (`¼×`), bilinearly upsample their **quantized BC5 reconstructions** back to full-res, subtract their contribution from the full-res material, and project the residual into `L0, L1` (`1×` BC5) — so `L0, L1` automatically compensate for the coarser tiers!
  2. Solve **one closed-form `8×8` ridge regression** (`(L^T L + λI)⁻¹ L^T Y`, `< 2 ms` on GPU!) to refit the linear decode matrix `M` against the actual hardware-decoded BC5 texels across all mip levels!
- **Why this beats NNTC across the board:**
  - **Runtime speed:** 3 hardware `textureGrad` calls (`1.0 + 0.25 + 0.125 = 1.375 B/texel`!) + one `8×8` `f16vec4` affine matmul → **`~0.55–0.65 ms` @ 1080p on GTX 1650** (zero LRU cache, zero tile-decode pass, pure random access!).
  - **Anisotropic quality:** **100% linear** → `Decode(Aniso(L)) == Aniso(Decode(L))` with **zero bilinear cross-term distortion** (should match JTC-8ch's `38–42 dB` aniso PBR instead of NNTC's `30–35 dB`!).
  - **Normal map quality:** `L2, L3` at half-res (`2×` finer per axis than NNTC's quarter-res `z1`) give normal maps dedicated bandwidth instead of fighting albedo inside 2 channels.
  - **Encode speed:** **`< 50 ms` per 1K material on GTX 1650** (vs `~100 s` CPU / `~10 s` RTX 5090 for NNTC) — fast enough for interactive asset import!
  - **And if you want `~6–8 bpp` ultra-low bitrate:** drop Fine to `1× BC4` (`4 bpp` base) + Mid `BC5` (`2 bpp`) + Coarse `BC5`/`RGBA8` (`0.5–1 bpp`) = **`8.7–9.3 bpp` total w/ mips** with **zero LRU cache**!

---

### Recommended Next Experiment

If you'd like to test one of these right now on the GTX 1650 against the exact same `PavingStones141` / `Sponza mat_17` / `m1_m4` benchmark:
1. **Prototype `JTC-Direct` (Multi-Scale Linear KLT in Pure BC4/BC5 `.dds`)** in `nntc_compare` — directly verify whether we hit **NNTC's `~0.55 ms` zero-cache shader speed** with **higher PSNR, crisp normals, linear anisotropic filtering, and `<50 ms` GPU encode**.
2. **Optimize `JTC-8ch` LRU** (pre-baked `f16vec4` matrix + stochastic LOD + half-res `lat4..7` / BC5 LRU atlas) — directly speed up `scene_bench` on Sponza & 4K Bistro while cutting VRAM further.

Which one would you like to build and benchmark first?

## User

Give the best of both worlds approach a try

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Run Terminal Command V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_direct_bench.cpp","offset":380,"limit":130}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_direct_bench.cpp","offset":160,"limit":180}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_direct_bench.cpp","offset":580,"limit":160}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_direct.hpp","offset":340,"limit":140}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_direct.hpp","offset":820,"limit":360}
```

### Tool Ripgrep Raw Search

```
{"pattern":"stbi_write_png|write_ppm|save_png","path":"/home/minthos/koding/tc/src","outputMode":"files_with_matches","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_e4df9467-e436-4d41-ad99-b1a2e291c","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_direct_bench.cpp","offset":695,"limit":60}
```

### Tool Edit File V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/jtc_direct_bench.cpp","offset":530,"limit":50}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/src/bc7_fast.hpp","offset":340,"limit":130}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/jtc_direct_runtime.csv"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/nntc_vs_jtc_runtime.csv"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/nntc_vs_jtc_jtc_rd.csv"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/nntc_vs_jtc_nntc_rd.csv"}
```

### Tool Glob File Search

```
{"targetDirectory":"/home/minthos/koding/tc/results","globPattern":"*.{ppm,png}"}
```

### Tool Glob File Search

```
{"targetDirectory":"/tmp/nntc_bench_out","globPattern":"**/*Color*"}
```

### Tool Run Terminal Command V2

### Tool Ripgrep Raw Search

```
{"pattern":"paving_c2c4|recon_t","path":"/home/minthos/koding/tc/scripts/score_and_plot_nntc.py","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_634b850b-4b86-452b-8870-0c6d39d35","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/scripts/score_and_plot_nntc.py","offset":1,"limit":90}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/scripts/score_and_plot_nntc.py","offset":300,"limit":40}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Ripgrep Raw Search

```
{"pattern":"dds_decode\\.","path":"/home/minthos/koding/tc/scripts/score_and_plot_nntc.py","outputMode":"content","caseInsensitive":false,"multiline":false,"toolCallId":"0_tool_edadd03e-dba1-45c5-abc3-226291cba","offset":0}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/scripts/score_and_plot_nntc.py","offset":105,"limit":42}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/scripts/score_and_plot_nntc.py","offset":90,"limit":25}
```

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/jtc_direct_dashboard.png"}
```

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/jtc_direct_visual.png"}
```

### Tool Edit File V2

### Tool Edit File V2

### Tool Run Terminal Command V2

### Tool Read File V2

```
{"path":"/home/minthos/koding/tc/results/jtc_direct_dashboard.png"}
```

## Assistant

We built and benchmarked **`JTC-Direct-BC7`** — a **zero-cache, 2-tap, full-rank 8-channel linear KLT codec packed into pure hardware `VK_FORMAT_BC7_UNORM_BLOCK`** — combining NNTC's direct random-access speed with JTC's exact linear anisotropic filtering, fast encoding, and cross-channel decorrelation.

---

### How `JTC-Direct-BC7` Works

Instead of NNTC's nonlinear MLP (which breaks hardware anisotropic filtering and takes ~100–120 s on CPU to train) or JTC-8ch's LRU tile cache (which adds an indirection + cache lookup), `JTC-Direct-BC7` keeps the entire runtime decode strictly linear and hardware-native:

1. **Full-Rank 8-Channel Weighted KLT (`src/jtc_direct.hpp`):**
   - Projects all 8 PBR channels (`Albedo RGB`, `Normal XY`, `Roughness`, `AO`, `Displacement`) into 8 decorrelated latent channels `L0..L7`.
   - Packs `L0..L3` into **Plane 0** (`1×` `BC7_UNORM`) and `L4..L7` into **Plane 1** (`1×`, `½×`, or `¼×` `BC7_UNORM`).
   - For full-res `BC7(1x)+BC7(1x)`, channels are **interleaved** (`[0,2,4,6]` in Plane 0 and `[1,3,5,7]` in Plane 1) so the strongest orthogonal modes (`Albedo Luma` and `Normal X/Y`) never compete inside the same 4×4 BC7 block (`+1.3–1.5 dB` gain for zero runtime cost).
2. **Weighted Multi-Mode BC7 Encoder (`src/bc7_fast.hpp`):**
   - Evaluates **Modes 4, 5, 6, and 7** (64 D3D/Vulkan 2-subset partition shapes) weighted by exact PBR output energy \(\|W_{:,k}\|_w^2 \cdot \text{span}_k^2\).
   - Verified **bit-exact (`0 / 255` max error)** against real `VK_FORMAT_BC7_UNORM_BLOCK` hardware decoding on the GTX 1650 (`M4=210, M7=46`).
3. **Closed-Form Global `9×9` Ridge Refit + Zero-Dequant Shader (`src/jtc_direct_bench.cpp`):**
   - Refits the `8×8` decode matrix `(M0, M1)` and `bias` directly against the hardware-decoded BC7 texels, folding `[lo, hi]` ranges and canceling quantization bias.
   - Uses a **single shared standard `8×` aniso sampler (`mipLodBias = 0.0`)** for both textures — so mip `0` uses fast bilinear magnification on Plane 1, while every mip level `≥ 1` automatically pairs `tex0[m]` with full-resolution `tex1[m-1]` for free (`+0.69–1.02 dB` Aniso PBR gain + faster GPU time).
   - Entire shader decode is **2 `textureGrad` calls + 14 `dot4` FMAs** — zero cache, zero dequantization, zero cross-products, 100% exact linear anisotropic filtering.

---

### Benchmark Results on NVIDIA GeForce GTX 1650 (`1920×1080`, `8× Aniso` Perspective PBR)

![JTC-Direct-BC7 Benchmark Dashboard](/home/minthos/koding/tc/results/jtc_direct_dashboard.png)

#### 1. GTX 1650 Speed vs. Quality (`PavingStones141`, `1024×1024`)

- **HW Uncompressed (`3× RGBA8`, `96 bpp`):** `0.952 ms` (`2.18 Gpx/s`) — GT reference
- **`JTC-Direct BC7(1x)+BC7(1x)` (`21.34 bpp`, 2 taps):** **`0.537 ms` (`3.86 Gpx/s`)** | **Aniso PBR `43.12 dB`** | Mip-0 `35.87 dB` (`Nrm 1.99°`) | `1.09 s` CPU
  - **Faster than specialized NNTC (`0.566 ms`)** and nearly **2× faster than uncompressed**, while beating HW `BC1+BC5+BC1` (`35.06 dB` @ `21.33 bpp`, 3 taps) at the **exact same bitrate** with 1 fewer texture tap.
- **`JTC-Direct BC7(1x)+BC7(1/4x)` (`11.34 bpp`, 2 taps):** **`0.556 ms` (`3.73 Gpx/s`)** | **Aniso PBR `39.19 dB`** | Mip-0 `31.76 dB` (`Nrm 3.51°`) | `0.73 s` CPU
  - **Faster than specialized NNTC (`0.566 ms`)**, **`2.06 bpp` smaller**, and **`+8.85 dB` higher Aniso PBR** (`+5.55 dB` over NNTC 3-tex).
- **`JTC-Direct BC7(1x)+BC7(1/2x)` (`13.34 bpp`, 2 taps — exact NNTC default bpp):** **`0.606 ms` (`3.42 Gpx/s`)** | **Aniso PBR `40.74 dB`** | Mip-0 `32.71 dB` (`Alb 35.50`, `Nrm 3.51°`, M1-3 `33.0/32.9/32.2`) | **`0.74 s` CPU (`163×` faster than NNTC)**
  - **`+3.66 dB` Mip-0** and **`+10.40 dB` Aniso PBR** over NNTC 5-tex default (`29.05 dB` Mip-0 / `30.34 dB` Aniso / `120.6 s`), and **`+2.43 dB` Mip-0** / **`+7.10 dB` Aniso PBR** over NNTC 3-tex packed (`30.28 dB` / `33.64 dB` / `95.6 s`).
- **JTC-8ch LRU-Hit (`14.19 bpp`, `q=0.045`):** `0.705 ms` (`2.94 Gpx/s`) | Aniso PBR `42.27 dB` | Mip-0 `35.00 dB` | `0.026 s` pure GPU compute
- **NNTC Specialized `vec4` (`13.40 bpp`, 5-tex / 3-tex):** `0.566 ms` / `0.571 ms` | Aniso PBR `30.34 dB` / `33.64 dB` (NNTC ref shader: `4.51 ms` / `28.29 dB`)
- **NNTC Max Specialized `vec4` (`24.13 bpp`):** `0.824 ms` (`2.52 Gpx/s`) | Aniso PBR `35.34 dB` | Mip-0 `33.93 dB` (`Nrm 4.09°`)

#### 2. Cross-Material Summary (`Mip-0 Avg Active-Ch PSNR` / `Normal Angular Error`)

- **`PavingStones141` (1K, 8ch):**
  - `13.3 bpp`: **JTC-Direct BC7 1x+1/2x `32.71 dB` (`3.51°`)** vs. NNTC 5-tex `29.05 dB` (`6.62°`) / NNTC 3-tex `30.28 dB` (`6.14°`)
  - `21.3 bpp`: **JTC-Direct BC7 1x+1x `35.87 dB` (`1.99°`)** vs. HW `BC1+BC5+BC1` `35.06 dB` (`1.25°`) and NNTC max `24.1 bpp` `33.93 dB` (`4.09°`)
- **`m1_m4` (512, 7ch):**
  - `13.3 bpp`: **JTC-Direct BC7 1x+1/2x `30.74 dB` (`6.03°`, `0.22 s`)** vs. NNTC `28.09 dB` (`9.36°`)
  - `21.3 bpp`: **JTC-Direct BC7 1x+1x `36.01 dB` (`3.30°`, `0.29 s`)** vs. HW `BC1+BC5+BC1` `33.39 dB` (`2.64°`)
- **`Sponza mat_17` (1K, 7ch):**
  - `13.3 bpp`: **JTC-Direct BC7 1x+1/2x `29.21 dB` (`4.57°`, M1-3 `32.6/38.1/41.8`, `0.74 s`)** vs. NNTC `29.12 dB` (`5.40°`, M1-3 `27.2/29.6/30.1`, `100.4 s`)
  - `21.3 bpp`: **JTC-Direct BC7 1x+1x `33.14 dB` (`2.33°`, M1-3 `36.4/41.1/44.8`, `1.07 s`)** vs. HW `BC1+BC5+BC1` `29.47 dB` (`1.57°`)

---

### Visual Quality Comparison (`PavingStones141`)

![JTC-Direct-BC7 Visual Comparison](/home/minthos/koding/tc/results/jtc_direct_visual.png)

Notice how **NNTC Default (`13.4 bpp`)** smears out normal-map stone bevels and exhibits mip/aniso softening at grazing angles, while **`JTC-Direct BC7 1x+1/2x` (`13.3 bpp`)** and **`1x+1x` (`21.3 bpp`)** preserve crisp cobblestone normals, roughness micro-detail, and clean grazing-angle anisotropic filtering — matching or exceeding **JTC-8ch** at `0.54–0.61 ms` with zero tile cache.

---

### Files Added / Updated
- `src/bc7_fast.hpp` — Weighted multi-threaded BC7 Modes 4/5/6/7 encoder + bit-exact hardware-verified decoder.
- `src/jtc_direct.hpp` — `encode_jtc_direct_bc7` / `decode_jtc_direct_bc7_mip` (interleaved full-rank 8-ch KLT + closed-form `9×9` hardware-sample refit).
- `src/jtc_direct_bench.cpp` — GTX 1650 BC7 bit-exactness self-test, 3-material RD sweep, and `1920×1080` `8×` Aniso PBR runtime benchmark.
- `scripts/plot_jtc_direct.py` — Generates `results/jtc_direct_dashboard.png` and `results/jtc_direct_visual.png` from `results/jtc_direct_rd.csv`, `results/jtc_direct_runtime.csv`, and baseline CSVs.
