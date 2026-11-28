#!/usr/bin/env python3
"""Generate GPU Encoder Performance, Bistro Pareto & Pipeline Breakdown Chart:
  - results/gpu_encoder_performance.png
"""
import math
import os
from PIL import Image, ImageDraw, ImageFont

os.makedirs("results", exist_ok=True)


def load_font(size, bold=False):
    cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def text_wh(dr, txt, font):
    b = dr.textbbox((0, 0), txt, font=font)
    return b[2] - b[0], b[3] - b[1]


def draw_rr(dr, xy, r, fill, outline=None, width=1):
    dr.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


BG      = (13, 18, 30)
CARD    = (22, 30, 48)
BORDER  = (46, 60, 88)
GRID    = (42, 54, 78)
TXT     = (241, 245, 249)
MUTED   = (148, 163, 184)

C_DADAP = (16, 232, 168)
C_DQRTR = (45, 200, 255)
C_DHALF = (0, 229, 255)
C_DFULL = (138, 245, 255)
C_BCN   = (130, 170, 255)
C_UNCP  = (182, 138, 255)
C_NNTC  = (255, 169, 77)
C_CPU   = (148, 163, 184)


def build_encoder_chart():
    W, H = 2000, 1120
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)

    f_title = load_font(30, True)
    f_sub   = load_font(17, False)
    f_ct    = load_font(21, True)
    f_lbl   = load_font(14, True)
    f_sm    = load_font(13, False)
    f_val   = load_font(15, True)
    f_badge = load_font(16, True)

    dr.text((44, 24), "Vulkan Compute GPU Encoder Performance & Bistro Pareto Frontier — GTX 1650", font=f_title, fill=TXT)
    dr.text((44, 64), "Amazon Lumberyard Bistro (196 PBR Materials, 160.8 Mpx)  |  End-to-End Encode + GPU Upload Time & 1080p Render Quality", font=f_sub, fill=MUTED)

    pad, top_y, gap = 36, 108, 28
    cw = (W - 2 * pad - gap) // 2
    ch_top = 540
    ch_bot = H - top_y - ch_top - gap - pad

    cA = (pad, top_y, cw, ch_top)
    cB = (pad + cw + gap, top_y, cw, ch_top)
    cC = (pad, top_y + ch_top + gap, W - 2 * pad, ch_bot)

    for (cx, cy, w, h) in (cA, cB, cC):
        draw_rr(dr, [cx, cy, cx + w, cy + h], 14, CARD, BORDER, 2)

    # -----------------------------------------------------------------------
    # Panel A: Bistro Full-Scene Texture Prep + GPU Upload Time (Log Scale)
    # -----------------------------------------------------------------------
    cx, cy, w, h = cA
    dr.text((cx + 24, cy + 18), "A. Bistro (196 Mats) Full-Scene Encode + GPU Upload Time (Log Scale)", font=f_ct, fill=TXT)
    dr.text((cx + 24, cy + 46), "GPU BC7 encoding + upload takes 1.0–1.4 s — 5x faster than transferring raw RGBA8 (5.6 s)", font=f_sm, fill=MUTED)

    px0, py0, px1, py1 = cx + 286, cy + 88, cx + w - 165, cy + h - 42
    lmin, lmax = math.log10(0.5), math.log10(200.0)
    for tick, lbl in [(1, "1s"), (2, "2s"), (5, "5s"), (10, "10s"), (50, "50s"), (100, "100s")]:
        lx = px0 + int((math.log10(tick) - lmin) / (lmax - lmin) * (px1 - px0))
        dr.line([(lx, py0), (lx, py1)], fill=GRID, width=1)
        tw, _ = text_wh(dr, lbl, f_sm)
        dr.text((lx - tw // 2, py1 + 8), lbl, font=f_sm, fill=MUTED)
    dr.line([(px0, py0), (px0, py1)], fill=BORDER, width=2)
    dr.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)

    bars = [
        ("Direct 1x+1/2x (16-thr CPU)",    123.7, "123.7 s (631 ms/mat)",  C_CPU),
        ("HW BC1+BC5+BC1 (CPU+Upload)",      8.1, "8.1 s   (440.7 MB)",    C_BCN),
        ("Uncomp RGBA8 (Upload Only)",       5.6, "5.6 s   (2,155.6 MB)",  C_UNCP),
        ("Direct 1x+1x (Vulkan GPU)",        1.4, "1.4 s   (7.1 ms/mat)",  C_DFULL),
        ("Direct Adaptive (Vulkan GPU)",     1.1, "1.1 s   (5.6 ms/mat)",  C_DADAP),
        ("Direct 1x+1/2x (Vulkan GPU)",      1.1, "1.1 s   (5.4 ms/mat)",  C_DHALF),
        ("Direct 1x+1/4x (Vulkan GPU)",      1.0, "1.0 s   (5.1 ms/mat)",  C_DQRTR),
    ]
    n = len(bars)
    row_h = (py1 - py0) / n
    bh = int(row_h * 0.56)
    for i, (name, val, vtxt, col) in enumerate(bars):
        by = int(py0 + (i + 0.5) * row_h - bh / 2)
        bx = px0 + int((math.log10(val) - lmin) / (lmax - lmin) * (px1 - px0))
        is_gpu = "Vulkan GPU" in name
        tw, th = text_wh(dr, name, f_lbl)
        dr.text((px0 - tw - 12, by + (bh - th) // 2), name, font=f_lbl, fill=TXT if is_gpu else MUTED)
        draw_rr(dr, [px0, by, bx, by + bh], 5, col, TXT if "Adaptive" in name else None, 2 if "Adaptive" in name else 0)
        dr.text((bx + 10, by + (bh - 15) // 2), vtxt, font=f_val if is_gpu else f_sm, fill=col if is_gpu else TXT)

    draw_rr(dr, [cx + w - 310, py1 - 126, cx + w - 22, py1 - 14], 10, (14, 58, 52), C_DADAP, 2)
    dr.text((cx + w - 294, py1 - 116), "5.6 ms / material on GTX 1650", font=f_badge, fill=C_DADAP)
    dr.text((cx + w - 294, py1 - 92),  "112x faster than 16-thread CPU", font=f_sm, fill=TXT)
    dr.text((cx + w - 294, py1 - 70),  "5.1x faster than raw RGBA8 upload", font=f_sm, fill=TXT)
    dr.text((cx + w - 294, py1 - 48),  "Practical for runtime texture baking", font=f_sm, fill=C_DADAP)

    # -----------------------------------------------------------------------
    # Panel B: Bistro 1x VRAM vs Render Quality Pareto Frontier
    # -----------------------------------------------------------------------
    cx, cy, w, h = cB
    dr.text((cx + 24, cy + 18), "B. Bistro 1x — VRAM vs 1080p Render PSNR Pareto (Top-Left Is Better)", font=f_ct, fill=TXT)
    dr.text((cx + 24, cy + 46), "Adaptive (265 MB) beats NNTC (280 MB) by +6.07 dB at less VRAM and 29% faster shading", font=f_sm, fill=MUTED)

    px0, py0, px1, py1 = cx + 82, cy + 88, cx + w - 34, cy + h - 54
    xmin, xmax = 210.0, 470.0
    ymin, ymax = 42.8, 55.2

    def sx(v): return int(px0 + (v - xmin) / (xmax - xmin) * (px1 - px0))
    def sy(v): return int(py1 - (v - ymin) / (ymax - ymin) * (py1 - py0))

    for t in [44, 46, 48, 50, 52, 54]:
        ly = sy(t)
        dr.line([(px0, ly), (px1, ly)], fill=GRID, width=1)
        lbl = f"{t} dB"
        tw, th = text_wh(dr, lbl, f_sm)
        dr.text((px0 - tw - 10, ly - th // 2), lbl, font=f_sm, fill=MUTED)
    for t in [220, 260, 300, 340, 380, 420, 460]:
        lx = sx(t)
        dr.line([(lx, py0), (lx, py1)], fill=GRID, width=1)
        lbl = f"{t} MB"
        tw, _ = text_wh(dr, lbl, f_sm)
        dr.text((lx - tw // 2, py1 + 10), lbl, font=f_sm, fill=MUTED)
    dr.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)
    dr.line([(px0, py0), (px0, py1)], fill=BORDER, width=2)

    # Iso-VRAM line at NNTC 280 MB
    x_iso = sx(280.0)
    for yy in range(py0, py1, 14):
        dr.line([(x_iso, yy), (x_iso, min(py1, yy + 7))], fill=(100, 116, 139), width=2)
    dr.text((x_iso + 8, py0 + 6), "NNTC VRAM: 280 MB\n(13.93 bpp)", font=f_sm, fill=MUTED)

    frontier = [(239.8, 49.11), (265.0, 50.10), (440.7, 53.74)]
    for i in range(len(frontier) - 1):
        dr.line([(sx(frontier[i][0]), sy(frontier[i][1])), (sx(frontier[i+1][0]), sy(frontier[i+1][1]))], fill=C_DADAP, width=3)

    pts = [
        (239.8, 49.11, "Direct 1x+1/4x",      "239.8 MB | 49.11 dB | 1.0s",          C_DQRTR, (-76, 18)),
        (265.0, 50.10, "Direct Adaptive",     "265.0 MB | 50.10 dB | 3.41 ms | 1.1s",C_DADAP, (-126, -54)),
        (279.9, 49.14, "Direct 1x+1/2x",      "279.9 MB | 49.14 dB | 1.1s",          C_DHALF, (16, 8)),
        (440.7, 53.74, "Direct 1x+1x",        "440.7 MB | 53.74 dB | 1.4s",          C_DFULL, (-210, -40)),
        (440.7, 46.39, "HW BC1+BC5+BC1",      "440.7 MB | 46.39 dB | 8.1s",          C_BCN,   (-200, 14)),
        (280.0, 44.03, "NNTC (c0=2,c1=4)",    "280.0 MB | 44.03 dB | 3.85 ms",       C_NNTC,  (16, -16)),
        (225.2, 45.32, "JTC-8ch + LRU",       "225.2 MB | 45.32 dB | 4.93 ms",       (120, 212, 130), (14, -18)),
    ]
    for vram, psnr, name, meta, col, (ox, oy) in pts:
        x, y = sx(vram), sy(psnr)
        r = 10 if "Adaptive" in name else (9 if "Direct" in name else 8)
        dr.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(15, 23, 42), width=2)
        dr.text((x + ox, y + oy), name, font=f_lbl, fill=col)
        dr.text((x + ox, y + oy + 17), meta, font=f_sm, fill=TXT)

    # -----------------------------------------------------------------------
    # Panel C (Bottom Full Width): Exact 1.09 s Bistro Adaptive Pipeline Breakdown
    # -----------------------------------------------------------------------
    cx, cy, w, h = cC
    dr.text((cx + 24, cy + 18), "C. Pipeline Breakdown of the 1.09 s Bistro Adaptive GPU Encode (196 Materials, 160.8 Mpx — 5.6 ms/material)", font=f_ct, fill=TXT)
    dr.text((cx + 24, cy + 46), "Measured via Vulkan GPU timestamp queries & host wall-clock instrumentation on NVIDIA GeForce GTX 1650", font=f_sm, fill=MUTED)

    bx0, by0, bx1, by1 = cx + 36, cy + 92, cx + w - 36, cy + 162
    segs = [
        ("Upload + STATS\n236 ms",       236, (99, 102, 241)),
        ("P35+Proj\n61 ms",               61, (168, 85, 247)),
        ("Down\n20ms",                    20, (56, 189, 248)),
        ("BC7 Compute (Modes 1/3/4/5/6/7 + 72-Flip Walk)\n465 ms (42.6%)", 465, (16, 232, 168)),
        ("Rdg+Cp\n69ms",                  69, (250, 204, 21)),
        ("GPU Sync\n60ms",                60, (100, 116, 139)),
        ("Host CPU (KLT+Quant+Ridge)\n178 ms", 178, (251, 146, 60)),
    ]
    total_ms = sum(s[1] for s in segs)
    cur_x = bx0
    for lbl, ms, col in segs:
        sw = int(round((ms / total_ms) * (bx1 - bx0)))
        if cur_x + sw > bx1:
            sw = bx1 - cur_x
        draw_rr(dr, [cur_x + 1, by0, cur_x + sw - 2, by1], 6, col, None)
        lines = lbl.split("\n")
        if sw >= 82:
            for li, line in enumerate(lines):
                tw, _ = text_wh(dr, line, f_lbl if li == 0 else f_sm)
                dr.text((cur_x + (sw - tw) // 2, by0 + 14 + li * 20), line, font=f_lbl if li == 0 else f_sm, fill=(13, 18, 30))
        else:
            short = lbl.replace("\n", " ")
            tw, _ = text_wh(dr, short, f_sm)
            dr.text((cur_x + (sw - tw) // 2, by0 - 18), short, font=f_sm, fill=col)
        cur_x += sw

    opt_cols = [
        ("1. Staging & Strided Statistics (236 ms)",
         "• 2x RGBA8_UNORM staging halves PCIe & VRAM traffic\n"
         "• Double-buffered async CPU prefetch overlaps GPU Submit 3\n"
         "• Strided 16x16 multi-mip STATS + on-GPU WG reduction\n"
         "• Transfers < 1 KB to host for 8x8 covariance & KLT"),
        ("2. GPU 35-Partition & Fast Quantiles (61 ms)",
         "• Evaluates all C(8,4)/2 = 35 channel splits on GPU (1x+1x)\n"
         "• Minimizes cross-channel BC7 block endpoint contention\n"
         "• O(N) tail nth_element RD-optimal outlier clipping\n"
         "• Fused projection into RGBA16F latent planes"),
        ("3. Weighted 72-Flip BC7 Encoder (465 ms)",
         "• Evaluates BC7 Modes 1, 3, 4, 5, 6, 7 with PBR weights\n"
         "• 32-partition min-Hamming walk: 72 flips (6.5x fewer ops)\n"
         "• Lossless Mode-6 flat early-out & Mode-4/7 error gating\n"
         "• Direct vkCmdCopyBufferToImage into target BC7 VkImages"),
        ("4. Multi-Mip Ridge & Adaptive Split (69 ms)",
         "• Samples live BC7 Mips 0/1/2 via TMU for 9x9 ridge refit\n"
         "• Single-WG GPU reduction -> 480 B host solve (< 0.1 ms)\n"
         "• Multi-mip RD selects 1x1 / 1/4x / 1/2x / 1x per material\n"
         "• Bistro split: 149x 1x1 (single fetch), 16x 1/4x, 31x 1x"),
    ]
    col_w = (w - 72 - 3 * 20) // 4
    oy0 = by1 + 22
    for i, (hdr, body) in enumerate(opt_cols):
        ox = cx + 36 + i * (col_w + 20)
        draw_rr(dr, [ox, oy0, ox + col_w, cy + h - 22], 10, (16, 22, 36), BORDER, 1)
        dr.text((ox + 14, oy0 + 12), hdr, font=f_lbl, fill=C_DADAP if i in (2, 3) else C_DHALF)
        for li, line in enumerate(body.split("\n")):
            dr.text((ox + 14, oy0 + 38 + li * 24), line, font=f_sm, fill=TXT)

    out = "results/gpu_encoder_performance.png"
    im.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_encoder_chart()
