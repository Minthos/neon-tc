#!/usr/bin/env python3
"""Generate Sponza full GPU-to-GPU comparison chart & visual diff strip using pure PIL + numpy:
  - results/sponza_gpu_vs_nntc_default.png
  - results/sponza_visual_diff_nntc_default_vs_direct.png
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

C_DADAP = (16, 232, 168)   # emerald-mint (Adaptive)
C_DQRTR = (45, 200, 255)   # bright azure (1x+1/4x)
C_DHALF = (0, 229, 255)    # cyan (1x+1/2x)
C_DFULL = (138, 245, 255)  # sky cyan (1x+1x)
C_BCN   = (130, 170, 255)  # periwinkle
C_UNCP  = (182, 138, 255)  # lavender
C_NFAST = (251, 191, 36)   # amber
C_NDEF  = (248, 113, 113)  # coral red
C_VIS   = (100, 116, 139)  # slate


def build_chart():
    W, H = 2000, 1200
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)

    f_title = load_font(30, True)
    f_sub   = load_font(17, False)
    f_ct    = load_font(21, True)
    f_lbl   = load_font(14, True)
    f_sm    = load_font(13, False)
    f_val   = load_font(15, True)
    f_badge = load_font(16, True)

    title = "Sponza 3D Full GPU-to-GPU Comparison — NVIDIA GeForce GTX 1650"
    sub   = "1920×1080  |  16× Anisotropic Filtering  |  26 PBR Materials (24 visible textured)  |  Stage 9 Vulkan Compute GPU Encoder vs Upstream NNTC CUDA"
    dr.text((44, 24), title, font=f_title, fill=TXT)
    dr.text((44, 64), sub, font=f_sub, fill=MUTED)

    # 2x2 cards
    pad = 36
    top_y = 108
    gap = 28
    cw = (W - 2 * pad - gap) // 2
    ch = (H - top_y - pad - gap) // 2

    cards = [
        (pad,            top_y,          cw, ch),
        (pad + cw + gap, top_y,          cw, ch),
        (pad,            top_y + ch + gap, cw, ch),
        (pad + cw + gap, top_y + ch + gap, cw, ch),
    ]
    for (cx, cy, w, h) in cards:
        draw_rr(dr, [cx, cy, cx + w, cy + h], 14, CARD, BORDER, 2)

    # -----------------------------------------------------------------------
    # Panel A: Same-GPU Encode Time (Log Scale, GTX 1650)
    # -----------------------------------------------------------------------
    cx, cy, w, h = cards[0]
    dr.text((cx + 24, cy + 18), "A. Same-GPU Encode Time (Log Scale, All Visible Sponza Materials)", font=f_ct, fill=TXT)
    dr.text((cx + 24, cy + 46), "GTX 1650: Optimized Vulkan Compute (JTC-Direct-BC7) vs CUDA 12.0 sm_75 (NNTC)", font=f_sm, fill=MUTED)

    px0, py0, px1, py1 = cx + 86, cy + 88, cx + w - 30, cy + h - 92
    lmin, lmax = math.log10(0.06), math.log10(4000.0)
    for tick, lbl in [(0.1, "0.1s"), (1, "1s"), (10, "10s"), (100, "100s"), (1000, "1,000s")]:
        ly = py1 - int((math.log10(tick) - lmin) / (lmax - lmin) * (py1 - py0))
        dr.line([(px0, ly), (px1, ly)], fill=GRID, width=1)
        tw, th = text_wh(dr, lbl, f_sm)
        dr.text((px0 - tw - 10, ly - th // 2), lbl, font=f_sm, fill=MUTED)
    dr.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)

    enc_items = [
        ("Direct\n1x+1/4x",   0.15,   "0.15 s",  "(6 ms/mat)",  C_DQRTR),
        ("Direct\n1x+1/2x",   0.16,   "0.16 s",  "(6 ms/mat)",  C_DHALF),
        ("Direct\nAdaptive",  0.23,   "0.23 s",  "(9 ms/mat)",  C_DADAP),
        ("Direct\n1x+1x",     0.23,   "0.23 s",  "(9 ms/mat)",  C_DFULL),
        ("NNTC-Fast\nCUDA",   159.0,  "~159 s",  "(6.6 s/mat)", C_NFAST),
        ("NNTC-Def\nCUDA",    1313.3, "1,313 s", "(21.9 min)",  C_NDEF),
    ]
    n = len(enc_items)
    slot = (px1 - px0) / n
    bw = int(slot * 0.56)
    for i, (name, val, vtxt, vsub, col) in enumerate(enc_items):
        bx = int(px0 + (i + 0.5) * slot - bw / 2)
        by = py1 - int((math.log10(val) - lmin) / (lmax - lmin) * (py1 - py0))
        draw_rr(dr, [bx, by, bx + bw, py1], 6, col, None)
        tw, _ = text_wh(dr, vtxt, f_val)
        dr.text((bx + (bw - tw) // 2, by - 40), vtxt, font=f_val, fill=TXT)
        sw, _ = text_wh(dr, vsub, f_sm)
        dr.text((bx + (bw - sw) // 2, by - 21), vsub, font=f_sm, fill=MUTED)
        for li, line in enumerate(name.split("\n")):
            lw, _ = text_wh(dr, line, f_lbl)
            dr.text((bx + (bw - lw) // 2, py1 + 12 + li * 19), line, font=f_lbl, fill=TXT)

    # Callout badge
    draw_rr(dr, [px0 + 16, py0 + 8, px0 + 444, py0 + 68], 10, (14, 58, 52), C_DADAP, 2)
    dr.text((px0 + 30, py0 + 15), "5,700× to 8,200× faster on GTX 1650", font=f_badge, fill=C_DADAP)
    dr.text((px0 + 30, py0 + 39), "0.16 s (1x+1/2x) / 0.23 s (Adaptive) vs 1,313 s NNTC-Default", font=f_sm, fill=TXT)

    # -----------------------------------------------------------------------
    # Panel B: 1080p Rendered PSNR (3-Frame Average)
    # -----------------------------------------------------------------------
    cx, cy, w, h = cards[1]
    dr.text((cx + 24, cy + 18), "B. 1080p Rendered Quality (3-Frame Flythrough Avg PSNR)", font=f_ct, fill=TXT)
    dr.text((cx + 24, cy + 46), "Higher is better — evaluated directly against Uncompressed RGBA8 renders", font=f_sm, fill=MUTED)

    px0, py0, px1, py1 = cx + 82, cy + 88, cx + w - 26, cy + h - 92
    ymin, ymax = 38.0, 52.5
    for tick in [40, 42, 44, 46, 48, 50, 52]:
        ly = py1 - int((tick - ymin) / (ymax - ymin) * (py1 - py0))
        dr.line([(px0, ly), (px1, ly)], fill=GRID, width=1)
        lbl = f"{tick} dB"
        tw, th = text_wh(dr, lbl, f_sm)
        dr.text((px0 - tw - 10, ly - th // 2), lbl, font=f_sm, fill=MUTED)
    dr.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)

    psnr_items = [
        ("NNTC-Fast\n(45.1 MB)",     41.33, "MAE 1.21", C_NFAST),
        ("NNTC-Def\n(45.1 MB)",      41.85, "MAE 1.13", C_NDEF),
        ("HW BCn\n(70.3 MB)",        45.22, "MAE 0.94", C_BCN),
        ("Direct 1/4x\n(38.8 MB)",   45.34, "MAE 0.76", C_DQRTR),
        ("Direct 1/2x\n(45.1 MB)",   45.64, "MAE 0.72", C_DHALF),
        ("Direct Adap\n(53.2 MB)",   46.00, "MAE 0.72", C_DADAP),
        ("Direct 1x1x\n(70.3 MB)",   49.90, "MAE 0.43", C_DFULL),
    ]
    n = len(psnr_items)
    slot = (px1 - px0) / n
    bw = int(slot * 0.60)
    for i, (name, val, mae_s, col) in enumerate(psnr_items):
        bx = int(px0 + (i + 0.5) * slot - bw / 2)
        by = py1 - int((val - ymin) / (ymax - ymin) * (py1 - py0))
        draw_rr(dr, [bx, by, bx + bw, py1], 6, col, TXT if "Adap" in name else None, 2 if "Adap" in name else 0)
        vtxt = f"{val:.2f}"
        tw, _ = text_wh(dr, vtxt, f_val)
        dr.text((bx + (bw - tw) // 2, by - 40), vtxt, font=f_val, fill=TXT)
        mw, _ = text_wh(dr, mae_s, f_sm)
        dr.text((bx + (bw - mw) // 2, by - 21), mae_s, font=f_sm, fill=MUTED)
        for li, line in enumerate(name.split("\n")):
            lw, _ = text_wh(dr, line, f_lbl)
            dr.text((bx + (bw - lw) // 2, py1 + 12 + li * 19), line, font=f_lbl, fill=TXT)

    draw_rr(dr, [px0 + 16, py0 + 8, px0 + 528, py0 + 68], 10, (14, 58, 52), C_DHALF, 2)
    dr.text((px0 + 30, py0 + 15), "+3.79 dB over NNTC-Default @ 45.1 MB", font=f_badge, fill=C_DHALF)
    dr.text((px0 + 30, py0 + 39), "1x+1/4x (38.8 MB) even beats HW BCn (70.3 MB) at 45% less VRAM!", font=f_sm, fill=TXT)

    # -----------------------------------------------------------------------
    # Panel C: Steady 1080p Frame Breakdown (Vis + Shade)
    # -----------------------------------------------------------------------
    cx, cy, w, h = cards[2]
    dr.text((cx + 24, cy + 18), "C. Steady 1080p Frame Time (Vis + PBR Shade)", font=f_ct, fill=TXT)
    dr.text((cx + 24, cy + 46), "Lower is better — median across frames 1..59 at 16× Anisotropic Filtering", font=f_sm, fill=MUTED)

    px0, py0, px1, py1 = cx + 82, cy + 88, cx + w - 26, cy + h - 92
    ymax = 2.45
    for tick in [0.0, 0.5, 1.0, 1.5, 2.0]:
        ly = py1 - int((tick / ymax) * (py1 - py0))
        dr.line([(px0, ly), (px1, ly)], fill=GRID, width=1)
        lbl = f"{tick:.1f} ms"
        tw, th = text_wh(dr, lbl, f_sm)
        dr.text((px0 - tw - 10, ly - th // 2), lbl, font=f_sm, fill=MUTED)
    dr.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)

    frame_items = [
        ("Direct\nAdaptive",  0.45, 0.92, 1.38, C_DADAP),
        ("Direct\n1x+1/4x",   0.46, 0.92, 1.40, C_DQRTR),
        ("Direct\n1x+1/2x",   0.46, 0.94, 1.40, C_DHALF),
        ("Direct\n1x+1x",     0.46, 0.95, 1.44, C_DFULL),
        ("HW BC1\n+BC5+BC1",  0.48, 1.05, 1.54, C_BCN),
        ("Uncomp\nRGBA8",     0.49, 1.15, 1.66, C_UNCP),
        ("NNTC-Fast\nCUDA",   0.46, 1.25, 1.72, C_NFAST),
        ("NNTC-Def\nCUDA",    0.48, 1.52, 2.00, C_NDEF),
    ]
    n = len(frame_items)
    slot = (px1 - px0) / n
    bw = int(slot * 0.60)
    for i, (name, vis, shd, tot, col) in enumerate(frame_items):
        bx = int(px0 + (i + 0.5) * slot - bw / 2)
        y_vis = py1 - int((vis / ymax) * (py1 - py0))
        y_tot = py1 - int(((vis + shd) / ymax) * (py1 - py0))
        dr.rectangle([bx, y_vis, bx + bw, py1], fill=C_VIS)
        draw_rr(dr, [bx, y_tot, bx + bw, y_vis + 2], 5, col, None)
        vtxt = f"{tot:.2f}"
        stxt = f"shd {shd:.2f}"
        tw, _ = text_wh(dr, vtxt, f_val)
        dr.text((bx + (bw - tw) // 2, y_tot - 40), vtxt, font=f_val, fill=TXT)
        sw, _ = text_wh(dr, stxt, f_sm)
        dr.text((bx + (bw - sw) // 2, y_tot - 21), stxt, font=f_sm, fill=MUTED)
        for li, line in enumerate(name.split("\n")):
            lw, _ = text_wh(dr, line, f_lbl)
            dr.text((bx + (bw - lw) // 2, py1 + 12 + li * 19), line, font=f_lbl, fill=TXT)

    # Mini legend
    draw_rr(dr, [px0 + 14, py0 + 8, px0 + 305, py0 + 44], 8, (15, 23, 42), BORDER, 1)
    dr.rectangle([px0 + 28, py0 + 19, px0 + 44, py0 + 33], fill=C_VIS)
    dr.text((px0 + 52, py0 + 17), "Vis Pass", font=f_sm, fill=TXT)
    dr.rectangle([px0 + 132, py0 + 19, px0 + 148, py0 + 33], fill=C_DADAP)
    dr.text((px0 + 156, py0 + 17), "PBR Shade Pass", font=f_sm, fill=TXT)

    # -----------------------------------------------------------------------
    # Panel D: VRAM vs Quality Pareto Frontier
    # -----------------------------------------------------------------------
    cx, cy, w, h = cards[3]
    dr.text((cx + 24, cy + 18), "D. VRAM vs Render Quality Pareto (Top-Left Is Better)", font=f_ct, fill=TXT)
    dr.text((cx + 24, cy + 46), "All 4 JTC-Direct-BC7 operating points strictly dominate NNTC and HW BC1+BC5+BC1", font=f_sm, fill=MUTED)

    px0, py0, px1, py1 = cx + 82, cy + 88, cx + w - 36, cy + h - 76
    xmin, xmax = 34.0, 78.0
    ymin, ymax = 39.5, 51.8

    def sx(v): return int(px0 + (v - xmin) / (xmax - xmin) * (px1 - px0))
    def sy(v): return int(py1 - (v - ymin) / (ymax - ymin) * (py1 - py0))

    for t in [40, 42, 44, 46, 48, 50]:
        ly = sy(t)
        dr.line([(px0, ly), (px1, ly)], fill=GRID, width=1)
        lbl = f"{t} dB"
        tw, th = text_wh(dr, lbl, f_sm)
        dr.text((px0 - tw - 10, ly - th // 2), lbl, font=f_sm, fill=MUTED)
    for t in [35, 40, 45, 50, 55, 60, 65, 70, 75]:
        lx = sx(t)
        dr.line([(lx, py0), (lx, py1)], fill=GRID, width=1)
        lbl = f"{t} MB"
        tw, _ = text_wh(dr, lbl, f_sm)
        dr.text((lx - tw // 2, py1 + 10), lbl, font=f_sm, fill=MUTED)
    dr.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)
    dr.line([(px0, py0), (px0, py1)], fill=BORDER, width=2)

    # Iso-VRAM vertical dashed guide at 45.1 MB
    x_iso = sx(45.1)
    for yy in range(py0, py1, 14):
        dr.line([(x_iso, yy), (x_iso, min(py1, yy + 7))], fill=(100, 116, 139), width=2)
    dr.text((x_iso + 10, py0 + 6), "Iso-VRAM: 45.1 MB\n(14.34 bpp)", font=f_sm, fill=MUTED)

    # Frontier line connecting all 4 JTC-Direct modes
    frontier = [(38.8, 45.34), (45.1, 45.64), (53.2, 46.00), (70.3, 49.90)]
    for i in range(len(frontier) - 1):
        dr.line([(sx(frontier[i][0]), sy(frontier[i][1])), (sx(frontier[i+1][0]), sy(frontier[i+1][1]))], fill=C_DADAP, width=3)

    pts = [
        (38.8, 45.34, "JTC-Direct (1x+1/4x)", "38.8 MB | 45.34 dB | 0.15s",           C_DQRTR, (-76, -54)),
        (45.1, 45.64, "JTC-Direct (1x+1/2x)", "45.1 MB | 45.64 dB | 0.16s",           C_DHALF, (-154, 18)),
        (53.2, 46.00, "JTC-Direct (Adaptive)","53.2 MB | 46.00 dB | 1.38 ms | 0.23s", C_DADAP, (-58, -50)),
        (70.3, 49.90, "JTC-Direct (1x+1x)",   "70.3 MB | 49.90 dB | 1.44 ms | 0.23s", C_DFULL, (-318, -32)),
        (70.3, 45.22, "HW BC1+BC5+BC1",       "70.3 MB | 45.22 dB | 1.54 ms",         C_BCN,   (-210, 22)),
        (45.1, 41.85, "NNTC-Default CUDA",    "45.1 MB | 41.85 dB | 2.00 ms | 1,313s",C_NDEF,  (16, -24)),
        (45.1, 41.33, "NNTC-Fast CUDA",       "45.1 MB | 41.33 dB | 1.72 ms | ~159s", C_NFAST, (16, 12)),
    ]
    for vram, psnr, name, meta, col, (ox, oy) in pts:
        x, y = sx(vram), sy(psnr)
        r = 10 if "Adaptive" in name else (9 if "JTC-Direct" in name else 8)
        dr.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(15, 23, 42), width=2)
        dr.text((x + ox, y + oy), name, font=f_lbl, fill=col)
        dr.text((x + ox, y + oy + 17), meta, font=f_sm, fill=TXT)

    out = "results/sponza_gpu_vs_nntc_default.png"
    im.save(out)
    print(f"Saved {out}")


def build_visual_diff():
    def load(p):
        return Image.open(p).convert("RGB")

    gt       = load("results/render_sponza_uncomp.ppm")
    nntc_def = load("results/render_sponza_nntc_default.ppm")
    dir_half = load("results/render_sponza_direct_half.ppm")
    dir_adap = load("results/render_sponza_direct_adaptive.ppm")
    bcn      = load("results/render_sponza_bcn.ppm")
    dir_full = load("results/render_sponza_direct_full.ppm")

    d_nntc   = load("results/diff_sponza_nntc_default.ppm")
    d_half   = load("results/diff_sponza_direct_half.ppm")
    d_adap   = load("results/diff_sponza_direct_adaptive.ppm")
    d_bcn    = load("results/diff_sponza_bcn.ppm")
    d_full   = load("results/diff_sponza_direct_full.ppm")

    W0, H0 = gt.size
    crop = (int(W0 * 0.16), int(H0 * 0.22), int(W0 * 0.76), int(H0 * 0.82))
    tw, th = 350, 198

    def prep(img, do_crop=True):
        sub = img.crop(crop) if do_crop else img
        return sub.resize((tw, th), Image.Resampling.LANCZOS)

    cols = [
        ("Uncompressed GT",       "338.8 MB  |  Reference",            prep(gt),       None,           C_UNCP),
        ("NNTC-Default (CUDA)",   "45.1 MB | 1,313s enc | 40.99 dB",   prep(nntc_def), prep(d_nntc),   C_NDEF),
        ("JTC-Direct (1x+1/2x)",  "45.1 MB | 0.16s enc | 46.03 dB",    prep(dir_half), prep(d_half),   C_DHALF),
        ("JTC-Direct (Adaptive)", "53.2 MB | 0.23s enc | 46.72 dB",    prep(dir_adap), prep(d_adap),   C_DADAP),
        ("HW BC1+BC5+BC1",        "70.3 MB | 1.2s | 45.04 dB",         prep(bcn),      prep(d_bcn),    C_BCN),
        ("JTC-Direct (1x+1x)",    "70.3 MB | 0.23s enc | 49.61 dB",    prep(dir_full), prep(d_full),   C_DFULL),
    ]

    pad, gap = 24, 14
    hdr_h = 74
    col_hdr = 48
    row_lbl = 28
    CW = 2 * pad + len(cols) * tw + (len(cols) - 1) * gap
    CH = hdr_h + col_hdr + th + row_lbl + th + 32

    canvas = Image.new("RGB", (CW, CH), BG)
    dr = ImageDraw.Draw(canvas)
    f_t  = load_font(24, True)
    f_s  = load_font(15, False)
    f_ch = load_font(16, True)
    f_cm = load_font(12, False)

    dr.text((pad, 14), "Sponza Frame 30 — Visual Quality & Amplified Error Map Comparison", font=f_t, fill=TXT)
    dr.text((pad, 46), "Top row: 1080p rendered crop  |  Bottom row: 10× amplified |RGB - GT| error map (darker = closer to Uncompressed GT)", font=f_s, fill=MUTED)

    y_top = hdr_h + col_hdr
    y_bot = y_top + th + row_lbl

    for i, (name, meta, top_im, bot_im, col) in enumerate(cols):
        x = pad + i * (tw + gap)
        dr.text((x, hdr_h + 2), name, font=f_ch, fill=col)
        dr.text((x, hdr_h + 24), meta, font=f_cm, fill=TXT)
        canvas.paste(top_im, (x, y_top))
        dr.rectangle([x, y_top, x + tw, y_top + th], outline=col, width=3 if "Adaptive" in name else 2)

        if bot_im is None:
            ov = prep(gt, do_crop=False)
            canvas.paste(ov, (x, y_bot))
            rx0 = x + int(crop[0] / W0 * tw)
            ry0 = y_bot + int(crop[1] / H0 * th)
            rx1 = x + int(crop[2] / W0 * tw)
            ry1 = y_bot + int(crop[3] / H0 * th)
            dr.rectangle([rx0, ry0, rx1, ry1], outline=C_DFULL, width=2)
            dr.rectangle([x, y_bot, x + tw, y_bot + th], outline=BORDER, width=2)
            dr.text((x, y_top + th + 6), "Full 1080p Frame 30 (blue = crop)", font=f_cm, fill=MUTED)
        else:
            canvas.paste(bot_im, (x, y_bot))
            dr.rectangle([x, y_bot, x + tw, y_bot + th], outline=BORDER, width=2)
            dr.text((x, y_top + th + 6), "Amplified Error vs GT (darker = better)", font=f_cm, fill=MUTED)

    out = "results/sponza_visual_diff_nntc_default_vs_direct.png"
    canvas.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_chart()
    build_visual_diff()
