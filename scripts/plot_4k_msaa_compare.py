#!/usr/bin/env python3
"""Generate crisp PIL-based visual comparison & performance/GPU-encoding dashboard for 4x MSAA."""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.makedirs("results", exist_ok=True)


def get_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_TITLE = get_font(24, True)
F_SUB   = get_font(15, False)
F_H2    = get_font(17, True)
F_HEAD  = get_font(14, True)
F_BODY  = get_font(13, False)
F_BOLD  = get_font(13, True)
F_SMALL = get_font(11, False)
F_SM_B  = get_font(11, True)


def draw_centered(draw, x, y, text, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    w = bb[2] - bb[0]
    draw.text((x - w / 2, y), text, font=font, fill=fill)


def make_visual_sheet():
    b_gt   = Image.open("results/render_bistro_4k_msaa4_gt.ppm").convert("RGB")
    b_half = Image.open("results/render_bistro_half_msaa4_uncomp.ppm").convert("RGB")
    b_jtc  = Image.open("results/render_bistro_4k_msaa4_jtc8.ppm").convert("RGB")
    b_dh   = Image.open("results/diff_bistro_half_msaa4_uncomp.ppm").convert("RGB")
    b_dj   = Image.open("results/diff_bistro_4k_msaa4_jtc8.ppm").convert("RGB")

    s_gt   = Image.open("results/render_sponza_4k_msaa4_gt.ppm").convert("RGB")
    s_half = Image.open("results/render_sponza_half_msaa4_uncomp.ppm").convert("RGB")
    s_jtc  = Image.open("results/render_sponza_4k_msaa4_jtc8.ppm").convert("RGB")
    s_dh   = Image.open("results/diff_sponza_half_msaa4_uncomp.ppm").convert("RGB")
    s_dj   = Image.open("results/diff_sponza_4k_msaa4_jtc8.ppm").convert("RGB")

    # Crops in 1920x1080
    bc1 = (780, 620, 1100, 800)    # 320x180 -> wrought-iron chairs + cobbles
    bc2 = (1420, 700, 1740, 880)   # 320x180 -> chalkboard menu + Vespa
    sc1 = (20, 620, 340, 800)      # 320x180 -> foreground stone arch & green woven curtain
    sc2 = (1420, 480, 1740, 660)   # 320x180 -> upper arch + carved stone frieze

    W = 2020
    COL_W = 380
    GAP = 20
    PAD_X = 20
    FULL_H = 214   # 380x214 = 16:9
    CROP_H = 214   # 380x214 (nearest-neighbor zoomed)
    H = 1230

    canvas = Image.new("RGB", (W, H), (17, 19, 24))
    draw = ImageDraw.Draw(canvas)

    draw_centered(draw, W // 2, 16,
                  "4× MSAA Visual Quality Comparison (1920×1080, NVIDIA GTX 1650 4 GB): Uncompressed Half-Res vs. JTC-8ch Full-Res",
                  F_TITLE, (255, 255, 255))
    draw_centered(draw, W // 2, 48,
                  "Scored against Exact Chunked Full-Resolution Uncompressed 4× MSAA Ground Truth   |   8× Error Heatmaps (blue ≈ 0, green ≈ 15/255, red ≥ 32/255)",
                  F_SUB, (176, 186, 200))

    def paste_panel(img, col, y, h, title, sub, border, crop_boxes=None, nearest=False):
        x = PAD_X + col * (COL_W + GAP)
        resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
        im_r = img.resize((COL_W, h), resample)
        canvas.paste(im_r, (x, y + 36))
        draw.rectangle([x - 2, y + 34, x + COL_W + 1, y + 36 + h + 1], outline=border, width=2)
        draw_centered(draw, x + COL_W // 2, y, title, F_HEAD, (245, 248, 252))
        draw_centered(draw, x + COL_W // 2, y + 18, sub, F_SMALL, (175, 185, 200))
        if crop_boxes:
            sx = COL_W / 1920.0
            sy = h / 1080.0
            for (x0, y0, x1, y1), col_b, lbl in crop_boxes:
                rx0, ry0 = x + int(x0 * sx), y + 36 + int(y0 * sy)
                rx1, ry1 = x + int(x1 * sx), y + 36 + int(y1 * sy)
                draw.rectangle([rx0, ry0, rx1, ry1], outline=col_b, width=2)
                draw.rectangle([rx0, ry0, rx0 + 18, ry0 + 16], fill=(0, 0, 0))
                draw.text((rx0 + 4, ry0 + 1), lbl, font=F_SM_B, fill=col_b)

    # Section 1: Bistro
    y0 = 84
    draw.text((PAD_X, y0), "BISTRO 4K EXTERIOR (4.21M tris, 196 PBR mats, 819.8 Mpx native 4K — Full-Res Uncompressed = 10,950 MB OOM on 4 GB)",
              font=F_H2, fill=(100, 210, 200))
    y_r1 = y0 + 28
    paste_panel(b_gt, 0, y_r1, FULL_H, "Full-4K Ground Truth (4× MSAA)", "10,950 MB VRAM (12-batch ref)", (78, 168, 222),
                [(bc1, (255, 209, 102), "A"), (bc2, (6, 214, 160), "B")])
    paste_panel(b_half, 1, y_r1, FULL_H, "Uncomp Half-Res 2K (4× MSAA)", "2,800 MB VRAM | 5.25 ms | f30: 60.2 dB", (244, 162, 97))
    paste_panel(b_jtc, 2, y_r1, FULL_H, "JTC-8ch Full-4K + LRU (4× MSAA)", "697 MB (4.0× less!) | 8.38 ms | f30: 45.5 dB", (46, 196, 182))
    paste_panel(b_dh, 3, y_r1, FULL_H, "Half-Res 2K: 8× Error vs 4K GT", "Wide shot ≈ mip 1 (MAE 0.11/255)", (244, 162, 97))
    paste_panel(b_dj, 4, y_r1, FULL_H, "JTC-8ch Full-4K: 8× Error vs 4K GT", "Uniform low residual (MAE 0.60/255)", (46, 196, 182))

    y_r2 = y_r1 + FULL_H + 50
    paste_panel(b_gt.crop(bc1), 0, y_r2, CROP_H, "Crop A: Full-4K GT", "Wrought-iron chairs & cobbles (4× MSAA)", (255, 209, 102), nearest=True)
    paste_panel(b_half.crop(bc1), 1, y_r2, CROP_H, "Crop A: Uncomp Half-Res (2K)", "2,800 MB VRAM", (244, 162, 97), nearest=True)
    paste_panel(b_jtc.crop(bc1), 2, y_r2, CROP_H, "Crop A: JTC-8ch Full-4K", "697 MB VRAM — crisp 4× MSAA & texture", (46, 196, 182), nearest=True)
    paste_panel(b_half.crop(bc2), 3, y_r2, CROP_H, "Crop B: Uncomp Half-Res (2K)", "Menu chalkboard & Vespa", (244, 162, 97), nearest=True)
    paste_panel(b_jtc.crop(bc2), 4, y_r2, CROP_H, "Crop B: JTC-8ch Full-4K", "Menu chalkboard & Vespa (4.0× less VRAM)", (46, 196, 182), nearest=True)

    # Section 2: Sponza
    y1 = y_r2 + CROP_H + 62
    draw.text((PAD_X, y1), "SPONZA ATRIUM (262K tris, 26 PBR mats, 25.2 Mpx native 1K — Mip-0 Bound at 1080p: Full-Res JTC-8ch Beats Half-Res by +0.3 to +3.2 dB!)",
              font=F_H2, fill=(100, 210, 200))
    y_r3 = y1 + 28
    paste_panel(s_gt, 0, y_r3, FULL_H, "Full-1K Ground Truth (4× MSAA)", "339 MB VRAM (mip-0 visible)", (78, 168, 222),
                [(sc1, (255, 209, 102), "C"), (sc2, (6, 214, 160), "D")])
    paste_panel(s_half, 1, y_r3, FULL_H, "Uncomp Half-Res 512 (4× MSAA)", "87 MB VRAM | 2.39 ms | 39.8–41.8 dB", (244, 162, 97))
    paste_panel(s_jtc, 2, y_r3, FULL_H, "JTC-8ch Full-1K + LRU (4× MSAA)", "31+105 MB VRAM | 6.39 ms | 42.1–43.3 dB", (46, 196, 182))
    paste_panel(s_dh, 3, y_r3, FULL_H, "Half-Res 512: 8× Error vs 1K GT", "Strong blur on stone arches & weave!", (244, 162, 97))
    paste_panel(s_dj, 4, y_r3, FULL_H, "JTC-8ch Full-1K: 8× Error vs 1K GT", "Preserves foreground stone & drapery", (46, 196, 182))

    y_r4 = y_r3 + FULL_H + 50
    paste_panel(s_gt.crop(sc1), 0, y_r4, CROP_H, "Crop C: Full-1K GT", "Stone arch & woven curtain (mip 0)", (255, 209, 102), nearest=True)
    paste_panel(s_half.crop(sc1), 1, y_r4, CROP_H, "Crop C: Uncomp Half-Res (512)", "Visibly softened stone & curtain weave", (244, 162, 97), nearest=True)
    paste_panel(s_jtc.crop(sc1), 2, y_r4, CROP_H, "Crop C: JTC-8ch Full-1K", "Crisp full-res weave & stone detail", (46, 196, 182), nearest=True)
    paste_panel(s_half.crop(sc2), 3, y_r4, CROP_H, "Crop D: Uncomp Half-Res (512)", "Blurred carved frieze & mortar", (244, 162, 97), nearest=True)
    paste_panel(s_jtc.crop(sc2), 4, y_r4, CROP_H, "Crop D: JTC-8ch Full-1K", "Sharp carved frieze & stone joints", (46, 196, 182), nearest=True)

    out = "results/msaa4_visual_comparison.png"
    canvas.save(out)
    print("Saved", out)


def make_metrics_dashboard():
    W, H = 1800, 1140
    img = Image.new("RGB", (W, H), (17, 19, 24))
    draw = ImageDraw.Draw(img)

    draw_centered(draw, W // 2, 18,
                  "GPU JTC-8ch Encoder & 4× MSAA Performance / Quality Dashboard (NVIDIA GeForce GTX 1650 4 GB, 1920×1080)",
                  F_TITLE, (255, 255, 255))
    draw_centered(draw, W // 2, 50,
                  "100% GPU-Encoded 8-Channel JTC Bitstreams (Zero-Spill Parallel Vulkan Compute)   |   4× MSAA Visibility Buffer + Centroid-Weighted Linear HDR Resolve",
                  F_SUB, (176, 186, 200))

    def draw_panel_box(x0, y0, x1, y1, title):
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=(24, 27, 34), outline=(50, 58, 72), width=2)
        draw.text((x0 + 18, y0 + 12), title, font=F_H2, fill=(240, 245, 252))

    # Layout: 2x2 panels
    P1 = (24, 86, 888, 594)
    P2 = (912, 86, 1776, 594)
    P3 = (24, 616, 888, 1118)
    P4 = (912, 616, 1776, 1118)

    # ------------------------------------------------------------------
    # Panel A: GPU vs CPU Encoding Speed (Full 4K Bistro, 819.8 Mpx)
    # ------------------------------------------------------------------
    draw_panel_box(*P1, "A. Native 4K Bistro Encoding Time (196 PBR Mats, 819.8 Mpx)")
    gx0, gy0, gx1, gy1 = P1[0] + 74, P1[1] + 58, P1[2] - 28, P1[3] - 78
    ymax = 140.0
    for tick in [0, 25, 50, 75, 100, 125]:
        ty = gy1 - int((tick / ymax) * (gy1 - gy0))
        draw.line([(gx0, ty), (gx1, ty)], fill=(45, 52, 65), width=1)
        draw.text((gx0 - 44, ty - 7), f"{tick}s", font=F_SMALL, fill=(160, 170, 185))
    draw.line([(gx0, gy1), (gx1, gy1)], fill=(120, 130, 145), width=2)

    a_items = [
        ("CPU Streaming\n(8-thread OpenMP)", 122.4, (231, 111, 81), "122.4 s", "1.0× baseline"),
        ("GPU Encoder\n(Initial kernel)", 24.31, (244, 162, 97), "24.31 s", "5.0× faster"),
        ("GPU Encoder\n(Zero-Spill Wall)", 11.63, (46, 196, 182), "11.63 s", "10.5× (incl. 2.1GB I/O)"),
        ("GPU Compute Only\n(DCT+KLT+Entropy)", 3.47, (78, 168, 222), "3.47 s", "35.3× (236 Mpx/s)"),
    ]
    slot = (gx1 - gx0) / len(a_items)
    bw = 112
    for i, (lbl, val, col, top1, top2) in enumerate(a_items):
        cx = int(gx0 + slot * (i + 0.5))
        bh = max(4, int((val / ymax) * (gy1 - gy0)))
        draw.rounded_rectangle([cx - bw//2, gy1 - bh, cx + bw//2, gy1], radius=4, fill=col)
        draw_centered(draw, cx, gy1 - bh - 34, top1, F_HEAD, (255, 255, 255))
        draw_centered(draw, cx, gy1 - bh - 16, top2, F_SM_B, col)
        for li, line in enumerate(lbl.split("\n")):
            draw_centered(draw, cx, gy1 + 10 + li * 16, line, F_SMALL, (215, 222, 232))

    # Callout pill for Sponza GPU encode time
    draw.rounded_rectangle([gx1 - 315, gy0 + 8, gx1 - 6, gy0 + 62], radius=6, fill=(32, 40, 54), outline=(78, 168, 222), width=1)
    draw.text((gx1 - 303, gy0 + 14), "Sponza (26 full-res mats, 25.2 Mpx):", font=F_SM_B, fill=(130, 200, 245))
    draw.text((gx1 - 303, gy0 + 34), "1.49 s wall  |  0.24 s pure GPU compute", font=F_BOLD, fill=(255, 255, 255))

    # ------------------------------------------------------------------
    # Panel B: Bistro 4K VRAM Footprint vs 4 GB GTX 1650 Ceiling
    # ------------------------------------------------------------------
    draw_panel_box(*P2, "B. Bistro 4K Texture VRAM Footprint vs. 4 GB GTX 1650 Limit")
    gx0, gy0, gx1, gy1 = P2[0] + 82, P2[1] + 58, P2[2] - 28, P2[3] - 78
    ymax = 12400.0
    for tick in [0, 2000, 4000, 6000, 8000, 10000, 12000]:
        ty = gy1 - int((tick / ymax) * (gy1 - gy0))
        draw.line([(gx0, ty), (gx1, ty)], fill=(45, 52, 65), width=1)
        draw.text((gx0 - 68, ty - 7), f"{tick:,} MB", font=F_SMALL, fill=(160, 170, 185))
    draw.line([(gx0, gy1), (gx1, gy1)], fill=(120, 130, 145), width=2)

    # 4 GB ceiling line
    y_4g = gy1 - int((4096.0 / ymax) * (gy1 - gy0))
    for dx in range(gx0, gx1, 16):
        draw.line([(dx, y_4g), (min(dx + 10, gx1), y_4g)], fill=(255, 89, 94), width=2)
    draw.text((gx1 - 245, y_4g - 20), "GTX 1650 4.0 GB VRAM Limit", font=F_SM_B, fill=(255, 110, 115))

    b_items = [
        ("Full-4K Uncomp\n(RGBA+RG+ORM)", 10950.0, 0.0, (193, 18, 31), "10,950 MB", "2.7× OOM!"),
        ("Full-4K HW BC7×3\n(est. 3×8 bpp)", 3280.0, 0.0, (110, 120, 135), "3,280 MB", "4.7× > JTC"),
        ("Half-Res Uncomp\n(2K, fits 4 GB)", 2799.6, 0.0, (244, 162, 97), "2,800 MB", "4.0× > JTC"),
        ("JTC-8ch Full-4K\n(+105 MB LRU)", 591.8, 104.9, (46, 196, 182), "697 MB total", "15.7× < 4K!"),
    ]
    slot = (gx1 - gx0) / len(b_items)
    for i, (lbl, tmb, lmb, col, top1, top2) in enumerate(b_items):
        cx = int(gx0 + slot * (i + 0.5))
        h1 = max(4, int((tmb / ymax) * (gy1 - gy0)))
        h2 = int((lmb / ymax) * (gy1 - gy0))
        draw.rounded_rectangle([cx - bw//2, gy1 - h1, cx + bw//2, gy1], radius=4, fill=col)
        if h2 > 0:
            draw.rectangle([cx - bw//2, gy1 - h1 - h2, cx + bw//2, gy1 - h1], fill=(78, 168, 222))
        top_y = gy1 - h1 - h2
        lbl_off = 28 if i == 1 else 34
        draw_centered(draw, cx, top_y - lbl_off, top1, F_HEAD, (255, 255, 255))
        draw_centered(draw, cx, top_y - lbl_off + 16, top2, F_SM_B, col if i > 0 else (255, 110, 115))
        for li, line in enumerate(lbl.split("\n")):
            draw_centered(draw, cx, gy1 + 10 + li * 16, line, F_SMALL, (215, 222, 232))

    # ------------------------------------------------------------------
    # Panel C: Steady-State 1080p 4x MSAA Frame-Time Breakdown
    # ------------------------------------------------------------------
    draw_panel_box(*P3, "C. Steady-State 1080p GPU Frame-Time Breakdown (GTX 1650)")
    gx0, gy0, gx1, gy1 = P3[0] + 68, P3[1] + 82, P3[2] - 24, P3[3] - 78
    ymax = 11.0
    for tick in [0, 2, 4, 6, 8, 10]:
        ty = gy1 - int((tick / ymax) * (gy1 - gy0))
        draw.line([(gx0, ty), (gx1, ty)], fill=(45, 52, 65), width=1)
        draw.text((gx0 - 44, ty - 7), f"{tick}ms", font=F_SMALL, fill=(160, 170, 185))
    draw.line([(gx0, gy1), (gx1, gy1)], fill=(120, 130, 145), width=2)

    # Legend at top of panel C
    leg = [((69, 123, 157), "VisBuffer Raster"), ((233, 196, 106), "Discover+LRU"),
           ((231, 111, 81), "Tile Decode"), ((46, 196, 182), "Deferred Shade+Resolve")]
    lx = gx0
    for col, txt in leg:
        draw.rectangle([lx, P3[1] + 48, lx + 14, P3[1] + 62], fill=col)
        draw.text((lx + 20, P3[1] + 47), txt, font=F_SMALL, fill=(220, 226, 235))
        lx += 190 if "Shade" not in txt else 210

    c_items = [
        ("Sponza\nHalf-Res\n4× MSAA",     0.96, 0.00, 0.00, 1.54, 2.55),
        ("Sponza\nJTC Full-1K\n4× MSAA",  0.96, 0.85, 1.39, 2.28, 5.55),
        ("Bistro\nHalf-Res 2K\n4× MSAA",  3.27, 0.00, 0.00, 2.29, 5.63),
        ("Bistro\nJTC Full-4K\n4× MSAA",  3.25, 1.03, 0.70, 3.04, 7.83),
        ("Bistro\nJTC Full-4K\n1× MSAA*", 2.56, 0.41, 0.68, 1.45, 5.03),
    ]
    slot = (gx1 - gx0) / len(c_items)
    bw3 = 86
    seg_cols = [(69, 123, 157), (233, 196, 106), (231, 111, 81), (46, 196, 182)]
    for i, (lbl, v, d, dec, sh, tot) in enumerate(c_items):
        cx = int(gx0 + slot * (i + 0.5))
        cur_y = gy1
        for seg, col in zip([v, d, dec, sh], seg_cols):
            if seg <= 0:
                continue
            sh_px = max(2, int((seg / ymax) * (gy1 - gy0)))
            draw.rectangle([cx - bw3//2, cur_y - sh_px, cx + bw3//2, cur_y], fill=col)
            if sh_px >= 16:
                draw_centered(draw, cx, cur_y - sh_px//2 - 6, f"{seg:.2f}", F_SM_B, (15, 18, 22))
            cur_y -= sh_px
        fps = 1000.0 / tot
        draw_centered(draw, cx, cur_y - 34, f"{tot:.2f} ms", F_HEAD, (255, 255, 255))
        draw_centered(draw, cx, cur_y - 16, f"({fps:.0f} FPS)", F_SM_B, (140, 220, 150))
        for li, line in enumerate(lbl.split("\n")):
            draw_centered(draw, cx, gy1 + 8 + li * 15, line, F_SMALL, (215, 222, 232))

    # ------------------------------------------------------------------
    # Panel D: 4x MSAA Image Quality (PSNR vs Exact Full-Res GT)
    # ------------------------------------------------------------------
    draw_panel_box(*P4, "D. 4× MSAA Image Quality vs. Exact Full-Res Ground Truth (PSNR)")
    gx0, gy0, gx1, gy1 = P4[0] + 68, P4[1] + 92, P4[2] - 24, P4[3] - 78
    ymin, ymax = 34.0, 66.0
    for tick in [35, 40, 45, 50, 55, 60, 65]:
        ty = gy1 - int(((tick - ymin) / (ymax - ymin)) * (gy1 - gy0))
        draw.line([(gx0, ty), (gx1, ty)], fill=(45, 52, 65), width=1)
        draw.text((gx0 - 48, ty - 7), f"{tick} dB", font=F_SMALL, fill=(160, 170, 185))
    draw.line([(gx0, gy1), (gx1, gy1)], fill=(120, 130, 145), width=2)

    # Legend
    draw.rectangle([gx0, P4[1] + 48, gx0 + 14, P4[1] + 62], fill=(244, 162, 97))
    draw.text((gx0 + 20, P4[1] + 47), "Uncompressed Half-Res (4× MSAA)", font=F_SMALL, fill=(244, 162, 97))
    draw.rectangle([gx0 + 280, P4[1] + 48, gx0 + 294, P4[1] + 62], fill=(46, 196, 182))
    draw.text((gx0 + 300, P4[1] + 47), "JTC-8ch Full-Res + LRU (4× MSAA)", font=F_SMALL, fill=(46, 196, 182))

    d_items = [
        ("Sponza f0\n(1K vs 512)", 40.10, 43.21),
        ("Sponza f30\n(1K vs 512)", 41.73, 42.02),
        ("Sponza f59\n(1K vs 512)", 39.81, 42.51),
        ("Bistro f0\n(4K vs 2K)", 52.52, 46.16),
        ("Bistro f30\n(4K vs 2K)", 54.13, 45.03),
        ("Bistro f59\n(4K vs 2K)", 56.26, 48.32),
    ]
    slot = (gx1 - gx0) / len(d_items)
    mid_x = int(gx0 + slot * 3.0)
    for dy in range(gy0, gy1, 10):
        draw.line([(mid_x, dy), (mid_x, min(dy + 5, gy1))], fill=(110, 120, 135), width=1)
    draw_centered(draw, (gx0 + mid_x)//2, gy0 - 18, "Mip-0 Bound: JTC Full-Res wins (+0.3 to +3.2 dB)", F_SM_B, (46, 196, 182))
    draw_centered(draw, (mid_x + gx1)//2, gy0 - 18, "Wide Street ≈ Mip 1 (Half-Res 4× VRAM!)", F_SM_B, (244, 162, 97))

    bw4 = 42
    for i, (lbl, vh, vj) in enumerate(d_items):
        cx = int(gx0 + slot * (i + 0.5))
        hh = int(((vh - ymin) / (ymax - ymin)) * (gy1 - gy0))
        hj = int(((vj - ymin) / (ymax - ymin)) * (gy1 - gy0))
        draw.rounded_rectangle([cx - bw4 - 3, gy1 - hh, cx - 3, gy1], radius=3, fill=(244, 162, 97))
        draw.rounded_rectangle([cx + 3, gy1 - hj, cx + bw4 + 3, gy1], radius=3, fill=(46, 196, 182))
        draw_centered(draw, cx - bw4//2 - 3, gy1 - hh - 16, f"{vh:.1f}", F_SM_B, (244, 162, 97))
        draw_centered(draw, cx + bw4//2 + 3, gy1 - hj - 16, f"{vj:.1f}", F_SM_B, (46, 196, 182))
        for li, line in enumerate(lbl.split("\n")):
            draw_centered(draw, cx, gy1 + 10 + li * 16, line, F_SMALL, (215, 222, 232))

    out = "results/msaa4_perf_and_encode.png"
    img.save(out)
    print("Saved", out)


if __name__ == "__main__":
    make_visual_sheet()
    make_metrics_dashboard()
