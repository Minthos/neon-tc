#!/usr/bin/env python3
import csv
import math
import os
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.makedirs("results", exist_ok=True)

def load_font(size):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def load_font_reg(size):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

F_TITLE = load_font(22)
F_SUB = load_font(16)
F_LBL = load_font_reg(13)
F_SM = load_font_reg(11)
F_BOLD_SM = load_font(12)

BG = (18, 20, 26)
PANEL = (26, 30, 38)
GRID = (48, 54, 68)
AXIS = (140, 148, 165)
TEXT = (232, 236, 244)
MUTED = (165, 173, 190)

COLORS = {
    "JTC-8ch":          (78, 205, 196),   # bright teal
    "JTC-6ch":          (102, 166, 255),  # sky blue
    "JTC-4ch":          (255, 190, 85),   # amber
    "Abl-NoKLT":        (196, 130, 255),  # lavender
    "Abl-NoLaplacian":  (255, 112, 135),  # coral
    "Abl-FixedRate4ch": (150, 160, 175),  # slate
    "BC1+BC5+BC1":      (255, 92, 92),    # red
    "BC4x8_HQ":         (125, 225, 125),  # green
}

LABELS = {
    "JTC-8ch":          "JTC-8ch (Full KLT + Lapl + VR)",
    "JTC-6ch":          "JTC-6ch (6-ch KLT + Lapl + VR)",
    "JTC-4ch":          "JTC-4ch (4-ch KLT + Lapl + VR)",
    "Abl-NoKLT":        "Ablation: No KLT (8 indep ch)",
    "Abl-NoLaplacian":  "Ablation: No Laplacian Mips",
    "Abl-FixedRate4ch": "Ablation: Fixed-Rate Top-K (4ch)",
    "BC1+BC5+BC1":      "HW BC1+BC5+BC1 (21.3 bpp)",
    "BC4x8_HQ":         "HW BC4x8 HQ (~BC7, 42.7 bpp)",
}

# ---------------------------------------------------------------------------
# 1. Plot Rate-Distortion & Ablation Curves (2x2 across 4 materials)
# ---------------------------------------------------------------------------
rd_data = defaultdict(lambda: defaultdict(list))
with open("results/rd_curves.csv") as f:
    for row in csv.DictReader(f):
        rd_data[row["material"]][row["method"]].append({
            "bpp": float(row["total_bpp"]),
            "lit_psnr": float(row["lit_pbr_psnr"]),
            "all_psnr": float(row["all_psnr"]),
            "alb_psnr": float(row["albedo_psnr"]),
            "nrm_deg": float(row["normal_deg_mean"]),
        })

def make_rd_chart():
    W, H = 1480, 960
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((32, 20), "JTC Rate-Distortion & Ablation Study (8-Channel Procedural PBR + Full Mip Chain)", fill=TEXT, font=F_TITLE)
    draw.text((32, 50), "Total bits per mip-0 pixel (payload + block directory + mip>=3 base + header) vs. GGX Lit PBR PSNR (dB) — higher & further left is better", fill=MUTED, font=F_LBL)

    # Legend bar
    lx, ly = 32, 80
    legend_order = ["JTC-8ch", "JTC-6ch", "JTC-4ch", "Abl-NoKLT", "Abl-NoLaplacian", "Abl-FixedRate4ch", "BC1+BC5+BC1", "BC4x8_HQ"]
    for i, m in enumerate(legend_order):
        col = COLORS[m]
        x = lx + (i % 4) * 355
        y = ly + (i // 4) * 24
        if m.startswith("BC"):
            draw.line([(x, y + 7), (x + 22, y + 7)], fill=col, width=2)
            draw.ellipse([x + 7, y + 3, x + 15, y + 11], fill=col)
        else:
            draw.line([(x, y + 7), (x + 22, y + 7)], fill=col, width=3)
            draw.ellipse([x + 8, y + 4, x + 14, y + 10], fill=col)
        draw.text((x + 30, y), LABELS[m], fill=TEXT, font=F_SM)

    mats = ["brick_wall", "metal_panel", "mossy_rock", "wood_planks"]
    mat_titles = {
        "brick_wall": "Brick Wall (sharp mortar + grain)",
        "metal_panel": "Brushed Metal Panel (paint/rust/stripes/metalness)",
        "mossy_rock": "Mossy Cobblestone (multi-scale fBm + deep normals)",
        "wood_planks": "Wood Planks (anisotropic wood grain + knots)",
    }

    pw, ph = 685, 375
    for idx, mat in enumerate(mats):
        col_i = idx % 2
        row_i = idx // 2
        px0 = 32 + col_i * (pw + 46)
        py0 = 142 + row_i * (ph + 36)
        draw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=10, fill=PANEL, outline=GRID, width=1)
        draw.text((px0 + 18, py0 + 12), mat_titles[mat], fill=TEXT, font=F_SUB)

        # Plot area
        gx0, gy0 = px0 + 62, py0 + 44
        gx1, gy1 = px0 + pw - 24, py0 + ph - 44

        # X range: 0..14 bpp (with HW BCn reference lines annotated)
        x_min, x_max = 0.0, 14.0
        y_min = 24.0 if mat == "metal_panel" else 30.0
        y_max = 56.0 if mat == "wood_planks" else 52.0

        def map_x(v): return gx0 + (min(max(v, x_min), x_max) - x_min) / (x_max - x_min) * (gx1 - gx0)
        def map_y(v): return gy1 - (min(max(v, y_min), y_max) - y_min) / (y_max - y_min) * (gy1 - gy0)

        # Grid lines
        for xv in range(0, 15, 2):
            xx = map_x(xv)
            draw.line([(xx, gy0), (xx, gy1)], fill=GRID, width=1)
            draw.text((xx - 6, gy1 + 6), f"{xv}", fill=MUTED, font=F_SM)
        step_y = 4
        for yv in range(int(y_min), int(y_max) + 1, step_y):
            yy = map_y(yv)
            draw.line([(gx0, yy), (gx1, yy)], fill=GRID, width=1)
            draw.text((px0 + 16, yy - 6), f"{yv} dB", fill=MUTED, font=F_SM)

        draw.line([(gx0, gy1), (gx1, gy1)], fill=AXIS, width=2)
        draw.line([(gx0, gy0), (gx0, gy1)], fill=AXIS, width=2)
        draw.text(((gx0 + gx1) // 2 - 80, py0 + ph - 20), "Total bpp (8 ch + full mip chain)", fill=MUTED, font=F_SM)

        # Draw horizontal dashed reference lines for HW BC1+BC5+BC1 (21.3 bpp) and BC4x8 HQ (42.7 bpp)
        for bc_m in ["BC1+BC5+BC1", "BC4x8_HQ"]:
            pts = rd_data[mat][bc_m]
            if not pts:
                continue
            psnr = pts[0]["lit_psnr"]
            bpp = pts[0]["bpp"]
            yy = map_y(psnr)
            col = COLORS[bc_m]
            for sx in range(int(gx0), int(gx1), 12):
                draw.line([(sx, yy), (min(sx + 6, gx1), yy)], fill=col, width=2)
            tag = f"{bc_m.replace('_HQ',' HQ')} @ {bpp:.1f} bpp ({psnr:.1f} dB)"
            draw.text((gx1 - 245, yy - 15 if bc_m == "BC4x8_HQ" else yy + 3), tag, fill=col, font=F_BOLD_SM)

        # Draw JTC & ablation curves
        for m in ["Abl-FixedRate4ch", "Abl-NoLaplacian", "Abl-NoKLT", "JTC-4ch", "JTC-6ch", "JTC-8ch"]:
            pts = sorted(rd_data[mat][m], key=lambda d: d["bpp"])
            col = COLORS[m]
            w = 3 if m.startswith("JTC") else 2
            coords = [(map_x(p["bpp"]), map_y(p["lit_psnr"])) for p in pts if p["bpp"] <= x_max + 0.5]
            for i in range(len(coords) - 1):
                draw.line([coords[i], coords[i + 1]], fill=col, width=w)
            for cx, cy in coords:
                r = 4 if m == "JTC-8ch" else 3
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)

    img.save("results/rd_and_ablation.png")
    print("Saved results/rd_and_ablation.png")

make_rd_chart()

# ---------------------------------------------------------------------------
# 2. Plot Real GPU Timing Charts (GTX 1650 dGPU vs AMD Renoir iGPU)
# ---------------------------------------------------------------------------
gpu_rows = []
with open("results/gpu_bench.csv") as f:
    for row in csv.DictReader(f):
        gpu_rows.append(row)

def make_gpu_chart():
    W, H = 1480, 920
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((32, 20), "Real Vulkan GPU Compute Benchmark: GTX 1650 (dGPU) vs. AMD Radeon Renoir (iGPU)", fill=TEXT, font=F_TITLE)
    draw.text((32, 50), "Measured with VK_QUERY_TYPE_TIMESTAMP (median of 15-25 runs after warmup, real 8-ch procedural PBR textures)", fill=MUTED, font=F_LBL)

    # Identify GTX and AMD rows
    gtx = next((r for r in gpu_rows if "NVIDIA" in r["device"] or "GTX" in r["device"]), gpu_rows[0])
    amd = next((r for r in gpu_rows if "AMD" in r["device"] or "Radeon" in r["device"]), gpu_rows[-1])

    C_GTX = (78, 205, 196)
    C_AMD = (255, 165, 92)

    # Legend
    draw.rectangle([32, 82, 50, 96], fill=C_GTX)
    draw.text((58, 80), f"{gtx['device']} (Discrete GPU)", fill=TEXT, font=F_BOLD_SM)
    draw.rectangle([390, 82, 408, 96], fill=C_AMD)
    draw.text((416, 80), f"{amd['device']} (Integrated GPU)", fill=TEXT, font=F_BOLD_SM)

    def draw_bar_panel(x0, y0, pw, ph, title, subtitle, items, max_val, unit="ms"):
        draw.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=10, fill=PANEL, outline=GRID, width=1)
        draw.text((x0 + 18, y0 + 12), title, fill=TEXT, font=F_SUB)
        draw.text((x0 + 18, y0 + 34), subtitle, fill=MUTED, font=F_SM)

        lbl_w = 245
        bx0 = x0 + lbl_w
        bx1 = x0 + pw - 78
        by0 = y0 + 62
        row_h = (ph - 80) / max(1, len(items))

        # Vertical grid
        for t in range(5):
            gv = max_val * t / 4.0
            gx = bx0 + (bx1 - bx0) * t / 4.0
            draw.line([(gx, by0 - 4), (gx, y0 + ph - 18)], fill=GRID, width=1)
            draw.text((gx - 12, y0 + ph - 16), f"{gv:.1f}", fill=MUTED, font=F_SM)

        for idx, (label, v_gtx, v_amd) in enumerate(items):
            cy = by0 + idx * row_h + row_h * 0.5
            draw.text((x0 + 16, cy - 8), label, fill=TEXT, font=F_SM)

            bh = max(7, min(13, int(row_h * 0.32)))
            # GTX bar
            w1 = min(1.0, v_gtx / max_val) * (bx1 - bx0)
            draw.rectangle([bx0, cy - bh - 1, bx0 + max(2, w1), cy - 1], fill=C_GTX)
            draw.text((bx0 + w1 + 6, cy - bh - 2), f"{v_gtx:.2f} {unit}", fill=C_GTX, font=F_SM)

            # AMD bar
            w2 = min(1.0, v_amd / max_val) * (bx1 - bx0)
            draw.rectangle([bx0, cy + 1, bx0 + max(2, w2), cy + bh + 1], fill=C_AMD)
            draw.text((bx0 + w2 + 6, cy + 1), f"{v_amd:.2f} {unit}", fill=C_AMD, font=F_SM)

    # Panel A: In-Game Procedural Encode Breakdown (1024x1024 & 2048x2048)
    enc_items = [
        ("Covariance Reduce (8x8)", float(gtx["enc_cov_ms"]), float(amd["enc_cov_ms"])),
        ("KLT Project (8ch -> 4ch)", float(gtx["enc_klt_ms"]), float(amd["enc_klt_ms"])),
        ("Mip Pyramid Build (0..3)", float(gtx["enc_mip_ms"]), float(amd["enc_mip_ms"])),
        ("DCT+VR Pack Mip 2+1+0", float(gtx["enc_m2_ms"]) + float(gtx["enc_m1_ms"]) + float(gtx["enc_m0_ms"]),
                                  float(amd["enc_m2_ms"]) + float(amd["enc_m1_ms"]) + float(amd["enc_m0_ms"])),
        ("TOTAL 1024x1024 (+mips)", float(gtx["enc_total_1k_ms"]), float(amd["enc_total_1k_ms"])),
        ("TOTAL 2048x2048 (+mips)", float(gtx["enc_total_2k_ms"]), float(amd["enc_total_2k_ms"])),
    ]
    draw_bar_panel(32, 114, 690, 370,
                   "A. In-Game Procedural GPU Encode",
                   "Full 8-ch PBR -> KLT -> Closed-Loop Laplacian -> 8x8 DCT + Variable-Rate Rice",
                   enc_items, 18.0)

    # Panel B: Compute Pass 1 Variable-Rate Block Decode
    dec_items = [
        ("256 blks (LRU steady ~1.5%)", float(gtx["dec_256_ms"]), float(amd["dec_256_ms"])),
        ("1024 blks (Heavy pan ~6%)", float(gtx["dec_1024_ms"]), float(amd["dec_1024_ms"])),
        ("4096 blks (Scratch 25% of 1K)", float(gtx["dec_4096_ms"]), float(amd["dec_4096_ms"])),
        ("16384 blks (Full 1024x1024)", float(gtx["dec_16384_ms"]), float(amd["dec_16384_ms"])),
        ("65536 blks (Full 2048x2048)", float(gtx["dec_65536_ms"]), float(amd["dec_65536_ms"])),
    ]
    draw_bar_panel(756, 114, 692, 370,
                   "B. Pass 1: Variable-Rate Block Decode -> Latent Pool",
                   "Visibility-buffer active block list (loop-free findLSB Rice + separable 8x8 IDCT)",
                   dec_items, 3.6)

    # Panel C: 1920x1080 Filtering + GGX Shading Comparison (log/clipped scale or clean full width)
    shade_items = [
        ("HW TMU 16x: 1x 4ch Latent + KLT", float(gtx["hw_latent16x_ms"]), float(amd["hw_latent16x_ms"])),
        ("HW TMU 16x: 3x BC1+BC5+BC1", float(gtx["hw_bcn16x_ms"]), float(amd["hw_bcn16x_ms"])),
        ("HW TMU 16x: 3x RGBA8/RG8", float(gtx["hw_rgba8_16x_ms"]), float(amd["hw_rgba8_16x_ms"])),
        ("Compute Borderless Aniso 4x", float(gtx["comp_aniso4_ms"]), float(amd["comp_aniso4_ms"])),
        ("Compute Borderless Aniso 8x", float(gtx["comp_aniso8_ms"]), float(amd["comp_aniso8_ms"])),
        ("Compute Borderless Aniso 16x", float(gtx["comp_aniso16_ms"]), float(amd["comp_aniso16_ms"])),
        ("Direct Frag DCT (1-tap stoch.)", float(gtx["frag_1tap_ms"]), float(amd["frag_1tap_ms"])),
        ("Direct Frag DCT (4-tap bilinear)", float(gtx["frag_4tap_ms"]), float(amd["frag_4tap_ms"])),
    ]
    draw_bar_panel(32, 506, 1416, 390,
                   "C. 1920x1080 (2.07M px) Grazed-Plane Filtering + GGX PBR Shading Comparison",
                   "Note: Direct Frag 4-tap reaches 14.36 ms (GTX 1650) / 40.62 ms (Renoir, bar clipped at 16 ms) — lower is better",
                   shade_items, 16.0)

    img.save("results/gpu_timings.png")
    print("Saved results/gpu_timings.png")

make_gpu_chart()

# ---------------------------------------------------------------------------
# 3. Visual Side-by-Side Comparison Sheet (Brick Wall & Metal Panel + 1080p Grazed Plane)
# ---------------------------------------------------------------------------
def make_visual_sheet():
    # Crop a rich 320x320 region from brick_wall & metal_panel (1024x1024)
    crop_box = (128, 128, 128 + 320, 128 + 320)
    tile = 256
    pad = 10
    cols = 4 # Ref, JTC-8ch, JTC-4ch, BC1+BC5+BC1
    rows_per_mat = 3 # Lit PBR, Albedo, Normal

    W = 32 + cols * (tile + pad) + 220
    H = 90 + (rows_per_mat * 2) * (tile + pad) + 60 + 360
    sheet = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(sheet)

    draw.text((28, 18), "Visual Quality Comparison: Reference vs. JTC-8ch vs. JTC-4ch vs. HW BC1+BC5+BC1", fill=TEXT, font=F_TITLE)
    draw.text((28, 48), "Zoomed 320x320 crops from 1024x1024 procedural PBR materials (all bitrates include full mip chain)", fill=MUTED, font=F_LBL)

    col_headers = [
        ("Reference (Uncompressed)", "96.0 bpp (+mip)"),
        ("JTC-8ch (q=0.04)", "~5.5 bpp (+mip)"),
        ("JTC-4ch (q=0.04)", "~4.4 bpp (+mip)"),
        ("HW BC1+BC5+BC1", "21.3 bpp (+mip)"),
    ]
    variants = ["ref", "jtc8", "jtc4", "bcn"]
    ch_types = [("lit", "GGX Lit PBR"), ("albedo", "Albedo (sRGB)"), ("normal", "Normal Map")]

    y_cursor = 88
    for mat_idx, (mat, mat_lbl) in enumerate([("brick_wall", "Brick Wall"), ("metal_panel", "Metal Panel")]):
        for ci, (h1, h2) in enumerate(col_headers):
            x = 180 + ci * (tile + pad)
            if mat_idx == 0:
                draw.text((x, y_cursor - 14), h1, fill=TEXT, font=F_BOLD_SM)
                draw.text((x, y_cursor + 2), h2, fill=MUTED, font=F_SM)
        if mat_idx == 0:
            y_cursor += 24
        else:
            y_cursor += 14

        for ri, (ckey, clbl) in enumerate(ch_types):
            draw.text((28, y_cursor + tile // 2 - 14), mat_lbl, fill=TEXT, font=F_BOLD_SM)
            draw.text((28, y_cursor + tile // 2 + 4), clbl, fill=MUTED, font=F_SM)
            for ci, var in enumerate(variants):
                path = f"results/{mat}_{var}_{ckey}.ppm"
                im = Image.open(path).crop(crop_box).resize((tile, tile), Image.Resampling.NEAREST)
                x = 180 + ci * (tile + pad)
                sheet.paste(im, (x, y_cursor))
                draw.rectangle([x, y_cursor, x + tile - 1, y_cursor + tile - 1], outline=GRID, width=1)
            y_cursor += tile + pad

    # Bottom panel: 1920x1080 grazed plane split comparison (JTC Borderless Compute Aniso 16x vs HW RGBA8 Aniso 16x)
    y_cursor += 16
    draw.text((28, y_cursor), "1920x1080 Grazed Perspective Plane Render: Left = JTC Compute Borderless Aniso 16x (4.42 bpp) | Right = HW RGBA8 Aniso 16x (85 bpp)", fill=TEXT, font=F_SUB)
    y_cursor += 28
    p_jtc = Image.open("results/plane_jtc_aniso16.ppm")
    p_hw = Image.open("results/plane_hw_rgba8_aniso16.ppm")
    pw_disp = cols * tile + (cols - 1) * pad
    ph_disp = 310
    p_jtc_s = p_jtc.resize((pw_disp, ph_disp), Image.Resampling.LANCZOS)
    p_hw_s = p_hw.resize((pw_disp, ph_disp), Image.Resampling.LANCZOS)
    split = Image.new("RGB", (pw_disp, ph_disp))
    mid = pw_disp // 2
    split.paste(p_jtc_s.crop((0, 0, mid, ph_disp)), (0, 0))
    split.paste(p_hw_s.crop((mid, 0, pw_disp, ph_disp)), (mid, 0))
    sheet.paste(split, (180, y_cursor))
    draw.line([(180 + mid, y_cursor), (180 + mid, y_cursor + ph_disp)], fill=(255, 220, 80), width=3)
    draw.text((192, y_cursor + 10), "JTC Compute Borderless Aniso 16x", fill=(255, 220, 80), font=F_BOLD_SM)
    draw.text((180 + mid + 14, y_cursor + 10), "HW TMU RGBA8 Aniso 16x", fill=(255, 220, 80), font=F_BOLD_SM)

    sheet.save("results/visual_comparison.png")
    print("Saved results/visual_comparison.png")

make_visual_sheet()
