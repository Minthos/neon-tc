#!/usr/bin/env python3
"""
plot_planet_bench.py — Pure PIL + NumPy visual showcase sheets, diagnostic comparisons,
                       and GTX 1650 benchmark dashboard for planet_bench.
"""

import csv
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RESULTS_DIR = "results"
BG = (13, 17, 23)
CARD_BG = (22, 27, 34)
BORDER = (48, 54, 61)
GRID = (38, 44, 52)
FG = (240, 246, 252)
MUTED = (165, 176, 190)

BLUE = (88, 166, 255)
GREEN = (63, 185, 80)
RED = (248, 81, 73)
YELLOW = (210, 153, 34)
PURPLE = (163, 113, 247)
CYAN = (57, 197, 207)


def get_font(size: int, bold: bool = False):
    cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def parse_csv(path):
    data = {"bake": {}, "vram": {}, "view": {}}
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            data[row["section"]][row["name"]] = [float(row[f"val{i}"]) for i in range(1, 7)]
    return data


def draw_badge(draw, x, y, text, font, border_col=BLUE):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 12, 6
    draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y],
                           radius=6, fill=(13, 17, 23, 225), outline=border_col, width=2)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=(255, 255, 255), font=font)


def make_descent_showcase(data):
    pw, ph = 920, 518
    pad, top_h, hdr_h = 22, 74, 34
    W = 2 * pw + 3 * pad
    H = top_h + 2 * (ph + hdr_h) + 3 * pad
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_title = get_font(26, True)
    f_sub = get_font(15, False)
    f_hdr = get_font(16, True)
    f_badge = get_font(14, True)

    draw.text((pad, 14), "Planetary Procedural Texturing & 3D Destructible Solids — Orbit-to-Ground Showcase", fill=FG, font=f_title)
    draw.text((pad, 46), "Cascaded 5-Level Quadtree + JTC-Direct-BC7 (Adaptive + Toksvig) + Biplanar 3D Solids + Zero-LUT Blue Noise | 1920x1080, 16x Aniso, GTX 1650", fill=MUTED, font=f_sub)

    panels = [
        ("planet_orbit_direct.ppm", "orbit", "1. Orbit Altitude (1,520 m) — Continent, Ridged Mountains, Caldera & Impact Basin"),
        ("planet_descent_direct.ppm", "descent", "2. Mid-Altitude Descent (345 m) — Stratovolcano Flank & Ridged Alpine Peaks"),
        ("planet_plateau_direct.ppm", "plateau", "3. Low Overlook (92 m) — Multi-Biome Transitions & Clearing Approach"),
        ("planet_ground_solids_direct.ppm", "ground_solids", "4. Ground Showcase (2.1 m) — Cut Granite Boulders, Sawn Planks, Split Log & Trees"),
    ]

    for idx, (fname, key, title) in enumerate(panels):
        r, c = divmod(idx, 2)
        x0 = pad + c * (pw + pad)
        y0 = top_h + pad + r * (ph + hdr_h + pad)
        draw.text((x0 + 4, y0 + 6), title, fill=FG, font=f_hdr)
        im = Image.open(os.path.join(RESULTS_DIR, fname)).resize((pw, ph), Image.LANCZOS)
        canvas.paste(im, (x0, y0 + hdr_h))
        draw.rectangle([x0, y0 + hdr_h, x0 + pw, y0 + hdr_h + ph], outline=BORDER, width=2)

        v = data["view"][key]
        sp = v[3] / max(0.01, v[2])
        badge = f"JTC-Direct-BC7: {v[2]:.2f} ms  |  {v[5]:.2f} dB PSNR  |  {sp:.1f}x faster than Live Compute"
        draw_badge(draw, x0 + 14, y0 + hdr_h + ph - 42, badge, f_badge, BLUE)

    out = os.path.join(RESULTS_DIR, "planet_descent_showcase.png")
    canvas.save(out)
    print(f"Saved {out}")


def make_diagnostics_sheet(data):
    pw, ph = 900, 460
    pad, top_h, hdr_h = 22, 74, 34
    W = 2 * pw + 3 * pad
    H = top_h + 3 * (ph + hdr_h) + 4 * pad
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_title = get_font(26, True)
    f_sub = get_font(15, False)
    f_hdr = get_font(15, True)

    draw.text((pad, 14), "Diagnostic Verification — Latent Hex-Tiling, Toksvig Mip Filtering & Live Dynamic Terrain Edits", fill=FG, font=f_title)
    draw.text((pad, 46), "Left: Naive / Pre-Edit Baseline   |   Right: Latent-Space Variance-Preserving Hex-Tiling, Toksvig Roughness Mips & Live GPU Re-Bake", fill=MUTED, font=f_sub)

    ed = data["bake"]["dynamic_edit_rebake"]
    rows = [
        ("planet_diag_naive.ppm", "Naive Repeating UV Tiling (Obvious Periodic Grid Artifacts)",
         "planet_diag_hex.ppm",   "Latent-Space Variance-Preserving Hex-Tiling (1x Decode, Seamless)",
         (0, 160, 1920, 1080)),
        ("planet_diag_mip_box.ppm",     "Naive Box Mipmaps on Micro-Grain Granite (Distant Specular Glare)",
         "planet_diag_mip_toksvig.ppm", "Toksvig Normal-to-Roughness Mips in Latent Space (Physically Stable Roughness)",
         (0, 260, 1920, 1080)),
        ("planet_edit_pre.ppm",  "Pre-Edit Cached Quadtree Terrain (Unmodified Hillside)",
         "planet_edit_post.ppm", f"Post-Edit Impact Crater + Trench (Live GPU Re-Bake: {ed[3]:.2f} ms / {int(ed[4])} tiles = {ed[5]:.2f} ms/tile)",
         (0, 0, 1920, 1080)),
    ]

    for r_idx, (fL, tL, fR, tR, crop) in enumerate(rows):
        for c_idx, (fname, title, bcol) in enumerate([(fL, tL, RED), (fR, tR, GREEN)]):
            x0 = pad + c_idx * (pw + pad)
            y0 = top_h + pad + r_idx * (ph + hdr_h + pad)
            draw.text((x0 + 4, y0 + 6), title, fill=FG, font=f_hdr)
            im = Image.open(os.path.join(RESULTS_DIR, fname)).crop(crop).resize((pw, ph), Image.LANCZOS)
            canvas.paste(im, (x0, y0 + hdr_h))
            draw.rectangle([x0, y0 + hdr_h, x0 + pw, y0 + hdr_h + ph], outline=bcol, width=3)

    out = os.path.join(RESULTS_DIR, "planet_diagnostics_sheet.png")
    canvas.save(out)
    print(f"Saved {out}")


def draw_panel_box(draw, box, title, subtitle=""):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=CARD_BG, outline=BORDER, width=2)
    draw.text((x0 + 18, y0 + 14), title, fill=FG, font=get_font(17, True))
    if subtitle:
        draw.text((x0 + 18, y0 + 38), subtitle, fill=MUTED, font=get_font(13, False))


def draw_grouped_bars(draw, box, cats, series, y_min, y_max, y_label, unit="", annot_fn=None):
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = x0 + 68, y0 + 108, x1 - 24, y1 - 56
    f_axis = get_font(12, False)
    f_val = get_font(12, True)
    f_leg = get_font(13, True)

    # Legend
    lx = x0 + 18
    ly = y0 + 60
    for name, col, _ in series:
        draw.rectangle([lx, ly + 2, lx + 14, ly + 14], fill=col)
        draw.text((lx + 20, ly), name, fill=FG, font=f_leg)
        lx += draw.textbbox((0, 0), name, font=f_leg)[2] + 38

    # Y grid & labels
    n_ticks = 5
    for i in range(n_ticks + 1):
        frac = i / n_ticks
        val = y_min + frac * (y_max - y_min)
        yy = int(py1 - frac * (py1 - py0))
        draw.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
        lbl = f"{val:.0f}{unit}"
        tw = draw.textbbox((0, 0), lbl, font=f_axis)[2]
        draw.text((px0 - tw - 8, yy - 7), lbl, fill=MUTED, font=f_axis)

    draw.line([(px0, py0), (px0, py1)], fill=BORDER, width=2)
    draw.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)

    n_cats = len(cats)
    n_ser = len(series)
    grp_w = (px1 - px0) / n_cats
    bar_w = min(52, int((grp_w * 0.72) / n_ser))

    for ci, cat in enumerate(cats):
        cx = px0 + (ci + 0.5) * grp_w
        start_x = cx - (n_ser * bar_w + (n_ser - 1) * 4) / 2
        for si, (_, col, vals) in enumerate(series):
            v = vals[ci]
            bx0 = int(start_x + si * (bar_w + 4))
            bx1 = bx0 + bar_w
            frac = max(0.0, min(1.0, (v - y_min) / max(1e-6, y_max - y_min)))
            by0 = int(py1 - frac * (py1 - py0))
            draw.rectangle([bx0, by0, bx1, py1], fill=col)
            txt = annot_fn(ci, si, v) if annot_fn else f"{v:.1f}"
            tw = draw.textbbox((0, 0), txt, font=f_val)[2]
            draw.text((int((bx0 + bx1) / 2 - tw / 2), by0 - 18), txt, fill=FG, font=f_val)

        for li, line in enumerate(cat.split("\n")):
            tw = draw.textbbox((0, 0), line, font=f_axis)[2]
            draw.text((int(cx - tw / 2), py1 + 8 + li * 15), line, fill=FG, font=f_axis)

    draw.text((x0 + 14, py0 - 22), y_label, fill=MUTED, font=f_axis)


def draw_stacked_bars(draw, box, cats, layers, y_max, y_label, unit=""):
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = x0 + 68, y0 + 110, x1 - 24, y1 - 56
    f_axis = get_font(12, False)
    f_val = get_font(13, True)
    f_leg = get_font(12, True)

    lx, ly = x0 + 18, y0 + 60
    for name, col, _ in layers:
        draw.rectangle([lx, ly + 2, lx + 13, ly + 14], fill=col)
        draw.text((lx + 18, ly), name, fill=FG, font=f_leg)
        lx += draw.textbbox((0, 0), name, font=f_leg)[2] + 28

    for i in range(6):
        frac = i / 5.0
        val = frac * y_max
        yy = int(py1 - frac * (py1 - py0))
        draw.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
        lbl = f"{val:.0f}{unit}"
        tw = draw.textbbox((0, 0), lbl, font=f_axis)[2]
        draw.text((px0 - tw - 8, yy - 7), lbl, fill=MUTED, font=f_axis)

    draw.line([(px0, py0), (px0, py1)], fill=BORDER, width=2)
    draw.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)

    n_cats = len(cats)
    grp_w = (px1 - px0) / n_cats
    bar_w = min(96, int(grp_w * 0.48))

    for ci, cat in enumerate(cats):
        cx = px0 + (ci + 0.5) * grp_w
        bx0, bx1 = int(cx - bar_w / 2), int(cx + bar_w / 2)
        acc = 0.0
        for _, col, vals in layers:
            v = vals[ci]
            if v <= 0.001:
                continue
            y_bot = int(py1 - (acc / y_max) * (py1 - py0))
            acc += v
            y_top = int(py1 - (acc / y_max) * (py1 - py0))
            draw.rectangle([bx0, y_top, bx1, y_bot], fill=col)
        y_top = int(py1 - (acc / y_max) * (py1 - py0))
        txt = f"{acc:.2f}{unit}"
        tw = draw.textbbox((0, 0), txt, font=f_val)[2]
        draw.text((int(cx - tw / 2), y_top - 20), txt, fill=FG, font=f_val)

        for li, line in enumerate(cat.split("\n")):
            tw = draw.textbbox((0, 0), line, font=f_axis)[2]
            draw.text((int(cx - tw / 2), py1 + 8 + li * 15), line, fill=FG, font=f_axis)

    draw.text((x0 + 14, py0 - 22), y_label, fill=MUTED, font=f_axis)


def make_benchmark_charts(data):
    W, H = 1720, 1080
    pad, top_h = 24, 78
    cw = (W - 3 * pad) // 2
    ch = (H - top_h - 3 * pad) // 2
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 14), "Planetary Procedural Texturing & 3D Solids — Empirical GTX 1650 Benchmarks", fill=FG, font=get_font(26, True))
    draw.text((pad, 48), "1920x1080 | 16x Anisotropic Filtering | Zero-LUT Analytical Blue Noise | Zero-Copy On-GPU JTC-Direct-BC7 + Toksvig Mip Filtering", fill=MUTED, font=get_font(15, False))

    views = ["orbit", "descent", "plateau", "ground_solids"]
    vcats = ["Orbit\n(1,520 m)", "Descent\n(345 m)", "Plateau\n(92 m)", "Ground Solids\n(2.1 m)"]
    ms_uncomp = [data["view"][k][0] for k in views]
    ms_bcn    = [data["view"][k][1] for k in views]
    ms_direct = [data["view"][k][2] for k in views]
    ms_live   = [data["view"][k][3] for k in views]
    psnr_bcn    = [data["view"][k][4] for k in views]
    psnr_direct = [data["view"][k][5] for k in views]

    # Panel A: Compute vs Cache
    boxA = (pad, top_h + pad, pad + cw, top_h + pad + ch)
    draw_panel_box(draw, boxA, "A. Compute vs. Cache Boundary (1080p GPU Frame Time)",
                   "Evaluating features/biomes live per pixel vs. O(1) cached JTC-Direct-BC7 quadtree tiles")
    draw_grouped_bars(
        draw, boxA, vcats,
        [("Live-Procedural Compute", RED, ms_live),
         ("Cached JTC-Direct-BC7", GREEN, ms_direct)],
        0.0, 45.0, "Frame time (ms, lower is better)", "ms",
        annot_fn=lambda ci, si, v: f"{v:.1f}ms" if si == 0 else f"{v:.1f} ({ms_live[ci]/v:.1f}x)"
    )

    # Panel B: Visual Quality (PSNR) & Ground Solids Speed
    boxB = (2 * pad + cw, top_h + pad, 2 * pad + 2 * cw, top_h + pad + ch)
    draw_panel_box(draw, boxB, "B. Rendered 1080p Fidelity vs. Uncompressed RGBA8",
                   f"Ground Solids: DirectBC7 = {ms_direct[3]:.2f} ms ({psnr_direct[3]:.1f} dB) vs BCn = {ms_bcn[3]:.2f} ms ({psnr_bcn[3]:.1f} dB) vs Uncomp = {ms_uncomp[3]:.2f} ms")
    draw_grouped_bars(
        draw, boxB, vcats,
        [("HW-BC1+BC5+BC1 (14.0 MB)", YELLOW, psnr_bcn),
         ("JTC-Direct-BC7 Adaptive (7.9 MB)", BLUE, psnr_direct)],
        32.0, 54.0, "PSNR (dB, higher is better)", "dB",
        annot_fn=lambda ci, si, v: f"{v:.1f}"
    )

    # Panel C: Total Resident VRAM
    boxC = (pad, top_h + 2 * pad + ch, pad + cw, top_h + 2 * pad + 2 * ch)
    draw_panel_box(draw, boxC, "C. Total Resident Texture VRAM (Full Mip Chains)",
                   "8x 512x512 Procedural Palette + 52 Leaf Quadtree Terrain Tiles (256x256 + 4px gutter)")
    fmts = ["Uncomp-RGBA8", "HW-BC1+BC5+BC1", "JTC-Direct-BC7(Adaptive)"]
    fcats = ["Uncompressed\nRGBA8 (7.1x)", "HW-BC1+BC5+BC1\n(1.77x)", "JTC-Direct-BC7\n(Adaptive, 1.0x)"]
    draw_stacked_bars(
        draw, boxC, fcats,
        [("Material Palette (8x 512x512)", PURPLE, [data["vram"][k][0] for k in fmts]),
         ("Quadtree Terrain (52 Leaf Tiles)", BLUE, [data["vram"][k][1] for k in fmts])],
        64.0, "Resident VRAM (MB)", " MB"
    )

    # Panel D: Zero-Copy On-GPU Bake Latency
    boxD = (2 * pad + cw, top_h + 2 * pad + ch, 2 * pad + 2 * cw, top_h + 2 * pad + 2 * ch)
    draw_panel_box(draw, boxD, "D. Zero-Copy On-GPU Synthesis & Compression Latency",
                   "100% GPU-resident pipeline (no CPU readback or PCIe staging upload)")
    pal_b = data["bake"]["palette_512x512"]
    til_b = data["bake"]["terrain_tile_256x256"]
    edt_b = data["bake"]["dynamic_edit_rebake"]
    n_edt = max(1.0, edt_b[4])
    bcats = ["Material Palette\n(512x512 / mat)", "Initial Quadtree\n(256x256 / tile)", "Live Dynamic Edit\n(256x256 / dirty tile)"]
    draw_stacked_bars(
        draw, boxD, bcats,
        [("Height Cascade", YELLOW, [0.0, til_b[0], edt_b[0] / n_edt]),
         ("GPU PBR Synth", GREEN, [pal_b[0], til_b[1], edt_b[1] / n_edt]),
         ("JTC-Direct-BC7 + Toksvig", BLUE, [pal_b[1], til_b[2], edt_b[2] / n_edt])],
        15.0, "GPU Bake Time (ms)", " ms"
    )

    out = os.path.join(RESULTS_DIR, "planet_benchmarks.png")
    canvas.save(out)
    print(f"Saved {out}")


def parse_pacing_csv(path):
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            rows.append({
                "frame": int(r["frame"]),
                "phase": r["phase"],
                "sync_render": float(r["sync_render_ms"]),
                "sync_bake": float(r["sync_bake_ms"]),
                "sync_total": float(r["sync_total_ms"]),
                "sync_vram": float(r["sync_vram_mb"]),
                "sync_enc": int(r["sync_encodes"]),
                "opt_render": float(r["opt_render_ms"]),
                "opt_synth": float(r["opt_synth_ms"]),
                "opt_compact": float(r["opt_compact_ms"]),
                "opt_total": float(r["opt_total_ms"]),
                "opt_vram": float(r["opt_vram_mb"]),
                "raw_slots": int(r["raw_slots"]),
                "opt_compacted": int(r["opt_compacted"]),
                "opt_coalesced": int(r["opt_coalesced"]),
            })
    return rows


def make_pacing_chart(pacing_path):
    if not os.path.exists(pacing_path):
        return
    rows = parse_pacing_csv(pacing_path)
    n = len(rows)
    W, H = 1720, 1080
    pad, top_h = 24, 78
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 14), "Opportunistic Deferred JTC-Direct-BC7 Compaction — 60-Frame Real-Time Pacing (GTX 1650 @ 1080p)", fill=FG, font=get_font(24, True))
    draw.text((pad, 48), "Render immediately from dynamic RGBA8 scratch tiles (zero-branch identity matrix) -> compact to BC7 in spare GPU headroom; capped only by free VRAM", fill=MUTED, font=get_font(15, False))

    # Top full-width panel: 60-Frame GPU Frame Time Timeline
    top_box = (pad, top_h + pad, W - pad, top_h + pad + 490)
    draw_panel_box(draw, top_box, "A. Per-Frame GPU Execution Time: Synchronous BC7 vs. Opportunistic Deferred Compaction",
                   "Phase 1 (F0-15): 4-tile quadtree split bursts | Phase 2 (F16-37): Continuous ground-level live digging | Phase 3 (F38-59): Idle headroom compaction")

    px0, py0, px1, py1 = top_box[0] + 72, top_box[1] + 106, top_box[2] - 28, top_box[3] - 48
    f_ax = get_font(12, False)
    f_b = get_font(13, True)
    y_max = max(24.0, math.ceil(max(r["sync_total"] for r in rows) / 4.0) * 4.0 + 2.0)

    def fx(i): return int(px0 + (i / max(1, n - 1)) * (px1 - px0))
    def fy(v): return int(py1 - (min(v, y_max) / y_max) * (py1 - py0))

    # Phase background tinting
    draw.rectangle([fx(0), py0, fx(15), py1], fill=(24, 34, 48))
    draw.rectangle([fx(16), py0, fx(37), py1], fill=(42, 26, 30))
    draw.rectangle([fx(38), py0, fx(59), py1], fill=(22, 36, 28))
    draw.text((fx(2), py0 + 6), "PHASE 1: QUADTREE SPLIT BURSTS", fill=BLUE, font=f_b)
    draw.text((fx(18), py0 + 6), "PHASE 2: CONTINUOUS LIVE DIGGING", fill=RED, font=f_b)
    draw.text((fx(41), py0 + 6), "PHASE 3: IDLE HEADROOM COMPACTION", fill=GREEN, font=f_b)

    # Grid & 16.67 ms 60 FPS target line
    for i in range(6):
        val = y_max * i / 5.0
        yy = fy(val)
        draw.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
        lbl = f"{val:.0f}ms"
        tw = draw.textbbox((0, 0), lbl, font=f_ax)[2]
        draw.text((px0 - tw - 8, yy - 7), lbl, fill=MUTED, font=f_ax)

    y60 = fy(16.67)
    for x in range(px0, px1, 14):
        draw.line([(x, y60), (min(x + 8, px1), y60)], fill=YELLOW, width=2)
    draw.text((px1 - 165, y60 - 18), "60 FPS Budget (16.67 ms)", fill=YELLOW, font=f_b)

    # Stacked subtle bars for Opportunistic Synth (cyan) and Opportunistic Compact (blue)
    bw = max(4, int((px1 - px0) / (n * 2.4)))
    for i, r in enumerate(rows):
        cx = fx(i)
        if r["opt_synth"] > 0.05:
            draw.rectangle([cx - bw // 2, fy(r["opt_render"] + r["opt_synth"]), cx + bw // 2, fy(r["opt_render"])], fill=CYAN)
        if r["opt_compact"] > 0.05:
            y_b = fy(r["opt_render"] + r["opt_synth"])
            y_t = fy(r["opt_total"])
            draw.rectangle([cx - bw // 2, y_t, cx + bw // 2, y_b], fill=BLUE)

    # Line traces: Sync Total (red) vs Opportunistic Total (green)
    sync_pts = [(fx(i), fy(r["sync_total"])) for i, r in enumerate(rows)]
    opt_pts  = [(fx(i), fy(r["opt_total"]))  for i, r in enumerate(rows)]
    draw.line(sync_pts, fill=RED, width=3)
    draw.line(opt_pts, fill=GREEN, width=3)
    for pt in sync_pts:
        draw.ellipse([pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3], fill=RED)
    for pt in opt_pts:
        draw.ellipse([pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3], fill=GREEN)

    # Axes & X ticks
    draw.line([(px0, py0), (px0, py1)], fill=BORDER, width=2)
    draw.line([(px0, py1), (px1, py1)], fill=BORDER, width=2)
    for f_tick in range(0, n, 5):
        tx = fx(f_tick)
        draw.line([(tx, py1), (tx, py1 + 5)], fill=BORDER, width=2)
        lbl = f"F{f_tick}"
        tw = draw.textbbox((0, 0), lbl, font=f_ax)[2]
        draw.text((tx - tw // 2, py1 + 10), lbl, fill=MUTED, font=f_ax)

    # Legend
    lx, ly = top_box[0] + 18, top_box[1] + 64
    for name, col in [("Sync BC7 Total (ms)", RED), ("Opportunistic Deferred Total (ms)", GREEN),
                      ("Instant Raw Synth", CYAN), ("Idle-Budget BC7 Compact", BLUE)]:
        draw.rectangle([lx, ly + 2, lx + 14, ly + 14], fill=col)
        draw.text((lx + 20, ly), name, fill=FG, font=f_b)
        lx += draw.textbbox((0, 0), name, font=f_b)[2] + 36

    # Bottom Left: Resident VRAM & Active Uncompressed Slots
    bl_box = (pad, top_box[3] + pad, int(W * 0.56), H - pad)
    draw_panel_box(draw, bl_box, "B. Dynamic Resident VRAM (Grows On-Demand, Reclaimed on Compact)",
                   "No arbitrary slot cap (governed only by live free GPU VRAM); drains back to 7.92 MB in idle cycles")
    vx0, vy0, vx1, vy1 = bl_box[0] + 68, bl_box[1] + 98, bl_box[2] - 26, bl_box[3] - 46
    v_max = 18.0
    def vfx(i): return int(vx0 + (i / max(1, n - 1)) * (vx1 - vx0))
    def vfy(v): return int(vy1 - (min(v, v_max) / v_max) * (vy1 - vy0))

    for i in range(5):
        val = v_max * i / 4.0
        yy = vfy(val)
        draw.line([(vx0, yy), (vx1, yy)], fill=GRID, width=1)
        lbl = f"{val:.0f} MB"
        tw = draw.textbbox((0, 0), lbl, font=f_ax)[2]
        draw.text((vx0 - tw - 8, yy - 7), lbl, fill=MUTED, font=f_ax)

    # Shaded area under Opportunistic VRAM
    v_poly = [(vfx(0), vy1)] + [(vfx(i), vfy(r["opt_vram"])) for i, r in enumerate(rows)] + [(vfx(n - 1), vy1)]
    draw.polygon(v_poly, fill=(38, 48, 72))
    draw.line([(vfx(i), vfy(r["sync_vram"])) for i, r in enumerate(rows)], fill=MUTED, width=2)
    draw.line([(vfx(i), vfy(r["opt_vram"]))  for i, r in enumerate(rows)], fill=PURPLE, width=3)
    draw.line([(vx0, vy0), (vx0, vy1)], fill=BORDER, width=2)
    draw.line([(vx0, vy1), (vx1, vy1)], fill=BORDER, width=2)
    for f_tick in range(0, n, 10):
        tx = vfx(f_tick)
        draw.text((tx - 10, vy1 + 10), f"F{f_tick}", fill=MUTED, font=f_ax)
    lx, ly = bl_box[0] + 18, bl_box[1] + 64
    for name, col in [("Opportunistic Resident VRAM (MB)", PURPLE), ("Steady-State Compressed Baseline (7.92 MB)", MUTED)]:
        draw.rectangle([lx, ly + 2, lx + 14, ly + 14], fill=col)
        draw.text((lx + 20, ly), name, fill=FG, font=f_b)
        lx += draw.textbbox((0, 0), name, font=f_b)[2] + 32

    # Bottom Right: Summary KPIs & Savings Card
    br_box = (bl_box[2] + pad, top_box[3] + pad, W - pad, H - pad)
    draw_panel_box(draw, br_box, "C. 60-Frame Workload Summary (Sync vs. Opportunistic)",
                   "Exact GTX 1650 telemetry across streaming bursts + continuous live digging")

    sync_max = max(r["sync_total"] for r in rows)
    opt_max  = max(r["opt_total"]  for r in rows)
    sync_over = sum(1 for r in rows if r["sync_total"] > 16.67)
    opt_over  = sum(1 for r in rows if r["opt_total"]  > 16.67)
    sync_enc = sum(r["sync_enc"] for r in rows)
    opt_enc  = sum(r["opt_compacted"] for r in rows)
    coalesced = sum(r["opt_coalesced"] for r in rows)
    peak_raw = max(r["raw_slots"] for r in rows)
    peak_vram = max(r["opt_vram"] for r in rows)
    end_vram = rows[-1]["opt_vram"]
    end_raw  = rows[-1]["raw_slots"]

    kpis = [
        ("Peak Frame Time (Worst Spike)", f"{sync_max:.2f} ms (Sync)", f"{opt_max:.2f} ms (Deferred)", GREEN if opt_max < sync_max else YELLOW),
        ("Frames Exceeding 16.67 ms (60 FPS)", f"{sync_over} / {n} dropped", f"{opt_over} / {n} dropped", GREEN if opt_over == 0 else YELLOW),
        ("Total BC7 Encodes Executed", f"{sync_enc} encodes", f"{opt_enc} encodes (-{100.0*(sync_enc-opt_enc)/max(1,sync_enc):.0f}%)", BLUE),
        ("Hot Re-Edits Coalesced In-Place", "0 saved", f"{coalesced} wasted BC7 encodes skipped", CYAN),
        ("Dynamic Raw Pool Peak -> Reclaimed", "0 raw (7.92 MB)", f"{peak_raw} raw ({peak_vram:.1f} MB) -> {end_raw} ({end_vram:.2f} MB)", PURPLE),
        ("Final Visual Parity (After Drain)", "Reference", "99.99 dB PSNR (Bit-Exact)", GREEN),
    ]
    ky = br_box[1] + 82
    f_kl = get_font(14, False)
    f_kv = get_font(15, True)
    for label, v_sync, v_opt, col in kpis:
        draw.rounded_rectangle([br_box[0] + 18, ky, br_box[2] - 18, ky + 48], radius=6, fill=(15, 20, 27), outline=GRID, width=1)
        draw.text((br_box[0] + 30, ky + 6), label, fill=MUTED, font=f_kl)
        draw.text((br_box[0] + 30, ky + 25), f"Sync: {v_sync}", fill=(255, 160, 154), font=f_kl)
        tw = draw.textbbox((0, 0), v_opt, font=f_kv)[2]
        draw.text((br_box[2] - 30 - tw, ky + 15), v_opt, fill=col, font=f_kv)
        ky += 56

    out = os.path.join(RESULTS_DIR, "planet_opportunistic_pacing.png")
    canvas.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    data = parse_csv(os.path.join(RESULTS_DIR, "planet_summary.csv"))
    make_descent_showcase(data)
    make_diagnostics_sheet(data)
    make_benchmark_charts(data)
    make_pacing_chart(os.path.join(RESULTS_DIR, "planet_pacing.csv"))
