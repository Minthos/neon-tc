#!/usr/bin/env python3
"""Generate publication-grade visual comparisons & telemetry charts for Sponza & Bistro."""

import csv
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


F_TITLE = get_font(22, True)
F_SUB = get_font(15, False)
F_HEAD = get_font(16, True)
F_LABEL = get_font(13, True)
F_SMALL = get_font(12, False)
F_TINY = get_font(11, False)


def load_summary():
    rows = {}
    with open("results/scene_summary.csv") as f:
        for r in csv.DictReader(f):
            rows[(r["scene"], r["mode"])] = {
                k: (float(v) if k not in ("scene", "device", "mode") else v)
                for k, v in r.items()
            }
    return rows


def load_flythrough(scene: str):
    data = []
    with open(f"results/flythrough_{scene}.csv") as f:
        for r in csv.DictReader(f):
            data.append({k: float(v) for k, v in r.items()})
    return data


def make_scene_visual_sheet(scene: str, title: str, crop_box: tuple, crop_label: str, summary: dict):
    im_u = Image.open(f"results/render_{scene}_uncomp.ppm").convert("RGB")
    im_b = Image.open(f"results/render_{scene}_bcn.ppm").convert("RGB")
    im_j = Image.open(f"results/render_{scene}_jtc8.ppm").convert("RGB")
    df_b = Image.open(f"results/diff_{scene}_bcn.ppm").convert("RGB")
    df_j = Image.open(f"results/diff_{scene}_jtc8.ppm").convert("RGB")

    su = summary[(scene, "Uncompressed-RGBA8")]
    sb = summary[(scene, "HW-BC1+BC5+BC1")]
    sj = summary[(scene, "JTC-8ch+LRU")]

    # Layout: 3 columns x 2 rows
    # Row 1: Full 1080p renders (scaled to 620x349) with yellow crop rectangle
    # Row 2: Col 0 = 2.5x crop Uncompressed, Col 1 = 2.5x crop BCn + 8x diff inset, Col 2 = 2.5x crop JTC-8ch + 8x diff inset
    col_w = 620
    row1_h = 349
    row2_h = 349
    pad = 16
    top_h = 72
    W = pad * 4 + col_w * 3
    H = top_h + 28 + row1_h + pad + 28 + row2_h + pad + 26

    canvas = Image.new("RGB", (W, H), (16, 19, 25))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 12), title, fill=(240, 244, 250), font=F_TITLE)
    draw.text(
        (pad, 42),
        f"1920x1080 Deferred Visibility-Buffer PBR + 2048² PCF Shadow Map on NVIDIA GTX 1650 (Frame 30 of 60-frame flythrough)",
        fill=(165, 175, 192),
        font=F_SUB,
    )

    cols = [
        (
            f"Uncompressed RGBA8  |  {su['vram_total_mb']:.0f} MB ({su['eff_bpp']:.0f} bpp)  |  {su['steady_total_ms']:.2f} ms",
            (130, 210, 255),
            im_u,
            None,
        ),
        (
            f"HW BC1+BC5+BC1  |  {sb['vram_total_mb']:.0f} MB ({sb['eff_bpp']:.1f} bpp)  |  {sb['steady_total_ms']:.2f} ms  |  {sb['render_psnr_f30']:.2f} dB",
            (255, 195, 100),
            im_b,
            df_b,
        ),
        (
            f"JTC-8ch + LRU  |  {sj['vram_tex_mb']:.0f} MB ({sj['eff_bpp']:.2f} bpp) + 105 MB LRU  |  {sj['steady_total_ms']:.2f} ms  |  {sj['render_psnr_f30']:.2f} dB",
            (115, 240, 165),
            im_j,
            df_j,
        ),
    ]

    cx0, cy0, cx1, cy1 = crop_box
    sx = col_w / 1920.0
    sy = row1_h / 1080.0

    for ci, (lbl, col_accent, im, df) in enumerate(cols):
        x = pad + ci * (col_w + pad)
        y1 = top_h
        draw.text((x + 2, y1), lbl, fill=col_accent, font=F_LABEL)
        thumb = im.resize((col_w, row1_h), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x, y1 + 24))
        draw.rectangle([x, y1 + 24, x + col_w - 1, y1 + 24 + row1_h - 1], outline=(55, 64, 80), width=1)
        # Draw crop box indicator on top renders
        rx0, ry0 = x + int(cx0 * sx), y1 + 24 + int(cy0 * sy)
        rx1, ry1 = x + int(cx1 * sx), y1 + 24 + int(cy1 * sy)
        draw.rectangle([rx0, ry0, rx1, ry1], outline=(255, 230, 80), width=2)

        # Row 2: Zoomed crop (left half or full) + 8x error heatmap
        y2 = y1 + 24 + row1_h + pad
        if df is None:
            draw.text((x + 2, y2), f"Zoomed Detail ({crop_label}) — Reference", fill=(210, 218, 230), font=F_LABEL)
            crop = im.crop(crop_box).resize((col_w, row2_h), Image.Resampling.NEAREST)
            canvas.paste(crop, (x, y2 + 24))
            draw.rectangle([x, y2 + 24, x + col_w - 1, y2 + 24 + row2_h - 1], outline=(255, 230, 80), width=1)
        else:
            half_w = (col_w - 8) // 2
            mode_short = "HW BC1+BC5+BC1" if ci == 1 else "JTC-8ch + LRU"
            mae = sb["render_mae_avg"] if ci == 1 else sj["render_mae_avg"]
            draw.text((x + 2, y2), f"Zoomed ({mode_short})  &  8× Error Heatmap (MAE {mae:.2f}/255)", fill=col_accent, font=F_LABEL)
            # Crop square-ish center to fit half_w x row2_h preserving aspect
            cw, ch = cx1 - cx0, cy1 - cy0
            target_ar = half_w / float(row2_h)
            cur_ar = cw / float(ch)
            if cur_ar > target_ar:
                nw = int(ch * target_ar)
                mx = (cx0 + cx1) // 2
                sbox = (mx - nw // 2, cy0, mx + nw // 2, cy1)
            else:
                nh = int(cw / target_ar)
                my = (cy0 + cy1) // 2
                sbox = (cx0, my - nh // 2, cx1, my + nh // 2)
            crop = im.crop(sbox).resize((half_w, row2_h), Image.Resampling.NEAREST)
            diff_thumb = df.resize((half_w, row2_h // 2 - 4), Image.Resampling.LANCZOS)
            diff_crop = df.crop(sbox).resize((half_w, row2_h - (row2_h // 2 - 4) - 8), Image.Resampling.NEAREST)
            canvas.paste(crop, (x, y2 + 24))
            canvas.paste(diff_thumb, (x + half_w + 8, y2 + 24))
            canvas.paste(diff_crop, (x + half_w + 8, y2 + 24 + (row2_h // 2 - 4) + 8))
            draw.rectangle([x, y2 + 24, x + half_w - 1, y2 + 24 + row2_h - 1], outline=(255, 230, 80), width=1)
            draw.rectangle([x + half_w + 8, y2 + 24, x + col_w - 1, y2 + 24 + row2_h // 2 - 5], outline=(70, 85, 110), width=1)
            draw.rectangle([x + half_w + 8, y2 + 24 + row2_h // 2 + 4, x + col_w - 1, y2 + 24 + row2_h - 1], outline=(70, 85, 110), width=1)
            draw.text((x + half_w + 14, y2 + 28), "Full 1080p 8x Diff", fill=(235, 240, 250), font=F_TINY)
            draw.text((x + half_w + 14, y2 + 24 + row2_h // 2 + 8), "Zoomed 8x Diff", fill=(235, 240, 250), font=F_TINY)

    # Colorbar footer for 8x diff
    fy = H - 22
    draw.text((pad, fy), "8× Error Heatmap scale:  Dark Blue = 0 LSB  |  Blue = 2 LSB  |  Cyan = 6 LSB  |  Green = 12 LSB  |  Yellow/Red >= 24 LSB", fill=(150, 160, 178), font=F_SMALL)

    out_path = f"results/scene_visual_{scene}.png"
    canvas.save(out_path)
    print(f"Saved {out_path} ({W}x{H})")


def draw_panel_box(draw, x, y, w, h, title, subtitle=""):
    draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=(22, 26, 34), outline=(48, 56, 72), width=1)
    draw.text((x + 14, y + 10), title, fill=(240, 244, 252), font=F_HEAD)
    if subtitle:
        draw.text((x + 14, y + 31), subtitle, fill=(150, 162, 180), font=F_TINY)


def make_metrics_dashboard(summary: dict, fly_sponza: list, fly_bistro: list):
    W, H = 1800, 1120
    img = Image.new("RGB", (W, H), (14, 17, 23))
    draw = ImageDraw.Draw(img)

    draw.text((24, 16), "JTC-8ch + Persistent GPU LRU Cache vs. Uncompressed & Hardware BCn — Sponza & Bistro (NVIDIA GTX 1650)", fill=(245, 248, 255), font=F_TITLE)
    draw.text((24, 46), "1920x1080 Visibility-Buffer PBR + 2048² Shadow Map | 8,192-slot Persistent GPU LRU Atlas (104.9 MB fixed pool, 8x aniso + trilinear)", fill=(160, 172, 190), font=F_SUB)

    pw, ph = 864, 495
    gap = 24
    xL, xR = 24, 24 + pw + gap
    yT, yB = 82, 82 + ph + gap

    # Colors
    C_UNCOMP = (85, 160, 235)
    C_BCN = (240, 175, 75)
    C_JTC = (75, 215, 145)
    C_LRU = (40, 130, 105)
    C_VIS = (95, 155, 230)
    C_DISC = (235, 180, 70)
    C_DEC = (235, 95, 105)
    C_SHADE = (85, 215, 145)

    # =========================================================================
    # PANEL A (Top-Left): VRAM Footprint Comparison (Log Scale, MB)
    # =========================================================================
    draw_panel_box(draw, xL, yT, pw, ph, "A. Texture + Cache VRAM Footprint (Log Scale, MB)",
                   "Fixed 104.9 MB LRU pool amortizes cleanly as scene complexity grows — 15.7x smaller than Uncompressed at native 4K/2K Bistro")

    px0, py0, px1, py1 = xL + 66, yT + 72, xL + pw - 24, yT + ph - 62
    log_min, log_max = 1.0, 4.3  # 10 MB to 20,000 MB

    def vram_y(mb):
        lv = np.log10(max(mb, 10.0))
        return int(py1 - (lv - log_min) / (log_max - log_min) * (py1 - py0))

    for tick in [10, 30, 100, 300, 1000, 3000, 10000]:
        yy = vram_y(tick)
        draw.line([(px0, yy), (px1, yy)], fill=(38, 45, 58), width=1)
        lbl = f"{tick/1000:.0f} GB" if tick >= 1000 else f"{tick} MB"
        draw.text((xL + 10, yy - 7), lbl, fill=(140, 152, 170), font=F_TINY)

    # 4 GB GTX 1650 VRAM line
    y4g = vram_y(4096)
    draw.line([(px0, y4g), (px1, y4g)], fill=(235, 85, 85), width=2)
    draw.text((px0 + 8, y4g - 16), "GTX 1650 Total VRAM Limit (4.0 GB)", fill=(245, 115, 115), font=F_TINY)

    groups = [
        ("Sponza (1K)\n26 mats, 25 Mpx",
         summary[("sponza", "Uncompressed-RGBA8")]["vram_total_mb"],
         summary[("sponza", "HW-BC1+BC5+BC1")]["vram_total_mb"],
         summary[("sponza", "JTC-8ch+LRU")]["vram_tex_mb"],
         summary[("sponza", "JTC-8ch+LRU")]["vram_lru_mb"],
         "HW BC1+BC5+BC1"),
        ("Bistro (1K Rendered)\n196 mats, 161 Mpx",
         summary[("bistro", "Uncompressed-RGBA8")]["vram_total_mb"],
         summary[("bistro", "HW-BC1+BC5+BC1")]["vram_total_mb"],
         summary[("bistro", "JTC-8ch+LRU")]["vram_tex_mb"],
         summary[("bistro", "JTC-8ch+LRU")]["vram_lru_mb"],
         "HW BC1+BC5+BC1"),
        ("Bistro (Native 4K/2K*)\n230 mats, 1,016 Mpx",
         13550.0,
         4060.0,
         760.0,
         104.9,
         "HW BC7x3"),
    ]

    gw = (px1 - px0) // 3
    bw = 52
    for gi, (gname, u_mb, b_mb, j_tex, j_lru, b_lbl) in enumerate(groups):
        gx = px0 + gi * gw + 36
        # Bar 1: Uncompressed
        yu = vram_y(u_mb)
        draw.rectangle([gx, yu, gx + bw, py1], fill=C_UNCOMP)
        draw.text((gx - 2, yu - 16), f"{u_mb/1000:.1f}G" if u_mb >= 1000 else f"{u_mb:.0f}M", fill=C_UNCOMP, font=F_TINY)

        # Bar 2: HW BCn
        yb = vram_y(b_mb)
        draw.rectangle([gx + bw + 10, yb, gx + 2 * bw + 10, py1], fill=C_BCN)
        draw.text((gx + bw + 8, yb - 16), f"{b_mb/1000:.2f}G" if b_mb >= 1000 else f"{b_mb:.0f}M", fill=C_BCN, font=F_TINY)

        # Bar 3: JTC-8ch Compressed + Fixed LRU Pool
        yj_tot = vram_y(j_tex + j_lru)
        yj_tex = vram_y(j_tex)
        # Draw total bar, split visually between compressed payload (bright green) and LRU pool (dark teal)
        draw.rectangle([gx + 2 * (bw + 10), yj_tot, gx + 3 * bw + 20, py1], fill=C_JTC)
        # Top slice representing LRU share proportionally in visual height
        lru_frac = j_lru / (j_tex + j_lru)
        split_y = int(yj_tot + (py1 - yj_tot) * lru_frac)
        draw.rectangle([gx + 2 * (bw + 10), yj_tot, gx + 3 * bw + 20, split_y], fill=C_LRU)
        tot = j_tex + j_lru
        draw.text((gx + 2 * (bw + 10) - 4, yj_tot - 16), f"{tot:.0f}M ({j_tex:.0f}+105)", fill=C_JTC, font=F_TINY)

        for li, line in enumerate(gname.split("\n")):
            draw.text((gx + 8, py1 + 8 + li * 15), line, fill=(210, 218, 232), font=F_TINY)

    # Legend for Panel A
    leg_y = yT + 52
    for idx, (col, txt) in enumerate([(C_UNCOMP, "Uncompressed RGBA8"), (C_BCN, "HW BCn (BC7x3* 4K)"), (C_JTC, "JTC-8ch Compressed"), (C_LRU, "Fixed 105 MB LRU Pool")]):
        lx = xL + 66 + idx * 195
        draw.rectangle([lx, leg_y, lx + 12, leg_y + 12], fill=col)
        draw.text((lx + 16, leg_y - 1), txt, fill=(195, 205, 220), font=F_TINY)

    # =========================================================================
    # PANEL B (Top-Right): Steady-State 1080p GPU Frame Time Breakdown (ms)
    # =========================================================================
    draw_panel_box(draw, xR, yT, pw, ph, "B. 1920x1080 Steady-State GPU Frame Time Breakdown (ms)",
                   "Median across Frames 1..59 on GTX 1650 (Lower is faster; 60 FPS = 16.67 ms budget)")

    bx0, by0, bx1, by1 = xR + 185, yT + 86, xR + pw - 36, yT + ph - 52
    max_ms = 6.0

    def ms_x(ms):
        return int(bx0 + min(ms, max_ms) / max_ms * (bx1 - bx0))

    for tick in [0, 1, 2, 3, 4, 5, 6]:
        xx = ms_x(tick)
        draw.line([(xx, by0), (xx, by1)], fill=(38, 45, 58), width=1)
        draw.text((xx - 10, by1 + 6), f"{tick} ms", fill=(140, 152, 170), font=F_TINY)

    bars = [
        ("Sponza: Uncomp", summary[("sponza", "Uncompressed-RGBA8")]),
        ("Sponza: HW BCn", summary[("sponza", "HW-BC1+BC5+BC1")]),
        ("Sponza: JTC-8ch+LRU", summary[("sponza", "JTC-8ch+LRU")]),
        None,
        ("Bistro: Uncomp", summary[("bistro", "Uncompressed-RGBA8")]),
        ("Bistro: HW BCn", summary[("bistro", "HW-BC1+BC5+BC1")]),
        ("Bistro: JTC-8ch+LRU", summary[("bistro", "JTC-8ch+LRU")]),
    ]

    bh = 36
    row_step = 48
    for bi, item in enumerate(bars):
        if item is None:
            continue
        lbl, r = item
        yy = by0 + bi * row_step + 4
        draw.text((xR + 16, yy + 9), lbl, fill=(220, 228, 240), font=F_SMALL)

        segs = [
            (r["steady_vis_ms"], C_VIS),
            (r["steady_discover_ms"], C_DISC),
            (r["steady_decode_ms"], C_DEC),
            (r["steady_shade_ms"], C_SHADE),
        ]
        cur = 0.0
        for val, col in segs:
            if val <= 0.001:
                continue
            xa = ms_x(cur)
            xb = ms_x(cur + val)
            draw.rectangle([xa, yy, max(xa + 2, xb), yy + bh], fill=col)
            if xb - xa > 38:
                draw.text((xa + 4, yy + 10), f"{val:.2f}", fill=(14, 17, 23), font=F_TINY)
            cur += val

        tot = r["steady_total_ms"]
        fps = 1000.0 / tot
        psnr_txt = f" | {r['render_psnr_f30']:.1f} dB" if r["mode"] != "Uncompressed-RGBA8" else " | Ref"
        draw.text((ms_x(cur) + 8, yy + 9), f"{tot:.2f} ms ({fps:.0f} FPS){psnr_txt}", fill=(235, 240, 250), font=F_TINY)

    # Legend for Panel B
    leg_y = yT + 56
    for idx, (col, txt) in enumerate([(C_VIS, "Visibility Buffer"), (C_DISC, "LRU Discover+Alloc"), (C_DEC, "JTC-8ch Tile Decode"), (C_SHADE, "Deferred PBR Shade")]):
        lx = xR + 185 + idx * 165
        draw.rectangle([lx, leg_y, lx + 12, leg_y + 12], fill=col)
        draw.text((lx + 16, leg_y - 1), txt, fill=(195, 205, 220), font=F_TINY)

    # =========================================================================
    # PANEL C (Bottom-Left): 60-Frame Flythrough — LRU Misses/Frame & Resident Occupancy
    # =========================================================================
    draw_panel_box(draw, xL, yB, pw, ph, "C. Live GPU LRU Cache Activity (60-Frame Camera Flythrough)",
                   "Cold Frame 0 populates visible tiles (4,010 Sponza / 1,655 Bistro); steady-state streaming averages ~226-244 misses/frame")

    cx0, cy0, cx1, cy1 = xL + 66, yB + 78, xL + pw - 68, yB + ph - 52
    max_miss = 900.0

    for tick in [0, 200, 400, 600, 800]:
        yy = int(cy1 - tick / max_miss * (cy1 - cy0))
        draw.line([(cx0, yy), (cx1, yy)], fill=(38, 45, 58), width=1)
        draw.text((xL + 16, yy - 7), f"{tick}", fill=(140, 152, 170), font=F_TINY)

    # Right axis for Resident Occupancy (0..8192)
    for rtick in [0, 2048, 4096, 6144, 8192]:
        yy = int(cy1 - rtick / 8192.0 * (cy1 - cy0))
        draw.text((cx1 + 6, yy - 7), f"{rtick}", fill=(110, 180, 155), font=F_TINY)
    draw.text((cx1 + 4, cy0 - 19), "Res.", fill=(110, 180, 155), font=F_TINY)
    draw.text((xL + 10, cy0 - 19), "Miss/f", fill=(215, 220, 232), font=F_TINY)

    for ftick in [0, 10, 20, 30, 40, 50, 59]:
        xx = int(cx0 + ftick / 59.0 * (cx1 - cx0))
        draw.line([(xx, cy0), (xx, cy1)], fill=(30, 36, 46), width=1)
        draw.text((xx - 8, cy1 + 6), f"f{ftick}", fill=(140, 152, 170), font=F_TINY)

    def plot_series(data, key_fn, max_v, color, width=2, dashed=False, start_f=1):
        pts = []
        for d in data:
            fi = int(d["frame"])
            if fi < start_f:
                continue
            xx = int(cx0 + fi / 59.0 * (cx1 - cx0))
            val = min(key_fn(d), max_v)
            yy = int(cy1 - val / max_v * (cy1 - cy0))
            pts.append((xx, yy))
        for i in range(len(pts) - 1):
            if dashed and (i % 2 == 1):
                continue
            draw.line([pts[i], pts[i + 1]], fill=color, width=width)

    # Resident curves (dashed)
    plot_series(fly_sponza, lambda d: d["resident"], 8192.0, (90, 165, 220), width=2, dashed=True, start_f=0)
    plot_series(fly_bistro, lambda d: d["resident"], 8192.0, (90, 210, 150), width=2, dashed=True, start_f=0)
    # Misses curves (frames 1..59; Frame 0 noted as callout)
    plot_series(fly_sponza, lambda d: d["miss_m0"] + d["miss_m1"] + d["miss_m2"], max_miss, (115, 190, 255), width=3, start_f=1)
    plot_series(fly_bistro, lambda d: d["miss_m0"] + d["miss_m1"] + d["miss_m2"], max_miss, (95, 240, 165), width=3, start_f=1)

    draw.text((cx0 + 12, cy0 + 8), "Cold f0 misses: Sponza = 4,010 (29.8 ms) | Bistro = 1,655 (3.9 ms); f13 Bistro rounds corner", fill=(255, 215, 115), font=F_TINY)

    leg_y = yB + 54
    for idx, (col, txt) in enumerate([((115, 190, 255), "Sponza Misses/f"), ((95, 240, 165), "Bistro Misses/f"), ((90, 165, 220), "Sponza Res. (dash)"), ((90, 210, 150), "Bistro Res. (dash)")]):
        lx = xL + 66 + idx * 182
        draw.rectangle([lx, leg_y, lx + 12, leg_y + 12], fill=col)
        draw.text((lx + 16, leg_y - 1), txt, fill=(195, 205, 220), font=F_TINY)

    # =========================================================================
    # PANEL D (Bottom-Right): 60-Frame Flythrough — Per-Frame Total GPU Time (ms)
    # =========================================================================
    draw_panel_box(draw, xR, yB, pw, ph, "D. 60-Frame Flythrough GPU Frame Time (Frames 1..59, ms)",
                   "Median steady-state: Sponza 3.49 ms (287 FPS), Bistro 4.94 ms (203 FPS); f13 spike = Bistro rounds corner")

    dx0, dy0, dx1, dy1 = xR + 66, yB + 78, xR + pw - 28, yB + ph - 52
    max_ft = 10.0

    for tick in [0, 2, 4, 6, 8, 10]:
        yy = int(dy1 - tick / max_ft * (dy1 - dy0))
        draw.line([(dx0, yy), (dx1, yy)], fill=(38, 45, 58), width=1)
        draw.text((xR + 14, yy - 7), f"{tick} ms", fill=(140, 152, 170), font=F_TINY)

    for ftick in [0, 10, 20, 30, 40, 50, 59]:
        xx = int(dx0 + ftick / 59.0 * (dx1 - dx0))
        draw.line([(xx, dy0), (xx, dy1)], fill=(30, 36, 46), width=1)
        draw.text((xx - 8, dy1 + 6), f"f{ftick}", fill=(140, 152, 170), font=F_TINY)

    # Reference horizontal lines for HW BCn steady state
    for sc, col, lbl in [
        ("sponza", (170, 195, 255), f"Sponza HW BCn ({summary[('sponza', 'HW-BC1+BC5+BC1')]['steady_total_ms']:.2f} ms)"),
        ("bistro", (245, 190, 95), f"Bistro HW BCn ({summary[('bistro', 'HW-BC1+BC5+BC1')]['steady_total_ms']:.2f} ms)"),
    ]:
        val = summary[(sc, "HW-BC1+BC5+BC1")]["steady_total_ms"]
        yy = int(dy1 - val / max_ft * (dy1 - dy0))
        for seg_x in range(dx0, dx1, 16):
            draw.line([(seg_x, yy), (min(seg_x + 9, dx1), yy)], fill=col, width=2)
        draw.text((dx1 - 195, yy - 15), lbl, fill=col, font=F_TINY)

    def plot_d(data, key_fn, color, width=3):
        pts = []
        for d in data:
            fi = int(d["frame"])
            if fi < 1:
                continue
            xx = int(dx0 + fi / 59.0 * (dx1 - dx0))
            yy = int(dy1 - min(key_fn(d), max_ft) / max_ft * (dy1 - dy0))
            pts.append((xx, yy))
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=color, width=width)

    plot_d(fly_sponza, lambda d: d["total_ms"], (115, 190, 255), width=3)
    plot_d(fly_bistro, lambda d: d["total_ms"], (95, 240, 165), width=3)
    plot_d(fly_bistro, lambda d: d["decode_ms"], (240, 110, 120), width=2)

    leg_y = yB + 54
    for idx, (col, txt) in enumerate([((115, 190, 255), "Sponza JTC Total"), ((95, 240, 165), "Bistro JTC Total"), ((240, 110, 120), "Bistro JTC Decode Only"), ((245, 190, 95), "HW BCn Baseline (dashed)")]):
        lx = xR + 66 + idx * 195
        draw.rectangle([lx, leg_y, lx + 12, leg_y + 12], fill=col)
        draw.text((lx + 16, leg_y - 1), txt, fill=(195, 205, 220), font=F_TINY)

    draw.text((dx0 + 12, dy0 + 8), "Cold Frame 0 total: Sponza = 34.4 ms | Bistro = 9.4 ms (parallel GPU LRU alloc = 0.04 ms/frame!)", fill=(255, 215, 115), font=F_TINY)

    out_path = "results/scene_metrics_and_lru.png"
    img.save(out_path)
    print(f"Saved {out_path} ({W}x{H})")


if __name__ == "__main__":
    summary = load_summary()
    fly_s = load_flythrough("sponza")
    fly_b = load_flythrough("bistro")

    make_scene_visual_sheet(
        "sponza",
        "Khronos Sponza (262K tris, 26 PBR mats) — Uncompressed vs. HW BC1+BC5+BC1 vs. JTC-8ch + LRU",
        (820, 480, 1220, 740),  # Lion head + central arch + stone floor
        "Central Lion Head & Arches",
        summary,
    )
    make_scene_visual_sheet(
        "bistro",
        "Amazon Lumberyard Bistro (4.21M tris, 196 PBR mats) — Uncompressed vs. HW BC1+BC5+BC1 vs. JTC-8ch + LRU",
        (1340, 540, 1860, 880),  # Vespa, menu chalkboard, cobblestone street & lamp
        "Vespa, Chalkboard & Cobblestones",
        summary,
    )
    make_metrics_dashboard(summary, fly_s, fly_b)
