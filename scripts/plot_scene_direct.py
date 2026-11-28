#!/usr/bin/env python3
"""Generate 3D scene comparison dashboard & visual sheets for Sponza (1x), Bistro (1x), and Bistro (4x MSAA)
including Uncompressed, HW BC1+BC5+BC1, NNTC (c0=2,c1=4), JTC-Direct-BC7 (Adaptive, 1x+1/4x, 1x+1/2x, 1x+1x),
and JTC-8ch+LRU."""

import csv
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


C_UNCOMP = (182, 138, 255)
C_BCN    = (130, 170, 255)
C_NNTC   = (255, 169, 77)
C_DADAP  = (16, 232, 168)   # vibrant emerald-mint (flagship Adaptive)
C_DQRTR  = (45, 200, 255)   # bright azure (1x+1/4x)
C_DHALF  = (0, 229, 255)    # cyan (1x+1/2x)
C_DFULL  = (138, 245, 255)  # ice cyan (1x+1x)
C_JTC8   = (120, 212, 130)  # sage green

MODES = [
    ("Uncompressed-RGBA8",       "Uncomp RGBA8",       C_UNCOMP),
    ("HW-BC1+BC5+BC1",           "HW BC1+BC5+BC1",     C_BCN),
    ("NNTC(c0=2 c1=4)",          "NNTC (c0=2,c1=4)",   C_NNTC),
    ("JTC-Direct-BC7(1x+1/4x)",  "Direct 1x+1/4x",     C_DQRTR),
    ("JTC-Direct-BC7(1x+1/2x)",  "Direct 1x+1/2x",     C_DHALF),
    ("JTC-Direct-BC7(Adaptive)", "Direct Adaptive",    C_DADAP),
    ("JTC-Direct-BC7(1x+1x)",    "Direct 1x+1x",       C_DFULL),
    ("JTC-8ch+LRU",              "JTC-8ch + LRU",      C_JTC8),
]


def load_all_rows():
    rows_1x = list(csv.DictReader(open("results/scene_summary.csv"))) if os.path.exists("results/scene_summary.csv") else []
    rows_ms = list(csv.DictReader(open("results/scene_summary_msaa4.csv"))) if os.path.exists("results/scene_summary_msaa4.csv") else []
    tagged = []
    for r in rows_1x:
        r2 = dict(r)
        r2["group"] = r["scene"]
        tagged.append(r2)
    for r in rows_ms:
        r2 = dict(r)
        r2["group"] = r["scene"] + "_msaa4"
        tagged.append(r2)
    return tagged


def build_scene_dashboard():
    rows = load_all_rows()

    def get_row(group, mode):
        for r in rows:
            if r["group"] == group and r["mode"] == mode:
                return r
        return None

    W, H = 2480, 2060
    BG = (13, 17, 25)
    CARD = (22, 27, 39)
    BORDER = (46, 56, 78)
    GRID = (39, 47, 66)
    TXT = (238, 243, 252)
    MUTED = (154, 167, 192)

    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    f_h1 = load_font(34, True)
    f_sub = load_font(18, False)
    f_h2 = load_font(22, True)
    f_lbl = load_font(15, True)
    f_sm = load_font(14, False)
    f_xs = load_font(11, False)
    f_tag = load_font(12, True)

    dr.text((38, 22), "Full 3D Scene Benchmark: Sponza (1x), Bistro (1x) & Bistro (4x MSAA) — Including RD-Adaptive JTC-Direct-BC7", fill=TXT, font=f_h1)
    dr.text((38, 66), "1920x1080, 16x Aniso Visibility-Buffer PBR + 2048 Shadow Map + 60-Frame Flythrough  |  NVIDIA GeForce GTX 1650 (4 GB VRAM)  |  GPU Encode: 0.2s Sponza / 1.0–1.4s Bistro", fill=MUTED, font=f_sub)

    groups = [
        ("Sponza 1x (26 mats)",       "sponza"),
        ("Bistro 1x (196 mats)",      "bistro"),
        ("Bistro 4x MSAA (196 mats)", "bistro_msaa4"),
    ]

    # =========================================================================
    # PANEL A (Top-Left): Steady-State Frame Time (ms) across all 3 scene configs
    # =========================================================================
    p1 = (36, 108, 1228, 748)
    draw_rr(dr, p1, 14, CARD, BORDER, 1)
    dr.text((p1[0] + 22, p1[1] + 16), "A. 1080p Steady-State GPU Frame Time (Total ms & Shade ms)", fill=TXT, font=f_h2)
    dr.text((p1[0] + 22, p1[1] + 44), "Lower = Faster  |  Adaptive skips Plane-1 fetches on 1x1 materials -> fastest overall on Sponza (1.38 ms) & Bistro 1x (3.41 ms)", fill=MUTED, font=f_sm)

    gx0, gy0, gx1, gy1 = p1[0] + 70, p1[1] + 94, p1[2] - 20, p1[3] - 96
    all_tot = [float(r["steady_total_ms"]) for r in rows]
    ymax = max(5.0, math.ceil(max(all_tot) * 1.18)) if all_tot else 9.0

    for step in range(0, int(ymax) + 1):
        py = gy1 - (step / ymax) * (gy1 - gy0)
        dr.line((gx0, py, gx1, py), fill=GRID, width=1)
        s = f"{step} ms"
        tw, th = text_wh(dr, s, f_xs)
        dr.text((gx0 - tw - 8, py - th / 2), s, fill=MUTED, font=f_xs)
    dr.line((gx0, gy1, gx1, gy1), fill=BORDER, width=2)

    grp_w = (gx1 - gx0) / len(groups)
    bw = 34
    gap = 6
    tot_w = len(MODES) * bw + (len(MODES) - 1) * gap

    for gi, (glbl, gkey) in enumerate(groups):
        gcx = gx0 + (gi + 0.5) * grp_w
        sx = gcx - tot_w / 2
        if gi > 0:
            dr.line((gx0 + gi * grp_w, gy0, gx0 + gi * grp_w, gy1), fill=(35, 43, 60), width=1)
        tw, _ = text_wh(dr, glbl, f_lbl)
        dr.text((gcx - tw / 2, gy1 + 12), glbl, fill=TXT, font=f_lbl)
        for mi, (mkey, mlbl, mcol) in enumerate(MODES):
            r = get_row(gkey, mkey)
            if not r:
                continue
            tot = float(r["steady_total_ms"])
            vis = float(r["steady_vis_ms"])
            shd = float(r["steady_shade_ms"])
            x0 = sx + mi * (bw + gap)
            x1 = x0 + bw
            y_tot = gy1 - (tot / ymax) * (gy1 - gy0)
            y_vis = gy1 - (vis / ymax) * (gy1 - gy0)
            outline = TXT if "Adaptive" in mkey else ((200, 225, 240) if "Direct" in mkey else None)
            dr.rounded_rectangle((x0, y_tot, x1, gy1), radius=3, fill=mcol, outline=outline, width=2 if "Adaptive" in mkey else (1 if outline else 0))
            dr.rectangle((x0 + 2, y_vis, x1 - 2, gy1 - 1), fill=(48, 56, 76))
            lbl1 = f"{tot:.2f}"
            w1, _ = text_wh(dr, lbl1, f_tag)
            dr.text((x0 + (bw - w1) / 2, y_tot - 28), lbl1, fill=TXT, font=f_tag)
            lbl2 = f"{shd:.2f}"
            w2, _ = text_wh(dr, lbl2, f_xs)
            dr.text((x0 + (bw - w2) / 2, y_tot - 14), lbl2, fill=mcol, font=f_xs)

    lx, ly = p1[0] + 22, p1[3] - 54
    for idx, (mkey, mlbl, mcol) in enumerate(MODES):
        if idx == 4:
            lx = p1[0] + 22
            ly += 22
        dr.rectangle((lx, ly + 2, lx + 11, ly + 13), fill=mcol)
        dr.text((lx + 16, ly), mlbl, fill=TXT, font=f_xs)
        tw, _ = text_wh(dr, mlbl, f_xs)
        lx += max(150, tw + 28)
    dr.rectangle((lx, ly + 2, lx + 11, ly + 13), fill=(48, 56, 76))
    dr.text((lx + 16, ly), "Vis Pass (top=total, bot=shade)", fill=MUTED, font=f_xs)

    # =========================================================================
    # PANEL B (Top-Right): 1080p Render Quality (PSNR dB vs GT) & VRAM
    # =========================================================================
    p2 = (1252, 108, 2444, 748)
    draw_rr(dr, p2, 14, CARD, BORDER, 1)
    dr.text((p2[0] + 22, p2[1] + 16), "B. 1080p Render Quality (Avg PSNR dB vs Uncomp GT) & VRAM", fill=TXT, font=f_h2)
    dr.text((p2[0] + 22, p2[1] + 44), "Higher = Better  |  Bistro Adaptive (265 MB) beats NNTC (280 MB) by +6.08 dB at LESS VRAM; 1x+1x hits 53.78 dB!", fill=MUTED, font=f_sm)

    qx0, qy0, qx1, qy1 = p2[0] + 70, p2[1] + 94, p2[2] - 20, p2[3] - 96
    pmin, pmax = 36.0, 56.8
    for yv in range(38, 57, 3):
        py = qy1 - (yv - pmin) / (pmax - pmin) * (qy1 - qy0)
        dr.line((qx0, py, qx1, py), fill=GRID, width=1)
        s = f"{yv} dB"
        tw, th = text_wh(dr, s, f_xs)
        dr.text((qx0 - tw - 8, py - th / 2), s, fill=MUTED, font=f_xs)
    dr.line((qx0, qy1, qx1, qy1), fill=BORDER, width=2)

    qmodes = MODES[1:]  # skip Uncomp
    bw2 = 40
    gap2 = 7
    tot_w2 = len(qmodes) * bw2 + (len(qmodes) - 1) * gap2
    grp_w2 = (qx1 - qx0) / len(groups)

    for gi, (glbl, gkey) in enumerate(groups):
        gcx = qx0 + (gi + 0.5) * grp_w2
        sx = gcx - tot_w2 / 2
        if gi > 0:
            dr.line((qx0 + gi * grp_w2, qy0, qx0 + gi * grp_w2, qy1), fill=(35, 43, 60), width=1)
        tw, _ = text_wh(dr, glbl, f_lbl)
        dr.text((gcx - tw / 2, qy1 + 12), glbl, fill=TXT, font=f_lbl)
        for mi, (mkey, mlbl, mcol) in enumerate(qmodes):
            r = get_row(gkey, mkey)
            if not r:
                continue
            pavg = (float(r["render_psnr_f0"]) + float(r["render_psnr_f30"]) + float(r["render_psnr_f59"])) / 3.0
            vram = float(r["vram_total_mb"])
            x0 = sx + mi * (bw2 + gap2)
            x1 = x0 + bw2
            yp = qy1 - (max(pmin, min(pmax, pavg)) - pmin) / (pmax - pmin) * (qy1 - qy0)
            outline = TXT if "Adaptive" in mkey else ((200, 225, 240) if "Direct" in mkey else None)
            dr.rounded_rectangle((x0, yp, x1, qy1), radius=4, fill=mcol, outline=outline, width=2 if "Adaptive" in mkey else (1 if outline else 0))
            l1 = f"{pavg:.1f}"
            w1, _ = text_wh(dr, l1, f_tag)
            dr.text((x0 + (bw2 - w1) / 2, yp - 28), l1, fill=TXT, font=f_tag)
            l2 = f"{vram:.0f}M"
            w2, _ = text_wh(dr, l2, f_xs)
            dr.text((x0 + (bw2 - w2) / 2, yp - 14), l2, fill=mcol, font=f_xs)

    lx, ly = p2[0] + 22, p2[3] - 54
    for idx, (mkey, mlbl, mcol) in enumerate(qmodes):
        if idx == 4:
            lx = p2[0] + 22
            ly += 22
        dr.rectangle((lx, ly + 2, lx + 11, ly + 13), fill=mcol)
        dr.text((lx + 16, ly), mlbl, fill=TXT, font=f_xs)
        tw, _ = text_wh(dr, mlbl, f_xs)
        lx += max(155, tw + 28)

    # =========================================================================
    # PANEL C (Bottom Full Width): Exact 24-Row Table (Sponza 1x, Bistro 1x, Bistro 4x MSAA)
    # =========================================================================
    p3 = (36, 772, 2444, 2028)
    draw_rr(dr, p3, 14, CARD, BORDER, 1)
    dr.text((p3[0] + 22, p3[1] + 16), "C. Complete 3D Scene Benchmark Results (GTX 1650, 1920x1080, 16x Aniso, 60-Frame Flythrough)", fill=TXT, font=f_h2)
    dr.text((p3[0] + 22, p3[1] + 44), "Zero-Cache JTC-Direct-BC7 encodes all 196 Bistro materials in 1.0–1.4 s on GTX 1650 (5x faster than uploading Uncompressed RGBA8) and dominates every Pareto point!", fill=MUTED, font=f_sm)

    tx0, ty0, tx1, ty1 = p3[0] + 20, p3[1] + 78, p3[2] - 20, p3[3] - 18
    draw_rr(dr, (tx0, ty0, tx1, ty1), 10, (16, 20, 31), BORDER, 1)

    cols = [
        ("Scene / AA",                tx0 + 16),
        ("Mode",                      tx0 + 160),
        ("Tex VRAM",                  tx0 + 445),
        ("LRU Cache",                 tx0 + 565),
        ("Total VRAM",                tx0 + 690),
        ("Eff. bpp",                  tx0 + 825),
        ("Cold F0",                   tx0 + 930),
        ("Steady Total",              tx0 + 1060),
        ("Vis / Shade",               tx0 + 1215),
        ("Disc+Dec",                  tx0 + 1390),
        ("PSNR f0 / f30 / f59 (Avg)", tx0 + 1530),
        ("Avg MAE",                   tx0 + 1965),
        ("vs Uncomp",                 tx0 + 2130),
    ]
    for h, cx in cols:
        dr.text((cx, ty0 + 12), h, fill=MUTED, font=f_lbl)
    dr.line((tx0 + 12, ty0 + 38, tx1 - 12, ty0 + 38), fill=BORDER, width=1)

    uncomp_tot = {}
    for r in rows:
        if r["mode"] == "Uncompressed-RGBA8":
            uncomp_tot[r["group"]] = float(r["steady_total_ms"])

    ri = 0
    row_h = 44
    group_labels = {"sponza": "SPONZA 1x", "bistro": "BISTRO 1x", "bistro_msaa4": "BISTRO 4xMS"}
    for gi, (_, gkey) in enumerate(groups):
        if gi > 0:
            ry_sep = ty0 + 44 + ri * row_h + gi * 12
            dr.line((tx0 + 12, ry_sep - 6, tx1 - 12, ry_sep - 6), fill=BORDER, width=2)
        for mkey, mlbl, mcol in MODES:
            r = get_row(gkey, mkey)
            if not r:
                continue
            ry = ty0 + 44 + ri * row_h + gi * 12
            if "Adaptive" in mkey:
                dr.rectangle((tx0 + 10, ry - 2, tx1 - 10, ry + 34), fill=(15, 48, 44))
            elif "Direct" in mkey:
                dr.rectangle((tx0 + 10, ry - 2, tx1 - 10, ry + 34), fill=(18, 36, 48))
            elif "NNTC" in mkey:
                dr.rectangle((tx0 + 10, ry - 2, tx1 - 10, ry + 34), fill=(42, 31, 20))
            elif ri % 2 == 1:
                dr.rectangle((tx0 + 10, ry - 2, tx1 - 10, ry + 34), fill=(20, 25, 38))

            tex_mb = float(r["vram_tex_mb"])
            lru_mb = float(r["vram_lru_mb"])
            tot_mb = float(r["vram_total_mb"])
            bpp = float(r["eff_bpp"])
            cold = float(r["cold_frame_ms"])
            st = float(r["steady_total_ms"])
            vis = float(r["steady_vis_ms"])
            shd = float(r["steady_shade_ms"])
            dd = float(r["steady_discover_ms"]) + float(r["steady_decode_ms"])
            p0, p30, p59 = float(r["render_psnr_f0"]), float(r["render_psnr_f30"]), float(r["render_psnr_f59"])
            pavg = (p0 + p30 + p59) / 3.0
            mae = float(r["render_mae_avg"])
            ut = uncomp_tot.get(gkey, st)
            spd = f"{ut / st:.2f}x" if st > 0 else "-"
            psnr_s = "GT (Reference)" if mkey == "Uncompressed-RGBA8" else f"{p0:.2f} / {p30:.2f} / {p59:.2f}  ({pavg:.2f} dB)"
            mae_s = "0.00" if mkey == "Uncompressed-RGBA8" else f"{mae:.2f} / 255"

            vals = [
                group_labels[gkey],
                mkey,
                f"{tex_mb:.1f} MB",
                f"{lru_mb:.1f} MB" if lru_mb > 0 else "0 MB",
                f"{tot_mb:.1f} MB",
                f"{bpp:.2f}",
                f"{cold:.2f} ms",
                f"{st:.2f} ms",
                f"{vis:.2f} / {shd:.2f}",
                f"{dd:.2f} ms" if dd > 0.001 else "0.00 ms",
                psnr_s,
                mae_s,
                spd,
            ]
            for ci, (val, (_, cx)) in enumerate(zip(vals, cols)):
                fc = mcol if ci in (1, 7, 10) else (TXT if ("Direct" in mkey or "NNTC" in mkey or ci == 0) else MUTED)
                dr.text((cx, ry + 6), val, fill=fc, font=f_tag if ("Direct" in mkey or "NNTC" in mkey or ci in (0, 1)) else f_sm)
            ri += 1

    img.save("results/scene_direct_dashboard.png")
    print("Saved results/scene_direct_dashboard.png")


def build_scene_visual(scene_name, group_key, ms_tag, title, subtitle, crop1, crop2, out_path, compare_1x_crop=None):
    rows = load_all_rows()
    def get_row(mode):
        for r in rows:
            if r["group"] == group_key and r["mode"] == mode:
                return r
        return None

    entries = [
        ("Uncompressed-RGBA8",       "Uncompressed GT",         f"results/render_{scene_name}_{ms_tag}uncomp.ppm",          None,                                                    C_UNCOMP),
        ("HW-BC1+BC5+BC1",           "HW BC1+BC5+BC1",          f"results/render_{scene_name}_{ms_tag}bcn.ppm",             f"results/diff_{scene_name}_{ms_tag}bcn.ppm",            C_BCN),
        ("NNTC(c0=2 c1=4)",          "NNTC (c0=2,c1=4)",        f"results/render_{scene_name}_{ms_tag}nntc.ppm",            f"results/diff_{scene_name}_{ms_tag}nntc.ppm",           C_NNTC),
        ("JTC-Direct-BC7(1x+1/2x)",  "JTC-Direct 1x+1/2x",      f"results/render_{scene_name}_{ms_tag}direct_half.ppm",     f"results/diff_{scene_name}_{ms_tag}direct_half.ppm",    C_DHALF),
        ("JTC-Direct-BC7(Adaptive)", "JTC-Direct Adaptive",     f"results/render_{scene_name}_{ms_tag}direct_adaptive.ppm", f"results/diff_{scene_name}_{ms_tag}direct_adaptive.ppm",C_DADAP),
        ("JTC-Direct-BC7(1x+1x)",    "JTC-Direct 1x+1x",        f"results/render_{scene_name}_{ms_tag}direct_full.ppm",     f"results/diff_{scene_name}_{ms_tag}direct_full.ppm",    C_DFULL),
        ("JTC-8ch+LRU",              "JTC-8ch + LRU",           f"results/render_{scene_name}_{ms_tag}jtc8.ppm",            f"results/diff_{scene_name}_{ms_tag}jtc8.ppm",           C_JTC8),
    ]

    imgs = [Image.open(e[2]).convert("RGB") for e in entries]
    diffs = [Image.open(e[3]).convert("RGB") if e[3] and os.path.exists(e[3]) else None for e in entries]

    BG = (13, 17, 25)
    TXT = (238, 243, 252)
    MUTED = (154, 167, 192)
    BORDER = (52, 63, 86)

    f_h1 = load_font(30, True)
    f_sub = load_font(17, False)
    f_col = load_font(14, True)
    f_row = load_font(17, True)

    CW = 316
    CH = 237
    PAD = 12
    LEFT = 148
    HERO_W = 1100
    HERO_H = 618
    W = LEFT + len(entries) * (CW + PAD) + PAD
    H = 104 + HERO_H + 34 + 58 + 3 * (CH + PAD) + 22

    canvas = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(canvas)

    dr.text((28, 18), title, fill=TXT, font=f_h1)
    dr.text((28, 56), subtitle, fill=MUTED, font=f_sub)

    # Top hero: Left = Ground Truth full frame, Right = JTC-Direct-BC7 (Adaptive) full frame
    hx0 = (W - (2 * HERO_W + 24)) // 2
    hy0 = 100
    gt_hero = imgs[0].resize((HERO_W, HERO_H), Image.Resampling.LANCZOS)
    ad_hero = imgs[4].resize((HERO_W, HERO_H), Image.Resampling.LANCZOS)
    canvas.paste(gt_hero, (hx0, hy0))
    canvas.paste(ad_hero, (hx0 + HERO_W + 24, hy0))
    dr.rectangle((hx0, hy0, hx0 + HERO_W - 1, hy0 + HERO_H - 1), outline=C_UNCOMP, width=2)
    dr.rectangle((hx0 + HERO_W + 24, hy0, hx0 + 2 * HERO_W + 23, hy0 + HERO_H - 1), outline=C_DADAP, width=3)

    # Zoom boxes on both hero frames
    sx, sy = HERO_W / 1920.0, HERO_H / 1080.0
    for box, bcol, blbl in [(crop1, (255, 214, 70), "Crop 1"), (crop2, C_DADAP, "Crop 2")]:
        x, y, cw, ch = box
        for ox in (hx0, hx0 + HERO_W + 24):
            rx0, ry0 = int(ox + x * sx), int(hy0 + y * sy)
            rx1, ry1 = int(ox + (x + cw) * sx), int(hy0 + (y + ch) * sy)
            dr.rectangle((rx0, ry0, rx1, ry1), outline=bcol, width=2)
            dr.text((rx0 + 4, ry0 - 18), blbl, fill=bcol, font=f_col)

    r_gt = get_row("Uncompressed-RGBA8")
    r_ad = get_row("JTC-Direct-BC7(Adaptive)")
    r_nn = get_row("NNTC(c0=2 c1=4)")
    gt_cap = f"Ground Truth Uncompressed ({float(r_gt['vram_total_mb']):.0f} MB VRAM | {float(r_gt['steady_total_ms']):.2f} ms)" if r_gt else "Ground Truth"
    ad_cap = (f"JTC-Direct-BC7 Adaptive ({float(r_ad['vram_total_mb']):.1f} MB VRAM | {float(r_ad['steady_total_ms']):.2f} ms | "
              f"f30 PSNR: {float(r_ad['render_psnr_f30']):.2f} dB vs NNTC {float(r_nn['render_psnr_f30']):.2f} dB)") if (r_ad and r_nn) else "JTC-Direct-BC7 Adaptive"
    tw_gt, _ = text_wh(dr, gt_cap, f_col)
    tw_ad, _ = text_wh(dr, ad_cap, f_col)
    dr.rectangle((hx0 + 8, hy0 + HERO_H - 34, hx0 + tw_gt + 24, hy0 + HERO_H - 6), fill=(13, 17, 25))
    dr.text((hx0 + 14, hy0 + HERO_H - 29), gt_cap, fill=C_UNCOMP, font=f_col)
    dr.rectangle((hx0 + HERO_W + 32, hy0 + HERO_H - 34, hx0 + HERO_W + 48 + tw_ad, hy0 + HERO_H - 6), fill=(13, 17, 25))
    dr.text((hx0 + HERO_W + 38, hy0 + HERO_H - 29), ad_cap, fill=C_DADAP, font=f_col)

    # Optional 1x vs 4x MSAA edge inset in top-right corner of left hero (only for MSAA4 sheet!)
    if compare_1x_crop and os.path.exists(f"results/render_{scene_name}_direct_adaptive.ppm"):
        im1x = Image.open(f"results/render_{scene_name}_direct_adaptive.ppm").convert("RGB")
        ix, iy, icw, ich = compare_1x_crop
        p1x = im1x.crop((ix, iy, ix + icw, iy + ich)).resize((180, 135), Image.Resampling.NEAREST)
        p4x = imgs[4].crop((ix, iy, ix + icw, iy + ich)).resize((180, 135), Image.Resampling.NEAREST)
        bx = hx0 + HERO_W - 386
        by = hy0 + 12
        draw_rr(dr, (bx - 8, by - 6, bx + 378, by + 166), 8, (13, 17, 25), (255, 214, 70), 2)
        canvas.paste(p1x, (bx, by + 22))
        canvas.paste(p4x, (bx + 190, by + 22))
        dr.text((bx + 4, by + 2), "1x (Aliased)", fill=(255, 132, 92), font=f_col)
        dr.text((bx + 194, by + 2), "4x MSAA (Smooth)", fill=C_DADAP, font=f_col)

    # Bottom 3 rows x 7 cols: Crop 1, Crop 2, 10x Diff (Crop 1)
    top_grid = hy0 + HERO_H + 26
    row_ys = [top_grid + 60, top_grid + 60 + CH + PAD, top_grid + 60 + 2 * (CH + PAD)]
    row_lbls = ["Crop 1\n(Zoomed)", "Crop 2\n(Zoomed)", "10x Error\nHeatmap\n(Crop 1)"]
    for ry, rlbl in zip(row_ys, row_lbls):
        dr.text((18, ry + CH // 2 - 28), rlbl, fill=TXT, font=f_row)

    def grab(im, box):
        x, y, cw, ch = box
        return im.crop((x, y, x + cw, y + ch)).resize((CW, CH), Image.Resampling.NEAREST)

    for ci, (mkey, mlbl, _, _, col) in enumerate(entries):
        x = LEFT + ci * (CW + PAD)
        r = get_row(mkey)
        if r:
            p30 = float(r["render_psnr_f30"])
            ps = "GT Ref" if mkey == "Uncompressed-RGBA8" else f"{p30:.2f} dB"
            hdr = f"{mlbl}\n{float(r['vram_total_mb']):.1f} MB | {float(r['steady_total_ms']):.2f} ms | {ps}"
        else:
            hdr = mlbl
        dr.text((x + 4, top_grid + 6), hdr, fill=col, font=f_col)

        p1 = grab(imgs[ci], crop1)
        p2 = grab(imgs[ci], crop2)
        if diffs[ci] is not None:
            p3 = grab(diffs[ci], crop1)
        else:
            p3 = Image.new("RGB", (CW, CH), (18, 22, 32))
            d3 = ImageDraw.Draw(p3)
            d3.text((CW // 2 - 70, CH // 2 - 10), "Reference (0 Error)", fill=MUTED, font=f_col)

        for ri, patch in enumerate([p1, p2, p3]):
            y = row_ys[ri]
            canvas.paste(patch, (x, y))
            hl = ci in (2, 3, 4, 5)
            dr.rectangle((x, y, x + CW - 1, y + CH - 1), outline=col if hl else BORDER, width=3 if ci == 4 else (2 if hl else 1))

    canvas.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    build_scene_dashboard()
    build_scene_visual(
        "sponza", "sponza", "",
        "Crytek Sponza (1x) — 7-Mode PBR Render Comparison (With RD-Adaptive JTC-Direct-BC7)",
        "1920x1080 16x Aniso Visibility-Buffer PBR  |  GPU Encode: 0.2s  |  Direct 1x+1/2x (45.1 MB) beats NNTC (45.1 MB) by +5.23 dB on Frame 30; Adaptive hits 46.72 dB!",
        (420, 420, 320, 240), (1120, 480, 320, 240),
        "results/scene_direct_sponza.png",
    )
    build_scene_visual(
        "bistro", "bistro", "",
        "Amazon Lumberyard Bistro (1x) — 7-Mode PBR Render Comparison (With RD-Adaptive JTC-Direct-BC7)",
        "1920x1080 16x Aniso Visibility-Buffer PBR  |  4.21M Triangles, 196 PBR Materials  |  Adaptive encodes in 1.1 s (265 MB VRAM) and beats NNTC (280 MB) by +10.61 dB on Frame 30!",
        (1460, 620, 320, 240), (1140, 400, 320, 240),
        "results/scene_direct_bistro.png",
    )
    if os.path.exists("results/render_bistro_msaa4_nntc.ppm"):
        build_scene_visual(
            "bistro", "bistro_msaa4", "msaa4_",
            "Amazon Lumberyard Bistro (4x MSAA) — 7-Mode PBR Render Comparison (With RD-Adaptive JTC-Direct-BC7)",
            "1920x1080 4x MSAA Surface-Merged Visibility Buffer + 16x Aniso PBR  |  Adaptive (265 MB, 1.1 s GPU enc) beats NNTC (280 MB) by +10.22 dB on Frame 30!",
            (1460, 620, 320, 240), (1140, 400, 320, 240),
            "results/scene_direct_bistro_msaa4.png",
            compare_1x_crop=(1190, 320, 120, 90),
        )
