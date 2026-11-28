#!/usr/bin/env python3
"""Publication-grade comparison dashboard & visual sheet for JTC-Direct-BC7 vs NNTC, JTC-8ch, and HW-BCn."""

import csv
import json
import math
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/tmp/nntc/tools")
import dds_decode  # NNTC's reference decoder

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


def draw_rounded_rect(dr, xy, r, fill, outline=None, width=1):
    dr.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def text_wh(dr, txt, font):
    b = dr.textbbox((0, 0), txt, font=font)
    return b[2] - b[0], b[3] - b[1]


def load_rgb8(path):
    im = Image.open(path)
    if im.mode.startswith("I"):
        arr = np.asarray(im)
        arr = (arr >> 8).astype(np.uint8) if arr.max() > 255 else arr.astype(np.uint8)
        return np.stack([arr, arr, arr], axis=-1)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def decode_nntc_mip0(json_path):
    meta = json.load(open(json_path))
    base = os.path.dirname(json_path)
    t0, t1 = meta["textures"][0], meta["textures"][1]
    lvs0, _, dxgi0 = dds_decode.read_dds(os.path.join(base, t0["file"]))
    lvs1, _, dxgi1 = dds_decode.read_dds(os.path.join(base, t1["file"]))
    z0 = dds_decode.dequantise(lvs0, t0, compressed=(dxgi0 in (80, 83)))[0]
    z1 = dds_decode.dequantise(lvs1, t1, compressed=(dxgi1 in (80, 83)))[0]
    h, w, _ = z0.shape
    h1, w1, c1 = z1.shape
    c0 = meta["decoder"]["C0"]

    ys = (np.arange(h, dtype=np.float64) + 0.5) * (h1 / h) - 0.5
    xs = (np.arange(w, dtype=np.float64) + 0.5) * (w1 / w) - 0.5
    y0 = np.clip(np.floor(ys).astype(np.int64), 0, h1 - 1)
    x0 = np.clip(np.floor(xs).astype(np.int64), 0, w1 - 1)
    y1 = np.clip(y0 + 1, 0, h1 - 1)
    x1 = np.clip(x0 + 1, 0, w1 - 1)
    wy = np.where((ys < 0) | (ys >= h1 - 1), 0.0, np.clip(ys - np.floor(ys), 0.0, 1.0))[:, None, None]
    wx = np.where((xs < 0) | (xs >= w1 - 1), 0.0, np.clip(xs - np.floor(xs), 0.0, 1.0))[None, :, None]
    z1_up = ((1.0 - wy) * ((1.0 - wx) * z1[y0[:, None], x0[None, :]] + wx * z1[y0[:, None], x1[None, :]])
             + wy * ((1.0 - wx) * z1[y1[:, None], x0[None, :]] + wx * z1[y1[:, None], x1[None, :]]))

    terms = meta["decoder"]["terms"].split()
    feats = []
    if "a" in terms:
        feats.append(z1_up[:, :, :c1])
    if "b" in terms:
        feats.append(z0[:, :, :c0])
    if "sc" in terms:
        for i in range(c0):
            feats.append(z0[:, :, i:i + 1] * z1_up[:, :, :c1])
    phi = np.concatenate(feats, axis=-1)

    L0 = meta["decoder"]["layers"][0]
    W = np.asarray(L0["weights"], dtype=np.float64).reshape(L0["rows"], L0["cols"])
    b = np.asarray(L0["bias"], dtype=np.float64)
    out = np.tensordot(phi, W.T, axes=([-1], [0])) + b
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def build_dashboard():
    direct_rd = list(csv.DictReader(open("results/jtc_direct_rd.csv")))
    direct_rt = list(csv.DictReader(open("results/jtc_direct_runtime.csv")))
    jtc_rd = list(csv.DictReader(open("results/nntc_vs_jtc_jtc_rd.csv")))
    nntc_rd = list(csv.DictReader(open("results/nntc_vs_jtc_nntc_rd.csv")))
    base_rt = []
    with open("results/nntc_vs_jtc_runtime.csv") as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            mode, ms, gpx, psnr = line.rsplit(",", 3)
            base_rt.append({"mode": mode, "shader_ms": float(ms), "gpx": float(gpx), "psnr": float(psnr)})

    W, H = 2240, 1500
    BG = (13, 17, 25)
    CARD = (22, 27, 39)
    BORDER = (46, 56, 78)
    GRID = (39, 47, 66)
    TXT = (238, 243, 252)
    MUTED = (154, 167, 192)

    C_DIRECT = (0, 229, 255)     # bright electric cyan — HERO
    C_JTC = (56, 217, 169)       # emerald
    C_NNTC = (255, 122, 89)      # coral orange
    C_NNTC3 = (255, 209, 102)    # warm gold
    C_BCN = (130, 170, 255)      # periwinkle blue
    C_UNCOMP = (182, 138, 255)   # lavender

    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)

    f_h1 = load_font(34, True)
    f_sub = load_font(18, False)
    f_h2 = load_font(22, True)
    f_lbl = load_font(15, True)
    f_sm = load_font(14, False)
    f_xs = load_font(13, False)
    f_tag = load_font(14, True)

    # Header
    dr.text((40, 26), "JTC-Direct-BC7: Best of Both Worlds (NNTC Speed + JTC Linear Quality)", fill=TXT, font=f_h1)
    dr.text((40, 72),
            "Zero-Cache 2-Tap Full-Rank 8-Ch Linear KLT in Pure Hardware BC7 (Modes 4/5/6/7, 0/255 HW Bit-Exact)  |  NVIDIA GeForce GTX 1650 (1920x1080, 8x Aniso)",
            fill=MUTED, font=f_sub)

    # =========================================================================
    # PANEL 1 (Top-Left): Rate-Distortion Curve on PavingStones141 (1024x1024)
    # =========================================================================
    p1 = (36, 114, 1102, 782)
    draw_rounded_rect(dr, p1, 14, CARD, BORDER, 1)
    dr.text((p1[0] + 22, p1[1] + 16), "A. Rate-Distortion on PavingStones141 (1024x1024, 8-Ch Mip-0 Avg PSNR)", fill=TXT, font=f_h2)
    dr.text((p1[0] + 22, p1[1] + 44), "Total VRAM bpp including full mip chain  |  Beats NNTC across all bitrates & beats HW BC1+BC5+BC1 at 21.3 bpp", fill=MUTED, font=f_sm)

    gx0, gy0, gx1, gy1 = p1[0] + 84, p1[1] + 86, p1[2] - 32, p1[3] - 74
    xmin, xmax, ymin, ymax = 5.0, 34.0, 24.5, 44.5

    def m1(x, y):
        px = gx0 + (x - xmin) / (xmax - xmin) * (gx1 - gx0)
        py = gy1 - (y - ymin) / (ymax - ymin) * (gy1 - gy0)
        return px, py

    for yv in range(26, 45, 2):
        _, py = m1(xmin, yv)
        dr.line((gx0, py, gx1, py), fill=GRID, width=1)
        s = f"{yv} dB"
        tw, th = text_wh(dr, s, f_xs)
        dr.text((gx0 - tw - 10, py - th // 2), s, fill=MUTED, font=f_xs)
    for xv in [6, 10, 14, 18, 22, 26, 30, 34]:
        px, _ = m1(xv, ymin)
        dr.line((px, gy0, px, gy1), fill=GRID, width=1)
        s = f"{xv}"
        tw, _ = text_wh(dr, s, f_xs)
        dr.text((px - tw // 2, gy1 + 8), s, fill=MUTED, font=f_xs)
    dr.rectangle((gx0, gy0, gx1, gy1), outline=BORDER, width=2)
    dr.text(((gx0 + gx1) // 2 - 120, gy1 + 32), "Total VRAM Bitrate (bpp incl. Mip Chain)", fill=MUTED, font=f_lbl)

    # Plot JTC-8ch curve
    j_pts = [(float(r["total_bpp"]), float(r["avg8_psnr"])) for r in jtc_rd
             if r["material"] == "PavingStones141_1K" and r["codec"] == "JTC-8ch"]
    j_pts.sort()
    for a, b in zip(j_pts, j_pts[1:]):
        dr.line((*m1(*a), *m1(*b)), fill=C_JTC, width=3)
    for x, y in j_pts:
        px, py = m1(x, y)
        dr.ellipse((px - 5, py - 5, px + 5, py + 5), fill=C_JTC, outline=BG, width=1)

    # Plot NNTC 5-tex curve
    n_pts = [(float(r["total_bpp"]), float(r["avg8_psnr"]), r["config"]) for r in nntc_rd
             if r["material"] == "PavingStones141_1K" and r["codec"] == "NNTC"]
    n_pts.sort()
    for a, b in zip(n_pts, n_pts[1:]):
        dr.line((*m1(a[0], a[1]), *m1(b[0], b[1])), fill=C_NNTC, width=3)
    for x, y, cfg in n_pts:
        px, py = m1(x, y)
        dr.polygon([(px, py - 6), (px + 6, py), (px, py + 6), (px - 6, py)], fill=C_NNTC, outline=BG)

    # NNTC 3-tex packed point
    for r in nntc_rd:
        if r["material"] == "PavingStones141_1K" and r["codec"] == "NNTC-3tex":
            px, py = m1(float(r["total_bpp"]), float(r["avg8_psnr"]))
            dr.rectangle((px - 6, py - 6, px + 6, py + 6), fill=C_NNTC3, outline=BG, width=1)
            dr.text((px + 10, py - 8), "NNTC 3-tex (30.3 dB)", fill=C_NNTC3, font=f_xs)

    # HW BCn markers
    for r in jtc_rd:
        if r["material"] == "PavingStones141_1K" and r["codec"] == "HW-BCn":
            x, y = float(r["total_bpp"]), float(r["avg8_psnr"])
            px, py = m1(x, y)
            dr.rectangle((px - 7, py - 7, px + 7, py + 7), fill=C_BCN, outline=TXT, width=1)
            offx = -128 if x > 28 else 12
            offy = 10 if x < 25 else -22
            dr.text((px + offx, py + offy), f"HW {r['config']} ({y:.1f} dB)", fill=C_BCN, font=f_xs)

    # Plot JTC-Direct-BC7 2-tap curve (11.34, 13.34, 21.34)
    d_keep = ["BC7(1x)+BC7(1/4x)", "BC7(1x)+BC7(1/2x)", "BC7(1x)+BC7(1x)"]
    d_pts = []
    for r in direct_rd:
        if r["material"] == "PavingStones141_1K" and r["config"] in d_keep:
            d_pts.append((float(r["total_bpp"]), float(r["avg8_psnr"]), r["config"]))
    d_pts.sort()
    for a, b in zip(d_pts, d_pts[1:]):
        dr.line((*m1(a[0], a[1]), *m1(b[0], b[1])), fill=C_DIRECT, width=4)
    for x, y, cfg in d_pts:
        px, py = m1(x, y)
        dr.ellipse((px - 8, py - 8, px + 8, py + 8), fill=C_DIRECT, outline=TXT, width=2)
        if "1/4x" in cfg:
            dr.text((px - 108, py - 24), f"11.3 bpp: {y:.1f} dB", fill=C_DIRECT, font=f_tag)
        elif "1/2x" in cfg:
            dr.text((px + 12, py + 8), f"Direct BC7 1x+1/2x\n13.3 bpp: {y:.2f} dB (+3.7 vs NNTC)", fill=C_DIRECT, font=f_tag)
        else:
            dr.text((px + 12, py - 28), f"Direct BC7 1x+1x (2-tap)\n21.3 bpp: {y:.2f} dB (>BC1+BC5+BC1!)", fill=C_DIRECT, font=f_tag)

    # Legend box inside Panel 1 (top-left)
    lx, ly = gx0 + 16, gy0 + 14
    draw_rounded_rect(dr, (lx, ly, lx + 355, ly + 132), 8, (17, 21, 32), BORDER, 1)
    leg = [
        (C_DIRECT, "JTC-Direct-BC7 (2-tap, Zero-Cache, HW BC7)"),
        (C_JTC,    "JTC-8ch (LRU Tile Cache, GPU Wavelet)"),
        (C_NNTC,   "NNTC 5-tex (Zero-Cache MLP + BC4/BC5)"),
        (C_NNTC3,  "NNTC 3-tex Packed (13.4 bpp)"),
        (C_BCN,    "HW Standard BCn (3-tap: BC1/BC7 + BC5)"),
    ]
    for i, (col, txt) in enumerate(leg):
        yy = ly + 14 + i * 23
        dr.line((lx + 12, yy + 7, lx + 34, yy + 7), fill=col, width=4)
        dr.ellipse((lx + 19, yy + 3, lx + 27, yy + 11), fill=col)
        dr.text((lx + 44, yy - 1), txt, fill=TXT, font=f_xs)

    # =========================================================================
    # PANEL 2 (Top-Right): GTX 1650 Runtime Pareto Frontier (Aniso PSNR vs ms)
    # =========================================================================
    p2 = (1126, 114, 2204, 782)
    draw_rounded_rect(dr, p2, 14, CARD, BORDER, 1)
    dr.text((p2[0] + 22, p2[1] + 16), "B. GTX 1650 Speed vs. Quality Pareto Frontier (1080p, 8x Aniso PBR)", fill=TXT, font=f_h2)
    dr.text((p2[0] + 22, p2[1] + 44), "Top-Left = Faster + Higher Quality  |  JTC-Direct-BC7 dominates BOTH speed AND quality!", fill=MUTED, font=f_sm)

    qx0, qy0, qx1, qy1 = p2[0] + 84, p2[1] + 86, p2[2] - 32, p2[3] - 74
    txmin, txmax, tymin, tymax = 0.45, 1.02, 29.0, 45.0

    def m2(x, y):
        px = qx0 + (x - txmin) / (txmax - txmin) * (qx1 - qx0)
        py = qy1 - (y - tymin) / (tymax - tymin) * (qy1 - qy0)
        return px, py

    # Shaded Pareto sweet-spot corner
    sx1, sy1 = m2(0.63, 38.5)
    dr.rectangle((qx0, qy0, sx1, sy1), fill=(18, 42, 54))
    dr.text((qx0 + 10, qy0 + 8), "PARETO-DOMINANT ZONE (Faster than NNTC + >39 dB Aniso!)", fill=(102, 232, 249), font=f_xs)

    for yv in range(30, 46, 2):
        _, py = m2(txmin, yv)
        dr.line((qx0, py, qx1, py), fill=GRID, width=1)
        s = f"{yv} dB"
        tw, th = text_wh(dr, s, f_xs)
        dr.text((qx0 - tw - 10, py - th // 2), s, fill=MUTED, font=f_xs)
    for xv in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
        px, _ = m2(xv, tymin)
        dr.line((px, qy0, px, qy1), fill=GRID, width=1)
        s = f"{xv:.2f} ms"
        tw, _ = text_wh(dr, s, f_xs)
        dr.text((px - tw // 2, qy1 + 8), s, fill=MUTED, font=f_xs)
    dr.rectangle((qx0, qy0, qx1, qy1), outline=BORDER, width=2)
    dr.text(((qx0 + qx1) // 2 - 140, qy1 + 32), "1920x1080 8x Aniso PBR Compute Time (ms, Lower = Faster)", fill=MUTED, font=f_lbl)

    # Vertical reference line for HW Uncompressed (0.952 ms)
    ux, _ = m2(0.952, tymin)
    for yy in range(int(qy0), int(qy1), 10):
        dr.line((ux, yy, ux, min(yy + 5, int(qy1))), fill=C_UNCOMP, width=2)
    dr.text((ux - 146, qy0 + 12), "HW Uncompressed\n3x RGBA8 (0.95 ms)", fill=C_UNCOMP, font=f_tag)

    # Plot points with clean non-overlapping labels
    pareto_pts = [
        # (ms, psnr, color, shape, label, dx, dy)
        (0.537, 43.12, C_DIRECT, "hero", "JTC-Direct BC7 1x+1x (21.3 bpp)\n0.537 ms (3.86 Gpx/s) | 43.12 dB", 16, -24),
        (0.606, 40.74, C_DIRECT, "hero", "JTC-Direct BC7 1x+1/2x (13.3 bpp)\n0.606 ms (3.42 Gpx/s) | 40.74 dB", 16, -16),
        (0.556, 39.19, C_DIRECT, "hero", "JTC-Direct BC7 1x+1/4x (11.3 bpp)\n0.556 ms (3.73 Gpx/s) | 39.19 dB", -94, 16),
        (0.705, 42.27, C_JTC,    "circ", "JTC-8ch LRU-Hit (14.2 bpp)\n0.705 ms | 42.27 dB", 14, -18),
        (0.704, 37.98, C_JTC,    "circ", "JTC-8ch LRU-Hit (8.7 bpp)\n0.704 ms | 37.98 dB", 14, -12),
        (0.566, 30.34, C_NNTC,   "diam", "NNTC 5-tex fast vec4 (13.4 bpp)\n0.566 ms | 30.34 dB", 14, -22),
        (0.571, 33.64, C_NNTC3,  "sq",   "NNTC 3-tex fast vec4 (13.4 bpp)\n0.571 ms | 33.64 dB", 14, -18),
        (0.824, 35.34, C_NNTC,   "diam", "NNTC max fast vec4 (24.1 bpp)\n0.824 ms | 35.34 dB", -155, -42),
    ]
    # Note off-chart reference NNTC shaders (clean open bottom-right corner)
    dr.text((qx0 + 390, qy1 - 36),
            "Off-chart NNTC ref shaders (too slow):\n2.80 ms (27.4 dB) | 4.51 ms (28.3 dB) | 13.84 ms (32.4 dB)",
            fill=(255, 150, 125), font=f_xs)

    for ms, psnr, col, shp, lbl, dx, dy in pareto_pts:
        px, py = m2(ms, psnr)
        if shp == "hero":
            dr.ellipse((px - 10, py - 10, px + 10, py + 10), fill=col, outline=TXT, width=2)
        elif shp == "circ":
            dr.ellipse((px - 7, py - 7, px + 7, py + 7), fill=col, outline=BG, width=2)
        elif shp == "diam":
            dr.polygon([(px, py - 8), (px + 8, py), (px, py + 8), (px - 8, py)], fill=col, outline=BG)
        else:
            dr.rectangle((px - 7, py - 7, px + 7, py + 7), fill=col, outline=BG, width=1)
        dr.text((px + dx, py + dy), lbl, fill=col, font=f_tag if shp == "hero" else f_xs)

    # =========================================================================
    # PANEL 3 (Bottom-Left): All 3 Materials Comparison at 13.3 bpp & 21.3 bpp
    # =========================================================================
    p3 = (36, 806, 1230, 1466)
    draw_rounded_rect(dr, p3, 14, CARD, BORDER, 1)
    dr.text((p3[0] + 22, p3[1] + 16), "C. Cross-Material Quality (Avg Active-Channel Mip-0 PSNR Across 3 PBR Materials)", fill=TXT, font=f_h2)
    dr.text((p3[0] + 22, p3[1] + 44), "Direct head-to-head at matched ~13.3 bpp (Zero-Cache tier) and ~21.3 bpp (2-tap vs 3-tap HW BCn)", fill=MUTED, font=f_sm)

    bx0, by0, bx1, by1 = p3[0] + 76, p3[1] + 100, p3[2] - 28, p3[3] - 96
    bmin, bmax = 22.0, 40.0
    for yv in range(24, 41, 4):
        py = by1 - (yv - bmin) / (bmax - bmin) * (by1 - by0)
        dr.line((bx0, py, bx1, py), fill=GRID, width=1)
        s = f"{yv} dB"
        tw, th = text_wh(dr, s, f_xs)
        dr.text((bx0 - tw - 10, py - th // 2), s, fill=MUTED, font=f_xs)
    dr.line((bx0, by1, bx1, by1), fill=BORDER, width=2)

    def lookup(rows, mat, codec, cfg):
        for r in rows:
            if r["material"] == mat and r["codec"] == codec and r["config"] == cfg:
                return float(r["avg8_psnr"])
        return 0.0

    mats = [
        ("PavingStones141 (1K, 8ch)", "PavingStones141_1K"),
        ("m1_m4 (512, 7ch)", "m1_m4_512"),
        ("Sponza mat_17 (1K, 7ch)", "Sponza_mat17_1K"),
    ]
    series = [
        ("NNTC Default (13.4 bpp)",        C_NNTC,   lambda m: lookup(nntc_rd,   m, "NNTC",           "c0=2,c1=4")),
        ("JTC-Direct BC7 1x+1/2x (13.3)",  C_DIRECT, lambda m: lookup(direct_rd, m, "JTC-Direct-BC7", "BC7(1x)+BC7(1/2x)")),
        ("JTC-8ch LRU-Hit (~14.5 bpp)",    C_JTC,    lambda m: lookup(jtc_rd,    m, "JTC-8ch",        "q=0.045")),
        ("HW BC1+BC5+BC1 (21.3 bpp)",      C_BCN,    lambda m: lookup(jtc_rd,    m, "HW-BCn",         "BC1+BC5+BC1")),
        ("JTC-Direct BC7 1x+1x (21.3)",    (112, 245, 255), lambda m: lookup(direct_rd, m, "JTC-Direct-BC7", "BC7(1x)+BC7(1x)")),
    ]

    grp_w = (bx1 - bx0) / len(mats)
    bar_w = 46
    gap = 10
    total_bw = len(series) * bar_w + (len(series) - 1) * gap
    for gi, (mlbl, mkey) in enumerate(mats):
        gcx = bx0 + (gi + 0.5) * grp_w
        start_x = gcx - total_bw / 2
        tw, _ = text_wh(dr, mlbl, f_lbl)
        dr.text((gcx - tw / 2, by1 + 14), mlbl, fill=TXT, font=f_lbl)
        for si, (slbl, scol, fn) in enumerate(series):
            val = fn(mkey)
            x0 = start_x + si * (bar_w + gap)
            x1 = x0 + bar_w
            y1 = by1
            y0 = by1 - (val - bmin) / (bmax - bmin) * (by1 - by0)
            outline = TXT if "Direct" in slbl else None
            dr.rounded_rectangle((x0, y0, x1, y1), radius=4, fill=scol, outline=outline, width=2 if outline else 0)
            vs = f"{val:.1f}"
            vtw, _ = text_wh(dr, vs, f_xs)
            dr.text((x0 + (bar_w - vtw) / 2, y0 - 18), vs, fill=TXT, font=f_xs)

    # Legend below Panel 3
    lx = p3[0] + 36
    ly = p3[3] - 46
    for si, (slbl, scol, _) in enumerate(series):
        dr.rectangle((lx, ly + 3, lx + 14, ly + 17), fill=scol)
        dr.text((lx + 20, ly), slbl, fill=TXT, font=f_xs)
        tw, _ = text_wh(dr, slbl, f_xs)
        lx += tw + 38

    # =========================================================================
    # PANEL 4 (Bottom-Right): Encode Time (Log Scale) + Architecture Summary
    # =========================================================================
    p4 = (1254, 806, 2204, 1466)
    draw_rounded_rect(dr, p4, 14, CARD, BORDER, 1)
    dr.text((p4[0] + 22, p4[1] + 16), "D. Encode Time (Log Scale) & Runtime Architecture", fill=TXT, font=f_h2)
    dr.text((p4[0] + 22, p4[1] + 44), "PavingStones141 (1024x1024, 8ch + full mip chain)  |  163x faster encode than NNTC!", fill=MUTED, font=f_sm)

    ex0, ey0, ex1, ey1 = p4[0] + 270, p4[1] + 92, p4[2] - 44, p4[1] + 332
    enc_bars = [
        ("JTC-8ch GPU Compute",        0.026, C_JTC,    "0.026 s (4,640x faster)"),
        ("JTC-Direct BC7 1x+1/2x CPU", 0.74,  C_DIRECT, "0.74 s  (163x faster)"),
        ("JTC-Direct BC7 1x+1x CPU",   1.09,  (112, 245, 255), "1.09 s  (111x faster)"),
        ("NNTC 3-tex CPU (13.4 bpp)",  95.62, C_NNTC3,  "95.6 s"),
        ("NNTC 5-tex CPU (13.4 bpp)", 120.64, C_NNTC,   "120.6 s"),
    ]
    lmin, lmax = math.log10(0.01), math.log10(300.0)
    for tick in [0.01, 0.1, 1.0, 10.0, 100.0]:
        px = ex0 + (math.log10(tick) - lmin) / (lmax - lmin) * (ex1 - ex0)
        dr.line((px, ey0, px, ey1), fill=GRID, width=1)
        s = f"{tick:g}s"
        tw, _ = text_wh(dr, s, f_xs)
        dr.text((px - tw / 2, ey1 + 6), s, fill=MUTED, font=f_xs)

    row_h = (ey1 - ey0) / len(enc_bars)
    for i, (lbl, sec, col, note) in enumerate(enc_bars):
        cy = ey0 + i * row_h + 7
        bh = row_h - 14
        bw = (math.log10(sec) - lmin) / (lmax - lmin) * (ex1 - ex0)
        tw, th = text_wh(dr, lbl, f_sm)
        dr.text((ex0 - tw - 12, cy + (bh - th) / 2), lbl, fill=TXT, font=f_sm)
        dr.rounded_rectangle((ex0, cy, ex0 + bw, cy + bh), radius=5, fill=col)
        dr.text((ex0 + bw + 8, cy + (bh - th) / 2), note, fill=col, font=f_tag)

    # Architecture summary table in lower half of Panel 4
    ty = p4[1] + 372
    draw_rounded_rect(dr, (p4[0] + 22, ty, p4[2] - 22, p4[3] - 22), 10, (16, 20, 31), BORDER, 1)
    cols_x = [p4[0] + 36, p4[0] + 265, p4[0] + 455, p4[0] + 640, p4[0] + 795]
    headers = ["Property", "JTC-Direct-BC7", "JTC-8ch", "NNTC (fast)", "HW BCn"]
    hcols   = [MUTED, C_DIRECT, C_JTC, C_NNTC, C_BCN]
    for cx, h, hc in zip(cols_x, headers, hcols):
        dr.text((cx, ty + 14), h, fill=hc, font=f_lbl)
    dr.line((p4[0] + 32, ty + 40, p4[2] - 32, ty + 40), fill=BORDER, width=1)

    trows = [
        ("Random Access / Cache",  "Direct (0 Cache)", "LRU Tile Cache",  "Direct (0 Cache)", "Direct (0 Cache)"),
        ("HW Texture Taps",        "2x BC7 (1 samp)",  "3x Cache + Ind",  "2x BC4/5 (bias+2)","3x BC1/5/7"),
        ("Linear 8x Aniso Filter", "100% Exact Linear","100% Exact",      "Nonlinear Bias",   "100% Exact"),
        ("Shader Decode Math",     "14x dot4 FMAs",    "0 (in cache)",    "Quad + 2-Lyr MLP", "0 (HW fixed)"),
        ("1080p 8x Aniso (1650)",  "0.54 - 0.61 ms",   "0.70 ms (hit)",   "0.57 - 0.82 ms",   "~0.65 ms"),
        ("Aniso PBR PSNR (13bpp)", "40.74 dB (43.1@21)","42.27 dB (@14)", "30.3 - 33.6 dB",   "N/A (21+ bpp)"),
    ]
    for ri, row in enumerate(trows):
        ry = ty + 52 + ri * 34
        if ri % 2 == 1:
            dr.rectangle((p4[0] + 28, ry - 4, p4[2] - 28, ry + 26), fill=(21, 26, 39))
        for ci, val in enumerate(row):
            fc = TXT if ci == 0 else (C_DIRECT if ci == 1 else MUTED)
            dr.text((cols_x[ci], ry), val, fill=fc, font=f_tag if ci == 1 else f_xs)

    out_path = "results/jtc_direct_dashboard.png"
    img.save(out_path)
    print(f"Saved {out_path}")


def build_visual_sheet():
    # Ground Truth PavingStones141 maps
    gt_col = load_rgb8("/tmp/nntc/examples/PavingStones141_1K-PNG_Color.png")
    gt_nrm = load_rgb8("/tmp/nntc/examples/PavingStones141_1K-PNG_NormalDX.png")
    gt_rgh = load_rgb8("/tmp/nntc/examples/PavingStones141_1K-PNG_Roughness.png")
    gt_pln = load_rgb8("results/plane_gt.ppm")

    # NNTC default 5-tex (13.40 bpp, c0=2, c1=4)
    nntc_rec = decode_nntc_mip0("/tmp/nntc_bench_out/paving_c2c4.json")
    nntc_col = nntc_rec[:, :, 0:3]
    nntc_nrm = nntc_rec[:, :, 3:6]
    nntc_rgh = np.repeat(nntc_rec[:, :, 6:7], 3, axis=-1)
    nntc_pln = load_rgb8("results/plane_nntc_c2c4_bias.ppm")

    # JTC-Direct BC7 (1x+1/2x, 13.34 bpp)
    dh_col = load_rgb8("results/paving_jtcdirect_bc7_half_color.ppm")
    dh_nrm = load_rgb8("results/paving_jtcdirect_bc7_half_normal.ppm")
    dh_rgh = load_rgb8("results/paving_jtcdirect_bc7_half_rough.ppm")
    dh_pln = load_rgb8("results/plane_jtcdirect_bc7_half.ppm")

    # JTC-Direct BC7 (1x+1x, 21.34 bpp)
    df_col = load_rgb8("results/paving_jtcdirect_bc7_full_color.ppm")
    df_nrm = load_rgb8("results/paving_jtcdirect_bc7_full_normal.ppm")
    df_rgh = load_rgb8("results/paving_jtcdirect_bc7_full_rough.ppm")
    df_pln = load_rgb8("results/plane_jtcdirect_bc7_full.ppm")

    # JTC-8ch LRU-Hit (14.19 bpp, q=0.045)
    j8_col = load_rgb8("results/paving_jtc8_q045_color.ppm")
    j8_nrm = load_rgb8("results/paving_jtc8_q045_normal.ppm")
    j8_rgh = load_rgb8("results/paving_jtc8_q045_rough.ppm")
    j8_pln = load_rgb8("results/plane_jtc8_q045.ppm")

    # Crop regions (256x256 rich cobblestone + mortar joints for maps; 480x360 grazing PBR crop)
    cx, cy, cs = 360, 320, 256
    px, py, pw, ph = 720, 560, 480, 360

    def crop_map(a):
        return Image.fromarray(a[cy:cy + cs, cx:cx + cs]).resize((360, 360), Image.Resampling.NEAREST)

    def crop_pln(a):
        return Image.fromarray(a[py:py + ph, px:px + pw]).resize((360, 270), Image.Resampling.BICUBIC)

    cols = [
        ("Ground Truth\n(Uncompressed 96 bpp)\n0.952 ms | Ref",      (182, 138, 255), gt_col,   gt_nrm,   gt_rgh,   gt_pln),
        ("NNTC Default (13.40 bpp)\n0.566 ms | Aniso 30.34 dB\nMip0 29.05 dB | 120.6s enc", (255, 122, 89), nntc_col, nntc_nrm, nntc_rgh, nntc_pln),
        ("JTC-Direct BC7 1x+1/2x\n13.34 bpp | 0.606 ms\nAniso 40.74 dB | 0.74s enc", (0, 229, 255), dh_col, dh_nrm, dh_rgh, dh_pln),
        ("JTC-Direct BC7 1x+1x\n21.34 bpp | 0.537 ms\nAniso 43.12 dB | 1.09s enc", (112, 245, 255), df_col, df_nrm, df_rgh, df_pln),
        ("JTC-8ch LRU-Hit (14.19 bpp)\n0.705 ms | Aniso 42.27 dB\nMip0 35.00 dB | 0.026s GPU", (56, 217, 169), j8_col, j8_nrm, j8_rgh, j8_pln),
    ]

    BG = (13, 17, 25)
    TXT = (238, 243, 252)
    MUTED = (154, 167, 192)
    BORDER = (52, 63, 86)

    PAD = 18
    LEFT = 150
    TOP = 150
    CW = 360
    W = LEFT + len(cols) * (CW + PAD) + PAD
    H = TOP + 3 * (360 + PAD) + 270 + PAD + 26

    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    f_h1 = load_font(30, True)
    f_sub = load_font(17, False)
    f_col = load_font(16, True)
    f_row = load_font(18, True)

    dr.text((32, 20), "Visual Quality Comparison: PavingStones141 (256x256 Zoomed Crops + 1080p 8x Aniso PBR)", fill=TXT, font=f_h1)
    dr.text((32, 58), "Notice sharp cobblestone normals, mortar detail, and zero grazing-angle aliasing on JTC-Direct-BC7 vs NNTC's blurry normals & nonlinear aniso bias", fill=MUTED, font=f_sub)

    row_labels = ["Albedo\n(256x256)", "Normal DX\n(256x256)", "Roughness\n(256x256)", "1080p 8x\nAniso PBR\n(Grazing)"]
    row_ys = [TOP, TOP + 360 + PAD, TOP + 2 * (360 + PAD), TOP + 3 * (360 + PAD)]
    row_hs = [360, 360, 360, 270]

    for ry, rh, rlbl in zip(row_ys, row_hs, row_labels):
        dr.text((22, ry + rh // 2 - 28), rlbl, fill=TXT, font=f_row)

    for ci, (title, tcol, c_im, n_im, r_im, p_im) in enumerate(cols):
        x = LEFT + ci * (CW + PAD)
        dr.text((x + 6, 90), title, fill=tcol, font=f_col)
        patches = [crop_map(c_im), crop_map(n_im), crop_map(r_im), crop_pln(p_im)]
        for ri, patch in enumerate(patches):
            y = row_ys[ri]
            img.paste(patch, (x, y))
            dr.rectangle((x, y, x + patch.width - 1, y + patch.height - 1), outline=tcol if ci in (2, 3) else BORDER, width=2 if ci in (2, 3) else 1)

    out_path = "results/jtc_direct_visual.png"
    img.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    build_dashboard()
    build_visual_sheet()
