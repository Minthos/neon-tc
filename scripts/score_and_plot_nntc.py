#!/usr/bin/env python3
"""Unified NNTC + JTC-8ch + HW-BCn scoring and publication-grade visualization."""

import csv
import json
import math
import os
import re
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/tmp/nntc/tools")
import dds_decode  # NNTC's own independent reference decoder

os.makedirs("results", exist_ok=True)


def load_rgb8(path):
    """Match stb_image load_rgb8: 16-bit grayscale PNGs use top byte (>> 8), all others RGB."""
    im = Image.open(path)
    if im.mode.startswith("I"):
        arr = np.asarray(im)
        arr = (arr >> 8).astype(np.uint8) if arr.max() > 255 else arr.astype(np.uint8)
        return np.stack([arr, arr, arr], axis=-1)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def psnr_u8(a, b):
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.99 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def normal_ang_deg(ref_rgb, rec_rgb):
    a = (ref_rgb.astype(np.float64) / 255.0) * 2.0 - 1.0
    b = (rec_rgb.astype(np.float64) / 255.0) * 2.0 - 1.0
    al = np.linalg.norm(a, axis=-1, keepdims=True)
    bl = np.linalg.norm(b, axis=-1, keepdims=True)
    a = np.divide(a, np.maximum(al, 1e-6))
    b = np.divide(b, np.maximum(bl, 1e-6))
    dp = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    return float(np.mean(np.degrees(np.arccos(dp))))


def box_down_u8(arr):
    h, w = arr.shape[:2]
    nh, nw = max(1, h // 2), max(1, w // 2)
    a = arr[: nh * 2, : nw * 2].astype(np.float64)
    if arr.ndim == 3:
        out = 0.25 * (a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2])
    else:
        out = 0.25 * (a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2])
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def decode_nntc_level(meta, z0_lv, z1_lv):
    """Exact NNTC decode at one mip level (matches viewer_vk/bin/view.frag & dds_decode.py)."""
    h, w, _ = z0_lv.shape
    h1, w1, c1 = z1_lv.shape
    c0 = meta["decoder"]["C0"]

    # Bilinear upsample of level 1 at pixel centres with clamp-to-edge (exact GPU sampler)
    ys = (np.arange(h, dtype=np.float64) + 0.5) * (h1 / h) - 0.5
    xs = (np.arange(w, dtype=np.float64) + 0.5) * (w1 / w) - 0.5
    y0 = np.clip(np.floor(ys).astype(np.int64), 0, h1 - 1)
    x0 = np.clip(np.floor(xs).astype(np.int64), 0, w1 - 1)
    y1 = np.clip(y0 + 1, 0, h1 - 1)
    x1 = np.clip(x0 + 1, 0, w1 - 1)
    wy = np.clip(ys - np.floor(ys), 0.0, 1.0)[:, None, None]
    wx = np.clip(xs - np.floor(xs), 0.0, 1.0)[None, :, None]

    # When ys < 0 or ys >= h1-1, clamp-to-edge repeats border texel
    wy = np.where((ys < 0) | (ys >= h1 - 1), 0.0, wy[:, 0, 0])[:, None, None]
    wx = np.where((xs < 0) | (xs >= w1 - 1), 0.0, wx[0, :, 0])[None, :, None]

    c00 = z1_lv[y0[:, None], x0[None, :]]
    c10 = z1_lv[y0[:, None], x1[None, :]]
    c01 = z1_lv[y1[:, None], x0[None, :]]
    c11 = z1_lv[y1[:, None], x1[None, :]]
    z1_up = (1.0 - wy) * ((1.0 - wx) * c00 + wx * c10) + wy * ((1.0 - wx) * c01 + wx * c11)

    terms = meta["decoder"]["terms"].split()
    feats = []
    if "a" in terms:
        feats.append(z1_up[:, :, :c1])
    if "b" in terms:
        feats.append(z0_lv[:, :, :c0])
    if "sc" in terms:
        for i in range(c0):
            feats.append(z0_lv[:, :, i : i + 1] * z1_up[:, :, :c1])
    phi = np.concatenate(feats, axis=-1)  # (h, w, nin)

    L0 = meta["decoder"]["layers"][0]
    W = np.asarray(L0["weights"], dtype=np.float64).reshape(L0["rows"], L0["cols"])
    b = np.asarray(L0["bias"], dtype=np.float64)
    out = np.tensordot(phi, W.T, axes=([-1], [0])) + b  # (h, w, nout)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def load_nntc_decoded_mips(json_path, max_mips=4):
    meta = json.load(open(json_path, "r"))
    d = os.path.dirname(json_path)
    t0, t1 = meta["textures"][0], meta["textures"][1]

    # Exact total asset bytes on disk / VRAM
    total_bytes = os.path.getsize(json_path)
    if "files" in t0:
        lvs0_parts = []
        for fobj in t0["files"]:
            fp = os.path.join(d, fobj["file"])
            total_bytes += os.path.getsize(fp)
            lvs, ch, dxgi = dds_decode.read_dds(fp)
            lvs0_parts.append(lvs)
        lvs0 = [np.concatenate([p[m] for p in lvs0_parts], axis=-1) for m in range(len(lvs0_parts[0]))]
        comp0 = True
    else:
        fp = os.path.join(d, t0["file"])
        total_bytes += os.path.getsize(fp)
        lvs0, ch, dxgi = dds_decode.read_dds(fp)
        comp0 = dxgi in (80, 83)

    fp1 = os.path.join(d, t1["file"])
    total_bytes += os.path.getsize(fp1)
    lvs1, _, dxgi1 = dds_decode.read_dds(fp1)
    comp1 = dxgi1 in (80, 83)

    z0 = dds_decode.dequantise(lvs0, t0, compressed=comp0)
    z1 = dds_decode.dequantise(lvs1, t1, compressed=comp1)

    nm = min(max_mips, len(z0), len(z1))
    mips = [decode_nntc_level(meta, z0[m], z1[m]) for m in range(nm)]
    w = meta["source"]["width"]
    h = meta["source"]["height"]
    # Total mip-chain bpp including json metadata
    total_bpp = (total_bytes * 8.0) / (w * h)
    # Also exact GPU texture VRAM bpp (excluding 7 KB json)
    vram_bytes = total_bytes - os.path.getsize(json_path)
    vram_bpp = (vram_bytes * 8.0) / (w * h)
    return meta, mips, total_bpp, vram_bpp, w, h


def parse_log_time(log_path):
    if not log_path or not os.path.exists(log_path):
        return 0.0
    txt = open(log_path, "r").read()
    m = re.search(r"time\s+([0-9.]+)\s+s\s+total", txt)
    return float(m.group(1)) if m else 0.0


def score_nntc_all():
    # Ground-truth channel stacks: (alb[3], nrm[3], ch5[1], ch6[1], ch7[1] or None)
    mats = {
        "m1_m4_512": {
            "alb": load_rgb8("/tmp/nntc/examples/m3.png"),
            "nrm": load_rgb8("/tmp/nntc/examples/m1.png"),
            "ch5": load_rgb8("/tmp/nntc/examples/m2.png")[:, :, 0],
            "ch6": load_rgb8("/tmp/nntc/examples/m4.png")[:, :, 0],
            "ch7": None,
        },
        "PavingStones141_1K": {
            "alb": load_rgb8("/tmp/nntc/examples/PavingStones141_1K-PNG_Color.png"),
            "nrm": load_rgb8("/tmp/nntc/examples/PavingStones141_1K-PNG_NormalDX.png"),
            "ch5": load_rgb8("/tmp/nntc/examples/PavingStones141_1K-PNG_Roughness.png")[:, :, 0],
            "ch6": load_rgb8("/tmp/nntc/examples/PavingStones141_1K-PNG_AmbientOcclusion.png")[:, :, 0],
            "ch7": load_rgb8("/tmp/nntc/examples/PavingStones141_1K-PNG_Displacement.png")[:, :, 0],
        },
        "Sponza_mat17_1K": {
            "alb": load_rgb8("/tmp/nntc_bench_src/sponza17_alb.png"),
            "nrm": load_rgb8("/tmp/nntc_bench_src/sponza17_nrm.png"),
            "ch5": load_rgb8("/tmp/nntc_bench_src/sponza17_orm.png")[:, :, 1],
            "ch6": load_rgb8("/tmp/nntc_bench_src/sponza17_orm.png")[:, :, 2],
            "ch7": None,
        },
    }

    # Build GT mip 0..3 for each material
    gt_mips = {}
    for mname, md in mats.items():
        chain = [md]
        for _ in range(3):
            prev = chain[-1]
            chain.append({
                "alb": box_down_u8(prev["alb"]),
                "nrm": box_down_u8(prev["nrm"]),
                "ch5": box_down_u8(prev["ch5"]),
                "ch6": box_down_u8(prev["ch6"]),
                "ch7": box_down_u8(prev["ch7"]) if prev["ch7"] is not None else None,
            })
        gt_mips[mname] = chain

    # Mapping of NNTC output slices to (alb, nrm, ch5, ch6, ch7)
    def extract_channels(mat_name, layout, arr):
        if mat_name == "m1_m4_512":
            # inputs: t0=m1(Nrm), t1=m2(ch5), t2=m3(Alb), t3=m4(ch6)
            return arr[:, :, 6:9], arr[:, :, 0:3], arr[:, :, 3], arr[:, :, 9], None
        elif mat_name == "PavingStones141_1K" and layout == "5tex":
            # inputs: t0=Color, t1=NormalDX, t2=Rough, t3=AO, t4=Disp
            return arr[:, :, 0:3], arr[:, :, 3:6], arr[:, :, 6], arr[:, :, 9], arr[:, :, 12]
        elif mat_name == "PavingStones141_1K" and layout == "3tex":
            # inputs: t0=Color, t1=NormalDX, t2=[Rough, AO, Disp]
            return arr[:, :, 0:3], arr[:, :, 3:6], arr[:, :, 6], arr[:, :, 7], arr[:, :, 8]
        elif mat_name == "Sponza_mat17_1K":
            # inputs: t0=Alb, t1=Nrm, t2=ORM([O,R,M])
            return arr[:, :, 0:3], arr[:, :, 3:6], arr[:, :, 7], arr[:, :, 8], None
        raise ValueError(mat_name)

    cases = [
        ("m1_m4_512", "NNTC", "c0=1,c1=2", "4tex", "/tmp/nntc_bench_out/m1_m4_c1c2.json", "/tmp/nntc_bench_out/m1_m4_c1c2.log"),
        ("m1_m4_512", "NNTC", "c0=1,c1=4", "4tex", "/tmp/nntc_bench_out/m1_m4_c1c4.json", "/tmp/nntc_bench_out/m1_m4_c1c4.log"),
        ("m1_m4_512", "NNTC", "c0=2,c1=4", "4tex", "/tmp/nntc_bench_out/m1_m4_c2c4.json", "/tmp/nntc_bench_out/m1_m4_c2c4.log"),
        ("m1_m4_512", "NNTC", "c0=3,c1=4", "4tex", "/tmp/nntc/examples/m1_m4_c0_3_c1_4_nntc.json", None),
        ("m1_m4_512", "NNTC", "c0=4,c1=4", "4tex", "/tmp/nntc_bench_out/m1_m4_c4c4.json", "/tmp/nntc_bench_out/m1_m4_c4c4.log"),

        ("PavingStones141_1K", "NNTC", "c0=1,c1=2", "5tex", "/tmp/nntc_bench_out/paving_c1c2.json", "/tmp/nntc_bench_out/paving_c1c2.log"),
        ("PavingStones141_1K", "NNTC", "c0=1,c1=4", "5tex", "/tmp/nntc_bench_out/paving_c1c4.json", "/tmp/nntc_bench_out/paving_c1c4.log"),
        ("PavingStones141_1K", "NNTC", "c0=2,c1=4", "5tex", "/tmp/nntc_bench_out/paving_c2c4.json", "/tmp/nntc_bench_out/paving_c2c4.log"),
        ("PavingStones141_1K", "NNTC", "c0=3,c1=4", "5tex", "/tmp/nntc_bench_out/paving_c3c4.json", "/tmp/nntc_bench_out/paving_c3c4.log"),
        ("PavingStones141_1K", "NNTC", "c0=4,c1=4", "5tex", "/tmp/nntc/examples/pavingstones141_1k_c0_4_nntc.json", None),
        ("PavingStones141_1K", "NNTC-3tex", "c0=2,c1=4(3tex)", "3tex", "/tmp/nntc_bench_out/paving_packed_c2c4.json", "/tmp/nntc_bench_out/paving_packed_c2c4.log"),

        ("Sponza_mat17_1K", "NNTC", "c0=1,c1=4", "3tex", "/tmp/nntc_bench_out/sponza17_c1c4.json", "/tmp/nntc_bench_out/sponza17_c1c4.log"),
        ("Sponza_mat17_1K", "NNTC", "c0=2,c1=4", "3tex", "/tmp/nntc_bench_out/sponza17_c2c4.json", "/tmp/nntc_bench_out/sponza17_c2c4.log"),
        ("Sponza_mat17_1K", "NNTC", "c0=3,c1=4", "3tex", "/tmp/nntc_bench_out/sponza17_c3c4.json", "/tmp/nntc_bench_out/sponza17_c3c4.log"),
    ]

    rows = []
    for mat_name, codec, cfg, layout, jpath, lpath in cases:
        if not os.path.exists(jpath):
            print(f"[SKIP] Missing {jpath}")
            continue
        meta, mips, total_bpp, vram_bpp, w, h = load_nntc_decoded_mips(jpath, max_mips=4)
        enc_s = parse_log_time(lpath)

        gt0 = gt_mips[mat_name][0]
        alb, nrm, c5, c6, c7 = extract_channels(mat_name, layout, mips[0])

        # Save PavingStones141 Mip-0 decoded PNGs for visual comparison
        if mat_name == "PavingStones141_1K" and cfg in ("c0=1,c1=4", "c0=2,c1=4", "c0=4,c1=4"):
            tag = cfg.replace("=", "").replace(",", "_")
            Image.fromarray(alb).save(f"results/paving_nntc_{tag}_color.png")
            Image.fromarray(nrm).save(f"results/paving_nntc_{tag}_normal.png")
            Image.fromarray(np.stack([c5, c5, c5], axis=-1)).save(f"results/paving_nntc_{tag}_rough.png")

        alb_p = psnr_u8(gt0["alb"], alb)
        nrm_rgb_p = psnr_u8(gt0["nrm"], nrm)
        nrm_xy_p = psnr_u8(gt0["nrm"][:, :, :2], nrm[:, :, :2])
        nrm_ang = normal_ang_deg(gt0["nrm"], nrm)
        c5_p = psnr_u8(gt0["ch5"], c5)
        c6_p = psnr_u8(gt0["ch6"], c6)
        c7_p = psnr_u8(gt0["ch7"], c7) if c7 is not None else 99.99

        def active_avg_psnr(gt_lv, rec_lv):
            ra, rn, r5, r6, r7 = extract_channels(mat_name, layout, rec_lv)
            parts = [
                (gt_lv["alb"].astype(np.float64) - ra.astype(np.float64)) ** 2,
                (gt_lv["nrm"][:, :, :2].astype(np.float64) - rn[:, :, :2].astype(np.float64)) ** 2,
                (gt_lv["ch5"].astype(np.float64) - r5.astype(np.float64))[:, :, None] ** 2,
                (gt_lv["ch6"].astype(np.float64) - r6.astype(np.float64))[:, :, None] ** 2,
            ]
            if r7 is not None:
                parts.append((gt_lv["ch7"].astype(np.float64) - r7.astype(np.float64))[:, :, None] ** 2)
            mse = float(np.mean(np.concatenate(parts, axis=-1)))
            return 99.99 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)

        avg8_p = active_avg_psnr(gt0, mips[0])
        m1_p = active_avg_psnr(gt_mips[mat_name][1], mips[1]) if len(mips) > 1 else 0.0
        m2_p = active_avg_psnr(gt_mips[mat_name][2], mips[2]) if len(mips) > 2 else 0.0
        m3_p = active_avg_psnr(gt_mips[mat_name][3], mips[3]) if len(mips) > 3 else 0.0

        row = {
            "material": mat_name, "codec": codec, "config": cfg,
            "width": w, "height": h, "total_bpp": round(total_bpp, 3),
            "vram_bpp": round(vram_bpp, 3), "enc_s": round(enc_s, 2),
            "alb_psnr": round(alb_p, 2), "nrm_rgb_psnr": round(nrm_rgb_p, 2),
            "nrm_xy_psnr": round(nrm_xy_p, 2), "nrm_ang_deg": round(nrm_ang, 2),
            "ch5_psnr": round(c5_p, 2), "ch6_psnr": round(c6_p, 2), "ch7_psnr": round(c7_p, 2),
            "avg8_psnr": round(avg8_p, 2),
            "mip1_psnr": round(m1_p, 2), "mip2_psnr": round(m2_p, 2), "mip3_psnr": round(m3_p, 2),
        }
        rows.append(row)
        print(
            f"{mat_name:18s} | {codec:9s} {cfg:15s} | {total_bpp:5.2f} bpp ({enc_s:5.1f}s) | "
            f"Alb {alb_p:5.2f} | NrmRGB {nrm_rgb_p:5.2f} (XY {nrm_xy_p:5.2f}, {nrm_ang:4.2f} deg) | "
            f"Ch5 {c5_p:5.2f} | Ch6 {c6_p:5.2f} | Ch7 {c7_p:5.2f} | Avg {avg8_p:5.2f} dB | "
            f"M1-3: {m1_p:.1f}/{m2_p:.1f}/{m3_p:.1f}"
        )

    with open("results/nntc_vs_jtc_nntc_rd.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# Publication-Grade PIL Charts
# ---------------------------------------------------------------------------
def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def build_dashboard(nntc_rows):
    jtc_rows = list(csv.DictReader(open("results/nntc_vs_jtc_jtc_rd.csv")))
    rt_rows = []
    with open("results/nntc_vs_jtc_runtime.csv") as f:
        next(f)  # skip header
        for line in f:
            line = line.strip()
            if not line:
                continue
            mode, ms, gpx, psnr = line.rsplit(",", 3)
            rt_rows.append({"mode": mode, "shader_ms": ms, "gpx_per_sec": gpx, "aniso_psnr_db": psnr})

    W, H = 2200, 1460
    BG = (15, 18, 26)
    CARD = (24, 29, 41)
    GRID = (45, 53, 72)
    TXT = (235, 240, 250)
    MUTED = (155, 168, 192)
    C_JTC = (56, 217, 169)     # emerald/teal
    C_NNTC = (255, 135, 84)    # coral/orange
    C_NNTC3 = (255, 209, 102)  # gold
    C_BCN = (130, 170, 255)    # sky blue
    C_UNCOMP = (176, 132, 247) # lavender

    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    f_h1 = load_font(32, True)
    f_sub = load_font(18, False)
    f_h2 = load_font(22, True)
    f_lbl = load_font(16, True)
    f_sm = load_font(14, False)
    f_xs = load_font(13, False)

    dr.text((40, 22), "JTC-8ch (Vulkan GPU) vs. NNTC (richgel999/nntc) vs. Hardware BCn", fill=TXT, font=f_h1)
    dr.text((40, 62), "Measured head-to-head on NVIDIA GeForce GTX 1650 (4 GB VRAM) + Ryzen 7 5800HS | Exact total mip-chain bpp & 8-bit unweighted PSNR", fill=MUTED, font=f_sub)

    def draw_card(x0, y0, x1, y1, title, subtitle):
        dr.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=CARD, outline=(55, 65, 88), width=2)
        dr.text((x0 + 22, y0 + 16), title, fill=TXT, font=f_h2)
        dr.text((x0 + 22, y0 + 46), subtitle, fill=MUTED, font=f_sm)

    # ------------------------------------------------------------------
    # PANEL A: Rate-Distortion Curves (PavingStones141 1K + Sponza mat_17 1K)
    # ------------------------------------------------------------------
    draw_card(36, 105, 1085, 760,
              "A. Rate-Distortion: Combined Active-Channel PSNR vs. Total Mip-Chain bpp",
              "Solid = PavingStones141 (1K, 8 ch) | Dashed = Sponza mat_17 (1K, 7 ch) | Higher & further left is better")

    px0, py0, px1, py1 = 115, 195, 1045, 690
    xmin, xmax = 4.0, 34.0
    ymin, ymax = 25.0, 44.5

    def to_xy(bpp, psnr):
        x = px0 + (bpp - xmin) / (xmax - xmin) * (px1 - px0)
        y = py1 - (psnr - ymin) / (ymax - ymin) * (py1 - py0)
        return (int(round(x)), int(round(y)))

    for yv in range(26, 45, 2):
        _, yy = to_xy(xmin, yv)
        dr.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
        dr.text((px0 - 52, yy - 8), f"{yv} dB", fill=MUTED, font=f_sm)
    for xv in range(4, 35, 4):
        xx, _ = to_xy(xv, ymin)
        dr.line([(xx, py0), (xx, py1)], fill=GRID, width=1)
        dr.text((xx - 14, py1 + 8), f"{xv}", fill=MUTED, font=f_sm)
    dr.rectangle([px0, py0, px1, py1], outline=(90, 104, 130), width=2)
    dr.text((px0 + 360, py1 + 32), "Total Bitrate Including Mip Chain (bpp)", fill=TXT, font=f_lbl)

    def draw_dashed(pts, color, width=3, dash=10):
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist < 1:
                continue
            steps = max(1, int(dist / dash))
            for s in range(0, steps, 2):
                t0 = s / steps
                t1 = min(1.0, (s + 1) / steps)
                dr.line([(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0),
                         (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)], fill=color, width=width)

    def plot_curve(pts_raw, color, dashed=False, marker="circle", labels=None):
        pts_raw = sorted(pts_raw, key=lambda t: t[0])
        pts = [to_xy(b, p) for b, p, _ in pts_raw]
        if len(pts) >= 2:
            if dashed:
                draw_dashed(pts, color, width=3)
            else:
                dr.line(pts, fill=color, width=4)
        for (b, p, lbl), (x, y) in zip(pts_raw, pts):
            if marker == "circle":
                dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=color, outline=BG, width=2)
            elif marker == "square":
                dr.rectangle([x - 6, y - 6, x + 6, y + 6], fill=color, outline=BG, width=2)
            elif marker == "diamond":
                dr.polygon([(x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y)], fill=color, outline=BG)
            if labels and lbl:
                dr.text((x + 8, y - 16), lbl, fill=color, font=f_xs)

    # Extract curves
    jtc_pav = [(float(r["total_bpp"]), float(r["avg8_psnr"]), "") for r in jtc_rows if r["material"] == "PavingStones141_1K" and r["codec"] == "JTC-8ch"]
    jtc_spz = [(float(r["total_bpp"]), float(r["avg8_psnr"]), "") for r in jtc_rows if r["material"] == "Sponza_mat17_1K" and r["codec"] == "JTC-8ch"]
    nntc_pav = [(float(r["total_bpp"]), float(r["avg8_psnr"]), r["config"].replace("c0=", "c").replace(",c1=", "/")) for r in nntc_rows if r["material"] == "PavingStones141_1K" and r["codec"] == "NNTC"]
    nntc_pav3 = [(float(r["total_bpp"]), float(r["avg8_psnr"]), "3-tex") for r in nntc_rows if r["material"] == "PavingStones141_1K" and r["codec"] == "NNTC-3tex"]
    nntc_spz = [(float(r["total_bpp"]), float(r["avg8_psnr"]), "") for r in nntc_rows if r["material"] == "Sponza_mat17_1K" and r["codec"] == "NNTC"]
    bcn_pav = [(float(r["total_bpp"]), float(r["avg8_psnr"]), r["config"]) for r in jtc_rows if r["material"] == "PavingStones141_1K" and r["codec"] == "HW-BCn"]

    plot_curve(jtc_pav, C_JTC, dashed=False, marker="circle")
    plot_curve(jtc_spz, (36, 175, 138), dashed=True, marker="circle")
    plot_curve(nntc_pav, C_NNTC, dashed=False, marker="square", labels=True)
    plot_curve(nntc_spz, (215, 100, 58), dashed=True, marker="square")
    if nntc_pav3:
        plot_curve(nntc_pav3, C_NNTC3, dashed=False, marker="diamond", labels=True)
    for b, p, lbl in bcn_pav:
        x, y = to_xy(b, p)
        dr.polygon([(x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y)], fill=C_BCN, outline=BG)
        dr.text((x - 155, y - 24), f"HW {lbl} ({p:.1f} dB)", fill=C_BCN, font=f_xs)

    # Annotate gap at ~13.3-14.2 bpp on PavingStones141
    p_n2 = [r for r in nntc_rows if r["material"] == "PavingStones141_1K" and r["config"] == "c0=2,c1=4"]
    p_j45 = [r for r in jtc_rows if r["material"] == "PavingStones141_1K" and r["config"] == "q=0.045"]
    if p_n2 and p_j45:
        x1, y1 = to_xy(float(p_n2[0]["total_bpp"]), float(p_n2[0]["avg8_psnr"]))
        x2, y2 = to_xy(float(p_j45[0]["total_bpp"]), float(p_j45[0]["avg8_psnr"]))
        dr.line([(x1, y1), (x1, y2)], fill=(255, 255, 255), width=2)
        gain = float(p_j45[0]["avg8_psnr"]) - float(p_n2[0]["avg8_psnr"])
        dr.text((x1 + 10, (y1 + y2) // 2 - 8), f"+{gain:.1f} dB at ~14 bpp", fill=(255, 255, 255), font=f_lbl)

    # Legend in Panel A
    leg_x, leg_y = px0 + 18, py0 + 12
    dr.rounded_rectangle([leg_x, leg_y, leg_x + 335, leg_y + 135], radius=8, fill=(18, 22, 32), outline=(65, 76, 100))
    leg_items = [
        (C_JTC, "JTC-8ch — PavingStones141 (solid)"),
        ((36, 175, 138), "JTC-8ch — Sponza mat_17 (dashed)"),
        (C_NNTC, "NNTC — PavingStones141 5-tex (solid)"),
        ((215, 100, 58), "NNTC — Sponza mat_17 3-tex (dashed)"),
        (C_NNTC3, "NNTC — PavingStones141 3-tex packed"),
    ]
    for idx, (col, txt) in enumerate(leg_items):
        yy = leg_y + 12 + idx * 24
        dr.rectangle([leg_x + 12, yy + 3, leg_x + 28, yy + 13], fill=col)
        dr.text((leg_x + 36, yy), txt, fill=TXT, font=f_xs)

    # ------------------------------------------------------------------
    # PANEL B: Per-Channel Breakdown at Matched ~13.3-14.2 bpp (PavingStones141)
    # ------------------------------------------------------------------
    draw_card(1115, 105, 2164, 760,
              "B. Per-Map Quality on PavingStones141 at Matched ~14 bpp vs. NNTC Max (24 bpp)",
              "JTC-8ch q=0.045 (14.2 bpp) vs. NNTC default c0=2,c1=4 (13.3 bpp, 5-tex & 3-tex) vs. NNTC c0=4,c1=4 (24.0 bpp)")

    bx0, by0, bx1, by1 = 1175, 210, 2130, 675
    j45 = next(r for r in jtc_rows if r["material"] == "PavingStones141_1K" and r["config"] == "q=0.045")
    n2_5 = next(r for r in nntc_rows if r["material"] == "PavingStones141_1K" and r["config"] == "c0=2,c1=4")
    n2_3 = next((r for r in nntc_rows if r["material"] == "PavingStones141_1K" and r["codec"] == "NNTC-3tex"), None)
    n4_5 = next(r for r in nntc_rows if r["material"] == "PavingStones141_1K" and r["config"] == "c0=4,c1=4")

    cats = [
        ("Albedo\n(RGB)", "alb_psnr"),
        ("Normal\n(XY)", "nrm_xy_psnr"),
        ("Roughness", "ch5_psnr"),
        ("AO", "ch6_psnr"),
        ("Displace", "ch7_psnr"),
        ("Avg 8-ch\n(Mip 0)", "avg8_psnr"),
        ("Mip 1\n(512²)", "mip1_psnr"),
    ]
    series = [
        ("JTC-8ch (14.2 bpp)", j45, C_JTC),
        ("NNTC c2/4 5-tex (13.3 bpp)", n2_5, C_NNTC),
    ]
    if n2_3:
        series.append(("NNTC c2/4 3-tex (13.3 bpp)", n2_3, C_NNTC3))
    series.append(("NNTC c4/4 Max (24.0 bpp)", n4_5, C_UNCOMP))

    b_ymin, b_ymax = 20.0, 44.0
    for yv in range(20, 45, 4):
        yy = int(by1 - (yv - b_ymin) / (b_ymax - b_ymin) * (by1 - by0))
        dr.line([(bx0, yy), (bx1, yy)], fill=GRID, width=1)
        dr.text((bx0 - 48, yy - 8), f"{yv}", fill=MUTED, font=f_sm)
    dr.rectangle([bx0, by0, bx1, by1], outline=(90, 104, 130), width=2)

    grp_w = (bx1 - bx0) / len(cats)
    bar_w = int(grp_w / (len(series) + 1.2))
    for ci, (cname, key) in enumerate(cats):
        gx = bx0 + ci * grp_w + 14
        for si, (sname, rdict, col) in enumerate(series):
            val = float(rdict[key])
            x_l = int(gx + si * (bar_w + 3))
            x_r = x_l + bar_w
            y_t = int(by1 - (min(b_ymax, max(b_ymin, val)) - b_ymin) / (b_ymax - b_ymin) * (by1 - by0))
            dr.rectangle([x_l, y_t, x_r, by1], fill=col)
            dr.text((x_l - 1, y_t - 16), f"{val:.1f}", fill=col, font=f_xs)
        dr.text((int(gx + 6), by1 + 8), cname, fill=TXT, font=f_sm)

    # Legend Panel B + Normal Angular Error callout
    lx = bx0 + 10
    for si, (sname, rdict, col) in enumerate(series):
        xx = lx + si * 235
        dr.rectangle([xx, by0 - 28, xx + 14, by0 - 14], fill=col)
        dr.text((xx + 20, by0 - 30), sname, fill=TXT, font=f_xs)

    ang_txt = (
        f"Normal Mean Angular Error:  JTC-8ch 14.2bpp = {float(j45['nrm_ang_deg']):.2f}°  |  "
        f"NNTC c2/4 5-tex = {float(n2_5['nrm_ang_deg']):.2f}°  |  "
        + (f"NNTC c2/4 3-tex = {float(n2_3['nrm_ang_deg']):.2f}°  |  " if n2_3 else "")
        + f"NNTC c4/4 24bpp = {float(n4_5['nrm_ang_deg']):.2f}°"
    )
    dr.text((bx0, by1 + 52), ang_txt, fill=(255, 225, 140), font=f_sm)

    # ------------------------------------------------------------------
    # PANEL C: Real GTX 1650 Runtime Shader Speed & Anisotropic PBR PSNR
    # ------------------------------------------------------------------
    draw_card(36, 790, 1085, 1425,
              "C. Real GTX 1650 Runtime Shader (1920×1080, 8× Aniso Perspective PBR)",
              "Bars = GPU compute shader time (ms, lower is faster) | Badges = Rendered Aniso PBR PSNR vs Uncompressed GT")

    cx0, cy0, cx1, cy1 = 350, 875, 1030, 1365
    max_ms = max(float(r["shader_ms"]) for r in rt_rows) * 1.25
    row_h = (cy1 - cy0) / max(1, len(rt_rows))

    for i, r in enumerate(rt_rows):
        mode = r["mode"]
        ms = float(r["shader_ms"])
        psnr = float(r["aniso_psnr_db"])
        y_mid = int(cy0 + (i + 0.5) * row_h)
        bh = int(row_h * 0.56)

        if "Uncomp" in mode:
            col = C_UNCOMP
        elif "JTC" in mode:
            col = C_JTC
        elif "3-tex" in mode:
            col = C_NNTC3
        else:
            col = C_NNTC

        short = (
            mode.replace("c0=1 c1=4", "c1/4")
            .replace("c0=2 c1=4", "c2/4")
            .replace("c0=3 c1=4", "c3/4")
            .replace("c0=4 c1=4", "c4/4")
            .replace(", fast vec4, bias+2", ", fast vec4")
        )
        dr.text((54, y_mid - 9), short, fill=TXT, font=f_sm)

        bw = int((ms / max_ms) * (cx1 - cx0 - 150))
        dr.rounded_rectangle([cx0, y_mid - bh // 2, cx0 + bw, y_mid + bh // 2], radius=5, fill=col)
        badge = "GT (Ref)" if psnr > 90 else f"Aniso PSNR: {psnr:.2f} dB"
        dr.text((cx0 + bw + 10, y_mid - 9), f"{ms:.3f} ms  |  {badge}", fill=TXT, font=f_sm)

    dr.line([(cx0, cy0 - 10), (cx0, cy1 + 5)], fill=(110, 125, 155), width=2)
    dr.text((54, 1384), "* JTC-8ch measures steady-state LRU-hit shading (2× RGBA8 texGrad + 8×8 PCA); NNTC needs zero LRU cache or tile-decode pass.", fill=MUTED, font=f_xs)

    # ------------------------------------------------------------------
    # PANEL D: Full-Scene 4K Bistro VRAM Footprint & Encode Speed
    # ------------------------------------------------------------------
    draw_card(1115, 790, 2164, 1425,
              "D. Full-Scene Scale: 4K Amazon Bistro (196 PBR Materials, 819.8 Mpx)",
              "Total GPU VRAM footprint (including mip chains + JTC-8ch 105 MB fixed LRU pool) & estimated encode time")

    dx0, dy0, dx1, dy1 = 1365, 880, 2120, 1270
    # 819.8 Mpx * bpp / 8 / 1024^2 = MB
    # Wait: 819.8e6 pixels: 1 bpp = 819.8e6 / 8 / (1024*1024) = 97.73 MB!
    mpx_bistro = 819.8e6
    mb_per_bpp = mpx_bistro / 8.0 / (1024.0 * 1024.0)  # 97.73 MB per bpp

    vram_bars = [
        ("Uncompressed (128 bpp)", 128.0 * mb_per_bpp, C_UNCOMP, "12.5 GB — OOM on 4–8 GB GPUs"),
        ("HW BC7+BC5+BC7 (32 bpp)", 32.0 * mb_per_bpp, C_BCN, "3.13 GB — No cross-map compression"),
        ("NNTC c0=4,c1=4 (24.0 bpp)", 24.0 * mb_per_bpp, (220, 95, 70), "2.35 GB | Zero LRU | ~20–60 min RTX 5090"),
        ("NNTC c0=2,c1=4 (13.3 bpp)", 13.33 * mb_per_bpp, C_NNTC, "1.30 GB | Zero LRU | ~8–25 min RTX 5090"),
        ("NNTC c0=1,c1=4 (8.0 bpp)", 8.0 * mb_per_bpp, C_NNTC3, "782 MB  | Zero LRU | Lower fidelity"),
        ("JTC-8ch (5.77 bpp + LRU)", 591.8 + 104.9, C_JTC, "697 MB (592 MB + 105 MB LRU) | 3.5 s GTX 1650"),
    ]
    vmax = 3500.0  # cap visual scale at 3.5 GB with break indicator for 12.5 GB
    rh = (dy1 - dy0) / len(vram_bars)
    for i, (lbl, mb, col, note) in enumerate(vram_bars):
        ym = int(dy0 + (i + 0.5) * rh)
        bh = int(rh * 0.56)
        dr.text((1135, ym - 9), lbl, fill=TXT, font=f_sm)
        capped = min(mb, vmax)
        bw = int((capped / vmax) * (dx1 - dx0 - 290))
        dr.rounded_rectangle([dx0, ym - bh // 2, dx0 + bw, ym + bh // 2], radius=5, fill=col)
        if mb > vmax:
            dr.text((dx0 + bw - 34, ym - 9), ">>>", fill=BG, font=f_lbl)
        dr.text((dx0 + bw + 10, ym - 9), note, fill=TXT, font=f_xs)

    dr.line([(dx0, dy0 - 8), (dx0, dy1 + 4)], fill=(110, 125, 155), width=2)

    # Bottom Engineering Tradeoff Callout Box inside Panel D
    dr.rounded_rectangle([1138, 1288, 2140, 1405], radius=10, fill=(18, 22, 32), outline=(65, 76, 100))
    dr.text((1156, 1298), "Key Architectural Tradeoff:", fill=(255, 225, 140), font=f_lbl)
    dr.text((1156, 1324), "• JTC-8ch wins RD (+3–7 dB at matched bpp), variable bitrate, linear aniso filtering, and GPU encode (236 Mpx/s GTX 1650).", fill=C_JTC, font=f_xs)
    dr.text((1156, 1348), "• NNTC wins zero-cache simplicity & peak fast-shader speed (0.57 ms): pure HW BC4/BC5 .dds, direct random access, no LRU.", fill=C_NNTC, font=f_xs)
    dr.text((1156, 1372), "• JTC-8ch amortizes its 105 MB fixed LRU pool across large scenes (196+ 4K mats); NNTC uses less VRAM on small scenes.", fill=MUTED, font=f_xs)

    out_path = "results/jtc_vs_nntc_dashboard.png"
    img.save(out_path)
    print(f"Saved {out_path}")


def build_visual_sheet():
    """Side-by-side zoomed crops of PavingStones141 (Color, Normal, Roughness, and Aniso Perspective PBR)."""
    cols_spec = [
        ("Uncompressed GT\n(128 bpp)",
         "/tmp/nntc/examples/PavingStones141_1K-PNG_Color.png",
         "/tmp/nntc/examples/PavingStones141_1K-PNG_NormalDX.png",
         "/tmp/nntc/examples/PavingStones141_1K-PNG_Roughness.png",
         "results/plane_uncomp_gt.ppm"),
        ("JTC-8ch q=0.090\n(8.7 bpp)",
         "results/paving_jtc8_q090_color.ppm",
         "results/paving_jtc8_q090_normal.ppm",
         "results/paving_jtc8_q090_rough.ppm",
         "results/plane_jtc8_q090.ppm"),
        ("NNTC c0=2,c1=4\n(13.3 bpp default)",
         "results/paving_nntc_c02_c14_color.png",
         "results/paving_nntc_c02_c14_normal.png",
         "results/paving_nntc_c02_c14_rough.png",
         "results/plane_nntc_c2c4_grad.ppm"),
        ("JTC-8ch q=0.045\n(14.2 bpp)",
         "results/paving_jtc8_q045_color.ppm",
         "results/paving_jtc8_q045_normal.ppm",
         "results/paving_jtc8_q045_rough.ppm",
         "results/plane_jtc8_q045.ppm"),
        ("NNTC c0=4,c1=4\n(24.0 bpp max)",
         "results/paving_nntc_c04_c14_color.png",
         "results/paving_nntc_c04_c14_normal.png",
         "results/paving_nntc_c04_c14_rough.png",
         "results/plane_nntc_c4c4_grad.ppm"),
    ]

    tile = 340
    gap = 18
    left_m = 158
    top_m = 115
    W = left_m + len(cols_spec) * (tile + gap) + 20
    H = top_m + 4 * (tile + gap) + 30

    BG = (15, 18, 26)
    TXT = (235, 240, 250)
    MUTED = (165, 178, 200)

    canvas = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(canvas)
    f_h1 = load_font(26, True)
    f_h2 = load_font(17, True)
    f_row = load_font(17, True)

    dr.text((28, 18), "Visual Comparison: PavingStones141 (1024×1024) — 256×256 1:1 Crops & 8× Anisotropic PBR Floor", fill=TXT, font=f_h1)
    dr.text((28, 52), "Note sharpness of mortar edges, micro-stone normal detail, and oblique perspective specular highlights at matched bitrates", fill=MUTED, font=load_font(15))

    row_labels = ["Color\n(256² crop)", "NormalDX\n(256² crop)", "Roughness\n(256² crop)", "8× Aniso PBR\n(1080p crop)"]
    for ri, rlbl in enumerate(row_labels):
        ry = top_m + ri * (tile + gap) + tile // 2 - 20
        dr.text((18, ry), rlbl, fill=TXT, font=f_row)

    for ci, (hdr, p_col, p_nrm, p_rgh, p_pln) in enumerate(cols_spec):
        cx = left_m + ci * (tile + gap)
        dr.text((cx + 8, 72), hdr, fill=TXT, font=f_h2)
        paths = [p_col, p_nrm, p_rgh, p_pln]
        for ri, p in enumerate(paths):
            cy = top_m + ri * (tile + gap)
            if not os.path.exists(p):
                dr.rectangle([cx, cy, cx + tile, cy + tile], fill=(40, 25, 25), outline=(120, 60, 60))
                continue
            im = Image.open(p).convert("RGB")
            if ri < 3:
                # 256x256 crop from detailed region (300, 300) scaled cleanly to 340x340
                crop = im.crop((280, 260, 536, 516)).resize((tile, tile), Image.Resampling.NEAREST)
            else:
                # 520x520 crop from perspective floor (spanning near mip 0 to far grazing mip 2-3)
                crop = im.crop((700, 440, 1220, 960)).resize((tile, tile), Image.Resampling.BICUBIC)
            canvas.paste(crop, (cx, cy))
            dr.rectangle([cx, cy, cx + tile, cy + tile], outline=(70, 82, 108), width=2)

    out_path = "results/jtc_vs_nntc_visual.png"
    canvas.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    nntc_rows = score_nntc_all()
    if os.path.exists("results/nntc_vs_jtc_jtc_rd.csv") and os.path.exists("results/nntc_vs_jtc_runtime.csv"):
        build_dashboard(nntc_rows)
        build_visual_sheet()
