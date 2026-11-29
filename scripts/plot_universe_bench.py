#!/usr/bin/env python3
"""
plot_universe_bench.py — Visual sheets for Infinite Procedural Universe Generator
  1. results/universe_taxonomy_catalog.png (4x8 GPU PBR swatch catalog: rocks, minerals, soils, trees, flowers, plants)
  2. results/universe_worlds_gallery.png   (2x3 1080p Planets & Moons gallery with telemetry)
"""
import csv
import os
from PIL import Image, ImageDraw, ImageFont

RESULTS_DIR = "results"
BG     = (13, 17, 23)
PANEL  = (22, 27, 34)
BORDER = (48, 54, 61)
FG     = (236, 242, 248)
MUTED  = (139, 148, 158)
CYAN   = (57, 211, 224)
GREEN  = (63, 185, 80)
YELLOW = (210, 153, 34)
PURPLE = (188, 140, 255)
BLUE   = (88, 166, 255)
ORANGE = (240, 136, 62)

FONT_CACHE = {}
def get_font(size=14, bold=False):
    key = (size, bold)
    if key in FONT_CACHE:
        return FONT_CACHE[key]
    paths = (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"] if bold else
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"])
    for p in paths:
        if os.path.exists(p):
            f = ImageFont.truetype(p, size)
            FONT_CACHE[key] = f
            return f
    f = ImageFont.load_default()
    FONT_CACHE[key] = f
    return f


def make_taxonomy_catalog():
    rows = []
    with open(os.path.join(RESULTS_DIR, "universe_swatches.csv"), "r") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    cols, nrows = 8, 4
    sw = 200
    gap = 12
    pad = 24
    row_hdr = 34
    card_h = sw + 44
    top_h = 84

    W = pad * 2 + cols * sw + (cols - 1) * gap
    H = top_h + pad + nrows * (row_hdr + card_h + 14) + 12

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 14), "Infinite Procedural Material & Botanical Taxonomy — 32 Seed-Driven GPU PBR Assets", fill=FG, font=get_font(25, True))
    draw.text((pad, 48), "Synthesized 100% on GPU from 64-bit genomes (0 hand-authored textures) -> Zero-Copy JTC-Direct-BC7 + Toksvig Mip Filtering", fill=MUTED, font=get_font(15, False))

    row_titles = [
        ("1. ROCKS & MINERALS — Crystalline Igneous, Fractured Volcanic, Stratified Sedimentary, Metallic & Luminous Ore Veins", ORANGE),
        ("2. SOILS, DIRTS & REGOLITHS — Organic Humus/Moss, Cracked Clay, Alkali Salt, Rippled Dunes, Volcanic Ash, Mycelium & Cryo-Ice", YELLOW),
        ("3. TREES, BARKS, WOODS & FOLIAGE — Furrowed/Peeling/Alien Bark, Heartwood Fiber, Lobed/Autumn Broadleaves, Conifer Needles & Fronds", GREEN),
        ("4. FLOWERS, FUNGI & EXOTIC PLANTS — Parametric 3-12 Petal Blossoms, Biolum Orchids, Spotted/Glowing Fungal Caps, Cacti & Crystal Flora", PURPLE),
    ]

    for r_i in range(nrows):
        y0 = top_h + r_i * (row_hdr + card_h + 14)
        title, col = row_titles[r_i]
        draw.rectangle([pad, y0 + 5, pad + 6, y0 + 24], fill=col)
        draw.text((pad + 14, y0 + 4), title, fill=col, font=get_font(16, True))

        cy = y0 + row_hdr
        for c_i in range(cols):
            idx = r_i * cols + c_i
            if idx >= len(rows):
                continue
            meta = rows[idx]
            cx = pad + c_i * (sw + gap)
            draw.rounded_rectangle([cx - 2, cy - 2, cx + sw + 2, cy + card_h], radius=7, fill=PANEL, outline=BORDER, width=1)
            img = Image.open(os.path.join(RESULTS_DIR, f"univ_swatch_{idx:02d}.ppm")).resize((sw, sw), Image.Resampling.LANCZOS)
            canvas.paste(img, (cx, cy))
            draw.text((cx + 8, cy + sw + 6), meta["label"], fill=FG, font=get_font(13, True))
            sub = f"{meta['seed']} | {float(meta['synth_ms']):.2f} ms"
            draw.text((cx + 8, cy + sw + 24), sub, fill=MUTED, font=get_font(11, False))

    out = os.path.join(RESULTS_DIR, "universe_taxonomy_catalog.png")
    canvas.save(out)
    print(f"Saved {out}")


def make_worlds_gallery():
    worlds = []
    with open(os.path.join(RESULTS_DIR, "universe_summary.csv"), "r") as f:
        for r in csv.DictReader(f):
            worlds.append(r)

    cols, nrows = 3, 3
    pw, ph = 600, 338
    pad = 22
    gap = 16
    cap_h = 72
    top_h = 84

    W = pad * 2 + cols * pw + (cols - 1) * gap
    H = top_h + pad + nrows * (ph + cap_h + gap)

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 14), "First-Principles Planetary Engine — 6 Earth Biomes + 3 Exoplanet Extrapolations (ONE Unified Terrain & Botany Engine)", fill=FG, font=get_font(23, True))
    draw.text((pad, 48), "NVIDIA GTX 1650 @ 1920x1080 | ONE ~85-line Geological Heightfield + ONE ~240-line Morphogenetic Botany Engine | Zero-Copy JTC-Direct-BC7 (~3.4 MB/world)", fill=MUTED, font=get_font(14, False))

    accents = [GREEN, (64, 210, 160), ORANGE, YELLOW, CYAN, (248, 81, 73), (120, 196, 255), PURPLE, BLUE]

    for i, w in enumerate(worlds[:9]):
        r_i = i // cols
        c_i = i % cols
        x0 = pad + c_i * (pw + gap)
        y0 = top_h + r_i * (ph + cap_h + gap)
        acc = accents[i % len(accents)]

        draw.rounded_rectangle([x0 - 2, y0 - 2, x0 + pw + 2, y0 + ph + cap_h], radius=8, fill=PANEL, outline=BORDER, width=1)
        img = Image.open(os.path.join(RESULTS_DIR, f"univ_world_{i}.ppm")).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(img, (x0, y0))

        # Top-left pill over image
        pill = f"DNA {w['total_dna_bytes']} B | {w['seed']}"
        tw = draw.textbbox((0, 0), pill, font=get_font(11, True))[2]
        draw.rounded_rectangle([x0 + 10, y0 + 10, x0 + 22 + tw, y0 + 30], radius=4, fill=(13, 17, 23), outline=acc, width=1)
        draw.text((x0 + 16, y0 + 13), pill, fill=acc, font=get_font(11, True))

        # Caption bar below image
        draw.rectangle([x0 + 10, y0 + ph + 10, x0 + 15, y0 + ph + cap_h - 10], fill=acc)
        draw.text((x0 + 24, y0 + ph + 8), f"{w['name']}  —  {w['subtitle']}", fill=FG, font=get_font(15, True))
        tris_k = (int(w["opaque_tris"]) + int(w["cutout_tris"])) / 1000.0
        line2 = (f"Bake (10x 512² PBR -> BC7): {float(w['total_bake_ms']):.1f} ms  |  "
                 f"VRAM: {float(w['vram_bc7_mb']):.2f} MB (vs {float(w['vram_uncomp_mb']):.1f} MB raw)")
        line3 = (f"1080p Render: {float(w['render_1080p_ms']):.2f} ms ({1000.0/max(0.01, float(w['render_1080p_ms'])):.0f} FPS)  |  "
                 f"{tris_k:.0f}k tris  |  {w['species_count']} BotanyDNA species ({w['total_dna_bytes']} B total)")
        draw.text((x0 + 24, y0 + ph + 30), line2, fill=CYAN, font=get_font(11, False))
        draw.text((x0 + 24, y0 + ph + 48), line3, fill=MUTED, font=get_font(11, False))

    out = os.path.join(RESULTS_DIR, "universe_worlds_gallery.png")
    canvas.save(out)
    print(f"Saved {out}")


def make_flora_showcase():
    csv_path = os.path.join(RESULTS_DIR, "universe_botany.csv")
    if not os.path.exists(csv_path):
        return
    specs = []
    with open(csv_path, "r") as f:
        for r in csv.DictReader(f):
            specs.append(r)

    cols, nrows = 4, 3
    pw, ph = 520, 305
    pad = 22
    gap = 16
    cap_h = 62
    top_h = 84

    W = pad * 2 + cols * pw + (cols - 1) * gap
    H = top_h + pad + nrows * (ph + cap_h + gap)

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 14), "Unified Single-Grammar Morphogenetic Botany — 12 Earth & Extrapolated Flora From ONE ~240-Line Engine", fill=FG, font=get_font(24, True))
    draw.text((pad, 48), "ALL 12 species (conifers, braided oaks, banyans, willows, bamboo, palms, cacti, lotus, ferns, cattails, wildflowers & xeno-flora) built by ONE build_morpho_organism()!", fill=MUTED, font=get_font(14, False))

    accents = [
        GREEN, (248, 128, 172), CYAN, (126, 231, 135),
        (96, 224, 140), YELLOW, ORANGE, (240, 176, 80),
        GREEN, (170, 210, 90), (248, 110, 160), PURPLE,
    ]

    for i, sp in enumerate(specs[:12]):
        r_i = i // cols
        c_i = i % cols
        x0 = pad + c_i * (pw + gap)
        y0 = top_h + r_i * (ph + cap_h + gap)
        acc = accents[i % len(accents)]

        draw.rounded_rectangle([x0 - 2, y0 - 2, x0 + pw + 2, y0 + ph + cap_h], radius=8, fill=PANEL, outline=BORDER, width=1)
        img = Image.open(os.path.join(RESULTS_DIR, f"univ_botany_{i}.ppm")).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(img, (x0, y0))

        pill = f"DNA {sp['seed']}"
        tw = draw.textbbox((0, 0), pill, font=get_font(11, True))[2]
        draw.rounded_rectangle([x0 + 10, y0 + 10, x0 + 22 + tw, y0 + 30], radius=4, fill=(13, 17, 23), outline=acc, width=1)
        draw.text((x0 + 16, y0 + 13), pill, fill=acc, font=get_font(11, True))

        draw.rectangle([x0 + 10, y0 + ph + 10, x0 + 14, y0 + ph + cap_h - 10], fill=acc)
        draw.text((x0 + 22, y0 + ph + 9), f"{sp['species']}  ({int(sp['tris'])//1000}k tris)", fill=FG, font=get_font(15, True))
        draw.text((x0 + 22, y0 + ph + 33), sp["dna_summary"], fill=MUTED, font=get_font(12, False))

    out = os.path.join(RESULTS_DIR, "universe_flora_showcase.png")
    canvas.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_taxonomy_catalog()
    make_worlds_gallery()
    make_flora_showcase()
