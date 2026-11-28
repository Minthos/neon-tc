#!/usr/bin/env python3
"""Optional 3D benchmark asset downloader for JTC-Direct-BC7.

Downloads glTF 2.0 scenes on demand so the git repository stays small:
  - Sponza (~51 MB):  KhronosGroup/glTF-Sample-Assets (Crytek Sponza PBR)
  - Bistro (~2.1 GB): NVIDIA-RTX/RTXDI-Assets (Amazon Lumberyard Bistro, CC-BY 4.0)

Usage:
  python3 scripts/download_assets.py --sponza   # ~51 MB (default)
  python3 scripts/download_assets.py --bistro   # ~2.1 GB
  python3 scripts/download_assets.py --all      # both scenes (~2.15 GB)
"""
import argparse
import concurrent.futures
import json
import os
import sys
import urllib.request

SPONZA_RAW = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Sponza/glTF/"
SPONZA_MEDIA = "https://media.githubusercontent.com/media/KhronosGroup/glTF-Sample-Assets/main/Models/Sponza/glTF/"

BISTRO_RAW = "https://raw.githubusercontent.com/NVIDIA-RTX/RTXDI-Assets/main/bistro/"
BISTRO_MEDIA = "https://media.githubusercontent.com/media/NVIDIA-RTX/RTXDI-Assets/main/bistro/"


def fetch_file(url: str, dst: str, min_bytes: int = 256) -> bool:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > min_bytes:
        return True
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "jtc-direct-bc7-asset-downloader"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dst)
    return True


def collect_gltf_uris(gltf_path: str, dds_only: bool = False) -> list[str]:
    with open(gltf_path, "r", encoding="utf-8") as f:
        g = json.load(f)
    uris = []
    for buf in g.get("buffers", []):
        u = buf.get("uri")
        if u and not u.startswith("data:"):
            uris.append(u)
    for im in g.get("images", []):
        u = im.get("uri")
        if not u or u.startswith("data:"):
            continue
        if dds_only and not u.lower().endswith(".dds"):
            continue
        uris.append(u)
    return list(dict.fromkeys(uris))


def download_scene(name: str, out_dir: str, gltf_name: str, raw_base: str, media_base: str,
                   dds_only: bool = False, workers: int = 16) -> bool:
    gltf_dst = os.path.join(out_dir, gltf_name)
    print(f"[{name}] Fetching manifest {gltf_name} -> {gltf_dst}")
    fetch_file(raw_base + gltf_name, gltf_dst, min_bytes=1024)

    uris = collect_gltf_uris(gltf_dst, dds_only=dds_only)
    print(f"[{name}] Downloading {len(uris)} binary/texture files ({workers} threads)...")
    done = [0]
    failed = []

    def worker(uri: str):
        dst = os.path.join(out_dir, uri)
        try:
            fetch_file(media_base + uri, dst)
            done[0] += 1
            if done[0] % 25 == 0 or done[0] == len(uris):
                print(f"  [{name}] {done[0]}/{len(uris)}", flush=True)
        except Exception as e:
            failed.append((uri, str(e)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(worker, uris))

    if failed:
        print(f"[{name}] Finished with {len(failed)} failures (first 5): {failed[:5]}", file=sys.stderr)
        return False
    print(f"[{name}] Ready in {out_dir}/")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Download optional 3D scenes for scene_bench.")
    ap.add_argument("--sponza", action="store_true", help="Download Khronos Sponza (~51 MB)")
    ap.add_argument("--bistro", action="store_true", help="Download Amazon Lumberyard Bistro (~2.1 GB)")
    ap.add_argument("--all", action="store_true", help="Download both Sponza and Bistro (~2.15 GB)")
    ap.add_argument("-j", "--jobs", type=int, default=16, help="Parallel download threads (default: 16)")
    args = ap.parse_args()

    want_sponza = args.sponza or args.all or (not args.sponza and not args.bistro and not args.all)
    want_bistro = args.bistro or args.all

    ok = True
    if want_sponza:
        ok &= download_scene("sponza", "assets/sponza", "Sponza.gltf", SPONZA_RAW, SPONZA_MEDIA,
                             dds_only=False, workers=args.jobs)
    if want_bistro:
        ok &= download_scene("bistro", "assets/bistro", "bistro.gltf", BISTRO_RAW, BISTRO_MEDIA,
                             dds_only=True, workers=args.jobs)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
