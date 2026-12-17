"""Zero-dependency stdlib builder that unpacks `explorer/precalc/` into `explorer/vercel/` (< 50 MB).

Designed for fast Vercel CI/CLI static deployments where `explorer/vercel/` is gitignored
and committed `explorer/precalc/*.json.gz` provides all 48 curated ECGs and 27 models
without requiring PyTorch, NumPy, SciPy, HDF5, or `pip install`.

Usage:
    # Unpack compressed precalc snapshot -> static Vercel directory
    python3 explorer/build_vercel_from_precalc.py --precalc-dir explorer/precalc --out-dir explorer/vercel

    # Pack uncompressed static/precalc/*.json -> compressed *.json.gz snapshot
    python3 explorer/build_vercel_from_precalc.py --pack-from explorer/vercel/static/precalc --precalc-dir explorer/precalc
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

EXPLORER_DIR = Path(__file__).resolve().parent


def _rewrite_static_html(src_html: Path, dst_html: Path) -> None:
    html = src_html.read_text(encoding="utf-8")
    html = html.replace('href="/static/', 'href="static/')
    html = html.replace('src="/static/', 'src="static/')
    static_tag = '<script>window.ECG_STATIC_MODE = true;</script>\n  <script src="static/main.js"></script>'
    if "window.ECG_STATIC_MODE" not in html:
        if '<script src="static/main.js"></script>' in html:
            html = html.replace('<script src="static/main.js"></script>', static_tag, 1)
        elif "</body>" in html:
            html = html.replace("</body>", f"  {static_tag}\n</body>", 1)
    dst_html.write_text(html, encoding="utf-8")


def _static_vercel_headers() -> Dict[str, object]:
    return {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "cleanUrls": True,
        "headers": [
            {
                "source": "/static/d3.v7.min.js",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}],
            },
            {
                "source": "/static/precalc/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=86400, stale-while-revalidate=604800"}],
            },
            {
                "source": "/assets/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=86400, stale-while-revalidate=604800"}],
            },
            {
                "source": "/static/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=3600, stale-while-revalidate=86400"}],
            },
        ],
    }


def pack_precalc_gz(
    src_precalc_dir: Path,
    dst_precalc_dir: Path = EXPLORER_DIR / "precalc",
) -> Path:
    """Compress all `*.json` files under `src_precalc_dir` to `*.json.gz` in `dst_precalc_dir`."""
    t0 = time.perf_counter()
    if not src_precalc_dir.is_dir():
        raise FileNotFoundError(f"Source precalc directory not found: {src_precalc_dir}")
    json_files = sorted(src_precalc_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json files found under {src_precalc_dir}")

    if dst_precalc_dir.exists():
        shutil.rmtree(dst_precalc_dir)
    dst_precalc_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = 0
    gz_bytes = 0
    for src_path in json_files:
        rel = src_path.relative_to(src_precalc_dir)
        dst_path = dst_precalc_dir / rel.with_name(f"{src_path.name}.gz")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        payload = src_path.read_bytes()
        compressed = gzip.compress(payload, compresslevel=9)
        dst_path.write_bytes(compressed)
        raw_bytes += len(payload)
        gz_bytes += len(compressed)

    print(
        f"Packed {len(json_files)} JSON files from {src_precalc_dir} -> {dst_precalc_dir} "
        f"in {time.perf_counter() - t0:.2f}s "
        f"({raw_bytes / (1024.0 * 1024.0):.2f} MB -> {gz_bytes / (1024.0 * 1024.0):.2f} MB .json.gz)"
    )
    return dst_precalc_dir


def build_from_precalc(
    precalc_dir: Path = EXPLORER_DIR / "precalc",
    out_dir: Path = EXPLORER_DIR / "vercel",
    assets_dir: Optional[Path] = None,
) -> Path:
    """Unpack compressed/plain `precalc_dir` + UI shell + PNGs into static `out_dir` (< 50 MB)."""
    t0 = time.perf_counter()
    if not precalc_dir.is_dir():
        raise FileNotFoundError(f"Precalc directory not found: {precalc_dir}")

    static_src = EXPLORER_DIR / "static"
    index_src = EXPLORER_DIR / "index.html"
    if not index_src.is_file():
        raise FileNotFoundError(f"Required HTML template not found: {index_src}")

    out_dir.mkdir(parents=True, exist_ok=True)
    static_out = out_dir / "static"
    if static_out.exists():
        shutil.rmtree(static_out)
    static_out.mkdir(parents=True, exist_ok=True)

    for fname in ("d3.v7.min.js", "styles.css", "main.js"):
        src_f = static_src / fname
        if not src_f.is_file():
            raise FileNotFoundError(f"Required static frontend asset not found: {src_f}")
        shutil.copy2(src_f, static_out / fname)

    precalc_out = static_out / "precalc"
    precalc_out.mkdir(parents=True, exist_ok=True)
    n_unpacked = 0
    for src_path in sorted(precalc_dir.rglob("*")):
        if not src_path.is_file():
            continue
        rel = src_path.relative_to(precalc_dir)
        if src_path.name.endswith(".json.gz"):
            dst_path = precalc_out / rel.with_name(src_path.name[:-3])
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(gzip.decompress(src_path.read_bytes()))
            n_unpacked += 1
        elif src_path.suffix == ".json":
            dst_path = precalc_out / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            n_unpacked += 1

    # Copy publication PNG figures when available (supports both repo-root and explorer-only builds)
    resolved_assets: Optional[Path] = assets_dir
    if resolved_assets is None:
        for cand in (EXPLORER_DIR.parent / "assets", EXPLORER_DIR / "assets"):
            if cand.is_dir():
                resolved_assets = cand
                break
    assets_out = out_dir / "assets"
    if assets_out.exists():
        shutil.rmtree(assets_out)
    n_assets = 0
    if resolved_assets is not None and resolved_assets.is_dir():
        assets_out.mkdir(parents=True, exist_ok=True)
        for png_path in sorted(resolved_assets.glob("*.png")):
            shutil.copy2(png_path, assets_out / png_path.name)
            n_assets += 1

    _rewrite_static_html(index_src, out_dir / "index.html")
    (out_dir / "vercel.json").write_text(
        json.dumps(_static_vercel_headers(), indent=2) + "\n", encoding="utf-8"
    )

    assert (out_dir / "index.html").is_file(), "Missing output index.html"
    assert (precalc_out / "manifest.json").is_file(), "Missing static/precalc/manifest.json"
    assert (precalc_out / "benchmarks.json").is_file(), "Missing static/precalc/benchmarks.json"
    model_files: List[Path] = list((precalc_out / "models").glob("*.json"))
    record_files: List[Path] = list((precalc_out / "records").glob("*.json"))
    assert model_files, "Missing static/precalc/models/*.json files"
    assert record_files, "Missing static/precalc/records/*.json files"

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024.0 * 1024.0)
    assert total_mb < 50.0, f"Vercel output exceeded 50 MB limit: {total_mb:.2f} MB"

    print(
        f"Unpacked {n_unpacked} JSON files ({len(model_files)} models, {len(record_files)} records, {n_assets} PNGs) "
        f"from {precalc_dir} -> {out_dir} in {time.perf_counter() - t0:.2f}s | Total size: {total_mb:.2f} MB"
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unpack or pack Explorer precalculated chunks for zero-dep Vercel deployment (< 50 MB)."
    )
    parser.add_argument("--precalc-dir", type=Path, default=EXPLORER_DIR / "precalc")
    parser.add_argument("--out-dir", type=Path, default=EXPLORER_DIR / "vercel")
    parser.add_argument("--assets-dir", type=Path, default=None)
    parser.add_argument(
        "--pack-from",
        type=Path,
        default=None,
        help="Optional source static/precalc directory to compress into --precalc-dir as *.json.gz.",
    )
    args = parser.parse_args()

    if args.pack_from is not None:
        pack_precalc_gz(src_precalc_dir=args.pack_from, dst_precalc_dir=args.precalc_dir)
    else:
        build_from_precalc(precalc_dir=args.precalc_dir, out_dir=args.out_dir, assets_dir=args.assets_dir)


if __name__ == "__main__":
    main()
