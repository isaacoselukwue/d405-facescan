"""Pre-download the lightweight local VLM (Qwen3-VL-2B-Instruct INT4 for OpenVINO GenAI).

The main app also downloads these weights automatically on first VLM use, with a
progress bar in the VLM card. Use this script if you want them ready before launching
or want to fetch them on a faster connection.

Usage: python scripts/download_vlm.py [--models DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from face_scan.config import DEFAULT_MODELS_DIR  # noqa: E402
from face_scan.models import AssetError, download_vlm_assets  # noqa: E402
from face_scan.vlm import VLM_DIR_NAME, VLM_REPO_ID  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Qwen3-VL-2B-Instruct INT4 OpenVINO model (~1.8 GB).")
    parser.add_argument("--models", default=str(DEFAULT_MODELS_DIR), help="Models directory (default: ./models).")
    args = parser.parse_args(argv)
    dest = Path(args.models).resolve() / VLM_DIR_NAME
    print(f"Ensuring {VLM_REPO_ID} -> {dest} (resumable if interrupted)")
    last_pct = -1

    def on_progress(d: dict) -> None:
        nonlocal last_pct
        pct = int(float(d.get("fraction") or 0.0) * 100)
        if pct >= last_pct + 5 or pct == 100:
            last_pct = pct
            print(f"  {pct:3d}%  {float(d.get('done_mb') or 0):.0f}/{float(d.get('total_mb') or 0):.0f} MB  {d.get('file', '')}", flush=True)

    try:
        download_vlm_assets(dest, progress_cb=on_progress)
    except AssetError as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    total = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"Ready: {dest} ({total / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
