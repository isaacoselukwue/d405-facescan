"""Download and verify D405 FaceScan model assets.

Usage:
    python scripts/download_models.py                    # RF-DETR Medium face + MediaPipe landmarks + OpenVINO IR
    python scripts/download_models.py --with-nano        # also RF-DETR Nano (fast iGPU face detector)
    python scripts/download_models.py --with-native      # also PyTorch checkpoint for --runtime pytorch
    python scripts/download_models.py --with-vlm         # also Qwen3-VL-2B-Instruct INT4 OpenVINO (~1.8 GB)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from face_scan.config import DEFAULT_MODELS_DIR, FACE_MODELS  # noqa: E402
from face_scan.models import (  # noqa: E402
    AssetError,
    ensure_landmark_model,
    ensure_native_checkpoint,
    ensure_onnx_model,
    ensure_openvino_ir,
)
from face_scan.vlm import VLM_DIR_NAME, VLM_REPO_ID  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download verified face models, landmarks and optional VLM.")
    parser.add_argument("--models", default=str(DEFAULT_MODELS_DIR), help="Models directory (default: ./models).")
    parser.add_argument("--with-nano", action="store_true", help="Also download RF-DETR Nano face (384 px).")
    parser.add_argument("--with-native", action="store_true", help="Also download the PyTorch RF-DETR Medium checkpoint.")
    parser.add_argument("--with-vlm", action="store_true", help="Also download Qwen3-VL-2B-Instruct INT4 (OpenVINO, ~1.8 GB).")
    args = parser.parse_args(argv)
    models_dir = Path(args.models).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    try:
        lm = ensure_landmark_model(models_dir)
        print(f"[download] landmarks: {lm}")
        spec = FACE_MODELS["medium"]
        onnx = ensure_onnx_model(spec, models_dir)
        ir = ensure_openvino_ir(spec, models_dir)
        print(f"[download] {spec.display_name}: {onnx} + {ir}")
        if args.with_nano:
            ns = FACE_MODELS["nano"]
            n_onnx = ensure_onnx_model(ns, models_dir)
            n_ir = ensure_openvino_ir(ns, models_dir)
            print(f"[download] {ns.display_name}: {n_onnx} + {n_ir}")
        if args.with_native:
            ckpt = ensure_native_checkpoint(spec, models_dir)
            print(f"[download] native PyTorch checkpoint: {ckpt}")
    except AssetError as exc:
        print(f"[download] ERROR: {exc}", file=sys.stderr)
        return 1

    if args.with_vlm:
        from face_scan.models import download_vlm_assets

        dest = models_dir / VLM_DIR_NAME
        print(f"[download] Qwen3-VL-2B-Instruct INT4 -> {dest} (~1.8 GB, resumable) ...", flush=True)
        last_pct = -1

        def on_progress(d: dict) -> None:
            nonlocal last_pct
            pct = int(float(d.get("fraction") or 0.0) * 100)
            if pct >= last_pct + 10 or pct == 100:
                last_pct = pct
                print(f"[download]   VLM {pct:3d}%  {float(d.get('done_mb') or 0):.0f}/{float(d.get('total_mb') or 0):.0f} MB", flush=True)

        try:
            download_vlm_assets(dest, progress_cb=on_progress)
        except AssetError as exc:
            print(f"[download] VLM error: {exc}", file=sys.stderr)
            return 1
        print(f"[download] VLM ready: {dest}")
    print("[download] All requested assets are ready. Note: the main app also auto-downloads missing assets on demand.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
