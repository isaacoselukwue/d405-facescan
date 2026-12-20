"""Optional: export the native RF-DETR Medium face checkpoint with the installed `rfdetr` package.

The default app uses the pre-exported ONNX face head (converted to OpenVINO IR automatically),
so this script is only needed if you want to reproduce/export the model yourself.

Usage:
    python scripts/download_models.py --with-native
    python scripts/export_face_model.py --format openvino
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from face_scan.config import DEFAULT_MODELS_DIR, FACE_MODELS  # noqa: E402
from face_scan.models import ensure_native_checkpoint  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the RF-DETR Medium face checkpoint using the rfdetr package.")
    parser.add_argument("--format", choices=["onnx", "openvino"], default="openvino")
    parser.add_argument("--models", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--out", default=str(ROOT / "exports"))
    args = parser.parse_args(argv)
    models_dir = Path(args.models).resolve()
    spec = FACE_MODELS["medium"]
    ckpt = ensure_native_checkpoint(spec, models_dir)
    from rfdetr import RFDETRMedium

    print(f"Loading native RF-DETR Medium with {ckpt.name} ...")
    model = RFDETRMedium(pretrain_weights=str(ckpt), device="cpu")
    out_dir = Path(args.out).resolve() / args.format
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Exporting to {out_dir} ({args.format}) ...")
    model.export(format=args.format, output_dir=str(out_dir))
    print("Export complete. Files:")
    for p in sorted(out_dir.glob("*")):
        print("  ", p.name, p.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
