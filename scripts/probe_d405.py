"""Quick Intel RealSense D405 diagnostic: device info, depth scale, stream health."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from face_scan.camera import CameraError, RealSenseCamera  # noqa: E402


def main() -> int:
    cam = RealSenseCamera(width=848, height=480, fps=30)
    try:
        cam.start()
    except CameraError as exc:
        print(f"D405 probe failed: {exc}", file=sys.stderr)
        return 1
    try:
        info = cam.info()
        print("Camera:", info)
        for _ in range(10):
            frame = cam.grab(rotation=0)
        valid = frame.depth_m[(frame.depth_m > 0) & np.isfinite(frame.depth_m)]
        print(f"raw colour shape: {frame.raw_color.shape}, rotated colour shape: {frame.color.shape}")
        print(f"depth scale: {frame.depth_scale:.7f} m/count  (D405 expected 0.0001 m/count = 0.1 mm)")
        print(f"depth valid pixels: {valid.size}/{frame.depth_m.size} ({100.0 * valid.size / frame.depth_m.size:.1f}%)")
        if valid.size:
            q = np.percentile(valid, [1, 10, 50, 90, 99])
            print("depth percentiles (m):", [round(float(v), 3) for v in q])
        print("intrinsics (upright for rotation 90):", cam.grab(90).K)
        print("Tip: run `python run_face_scan.py` and use the header Rotate / auto-rotate controls if the preview is sideways.")
        return 0
    except CameraError as exc:
        print(f"D405 probe failed while streaming: {exc}", file=sys.stderr)
        return 1
    finally:
        cam.close()


if __name__ == "__main__":
    raise SystemExit(main())
