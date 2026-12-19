"""MediaPipe Face Landmarker wrapper and landmark/pose helpers."""

from __future__ import annotations

import contextlib
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .detector import bbox_iou

# MediaPipe Face Landmarker face-oval loop (36 landmarks in traversal order).
FACE_OVAL_INDICES: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109,
)
FOREHEAD_TOP = 10
CHIN = 152
EYE_CORNER_A = 33
EYE_CORNER_B = 263
NOSE_TIP = 1
LEFT_CHEEK = 234
RIGHT_CHEEK = 454


@contextlib.contextmanager
def _quiet_native_stderr():
    """Temporarily silence C-level stderr (LiteRT/TensorFlow spam during MediaPipe init)."""
    saved_fd = None
    devnull_fd = None
    try:
        sys.stderr.flush()
        saved_fd = os.dup(2)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 2)
    except Exception:
        saved_fd = None
    try:
        yield
    finally:
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, 2)
            except Exception:
                pass
            for fd in (devnull_fd, saved_fd):
                if fd is not None:
                    try:
                        os.close(fd)
                    except Exception:
                        pass


@dataclass
class LandmarkResult:
    landmarks_px: np.ndarray      # (N, 2) pixels in upright image
    landmarks_norm: np.ndarray    # (N, 3) MediaPipe normalized x, y, z
    bbox: np.ndarray              # (4,) [x1, y1, x2, y2]
    matrix: np.ndarray | None     # 4x4 facial transformation matrix, if enabled


@dataclass
class HeadPose:
    yaw_deg: float | None
    pitch_deg: float | None
    roll_deg: float           # image-plane roll from the outer eye corners


def _wrap_deg(angle: float) -> float:
    while angle > 180.0:
        angle -= 360.0
    while angle < -180.0:
        angle += 360.0
    return angle


def pose_from_landmarks(lm: LandmarkResult) -> HeadPose:
    """Extract yaw/pitch from MediaPipe's 4x4 face pose matrix and roll from the eye line.

    MediaPipe's matrix maps the canonical face (x right, y up, z out of screen)
    into camera space (camera looks down -Z).  Yaw/pitch magnitudes from this
    matrix were cross-checked on frontal and turned portraits.
    """
    p = lm.landmarks_px
    pa = p[EYE_CORNER_A]
    pb = p[EYE_CORNER_B]
    dx = float(pb[0] - pa[0])
    dy = float(pb[1] - pa[1])
    if dx < 0:  # orient the eye line to image-right
        dx, dy = -dx, -dy
    roll = math.degrees(math.atan2(dy, dx)) if (dx != 0 or dy != 0) else 0.0
    roll = _wrap_deg(roll)
    # atan2 of an image-right vector stays in [-90, 90]; keep it there
    if roll > 90.0:
        roll -= 180.0
    elif roll < -90.0:
        roll += 180.0

    yaw = None
    pitch = None
    if lm.matrix is not None:
        try:
            R = np.asarray(lm.matrix, dtype=np.float64)[:3, :3]
            # Orthonormalize lightly against small numerical drift.
            s = np.clip(-R[2, 0], -1.0, 1.0)
            yaw = math.degrees(math.asin(float(s)))
            pitch = math.degrees(math.atan2(float(-R[1, 2]), float(R[1, 1])))
        except Exception:
            yaw, pitch = None, None
    return HeadPose(yaw_deg=yaw, pitch_deg=pitch, roll_deg=float(roll))


def select_landmarks(
    results: list[LandmarkResult] | None,
    detection_bbox: np.ndarray | None,
) -> tuple[LandmarkResult | None, float]:
    """Pick the landmark face that matches the primary RF-DETR box (max IoU)."""
    if not results:
        return None, 0.0
    if detection_bbox is None:
        best = max(results, key=lambda r: float((r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])))
        return best, 0.0
    best = None
    best_iou = -1.0
    for r in results:
        iou = bbox_iou(r.bbox, detection_bbox)
        if iou > best_iou:
            best, best_iou = r, iou
    if best is None:
        return None, 0.0
    return best, max(0.0, float(best_iou))


class FaceLandmarkerWrapper:
    """MediaPipe Face Landmarker (Tasks API) returning 478 landmarks + pose matrix."""

    def __init__(self, model_path: str | Path, num_faces: int = 2, min_confidence: float = 0.25):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        os.environ.setdefault("GLOG_minloglevel", "3")
        with _quiet_native_stderr():
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            self._mp = mp
            self._vision = vision
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=int(num_faces),
                min_face_detection_confidence=float(min_confidence),
                min_face_presence_confidence=float(min_confidence),
                min_tracking_confidence=float(min_confidence),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=True,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._closed = False

    def detect(self, image_bgr: np.ndarray) -> list[LandmarkResult]:
        if self._closed or self._landmarker is None:
            return []
        h, w = image_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_image)
        faces = getattr(res, "face_landmarks", None) or []
        matrices = getattr(res, "facial_transformation_matrixes", None) or []
        out: list[LandmarkResult] = []
        for i, face in enumerate(faces):
            if not face:
                continue
            norm = np.array([[p.x, p.y, p.z] for p in face], dtype=np.float64)
            px = norm[:, :2] * np.array([w, h], dtype=np.float64)
            x1, y1 = np.min(px, axis=0)
            x2, y2 = np.max(px, axis=0)
            matrix = None
            if i < len(matrices) and matrices[i] is not None:
                try:
                    matrix = np.asarray(matrices[i], dtype=np.float64).reshape(4, 4)
                except Exception:
                    matrix = None
            out.append(
                LandmarkResult(
                    landmarks_px=px,
                    landmarks_norm=norm,
                    bbox=np.array([x1, y1, x2, y2], dtype=np.float64),
                    matrix=matrix,
                )
            )
        return out

    def detect_in_roi(
        self,
        image_bgr: np.ndarray,
        bbox: np.ndarray,
        margin: float = 0.45,
        target_short: int = 320,
        enhance: bool = False,
    ) -> list[LandmarkResult]:
        """Run the landmarker on an upscaled crop around an RF-DETR face box.

        MediaPipe's short-range detector can miss small, dim or far faces on the
        full D405 frame.  Upscaling the RF-DETR-confirmed box makes the mesh
        robust in those cases; results are mapped back to full-frame pixels.
        """
        if self._closed or self._landmarker is None:
            return []
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx1 = int(max(0, math.floor(x1 - margin * bw)))
        cx2 = int(min(w, math.ceil(x2 + margin * bw)))
        cy1 = int(max(0, math.floor(y1 - margin * bh)))
        cy2 = int(min(h, math.ceil(y2 + margin * bh)))
        if cx2 - cx1 < 24 or cy2 - cy1 < 24:
            return []
        crop = image_bgr[cy1:cy2, cx1:cx2]
        scale = max(1.0, float(target_short) / float(min(crop.shape[:2])))
        max_scale = 720.0 / float(max(crop.shape[:2]))
        scale = min(scale, max(1.0, max_scale))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=interp)
        if enhance:
            try:
                lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
                l_ch, a_ch, b_ch = cv2.split(lab)
                l_ch = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(l_ch)
                lut = np.array([min(255, int(255 * ((i / 255.0) ** 0.62))) for i in range(256)], dtype=np.uint8)
                l_ch = cv2.LUT(l_ch, lut)
                up = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
            except Exception:
                pass
        # detect() works in the upscaled crop's pixel space; map back to the full frame below
        roi_results = self.detect(up)
        mapped: list[LandmarkResult] = []
        for r in roi_results:
            px = r.landmarks_px.copy()
            px[:, 0] = cx1 + px[:, 0] / scale
            px[:, 1] = cy1 + px[:, 1] / scale
            bx1, by1 = np.min(px, axis=0)
            bx2, by2 = np.max(px, axis=0)
            mapped.append(
                LandmarkResult(
                    landmarks_px=px,
                    landmarks_norm=r.landmarks_norm,
                    bbox=np.array([bx1, by1, bx2, by2], dtype=np.float64),
                    matrix=r.matrix,
                )
            )
        return mapped

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with _quiet_native_stderr():
                if self._landmarker is not None:
                    self._landmarker.close()
        except Exception:
            pass
        self._landmarker = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
