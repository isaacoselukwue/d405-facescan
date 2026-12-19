"""Tests for orientation suggestions, view controls, recording and VLM helpers."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from face_scan.app import load_saved_rotation, save_rotation_pref
from face_scan.detector import FaceDetection, next_orientation
from face_scan.geometry import Measurement
from face_scan.landmarks import LandmarkResult
from face_scan.models import _VLM_REQUIRED_FILES, download_vlm_assets, vlm_assets_ready
from face_scan.orientation import choose_orientation_suggestion, score_orientation_candidate
from face_scan.recording import ClipRecorder
from face_scan.render import header_control_rects, point_in_rect
from face_scan.vlm import VlmWorker, prepare_rgb, sample_evenly


def _face_det(bbox=(320, 180, 560, 430), score=0.93):
    return [FaceDetection(np.array(bbox, dtype=np.float32), float(score))]


def _lm_upright(bbox=(330, 190, 550, 420), roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0):
    # eye line horizontal when roll_deg == 0; rotate corners by roll_deg
    cx, cy = (bbox[0] + bbox[2]) / 2, bbox[1] + 0.35 * (bbox[3] - bbox[1])
    r = math.radians(roll_deg)
    dx, dy = 50.0 * math.cos(r), 50.0 * math.sin(r)
    pts = np.zeros((478, 2), dtype=np.float64)
    pts[:, 0] = cx
    pts[:, 1] = cy + 40
    pts[33] = [cx - dx, cy - dy]
    pts[263] = [cx + dx, cy + dy]
    # 4x4 matrix: R = Ry(yaw) * Rx(pitch) * Rz(0) in MediaPipe's x-right, y-up, z-out convention.
    ry, rx = math.radians(yaw_deg), math.radians(pitch_deg)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    M = np.eye(4)
    M[:3, :3] = Ry @ Rx
    return LandmarkResult(landmarks_px=pts, landmarks_norm=np.zeros((478, 3)), bbox=np.array(bbox, dtype=np.float64), matrix=M)


def test_orientation_scoring_prefers_upright_full_face_mesh():
    det = _face_det()
    upright = score_orientation_candidate(det, [_lm_upright(roll_deg=0, pitch_deg=0, yaw_deg=5)])
    sideways = score_orientation_candidate(det, [_lm_upright(roll_deg=85, pitch_deg=45)])
    upside = score_orientation_candidate(det, [_lm_upright(roll_deg=90, pitch_deg=-120)])
    partial_overlap = score_orientation_candidate(det, [_lm_upright(bbox=(430, 270, 600, 430), roll_deg=0, pitch_deg=0)])
    assert upright > 0.85
    assert sideways < 0.40
    assert upside < 0.40
    assert upright > partial_overlap
    assert score_orientation_candidate([], [_lm_upright()]) == 0.0
    assert score_orientation_candidate(det, []) == 0.0


def test_choose_orientation_suggestion_is_conservative():
    det = _face_det()
    dets = {r: det for r in (0, 90, 180, 270)}
    lms = {
        0: [_lm_upright(roll_deg=88, pitch_deg=48)],
        90: [_lm_upright(roll_deg=0, pitch_deg=0, yaw_deg=3)],
        180: [_lm_upright(roll_deg=90, pitch_deg=-125)],
        270: [_lm_upright(bbox=(430, 280, 600, 430), roll_deg=0, pitch_deg=2)],
    }
    sug = choose_orientation_suggestion(dets, lms, current_rotation=0)
    assert sug is not None
    assert sug.rotation == 90
    assert sug.score > 0.85
    # Already upright: no suggestion
    assert choose_orientation_suggestion(dets, lms, current_rotation=90) is None
    # No landmarks at all: no suggestion
    assert choose_orientation_suggestion(dets, {r: [] for r in dets}, current_rotation=180) is None
    # Close scores: ambiguous -> no suggestion
    ambiguous = {r: [_lm_upright(roll_deg=5 * (r // 90), pitch_deg=3)] for r in dets}
    assert choose_orientation_suggestion(dets, ambiguous, current_rotation=0) is None
    # Mildly better alternative vs a strong current view must not trigger a flip
    mild = {
        0: [_lm_upright(roll_deg=0, pitch_deg=2)],
        90: [_lm_upright(roll_deg=8, pitch_deg=2)],
        180: [_lm_upright(roll_deg=12, pitch_deg=3)],
        270: [_lm_upright(roll_deg=20, pitch_deg=3)],
    }
    assert choose_orientation_suggestion(dets, mild, current_rotation=90) is None
    # If the current view is clearly bad and only the alternative is strong, it suggests it
    clear = {
        0: [_lm_upright(roll_deg=2, pitch_deg=2)],
        90: [_lm_upright(roll_deg=86, pitch_deg=50)],
        180: [_lm_upright(roll_deg=88, pitch_deg=-120)],
        270: [_lm_upright(bbox=(430, 280, 600, 430), roll_deg=0, pitch_deg=2)],
    }
    sug2 = choose_orientation_suggestion(dets, clear, current_rotation=90)
    assert sug2 is not None and sug2.rotation == 0


def test_next_orientation_and_header_controls():
    assert [next_orientation(r) for r in (0, 90, 180, 270, 360)] == [90, 180, 270, 0, 90]
    rects = header_control_rects(180, mirror=True, suggestion_rotation=None)
    assert "auto-rotate" in rects["auto_label"]
    rects_sug = header_control_rects(180, mirror=True, suggestion_rotation=90)
    assert "apply 90" in rects_sug["auto_label"]
    # Controls must not overlap each other and must stay left of the right-hand status chips.
    assert rects["rotate"][2] < rects["auto"][0] < rects["auto"][2] < rects["mirror"][0]
    assert rects["mirror"][2] < 920
    x = (rects_sug["auto"][0] + rects_sug["auto"][2]) / 2
    y = (rects_sug["auto"][1] + rects_sug["auto"][3]) / 2
    assert point_in_rect(x, y, rects_sug["auto"])
    assert not point_in_rect(x, y, rects_sug["rotate"])
    assert not point_in_rect(x, y, rects_sug["mirror"])


def test_rotation_preferences_round_trip(tmp_path):
    assert load_saved_rotation(tmp_path) is None
    save_rotation_pref(tmp_path, 180)
    assert load_saved_rotation(tmp_path) == 180
    save_rotation_pref(tmp_path, 270)
    assert load_saved_rotation(tmp_path) == 270
    # Corrupt/invalid values are ignored safely
    (tmp_path / ".facescan_prefs.json").write_text('{"rotation_ccw_deg": 45}', encoding="utf-8")
    assert load_saved_rotation(tmp_path) is None


def test_vlm_assets_ready_and_local_auto_resolution(tmp_path):
    # A fresh, empty model directory is detected as missing (so the worker will auto-download it).
    assert not vlm_assets_ready(tmp_path)
    worker = VlmWorker(tmp_path, device="CPU")
    assert worker.model_available() is False
    # Partial dirs are still incomplete
    (tmp_path / _VLM_REQUIRED_FILES[0]).write_text("{}", encoding="utf-8")
    assert not vlm_assets_ready(tmp_path)
    # Complete dir resolves without any network access and reports 100% progress
    for name in _VLM_REQUIRED_FILES:
        (tmp_path / name).write_bytes(b"x" * 16)
    assert vlm_assets_ready(tmp_path)
    assert worker.model_available() is True
    events = []
    out = download_vlm_assets(tmp_path, progress_cb=events.append)
    assert out == tmp_path
    assert events and events[-1]["fraction"] == 1.0 and events[-1]["done_mb"] > 0


def test_prepare_rgb_and_even_sampling():
    img = np.zeros((480, 848, 3), dtype=np.uint8)
    img[..., 0] = 10   # B
    img[..., 1] = 120  # G
    img[..., 2] = 200  # R
    rgb = prepare_rgb(img, 448)
    assert max(rgb.shape[:2]) == 448
    assert rgb.shape[2] == 3
    # BGR -> RGB conversion: red channel should be high, blue low
    assert rgb[0, 0, 0] == 200 and rgb[0, 0, 2] == 10
    items = list(range(10))
    assert sample_evenly(items, 4) == [0, 3, 6, 9]
    assert sample_evenly([1, 2], 5) == [1, 2]


def test_clip_recorder_writes_video_depth_metrics_and_keyframes(tmp_path):
    rng = np.random.default_rng(0)
    rec = ClipRecorder(tmp_path, fps=15.0, max_seconds=5.0, thumb_every_s=0.1, max_keyframes=4, depth_every_s=0.25, metrics_every_s=0.2)
    frame = rng.integers(0, 255, (480, 848, 3), dtype=np.uint8)
    depth = np.full((480, 848), 0.4, dtype=np.float32)
    rec.start(frame, timestamp=1000.0)
    m = Measurement(valid=True, quality="good", circumference_cm=56.2, distance_cm=34.0, face_width_cm=14.0, outline_cm=58.0, prompt="ok", used_landmarks=True)
    for i in range(15):
        t = 1000.0 + i * 0.1
        rec.add(frame, depth, m, {"circumference_cm": 56.2, "distance_cm": 34.0, "stable": i > 8, "count": i + 1}, timestamp=t)
        if i == 5:
            assert rec.recording and rec.duration_now(t) == pytest.approx(0.5, abs=1e-6)
    assert rec.frame_count == 15
    result = rec.stop()
    assert not rec.recording
    assert result.clip_id.startswith("clip_")
    assert result.video_path.exists() and result.video_path.stat().st_size > 0
    assert result.metrics_path.exists()
    assert result.depth_path is not None and result.depth_path.exists()
    assert 1 <= len(result.keyframes_bgr) <= 4
    assert result.keyframes_bgr[0].shape[0] <= 320 and result.keyframes_bgr[0].shape[1] <= 320
    assert result.frames_written == 15
    assert result.duration_s == pytest.approx(1.5, abs=0.25)

    cap = cv2.VideoCapture(str(result.video_path))
    ok, decoded = cap.read()
    cap.release()
    assert ok and decoded is not None and decoded.shape[:2] == (480, 848)

    data = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert data["clip_id"] == result.clip_id
    assert data["frames_written"] == 15
    assert len(data["samples"]) >= 4
    assert data["samples"][0]["smoothed"]["circumference_cm"] == 56.2
    assert data["depth_file"] == result.depth_path.name

    npz = np.load(result.depth_path)
    keys = list(npz.keys())
    assert keys and keys[0].startswith("depth_")
    assert npz[keys[0]].shape == (480, 848)
    assert int(npz[keys[0]][240, 424]) == 400  # 0.4 m -> 400 mm
