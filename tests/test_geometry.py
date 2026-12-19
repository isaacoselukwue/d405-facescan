"""Unit tests for D405 FaceScan projection math, ring fitting and measurement."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from face_scan.camera import (
    CameraFrame,
    Intrinsics,
    orig_to_upright_pixels,
    rotate_axes_orig_to_upright,
    upright_intrinsics,
    upright_to_orig_pixels,
)
from face_scan.config import MeasurementConfig
from face_scan.detector import FaceDetection, decode_rfdetr_outputs
from face_scan.geometry import (
    Measurement,
    MeasurementSmoother,
    ellipse_perimeter,
    fit_head_ring,
    invalid_measurement,
    measure_frame,
    superellipse_front,
    superellipse_perimeter,
)
from face_scan.landmarks import FACE_OVAL_INDICES, LandmarkResult


def test_ellipse_perimeter_circle_and_ellipse():
    assert ellipse_perimeter(0.1, 0.1) == pytest.approx(2 * math.pi * 0.1, rel=1e-6)
    # Ramanujan II vs high-accuracy numerical integration for a 1.25 aspect ellipse
    a, b = 0.08, 0.10
    t = np.linspace(0, 2 * math.pi, 200001)
    numeric = np.trapezoid(np.sqrt((a * np.sin(t)) ** 2 + (b * np.cos(t)) ** 2), t)
    assert ellipse_perimeter(a, b) == pytest.approx(numeric, rel=1e-5)
    # A superellipse with exponent 2 is an ellipse; fuller exponents have longer perimeters.
    assert superellipse_perimeter(a, b, 2.0) == pytest.approx(ellipse_perimeter(a, b), rel=1e-4)
    assert superellipse_perimeter(a, b, 2.7) > ellipse_perimeter(a, b) * 1.04


def test_fit_head_ring_recovers_synthetic_superellipse():
    rng = np.random.default_rng(42)
    cfg = MeasurementConfig(head_depth_ratio=1.20, width_prior_factor=1.07, superellipse_exponent=2.7, shape_factor=1.0)
    a_true = 0.076
    b_true = cfg.head_depth_ratio * a_true
    zc_true = 0.41
    half_vis = a_true / cfg.width_prior_factor
    xs = np.linspace(-half_vis, half_vis, 81)
    zs = zc_true - superellipse_front(xs, a_true, b_true, cfg.superellipse_exponent) + rng.normal(0, 0.0004, xs.size)
    fit = fit_head_ring(xs, zs, cfg)
    assert fit.a == pytest.approx(a_true, rel=0.02)
    assert fit.b == pytest.approx(b_true, rel=0.02)
    assert fit.zc == pytest.approx(zc_true, abs=0.003)
    assert fit.rmse_mm < 1.5
    expected_c = superellipse_perimeter(a_true, b_true, cfg.superellipse_exponent) * 100.0
    assert fit.circumference_cm == pytest.approx(expected_c, rel=0.02)
    assert fit.circumference_cm == pytest.approx(fit.model_circumference_cm, rel=1e-9)


def test_fit_head_ring_stays_bounded_on_flat_noisy_arc():
    rng = np.random.default_rng(1)
    half = 0.068
    xs = np.linspace(-half, half, 81)
    flat = np.full_like(xs, 0.35) + rng.normal(0, 0.0015, xs.size)
    cfg = MeasurementConfig()
    fit = fit_head_ring(xs, flat, cfg)
    # Width stays in the anatomical band and the depth ratio is fixed by the prior.
    assert half * 1.005 <= fit.a <= half * 1.175
    assert fit.b / fit.a == pytest.approx(cfg.head_depth_ratio, rel=1e-6)
    # A flat arc is a bad fit to any plausible rounded head ring; measure_frame rejects it via RMSE.
    assert fit.rmse_mm > MeasurementConfig().max_rmse_mm
    assert 40.0 < fit.circumference_cm < 70.0


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotation_pixel_intrinsics_and_axes_are_consistent(rotation):
    orig_w, orig_h = 848, 480
    orig = SimpleNamespace(fx=429.786, fy=429.386, ppx=425.656, ppy=237.276)
    K = upright_intrinsics(orig, rotation, orig_w, orig_h)
    if rotation in (0, 180):
        assert (K.width, K.height) == (orig_w, orig_h)
    else:
        assert (K.width, K.height) == (orig_h, orig_w)

    # pick raw pixels near the optical axis where pinhole and distorted projections are comparable
    for u, v in [(400.0, 245.0), (450.0, 260.0), (410.0, 220.0)]:
        z = 0.42
        x_old = (u - orig.ppx) / orig.fx * z
        y_old = (v - orig.ppy) / orig.fy * z
        uu, vv = orig_to_upright_pixels(u, v, orig_w, orig_h, rotation)
        pt = K.deproject(uu, vv, z)
        expected = rotate_axes_orig_to_upright(x_old, y_old, z, rotation)
        np.testing.assert_allclose(pt, expected, atol=1e-9)

        # inverse pixel mapping round-trips
        ub, vb = upright_to_orig_pixels(uu, vv, orig_w, orig_h, rotation)
        assert ub == pytest.approx(u)
        assert vb == pytest.approx(v)


def test_decode_rfdetr_single_and_two_logit_heads():
    boxes = np.zeros((300, 4), np.float32)
    boxes[0] = [0.5, 0.5, 0.2, 0.3]  # normalized cxcywh
    boxes[1] = [0.2, 0.2, 0.1, 0.1]
    logits1 = np.full((300, 1), -8.0, np.float32)
    logits1[0, 0] = 2.0  # sigmoid ~0.88
    logits1[1, 0] = 0.2  # sigmoid ~0.55
    dets = decode_rfdetr_outputs(boxes, logits1, 480, 848, threshold=0.5)
    assert len(dets) == 2
    primary = max(dets, key=lambda d: d.area)
    assert primary.score == pytest.approx(1 / (1 + math.exp(-2.0)), abs=1e-4)
    assert primary.bbox[0] == pytest.approx(0.4 * 480, abs=1e-3)
    assert primary.bbox[2] == pytest.approx(0.6 * 480, abs=1e-3)
    assert primary.bbox[1] == pytest.approx(0.35 * 848, abs=1e-3)

    # two-slot active-first head: face logit slot 0, background slot quiet
    logits2 = np.full((300, 2), -8.0, np.float32)
    logits2[0] = [2.2, -6.4]
    dets2 = decode_rfdetr_outputs(boxes, logits2, 480, 848, threshold=0.5)
    assert len(dets2) == 1
    assert dets2[0].score == pytest.approx(1 / (1 + math.exp(-2.2)), abs=1e-4)


def _synthetic_landmark_face(cx=240.0, cy=470.0, rx=95.0, ry=130.0, eye_y=430.0):
    """Build a 478-landmark array with an elliptical face oval."""
    pts = np.tile(np.array([[cx, cy]], dtype=np.float64), (478, 1))
    n = len(FACE_OVAL_INDICES)
    # start at the top (t = -pi/2) and go around the ellipse
    for k, idx in enumerate(FACE_OVAL_INDICES):
        t = -math.pi / 2 + 2 * math.pi * k / n
        pts[idx] = [cx + rx * math.cos(t), cy + ry * math.sin(t)]
    pts[10] = [cx, cy - ry]            # forehead top
    pts[152] = [cx, cy + ry]           # chin
    pts[33] = [cx - 35.0, eye_y]       # outer eye corners
    pts[263] = [cx + 35.0, eye_y]
    norm = np.zeros((478, 3), dtype=np.float64)
    norm[:, 0] = pts[:, 0] / 480.0
    norm[:, 1] = pts[:, 1] / 848.0
    bbox = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])
    matrix = np.eye(4, dtype=np.float64)
    return LandmarkResult(landmarks_px=pts, landmarks_norm=norm, bbox=bbox, matrix=matrix)


_SYN_CFG = MeasurementConfig()
_SYN_FX = 430.0
_SYN_CX = 240.0
_SYN_Z_FRONT = 0.30
_SYN_HALF_VIS = (95.0 * math.cos(math.asin((385.0 - 470.0) / 130.0)))  # ring half-width in pixels
_SYN_SCALE = _SYN_HALF_VIS / _SYN_FX
# Chosen so the synthetic head matches the default anatomical priors:
#   a = width_prior_factor * (physical forehead half-width),  b = ratio * a
_SYN_A = 0.060332147
_SYN_B = _SYN_CFG.head_depth_ratio * _SYN_A
_SYN_ZC = _SYN_Z_FRONT + _SYN_B
_SYN_EXPECTED_C = superellipse_perimeter(_SYN_A, _SYN_B, _SYN_CFG.superellipse_exponent) * 100.0


def _synthetic_frame(noise_mm=0.4):
    W, H = 480, 848
    K = Intrinsics(fx=_SYN_FX, fy=_SYN_FX, cx=_SYN_CX, cy=424.0, width=W, height=H)
    lm = _synthetic_landmark_face()
    oval = lm.landmarks_px[np.array(FACE_OVAL_INDICES)]
    centroid = oval.mean(axis=0)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.rint(centroid + 1.20 * (oval - centroid)).astype(np.int32)], 255)
    yy, xx = np.nonzero(mask > 0)
    n = _SYN_CFG.superellipse_exponent
    # Superellipse front surface rendered into perspective: solve X = (u-cx)/fx * z(X) on the
    # visible (front) branch.  Pixels outside the projected silhouette are given the flat side depth zc.
    z = np.full(xx.shape, _SYN_ZC - 0.5 * _SYN_B, dtype=np.float64)
    for _ in range(30):
        X = (xx - _SYN_CX) / _SYN_FX * z
        q = np.clip(np.abs(X) / _SYN_A, 0.0, 0.9999)
        z = _SYN_ZC - _SYN_B * (1.0 - q ** n) ** (1.0 / n)
    X_conv = (xx - _SYN_CX) / _SYN_FX * z
    z = np.where(np.abs(X_conv) > _SYN_A * 0.9995, _SYN_ZC, z)
    depth = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(7)
    vals = z.astype(np.float32)
    if noise_mm > 0:
        vals = vals + rng.normal(0, noise_mm / 1000.0, vals.size).astype(np.float32)
    depth[yy, xx] = vals
    color = np.full((H, W, 3), 90, np.uint8)
    frame = CameraFrame(
        color=color, depth_m=depth, K=K, rotation=0, raw_color=color, depth_scale=0.0001,
        timestamp=time.time(), original_intrinsics=None, original_width=W, original_height=H,
    )
    return frame, lm


def test_measure_frame_end_to_end_with_synthetic_landmarks():
    frame, lm = _synthetic_frame()
    det = FaceDetection(np.array([130.0, 320.0, 350.0, 615.0], dtype=np.float32), 0.95)
    m = measure_frame(frame, det, lm, landmarks_iou=0.9, cfg=_SYN_CFG)
    assert m.valid, m.reason
    assert m.used_landmarks
    assert m.quality == "good", (m.quality, m.issues)
    # Depth is a plausible 30-38 cm forehead surface
    assert 28.0 < m.distance_cm < 39.0
    # Visible ring chord is ~11.1 cm; the inferred full head breadth is ~12.0 cm.
    expected_half = 0.05535
    assert m.face_width_cm == pytest.approx(2 * expected_half * 100, rel=0.04)
    assert 42.0 < m.circumference_cm < 46.0
    assert m.circumference_cm == pytest.approx(_SYN_EXPECTED_C, rel=0.03)
    assert m.head_width_cm == pytest.approx(2 * m.fit.a * 100, rel=1e-6)
    assert m.head_depth_cm == pytest.approx(1.20 * m.head_width_cm, rel=1e-3)
    assert m.visible_arc_cm is not None and m.visible_arc_cm >= m.face_width_cm * 0.98
    assert m.fit_rmse_mm is not None and m.fit_rmse_mm < 3.5
    assert m.outline_cm is not None and 40.0 < m.outline_cm < 80.0
    assert m.yaw_deg == pytest.approx(0.0, abs=2.0)
    assert m.pitch_deg == pytest.approx(0.0, abs=2.0)
    assert m.roll_deg == pytest.approx(0.0, abs=2.0)
    assert m.ring_pixels is not None and len(m.ring_pixels) > 30
    assert m.ring_xz is not None and m.ring_xz.shape[1] == 2
    assert m.fit is not None and m.fit.a > 0 and m.fit.b > 0


def test_measure_frame_fallback_and_invalid_paths():
    frame, lm = _synthetic_frame()
    det_fb = FaceDetection(np.array([150.0, 330.0, 330.0, 610.0], dtype=np.float32), 0.92)
    # No landmarks -> depth-only box ring should still produce a single-frame fallback estimate
    m_fb = measure_frame(frame, det_fb, None, landmarks_iou=0.0, cfg=MeasurementConfig())
    assert m_fb.valid, m_fb.reason
    assert not m_fb.used_landmarks
    assert m_fb.quality in ("ok", "good")
    assert m_fb.outline_cm is None
    assert 40.0 < m_fb.circumference_cm < 55.0

    det = FaceDetection(np.array([140.0, 335.0, 340.0, 600.0], dtype=np.float32), 0.92)

    # Missing detection -> invalid
    m_none = measure_frame(frame, None, None, 0.0, MeasurementConfig())
    assert not m_none.valid and m_none.quality == "none"

    # Empty depth -> invalid
    frame.depth_m = np.zeros_like(frame.depth_m)
    m_nodepth = measure_frame(frame, det, lm, 0.9, MeasurementConfig())
    assert not m_nodepth.valid


def test_measurement_smoother_stability_and_reset():
    sm = MeasurementSmoother(maxlen=25, window_s=3.0, stable_min_frames=12, stable_std_cm=0.45)
    now = 1000.0
    for i in range(15):
        m = Measurement(valid=True, quality="good", circumference_cm=56.0 + (0.1 if i % 2 else -0.1), distance_cm=34.0, face_width_cm=14.0, outline_cm=58.0, prompt="ok", used_landmarks=True)
        sm.update(m, now + i * 0.1)
    v = sm.values()
    assert v["count"] == 15
    assert v["circumference_cm"] == pytest.approx(55.9, abs=1e-6)  # 8 lows vs 7 highs -> lower median
    assert v["stable"] is True
    assert v["std_cm"] < 0.45

    # Invalid frames for >1.2 s clear the buffer
    sm.update(invalid_measurement("no face"), now + 3.0)
    assert sm.count == 0
    assert sm.values()["stable"] is False

    # Even steady frames with alternating +-1.5 cm spread should not be called stable
    sm.reset()
    for i in range(15):
        m = Measurement(valid=True, quality="ok", circumference_cm=56.0 + (1.5 if i % 2 else -1.5), distance_cm=34.0, face_width_cm=14.0, outline_cm=58.0, used_landmarks=True)
        sm.update(m, now + 10 + i * 0.1)
    assert sm.values()["stable"] is False

    # Depth-only fallback estimates must never enter the stability buffer
    sm.reset()
    for i in range(15):
        m = Measurement(valid=True, quality="ok", circumference_cm=54.0, distance_cm=34.0, face_width_cm=14.0, used_landmarks=False)
        sm.update(m, now + 20 + i * 0.1)
    assert sm.count == 0
    assert sm.values()["stable"] is False
