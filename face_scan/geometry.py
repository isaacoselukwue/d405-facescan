"""RGB-D face ring measurement: landmarks -> 3D forehead arc -> inferred circumference.

Why this is an estimate
-----------------------
A single D405 view only sees the anterior/frontal surface of the head.  The
visible forehead arc is measured directly in metres from aligned depth.  A
regularised superellipse (exponent ~2.7) is then fit to that 3D arc: its sides
and back half are inferred using anatomical head-depth/head-breadth priors and
a flatter-than-ellipse forehead profile.  The output is a practical estimate
meant to be calibrated against a tape measure, not a medical measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from .config import MeasurementConfig
from .landmarks import (
    CHIN,
    EYE_CORNER_A,
    EYE_CORNER_B,
    FACE_OVAL_INDICES,
    FOREHEAD_TOP,
    HeadPose,
    LandmarkResult,
    pose_from_landmarks,
)


@dataclass
class RingFit:
    a: float                 # half inferred full head breadth (m)
    b: float                 # half inferred full head depth (m)
    zc: float                # ellipse centre depth from camera (m)
    center_x: float          # measured ring centre x in upright camera frame (m)
    half_visible_m: float    # half width of the measured ring (m)
    rmse_mm: float           # front-arc fit RMSE (mm)
    model_circumference_cm: float  # fitted superellipse perimeter (cm, before shape_factor)
    circumference_cm: float  # shape-factor calibrated estimate (cm)

    @property
    def front_z(self) -> float:
        return self.zc - self.b

    @property
    def back_z(self) -> float:
        return self.zc + self.b


@dataclass
class Measurement:
    valid: bool
    quality: str = "none"    # good | ok | poor | none
    reason: str = ""
    prompt: str = ""
    detection_score: float = 0.0
    distance_cm: float | None = None
    face_width_cm: float | None = None
    face_height_cm: float | None = None
    outline_cm: float | None = None
    circumference_cm: float | None = None
    visible_arc_cm: float | None = None
    head_width_cm: float | None = None
    head_depth_cm: float | None = None
    fit_rmse_mm: float | None = None
    depth_coverage: float = 0.0
    ring_coverage: float = 0.0
    ring_span_fraction: float = 0.0
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    used_landmarks: bool = False
    scan_level_label: str = "forehead"
    ring_pixels: np.ndarray | None = None   # (M, 2) upright image pixels, left -> right
    oval_pixels: np.ndarray | None = None   # (36, 2) face oval loop in upright pixels
    ring_xz: np.ndarray | None = None       # (M, 2) [x - center_x, z - zc] metres
    fit: RingFit | None = None
    face_center_px: tuple[float, float] | None = None
    center_point_px: tuple[float, float] | None = None
    scan_level_fraction: float = 0.5
    issues: list[tuple[str, int, str]] = field(default_factory=list)


def invalid_measurement(
    reason: str,
    prompt: str = "",
    detection_score: float = 0.0,
    depth_coverage: float = 0.0,
    **extra,
) -> Measurement:
    return Measurement(
        valid=False,
        quality="none",
        reason=reason,
        prompt=prompt or reason,
        detection_score=float(detection_score),
        depth_coverage=float(depth_coverage),
        **extra,
    )


def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan II ellipse perimeter (accurate to better than 1e-8 for these aspect ratios)."""
    if a <= 0 or b <= 0:
        return 0.0
    h = ((a - b) / (a + b)) ** 2
    return float(math.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + math.sqrt(4.0 - 3.0 * h))))


def superellipse_perimeter(a: float, b: float, n: float) -> float:
    """Perimeter of |x/a|^n + |y/b|^n = 1 (n=2 is an ellipse; n>2 is fuller, like a head)."""
    if a <= 0 or b <= 0:
        return 0.0
    if abs(n - 2.0) < 1e-6:
        return ellipse_perimeter(a, b)
    t = np.linspace(0.0, 2.0 * math.pi, 2049)
    ct, st = np.cos(t), np.sin(t)
    x = a * np.sign(ct) * np.abs(ct) ** (2.0 / n)
    y = b * np.sign(st) * np.abs(st) ** (2.0 / n)
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))))


def superellipse_front(x: np.ndarray, a: float, b: float, n: float) -> np.ndarray:
    """Front-half offset from the centre depth: z(x) = zc - superellipse_front(x, a, b, n).

    Equals ``b`` at x=0 (the front-most point zc-b) and approaches 0 at |x| = a (the side/equator depth zc).
    """
    q = np.clip(np.abs(x) / a, 0.0, 0.9995)
    return b * np.clip(1.0 - q ** n, 1e-9, None) ** (1.0 / n)


def fit_head_ring(
    xs: np.ndarray,
    zs: np.ndarray,
    cfg: MeasurementConfig | None = None,
) -> RingFit:
    """Fit a regularised superellipse to a measured 3D forehead arc.

    Top-down model (x = left/right, z = forward depth from camera):

        z(x) = zc - b * (1 - (|x| / a)^n)^(1/n),   b = head_depth_ratio * a

    ``a`` and ``b`` are half head breadth and half head depth; ``zc`` is the
    centre depth.  The exponent ``n`` (default 2.7) gives the flatter forehead
    and fuller temples of a human head better than a plain ellipse (n=2).  Only
    the front arc is visible, so ``a`` is constrained to a narrow anatomical
    range around the measured forehead half-width [1.005, 1.17] and regularised
    toward ``width_prior_factor``.  The fitted superellipse perimeter is the
    estimated full circumference (times the optional calibration shape_factor).
    """
    cfg = cfg or MeasurementConfig()
    xs = np.asarray(xs, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    if xs.size < 8 or zs.size != xs.size:
        raise ValueError("not enough ring samples to fit")
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    half_vis = max(0.5 * (x_max - x_min), 0.008)
    if xs.size > 48:
        idx = np.linspace(0, xs.size - 1, 48).round().astype(int)
        x_fit, z_fit = xs[idx], zs[idx]
    else:
        x_fit, z_fit = xs, zs

    z_min = float(np.min(z_fit))
    ratio = float(cfg.head_depth_ratio)
    width_prior = float(np.clip(cfg.width_prior_factor, 1.01, 1.16))
    n_exp = float(np.clip(cfg.superellipse_exponent, 2.0, 4.0))
    shape_factor = float(cfg.shape_factor)

    a_lo = half_vis * 1.005
    a_hi = half_vis * 1.175
    a0 = float(np.clip(half_vis * width_prior, a_lo + 1e-6, a_hi - 1e-6))
    # zc must leave the fitted front (zc - b) free to sit at the closest observed
    # point or slightly in front/behind it; b is tied to a.
    zc_lo = z_min + 0.010
    zc_hi = z_min + 0.300
    zc0 = float(np.clip(z_min + ratio * a0 * 0.99, zc_lo + 1e-6, zc_hi - 1e-6))

    sigma_z = 0.0022  # 2.2 mm depth-fit scale

    def model(x_arr, a, zc):
        return zc - superellipse_front(x_arr, a, ratio * a, n_exp)

    def residuals(p):
        a, zc = p
        r_data = (model(x_fit, a, zc) - z_fit) / sigma_z
        r_width = 1.25 * ((a / half_vis - width_prior) / 0.055)
        return np.concatenate([r_data, [r_width]])

    sol = least_squares(
        residuals,
        x0=np.array([a0, zc0], dtype=np.float64),
        bounds=([a_lo, zc_lo], [a_hi, zc_hi]),
        loss="soft_l1",
        f_scale=1.5,
        max_nfev=250,
    )
    a, zc = (float(v) for v in sol.x)
    b = ratio * a
    z_model_all = model(x_fit, a, zc)
    rmse_mm = float(np.sqrt(np.mean((z_model_all - z_fit) ** 2)) * 1000.0)
    perim = superellipse_perimeter(a, b, n_exp)
    circ_cm = perim * shape_factor * 100.0
    return RingFit(
        a=a,
        b=b,
        zc=zc,
        center_x=0.0,
        half_visible_m=half_vis,
        rmse_mm=rmse_mm,
        model_circumference_cm=float(perim * 100.0),
        circumference_cm=float(circ_cm),
    )


def _odd_window(n: int, target: int = 15) -> int:
    w = min(n if n % 2 == 1 else n - 1, target)
    if w < 5:
        return 0
    return w


def _polyline_crossings_u(poly_u: np.ndarray, poly_v: np.ndarray, level: float) -> list[float]:
    crossings: list[float] = []
    n = len(poly_u)
    for i in range(n):
        u1, v1 = float(poly_u[i]), float(poly_v[i])
        u2, v2 = float(poly_u[(i + 1) % n]), float(poly_v[(i + 1) % n])
        if (v1 - level) * (v2 - level) <= 0.0 and abs(v2 - v1) > 1e-9:
            t = (level - v1) / (v2 - v1)
            if -1e-9 <= t <= 1.0 + 1e-9:
                crossings.append(u1 + t * (u2 - u1))
    return crossings


def _sample_depth_median(frame, samples_px: np.ndarray, cfg: MeasurementConfig):
    """samples_px: (M, K, 2) pixel sample positions. Returns median depth per M, coverage, valid mask."""
    depth = frame.depth_m
    h, w = depth.shape[:2]
    ui = np.clip(np.rint(samples_px[..., 0]).astype(np.int32), 0, w - 1)
    vi = np.clip(np.rint(samples_px[..., 1]).astype(np.int32), 0, h - 1)
    zs = depth[vi, ui].astype(np.float64)
    valid = np.isfinite(zs) & (zs >= cfg.depth_min) & (zs <= cfg.depth_max)
    m = samples_px.shape[0]
    med = np.full(m, np.nan, dtype=np.float64)
    for i in range(m):
        vals = zs[i][valid[i]]
        if vals.size >= max(1, valid.shape[1] // 3):
            med[i] = float(np.median(vals))
    coverage = float(np.mean(np.isfinite(med)))
    return med, coverage


def _extract_ring(
    frame,
    center_px: np.ndarray,
    samples_px: np.ndarray,
    cfg: MeasurementConfig,
):
    """Sample, clean, smooth and deproject a ring centreline.

    Returns dict(ok, reason, pts3, center_px, ring_px_span, coverage, span_fraction, z_smooth).
    """
    depth = frame.depth_m
    h, w = depth.shape[:2]
    med, coverage = _sample_depth_median(frame, samples_px, cfg)
    finite = np.isfinite(med)
    min_needed = max(18, int(0.45 * len(med)))
    if int(finite.sum()) < min_needed:
        return {
            "ok": False,
            "reason": "Depth is missing along the scan ring",
            "prompt": "Move into the D405's 15-50 cm range; keep the scan ring inside the frame",
            "coverage": coverage,
        }
    idx = np.flatnonzero(finite)
    i0, i1 = int(idx[0]), int(idx[-1])
    span_fraction = float((i1 - i0 + 1) / len(med))
    if span_fraction < 0.70:
        return {
            "ok": False,
            "reason": "Sides of the scan ring are missing depth",
            "prompt": "Face the D405 squarely and keep your full forehead inside the depth frame",
            "coverage": coverage,
        }
    s = center_px[i0 : i1 + 1]
    z = med[i0 : i1 + 1].copy()
    ok = np.isfinite(z)
    if int(ok.sum()) < 12:
        return {
            "ok": False,
            "reason": "Not enough valid depth on the scan ring",
            "prompt": "Hold still and move into the D405 sweet spot (15-50 cm)",
            "coverage": coverage,
        }
    # fill small internal gaps, then smooth away depth noise
    z_filled = np.interp(np.arange(z.size), np.flatnonzero(ok), z[ok])
    win = _odd_window(z_filled.size, 15)
    z_smooth = savgol_filter(z_filled, window_length=win, polyorder=3) if win >= 5 else z_filled
    # Light extra Gaussian-like smoothing from a second small Savitzky-Golay pass at polyorder 2
    win2 = _odd_window(z_smooth.size, 9)
    if win2 >= 5:
        z_smooth = savgol_filter(z_smooth, window_length=win2, polyorder=2)
    pts3 = frame.deproject(s[:, 0], s[:, 1], z_smooth, precise=True)
    return {
        "ok": True,
        "pts3": np.asarray(pts3, dtype=np.float64),
        "center_px": s,
        "coverage": coverage,
        "span_fraction": span_fraction,
        "z_smooth": z_smooth,
    }


def _lookup_patch_depth(depth: np.ndarray, u: float, v: float, lo: float, hi: float, radius: int = 3):
    h, w = depth.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if ui < 0 or vi < 0 or ui >= w or vi >= h:
        return None
    patch = depth[max(0, vi - radius) : vi + radius + 1, max(0, ui - radius) : ui + radius + 1]
    vals = patch[np.isfinite(patch) & (patch >= lo) & (patch <= hi)]
    if vals.size < 2:
        return None
    return float(np.median(vals))


def _outline_perimeter_and_height(
    frame,
    landmarks: LandmarkResult,
    z_face: float,
    cfg: MeasurementConfig,
) -> tuple[float | None, float | None]:
    P = landmarks.landmarks_px
    oval = P[np.array(FACE_OVAL_INDICES, dtype=int)]
    centroid = oval.mean(axis=0)
    inward = centroid + 0.93 * (oval - centroid)
    lo = max(cfg.depth_min, z_face - 0.16)
    hi = min(cfg.depth_max, z_face + 0.09)
    depth = frame.depth_m
    zs = np.full(len(oval), np.nan, dtype=np.float64)
    for i, (u, v) in enumerate(inward):
        z = _lookup_patch_depth(depth, float(u), float(v), lo, hi, radius=3)
        if z is not None:
            zs[i] = z
    finite = np.isfinite(zs)
    outline_cm = None
    if finite.sum() >= int(0.70 * len(zs)):
        n = len(zs)
        zfill = np.interp(np.arange(n), np.flatnonzero(finite), zs[finite])
        # deproject using the landmark boundary pixels with the near-boundary depth
        pts = frame.K.deproject(oval[:, 0], oval[:, 1], zfill)
        closed = np.vstack([pts, pts[0]])
        outline_cm = float(np.sum(np.linalg.norm(np.diff(closed, axis=0), axis=1)) * 100.0)

    # 3D face height: forehead top -> chin, using depth sampled slightly inside the oval
    height_cm = None
    try:
        p_top, p_chin = P[FOREHEAD_TOP], P[CHIN]
        q_top = p_top + 0.10 * (centroid - p_top)
        q_chin = p_chin + 0.10 * (centroid - p_chin)
        zt = _lookup_patch_depth(depth, float(q_top[0]), float(q_top[1]), lo, hi, radius=3)
        zc = _lookup_patch_depth(depth, float(q_chin[0]), float(q_chin[1]), lo, hi, radius=3)
        if zt is not None and zc is not None:
            a = frame.K.deproject(*p_top, zt)
            b = frame.K.deproject(*p_chin, zc)
            height_cm = float(np.linalg.norm(a - b) * 100.0)
    except Exception:
        height_cm = None
    return outline_cm, height_cm


def measure_frame(
    frame,
    detection,
    landmarks: LandmarkResult | None = None,
    landmarks_iou: float = 0.0,
    cfg: MeasurementConfig | None = None,
    ring_fraction: float | None = None,
    scan_offset: float = 0.0,
) -> Measurement:
    """Measure a face from one aligned RGB-D frame.

    Parameters
    ----------
    frame : CameraFrame
    detection : FaceDetection | None
        Primary RF-DETR face detection.
    landmarks : LandmarkResult | None
        Face-oval landmarks matched to that detection.
    landmarks_iou : float
        IoU between the RF-DETR box and landmark face box; low IoU falls back to a depth-only ring.
    ring_fraction : float
        Scan-ring height in face-local coordinates (0 = forehead top, 1 = eye line).
    scan_offset : float
        User adjustment added to the ring fraction (Up/Down keys).
    """
    cfg = cfg or MeasurementConfig()
    if detection is None:
        return invalid_measurement(
            "Waiting for RF-DETR to detect a face",
            "Sit in front of the D405, look toward the lens and keep your face in frame",
        )

    bbox = np.asarray(detection.bbox, dtype=np.float64)
    score = float(detection.score)
    h, w = frame.depth_m.shape[:2]
    use_lm = landmarks is not None and float(landmarks_iou) >= cfg.min_landmark_iou
    lm = landmarks if use_lm else None

    # ---------------- inner-face depth & distance ----------------
    oval_px = None
    pose = HeadPose(None, None, 0.0)
    if use_lm and lm is not None:
        pose = pose_from_landmarks(lm)
        oval_px = lm.landmarks_px[np.array(FACE_OVAL_INDICES, dtype=int)].copy()
        centroid = oval_px.mean(axis=0)
        inner_poly = centroid + 0.82 * (oval_px - centroid)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(inner_poly).astype(np.int32)], 255)
        mask = mask > 0
    else:
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        ix1 = int(np.clip(x1 + 0.22 * bw, 0, w - 1))
        ix2 = int(np.clip(x2 - 0.22 * bw, 0, w - 1))
        iy1 = int(np.clip(y1 + 0.22 * bh, 0, h - 1))
        iy2 = int(np.clip(y2 - 0.22 * bh, 0, h - 1))
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            return invalid_measurement(
                "Face box is too small to measure",
                "Move closer to the D405 (sweet spot 15-50 cm)",
                score,
            )
        mask = np.zeros((h, w), dtype=bool)
        mask[iy1 : iy2 + 1, ix1 : ix2 + 1] = True
        centroid = np.array([(ix1 + ix2) * 0.5, (iy1 + iy2) * 0.5])

    roi = frame.depth_m[mask].astype(np.float64)
    good = np.isfinite(roi) & (roi >= cfg.depth_min) & (roi <= cfg.depth_max)
    depth_coverage = float(np.mean(good)) if roi.size else 0.0
    if int(good.sum()) < 25 or depth_coverage < 0.35:
        return invalid_measurement(
            "Not enough valid depth on the face",
            "Move into the D405's 15-50 cm range and avoid dark/glossy obstructions",
            score,
            depth_coverage=depth_coverage,
        )
    z_face = float(np.median(roi[good]))
    distance_cm = z_face * 100.0

    # ---------------- scan ring extraction ----------------
    frac_cfg = cfg.ring_fraction if ring_fraction is None else float(ring_fraction)
    issues: list[tuple[str, int, str]] = []
    scan_label = "forehead"
    scan_frac_used = frac_cfg
    skip_issue = None

    ring_pixels = None
    ring = None
    pose_roll_deg = 0.0
    span_px = 0.0

    if use_lm and lm is not None and oval_px is not None:
        P = lm.landmarks_px
        eye_a, eye_b = P[EYE_CORNER_A].astype(np.float64), P[EYE_CORNER_B].astype(np.float64)
        if eye_b[0] < eye_a[0]:
            eye_a, eye_b = eye_b, eye_a
        eye_vec = eye_b - eye_a
        eye_dist = float(np.linalg.norm(eye_vec))
        if eye_dist >= 4.0:
            ex = eye_vec / eye_dist
            ey = np.array([-ex[1], ex[0]], dtype=np.float64)  # points down in image coords
            origin = P[FOREHEAD_TOP].astype(np.float64)
            rel = oval_px - origin
            oval_u = rel @ ex
            oval_v = rel @ ey
            eyes_v = 0.5 * (float((P[EYE_CORNER_A] - origin) @ ey) + float((P[EYE_CORNER_B] - origin) @ ey))
            face_height_px = float(np.max(oval_v) - min(0.0, float(np.min(oval_v))))
            face_height_px = max(face_height_px, eye_dist * 2.0, 20.0)
            frac = float(np.clip(frac_cfg + scan_offset, 0.22, 0.90))
            scan_frac_used = frac
            ring_v = max(eyes_v, 6.0) * frac
            crossings = _polyline_crossings_u(oval_u, oval_v, ring_v)
            if len(crossings) >= 2:
                u_lo, u_hi = min(crossings), max(crossings)
                if u_hi - u_lo >= max(24.0, 0.75 * eye_dist):
                    band_px = float(np.clip(cfg.band_fraction * face_height_px, 2.5, 10.0))
                    s_local = np.linspace(u_lo, u_hi, 81)
                    dv = np.linspace(-band_px, band_px, 7)
                    S, V = np.meshgrid(s_local, ring_v + dv, indexing="ij")
                    samples_x = origin[0] + S * ex[0] + V * ey[0]
                    samples_y = origin[1] + S * ex[1] + V * ey[1]
                    samples_px = np.stack([samples_x, samples_y], axis=-1)
                    centers_u = s_local
                    centers_x = origin[0] + centers_u * ex[0] + ring_v * ey[0]
                    centers_y = origin[1] + centers_u * ex[1] + ring_v * ey[1]
                    center_px = np.stack([centers_x, centers_y], axis=-1)
                    ring = _extract_ring(frame, center_px, samples_px, cfg)
                    span_px = float(np.linalg.norm((u_hi - u_lo) * ex))
                    pose_roll_deg = float(pose.roll_deg)
                    scan_label = "forehead" if frac >= 0.38 else "upper forehead"
                else:
                    skip_issue = "Face oval is too narrow at the scan ring — move closer"
            else:
                skip_issue = "Could not locate the forehead ring on the face mesh"
        else:
            skip_issue = "Face mesh eye line unavailable — using depth-only ring"

    if ring is None:
        # Fallback: use the RF-DETR face box to place a horizontal ring in the upper face.
        use_lm = False
        lm = None
        oval_px = None
        pose = HeadPose(None, None, 0.0)
        pose_roll_deg = 0.0
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw < 36 or bh < 48:
            return invalid_measurement(
                "Face box is too small for a scan ring",
                "Move closer to the D405 (sweet spot 15-50 cm)",
                score,
                depth_coverage=depth_coverage,
            )
        # For the fallback, Up/Down shifts the scan line around the upper-face default of 30%.
        frac = float(np.clip(0.30 + 0.45 * scan_offset, 0.16, 0.58))
        scan_frac_used = 0.30 + scan_offset
        y_scan = y1 + frac * bh
        xa, xb = x1 + 0.10 * bw, x2 - 0.10 * bw
        us = np.linspace(xa, xb, 81)
        band_px = float(np.clip(cfg.band_fraction * max(bh, 80.0), 2.5, 10.0))
        rows = np.arange(-int(math.ceil(band_px)), int(math.ceil(band_px)) + 1, dtype=np.float64)
        U, V = np.meshgrid(us, y_scan + rows, indexing="ij")
        samples_px = np.stack([U, V], axis=-1)
        center_px = np.stack([us, np.full_like(us, y_scan)], axis=-1)
        ring = _extract_ring(frame, center_px, samples_px, cfg)
        span_px = float(np.hypot(xb - xa, 0.0))
        scan_label = "upper face (depth-only)"
        issues.append(("ok", 20, skip_issue or "Face mesh unavailable — using a depth-only ring from the RF-DETR box"))

    if not ring.get("ok"):
        return invalid_measurement(
            ring.get("reason", "Scan ring depth unavailable"),
            ring.get("prompt", "Hold still and keep your forehead inside the depth frame"),
            score,
            depth_coverage=depth_coverage,
            oval_pixels=oval_px,
            used_landmarks=bool(use_lm),
            yaw_deg=pose.yaw_deg,
            pitch_deg=pose.pitch_deg,
            roll_deg=pose.roll_deg if use_lm else None,
            face_center_px=(float(centroid[0]), float(centroid[1])),
        )

    pts3 = ring["pts3"]
    ring_pixels = ring["center_px"]
    ring_coverage = float(ring["coverage"])
    span_fraction = float(ring["span_fraction"])

    # De-rotate around the optical axis so the ring is horizontal in the fit frame.
    theta = math.radians(pose_roll_deg)
    ct, st = math.cos(theta), math.sin(theta)
    X, Y, Z = pts3[:, 0], pts3[:, 1], pts3[:, 2]
    Xr = ct * X + st * Y
    Yr = -st * X + ct * Y
    Zr = Z

    if Xr[-1] < Xr[0]:
        Xr = Xr[::-1]
        Yr = Yr[::-1]
        Zr = Zr[::-1]
        pts3 = pts3[::-1]
        ring_pixels = ring_pixels[::-1].copy()
        xs_arc = np.sqrt(np.sum(np.diff(pts3, axis=0) ** 2, axis=1))
        visible_arc_cm = float(np.sum(xs_arc) * 100.0)
    else:
        visible_arc_cm = float(np.sum(np.linalg.norm(np.diff(pts3, axis=0), axis=1)) * 100.0)

    center_x = 0.5 * (float(Xr[0]) + float(Xr[-1]))
    xs = Xr - center_x
    zs = Zr
    face_width_cm = float(np.linalg.norm(pts3[-1] - pts3[0]) * 100.0)

    try:
        fit = fit_head_ring(xs, zs, cfg)
        fit.center_x = center_x
    except Exception as exc:
        return invalid_measurement(
            f"Ring fit failed: {exc}",
            "Hold still and keep your full forehead in view",
            score,
            depth_coverage=depth_coverage,
            ring_coverage=ring_coverage,
            used_landmarks=bool(use_lm),
            oval_pixels=oval_px,
            ring_pixels=ring_pixels,
            face_center_px=(float(centroid[0]), float(centroid[1])),
        )

    ring_xz = np.stack([xs, zs - fit.zc], axis=1)

    # ---------------- face outline / height ----------------
    outline_cm = None
    face_height_cm = None
    if use_lm and lm is not None:
        outline_cm, face_height_cm = _outline_perimeter_and_height(frame, lm, z_face, cfg)

    center_point_px = ring_pixels[len(ring_pixels) // 2] if ring_pixels is not None and len(ring_pixels) else centroid

    # ---------------- sanity and quality gating ----------------
    c_lo, c_hi = cfg.circumference_range_cm
    if not (c_lo <= fit.circumference_cm <= c_hi):
        return invalid_measurement(
            "Estimated circumference is outside the plausible range",
            "Re-centre your face, keep it upright and hold still",
            score,
            depth_coverage=depth_coverage,
            ring_coverage=ring_coverage,
            used_landmarks=bool(use_lm),
            oval_pixels=oval_px,
            ring_pixels=ring_pixels,
            face_center_px=(float(centroid[0]), float(centroid[1])),
        )
    if fit.rmse_mm > cfg.max_rmse_mm:
        return invalid_measurement(
            "The 3D ring fit is too noisy",
            "Hold still — steadying the scan ring",
            score,
            depth_coverage=depth_coverage,
            ring_coverage=ring_coverage,
            used_landmarks=bool(use_lm),
            oval_pixels=oval_px,
            ring_pixels=ring_pixels,
            face_center_px=(float(centroid[0]), float(centroid[1])),
        )

    def add_issue(sev: str, prio: int, text: str) -> None:
        issues.append((sev, prio, text))

    if score < cfg.min_confidence:
        add_issue("poor", 1, "Low face-detection confidence — steady your face in view")
    elif score < cfg.good_confidence:
        add_issue("ok", 15, "Modest face-detection confidence — hold still")

    if use_lm:
        if pose.yaw_deg is not None:
            ay = abs(pose.yaw_deg)
            if ay > cfg.ok_yaw_deg:
                add_issue("poor", 2, "Turn to face the D405 straight on")
            elif ay > cfg.good_yaw_deg:
                add_issue("ok", 2, "Turn slightly toward the camera for a cleaner ring")
        if pose.pitch_deg is not None:
            ap = abs(pose.pitch_deg)
            if ap > cfg.ok_pitch_deg:
                add_issue("poor", 3, "Look straight at the camera")
            elif ap > cfg.good_pitch_deg:
                add_issue("ok", 3, "Level your chin toward the camera")
        ar = abs(pose.roll_deg)
        if ar > cfg.ok_roll_deg:
            add_issue("poor", 4, "Keep your head upright")
        elif ar > cfg.good_roll_deg:
            add_issue("ok", 4, "Straighten your head slightly")
    else:
        if skip_issue:
            add_issue("ok", 20, skip_issue)
        else:
            add_issue("ok", 20, "Face mesh unavailable — using a depth-only ring")

    if depth_coverage < cfg.ok_depth_coverage:
        add_issue("poor", 5, "Hold still — depth is patchy on the face")
    elif depth_coverage < cfg.good_depth_coverage:
        add_issue("ok", 5, "Depth coverage is a little patchy")
    if span_fraction < 0.82:
        add_issue("ok", 6, "Centre your face — sides of the scan ring are clipped")

    if distance_cm > max(cfg.good_distance_max, 0.62) * 100.0:
        add_issue("poor", 7, "Move closer — D405 depth is best within 50 cm")
    elif distance_cm > cfg.good_distance_max * 100.0:
        add_issue("ok", 7, "Move a little closer (sweet spot 15-50 cm)")
    if distance_cm < cfg.good_distance_min * 100.0:
        if distance_cm < 0.13 * 100.0:
            add_issue("poor", 7, "Move back from the D405 — too close for stable depth")
        else:
            add_issue("ok", 8, "Move back a little (sweet spot 15-50 cm)")

    if fit.rmse_mm > cfg.ok_rmse_mm:
        add_issue("poor", 9, "Hold still — the 3D ring fit is noisy")
    elif fit.rmse_mm > cfg.good_rmse_mm:
        add_issue("ok", 9, "Hold still — steadying the ring fit")

    if span_px < cfg.good_min_face_width_px * 0.72:
        add_issue("poor", 10, "Move closer so the scan ring fills more of the frame")
    elif span_px < cfg.good_min_face_width_px:
        add_issue("ok", 10, "Move a little closer for a more precise ring")
    if ring_coverage < 0.72:
        add_issue("ok", 11, "Hold still — depth flickers along the scan ring")

    severe = [x for x in issues if x[0] == "poor"]
    if severe:
        quality = "poor"
        prompt = sorted(severe, key=lambda t: t[1])[0][2]
    elif issues:
        quality = "ok"
        prompt = sorted(issues, key=lambda t: (0 if t[0] == "ok" else 1, t[1]))[0][2]
    else:
        quality = "good"
        prompt = "Good scan — hold still"

    return Measurement(
        valid=True,
        quality=quality,
        prompt=prompt,
        detection_score=score,
        distance_cm=distance_cm,
        face_width_cm=face_width_cm,
        face_height_cm=face_height_cm,
        outline_cm=outline_cm,
        circumference_cm=float(fit.circumference_cm),
        visible_arc_cm=visible_arc_cm,
        head_width_cm=float(fit.a * 2.0 * 100.0),
        head_depth_cm=float(fit.b * 2.0 * 100.0),
        fit_rmse_mm=float(fit.rmse_mm),
        depth_coverage=depth_coverage,
        ring_coverage=ring_coverage,
        ring_span_fraction=span_fraction,
        yaw_deg=pose.yaw_deg if use_lm else None,
        pitch_deg=pose.pitch_deg if use_lm else None,
        roll_deg=pose.roll_deg if use_lm else None,
        used_landmarks=bool(use_lm),
        scan_level_label=scan_label,
        ring_pixels=ring_pixels,
        oval_pixels=oval_px,
        ring_xz=ring_xz,
        fit=fit,
        face_center_px=(float(centroid[0]), float(centroid[1])),
        center_point_px=(float(center_point_px[0]), float(center_point_px[1])) if center_point_px is not None else None,
        scan_level_fraction=float(scan_frac_used),
        issues=issues,
    )


class MeasurementSmoother:
    """Temporal median/stability buffer for live scan readings."""

    def __init__(self, maxlen: int = 25, window_s: float = 3.0, stable_min_frames: int = 12, stable_std_cm: float = 0.45):
        from collections import deque

        self.maxlen = int(maxlen)
        self.window_s = float(window_s)
        self.stable_min_frames = int(stable_min_frames)
        self.stable_std_cm = float(stable_std_cm)
        self._samples: deque = deque(maxlen=self.maxlen)
        self._last_valid_time: float | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._last_valid_time = None

    def update(self, m: Measurement, timestamp: float) -> None:
        # let old samples expire when the face is lost or quality is bad
        cutoff = timestamp - self.window_s
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        if not m.valid:
            if self._last_valid_time is not None and timestamp - self._last_valid_time > 1.2:
                self.reset()
            return
        # Only landmark-confirmed rings feed the stability buffer.  The depth-only box
        # fallback is shown as a single-frame estimate, but is not allowed to become STABLE.
        if m.quality in ("good", "ok") and m.used_landmarks and m.circumference_cm is not None:
            self._samples.append(
                (float(timestamp), float(m.circumference_cm), float(m.distance_cm or 0.0), float(m.face_width_cm or 0.0), float(m.outline_cm) if m.outline_cm is not None else float("nan"))
            )
            self._last_valid_time = float(timestamp)

    @property
    def count(self) -> int:
        return len(self._samples)

    def values(self) -> dict:
        if not self._samples:
            return {
                "count": 0,
                "circumference_cm": None,
                "distance_cm": None,
                "face_width_cm": None,
                "outline_cm": None,
                "std_cm": None,
                "stable": False,
            }
        arr = np.array(self._samples, dtype=np.float64)
        circ = arr[:, 1]
        out = arr[:, 4]
        out_vals = out[np.isfinite(out)]
        std = float(np.std(circ[-self.stable_min_frames * 2 :])) if circ.size >= 2 else 0.0
        stable = bool(circ.size >= self.stable_min_frames and std <= self.stable_std_cm)
        return {
            "count": int(circ.size),
            "circumference_cm": float(np.median(circ)),
            "distance_cm": float(np.median(arr[:, 2])),
            "face_width_cm": float(np.median(arr[:, 3])),
            "outline_cm": float(np.median(out_vals)) if out_vals.size else None,
            "std_cm": std,
            "stable": stable,
        }
