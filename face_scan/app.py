"""D405 FaceScan application entry point and live RGB-D scanning loop."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import queue
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .camera import CameraError, CameraFrame, RealSenseCamera, rotate_image
from .config import (
    AppConfig,
    DEFAULT_CAPTURES_DIR,
    DEFAULT_MODELS_DIR,
    FACE_MODELS,
    MeasurementConfig,
)
from .detector import (
    DetectionSnapshot,
    DetectionWorker,
    FaceDetection,
    OnnxFaceDetector,
    OpenVINOFaceDetector,
    PyTorchFaceDetector,
    next_orientation,
    pick_primary,
)
from .geometry import Measurement, MeasurementSmoother, invalid_measurement, measure_frame
from .landmarks import FaceLandmarkerWrapper, LandmarkResult, select_landmarks
from .models import AssetError, ensure_assets
from .orientation import choose_orientation_suggestion
from .recording import ClipRecorder, ClipResult
from .render import UI_H, UI_W, DashboardContext, header_control_rects, point_in_rect, render_dashboard
from .vlm import DEFAULT_QUESTION, VLM_DIR_NAME, VlmWorker

WINDOW_TITLE = "D405 FaceScan  |  RF-DETR RGB-D"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="d405-facescan",
        description="RGB-D face circumference scanner for Intel RealSense D405 + RF-DETR (OpenVINO iGPU).",
    )
    p.add_argument("--model", choices=sorted(FACE_MODELS), default="medium", help="RF-DETR face checkpoint (default: medium).")
    p.add_argument("--runtime", choices=["openvino", "onnx", "pytorch"], default="openvino", help="Inference backend (default: openvino).")
    p.add_argument("--device", default="GPU", help="OpenVINO device: GPU or CPU (default: GPU, falls back to CPU).")
    p.add_argument("--precision", choices=["auto", "f16", "f32"], default="auto", help="OpenVINO compute precision (auto: f16 on GPU, f32 on CPU).")
    p.add_argument("--threshold", type=float, default=0.5, help="RF-DETR face confidence threshold (default: 0.5).")
    p.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=None, help="CCW rotation applied to raw D405 frames (default: last saved view, else 90; auto-suggest can correct it).")
    p.add_argument("--no-mirror", action="store_true", help="Do not mirror the RGB/depth preview.")
    p.add_argument("--width", type=int, default=848, help="Stream width (default 848).")
    p.add_argument("--height", type=int, default=480, help="Stream height (default 480).")
    p.add_argument("--fps", type=int, default=30, help="Stream FPS (default 30).")
    p.add_argument("--serial", default=None, help="Optional RealSense serial number.")
    p.add_argument("--ring-fraction", type=float, default=0.50, help="Forehead ring height (0=hairline top, 1=eye line; default 0.50).")
    p.add_argument("--head-depth-ratio", type=float, default=1.20, help="Inferred head depth / breadth prior (default 1.20).")
    p.add_argument("--ring-exponent", type=float, default=2.7, help="Superellipse cross-section exponent (2=ellipse, ~2.7-3=head-like; default 2.7).")
    p.add_argument("--shape-factor", type=float, default=1.00, help="Final circumference calibration multiplier (default 1.00; tune vs tape measure).")
    p.add_argument("--captures", default=str(DEFAULT_CAPTURES_DIR), help="Directory for saved scan PNG/JSON files.")
    p.add_argument("--models", default=str(DEFAULT_MODELS_DIR), help="Directory containing model assets.")
    p.add_argument("--no-landmarks", action="store_true", help="Disable MediaPipe landmarks (depth-only fallback ring).")
    p.add_argument("--no-window", action="store_true", help="Run without an OpenCV window (for diagnostics/tests).")
    p.add_argument("--frames", type=int, default=0, help="Stop after N frames (0 = run until Q; useful with --no-window).")
    p.add_argument("--save-last", action="store_true", help="With --no-window, save the final composite and JSON.")
    p.add_argument("--vlm-device", default="CPU", help="OpenVINO device for the VLM (default CPU; GPU optional).")
    p.add_argument("--vlm-model-dir", default=None, help="Path to Qwen3-VL-2B-Instruct-int4-ov (default: <models>/Qwen3-VL-2B-Instruct-int4-ov).")
    p.add_argument("--vlm-max-tokens", type=int, default=72, help="Max new tokens for VLM frame answers (default 72).")
    p.add_argument("--no-vlm", action="store_true", help="Disable the local VLM assistant.")
    p.add_argument("--max-clip-seconds", type=float, default=30.0, help="Maximum recording length in seconds (default 30).")
    p.add_argument("--record-seconds", type=float, default=0.0, help="Headless automation: record and summarize a clip of this length after startup.")
    p.add_argument("--ask", default=None, help="Ask the local VLM this question about a live frame (works with or without --no-window).")
    return p


def _screen_size() -> tuple[int, int]:
    try:
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return 1920, 1080


def _fit_window() -> tuple[int, int]:
    sw, sh = _screen_size()
    avail_w, avail_h = int(sw * 0.94), int(sh * 0.90)
    scale = min(avail_w / UI_W, avail_h / UI_H, 1.0)
    return int(round(UI_W * scale)), int(round(UI_H * scale))


_PREFS_FILENAME = ".facescan_prefs.json"


def load_saved_rotation(models_dir: Path) -> int | None:
    path = Path(models_dir) / _PREFS_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rot = int(data.get("rotation_ccw_deg"))
        if rot in (0, 90, 180, 270):
            return rot
    except Exception:
        pass
    return None


def save_rotation_pref(models_dir: Path, rotation: int) -> None:
    path = Path(models_dir) / _PREFS_FILENAME
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"rotation_ccw_deg": int(rotation) % 360}, indent=2), encoding="utf-8")
    except Exception:
        pass


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _measurement_summary(m: Measurement) -> dict:
    d = asdict(m)
    for key in ("ring_pixels", "oval_pixels", "ring_xz", "issues"):
        d.pop(key, None)
    fit = d.get("fit")
    if isinstance(fit, dict):
        d["fit"] = {k: v for k, v in fit.items() if k not in ("center_x",)}
    return _jsonable(d)


def save_scan(
    dashboard: np.ndarray,
    ctx: DashboardContext,
    app_cfg: AppConfig,
    camera_info: dict,
    captures_dir: Path,
) -> tuple[Path, Path]:
    captures_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = f"facescan_{stamp}"
    k = 1
    while (captures_dir / f"{base}.png").exists():
        base = f"facescan_{stamp}_{k}"
        k += 1
    png_path = captures_dir / f"{base}.png"
    json_path = captures_dir / f"{base}.json"
    if not cv2.imwrite(str(png_path), dashboard):
        raise RuntimeError(f"Could not write {png_path}")
    m = ctx.measurement
    payload = {
        "schema": "d405-facescan/v1",
        "app_version": __version__,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "image": png_path.name,
        "disclaimer": (
            "Single-view RGB-D estimate. The back of the head is not observed by a frontal D405; "
            "circumference is inferred with anatomical priors. Calibrate against a tape measure. Not a medical device."
        ),
        "camera": camera_info,
        "model": {
            "name": ctx.model_name,
            "runtime": ctx.runtime_label,
            "threshold": app_cfg.threshold,
        },
        "preview": {
            "rotation_ccw_deg": ctx.rotation,
            "mirror": ctx.mirror,
            "ring_fraction": ctx.ring_fraction,
            "orbit_deg": ctx.orbit_deg,
        },
        "calibration": {
            "head_depth_ratio": app_cfg.measurement.head_depth_ratio,
            "width_prior_factor": app_cfg.measurement.width_prior_factor,
            "superellipse_exponent": app_cfg.measurement.superellipse_exponent,
            "shape_factor": app_cfg.measurement.shape_factor,
        },
        "measurement": _measurement_summary(m),
        "smoothed": _jsonable(ctx.smoothed),
        "prompt": ctx.measurement.prompt,
        "stable": bool(ctx.smoothed.get("stable")),
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return png_path, json_path


def prompt_for_question(default: str = DEFAULT_QUESTION) -> str | None:
    """Small modal text dialog for typing a question about the current frame."""
    try:
        import tkinter as tk
        from tkinter import simpledialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        q = simpledialog.askstring(
            "Ask the local VLM",
            "Question about the current D405 frame:",
            initialvalue=default,
            parent=root,
        )
        root.destroy()
        return q
    except Exception as exc:
        print(f"[FaceScan] Question dialog unavailable ({exc}); using the default question.", file=sys.stderr)
        return default


def save_qa(
    captures_dir: Path,
    question: str,
    vlm_state: dict,
    cam_info: dict,
    extra: dict | None = None,
) -> tuple[Path, Path]:
    captures_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = f"vlm_qa_{stamp}"
    k = 1
    while (captures_dir / f"{base}.json").exists():
        base = f"vlm_qa_{stamp}_{k}"
        k += 1
    txt_path = captures_dir / f"{base}.txt"
    json_path = captures_dir / f"{base}.json"
    answer = str(vlm_state.get("answer") or vlm_state.get("error") or "")
    txt_path.write_text(f"Question: {question}\n\n{answer}\n", encoding="utf-8")
    payload = {
        "schema": "d405-facescan-vlm-qa/v1",
        "asked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "question": question,
        "answer": answer,
        "status": vlm_state.get("status"),
        "model": vlm_state.get("model"),
        "device": vlm_state.get("device"),
        "elapsed_s": vlm_state.get("elapsed_s"),
        "local_processing": True,
        "camera": cam_info,
        "context": extra or {},
        "note": "VLM answers about a camera frame can be wrong or incomplete; verify important details.",
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(payload), fh, indent=2)
    return txt_path, json_path


def _build_detector(cfg: AppConfig, assets: dict[str, Path], spec):
    if cfg.runtime == "openvino":
        return OpenVINOFaceDetector(
            assets["ir_xml"],
            device=cfg.device,
            precision=cfg.resolve_precision(),
            threshold=cfg.threshold,
            cache_dir=cfg.models_dir / "ov_cache",
            default_input_size=spec.input_size,
        )
    if cfg.runtime == "onnx":
        return OnnxFaceDetector(assets["onnx"], threshold=cfg.threshold, default_input_size=spec.input_size)
    return PyTorchFaceDetector(assets["checkpoint"], threshold=cfg.threshold)


def run(args: argparse.Namespace) -> int:
    spec = FACE_MODELS[args.model]
    if args.runtime == "pytorch" and not spec.native_ckpt_filename:
        print(f"[FaceScan] {spec.display_name} has no native PyTorch checkpoint; choose --runtime openvino or onnx.", file=sys.stderr)
        return 2
    args.captures = str(Path(args.captures).resolve())
    args.models = str(Path(args.models).resolve())
    models_dir = Path(args.models)
    captures_dir = Path(args.captures)

    if args.rotate is None:
        saved_rot = load_saved_rotation(models_dir)
        rotation_start = saved_rot if saved_rot is not None else 90
    else:
        rotation_start = int(args.rotate)

    meas = MeasurementConfig()
    meas.ring_fraction = float(args.ring_fraction)
    meas.head_depth_ratio = float(args.head_depth_ratio)
    meas.superellipse_exponent = float(args.ring_exponent)
    meas.shape_factor = float(args.shape_factor)
    if not (0.95 <= meas.head_depth_ratio <= 1.6):
        print("[FaceScan] --head-depth-ratio should be between 0.95 and 1.6 (typical adult ~1.15-1.30).", file=sys.stderr)
        return 2
    if not (0.90 <= meas.shape_factor <= 1.30):
        print("[FaceScan] --shape-factor should be between 0.90 and 1.30.", file=sys.stderr)
        return 2
    if not (2.0 <= meas.superellipse_exponent <= 4.0):
        print("[FaceScan] --ring-exponent should be between 2.0 (ellipse) and 4.0 (boxier).", file=sys.stderr)
        return 2

    cfg = AppConfig(
        model_key=args.model,
        runtime=args.runtime,
        device=args.device,
        precision=args.precision,
        threshold=float(args.threshold),
        rotation=str(rotation_start),
        default_rotation=int(rotation_start),
        mirror=not args.no_mirror,
        width=int(args.width),
        height=int(args.height),
        fps=int(args.fps),
        serial=args.serial,
        models_dir=models_dir,
        captures_dir=captures_dir,
        measurement=meas,
    )

    print(f"[FaceScan] D405 FaceScan {__version__}")
    try:
        assets = ensure_assets(cfg.model_key, models_dir, runtime=cfg.runtime, need_landmarks=not args.no_landmarks)
    except AssetError as exc:
        print(f"[FaceScan] Model asset error: {exc}", file=sys.stderr)
        return 2

    # camera first, so model compilation overlaps nothing and errors are clear
    camera = RealSenseCamera(width=cfg.width, height=cfg.height, fps=cfg.fps, serial=cfg.serial)
    try:
        camera.start()
    except CameraError as exc:
        print(f"[FaceScan] Camera error: {exc}", file=sys.stderr)
        return 1
    cam_info = camera.info()
    print(
        f"[FaceScan] Camera: {cam_info['name']} (S/N {cam_info['serial']}, USB {cam_info['usb']}, FW {cam_info['firmware']}); "
        f"depth scale {cam_info['depth_scale_m']:.6f} m/count; stream {cam_info['width']}x{cam_info['height']}@{cam_info['fps']}"
    )

    rotation = int(rotation_start)
    try:
        for _ in range(max(1, cfg.warmup_frames)):
            first_frame = camera.grab(rotation)
    except CameraError as exc:
        print(f"[FaceScan] Camera error during warm-up: {exc}", file=sys.stderr)
        camera.close()
        return 1

    try:
        detector = _build_detector(cfg, assets, spec)
    except Exception as exc:
        print(f"[FaceScan] Could not initialise RF-DETR ({cfg.runtime}): {exc}", file=sys.stderr)
        camera.close()
        return 1
    print(f"[FaceScan] Detector: {spec.display_name} | {detector.label} | threshold {cfg.threshold:.2f}")

    landmarker = None
    if not args.no_landmarks:
        try:
            landmarker = FaceLandmarkerWrapper(assets["landmarks"], num_faces=2, min_confidence=0.25)
            print("[FaceScan] Landmarks: MediaPipe Face Landmarker (478 pts, face oval + pose)")
        except Exception as exc:
            print(f"[FaceScan] Landmarks unavailable ({exc}); continuing with depth-only ring fallback.")
            landmarker = None

    print(f"[FaceScan] Preview: {UI_W}x{UI_H} dashboard; rotation {rotation} deg CCW; mirror {'on' if cfg.mirror else 'off'}")
    if rotation != 0:
        print("[FaceScan] If the preview is sideways, press R until it is upright. Press Q to quit.")

    worker = DetectionWorker(detector, cfg.threshold, rotation)
    worker.start()

    # Suggestive auto-orientation: ask the worker for face detections on all four rotations in
    # the background; landmarks + scoring run on the main thread when the probe returns.
    orientation_suggestion: int | None = None
    pending_probe_token: int | None = None
    pending_probe_raw: np.ndarray | None = None
    probe_user_initiated = False
    if landmarker is not None:
        pending_probe_raw = first_frame.raw_color.copy()
        pending_probe_token = worker.request_orientation_probe(pending_probe_raw)
        probe_user_initiated = False

    # Lightweight local VLM assistant (lazy loaded on first question or clip summary).
    vlm_worker: VlmWorker | None = None
    vlm_model_dir = Path(args.vlm_model_dir).resolve() if args.vlm_model_dir else (models_dir / VLM_DIR_NAME)
    if args.no_vlm:
        print("[FaceScan] VLM: disabled (--no-vlm)")
    else:
        try:
            vlm_worker = VlmWorker(
                vlm_model_dir,
                device=str(args.vlm_device),
                max_new_tokens_qa=int(args.vlm_max_tokens),
                max_new_tokens_summary=max(128, int(args.vlm_max_tokens)),
            )
            vlm_worker.start()
            if vlm_worker.model_available():
                print(
                    f"[FaceScan] VLM: Qwen3-VL-2B-Instruct INT4 on {args.vlm_device} via OpenVINO GenAI "
                    "(lazy-loaded; [V] ask, [Space] record clip)"
                )
            else:
                print(
                    f"[FaceScan] VLM: weights not present at {vlm_model_dir}; they will be downloaded automatically "
                    "(~1.8 GB, resumable, with progress in the VLM card) on the first [V] question or clip summary. "
                    "Use --no-vlm to disable VLM entirely."
                )
        except Exception as exc:
            print(f"[FaceScan] VLM unavailable: {exc}; continuing without it.")
            vlm_worker = None

    smoother = MeasurementSmoother(maxlen=25, window_s=3.0, stable_min_frames=12, stable_std_cm=0.45)
    mirror = bool(cfg.mirror)
    ring_offset = 0.0
    manual_orbit_offset = 0.0
    toast = ""
    toast_until = 0.0
    last_png: Path | None = None
    last_dashboard: np.ndarray | None = None
    last_ctx: DashboardContext | None = None
    seq = 0
    frames_done = 0
    fps_display: float | None = None
    t_orbit_start = time.perf_counter()
    t_report = time.perf_counter()
    t_last_loop = time.perf_counter()
    frames_since_report = 0
    error_streak = 0

    # clip / VLM job tracking
    clip_recorder: ClipRecorder | None = None
    recording = False
    pending_summary: tuple[int, ClipResult] | None = None
    pending_qa: dict | None = None
    ask_sent = False
    ask_job_id: int | None = None
    ask_done = False
    auto_record_started = False
    auto_record_target = 0.0
    auto_clip_done = False
    if args.ask and vlm_worker is None:
        ask_sent = True
        ask_done = True
    vlm_saved_jobs: set[int] = set()
    frozen_measurement: Measurement | None = None
    frozen_primary: FaceDetection | None = None

    def start_clip(frame_ref: CameraFrame, m_ref: Measurement, sm_ref: dict) -> None:
        nonlocal clip_recorder, recording, toast, toast_until
        rec = ClipRecorder(captures_dir, fps=15.0, max_seconds=float(args.max_clip_seconds))
        rec.start(frame_ref.color, time.time())
        rec.add(frame_ref.color, frame_ref.depth_m, m_ref, sm_ref, time.time())
        clip_recorder = rec
        recording = True
        toast = "Recording RGB clip + depth keyframes - press Space to stop"
        toast_until = time.time() + 2.2
        print(f"[FaceScan] Recording {rec.clip_id} ...")

    def finalize_clip() -> ClipResult | None:
        nonlocal recording, pending_summary, toast, toast_until
        if not recording or clip_recorder is None:
            return None
        try:
            res = clip_recorder.stop()
        except Exception as exc:
            recording = False
            toast = f"Could not save clip: {exc}"
            toast_until = time.time() + 3.0
            print(f"[FaceScan] Clip save failed: {exc}", file=sys.stderr)
            return None
        recording = False
        print(
            f"[FaceScan] Clip saved: {res.video_path} ({res.duration_s:.1f}s, {res.frames_written} frames) | "
            f"metrics: {res.metrics_path} | depth: {res.depth_path}"
        )
        if vlm_worker is not None and res.keyframes_bgr:
            job = vlm_worker.summarize_frames(res.keyframes_bgr, clip_id=res.clip_id)
            pending_summary = (job, res)
            toast = f"Clip saved ({res.duration_s:.1f}s) - VLM is summarizing {len(res.keyframes_bgr)} frames..."
        else:
            pending_summary = None
            toast = f"Clip saved: {res.video_path.name} ({res.duration_s:.1f}s) + metrics + depth"
        toast_until = time.time() + 3.2
        return res

    window_created = False
    click_queue: queue.SimpleQueue = queue.SimpleQueue()

    def _on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_queue.put((int(x), int(y)))

    if not args.no_window:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        ww, wh = _fit_window()
        cv2.resizeWindow(WINDOW_TITLE, ww, wh)
        cv2.setMouseCallback(WINDOW_TITLE, _on_mouse)
        window_created = True

    try:
        while True:
            if args.frames and frames_done >= args.frames:
                break
            try:
                frame: CameraFrame = camera.grab(rotation)
                error_streak = 0
            except CameraError as exc:
                error_streak += 1
                if error_streak >= 5:
                    print(f"[FaceScan] Camera stopped delivering frames: {exc}", file=sys.stderr)
                    break
                time.sleep(0.02)
                continue

            seq += 1
            frames_done += 1
            now = time.time()

            # While the VLM is loading/warming up/generating, skip RF-DETR submissions and MediaPipe
            # calls so this 4-core laptop gives the CPU to the VLM; the preview and frozen overlays
            # stay on screen and computer vision resumes automatically the moment the VLM finishes.
            vlm_busy = bool(
                vlm_worker is not None
                and (vlm_worker.snapshot().get("status") in ("queued", "loading", "thinking"))
            )
            snap: DetectionSnapshot | None = None
            primary: FaceDetection | None = None
            fresh = False
            if vlm_busy:
                # VLM active: freeze CV overlays and skip new RF-DETR/MediaPipe work so the CPU goes to the VLM.
                snap = worker.latest()
                if snap is not None and snap.rotation != rotation:
                    snap = None
                if frozen_measurement is not None:
                    primary = frozen_primary
                    m = frozen_measurement
                else:
                    m = invalid_measurement(
                        "Local VLM is working",
                        "VLM is analyzing the scene — scan overlays resume automatically when it finishes",
                    )
            else:
                # 1) RF-DETR result from the background worker, then landmarks only when a face is present.
                snap = worker.latest()
                if snap is not None and snap.rotation != rotation:
                    snap = None
                fresh = bool(
                    snap is not None
                    and snap.error is None
                    and snap.primary is not None
                    and (now - snap.completed_timestamp) <= cfg.max_detection_age_s
                )
                primary = snap.primary if fresh and snap is not None else None
                selected_lm: LandmarkResult | None = None
                lm_iou = 0.0
                if fresh and primary is not None and landmarker is not None:
                    # ROI-first mesh: MediaPipe on an upscaled crop around the RF-DETR face box is much
                    # cheaper than a full 848x480 pass (~10-15 ms vs ~40 ms).  Fall back to the full
                    # frame, then every other frame to a brightened/CLAHE ROI when the mesh is weak.
                    try:
                        roi_lm = landmarker.detect_in_roi(
                            frame.color, primary.bbox, margin=0.45, target_short=320, enhance=False
                        )
                    except Exception as exc:
                        if frames_done == 1:
                            print(f"[FaceScan] Landmarker error (continuing without landmarks): {exc}")
                        roi_lm = []
                    if roi_lm:
                        selected_lm, lm_iou = select_landmarks(roi_lm, primary.bbox)
                    if selected_lm is None or lm_iou < 0.35:
                        try:
                            full_lm = landmarker.detect(frame.color)
                        except Exception:
                            full_lm = []
                        if full_lm:
                            cand_lm, cand_iou = select_landmarks(full_lm, primary.bbox)
                            if cand_lm is not None and cand_iou > lm_iou:
                                selected_lm, lm_iou = cand_lm, cand_iou
                    if (selected_lm is None or lm_iou < 0.35) and (frames_done % 2 == 0):
                        try:
                            enh_lm = landmarker.detect_in_roi(
                                frame.color, primary.bbox, margin=0.45, target_short=320, enhance=True
                            )
                        except Exception:
                            enh_lm = []
                        if enh_lm:
                            cand_lm, cand_iou = select_landmarks(enh_lm, primary.bbox)
                            if cand_lm is not None and cand_iou > lm_iou:
                                selected_lm, lm_iou = cand_lm, cand_iou

                # feed the newest frame to RF-DETR for the next cycle
                worker.submit(frame.color, seq, frame.timestamp)

                # 2) measurement
                if fresh and primary is not None:
                    m = measure_frame(
                        frame,
                        primary,
                        selected_lm,
                        lm_iou,
                        cfg.measurement,
                        ring_fraction=cfg.measurement.ring_fraction,
                        scan_offset=ring_offset,
                    )
                elif snap is not None and snap.error:
                    m = invalid_measurement(
                        "RF-DETR inference error",
                        "RF-DETR stopped responding — check the console for details",
                    )
                elif snap is not None and snap.primary is not None and not fresh:
                    m = invalid_measurement(
                        "Refreshing RF-DETR detection",
                        "Hold still — re-running RF-DETR on the latest frame",
                    )
                else:
                    m = invalid_measurement(
                        "Waiting for RF-DETR to detect a face",
                        "Sit 15–50 cm in front of the D405 and look toward the lens",
                    )
                frozen_measurement = m
                frozen_primary = primary

            smoother.update(m, frame.timestamp)
            smoothed = smoother.values()

            # 2b) resolve a pending orientation probe (if any)
            if pending_probe_token is not None and pending_probe_raw is not None:
                pr = worker.probe_result(pending_probe_token)
                if pr is not None:
                    try:
                        lms_by_rot: dict[int, list[LandmarkResult]] = {}
                        if landmarker is not None:
                            probe_dets = pr.get("results", {})
                            for rot in (0, 90, 180, 270):
                                cand_img = rotate_image(pending_probe_raw, rot)
                                found = landmarker.detect(cand_img)
                                prim = pick_primary(probe_dets.get(rot, []))
                                if prim is not None:
                                    best_lm, best_iou = select_landmarks(found, prim.bbox)
                                    if best_lm is None or best_iou < 0.35:
                                        # same ROI upscale fallback used for live landmarks
                                        for enh in (False, True):
                                            roi = landmarker.detect_in_roi(
                                                cand_img, prim.bbox, margin=0.45, target_short=320, enhance=enh
                                            )
                                            if roi:
                                                found = list(found) + list(roi)
                                            c_lm, c_iou = select_landmarks(roi, prim.bbox) if roi else (None, 0.0)
                                            if c_lm is not None and c_iou >= 0.35:
                                                break
                                lms_by_rot[rot] = found
                        sug = choose_orientation_suggestion(pr.get("results", {}), lms_by_rot, rotation)
                    except Exception as exc:
                        print(f"[FaceScan] Orientation probe scoring failed: {exc}", file=sys.stderr)
                        sug = None
                    if sug is not None:
                        orientation_suggestion = int(sug.rotation)
                        scores_txt = ", ".join(f"{r}°={s:.2f}" for r, s in sorted(sug.scores.items()))
                        toast = f"Suggested view: {sug.rotation}° CCW — press O or click apply  ({scores_txt})"
                        toast_until = time.time() + 6.0
                        print(f"[FaceScan] Orientation suggestion: {sug.rotation} deg CCW ({scores_txt})")
                    else:
                        orientation_suggestion = None
                        if probe_user_initiated:
                            toast = "Orientation looks right, or is ambiguous — use Rotate +90° if needed"
                            toast_until = time.time() + 3.0
                        print("[FaceScan] Orientation probe: no change suggested")
                    pending_probe_token = None
                    pending_probe_raw = None
                    probe_user_initiated = False

            # 2c) clip recording, optional automation, and VLM job orchestration
            if args.record_seconds > 0 and not auto_record_started and not recording and frames_done >= 8:
                if pending_qa is None:
                    start_clip(frame, m, smoothed)
                    auto_record_started = True
                    auto_record_target = float(args.record_seconds)
            if recording and clip_recorder is not None:
                clip_recorder.add(frame.color, frame.depth_m, m, smoothed, time.time())
                limit = auto_record_target if (args.record_seconds > 0 and auto_record_started and auto_record_target > 0) else float(args.max_clip_seconds)
                if clip_recorder.duration_now() >= limit:
                    finalize_clip()
                    if args.record_seconds > 0 and pending_summary is None:
                        auto_clip_done = True
            if args.ask and vlm_worker is not None and not ask_sent and frames_done >= 6:
                q = str(args.ask).strip() or DEFAULT_QUESTION
                ask_job_id = vlm_worker.ask_image(frame.color, q)
                pending_qa = {"job_id": ask_job_id, "question": q, "asked_at": time.time()}
                ask_sent = True
                print(f"[FaceScan] Asking VLM: {q}")

            vlm_state = vlm_worker.snapshot() if vlm_worker is not None else None

            # save recorded-clip summary once the VLM finishes
            if pending_summary is not None and vlm_state is not None:
                s_job, s_res = pending_summary
                if vlm_state.get("job_id") == s_job and vlm_state.get("status") in ("answer", "error"):
                    if vlm_state.get("status") == "answer":
                        answer = str(vlm_state.get("answer") or "").strip()
                        txt_path = s_res.video_path.with_suffix(".summary.txt")
                        json_path = s_res.video_path.with_suffix(".summary.json")
                        try:
                            txt_path.write_text(answer + "\n", encoding="utf-8")
                            payload = {
                                "schema": "d405-facescan-clip-summary/v1",
                                "clip_id": s_res.clip_id,
                                "video_file": s_res.video_path.name,
                                "metrics_file": s_res.metrics_path.name,
                                "depth_file": s_res.depth_path.name if s_res.depth_path else None,
                                "duration_s": round(s_res.duration_s, 3),
                                "frames_sent_to_vlm": len(s_res.keyframes_bgr),
                                "summary": answer,
                                "model": vlm_state.get("model"),
                                "device": vlm_state.get("device"),
                                "elapsed_s": vlm_state.get("elapsed_s"),
                                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                "local_processing": True,
                            }
                            with open(json_path, "w", encoding="utf-8") as fh:
                                json.dump(_jsonable(payload), fh, indent=2)
                            toast = f"Clip summary saved: {txt_path.name} | VLM {float(vlm_state.get('elapsed_s') or 0):.1f}s"
                            print(
                                f"[FaceScan] Clip summary ({s_res.clip_id}, {len(s_res.keyframes_bgr)} frames, "
                                f"{float(vlm_state.get('elapsed_s') or 0):.1f}s):\n  {answer}"
                            )
                        except Exception as exc:
                            toast = f"Clip summary finished but could not be saved: {exc}"
                            print(f"[FaceScan] Could not save clip summary: {exc}", file=sys.stderr)
                    else:
                        err = str(vlm_state.get("error") or "unknown error")
                        toast = f"VLM clip summary failed: {err[:90]}"
                        print(f"[FaceScan] VLM clip summary failed: {err}", file=sys.stderr)
                    toast_until = time.time() + 4.0
                    pending_summary = None
                    if args.record_seconds > 0 and auto_record_started:
                        auto_clip_done = True

            # save frame Q&A once the VLM finishes
            if pending_qa is not None and vlm_state is not None:
                if vlm_state.get("job_id") == pending_qa["job_id"] and vlm_state.get("status") in ("answer", "error"):
                    extra = {
                        "rotation_ccw_deg": rotation,
                        "measurement": {"valid": m.valid, "circumference_cm": m.circumference_cm, "distance_cm": m.distance_cm},
                    }
                    try:
                        _txt_p, js_p = save_qa(captures_dir, pending_qa["question"], vlm_state, cam_info, extra)
                        toast = f"VLM answered in {float(vlm_state.get('elapsed_s') or 0):.1f}s - saved {js_p.name}"
                    except Exception as exc:
                        toast = "VLM answered (could not save QA file)"
                        print(f"[FaceScan] Could not save VLM QA: {exc}", file=sys.stderr)
                    toast_until = time.time() + 3.5
                    if vlm_state.get("status") == "answer":
                        print(f"[FaceScan] VLM answer ({float(vlm_state.get('elapsed_s') or 0):.1f}s): {vlm_state.get('answer')}")
                    else:
                        print(f"[FaceScan] VLM error: {vlm_state.get('error')}", file=sys.stderr)
                    if ask_job_id is not None and int(vlm_state.get("job_id", -1)) == int(ask_job_id):
                        ask_done = True
                    pending_qa = None

            # 3) gentle auto-orbit of the 3D point cloud, plus manual A/D offset
            orbit_deg = 18.0 * math.sin(2.0 * math.pi * (time.perf_counter() - t_orbit_start) / 13.0) + manual_orbit_offset
            orbit_deg = float(np.clip(orbit_deg, -72.0, 72.0))

            other_dets = [d for d in (snap.detections if fresh and snap is not None else []) if d is not primary]
            ctx = DashboardContext(
                frame=frame,
                detection_snapshot=snap,
                primary_detection=primary if primary is not None else (snap.primary if (snap is not None and snap.rotation == rotation and snap.primary is not None) else None),
                detection_fresh=bool(fresh),
                measurement=m,
                smoothed=smoothed,
                display_fps=float(fps_display or 0.0),
                model_name=spec.display_name,
                runtime_label=detector.label,
                mirror=mirror,
                rotation=rotation,
                ring_fraction=float(np.clip(cfg.measurement.ring_fraction + ring_offset, 0.20, 0.92)),
                orbit_deg=orbit_deg,
                toast=toast,
                toast_until=toast_until,
                now=now,
                device_info=cam_info,
                detections_other=other_dets,
                orientation_suggestion=orientation_suggestion,
                recording_s=(clip_recorder.duration_now() if (recording and clip_recorder is not None) else None),
                recording_frames=(clip_recorder.frame_count if (recording and clip_recorder is not None) else 0),
                vlm=vlm_state,
            )
            dashboard = render_dashboard(ctx)
            last_dashboard, last_ctx = dashboard, ctx

            t_before_show = time.perf_counter()
            if window_created:
                cv2.imshow(WINDOW_TITLE, dashboard)
                key = cv2.waitKeyEx(1)
            else:
                key = -1
            # Mouse clicks on the header controls map to the same actions as their key shortcuts.
            clicked_key = -1
            while True:
                try:
                    mx, my = click_queue.get_nowait()
                except queue.Empty:
                    break
                rects = header_control_rects(rotation, mirror, orientation_suggestion)
                if point_in_rect(mx, my, rects["rotate"]):
                    clicked_key = ord("r")
                elif point_in_rect(mx, my, rects["auto"]):
                    clicked_key = ord("o")
                elif point_in_rect(mx, my, rects["mirror"]):
                    clicked_key = ord("m")
            if key == -1 and clicked_key != -1:
                key = clicked_key
            now_perf = time.perf_counter()
            # actual loop fps using frame-to-frame interval
            frame_dt = max(1e-3, now_perf - t_last_loop)
            t_last_loop = now_perf
            inst_fps = 1.0 / frame_dt
            fps_display = inst_fps if fps_display is None else (0.88 * fps_display + 0.12 * inst_fps)

            # periodic diagnostics in headless mode / useful logs
            frames_since_report += 1
            if args.no_window and (now_perf - t_report) > 2.5:
                sm_txt = f"C={smoothed['circumference_cm']:.1f}cm" if smoothed.get("circumference_cm") is not None else "C=--"
                print(
                    f"[FaceScan] frame {frames_done}: view {fps_display:.1f} fps, "
                    f"det {snap.fps:.1f} fps ({snap.inference_ms:.0f} ms) | "
                    f"{'VALID ' + m.quality if m.valid else 'no-lock'} | {sm_txt} | {m.prompt}",
                    flush=True,
                )
                t_report = now_perf
                frames_since_report = 0

            # key handling
            if key != -1:
                low = key & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    if recording:
                        finalize_clip()
                    break
                elif key == 32 or low == 32:
                    if recording:
                        finalize_clip()
                    else:
                        try:
                            start_clip(frame, m, smoothed)
                        except Exception as exc:
                            toast = f"Could not start recording: {exc}"
                            toast_until = time.time() + 3.0
                            print(f"[FaceScan] Recording failed to start: {exc}", file=sys.stderr)
                elif low in (ord("v"), ord("V")):
                    if vlm_worker is None:
                        toast = "Local VLM disabled or model missing - run scripts/download_vlm.py"
                        toast_until = time.time() + 3.0
                    elif pending_summary is not None or (vlm_worker.snapshot().get("status") in ("queued", "downloading", "loading", "thinking")):
                        st = vlm_worker.snapshot().get("status")
                        if st == "downloading":
                            toast = "VLM weights are downloading (~1.8 GB) - the scanner stays live; ask again when it finishes"
                        else:
                            toast = "VLM is busy - wait for the current load/answer to finish, then press [V] again"
                        toast_until = time.time() + 3.0
                    else:
                        q = prompt_for_question()
                        if q and q.strip():
                            try:
                                job = vlm_worker.ask_image(frame.color, q.strip())
                                pending_qa = {"job_id": job, "question": q.strip(), "asked_at": time.time()}
                                toast = "VLM is thinking about this frame..."
                                toast_until = time.time() + 3.0
                            except Exception as exc:
                                toast = f"Could not ask VLM: {exc}"
                                toast_until = time.time() + 3.0
                elif low in (ord("s"), ord("S")):
                    try:
                        png, js = save_scan(dashboard, ctx, cfg, cam_info, captures_dir)
                        last_png = png
                        toast = f"Saved {png.name} + JSON to captures/"
                        toast_until = time.time() + 2.6
                        print(f"[FaceScan] Saved scan: {png}  and  {js}")
                    except Exception as exc:
                        toast = f"Save failed: {exc}"
                        toast_until = time.time() + 3.0
                        print(f"[FaceScan] Save failed: {exc}", file=sys.stderr)
                elif low in (ord("r"), ord("R")):
                    if recording:
                        finalize_clip()
                    rotation = next_orientation(rotation)
                    worker.rotation = rotation
                    worker.reset()
                    smoother.reset()
                    orientation_suggestion = None
                    ring_offset = 0.0
                    save_rotation_pref(models_dir, rotation)
                    toast = f"View rotated +90° CCW → now {rotation}° CCW — click again if still sideways (remembered)"
                    toast_until = time.time() + 2.2
                    print(f"[FaceScan] Rotation -> {rotation} deg CCW (saved)")
                elif low in (ord("o"), ord("O")):
                    if landmarker is None:
                        toast = "Auto-rotate needs MediaPipe landmarks (unavailable)"
                        toast_until = time.time() + 2.4
                    elif orientation_suggestion is not None and orientation_suggestion != rotation:
                        if recording:
                            finalize_clip()
                        rotation = int(orientation_suggestion)
                        worker.rotation = rotation
                        worker.reset()
                        smoother.reset()
                        ring_offset = 0.0
                        orientation_suggestion = None
                        save_rotation_pref(models_dir, rotation)
                        toast = f"Applied auto-rotate suggestion: view is now {rotation}° CCW (remembered)"
                        toast_until = time.time() + 2.4
                        print(f"[FaceScan] Applied orientation suggestion -> {rotation} deg CCW (saved)")
                    else:
                        orientation_suggestion = None
                        pending_probe_raw = frame.raw_color.copy()
                        pending_probe_token = worker.request_orientation_probe(pending_probe_raw)
                        probe_user_initiated = True
                        toast = "Checking camera orientation on all four rotations…"
                        toast_until = time.time() + 3.5
                elif low in (ord("m"), ord("M")):
                    mirror = not mirror
                    toast = f"Mirror preview {'on' if mirror else 'off'}"
                    toast_until = time.time() + 1.6
                elif low in (ord("a"), ord("A")):
                    manual_orbit_offset = float(np.clip(manual_orbit_offset - 8.0, -50.0, 50.0))
                elif low in (ord("d"), ord("D")):
                    manual_orbit_offset = float(np.clip(manual_orbit_offset + 8.0, -50.0, 50.0))
                elif key in (2490368, 65362) or low in (82, ord("w"), ord("W")):
                    ring_offset = float(np.clip(ring_offset - 0.05, -0.28, 0.40))
                    smoother.reset()
                    toast = "Scan ring moved toward the hairline"
                    toast_until = time.time() + 1.2
                elif key in (2621440, 65364) or low in (80, ord("x"), ord("X")):
                    ring_offset = float(np.clip(ring_offset + 0.05, -0.28, 0.40))
                    smoother.reset()
                    toast = "Scan ring moved toward the brows"
                    toast_until = time.time() + 1.2
                elif low in (ord("c"), ord("C")):
                    smoother.reset()
                    toast = "Stability buffer cleared"
                    toast_until = time.time() + 1.2

            # Headless automation exits once requested VLM/recording jobs have completed.
            if args.no_window and (args.ask or args.record_seconds > 0):
                ask_ok = (not args.ask) or ask_done
                clip_ok = (args.record_seconds <= 0) or auto_clip_done
                if ask_ok and clip_ok:
                    break

        if args.no_window and args.save_last and last_dashboard is not None and last_ctx is not None:
            try:
                png, js = save_scan(last_dashboard, last_ctx, cfg, cam_info, captures_dir)
                last_png = png
                print(f"[FaceScan] Saved final scan: {png} and {js}")
            except Exception as exc:
                print(f"[FaceScan] Could not save final scan: {exc}", file=sys.stderr)

        print(
            f"[FaceScan] Done. frames={frames_done}, view ~{(fps_display or 0.0):.1f} fps"
            + (f", last detection {snap.inference_ms:.0f} ms" if snap is not None and snap.error is None else "")
        )
        return 0
    except KeyboardInterrupt:
        print("\n[FaceScan] Interrupted.")
        return 0
    finally:
        try:
            worker.stop()
        except Exception:
            pass
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass
        if vlm_worker is not None:
            try:
                vlm_worker.stop()
            except Exception:
                pass
        camera.close()
        if window_created:
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
