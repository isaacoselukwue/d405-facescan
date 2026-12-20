"""RF-DETR face detection backends (OpenVINO iGPU, ONNX Runtime, native PyTorch) and async worker."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .camera import rotate_image


@dataclass
class FaceDetection:
    """One RF-DETR face detection in upright image pixels."""

    bbox: np.ndarray  # [x1, y1, x2, y2] float32
    score: float

    @property
    def x1(self) -> float:
        return float(self.bbox[0])

    @property
    def y1(self) -> float:
        return float(self.bbox[1])

    @property
    def x2(self) -> float:
        return float(self.bbox[2])

    @property
    def y2(self) -> float:
        return float(self.bbox[3])

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


def bbox_area(b) -> float:
    return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = map(float, a[:4])
    bx1, by1, bx2, by2 = map(float, b[:4])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = bbox_area(a) + bbox_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _nms(detections: list[FaceDetection], iou_threshold: float = 0.65) -> list[FaceDetection]:
    dets = sorted(detections, key=lambda d: d.score * max(d.area, 1.0), reverse=True)
    kept: list[FaceDetection] = []
    for d in dets:
        if all(bbox_iou(d.bbox, k.bbox) < iou_threshold for k in kept):
            kept.append(d)
    return kept


def decode_rfdetr_outputs(
    boxes_cxcywh: np.ndarray,
    logits: np.ndarray,
    image_w: int,
    image_h: int,
    threshold: float = 0.5,
    max_detections: int = 8,
) -> list[FaceDetection]:
    """Decode raw RF-DETR face outputs.

    Handles both the single-logit Medium face head (``[Q, 1]``), and the
    active-first two-slot single-class head used by the LibreYOLO Nano export
    (``[Q, 2]``, face logit in slot 0, background slot quiet).  Scores are
    sigmoid because RF-DETR is multi-label, not softmax.
    """
    boxes = np.asarray(boxes_cxcywh, dtype=np.float32).reshape(-1, 4)
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim == 3:
        logits = logits[0]
    if logits.ndim == 2:
        if logits.shape[1] == 1:
            scores = _sigmoid(logits[:, 0])
        else:
            # Single-class face heads keep background quiet; max over slots is robust to slot order.
            scores = _sigmoid(logits).max(axis=1)
    elif logits.ndim == 1:
        scores = _sigmoid(logits)
    else:
        raise ValueError(f"Unsupported logits shape: {logits.shape}")

    dets: list[FaceDetection] = []
    for i in range(min(boxes.shape[0], scores.shape[0])):
        score = float(scores[i])
        if score < threshold:
            continue
        cx, cy, bw, bh = map(float, boxes[i])
        x1 = (cx - bw * 0.5) * image_w
        y1 = (cy - bh * 0.5) * image_h
        x2 = (cx + bw * 0.5) * image_w
        y2 = (cy + bh * 0.5) * image_h
        x1, x2 = max(0.0, min(float(image_w), x1)), max(0.0, min(float(image_w), x2))
        y1, y2 = max(0.0, min(float(image_h), y1)), max(0.0, min(float(image_h), y2))
        if x2 - x1 < 2.0 or y2 - y1 < 2.0:
            continue
        dets.append(FaceDetection(np.array([x1, y1, x2, y2], dtype=np.float32), score))
    dets = _nms(dets)
    dets = dets[:max_detections]
    return dets


def pick_primary(detections: Iterable[FaceDetection] | None) -> FaceDetection | None:
    """Pick the main subject: largest face weighted by detector confidence."""
    dets = list(detections or [])
    if not dets:
        return None
    return max(dets, key=lambda d: d.score * max(d.area, 1.0))


class BaseFaceDetector:
    label: str = "RF-DETR"
    runtime: str = ""
    device: str = ""
    precision: str = ""

    def detect(self, image_bgr: np.ndarray, threshold: float | None = None) -> list[FaceDetection]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def describe(self) -> dict:
        return {"label": self.label, "runtime": self.runtime, "device": self.device, "precision": self.precision}


class OpenVINOFaceDetector(BaseFaceDetector):
    """RF-DETR via OpenVINO (Intel Iris Xe iGPU by default, CPU fallback)."""

    def __init__(
        self,
        ir_xml: str | Path,
        device: str = "GPU",
        precision: str = "f16",
        threshold: float = 0.5,
        cache_dir: str | Path | None = None,
        default_input_size: int = 576,
    ):
        import openvino as ov

        self.threshold = float(threshold)
        self._core = ov.Core()
        if cache_dir is not None:
            try:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                self._core.set_property({"CACHE_DIR": str(cache_dir)})
            except Exception:
                pass
        self._model = self._core.read_model(str(ir_xml))

        in_shape = self._model.inputs[0].get_partial_shape()
        try:
            h = in_shape[2].get_length()
            w = in_shape[3].get_length()
            if not (h > 0 and w > 0):
                raise ValueError
        except Exception:
            h = w = int(default_input_size)
            self._model.reshape({self._model.inputs[0]: [1, 3, h, w]})
        self._input_hw = (int(h), int(w))

        self.runtime = "openvino"
        self._compiled = None
        errors: list[str] = []
        wanted_device = (device or "GPU").upper()
        wanted_prec = "f32" if wanted_device == "CPU" else (precision or "f16")
        candidates = [(wanted_device, wanted_prec)]
        if wanted_device != "CPU":
            candidates.append(("CPU", "f32"))
        elif wanted_prec != "f32":
            candidates.append(("CPU", "f32"))
        for dev, prec in candidates:
            try:
                cfg = {"INFERENCE_PRECISION_HINT": prec, "PERFORMANCE_HINT": "LATENCY"}
                self._compiled = self._core.compile_model(self._model, dev, cfg)
                self.device = dev
                self.precision = prec
                break
            except Exception as exc:
                errors.append(f"{dev}/{prec}: {type(exc).__name__}: {exc}")
        if self._compiled is None:
            raise RuntimeError("OpenVINO could not compile the RF-DETR model:\n" + "\n".join(errors))
        self._request = self._compiled.create_infer_request()
        self.label = f"OpenVINO {self.device} {self.precision}"
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self._inv_std = (1.0 / np.array([0.229, 0.224, 0.225], dtype=np.float32)).reshape(1, 1, 3)
        self._lock = threading.Lock()
        # Warm up the compiled graph once so the first live frame is not an outlier.
        try:
            self._request.infer([np.zeros((1, 3, *self._input_hw), dtype=np.float32)])
        except Exception:
            pass

    def _preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w = self._input_hw
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        x = small.astype(np.float32) * np.float32(1.0 / 255.0)
        x = (x - self._mean) * self._inv_std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def detect(self, image_bgr: np.ndarray, threshold: float | None = None) -> list[FaceDetection]:
        thr = self.threshold if threshold is None else float(threshold)
        img_h, img_w = image_bgr.shape[:2]
        x = self._preprocess(image_bgr)
        with self._lock:
            result = self._request.infer([x])
        outputs = [np.asarray(v) for v in result.values()]
        boxes = None
        logits = None
        for arr in outputs:
            if arr.ndim == 3 and arr.shape[-1] == 4 and boxes is None:
                boxes = arr[0]
            elif logits is None:
                logits = arr[0]
        if boxes is None or logits is None:
            raise RuntimeError(f"Unexpected OpenVINO output shapes: {[a.shape for a in outputs]}")
        return decode_rfdetr_outputs(boxes, logits, img_w, img_h, threshold=thr)

    def close(self) -> None:
        self._request = None
        self._compiled = None


class OnnxFaceDetector(BaseFaceDetector):
    """RF-DETR via ONNX Runtime on CPU (portable fallback)."""

    def __init__(self, onnx_path: str | Path, threshold: float = 0.5, default_input_size: int = 576):
        import onnxruntime as ort

        self.threshold = float(threshold)
        self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0]
        shape = self._input.shape
        try:
            self._input_hw = (int(shape[2]), int(shape[3]))
        except Exception:
            self._input_hw = (int(default_input_size), int(default_input_size))
        self.runtime = "onnx"
        self.device = "CPU"
        self.precision = "f32"
        self.label = "ONNX Runtime CPU f32"
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self._inv_std = (1.0 / np.array([0.229, 0.224, 0.225], dtype=np.float32)).reshape(1, 1, 3)

    def _preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w = self._input_hw
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        x = small.astype(np.float32) * np.float32(1.0 / 255.0)
        x = (x - self._mean) * self._inv_std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def detect(self, image_bgr: np.ndarray, threshold: float | None = None) -> list[FaceDetection]:
        thr = self.threshold if threshold is None else float(threshold)
        img_h, img_w = image_bgr.shape[:2]
        x = self._preprocess(image_bgr)
        outputs = self._session.run(None, {self._input.name: x})
        boxes = None
        logits = None
        for arr in outputs:
            a = np.asarray(arr)
            if a.ndim == 3 and a.shape[-1] == 4 and boxes is None:
                boxes = a[0]
            elif logits is None:
                logits = a[0] if a.ndim == 3 else a
        if boxes is None or logits is None:
            raise RuntimeError(f"Unexpected ONNX output shapes: {[np.asarray(a).shape for a in outputs]}")
        return decode_rfdetr_outputs(boxes, logits, img_w, img_h, threshold=thr)


class PyTorchFaceDetector(BaseFaceDetector):
    """Native RF-DETR using the installed ``rfdetr`` package (CPU; slow, accurate fallback)."""

    def __init__(self, checkpoint: str | Path, threshold: float = 0.5):
        from rfdetr import RFDETRMedium

        self.threshold = float(threshold)
        self._model = RFDETRMedium(pretrain_weights=str(checkpoint), device="cpu")
        self.runtime = "pytorch"
        self.device = "CPU"
        self.precision = "f32"
        self.label = "PyTorch CPU f32"

    def detect(self, image_bgr: np.ndarray, threshold: float | None = None) -> list[FaceDetection]:
        from PIL import Image

        thr = self.threshold if threshold is None else float(threshold)
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        det = self._model.predict(Image.fromarray(rgb), threshold=thr, include_source_image=False)
        out: list[FaceDetection] = []
        try:
            boxes = np.asarray(det.xyxy, dtype=np.float32).reshape(-1, 4)
            confs = np.asarray(det.confidence, dtype=np.float32).reshape(-1)
        except Exception:
            return []
        for box, conf in zip(boxes, confs):
            if float(conf) < thr:
                continue
            x1 = max(0.0, min(float(w), float(box[0])))
            y1 = max(0.0, min(float(h), float(box[1])))
            x2 = max(0.0, min(float(w), float(box[2])))
            y2 = max(0.0, min(float(h), float(box[3])))
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                out.append(FaceDetection(np.array([x1, y1, x2, y2], np.float32), float(conf)))
        return _nms(out)


@dataclass
class DetectionSnapshot:
    detections: list[FaceDetection] = field(default_factory=list)
    primary: FaceDetection | None = None
    seq: int = 0
    frame_timestamp: float = 0.0
    completed_timestamp: float = 0.0
    inference_ms: float = 0.0
    fps: float = 0.0
    rotation: int = 0
    error: str | None = None

    def age_s(self) -> float:
        return max(0.0, time.time() - self.completed_timestamp)


class DetectionWorker(threading.Thread):
    """Runs RF-DETR on the newest submitted frame in a background thread."""

    def __init__(self, detector: BaseFaceDetector, threshold: float, rotation: int = 0):
        super().__init__(name="rfdetr-worker", daemon=True)
        self.detector = detector
        self.threshold = float(threshold)
        self.rotation = int(rotation)
        self._cond = threading.Condition()
        self._pending: tuple[int, np.ndarray, float] | None = None
        self._latest: DetectionSnapshot | None = None
        self._stop_requested = False
        self._fps_ema: float | None = None
        self._probe_seq = 0
        self._pending_probe: tuple[int, np.ndarray] | None = None
        self._probe_result: dict | None = None

    def submit(self, color_bgr: np.ndarray, seq: int, frame_timestamp: float) -> None:
        with self._cond:
            self._pending = (int(seq), color_bgr.copy(), float(frame_timestamp))
            self._cond.notify()

    def latest(self) -> DetectionSnapshot | None:
        with self._cond:
            return self._latest

    def reset(self) -> None:
        with self._cond:
            self._latest = None
            self._pending = None

    def request_orientation_probe(self, raw_color_bgr: np.ndarray) -> int:
        """Queue a four-rotation face-detection probe without blocking the UI."""
        with self._cond:
            self._probe_seq += 1
            token = self._probe_seq
            self._pending_probe = (token, raw_color_bgr.copy())
            self._probe_result = None
            self._cond.notify()
            return token

    def probe_result(self, token: int) -> dict | None:
        with self._cond:
            res = self._probe_result
            if res is not None and res.get("token") == token:
                return res
            return None

    def stop(self) -> None:
        with self._cond:
            self._stop_requested = True
            self._cond.notify_all()
        self.join(timeout=3.0)
        try:
            self.detector.close()
        except Exception:
            pass

    def run(self) -> None:
        while True:
            probe = None
            with self._cond:
                while not self._stop_requested and self._pending is None and self._pending_probe is None:
                    self._cond.wait(timeout=0.2)
                if self._stop_requested:
                    return
                if self._pending_probe is not None:
                    probe = self._pending_probe
                    self._pending_probe = None
                else:
                    seq, img, frame_ts = self._pending
                    self._pending = None
            if probe is not None:
                token, raw = probe
                results: dict[int, list[FaceDetection]] = {}
                errors: dict[int, str] = {}
                for rot in (0, 90, 180, 270):
                    try:
                        results[rot] = self.detector.detect(rotate_image(raw, rot), self.threshold)
                    except Exception as exc:
                        results[rot] = []
                        errors[rot] = f"{type(exc).__name__}: {exc}"
                with self._cond:
                    self._probe_result = {
                        "token": token,
                        "results": results,
                        "errors": errors,
                        "completed_timestamp": time.time(),
                    }
                continue
            t0 = time.perf_counter()
            error = None
            dets: list[FaceDetection] = []
            try:
                dets = self.detector.detect(img, self.threshold)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            dt_ms = (time.perf_counter() - t0) * 1000.0
            now = time.time()
            fps_now = 1000.0 / dt_ms if dt_ms > 0 else 0.0
            self._fps_ema = fps_now if self._fps_ema is None else (0.82 * self._fps_ema + 0.18 * fps_now)
            snap = DetectionSnapshot(
                detections=dets,
                primary=pick_primary(dets),
                seq=seq,
                frame_timestamp=frame_ts,
                completed_timestamp=now,
                inference_ms=dt_ms,
                fps=float(self._fps_ema or 0.0),
                rotation=self.rotation,
                error=error,
            )
            with self._cond:
                self._latest = snap


def next_orientation(current: int) -> int:
    """Rotate the preview +90 degrees counter-clockwise, cycling 0 -> 90 -> 180 -> 270."""
    return (int(round(float(current) / 90.0)) * 90 + 90) % 360
