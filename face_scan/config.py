"""Configuration objects and model asset descriptions for D405 FaceScan."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_CAPTURES_DIR = PROJECT_ROOT / "captures"


@dataclass(frozen=True)
class FaceModelSpec:
    key: str
    display_name: str
    onnx_filename: str
    ir_stem: str
    hf_repo: str
    hf_filename: str
    sha256: str
    input_size: int
    native_ckpt_filename: str | None = None
    native_repo: str | None = None
    native_sha256: str | None = None
    license: str = "Apache-2.0"
    source_note: str = ""


FACE_MODELS: dict[str, FaceModelSpec] = {
    "medium": FaceModelSpec(
        key="medium",
        display_name="RF-DETR Medium",
        onnx_filename="rf-detr-medium-face.onnx",
        ir_stem="rfdetr_medium_face",
        hf_repo="imbcmdth/rfdetr-onnx",
        hf_filename="rf-detr-medium-face.onnx",
        sha256="b594500a99c3a4287805b7afa15eb74ee559be937eb00315768612846f93cc45",
        input_size=576,
        native_ckpt_filename="rfdetr_medium_face.pth",
        native_repo="Herojayjay/RFDETR-Face-Detection",
        native_sha256="7e2d5e5a4087ecf98a73685679ddb0d667dc6da512be29c0fba5469816ebfe06",
        source_note="RF-DETR Medium fine-tuned on ~16.7k face images by Herojayjay; ONNX export by imbcmdth.",
    ),
    "nano": FaceModelSpec(
        key="nano",
        display_name="RF-DETR Nano",
        onnx_filename="face.onnx",
        ir_stem="rfdetr_nano_face",
        hf_repo="LibreYOLO/face-rfdetr-nano",
        hf_filename="face.onnx",
        sha256="5612d284ddf3b3c918632a8196e29659e864696560f9503fb6642058feaf9cc5",
        input_size=384,
        source_note="RF-DETR Nano fine-tuned on a small WIDERFACE slice by LibreYOLO. Faster on iGPU, less data than Medium.",
    ),
}

LANDMARK_FILENAME = "face_landmarker.task"
LANDMARK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
LANDMARK_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


@dataclass
class MeasurementConfig:
    """Parameters for the RGB-D ring measurement and ellipse inference.

    The single frontal D405 view cannot see the sides/back of the head.  The
    full circumference is therefore an *estimate*: a regularised superellipse
    is fit to the measured 3D forehead arc, anchored by anatomical width and
    depth-ratio priors.  An exponent of 2 is an ellipse; ~2.7 models the flatter
    human forehead and fuller temples better.  ``shape_factor`` is an optional
    final calibration multiplier (tape-measure calibration).
    """

    depth_min: float = 0.10          # metres, valid depth window
    depth_max: float = 1.00
    good_distance_min: float = 0.15  # D405 sweet spot: 15-50 cm (ideal 7-50 cm)
    good_distance_max: float = 0.53
    head_depth_ratio: float = 1.20   # inferred head length / breadth prior
    width_prior_factor: float = 1.07 # full head breadth / visible forehead width prior
    superellipse_exponent: float = 2.7  # cross-section shape: 2 = ellipse, ~2.6-3 = fuller/flatter human head front
    shape_factor: float = 1.00       # optional final calibration multiplier (tune against a tape measure)
    ring_fraction: float = 0.50      # 0 = forehead top, 1 = eye line
    band_fraction: float = 0.030     # depth-averaging band as fraction of face height
    min_landmark_iou: float = 0.10
    max_rmse_mm: float = 9.0
    circumference_range_cm: tuple[float, float] = (40.0, 74.0)

    # quality gates
    good_yaw_deg: float = 10.0
    ok_yaw_deg: float = 18.0
    good_pitch_deg: float = 10.0
    ok_pitch_deg: float = 16.0
    good_roll_deg: float = 8.0
    ok_roll_deg: float = 14.0
    good_rmse_mm: float = 3.5
    ok_rmse_mm: float = 6.0
    good_depth_coverage: float = 0.80
    ok_depth_coverage: float = 0.60
    good_confidence: float = 0.60
    min_confidence: float = 0.40
    good_min_face_width_px: float = 80.0


@dataclass
class AppConfig:
    model_key: str = "medium"
    runtime: str = "openvino"         # openvino | onnx | pytorch
    device: str = "GPU"
    precision: str = "auto"           # auto -> f16 on GPU, f32 on CPU
    threshold: float = 0.50
    rotation: str = "auto"            # auto | 0 | 90 | 180 | 270 (CCW)
    default_rotation: int = 90
    mirror: bool = True
    width: int = 848
    height: int = 480
    fps: int = 30
    serial: str | None = None
    models_dir: Path = field(default_factory=lambda: DEFAULT_MODELS_DIR)
    captures_dir: Path = field(default_factory=lambda: DEFAULT_CAPTURES_DIR)
    measurement: MeasurementConfig = field(default_factory=MeasurementConfig)
    detection_interval_s: float = 0.0  # 0 = run RF-DETR on every latest frame
    max_detection_age_s: float = 0.75
    warmup_frames: int = 12

    def resolve_precision(self) -> str:
        if self.precision == "auto":
            return "f32" if self.device.upper() == "CPU" or self.runtime != "openvino" else "f16"
        return self.precision
