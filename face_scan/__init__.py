"""D405 FaceScan - RGB-D face circumference estimator powered by RF-DETR."""

import os as _os

# Privacy-by-default: disable third-party telemetry before OpenVINO / Hugging Face code loads.
# (OpenVINO telemetry is opt-out via OPENVINO_TELEMETRY_OPTOUT in openvino-telemetry >= 2026.5.)
_os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
_os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
_os.environ.setdefault("DO_NOT_TRACK", "1")

__version__ = "1.0.0"
