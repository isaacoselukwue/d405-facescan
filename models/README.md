# `models/` — local model cache (not tracked by git)

This folder is intentionally empty in the public repository. **No model weights, compiled caches, or datasets are committed.**

D405 FaceScan resolves missing assets automatically at runtime:

| Asset | Source | Verification | Trigger |
| --- | --- | --- | --- |
| `face_landmarker.task` | Google MediaPipe model storage | Hard-coded SHA-256 in `face_scan/config.py` | App startup |
| `rf-detr-medium-face.onnx` + OpenVINO IR (`rfdetr_medium_face.xml/.bin`) | Hugging Face `imbcmdth/rfdetr-onnx` | Hard-coded SHA-256 | App startup (or `--model nano` for Nano) |
| `rfdetr_nano_face.xml/.bin` (+ `face.onnx`) | Hugging Face `LibreYOLO/face-rfdetr-nano` | Hard-coded SHA-256 | Only with `--model nano` |
| `rfdetr_medium_face.pth` | Hugging Face `Herojayjay/RFDETR-Face-Detection` | Hard-coded SHA-256 | Only with `--runtime pytorch` |
| `Qwen3-VL-2B-Instruct-int4-ov/` (~1.8 GB) | Hugging Face `OpenVINO/Qwen3-VL-2B-Instruct-int4-ov` | Expected file sizes from the Hugging Face API + required-file checks | First VLM question (**V**) or clip summary (unless `--no-vlm`) |
| `ov_cache/`, `Qwen.../.cache/`, `*.incomplete` | Generated locally | — | Created during compilation/download; safe to delete |
| `.facescan_prefs.json` | Remembered preview rotation | — | Written when you rotate the view |

## Pre-downloading / offline use

```powershell
# Face models + landmarks + OpenVINO IR + the 1.8 GB VLM, before launching
python scripts/download_models.py --with-vlm

# Or just the VLM
python scripts/download_vlm.py
```

Downloads are resumable (`.incomplete` files) and are written only inside this `models/` directory. Delete any file here to force a fresh download.

## Licensing

Model weights are **not** distributed under this repository's MITNC-1.0 (MIT + No Claude) license, and that license does not override any publisher's terms. Each downloaded model remains subject to its own publisher's license (RF-DETR / face weights Apache-2.0, LibreYOLO Nano MIT with WIDER FACE dataset terms, MediaPipe Apache-2.0, Qwen3-VL-2B-Instruct Apache-2.0). See the repository `LICENSE`, `NOTICE`, `LEGAL.md`, and `SECURITY.md`.
