# Privacy Notice

**D405 FaceScan** processes camera images, depth data, and face-related information. This notice explains what happens to that data. See `LEGAL.md` for the full disclaimers and acceptable-use terms. This is not legal advice.

## Short version

- **The Author does not receive your camera frames, depth maps, recordings, face measurements, questions, or VLM answers.**
- Everything — face detection, landmarks, circumference estimation, the local VLM, recordings, and summaries — runs **on your own computer**.
- The app has **no user accounts, analytics, advertising, or telemetry of its own**.
- The app makes **network connections only to download missing model files/code** (Hugging Face and, for the landmark bundle, Google Cloud Storage) and to install dependencies via pip if you choose to do so.
- Files you save with **S** and clips you record with **Space** are written **in plain form** to the local `captures/` folder. You control them.

## What the app processes locally

| Data | Purpose | Where it lives |
| --- | --- | --- |
| RGB camera frames from the D405 | Face detection (RF-DETR), landmarks (MediaPipe), VLM questions/clip summaries | Memory only; written to disk only if you save/record |
| Depth frames | Distance and 3D circumference estimate; point cloud; depth keyframes in clips | Memory only, except clip depth keyframes (`*.depth.npz`) if you record |
| Face landmarks and pose | Forehead ring, 3D face outline, pose-quality checks, orientation suggestion | Memory only; summary values may be saved in `facescan_*.json` |
| Measurements (circumference, width, depth, distance, quality) | Live dashboard, stability buffer, saved JSON, clip metrics | Memory; saved JSON / clip JSON only on request |
| VLM questions and answers | Local Q&A about a current frame | Memory; saved as `captures/vlm_qa_*.json/.txt` when an answer completes |
| VLM input frames | Frame Q&A (one downscaled frame) or clip summary (up to 12 downscaled keyframes) | Memory only; keyframes are not separately saved for the VLM |
| Orientation preference | Remember your chosen preview rotation | `models/.facescan_prefs.json` (ignored by git) |

**No audio is captured or recorded.** The app does not request microphone access.

## Network connections

The app downloads missing assets on demand:

| When | Destination | What is sent |
| --- | --- | --- |
| First run / missing face models or landmark bundle | `huggingface.co` (face ONNX, optional native checkpoint, optional VLM weights) and `storage.googleapis.com` (MediaPipe `face_landmarker.task`) | Ordinary HTTPS download requests (IP address, user-agent, requested file); no camera frames or prompts |
| First VLM use if VLM weights are missing (~1.8 GB) | `huggingface.co` / its CDN | Ordinary HTTPS download requests; resumable range requests |
| `pip install -r requirements.txt` (optional, user-run) | Your Python package index (usually PyPI) | Standard pip metadata request |

Downloaded model files are cached under `models/` for reuse. The Author does not operate these servers and does not receive download data. The privacy practices of Hugging Face, Google Cloud Storage, and PyPI are governed by their own policies.

### Telemetry and tracking

- The app itself has **no analytics, crash reporting, or telemetry**.
- `face_scan/__init__.py` sets `OPENVINO_TELEMETRY_OPTOUT=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and `DO_NOT_TRACK=1` by default before OpenVINO/Hugging Face code loads. OpenVINO telemetry (anonymous usage data via Google Analytics in `openvino-telemetry >= 2026.5`) is thereby disabled for this process; you can also uninstall `openvino-telemetry` or run `opt_in_out --opt_out`.
- Third-party components (e.g., MediaPipe/LiteRT, OpenCV, drivers) have their own behavior; review their documentation if you need a fully air-gapped environment. You can pre-download models with `scripts/download_models.py --with-vlm` and run offline.

## Local files and retention

- `captures/` can contain **sensitive personal data**: face images, videos, depth maps, estimated body/face measurements, and VLM descriptions/Q&A logs.
- These files are stored **unencrypted** and are **not uploaded by the app**.
- Delete them at any time by removing files in `captures/` (and `models/.facescan_prefs.json` if you want to reset rotation). Uninstalling the app does not automatically delete them.
- `models/` contains downloaded model weights and compiled-kernel caches; it does not contain camera images.

## Your responsibilities

If you record, scan, or analyze another person — or a workplace, school, public space, or customer — you may be subject to privacy, biometric, recording-consent, employment, consumer, and AI laws. You must:

- obtain any required consent and provide any required notices;
- avoid covert recording and avoid capturing bystanders or sensitive locations where not permitted;
- secure access to your `captures/` folder and delete data when no longer needed;
- honor data-subject rights (access, deletion, correction, objection) that apply to you;
- avoid using the app for identification, surveillance, profiling, medical assessment, or other prohibited uses in `LEGAL.md`; and
- comply with the terms of any third-party model or service you use.

## Children

Do not use the app to capture or analyze children without verifiable authorisation from a parent or legal guardian and compliance with applicable child-privacy laws (e.g., COPPA, GDPR Article 8, and local equivalents).

## Changes and contact

This notice may be updated in the repository; the version present when you use the app applies. For privacy questions about this project, open a GitHub issue that contains **no personal data or recordings**. For security issues, use the private reporting channel in `SECURITY.md`.

*Last updated: 2026-12-19.*
