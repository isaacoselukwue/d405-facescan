# D405 FaceScan — RGB-D face circumference + local VLM assistant

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A Windows desktop app for the **Intel RealSense D405** that detects a face with **RF-DETR**, measures the visible 3D forehead arc from aligned depth, estimates full face circumference, shows a live **RGB + depth + 3D point-cloud** dashboard, and includes a small local **Qwen3-VL-2B INT4** assistant that can answer questions about the current frame and summarize short RGB-D recordings.

> **Estimate disclaimer:** a single frontal depth view cannot see the sides or back of the head. “Face circumference” is a model-based estimate of the ring around the forehead, calibrated with anatomical priors. Card 4 (“3D face outline”) is the directly measured perimeter along the face oval. Neither is a medical measurement. Calibrate against a tape measure and do not use it for medical, security, or identity decisions.

> ## ⚠️ License, safety & legal — read before use
>
> - **License:** [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) — SPDX `LicenseRef-MITNC-1.0`. This is an MIT-style, **source-available** license (not OSI open source) for everyone **except Anthropic, PBC and its affiliates, personnel, crawlers, training/evaluation pipelines, products and models** (“Excluded Parties”), with an express text-and-data-mining opt-out. No license or rights are granted to any Excluded Party. See [LICENSE](LICENSE) Section 2 for the exact definitions, flow-down and independent-user terms.
> - **Third-party code & model weights:** the MITNC-1.0 license applies only to this project's own code and documentation. Downloaded dependencies and model weights stay under their publishers' licenses (e.g., RF-DETR/MediaPipe/Qwen/OpenVINO are Apache-2.0, LibreYOLO Nano weights are MIT); their terms are **not** changed by ours. See [NOTICE](NOTICE) and [models/README.md](models/README.md).
> - **No warranty / limitation of liability / indemnity / acceptable use:** [LEGAL.md](LEGAL.md). By using this project you accept that it is **experimental software provided “AS IS” at your own risk**, that the Author is **not liable** for any use, misuse, error, loss, injury, privacy violation, or legal claim to the maximum extent permitted by law, and that you are responsible for compliance, consent, and your own use. **No notice can guarantee zero liability; consult a lawyer for commercial, medical, biometric, or high-risk use.** MITNC-1.0 is a new, custom, source-available license (not OSI-approved) and has not been tested in court; the Author is not a lawyer.
> - **Security:** [SECURITY.md](SECURITY.md) — report vulnerabilities privately via GitHub Security Advisories, never attach personal recordings.
> - **Privacy:** [PRIVACY.md](PRIVACY.md) — local processing, no telemetry of its own, network only for model downloads, plain files saved in `captures/`.
> - **Third-party components/models:** [NOTICE](NOTICE) and [models/README.md](models/README.md). Model weights are **not** committed to this repository.
> - **Not for:** medical/health assessment, identity verification or facial recognition, surveillance, law enforcement, employment/credit/housing decisions, safety-critical systems, or any non-consensual or unlawful recording. See [LEGAL.md](LEGAL.md) §6.

---

## What was built

| Feature | Implementation |
| --- | --- |
| Face detection | **RF-DETR Medium** fine-tuned for faces (Apache-2.0), 576×576, exported to ONNX and converted to **OpenVINO IR**; runs on Intel Iris Xe iGPU (`GPU f16`, automatic CPU fallback). RF-DETR Nano and native PyTorch backends are also supported. |
| Landmarks | **MediaPipe Face Landmarker** (478 landmarks, face oval + 4×4 pose matrix). Full-frame first, then an upscaled RF-DETR-confirmed ROI fallback (raw + CLAHE/brightened variants) for small/dim/angled faces. |
| RGB-D geometry | D405 aligned depth, rotation-aware projection, exact RealSense deprojection for measurement points, median depth, pose gating. |
| Circumference | Regularised **superellipse** fit to the measured 3D forehead arc; temporal median + stability buffer; depth-only box fallback is shown but never marked stable. |
| Live dashboard | 1480×900 dark HUD, automatic portrait (480×848) or landscape (848×480) layout: annotated RGB, depth map with colour legend, true-colour 3D RGB-D point cloud, top-down ring cross-section/fit plot, five metric cards. |
| Orientation correction | Clickable header **Rotate +90° [R]**, **Auto-rotate [O]**, **Mirror [M]**; keyboard shortcuts too. Applied rotation is remembered in `models/.facescan_prefs.json`. |
| Suggestive auto-rotation | Background four-rotation RF-DETR probe + MediaPipe mesh/pose scoring. It only *suggests* a view (`apply 180° [O]` chip + toast); it never forcibly rotates. |
| Local VLM Q&A | **[V]** asks a question about the current frame (dialog, default “What is the person doing right now?”); answer streams into the VLM card and is saved to `captures/vlm_qa_*.json/.txt`. |
| Clip recording | **[Space]** starts/stops a clip (default max 30 s): upright RGB MP4 (AVI/MJPG fallback), 1 fps depth keyframes, 2 Hz measurement metrics, 12 evenly sampled keyframes for the VLM. |
| Clip summary | On stop, the VLM summarizes up to 12 sampled frames using its video input; saved as `clip_*.summary.txt/.json`. |
| Automatic asset resolution | Every missing asset is fetched automatically: landmark bundle, face ONNX, OpenVINO IR (converted locally), optional native/Nano checkpoints on demand, and — on first VLM use — the 1.8 GB Qwen3-VL model with a resumable download progress bar. `--no-vlm` opts out of the VLM. |
| Legal/privacy defaults | MITNC-1.0 (MIT + No Claude) `LICENSE`, `NOTICE`, `LEGAL.md`, `SECURITY.md`, `PRIVACY.md`; OpenVINO/HF telemetry opt-out set before imports; model weights, captures, logs and local prefs are git-ignored. GitHub secret scanning, push protection, Dependabot alerts/security updates and private vulnerability reporting are enabled on the public repo. |

---

## 2026 research summary: why this stack

| Decision | 2026 finding and choice |
| --- | --- |
| Detector | RF-DETR is Roboflow’s real-time DETR family (Apache-2.0 for Nano–Large). Stock COCO checkpoints have **no face class**, so a face fine-tune is required. We use **RF-DETR Medium fine-tuned on ~16.7k face images** (`Herojayjay/RFDETR-Face-Detection`, Apache-2.0), exported to ONNX by `imbcmdth/rfdetr-onnx` (576×576, single face logit). It is stronger on medium/large faces than the fast Nano option, and still manages ~7–8 detection passes/s on this laptop’s Iris Xe iGPU. |
| RF-DETR Nano option | `LibreYOLO/face-rfdetr-nano` (MIT weights, 384×384, 300 queries, 2 logits with the face slot active-first) runs ~3× faster on the iGPU; useful for higher frame rate, but trained on a tiny 80-image WIDERFACE slice. Supported with `--model nano`. |
| Runtime on Intel | No NVIDIA GPU here (Intel Iris Xe). ONNX Runtime CPU takes ~0.8 s for RF-DETR Medium; OpenVINO on the iGPU cuts that to ~0.12–0.19 s (f16) in testing. The app auto-converts the verified ONNX to OpenVINO IR and keeps a compiled-kernel cache (`models/ov_cache`). |
| On-device iGPU benchmark note | OpenVINO FP32 was ~189–300 ms/frame for Medium on this iGPU; FP16 gave ~114–150 ms/frame with essentially identical face scores on test portraits (Lena, Obama ×2, Biden, two-person photo). FP32 is available via `--precision f32`. |
| Landmarks | MediaPipe Face Landmarker (2026 Tasks API) provides 478 3D landmarks, a 36-point face-oval loop, and a pose matrix at ~4–35 ms on CPU. Used for the forehead ring, 3D outline, pose gating, and orientation scoring. |
| Lightweight VLM | **Qwen3-VL-2B-Instruct INT4 for OpenVINO GenAI** (`OpenVINO/Qwen3-VL-2B-Instruct-int4-ov`, Apache-2.0, ~1.8 GB on disk). It is the best size/capability trade-off found for 16 GB RAM + 4-core CPU + Iris Xe: small enough to run comfortably, strong enough for scene Q&A and video-frame summaries, and supported by OpenVINO GenAI 2026.5 with image and video tensors. SmolVLM2-256M/500M are smaller/faster but weaker on video understanding benchmarks (Video-MME 33.7 / 42.2 in the SmolVLM2 model card); 4B+ models are too slow/heavy for a live 4-core assistant. |
| Auto-rotation | The D405 has no IMU, and face detectors often still fire on a sideways/upside-down face (observed live: RF-DETR scored 0.83–0.94 on all four rotations). Therefore auto-rotation is **suggestive**, combining RF-DETR↔MediaPipe box IoU with roll/pitch uprightness across all four candidate rotations; high confidence triggers a one-click apply. It correctly suggested **180° CCW** after the camera unit was physically re-oriented during testing (scores 0.81 vs 0.62/0.25/0.16). |

Key sources: RF-DETR docs and ONNX/OpenVINO export guides (`rfdetr.roboflow.com`), Hugging Face model cards (`Herojayjay/RFDETR-Face-Detection`, `imbcmdth/rfdetr-onnx`, `LibreYOLO/face-rfdetr-nano`, `OpenVINO/Qwen3-VL-2B-Instruct-int4-ov`), OpenVINO GenAI “Visual Processing Using VLMs”, MediaPipe Face Landmarker guide, Intel RealSense D405 product page/datasheet, and OpenVINO/RF-DETR CPU/iGPU benchmark write-ups (2026).

---

## Measured on this machine

- **Laptop:** Intel Core i5-1135G7 (4 cores / 8 threads), 16 GB RAM, Intel Iris Xe iGPU, Windows, Python 3.12.6.
- **D405:** USB 3.2, firmware 5.17.0.10, 848×480@30 streams, **depth units 0.0001 m/count** (0.1 mm; not 1 mm — important for D405).
- **RF-DETR Medium:** OpenVINO GPU f16 ≈ 114–190 ms per frame (≈6–8.5 fps), native PyTorch CPU ≈ 1.13 s, ONNX Runtime CPU ≈ 0.79 s.
- **RF-DETR Nano (standalone):** OpenVINO GPU f16 ≈ 41–55 ms, f32 ≈ 128–140 ms, CPU f32 ≈ 200 ms.
- **Live dashboard:** roughly 8–15 fps during normal CV operation. While the VLM is busy, CV detection/landmarks are paused so the 4-core CPU can focus on the VLM; preview/cloud rendering then runs around 13–20 fps with overlays frozen.
- **Qwen3-VL-2B INT4 on CPU (standalone):** load ≈ 5.3 s including warm-up; warm image QA TTFT ≈ 0.9 s, ≈ 45 ms/token (≈22 tok/s), so short answers take roughly 1–4 s; an 8-frame 384 px video summary took ≈ 3.0 s. First use after model load is slower (~14 s standalone) because of first-call compilation.
- **In-app VLM first use:** clip summary including model load + warm-up + generation took ≈ 23 s with CV paused (it was 60 s before adding the CPU-contention pause). Subsequent uses in the same session skip loading; expect ≈ 3–6 s for frame QA and clip summaries.
- **Recording test:** 27 RGB frames = 3.1 s MP4, 4 depth keyframes, 12 summary keyframes; output video decoded correctly (848×480).

---

## Setup

```powershell
# Python 3.12 recommended on Windows
python -m pip install -r requirements.txt
python run_face_scan.py
```

**You do not need to download models manually.** On a fresh clone the app automatically resolves every missing feature:

- **At startup:** downloads and SHA-256-verifies the MediaPipe landmark bundle and RF-DETR Medium face ONNX, then converts the ONNX to OpenVINO IR locally. `--model nano` / `--runtime pytorch` fetch those optional assets when selected.
- **On first VLM question (`V`) or clip summary:** if `models/Qwen3-VL-2B-Instruct-int4-ov/` is missing, the VLM card shows a one-time ~1.8 GB download with a progress bar. Downloads are streamed from Hugging Face, resume from `.incomplete` files if interrupted, and the rest of the scanner keeps running while they download. After the download finishes, the model loads/warms up and the answer arrives.
- **Opt out:** `--no-vlm` disables the VLM entirely (nothing is downloaded for it).

If you prefer to pre-download everything (e.g., before going offline or on a faster connection):

```powershell
python scripts/download_models.py --with-vlm        # default face stack + VLM
python scripts/download_models.py --with-native --with-nano --with-vlm   # everything
python scripts/download_vlm.py                      # only the VLM, resumable
```

Model assets live in `models/` (git-ignored; never committed):

| File / folder | Purpose | Size |
| --- | --- | --- |
| `face_landmarker.task` | MediaPipe Face Landmarker bundle (SHA-256 verified) | 3.6 MB |
| `rf-detr-medium-face.onnx` | RF-DETR Medium face ONNX export (SHA-256 verified) | 121 MB |
| `rfdetr_medium_face.xml/.bin` | OpenVINO IR cache (auto-built from ONNX) | 116 MB |
| `rfdetr_medium_face.pth` | Native PyTorch checkpoint for `--runtime pytorch` (SHA-256 verified) | 128 MB |
| `face.onnx` + `rfdetr_nano_face.xml/.bin` | Optional RF-DETR Nano face model (`--model nano`) | 103 MB |
| `Qwen3-VL-2B-Instruct-int4-ov/` | Local VLM (OpenVINO GenAI, INT4); auto-downloaded on first VLM use | 1.7 GB |
| `ov_cache/` | OpenVINO compiled-kernel cache (speeds later startups) | ~66 MB |
| `.facescan_prefs.json` | Remembered preview rotation | tiny |

`ensure_assets()` and `scripts/download_models.py` verify SHA-256 for the face ONNX, native checkpoint, and landmark bundle; the VLM downloader checks expected file sizes from the Hugging Face API and resumes interrupted transfers. See `models/README.md` for details.

---

## Run

```powershell
python run_face_scan.py
# or: python -m face_scan.app
```

Common options:

```powershell
# Start with an explicit orientation instead of the remembered/default view
python run_face_scan.py --rotate 180

# Higher FPS face detector (Nano, 384 px)
python run_face_scan.py --model nano

# Higher-precision RF-DETR compute (slower)
python run_face_scan.py --precision f32

# Use VLM on the iGPU instead of CPU
python run_face_scan.py --vlm-device GPU

# Disable VLM / disable MediaPipe landmarks
python run_face_scan.py --no-vlm
python run_face_scan.py --no-landmarks

# Tune the circumference prior/calibration
python run_face_scan.py --head-depth-ratio 1.20 --ring-exponent 2.7 --shape-factor 1.00

# Headless diagnostics / automation
python run_face_scan.py --no-window --frames 90 --save-last --no-vlm --rotate 180
python run_face_scan.py --no-window --ask "What is the person doing right now? Keep it short."
python run_face_scan.py --no-window --rotate 180 --record-seconds 3 --save-last
python scripts/probe_d405.py
python -m pytest tests -q
```

### Controls

| Input | Action |
| --- | --- |
| **S** | Save the current dashboard PNG + measurement JSON to `captures/` |
| **R** / click `rotate +90° [R]` | Rotate preview/depth/point cloud +90° CCW (cycles 0→90→180→270) and remember it |
| **O** / click `auto-rotate [O]` | Run a four-rotation probe; if a suggestion appears the chip becomes `apply N° [O]` — click/press **O** again to apply it. If the current view is already best/ambiguous, it says so and changes nothing |
| **M** / click `mirror on/off [M]` | Toggle horizontal preview mirroring (does not affect 3D measurements or recordings) |
| **Space** / footer hint | Start/stop recording a clip (RGB MP4 + depth keyframes + metrics JSON) |
| **V** | Ask the local VLM a question about the current frame (dialog with default question) |
| **A / D** | Nudge the 3D point-cloud orbit; a gentle auto-orbit continues around that offset |
| **Up / Dn** (or W / X) | Move the scan ring toward the hairline / brows (resets stability buffer) |
| **C** | Clear the stability buffer |
| **Q / Esc** | Quit (finishes any active clip first) |

Mouse clicks on the three header controls work on the 1480×900 window (the window is created 1:1 on this 3440×1440 display).

---

## How the circumference is calculated

1. **Detect** the primary face with RF-DETR (largest confidence-weighted box; NMS dedup).
2. **Mesh** the face with MediaPipe. If full-frame landmarks miss, retry on an RF-DETR-confirmed crop upscaled to 320 px (raw, then CLAHE + gamma 0.62 every third frame). Match landmarks to the RF-DETR box via IoU (fallback to a depth-only ring if IoU < 0.10 or no mesh).
3. **Scan ring:** construct a face-local frame from the outer eye corners (x-axis) and face normal in image space (y-axis). The default ring sits halfway between forehead-top landmark 10 and the eye line (`--ring-fraction 0.50`, adjustable with Up/Down). Intersect this ring with the 36-point face-oval loop to get the forehead width, sample 81 columns × 7 rows of aligned depth, take per-column medians, fill small gaps, and smooth with Savitzky-Golay filters.
4. **Deproject** each ring sample through the rotated D405 intrinsics and the raw RealSense distortion model, then de-roll by the eye-line angle. Distance from camera = median valid depth over the inner 82% of the face oval.
5. **Measure** the 3D visible arc (sum of segment lengths), face-width chord, and 3D face-outline perimeter (36 oval landmarks lifted with depth sampled slightly inside the contour).
6. **Fit a superellipse** in the top-down `(x, z)` slice:

   ```
   z(x) = zc − b · (1 − (|x|/a)^n)^(1/n),   b = 1.20 · a,   n = 2.7
   Perimeter = numerical superellipse perimeter(a, b, n) × shape_factor
   ```

   - `a` (half full head breadth) is constrained to `[1.005, 1.175] × measured ring half-width` and regularised toward `1.07 × half-width`; `b/a` is fixed at `1.20`; `zc` is fit alongside `a`.
   - `n = 2` is an ellipse; `n ≈ 2.7` better matches the flatter forehead/fuller temples of a head and avoids the ellipse model’s over-curved forehead problem.
   - The fit RMSE must be ≤ 9 mm and the result must lie in 40–74 cm, otherwise the frame is rejected with guidance.
   - A single 3D forehead arc is ill-conditioned for the unseen back half, so the width/depth priors carry real weight. **That is why the result is labelled EST.**
7. **Quality gates / guidance:** yaw/pitch/roll limits, detection confidence, depth coverage, ring coverage/span, distance sweet spot 15–53 cm (D405 ideal 7–50 cm), ring width in pixels, and fit RMSE. Errors become prompts such as “Move a little closer (sweet spot 15–50 cm)”, “Turn slightly toward the camera…”, “Hold still — steadying the ring fit”.
8. **Stability:** a 25-frame / 3 s buffer (median, spread) produces the headline number. Only landmark-confirmed rings enter it; **STABLE** requires ≥ 12 frames and C spread ≤ 0.45 cm. The depth-only fallback is shown as a single-frame estimate but never becomes STABLE.

### Getting the best result

- Sit **20–45 cm** from the D405 lens, face it straight on, keep your head upright, and hold still for ~2 seconds.
- Make sure the full forehead/scan ring is inside the frame and not clipped by the top/right edge.
- If the readout differs from a tape measure around your forehead, scale calibration:
  - measure with a tape just above the eyebrows, then run with `--shape-factor <old_factor × tape_cm / app_cm>` (default factor 1.00);
  - `--head-depth-ratio` (default 1.20) and `--ring-exponent` (default 2.7) are advanced priors you can tune for a person's head shape.
- The **3D face outline** card (perimeter along the face-oval landmarks, depth-lifted) is a more direct RGB-D measurement if what you want is the face-outline perimeter rather than a full head ring.

---

## Orientation correction & auto-rotate

- **Manual:** header `rotate +90° [R]` or the R key cycles 0→90→180→270 CCW; the choice is saved to `models/.facescan_prefs.json` and reloaded next launch. `--rotate N` overrides it for that run and the renderer switches automatically between portrait and landscape dashboard layouts.
- **Mirror:** `mirror on/off [M]` flips the RGB and depth previews for a natural selfie view; raw stored clips, VLM inputs, and 3D measurements remain unmirrored.
- **Suggestive auto-rotation:** at startup (and whenever O is pressed with no pending suggestion) the detection worker runs RF-DETR on four rotated copies of the raw frame. On the main thread MediaPipe landmarks are collected on each candidate (including the ROI fallback). Each candidate is scored by mesh↔box IoU and uprightness (small roll/pitch). A suggestion is made only when the best view is not the current view, its score is ≥ 0.65, it leads the current view by ≥ 0.18, and it leads the best other non-current candidate by ≥ 0.10 (so close/ambiguous orientations never trigger a flip). The header shows `apply N° [O]` in amber and a toast lists the scores; pressing O (or clicking) applies and remembers it. It is deliberately not automatic because a tilted person/scene can fool any orientation heuristic.

During testing the camera was physically re-oriented between runs; with the view stale at 90° the probe reported **180° (scores 0°=0.62, 90°=0.25, 180°=0.81, 270°=0.16)** and applying it produced a correctly upright landscape preview. A portrait test fixture with a known 90° upright view was suggested at 0.96 vs 0.35 for the wrong current view.

---

## Local VLM assistant, recording and summaries

### Ask a question (**V**)

- Captures the current upright RGB frame (unmirrored, resized to max side 448 px).
- Prompts Qwen3-VL-2B-Instruct with a short factual-answer instruction and displays the streamed answer in the **VLM ASSISTANT** card beside the point cloud.
- Saves `captures/vlm_qa_YYYYmmdd-HHMMSS.json` and `.txt` with question, answer, timing, model/device, camera info, and the current measurement context.
- **Auto-download:** if the VLM weights are missing, the VLM card switches to **“Downloading VLM weights”** with a progress bar, MB count and filename while the ~1.8 GB streams from Hugging Face. The scanner stays live during the download; interrupted downloads resume from `.incomplete` files. After the download, the model loads and warms up on CPU; later questions reuse the loaded model. (Verified end-to-end: fresh auto-download + first answer took ~141 s on this connection, with the scanner running at ~10–19 fps during the download.)
- The first question loads and warms up the 1.7 GB INT4 model on CPU (expect roughly 10–15 s in isolation, longer while the scanner is also rendering); later questions are much faster. While the VLM is queued/loading/generating, RF-DETR submissions and MediaPipe calls pause automatically so the 4-core CPU is mostly free for the VLM; the preview stays live with frozen scan overlays and resumes the moment the answer completes.
- In-app card answers stream token-by-token. If the dialog cannot open (e.g., no Tk), the default question is used. While a VLM job is downloading/loading/answering, new `V` requests are blocked with a message so the in-progress job is not overwritten.

### Record a clip (**Space**)

- Press **Space** to start/stop. Red `REC mm:ss` indicators appear in the header and RGB panel accent.
- Writes to `captures/`:
  - `clip_<timestamp>.mp4` (OpenCV `mp4v`, fallback `.avi` MJPG) — upright, unmirrored RGB at nominal 15 fps; actual wall duration and frame count are stored in JSON.
  - `clip_<timestamp>.depth.npz` — 1 fps depth keyframes as uint16 millimetres (`0` = invalid), keys `depth_000`, `depth_001`, …
  - `clip_<timestamp>.json` — clip metadata plus 2 Hz measurement/quality samples.
- Stops automatically at `--max-clip-seconds` (default 30 s), or before a rotation change/quit.
- At stop, up to 12 evenly spaced 320 px keyframes are sent to the VLM as a video tensor (with multi-image fallback). The summary streams into the VLM card and is saved as `clip_<timestamp>.summary.txt` and `.summary.json`. The card footer shows frame count, elapsed time and device.

### Privacy, limits and observed quality

- Everything is processed **locally**; frames, prompts and answers are never sent to the Author or a cloud AI. The only network connections are model downloads from Hugging Face / Google Cloud Storage when assets are missing. Audio is not recorded.
- The app has no telemetry of its own and sets `OPENVINO_TELEMETRY_OPTOUT=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1` before importing OpenVINO/Hugging Face code. See [PRIVACY.md](PRIVACY.md).
- Recordings and QA files are in `captures/` (git-ignored, unencrypted) and can contain personal imagery — delete them as needed and obtain any legally required consent from people you record.
- The 2B INT4 VLM is good at quick scene description and action summaries, but it can hallucinate details. In testing it described a hanging red shirt as a “red cap” once, and it recognized a public-domain test portrait by name even though the prompt says not to. Treat answers as approximate; do not use for identity, safety, or medical decisions.
- It is not a live 30 fps narrator: think “ask about this moment” or “summarize this short clip”, not continuous commentary. First use is slower due to model load/warm-up. If you prefer, `--vlm-device GPU` can be tried, but the iGPU is shared with RF-DETR and may be slower overall.

---

## Project layout

```
d405-facescan/
├─ run_face_scan.py              # launcher
├─ LICENSE                       # MIT + NO CLAUDE License (MITNC-1.0) for project code/docs
├─ NOTICE                        # copyright + third-party/model attributions
├─ LEGAL.md                      # disclaimers, limitation of liability, indemnity, acceptable use
├─ SECURITY.md                   # vulnerability reporting + security design
├─ PRIVACY.md                    # local processing, network downloads, stored data
├─ face_scan/
│  ├─ app.py                     # CLI, live loop, keys/mouse, recording/VLM orchestration, save JSON
│  ├─ camera.py                  # D405 RealSense capture, depth scale, alignment, rotations, deprojection
│  ├─ config.py                  # model specs, AppConfig, MeasurementConfig
│  ├─ detector.py                # RF-DETR OpenVINO / ONNX / PyTorch backends, decode, worker + probes
│  ├─ landmarks.py               # MediaPipe Face Landmarker, ROI fallback, pose, selection
│  ├─ geometry.py                # ring extraction, superellipse perimeter/fit, quality, smoother
│  ├─ orientation.py             # suggestive auto-orientation scoring
│  ├─ render.py                  # 1480×900 OpenCV dashboard (portrait + landscape layouts)
│  ├─ vlm.py                     # Qwen3-VL-2B INT4 VlmWorker (OpenVINO GenAI, streaming)
│  ├─ recording.py               # ClipRecorder (video, depth keyframes, metrics, VLM thumbs)
│  └─ models.py                  # verified downloads, SHA-256, ONNX→OpenVINO IR
├─ scripts/
│  ├─ download_models.py
│  ├─ download_vlm.py
│  ├─ probe_d405.py
│  └─ export_face_model.py       # optional rfdetr export from the native checkpoint
├─ tests/
│  ├─ test_geometry.py           # fitting, rotation/projection, decoding, end-to-end synthetic RGB-D, smoother
│  └─ test_features.py           # orientation scoring, controls, prefs, recorder, VLM helpers
├─ models/                       # auto-downloaded assets (git-ignored except models/README.md)
├─ captures/                     # outputs (git-ignored except .gitkeep)
├─ .github/
│  └─ dependabot.yml             # monthly minor/patch dependency PRs (major bumps ignored)
├─ requirements.txt
└─ README.md
```

## Tests

```powershell
python -m pytest tests -q
# 18 passed
```

Tests cover:
- ellipse/superellipse perimeter numerics;
- recovery of a known superellipse arc and bounded regularisation on flat/noisy data;
- rotation↔intrinsics↔3D axes consistency for all four orientations;
- RF-DETR output decoding for both face-head layouts;
- end-to-end `measure_frame` on a synthetic RGB-D face (valid, good, circumference ≈ true superellipse, depth-only fallback, invalid paths);
- stability buffer behavior and the rule that depth-only fallback never becomes STABLE;
- orientation candidate scoring and conservative suggestion logic;
- header hit rects / `next_orientation` / rotation preference persistence;
- ClipRecorder writing a readable video, depth npz and metrics JSON;
- VLM RGB preparation, keyframe sampling, and detection of missing vs. present VLM assets (auto-download trigger).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No Intel RealSense camera found` | Replug the D405 into USB 3, close RealSense Viewer/other camera apps, run `python scripts/probe_d405.py`. |
| Preview is sideways/upside down | Click `auto-rotate [O]`/press **O** and apply the suggestion, or press **R** until upright. The view is remembered. |
| “Move closer — D405 depth is best within 50 cm” | The D405 is a short-range camera (ideal 7–50 cm). Sit 20–45 cm from the lens. |
| “Face mesh unavailable — using a depth-only ring” | MediaPipe missed the face (far, dark, tilted, occluded). Move closer, face the lens, add light. Fallback numbers are single-frame only and never STABLE. |
| VLM disabled / model missing | Check `--no-vlm` was not passed. Otherwise the app auto-downloads the ~1.8 GB VLM on first `V`/clip summary with a progress bar in the VLM card. If you are offline or want to pre-fetch, run `python scripts/download_vlm.py`. |
| VLM first answer/summary is slow | Expected on first use: optional ~1.8 GB one-time download + model load/warm-up on a 4-core CPU. Scanner stays live during the download; CV overlays pause briefly during load/generation. Later jobs reuse the loaded model. |
| VLM download interrupted / failed | Just ask again; the downloader resumes `.incomplete` files. Check your connection/proxy, or pre-download with `python scripts/download_vlm.py`. |
| Clip summary cut off | Increase `--vlm-max-tokens` (summary uses at least 128) or record a shorter clip. |
| GPU compile fails in OpenVINO | The detector automatically falls back to CPU f32; check `--device CPU --precision f32`. |
| Native PyTorch backend warning about 0 classes | Known RF-DETR face-checkpoint warning; detection works. Prefer the default OpenVINO backend. |
| OpenCV window does not fit screen | The app resizes the window to 94%×90% of the primary display while keeping the 1480×900 render; mouse hit-testing on header controls is tuned for the native 1480×900 window. Keyboard shortcuts always work. |

## License, legal & third-party notices

- **Project code and documentation:** [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`, copyright 2026 Isaac Chukwuemeke Helge Oselukwue). It grants MIT-style permissions to everyone **except Anthropic, PBC and its affiliates, personnel acting for it, and its crawlers/training/evaluation pipelines/products/models** (“Excluded Parties”), reserves all rights and text-and-data-mining rights against them (including EU DSM Directive Art. 4(3) opt-out), requires the exclusion to flow down to redistributions/derivatives, and includes an “AS IS” warranty/liability disclaimer. It is **source-available, not OSI open source**, and has not been tested in court. The license template is from [`the-shop/mitnc`](https://github.com/the-shop/mitnc) with the copyright line adapted as instructed there. The project's own code was Apache-2.0 in earlier snapshots; those prior grants are not revoked, and the current MITNC-1.0 license applies going forward.
- **Additional risk allocation / acceptable use:** [LEGAL.md](LEGAL.md) — no warranty, estimate/AI limitations, assumption of risk, limitation of liability (to the maximum extent permitted by law, total liability is USD 0 for this free project), indemnification, prohibited uses, and jurisdiction/severability notes. **This is not legal advice and cannot guarantee that the author will never be held liable; consult an attorney for your jurisdiction and use case.**
- **Copyright / third-party attribution:** [NOTICE](NOTICE). Model weights are **not** included in this repository; each downloaded model remains under its publisher's license (RF-DETR Medium face fine-tune and ONNX export Apache-2.0; Nano face weights MIT with WIDER FACE terms; MediaPipe model bundle Apache-2.0; Qwen3-VL-2B-Instruct Apache-2.0; OpenVINO/OpenVINO GenAI Apache-2.0; Intel RealSense SDK Apache-2.0; OpenCV Apache-2.0; NumPy/SciPy BSD-3; PyTorch BSD-3; ONNX Runtime MIT; Pillow HPND).
- **Trademarks:** Intel, Intel RealSense, OpenVINO, Hugging Face, Roboflow, Qwen and other names are trademarks of their owners. This project is **not affiliated with, sponsored by, or endorsed by** any of them.

By using, cloning, downloading, or operating this project you acknowledge that you have read and accept [LEGAL.md](LEGAL.md) and [PRIVACY.md](PRIVACY.md). If you do not agree, do not use the project.
