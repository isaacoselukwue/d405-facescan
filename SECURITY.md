# Security Policy

**Project:** D405 FaceScan — <https://github.com/isaacoselukwue/d405-facescan>

## Supported versions

| Version | Supported |
| --- | --- |
| Latest commit on `main` | Yes (best-effort community support) |
| Older commits / forks / modified builds | No |

This is a personal open-source project maintained on a best-effort basis. No SLA, bug bounty, or guaranteed response time is offered.

## Reporting a vulnerability

**Please do not open a public issue for security vulnerabilities or attach personal camera footage, recordings, API tokens, or other sensitive data.**

Use GitHub's private **Report a vulnerability** form:

👉 **<https://github.com/isaacoselukwue/d405-facescan/security/advisories/new>**

If private reporting is unavailable, open a minimal public issue asking the maintainer for a private channel **without disclosing exploit details or personal data**.

Please include:

- affected commit / version, OS, Python version, and camera/model backend;
- a clear description of the issue and its security impact;
- minimal reproduction steps or a proof-of-concept using synthetic data only;
- whether you believe it is actively exploited;
- any suggested fix (optional).

**What to expect (best effort):** acknowledgement when possible, triage, a fix or mitigation for confirmed issues, and credit if you want it. We may close reports that are out of scope, duplicate, or not reproducible. Please allow reasonable time for a fix before public disclosure.

## Scope

### In scope

- Vulnerabilities in the code in this repository, for example:
  - code execution, path traversal, or unsafe file writes via capture filenames, clip IDs, or user prompts;
  - bypassing SHA-256 verification for the face ONNX / landmark assets;
  - leaking local files, camera frames, Q&A logs, environment variables, or credentials through the app, logs, or saved artifacts;
  - unsafe model download handling in this repository's downloader (e.g., unexpected file paths, URL handling, unchecked redirects to non-HTTPS schemes);
  - dependency-confusion, supply-chain, or unsafe download/integrity issues in the project's dependency and model-fetching code.

### Out of scope

- Vulnerabilities in third-party components (OpenVINO, OpenVINO GenAI, RF-DETR, MediaPipe, OpenCV, PyRealSense, PyTorch, ONNX Runtime, Qwen3-VL, Hugging Face Hub, device drivers, Windows, camera firmware). **Report those to the respective upstream project.**
- Accuracy issues, hallucinations, biased outputs, or measurement error. These are known limitations documented in `README.md` and `LEGAL.md`, not security vulnerabilities.
- Privacy complaints about a recording someone made with the Software. The app runs locally; the Author has no access to users' captures and no ability to delete them.
- Physical attacks, compromised administrator/root accounts, unlocked devices, malicious cameras/drivers, or social engineering.
- Missing "security headers" or cookie flags on a local desktop Python application with no web server.
- Reports from automated scanners without a concrete, reproducible impact in this project.
- Outdated dependency versions without a demonstrated exploit path in this project.

## Safe harbor for good-faith research

We welcome good-faith security research that follows these rules:

- Test only on devices, accounts, cameras, and data that **you own or have explicit permission to test**.
- Do not access, modify, record, or exfiltrate other people's devices, accounts, cameras, images, or personal data.
- Do not use real bystanders' faces or personal recordings in reports; use synthetic images or your own consented data.
- Do not degrade the service for others, spam, or run disruptive automated scans.
- Give us a reasonable opportunity to fix the issue before public disclosure, and coordinate disclosure timing with the maintainer.

We will not pursue legal action against researchers who act in good faith and comply with this policy, to the extent permitted by law. This policy does not authorise testing against third-party services or waive any third party's rights.

## Security design and hardening notes

- **Local-first processing.** Camera frames, depth maps, VLM prompts and answers, recordings, and summaries are processed locally. The app has no analytics, accounts, or telemetry of its own.
- **Telemetry opt-out.** `face_scan/__init__.py` sets `OPENVINO_TELEMETRY_OPTOUT=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and `DO_NOT_TRACK=1` by default before OpenVINO/Hugging Face code loads. Third-party libraries may still make network requests for model downloads; see `PRIVACY.md`.
- **Verified face/landmark assets.** The face ONNX exports, native PyTorch checkpoint (when requested), and MediaPipe `face_landmarker.task` are verified against hard-coded SHA-256 digests in `face_scan/config.py` before use. Mismatched files are deleted and re-downloaded.
- **VLM weights.** The 1.8 GB Qwen3-VL-2B INT4 weights are streamed from the official `OpenVINO/Qwen3-VL-2B-Instruct-int4-ov` repository on Hugging Face. The downloader checks expected file sizes from the Hugging Face API and required file presence, but **does not hard-code a SHA-256 digest for the VLM weight files**. It relies on TLS and Hugging Face repository integrity. For high-assurance or air-gapped deployments, pre-download and verify hashes yourself, or remove `openvino-telemetry`.
- **No pickle by default.** The default `--runtime openvino` / `--runtime onnx` path loads ONNX/OpenVINO graphs, not Python pickle checkpoints. The optional `--runtime pytorch` loads `rfdetr_medium_face.pth` with PyTorch, which can execute pickle payloads if the file is replaced; treat model files from unofficial mirrors as untrusted.
- **Sensitive outputs are git-ignored.** `models/`, `captures/`, logs, recordings, depth files and preference files are excluded by `.gitignore`. No model weights, captures, recordings, personal camera data, or secrets are committed to this repository.
- **No shell execution of user input.** The free-text VLM question is sent only to the local VLM prompt; it is not passed to a shell, `eval`, or remote service.
- **Dependency hygiene.** Dependencies are pinned in `requirements.txt`; Dependabot alerts/updates and GitHub secret scanning are enabled on the repository where available. Review third-party advisories and update before deploying.

## If you are a user of the app

- Download releases/commits only from the official repository.
- Keep Python, drivers, OpenVINO, browsers, and the OS updated.
- Recordings and Q&A logs are stored **unencrypted** in `captures/`; secure or delete them as appropriate for your privacy obligations.
- Do not run the app with administrator/root privileges unless you understand the risk.
- Do not install model files from untrusted mirrors.
