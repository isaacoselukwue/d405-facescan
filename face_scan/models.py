"""Model assets: verified downloads, cache paths and OpenVINO IR conversion."""

from __future__ import annotations

import hashlib
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from .config import (
    FACE_MODELS,
    LANDMARK_FILENAME,
    LANDMARK_SHA256,
    LANDMARK_URL,
    PROJECT_ROOT,
    FaceModelSpec,
)

HF_BASE = "https://huggingface.co/{repo}/resolve/main/{filename}?download=true"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AssetError(RuntimeError):
    pass


def _download(url: str, dest: Path, expected_sha256: str | None = None, label: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    label = label or dest.name
    print(f"[models] downloading {label} ...", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            next_report = 0.0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100.0 / total
                    if pct >= next_report:
                        print(f"[models]   {label}: {pct:5.1f}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
                        next_report += 20.0
    except Exception as exc:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise AssetError(f"Download failed for {label}: {exc}") from exc

    if expected_sha256:
        actual = sha256_file(tmp)
        if actual.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise AssetError(
                f"SHA-256 mismatch for {label}: expected {expected_sha256}, got {actual}. "
                "The file was deleted; check your network/proxy and retry."
            )
    tmp.replace(dest)
    print(f"[models] ready: {dest}", flush=True)
    return dest


def ensure_landmark_model(models_dir: Path) -> Path:
    dest = Path(models_dir) / LANDMARK_FILENAME
    if dest.exists() and sha256_file(dest) == LANDMARK_SHA256:
        return dest
    if dest.exists():
        print(f"[models] {dest.name} hash mismatch; re-downloading", flush=True)
    return _download(LANDMARK_URL, dest, LANDMARK_SHA256, "MediaPipe face_landmarker.task")


def _hf_url(repo: str, filename: str) -> str:
    return HF_BASE.format(repo=repo, filename=filename)


def ensure_onnx_model(spec: FaceModelSpec, models_dir: Path) -> Path:
    dest = Path(models_dir) / spec.onnx_filename
    if dest.exists() and sha256_file(dest) == spec.sha256:
        return dest
    if dest.exists():
        print(f"[models] {dest.name} hash mismatch; re-downloading", flush=True)
    return _download(_hf_url(spec.hf_repo, spec.hf_filename), dest, spec.sha256, dest.name)


def ensure_native_checkpoint(spec: FaceModelSpec, models_dir: Path) -> Path:
    if not spec.native_ckpt_filename or not spec.native_repo:
        raise AssetError(
            f"No native PyTorch checkpoint is published for {spec.display_name}; use the OpenVINO or ONNX runtime."
        )
    dest = Path(models_dir) / spec.native_ckpt_filename
    if dest.exists() and (spec.native_sha256 is None or sha256_file(dest) == spec.native_sha256):
        return dest
    if dest.exists():
        print(f"[models] {dest.name} hash mismatch; re-downloading", flush=True)
    return _download(_hf_url(spec.native_repo, spec.native_ckpt_filename), dest, spec.native_sha256, dest.name)


def ir_paths(spec: FaceModelSpec, models_dir: Path) -> tuple[Path, Path]:
    models_dir = Path(models_dir)
    return models_dir / f"{spec.ir_stem}.xml", models_dir / f"{spec.ir_stem}.bin"


def ensure_openvino_ir(spec: FaceModelSpec, models_dir: Path, force: bool = False) -> Path:
    """Convert the verified face ONNX export into an OpenVINO IR (.xml + .bin)."""
    xml_path, bin_path = ir_paths(spec, models_dir)
    if xml_path.exists() and bin_path.exists() and not force:
        return xml_path
    onnx_path = ensure_onnx_model(spec, models_dir)
    try:
        import openvino as ov
    except Exception as exc:
        raise AssetError(f"openvino is required to build the IR cache: {exc}") from exc
    print(f"[models] converting {onnx_path.name} -> {xml_path.name} ...", flush=True)
    core = ov.Core()
    model = core.read_model(str(onnx_path))
    in_port = model.inputs[0]
    shape = in_port.get_partial_shape()
    # Pin the nano export's dynamic batch/static spatial shape so the iGPU plugin can optimise fully.
    if len(shape) == 4 and spec.input_size:
        try:
            model.reshape({in_port: [1, 3, spec.input_size, spec.input_size]})
        except Exception:
            pass
    ov.save_model(model, str(xml_path), compress_to_fp16=False)
    print(f"[models] OpenVINO IR ready: {xml_path}", flush=True)
    return xml_path


# Files that must exist for the local Qwen3-VL OpenVINO GenAI pipeline to load.
_VLM_REQUIRED_FILES = (
    "config.json",
    "openvino_language_model.xml",
    "openvino_language_model.bin",
    "openvino_vision_embeddings_merger_model.xml",
    "openvino_vision_embeddings_merger_model.bin",
    "openvino_text_embeddings_model.xml",
    "openvino_text_embeddings_model.bin",
    "openvino_tokenizer.xml",
    "openvino_tokenizer.bin",
    "openvino_detokenizer.xml",
    "openvino_detokenizer.bin",
)


def vlm_assets_ready(dest_dir: Path) -> bool:
    dest_dir = Path(dest_dir)
    return all((dest_dir / name).exists() and (dest_dir / name).stat().st_size > 0 for name in _VLM_REQUIRED_FILES)


def _download_hf_file_resumable(
    repo: str,
    filename: str,
    dest: Path,
    known_size: int = 0,
    progress_cb: Callable[[int, int], None] | None = None,
) -> None:
    """Stream one Hugging Face repo file to ``dest`` with HTTP Range resume and per-chunk progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".incomplete")
    existing = part.stat().st_size if part.exists() else 0
    if known_size and existing > known_size:
        part.unlink(missing_ok=True)
        existing = 0
    if known_size and existing == known_size:
        part.replace(dest)
        if progress_cb:
            progress_cb(existing, known_size)
        return
    url = f"https://huggingface.co/{urllib.parse.quote(repo)}/resolve/main/{urllib.parse.quote(filename)}?download=true"
    headers = {"User-Agent": "D405-FaceScan/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and known_size and existing >= known_size:
            part.replace(dest)
            if progress_cb:
                progress_cb(existing, known_size)
            return
        raise AssetError(f"Download failed for {filename}: HTTP {exc.code} {exc.reason}") from exc
    with resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status == 200:
            # Server ignored the Range request; restart cleanly.
            existing = 0
        mode = "ab" if existing > 0 else "wb"
        start_offset = existing
        with open(part, mode) as out:
            pos = start_offset
            last_cb = 0.0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                pos += len(chunk)
                if progress_cb and (time.monotonic() - last_cb > 0.15):
                    progress_cb(pos, known_size or pos)
                    last_cb = time.monotonic()
        final_size = part.stat().st_size
        if known_size and final_size != known_size:
            raise AssetError(
                f"Incomplete download for {filename}: got {final_size} bytes, expected {known_size}. "
                "Run again to resume."
            )
        part.replace(dest)
        if progress_cb:
            progress_cb(final_size, known_size or final_size)


def download_vlm_assets(
    dest_dir: str | Path,
    progress_cb: Callable[[dict], None] | None = None,
) -> Path:
    """Download the Qwen3-VL-2B INT4 OpenVINO model with resumable streaming and progress.

    ``progress_cb`` receives dictionaries with keys ``file``, ``done_mb``,
    ``total_mb``, ``fraction`` and ``file_fraction``.
    """
    from .vlm import VLM_REPO_ID

    dest = Path(dest_dir)
    if vlm_assets_ready(dest):
        if progress_cb:
            total = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
            progress_cb({"file": "", "done_mb": total / 1e6, "total_mb": total / 1e6, "fraction": 1.0, "file_fraction": 1.0})
        return dest
    dest.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id=VLM_REPO_ID, files_metadata=True)
        files: list[tuple[str, int]] = []
        for sib in info.siblings:
            name = sib.rfilename
            if name.startswith(".") or name.endswith(".md") or name.endswith(".gitattributes"):
                continue
            files.append((name, int(sib.size or 0)))
        if not files:
            raise AssetError("Hugging Face returned no files for the VLM repository")
    except Exception as exc:
        raise AssetError(f"Could not query Hugging Face for {VLM_REPO_ID}: {exc}") from exc

    total = sum(size for _, size in files)
    done_before = 0.0
    print(f"[models] VLM auto-download: {VLM_REPO_ID} -> {dest} ({total / 1e6:.0f} MB)", flush=True)
    for name, size in files:
        target = dest / name
        if size and target.exists() and target.stat().st_size == size:
            done_before += size
            if progress_cb:
                progress_cb({
                    "file": name,
                    "done_mb": (done_before) / 1e6,
                    "total_mb": total / 1e6,
                    "fraction": done_before / total if total else 1.0,
                    "file_fraction": 1.0,
                })
            continue

        def on_bytes(pos: int, file_total: int, _name=name, _size=size, _before=done_before):
            current = _before + pos
            if progress_cb:
                progress_cb({
                    "file": _name,
                    "done_mb": current / 1e6,
                    "total_mb": total / 1e6,
                    "fraction": current / total if total else 0.0,
                    "file_fraction": pos / file_total if file_total else 0.0,
                })

        if progress_cb:
            progress_cb({
                "file": name,
                "done_mb": done_before / 1e6,
                "total_mb": total / 1e6,
                "fraction": done_before / total if total else 0.0,
                "file_fraction": 0.0,
            })
        _download_hf_file_resumable(VLM_REPO_ID, name, target, known_size=size, progress_cb=on_bytes)
        done_before += size
    if not vlm_assets_ready(dest):
        missing = [n for n in _VLM_REQUIRED_FILES if not (dest / n).exists()]
        raise AssetError(f"VLM download finished but required files are missing: {missing}")
    print(f"[models] VLM download complete: {dest}", flush=True)
    return dest


def ensure_assets(
    model_key: str,
    models_dir: Path,
    runtime: str = "openvino",
    need_landmarks: bool = True,
    verbose: bool = True,
) -> dict[str, Path]:
    """Make sure every file needed for the selected backend exists locally."""
    models_dir = Path(models_dir)
    spec = FACE_MODELS[model_key]
    out: dict[str, Path] = {}
    if need_landmarks:
        out["landmarks"] = ensure_landmark_model(models_dir)
    if runtime == "pytorch":
        out["checkpoint"] = ensure_native_checkpoint(spec, models_dir)
    elif runtime == "openvino":
        out["onnx"] = ensure_onnx_model(spec, models_dir)
        out["ir_xml"] = ensure_openvino_ir(spec, models_dir)
    elif runtime == "onnx":
        out["onnx"] = ensure_onnx_model(spec, models_dir)
    else:
        raise ValueError(f"Unknown runtime {runtime!r}")
    return out
