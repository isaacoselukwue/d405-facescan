"""Lightweight local VLM worker (OpenVINO GenAI + Qwen3-VL-2B-Instruct INT4).

Runs asynchronously so the RGB-D scanner UI stays responsive while the model
loads, streams answers about the current frame, or summarizes a short recording.
Everything is processed locally; images never leave the machine.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .models import download_vlm_assets, vlm_assets_ready

VLM_REPO_ID = "OpenVINO/Qwen3-VL-2B-Instruct-int4-ov"
VLM_DIR_NAME = "Qwen3-VL-2B-Instruct-int4-ov"
DEFAULT_QUESTION = "What is the person doing right now?"

QA_PROMPT_PREFIX = (
    "You are a concise visual assistant for a fixed Intel RealSense camera. "
    "Answer the question about the attached camera frame factually in 1-2 short sentences (max 35 words). "
    "If something is unclear, say so. Never guess a person's identity or private attributes.\n"
    "Question: "
)
SUMMARY_PROMPT = (
    "These frames are sampled in order from a short clip recorded by a fixed RealSense camera. "
    "Summarize what happens in 2-3 concise, factual sentences (max 55 words): who or what is visible, "
    "what the person is doing, and any notable changes over time. Do not identify people by name."
)


def prepare_rgb(image_bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 0.999:
        image_bgr = cv2.resize(image_bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def sample_evenly(items: list, max_items: int) -> list:
    if len(items) <= max_items:
        return list(items)
    idx = np.linspace(0, len(items) - 1, max_items).round().astype(int)
    return [items[int(i)] for i in idx]


class VlmWorker(threading.Thread):
    """Lazy-loading VLM thread that answers frame questions and summarizes clips."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "CPU",
        max_new_tokens_qa: int = 72,
        max_new_tokens_summary: int = 128,
        max_image_side: int = 448,
        max_video_side: int = 384,
        max_video_frames: int = 12,
    ):
        super().__init__(name="vlm-worker", daemon=True)
        self.model_dir = Path(model_dir)
        self.device = str(device)
        self.max_new_tokens_qa = int(max_new_tokens_qa)
        self.max_new_tokens_summary = int(max_new_tokens_summary)
        self.max_image_side = int(max_image_side)
        self.max_video_side = int(max_video_side)
        self.max_video_frames = int(max_video_frames)
        self._cond = threading.Condition()
        self._stop_requested = False
        self._job_seq = 0
        self._pending: dict | None = None
        self._pipe = None
        self._ov = None
        self._load_s: float | None = None
        self._state: dict = {
            "job_id": 0,
            "kind": "idle",
            "status": "idle",
            "question": "",
            "answer": "",
            "error": "",
            "device": self.device,
            "model": "Qwen3-VL-2B-Instruct INT4",
            "load_s": None,
            "elapsed_s": 0.0,
            "frames": 0,
            "clip_id": "",
            "download": None,
        }

    # ------------------------------------------------------------------ public API
    def model_available(self) -> bool:
        return vlm_assets_ready(self.model_dir)

    def ask_image(self, image_bgr: np.ndarray, question: str) -> int:
        question = (question or DEFAULT_QUESTION).strip() or DEFAULT_QUESTION
        rgb = prepare_rgb(image_bgr, self.max_image_side)
        return self._enqueue({
            "kind": "image",
            "question": question,
            "rgb": rgb,
        })

    def summarize_frames(self, frames_bgr: list[np.ndarray], clip_id: str = "", prompt: str | None = None) -> int:
        chosen = sample_evenly(list(frames_bgr), self.max_video_frames)
        rgbs = [prepare_rgb(f, self.max_video_side) for f in chosen]
        # stack frames of equal size (all thumbs come from the same fixed camera aspect)
        if rgbs:
            ref_shape = rgbs[0].shape
            rgbs = [f if f.shape == ref_shape else cv2.resize(f, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_AREA) for f in rgbs]
            video = np.ascontiguousarray(np.stack(rgbs, axis=0))
        else:
            video = None
        return self._enqueue({
            "kind": "summary",
            "question": "Summarize the recorded clip",
            "prompt": prompt or SUMMARY_PROMPT,
            "video": video,
            "clip_id": clip_id,
        })

    def snapshot(self) -> dict:
        with self._cond:
            out = dict(self._state)
            out["load_s"] = self._load_s
            return out

    def has_pending_or_running(self, job_id: int) -> bool:
        with self._cond:
            if self._pending is not None and self._pending.get("job_id") == job_id:
                return True
            return self._state.get("job_id") == job_id and self._state.get("status") in ("loading", "thinking", "queued")

    def stop(self) -> None:
        with self._cond:
            self._stop_requested = True
            self._cond.notify_all()
        self.join(timeout=3.0)

    # ------------------------------------------------------------------ internals
    def _enqueue(self, job: dict) -> int:
        with self._cond:
            self._job_seq += 1
            job["job_id"] = self._job_seq
            self._pending = job
            self._state = {
                "job_id": self._job_seq,
                "kind": job["kind"],
                "status": "queued",
                "question": job["question"],
                "answer": "",
                "error": "",
                "device": self.device,
                "model": "Qwen3-VL-2B-Instruct INT4",
                "load_s": self._load_s,
                "elapsed_s": 0.0,
                "frames": int(job["video"].shape[0]) if job.get("video") is not None else 0,
                "clip_id": job.get("clip_id", ""),
                "download": None,
            }
            self._cond.notify()
            return self._job_seq

    def _set_state(self, **kwargs) -> None:
        with self._cond:
            self._state.update(kwargs)

    def _append_stream(self, job_id: int, text: str) -> None:
        with self._cond:
            if self._state.get("job_id") != job_id:
                return
            self._state["answer"] = (self._state.get("answer") or "") + text
            self._state["status"] = "thinking"

    def _ensure_pipe(self, job_id: int) -> bool:
        if self._pipe is not None:
            return True
        # Auto-download missing VLM weights on first use (resumable, with progress in the VLM card).
        if not self.model_available():
            self._set_state(
                status="downloading", answer="", error="",
                download={"file": "", "done_mb": 0.0, "total_mb": 1783.0, "fraction": 0.0, "file_fraction": 0.0},
            )
            try:
                def _on_download(d: dict) -> None:
                    with self._cond:
                        if self._state.get("job_id") == job_id:
                            self._state["download"] = d
                            self._state["status"] = "downloading"

                download_vlm_assets(self.model_dir, progress_cb=_on_download)
            except Exception as exc:
                self._set_state(status="error", error=f"Could not auto-download the VLM model: {type(exc).__name__}: {exc}", download=None)
                return False
            if not self.model_available():
                self._set_state(status="error", error=f"VLM model files are still incomplete in {self.model_dir}", download=None)
                return False
        self._set_state(status="loading", answer="", error="", download=None)
        t0 = time.perf_counter()
        try:
            import openvino as ov
            import openvino_genai as ov_genai

            self._ov = ov
            pipe = ov_genai.VLMPipeline(str(self.model_dir), self.device)
            # Warm-up absorbs the first-call graph compilation on CPU so the first real question is snappy.
            try:
                dummy = ov.Tensor(np.zeros((1, 64, 64, 3), dtype=np.uint8))
                pipe.generate("Hello", image=dummy, max_new_tokens=1, do_sample=False)
            except Exception:
                pass
            self._pipe = pipe
            self._load_s = time.perf_counter() - t0
            with self._cond:
                self._state["load_s"] = self._load_s
            return True
        except Exception as exc:
            self._set_state(status="error", error=f"Could not load VLM on {self.device}: {type(exc).__name__}: {exc}")
            return False

    def _fallback(self, job_id: int) -> None:
        with self._cond:
            if self._state.get("job_id") == job_id:
                self._pending = None

    def run(self) -> None:
        while True:
            with self._cond:
                while not self._stop_requested and self._pending is None:
                    self._cond.wait(timeout=0.2)
                if self._stop_requested:
                    return
                job = self._pending
                self._pending = None
            if job is None:
                continue
            job_id = int(job["job_id"])
            t0 = time.perf_counter()
            self._set_state(status="queued", answer="", error="")
            if not self._ensure_pipe(job_id):
                self._set_state(elapsed_s=time.perf_counter() - t0)
                continue
            max_tokens = self.max_new_tokens_summary if job["kind"] == "summary" else self.max_new_tokens_qa

            def streamer(subword: str):
                self._append_stream(job_id, subword)
                return False

            self._set_state(status="thinking", answer="", error="")
            try:
                assert self._pipe is not None and self._ov is not None
                if job["kind"] == "summary":
                    video = job.get("video")
                    if video is None:
                        raise RuntimeError("No frames to summarize")
                    tensor = self._ov.Tensor(video)
                    try:
                        result = self._pipe.generate(
                            job["prompt"], videos=[tensor], max_new_tokens=max_tokens, do_sample=False, streamer=streamer
                        )
                    except Exception:
                        # Fallback for runtimes that cannot accept the video tensor layout: pass evenly spaced frames as images.
                        idxs = np.linspace(0, video.shape[0] - 1, min(6, video.shape[0])).round().astype(int)
                        images = [self._ov.Tensor(np.ascontiguousarray(video[int(i)][None])) for i in idxs]
                        self._set_state(status="thinking", answer="")
                        result = self._pipe.generate(
                            job["prompt"], images=images, max_new_tokens=max_tokens, do_sample=False, streamer=streamer
                        )
                else:
                    rgb = job["rgb"]
                    tensor = self._ov.Tensor(np.ascontiguousarray(rgb[None]))
                    prompt = QA_PROMPT_PREFIX + job["question"]
                    result = self._pipe.generate(
                        prompt, image=tensor, max_new_tokens=max_tokens, do_sample=False, streamer=streamer
                    )
                final_text = ""
                try:
                    final_text = str(result.texts[0]).strip()
                except Exception:
                    final_text = ""
                with self._cond:
                    if not final_text:
                        final_text = (self._state.get("answer") or "").strip()
                    # Only the job whose id still matches updates the visible state; a newer pending job is processed next.
                    if self._state.get("job_id") == job_id:
                        self._state.update(
                            status="answer",
                            answer=final_text,
                            error="",
                            elapsed_s=time.perf_counter() - t0,
                            load_s=self._load_s,
                        )
            except Exception as exc:
                with self._cond:
                    if self._state.get("job_id") == job_id:
                        self._state.update(
                            status="error",
                            error=f"{type(exc).__name__}: {exc}",
                            elapsed_s=time.perf_counter() - t0,
                        )
