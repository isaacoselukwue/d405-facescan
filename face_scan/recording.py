"""Short RGB-D clip recording and keyframe extraction for VLM summaries."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .vlm import sample_evenly


@dataclass
class ClipResult:
    clip_id: str
    video_path: Path
    metrics_path: Path
    depth_path: Path | None
    keyframes_bgr: list[np.ndarray] = field(default_factory=list)
    duration_s: float = 0.0
    frames_written: int = 0
    video_fps: float = 15.0
    started_at: float = 0.0
    frame_size: tuple[int, int] = (0, 0)


class ClipRecorder:
    """Writes an upright RGB MP4/AVI, depth keyframes, metrics JSON and VLM thumbnails.

    The video is written at a nominal 15 fps using every UI loop frame, so the
    actual playback duration may differ slightly from wall-clock duration when
    the live UI drops below 15 fps; both values are stored in the metrics JSON.
    """

    def __init__(
        self,
        captures_dir: str | Path,
        fps: float = 15.0,
        max_seconds: float = 30.0,
        thumb_every_s: float = 0.20,
        thumb_max_side: int = 320,
        max_keyframes: int = 12,
        depth_every_s: float = 1.0,
        metrics_every_s: float = 0.5,
    ):
        self.captures_dir = Path(captures_dir)
        self.fps = float(fps)
        self.max_seconds = float(max_seconds)
        self.thumb_every_s = float(thumb_every_s)
        self.thumb_max_side = int(thumb_max_side)
        self.max_keyframes = int(max_keyframes)
        self.depth_every_s = float(depth_every_s)
        self.metrics_every_s = float(metrics_every_s)

        self.recording = False
        self._writer: cv2.VideoWriter | None = None
        self._clip_id = ""
        self._paths: dict[str, Path | None] = {}
        self._started_at = 0.0
        self._started_wall = 0.0
        self._frame_size = (0, 0)
        self._frames = 0
        self._thumbs: list[np.ndarray] = []
        self._thumb_times: list[float] = []
        self._depth_frames: list[np.ndarray] = []
        self._depth_times: list[float] = []
        self._metrics: list[dict] = []
        self._last_duration = 0.0
        self._next_thumb = 0.0
        self._next_depth = 0.0
        self._next_metrics = 0.0

    @property
    def clip_id(self) -> str:
        return self._clip_id

    @property
    def frame_count(self) -> int:
        return self._frames

    def duration_now(self, timestamp: float | None = None) -> float:
        if not self.recording:
            return self._last_duration
        if timestamp is not None:
            return max(0.0, float(timestamp) - self._started_at)
        return max(self._last_duration, max(0.0, time.time() - self._started_wall))

    def start(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> None:
        if self.recording:
            return
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = f"clip_{stamp}"
        k = 1
        while any((self.captures_dir / f"{base}{ext}").exists() for ext in (".mp4", ".avi", ".json")):
            base = f"clip_{stamp}_{k}"
            k += 1

        h, w = frame_bgr.shape[:2]
        writer = None
        video_path: Path | None = None
        for ext, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
            candidate = self.captures_dir / f"{base}{ext}"
            try:
                wrt = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*fourcc), self.fps, (int(w), int(h)))
            except Exception:
                wrt = None
            if wrt is not None and wrt.isOpened():
                writer, video_path = wrt, candidate
                break
            if wrt is not None:
                try:
                    wrt.release()
                except Exception:
                    pass
            try:
                candidate.unlink(missing_ok=True)
            except Exception:
                pass
        if writer is None or video_path is None:
            raise RuntimeError("No usable OpenCV video encoder (tried mp4v/.mp4 and MJPG/.avi)")

        self._writer = writer
        self._clip_id = base
        self._paths = {
            "video": video_path,
            "metrics": self.captures_dir / f"{base}.json",
            "depth": self.captures_dir / f"{base}.depth.npz",
        }
        self._started_at = time.time() if timestamp is None else float(timestamp)
        self._started_wall = time.time()
        self._frame_size = (int(w), int(h))
        self._frames = 0
        self._thumbs = []
        self._thumb_times = []
        self._depth_frames = []
        self._depth_times = []
        self._metrics = []
        self._last_duration = 0.0
        # schedule first captures immediately
        self._next_thumb = 0.0
        self._next_depth = 0.0
        self._next_metrics = 0.0
        self.recording = True

    def _thumbnail(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, float(self.thumb_max_side) / float(max(h, w)))
        if scale < 0.999:
            small = cv2.resize(frame_bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            small = frame_bgr
        return np.ascontiguousarray(small.copy())

    def add(self, frame_bgr: np.ndarray, depth_m: np.ndarray | None, measurement=None, smoothed: dict | None = None, timestamp: float | None = None) -> None:
        if not self.recording or self._writer is None:
            return
        now = time.time() if timestamp is None else float(timestamp)
        elapsed = max(0.0, now - self._started_at)
        h, w = frame_bgr.shape[:2]
        if (w, h) != self._frame_size:
            frame_bgr = cv2.resize(frame_bgr, self._frame_size, interpolation=cv2.INTER_AREA)
        self._writer.write(frame_bgr)
        self._frames += 1
        self._last_duration = elapsed

        if elapsed >= self._next_thumb:
            self._thumbs.append(self._thumbnail(frame_bgr))
            self._thumb_times.append(elapsed)
            self._next_thumb = elapsed + self.thumb_every_s if self._next_thumb == 0.0 else self._next_thumb + self.thumb_every_s
            while self._next_thumb <= elapsed:
                self._next_thumb += self.thumb_every_s

        if depth_m is not None and elapsed >= self._next_depth:
            d = np.asarray(depth_m, dtype=np.float32)
            if d.shape[:2] != (self._frame_size[1], self._frame_size[0]):
                d = cv2.resize(d, self._frame_size, interpolation=cv2.INTER_NEAREST)
            # store millimetres as uint16 (0 = invalid); D405 metric accuracy is well represented at 1 mm
            d_mm = np.clip(np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0, 65535).astype(np.uint16)
            self._depth_frames.append(d_mm)
            self._depth_times.append(round(elapsed, 3))
            self._next_depth = self._next_depth + self.depth_every_s
            while self._next_depth <= elapsed:
                self._next_depth += self.depth_every_s

        if elapsed >= self._next_metrics:
            row = {"t": round(elapsed, 3)}
            if measurement is not None:
                row.update({
                    "valid": bool(getattr(measurement, "valid", False)),
                    "quality": getattr(measurement, "quality", "none"),
                    "circumference_cm": getattr(measurement, "circumference_cm", None),
                    "distance_cm": getattr(measurement, "distance_cm", None),
                    "face_width_cm": getattr(measurement, "face_width_cm", None),
                    "outline_cm": getattr(measurement, "outline_cm", None),
                    "prompt": getattr(measurement, "prompt", ""),
                })
            if smoothed:
                row["smoothed"] = {
                    k: smoothed.get(k) for k in ("circumference_cm", "distance_cm", "face_width_cm", "outline_cm", "std_cm", "stable", "count")
                }
            self._metrics.append(row)
            self._next_metrics = self._next_metrics + self.metrics_every_s
            while self._next_metrics <= elapsed:
                self._next_metrics += self.metrics_every_s

    def stop(self) -> ClipResult:
        if not self.recording:
            raise RuntimeError("Recorder is not running")
        self._last_duration = max(self._last_duration, max(0.0, time.time() - self._started_wall))
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
        self._writer = None
        self.recording = False
        video_path = self._paths["video"]
        metrics_path = self._paths["metrics"]
        depth_path = self._paths["depth"]
        assert video_path is not None and metrics_path is not None

        if self._depth_frames and depth_path is not None:
            arrays = {f"depth_{i:03d}": arr for i, arr in enumerate(self._depth_frames)}
            np.savez_compressed(depth_path, **arrays)
        else:
            depth_path = None

        payload = {
            "clip_id": self._clip_id,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self._started_at)),
            "duration_s": round(self._last_duration, 3),
            "frames_written": self._frames,
            "video_fps": self.fps,
            "video_file": video_path.name,
            "video_frame_size": list(self._frame_size),
            "depth_file": depth_path.name if depth_path is not None else None,
            "depth_units": "millimetres (uint16, 0 = invalid); key depth frames: " + str(len(self._depth_frames)),
            "depth_keyframe_times_s": self._depth_times,
            "keyframes_for_vlm": min(len(self._thumbs), self.max_keyframes),
            "samples": self._metrics,
        }
        with open(metrics_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        keyframes = sample_evenly(self._thumbs, self.max_keyframes)
        return ClipResult(
            clip_id=self._clip_id,
            video_path=video_path,
            metrics_path=metrics_path,
            depth_path=depth_path,
            keyframes_bgr=keyframes,
            duration_s=self._last_duration,
            frames_written=self._frames,
            video_fps=self.fps,
            started_at=self._started_at,
            frame_size=self._frame_size,
        )
