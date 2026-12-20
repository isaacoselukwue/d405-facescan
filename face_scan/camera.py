"""Intel RealSense D405 capture, depth alignment, rotation and projection math."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the RealSense camera cannot be opened or delivers no frames."""


def normalize_rotation(rotation: int) -> int:
    rot = int(round(float(rotation))) % 360
    if rot not in (0, 90, 180, 270):
        raise ValueError(f"rotation must be 0, 90, 180 or 270 degrees; got {rotation!r}")
    return rot


def rotate_image(img: np.ndarray, rotation: int) -> np.ndarray:
    """Rotate counter-clockwise by 0/90/180/270 degrees."""
    rot = normalize_rotation(rotation)
    if rot == 0:
        return img
    if rot == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rot == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


def orig_to_upright_pixels(u, v, orig_w: int, orig_h: int, rotation: int):
    """Map pixel coordinates in the raw D405 frame to the upright rotated frame."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    rot = normalize_rotation(rotation)
    if rot == 0:
        return u, v
    if rot == 90:  # new_x = y, new_y = W - 1 - x
        return v, (orig_w - 1) - u
    if rot == 180:
        return (orig_w - 1) - u, (orig_h - 1) - v
    return (orig_h - 1) - v, u  # 270 CCW == 90 CW


def upright_to_orig_pixels(u, v, orig_w: int, orig_h: int, rotation: int):
    """Inverse mapping of orig_to_upright_pixels."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    rot = normalize_rotation(rotation)
    if rot == 0:
        return u, v
    if rot == 90:
        return (orig_w - 1) - v, u
    if rot == 180:
        return (orig_w - 1) - u, (orig_h - 1) - v
    return v, (orig_h - 1) - u  # 270


def rotate_axes_orig_to_upright(x, y, z, rotation: int):
    """Express a camera-frame 3D point (x right, y down, z forward) in the upright camera frame."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    rot = normalize_rotation(rotation)
    if rot == 0:
        return np.stack([x, y, z], axis=-1)
    if rot == 90:
        return np.stack([y, -x, z], axis=-1)
    if rot == 180:
        return np.stack([-x, -y, z], axis=-1)
    return np.stack([-y, x, z], axis=-1)


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics for the upright image."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def deproject(self, us, vs, zs) -> np.ndarray:
        us = np.asarray(us, dtype=np.float64)
        vs = np.asarray(vs, dtype=np.float64)
        zs = np.asarray(zs, dtype=np.float64)
        x = (us - self.cx) / self.fx * zs
        y = (vs - self.cy) / self.fy * zs
        return np.stack([x, y, zs], axis=-1)


def upright_intrinsics(orig_intr, rotation: int, orig_w: int, orig_h: int) -> Intrinsics:
    """Rotate RealSense/OpenCV pinhole intrinsics to match the upright image."""
    rot = normalize_rotation(rotation)
    fx, fy = float(orig_intr.fx), float(orig_intr.fy)
    cx, cy = float(orig_intr.ppx), float(orig_intr.ppy)
    if rot == 0:
        return Intrinsics(fx, fy, cx, cy, orig_w, orig_h)
    if rot == 90:
        return Intrinsics(fy, fx, cy, orig_w - 1 - cx, orig_h, orig_w)
    if rot == 180:
        return Intrinsics(fx, fy, orig_w - 1 - cx, orig_h - 1 - cy, orig_w, orig_h)
    return Intrinsics(fy, fx, orig_h - 1 - cy, cx, orig_h, orig_w)


@dataclass
class CameraFrame:
    """One aligned, upright RGB-D frame."""

    color: np.ndarray                  # H x W x 3 BGR uint8, upright
    depth_m: np.ndarray                # H x W float32 metres, aligned + upright
    K: Intrinsics                      # upright pinhole intrinsics
    rotation: int                      # CCW rotation applied to the raw stream
    raw_color: np.ndarray              # raw (unrotated) aligned colour frame
    depth_scale: float                 # metres per raw depth count (D405: 0.0001)
    timestamp: float
    original_intrinsics: object | None = None
    original_width: int = 0
    original_height: int = 0

    def deproject(self, us, vs, zs, precise: bool = True) -> np.ndarray:
        """Deproject upright pixels into the upright camera frame (x right, y down, z forward).

        With ``precise=True`` and the original RealSense intrinsics available,
        pixels are mapped back to the raw frame and deprojected through the
        camera's inverse Brown-Conrady distortion model, then rotated into the
        upright camera axes.  Otherwise a pinhole model is used.
        """
        us_arr = np.asarray(us, dtype=np.float64)
        vs_arr = np.asarray(vs, dtype=np.float64)
        zs_arr = np.asarray(zs, dtype=np.float64)
        shape = us_arr.shape
        u = us_arr.ravel()
        v = vs_arr.ravel()
        z = zs_arr.ravel()
        if z.size == 0:
            return np.empty(shape + (3,), dtype=np.float64)

        if precise and self.original_intrinsics is not None:
            uo, vo = upright_to_orig_pixels(u, v, self.original_width, self.original_height, self.rotation)
            if self.rotation == 0:
                # raw pixel coordinates for rotation 0 need no remapping
                uo, vo = u, v
            try:
                import pyrealsense2 as rs

                intr = self.original_intrinsics
                pts = np.empty((u.size, 3), dtype=np.float64)
                for i in range(u.size):
                    p = rs.rs2_deproject_pixel_to_point(intr, [float(uo[i]), float(vo[i])], float(z[i]))
                    pts[i, 0] = p[0]
                    pts[i, 1] = p[1]
                    pts[i, 2] = p[2]
                if self.rotation != 0:
                    pts = rotate_axes_orig_to_upright(pts[:, 0], pts[:, 1], pts[:, 2], self.rotation)
                return np.asarray(pts, dtype=np.float64).reshape(shape + (3,))
            except Exception:
                pass  # fall back to pinhole below

        return self.K.deproject(us_arr, vs_arr, zs_arr)

    # convenience for tests / callers that want a rotation-independent depth lookup
    def sample_depth(self, us, vs) -> np.ndarray:
        h, w = self.depth_m.shape[:2]
        ui = np.clip(np.rint(np.asarray(us)), 0, w - 1).astype(np.int32)
        vi = np.clip(np.rint(np.asarray(vs)), 0, h - 1).astype(np.int32)
        return self.depth_m[vi, ui].astype(np.float64)


class RealSenseCamera:
    """Thin wrapper around pyrealsense2 configured for the D405."""

    def __init__(self, width: int = 848, height: int = 480, fps: int = 30, serial: str | None = None):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial = serial
        self.pipeline = None
        self.align = None
        self.profile = None
        self.depth_scale = 0.0001
        self.device_name = "RealSense"
        self.device_serial = ""
        self.firmware = ""
        self.usb_type = ""

    def start(self) -> None:
        try:
            import pyrealsense2 as rs
        except Exception as exc:  # pragma: no cover - dependency error path
            raise CameraError(f"pyrealsense2 is not installed: {exc}") from exc

        ctx = rs.context()
        devices = list(ctx.query_devices())
        if not devices:
            raise CameraError(
                "No Intel RealSense camera found. Plug the D405 into a USB 3 port and close RealSense Viewer."
            )
        chosen = None
        for dev in devices:
            if self.serial is None or dev.get_info(rs.camera_info.serial_number) == str(self.serial):
                chosen = dev
                break
        if chosen is None:
            raise CameraError(f"RealSense camera with serial {self.serial!r} was not found.")

        self.device_name = chosen.get_info(rs.camera_info.name)
        self.device_serial = chosen.get_info(rs.camera_info.serial_number)
        self.firmware = chosen.get_info(rs.camera_info.firmware_version)
        try:
            self.usb_type = chosen.get_info(rs.camera_info.usb_type_descriptor)
        except Exception:
            self.usb_type = "?"

        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.device_serial)
        cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.pipeline = rs.pipeline()
        try:
            self.profile = self.pipeline.start(cfg)
        except Exception as exc:
            self.pipeline = None
            raise CameraError(
                f"Could not start the D405 streams at {self.width}x{self.height}@{self.fps}: {exc}\n"
                "Is RealSense Viewer or another app using the camera?"
            ) from exc

        self.align = rs.align(rs.stream.color)
        try:
            self.depth_scale = float(self.profile.get_device().first_depth_sensor().get_depth_scale())
        except Exception:
            self.depth_scale = 0.0001

    def grab(self, rotation: int = 0, timeout_ms: int = 5000) -> CameraFrame:
        if self.pipeline is None:
            raise CameraError("Camera has not been started.")
        try:
            frames = self.pipeline.wait_for_frames(int(timeout_ms))
            frames = self.align.process(frames)
        except Exception as exc:
            raise CameraError(f"Failed to read aligned frames from the D405: {exc}") from exc
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise CameraError("D405 returned an incomplete frameset.")

        raw_color = np.asanyarray(color_frame.get_data()).copy()  # BGR uint8
        raw_depth = np.asanyarray(depth_frame.get_data())
        try:
            scale = float(depth_frame.get_units())
            if not np.isfinite(scale) or scale <= 0:
                scale = self.depth_scale
        except Exception:
            scale = self.depth_scale
        # D405 reports 0.0001 m per raw count; multiply explicitly instead of assuming millimetres.
        raw_depth_m = raw_depth.astype(np.float32) * np.float32(scale)
        orig_intr = color_frame.get_profile().as_video_stream_profile().get_intrinsics()

        rot = normalize_rotation(rotation)
        h, w = raw_color.shape[:2]
        color = rotate_image(raw_color, rot)
        depth = rotate_image(raw_depth_m, rot)
        K = upright_intrinsics(orig_intr, rot, w, h)
        return CameraFrame(
            color=np.ascontiguousarray(color),
            depth_m=np.ascontiguousarray(depth),
            K=K,
            rotation=rot,
            raw_color=raw_color,
            depth_scale=scale,
            timestamp=time.time(),
            original_intrinsics=orig_intr,
            original_width=w,
            original_height=h,
        )

    def close(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None

    def info(self) -> dict:
        return {
            "name": self.device_name,
            "serial": self.device_serial,
            "firmware": self.firmware,
            "usb": self.usb_type,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "depth_scale_m": self.depth_scale,
        }
