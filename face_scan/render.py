"""OpenCV dashboard rendering for D405 FaceScan (1480 x 900 dark HUD)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import CameraFrame
from .detector import DetectionSnapshot, FaceDetection
from .geometry import Measurement
from .landmarks import HeadPose

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

def _bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


BG = _bgr("#0A101C")
PANEL = _bgr("#101A2C")
PANEL_2 = _bgr("#142137")
PANEL_HI = _bgr("#1A2A44")
BORDER = _bgr("#22334F")
TEXT = _bgr("#EAF2FB")
MUTED = _bgr("#8FA3BD")
DIM = _bgr("#5F7390")
CYAN = _bgr("#22D3EE")
GREEN = _bgr("#34D399")
AMBER = _bgr("#FBBF24")
RED = _bgr("#F87171")
VIOLET = _bgr("#A78BFA")
PINK = _bgr("#F472B6")
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DEPTH_INVALID = _bgr("#0B1424")

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

UI_W, UI_H = 1480, 900

# geometry of the dashboard (portrait frames: 480x848; landscape frames: 848x480)
HEADER_H = 64
PORTRAIT_RECTS = {
    "rgb": (24, 78, 348, 616),
    "depth": (386, 78, 348, 616),
    "cloud": (748, 78, 708, 320),
    "cross": (748, 412, 708, 282),
}
LANDSCAPE_RECTS = {
    "rgb": (24, 78, 616, 336),
    "depth": (24, 426, 616, 268),
    "cloud": (652, 78, 804, 332),
    "cross": (652, 422, 804, 272),
}
RGB_RECT = PORTRAIT_RECTS["rgb"]
DEPTH_RECT = PORTRAIT_RECTS["depth"]
CLOUD_RECT = PORTRAIT_RECTS["cloud"]
CROSS_RECT = PORTRAIT_RECTS["cross"]
CARD_Y, CARD_H, CARD_W, CARD_GAP = 706, 118, 272, 17
CARD_X0 = 24
FOOTER_Y = 838


def layout_rects(frame_width: int, frame_height: int) -> dict[str, tuple[int, int, int, int]]:
    """Pick the portrait or landscape panel layout to suit the current upright frame."""
    return LANDSCAPE_RECTS if frame_width > frame_height else PORTRAIT_RECTS


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------

def _rounded_solid(img, x1, y1, x2, y2, r, color, thickness=-1):
    x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if x2 <= x1 or y2 <= y1:
        return
    if thickness < 0:
        if r <= 0:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            return
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    t = max(1, int(thickness))
    if r <= 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t, cv2.LINE_AA)
        return
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 0, 180, 270, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 0, 270, 360, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 0, 90, 180, color, t, cv2.LINE_AA)


def rounded_rect(img, x1, y1, x2, y2, r, color, thickness=-1, alpha: float = 1.0):
    if alpha >= 0.999 or thickness > 0:
        _rounded_solid(img, x1, y1, x2, y2, r, color, thickness)
        return
    x1i, y1i, x2i, y2i = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    h, w = img.shape[:2]
    xa, ya, xb, yb = max(0, x1i), max(0, y1i), min(w, x2i + 1), min(h, y2i + 1)
    if xb <= xa or yb <= ya:
        return
    roi = img[ya:yb, xa:xb]
    overlay = roi.copy()
    _rounded_solid(overlay, x1i - xa, y1i - ya, x2i - xa, y2i - ya, r, color, -1)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)


def blend_rect(img, x1, y1, x2, y2, color, alpha=0.6, r=0):
    rounded_rect(img, x1, y1, x2, y2, r, color, -1, alpha=alpha)


_ASCII_MAP = str.maketrans(
    {
        "·": "|",
        "•": "|",
        "—": "-",
        "–": "-",
        "°": " deg",
        "±": "+/-",
        "…": "...",
        "→": "->",
        "×": "x",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
    }
)


def _ascii(s: str) -> str:
    """OpenCV Hershey fonts are ASCII-only; transliterate HUD strings for clean rendering."""
    return str(s).translate(_ASCII_MAP).encode("ascii", "replace").decode("ascii")


def text_size(s: str, scale: float, weight: int = 1, font=FONT) -> tuple[int, int]:
    (tw, th), base = cv2.getTextSize(_ascii(s), font, scale, weight)
    return int(tw), int(th + base)


def draw_text(
    img,
    s: str,
    x: float,
    y: float,
    scale: float = 0.5,
    color=TEXT,
    weight: int = 1,
    font=FONT,
    align: str = "left",
    valign: str = "top",
    alpha: float = 1.0,
):
    """Draw text using a left/top anchor convention, with alignment options."""
    if not s:
        return 0.0
    s = _ascii(s)
    (tw, th), base = cv2.getTextSize(s, font, scale, weight)
    if align == "center":
        ox = x - tw / 2.0
    elif align == "right":
        ox = x - tw
    else:
        ox = x
    if valign == "middle":
        # visual block spans [baseline - th, baseline + base]; centre that block on y
        oy = y + (th - base) / 2.0
    elif valign == "bottom":
        oy = y - base
    else:  # top
        oy = y + th
    org = (int(round(ox)), int(round(oy)))
    if alpha >= 0.999:
        cv2.putText(img, s, org, font, scale, color, weight, cv2.LINE_AA)
    else:
        h, w = img.shape[:2]
        x1, y1 = max(0, int(ox) - 2), max(0, int(oy) - th - 2)
        x2, y2 = min(w, int(ox) + tw + 3), min(h, int(oy) + base + 3)
        if x2 <= x1 or y2 <= y1:
            return float(tw)
        roi = img[y1:y2, x1:x2]
        overlay = roi.copy()
        cv2.putText(overlay, s, (org[0] - x1, org[1] - y1), font, scale, color, weight, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)
    return float(tw)


def wrap_text(s: str, max_width: float, scale: float, weight: int = 1, max_lines: int = 2) -> list[str]:
    s = _ascii(s)
    words = s.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        test = cur + " " + w
        if text_size(test, scale, weight)[0] <= max_width:
            cur = test
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if len(lines) < max_lines:
        lines.append(cur)
    elif cur and len(lines) == max_lines:
        # try to make sure nothing was silently dropped
        pass
    # ellipsis on the final line if content was truncated
    total_words = sum(len(line.split()) for line in lines)
    if total_words < len(words):
        last = lines[-1]
        while last and text_size(last + "…", scale, weight)[0] > max_width:
            last = last[:-1]
        lines[-1] = last.rstrip() + "…"
    return lines[:max_lines]


def draw_chip(
    img,
    label: str,
    x: float,
    y: float,
    fg=TEXT,
    bg=PANEL_2,
    scale: float = 0.42,
    pad_x: int = 9,
    pad_y: int = 5,
    anchor: str = "left",
    border=None,
    alpha: float = 0.92,
    dot=None,
    weight: int = 1,
):
    """Draw a rounded pill and return its (x1, y1, x2, y2). anchor: left|right|center."""
    tw, th = text_size(label, scale, weight)
    dot_w = 11 if dot is not None else 0
    w = tw + 2 * pad_x + dot_w
    h = th + 2 * pad_y
    if anchor == "right":
        x1 = x - w
    elif anchor == "center":
        x1 = x - w / 2.0
    else:
        x1 = x
    y1 = y
    x2, y2 = x1 + w, y1 + h
    rounded_rect(img, x1, y1, x2, y2, h / 2, bg, -1, alpha=alpha)
    if border is not None:
        rounded_rect(img, x1, y1, x2, y2, h / 2, border, 1)
    tx = x1 + pad_x
    if dot is not None:
        cxp, cyp = int(x1 + pad_x + 3), int(y1 + h / 2)
        cv2.circle(img, (cxp, cyp), 3, dot, -1, cv2.LINE_AA)
        tx += dot_w
    draw_text(img, label, tx, y1 + (h - th) / 2.0, scale=scale, color=fg, weight=weight)
    return (x1, y1, x2, y2)


def draw_corner_box(img, x1, y1, x2, y2, color, length=20.0, thickness=2, shadow=True):
    x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    L = int(max(8, min(length, (x2 - x1) * 0.35, (y2 - y1) * 0.35)))
    corners = [
        ((x1, y1 + L), (x1, y1), (x1 + L, y1)),
        ((x2 - L, y1), (x2, y1), (x2, y1 + L)),
        ((x2, y2 - L), (x2, y2), (x2 - L, y2)),
        ((x1 + L, y2), (x1, y2), (x1, y2 - L)),
    ]
    for pass_i in range(2 if shadow else 1):
        c = (0, 0, 0) if (shadow and pass_i == 0) else color
        t = thickness + (2 if (shadow and pass_i == 0) else 0)
        for p0, p1, p2 in corners:
            cv2.line(img, p0, p1, c, t, cv2.LINE_AA)
            cv2.line(img, p1, p2, c, t, cv2.LINE_AA)


def draw_polyline_aa(img, pts: np.ndarray, color, closed: bool = False, thickness: int = 2):
    if pts is None or len(pts) < 2:
        return
    p = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [p], closed, color, thickness, cv2.LINE_AA)


def draw_dashed_polyline(img, pts: np.ndarray, color, thickness=1, dash=6.0, gap=5.0, offset=0.0, closed=False):
    if pts is None or len(pts) < 2:
        return
    p = np.asarray(pts, dtype=np.float64)
    if closed:
        p = np.vstack([p, p[0]])
    seg = np.diff(p, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    total = float(lens.sum())
    if total <= 0:
        return
    pos = offset % (dash + gap)
    # collect dash intervals along arc length
    intervals: list[tuple[float, float]] = []
    s = -pos
    while s < total:
        a = max(0.0, s)
        b = min(total, s + dash)
        if b > a:
            intervals.append((a, b))
        s += dash + gap
    cum = np.concatenate([[0.0], np.cumsum(lens)])

    def point_at(dist: float) -> tuple[float, float]:
        i = int(np.searchsorted(cum, dist, side="right") - 1)
        i = max(0, min(i, len(seg) - 1))
        t = (dist - cum[i]) / max(lens[i], 1e-9)
        return (int(round(float(p[i, 0] + seg[i, 0] * t))), int(round(float(p[i, 1] + seg[i, 1] * t))))

    for a, b in intervals:
        cv2.line(img, point_at(a), point_at(b), color, thickness, cv2.LINE_AA)


def draw_arrow(img, p0, p1, color, thickness=2, head=7):
    cv2.arrowedLine(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), color, thickness, cv2.LINE_AA, tipLength=min(0.4, head / max(1.0, math.hypot(p1[0] - p0[0], p1[1] - p0[1]))))


def draw_panel_frame(img, rect, title, right_note="", accent=CYAN, note_color=MUTED):
    x, y, w, h = rect
    rounded_rect(img, x, y, x + w, y + h, 16, PANEL, -1)
    rounded_rect(img, x, y, x + w, y + h, 16, BORDER, 1)
    rounded_rect(img, x + 16, y + 14, x + 20, y + 30, 2, accent, -1)
    draw_text(img, title, x + 28, y + 14, scale=0.48, color=TEXT, weight=1)
    if right_note:
        draw_text(img, right_note, x + w - 16, y + 15, scale=0.40, color=note_color, align="right")
    cv2.line(img, (x + 14, y + 38), (x + w - 14, y + 38), BORDER, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

@dataclass
class DashboardContext:
    frame: CameraFrame
    detection_snapshot: DetectionSnapshot | None
    primary_detection: FaceDetection | None
    detection_fresh: bool
    measurement: Measurement
    smoothed: dict
    display_fps: float
    model_name: str
    runtime_label: str
    mirror: bool = True
    rotation: int = 90
    ring_fraction: float = 0.5
    orbit_deg: float = -18.0
    toast: str = ""
    toast_until: float = 0.0
    now: float = 0.0
    device_info: dict = field(default_factory=dict)
    detections_other: list[FaceDetection] = field(default_factory=list)
    orientation_suggestion: int | None = None
    recording_s: float | None = None
    recording_frames: int = 0
    vlm: dict | None = None


def _fmt(value, digits=1, unit="", dash="—"):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return dash
    return f"{value:.{digits}f}{unit}"


def _mmss(seconds: float | None) -> str:
    if seconds is None:
        return "00:00"
    sec = max(0, int(seconds))
    return f"{sec // 60:02d}:{sec % 60:02d}"


# ---------------------------------------------------------------------------
# RGB panel
# ---------------------------------------------------------------------------

def _fit_content(rect, pad_x=10, top=46, bottom=10):
    x, y, w, h = rect
    return x + pad_x, y + top, w - 2 * pad_x, h - top - bottom


def _render_rgb_panel(img, ctx: DashboardContext):
    m = ctx.measurement
    frame = ctx.frame
    fh0, fw0 = frame.color.shape[:2]
    rect = layout_rects(fw0, fh0)["rgb"]
    fresh = ctx.detection_fresh
    recording = ctx.recording_s is not None
    accent = RED if recording else (CYAN if fresh else AMBER)
    note = f"REC {_mmss(ctx.recording_s)}" if recording else f"rot {ctx.rotation}° CCW"
    draw_panel_frame(img, rect, "RGB  ·  RF-DETR FACE", note, accent=accent, note_color=(RED if recording else MUTED))
    cx, cy, cw, ch = _fit_content(rect)
    fh, fw = frame.color.shape[:2]
    scale = min(cw / fw, ch / fh)
    dw, dh = int(round(fw * scale)), int(round(fh * scale))
    ox = cx + (cw - dw) // 2
    oy = cy + (ch - dh) // 2
    small = cv2.resize(frame.color, (dw, dh), interpolation=cv2.INTER_AREA)
    if ctx.mirror:
        small = cv2.flip(small, 1)
    # subtle image border
    rounded_rect(img, ox - 1, oy - 1, ox + dw, oy + dh, 6, BORDER, 1)
    img[oy : oy + dh, ox : ox + dw] = small
    # rounded mask corners on image corners (cheap visual polish)
    for cxx, cyy, sx, sy in ((ox, oy, 1, 1), (ox + dw - 1, oy, -1, 1), (ox, oy + dh - 1, 1, -1), (ox + dw - 1, oy + dh - 1, -1, -1)):
        cv2.circle(img, (cxx + sx * 4, cyy + sy * 4), 7, PANEL, -1, cv2.LINE_AA)

    def to_pt(p):
        u, v = float(p[0]), float(p[1])
        if ctx.mirror:
            u = fw - 1 - u
        return (ox + u * scale, oy + v * scale)

    # landmark face oval (thin teal outline)
    if m.valid and m.oval_pixels is not None:
        oval = np.array([to_pt(p) for p in m.oval_pixels], dtype=np.float64)
        oval = np.vstack([oval, oval[0]])
        draw_polyline_aa(img, oval, _bgr("#0F766E"), closed=False, thickness=2)
        draw_polyline_aa(img, oval, GREEN, closed=False, thickness=1)

    # RF-DETR detections
    if ctx.primary_detection is not None:
        det = ctx.primary_detection
        p1 = to_pt((det.x1, det.y1))
        p2 = to_pt((det.x2, det.y2))
        bx1, bx2 = sorted((p1[0], p2[0]))
        by1, by2 = sorted((p1[1], p2[1]))
        bx1 = max(ox + 2, bx1)
        bx2 = min(ox + dw - 2, bx2)
        by1 = max(oy + 2, by1)
        by2 = min(oy + dh - 2, by2)
        col = CYAN if fresh else DIM
        draw_corner_box(img, bx1, by1, bx2, by2, col, length=min(22, 0.18 * min(bx2 - bx1, by2 - by1)), thickness=2)
        label = f"RF-DETR · {det.score:.2f}" if fresh else "RF-DETR · stale"
        label_w, _ = text_size(label, 0.40, 1)
        lx = bx1
        ly = by1 - 24 if by1 - 24 > oy + 4 else by1 + 6
        draw_chip(img, label, lx, ly, fg=(BG if fresh else TEXT), bg=(col if fresh else PANEL_2), scale=0.40, pad_x=7, pad_y=4, border=(None if fresh else BORDER))

    # scan ring overlay (amber)
    if m.valid and m.ring_pixels is not None and len(m.ring_pixels) >= 2:
        ring = np.array([to_pt(p) for p in m.ring_pixels], dtype=np.float64)
        draw_polyline_aa(img, ring, (0, 0, 0), closed=False, thickness=5)
        draw_polyline_aa(img, ring, AMBER, closed=False, thickness=3)
        for idx in (0, len(ring) - 1):
            pxp = (int(round(ring[idx, 0])), int(round(ring[idx, 1])))
            cv2.circle(img, pxp, 5, WHITE, -1, cv2.LINE_AA)
            cv2.circle(img, pxp, 3, AMBER, -1, cv2.LINE_AA)
        # small ring tag near left endpoint
        mid = ring[len(ring) // 2]
        tag = "scan ring"
        tw, th = text_size(tag, 0.38, 1)
        tx = float(np.clip(mid[0] - tw / 2 - 8, ox + 4, ox + dw - tw - 20))
        ty = float(np.clip(mid[1] - 28, oy + 4, oy + dh - 26))
        draw_chip(img, tag, tx, ty, fg=AMBER, bg=_bgr("#1B1608"), scale=0.38, pad_x=7, pad_y=3, alpha=0.86, border=_bgr("#5B4815"))

    # distance pill at bottom-left of the RGB image
    if m.valid and m.distance_cm is not None:
        near_good = 0.13 <= m.distance_cm / 100.0 <= 0.62
        draw_chip(img, f"{m.distance_cm:.1f} cm from camera", ox + 10, oy + dh - 34, fg=TEXT, bg=_bgr("#0C1728"), scale=0.42, pad_x=9, pad_y=5, alpha=0.86, border=BORDER, dot=(GREEN if near_good else AMBER))

    # guidance overlays
    if not fresh and ctx.primary_detection is None:
        # no lock yet / reacquiring
        msg_title = "Searching for your face" if ctx.detection_snapshot is None else "Reacquiring face…"
        msg_body = "Sit 15–50 cm from the D405, face the lens, and keep your forehead in frame."
        _draw_message_card(img, ox, oy, dw, dh, msg_title, msg_body, accent=CYAN, alpha=0.72)
    elif m.valid and m.quality == "poor":
        _draw_message_card(img, ox, oy, dw, dh - 44, "Adjust your pose", m.prompt, accent=AMBER, alpha=0.78, compact=True)
    elif (not m.valid) and fresh:
        _draw_message_card(img, ox, oy, dw, dh - 44, "Face detected · scan not ready", m.reason or m.prompt, accent=AMBER, alpha=0.78, compact=True)


def _draw_message_card(img, ox, oy, dw, dh, title, body, accent=CYAN, alpha=0.78, compact=False):
    card_w = min(dw - 24, 292)
    lines = wrap_text(body, card_w - 34, 0.43, max_lines=3)
    line_h = 18
    card_h = 54 + line_h * len(lines) + (8 if compact else 14)
    x1 = ox + (dw - card_w) // 2
    # Portrait: near the top so it clears a centred face. Landscape: near the bottom so it clears the face/upper body.
    y1 = oy + 14 if dh >= dw else oy + max(6, dh - card_h - 12)
    rounded_rect(img, x1, y1, x1 + card_w, y1 + card_h, 12, _bgr("#091221"), -1, alpha=alpha)
    rounded_rect(img, x1, y1, x1 + card_w, y1 + card_h, 12, BORDER, 1)
    rounded_rect(img, x1 + 16, y1 + 16, x1 + 20, y1 + 34, 2, accent, -1)
    draw_text(img, title, x1 + 28, y1 + 14, scale=0.51, color=TEXT)
    for i, line in enumerate(lines):
        draw_text(img, line, x1 + 16, y1 + 42 + i * line_h, scale=0.43, color=MUTED)


# ---------------------------------------------------------------------------
# Depth panel
# ---------------------------------------------------------------------------

def colorize_depth(depth_m: np.ndarray, near: float = 0.15, far: float = 0.80) -> np.ndarray:
    """Near = warm (red/orange), far = cool (blue/purple); invalid = dark panel colour."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.02) & (d < 2.0)
    t = np.clip((d - near) / (far - near), 0.0, 1.0)
    # invert so low (near) values map to the high end of TURBO (red/yellow)
    inv = np.where(valid, 255.0 * (1.0 - t), 0).astype(np.uint8)
    cm = cv2.applyColorMap(inv, cv2.COLORMAP_TURBO)
    cm[~valid] = DEPTH_INVALID
    return cm


def _render_depth_panel(img, ctx: DashboardContext):
    m = ctx.measurement
    frame = ctx.frame
    dh0, dw0 = frame.depth_m.shape[:2]
    rect = layout_rects(dw0, dh0)["depth"]
    draw_panel_frame(img, rect, "DEPTH  ·  ALIGNED TO RGB", "metres", accent=AMBER)
    cx, cy, cw, ch = _fit_content(rect)
    fh, fw = frame.depth_m.shape[:2]
    scale = min(cw / fw, ch / fh)
    dw, dh = int(round(fw * scale)), int(round(fh * scale))
    ox = cx + (cw - dw) // 2
    oy = cy + (ch - dh) // 2
    # Resize depth first, then colourise the small image (much cheaper than colourising the full 848x480 frame).
    small_depth = cv2.resize(frame.depth_m, (dw, dh), interpolation=cv2.INTER_NEAREST)
    small = colorize_depth(small_depth)
    if ctx.mirror:
        small = cv2.flip(small, 1)
    rounded_rect(img, ox - 1, oy - 1, ox + dw, oy + dh, 6, BORDER, 1)
    img[oy : oy + dh, ox : ox + dw] = small
    for cxx, cyy, sx, sy in ((ox, oy, 1, 1), (ox + dw - 1, oy, -1, 1), (ox, oy + dh - 1, 1, -1), (ox + dw - 1, oy + dh - 1, -1, -1)):
        cv2.circle(img, (cxx + sx * 4, cyy + sy * 4), 7, PANEL, -1, cv2.LINE_AA)

    def to_pt(p):
        u, v = float(p[0]), float(p[1])
        if ctx.mirror:
            u = fw - 1 - u
        return (ox + u * scale, oy + v * scale)

    if ctx.primary_detection is not None and ctx.detection_fresh:
        det = ctx.primary_detection
        p1, p2 = to_pt((det.x1, det.y1)), to_pt((det.x2, det.y2))
        bx1, bx2 = sorted((p1[0], p2[0]))
        by1, by2 = sorted((p1[1], p2[1]))
        draw_corner_box(img, max(ox + 2, bx1), max(oy + 2, by1), min(ox + dw - 2, bx2), min(oy + dh - 2, by2), WHITE, length=16, thickness=1)
    if m.valid and m.oval_pixels is not None:
        oval = np.array([to_pt(p) for p in m.oval_pixels], dtype=np.float64)
        oval = np.vstack([oval, oval[0]])
        draw_polyline_aa(img, oval, (0, 0, 0), closed=False, thickness=2)
        draw_polyline_aa(img, oval, (230, 240, 250), closed=False, thickness=1)
    if m.valid and m.ring_pixels is not None and len(m.ring_pixels) >= 2:
        ring = np.array([to_pt(p) for p in m.ring_pixels], dtype=np.float64)
        draw_polyline_aa(img, ring, (0, 0, 0), closed=False, thickness=4)
        draw_polyline_aa(img, ring, AMBER, closed=False, thickness=2)
        for idx in (0, len(ring) - 1):
            cv2.circle(img, tuple(np.rint(ring[idx]).astype(int)), 4, WHITE, -1, cv2.LINE_AA)
    if m.valid and m.center_point_px is not None:
        cp = to_pt(m.center_point_px)
        cxi, cyi = int(round(cp[0])), int(round(cp[1]))
        cv2.circle(img, (cxi, cyi), 9, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (cxi, cyi), 9, WHITE, 1, cv2.LINE_AA)
        cv2.line(img, (cxi - 13, cyi), (cxi - 4, cyi), WHITE, 1, cv2.LINE_AA)
        cv2.line(img, (cxi + 4, cyi), (cxi + 13, cyi), WHITE, 1, cv2.LINE_AA)
        cv2.line(img, (cxi, cyi - 13), (cxi, cyi - 4), WHITE, 1, cv2.LINE_AA)
        cv2.line(img, (cxi, cyi + 4), (cxi, cyi + 13), WHITE, 1, cv2.LINE_AA)
        lbl = f"{m.distance_cm:.1f} cm"
        tw, _ = text_size(lbl, 0.44, 1)
        lx = float(np.clip(cxi + 16, ox + 6, ox + dw - tw - 18))
        ly = float(np.clip(cyi - 12, oy + 6, oy + dh - 28))
        draw_chip(img, lbl, lx, ly, fg=TEXT, bg=_bgr("#0B1627"), scale=0.44, pad_x=8, pad_y=4, alpha=0.9, border=BORDER)

    # colour legend
    lx1, lx2 = ox + 16, ox + dw - 16
    ly2 = oy + dh - 14
    ly1 = ly2 - 34
    blend_rect(img, lx1 - 8, ly1 - 6, lx2 + 8, ly2 + 6, _bgr("#091221"), alpha=0.78, r=9)
    bar_y1, bar_y2 = ly1 + 2, ly1 + 11
    bar_w = lx2 - lx1
    vals = np.linspace(255, 0, bar_w, dtype=np.uint8).reshape(1, -1)
    bar = cv2.applyColorMap(vals, cv2.COLORMAP_TURBO)
    bar = cv2.resize(bar, (bar_w, bar_y2 - bar_y1), interpolation=cv2.INTER_LINEAR)
    img[bar_y1:bar_y2, lx1:lx2] = bar
    draw_text(img, "near", lx1, ly1 - 1, scale=0.35, color=MUTED)
    draw_text(img, "far", lx2, ly1 - 1, scale=0.35, color=MUTED, align="right")
    for t, lab in ((0.0, "15"), (0.25, "30"), (0.56, "50"), (1.0, "80 cm")):
        px = lx1 + int(round(t * (bar_w - 1)))
        draw_text(img, lab, px, bar_y2 + 3, scale=0.34, color=MUTED, align=("left" if t == 0 else ("right" if t == 1 else "center")))


# ---------------------------------------------------------------------------
# 3D RGB-D point cloud
# ---------------------------------------------------------------------------

def _pointcloud_canvas(frame: CameraFrame, m: Measurement, size: tuple[int, int], orbit_deg: float) -> np.ndarray:
    pw, ph = size
    # dark vertical gradient with soft blue radial glow
    yy = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, pw, dtype=np.float32)[None, :]
    glow = np.exp(-(((xx * 0.78) ** 2) + ((yy - 0.46) * 1.45) ** 2) * 2.4)
    canvas = np.empty((ph, pw, 3), dtype=np.uint8)
    canvas[..., 0] = np.clip(28 + 54 * glow + 10 * (1 - yy), 0, 255).astype(np.uint8)  # B
    canvas[..., 1] = np.clip(18 + 34 * glow + 8 * (1 - yy), 0, 255).astype(np.uint8)   # G
    canvas[..., 2] = np.clip(12 + 22 * glow + 6 * (1 - yy), 0, 255).astype(np.uint8)   # R

    depth = frame.depth_m
    color = frame.color
    H, W = depth.shape[:2]
    K = frame.K
    stride = 2 if (H * W) <= (500 * 700) else 3
    sub = depth[::stride, ::stride]
    vi, ui = np.nonzero(np.isfinite(sub) & (sub >= 0.10) & (sub <= 1.0))
    if vi.size < 30:
        return canvas
    z = sub[vi, ui].astype(np.float32)
    u = (ui * stride).astype(np.float32)
    v = (vi * stride).astype(np.float32)
    X = (u - K.cx) / K.fx * z
    Y = (v - K.cy) / K.fy * z
    Z = z

    # centre the patch around the face when available, otherwise the central depth blob
    if m.face_center_px is not None and m.distance_cm is not None:
        cu, cv_ = m.face_center_px
        cz = m.distance_cm / 100.0
        cX = (cu - K.cx) / K.fx * cz
        cY = (cv_ - K.cy) / K.fy * cz
        cZ = cz
    else:
        cu, cv_ = W * 0.5, H * 0.5
        patch = depth[int(cv_ - 40) : int(cv_ + 40), int(cu - 40) : int(cu + 40)]
        vals = patch[(patch >= 0.15) & (patch <= 0.8)]
        cz = float(np.median(vals)) if vals.size > 20 else 0.4
        cX = (cu - K.cx) / K.fx * cz
        cY = (cv_ - K.cy) / K.fy * cz
        cZ = cz

    xr0, yr0, zr0 = X - cX, Y - cY, Z - cZ
    sel = (np.abs(xr0) < 0.48) & (np.abs(yr0) < 0.40) & (zr0 > -0.25) & (zr0 < 0.22)
    if int(sel.sum()) < 100:
        sel = np.ones_like(sel, dtype=bool)
    xr0, yr0, zr0 = xr0[sel], yr0[sel], zr0[sel]
    cols = color[vi[sel] * stride, ui[sel] * stride].astype(np.float32)

    yaw = math.radians(float(orbit_deg))
    pitch = math.radians(7.0)
    cyw, syw = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    X1 = cyw * xr0 + syw * zr0
    Z1 = -syw * xr0 + cyw * zr0
    Y2 = cp * yr0 - sp * Z1
    Z2 = sp * yr0 + cp * Z1

    x_lo, x_hi = np.percentile(X1, [0.5, 99.5])
    y_lo, y_hi = np.percentile(Y2, [0.5, 99.5])
    span_x = float(x_hi - x_lo)
    span_y = float(y_hi - y_lo)
    scale = min((ph * 0.88) / max(span_y, 0.12), (pw * 0.64) / max(span_x, 0.12))
    scale = float(np.clip(scale, 120.0, 720.0))
    midx = 0.5 * float(x_hi + x_lo)
    midy = 0.5 * float(y_hi + y_lo)
    px = pw * 0.5 + (X1 - midx) * scale
    py = ph * 0.5 + (Y2 - midy) * scale
    ix = np.rint(px).astype(np.int32)
    iy = np.rint(py).astype(np.int32)
    zc = Z2.astype(np.float32)

    # brighten colours a touch for the dark HUD
    cols = np.clip(cols * 1.12 + 10.0, 0, 255).astype(np.uint8)
    # Painter's algorithm: draw far points first, nearest last (fast, no per-pixel z-buffer needed).
    order = np.argsort(-zc, kind="stable")
    ix = ix[order]
    iy = iy[order]
    cols = cols[order]
    for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        jx = ix + ox
        jy = iy + oy
        ok = (jx >= 0) & (jx < pw) & (jy >= 0) & (jy < ph)
        canvas[jy[ok], jx[ok]] = cols[ok]
    return canvas


def _draw_vlm_card(img, x, y, w, h, vlm: dict, now: float):
    status = str(vlm.get("status") or "idle")
    kind = str(vlm.get("kind") or "image")
    busy = status in ("queued", "downloading", "loading", "thinking")
    border = AMBER if busy else (RED if status == "error" else BORDER)
    rounded_rect(img, x, y, x + w - 1, y + h - 1, 12, _bgr("#0C1829"), -1)
    rounded_rect(img, x, y, x + w - 1, y + h - 1, 12, border, 1)
    rounded_rect(img, x + 12, y + 11, x + 16, y + 25, 2, AMBER, -1)
    draw_text(img, "VLM ASSISTANT", x + 22, y + 10, scale=0.40, color=TEXT)
    model_lbl = "Qwen3-VL-2B INT4"
    draw_text(img, model_lbl, x + w - 12, y + 11, scale=0.34, color=DIM, align="right")
    dots = "." * (1 + int(now * 2.2) % 3)
    cy = y + 31
    # question / clip label
    if kind == "summary":
        q_lines = ["VIDEO CLIP SUMMARY"]
        q_color = VIOLET
        if vlm.get("clip_id"):
            q_lines.append(str(vlm.get("clip_id")))
    else:
        q_lines = wrap_text("Q: " + str(vlm.get("question") or ""), w - 24, 0.37, max_lines=2)
        q_color = CYAN
    for ln in q_lines[:2]:
        draw_text(img, ln, x + 12, cy, scale=0.37 if kind != "summary" else 0.36, color=(q_color if ln.startswith(("Q:", "VIDEO")) else DIM))
        cy += 15
    cv2.line(img, (x + 12, cy + 1), (x + w - 12, cy + 1), _bgr("#1E3049"), 1, cv2.LINE_AA)
    cy += 9

    body_scale = 0.43
    line_h = 17
    max_lines = max(2, int((y + h - 34 - cy) // line_h))
    dl = vlm.get("download") if isinstance(vlm.get("download"), dict) else None
    if status == "downloading" or (status == "loading" and dl):
        dl = dl or {}
        frac = float(dl.get("fraction") or 0.0)
        frac = max(0.0, min(1.0, frac))
        done_mb = float(dl.get("done_mb") or 0.0)
        total_mb = float(dl.get("total_mb") or 0.0)
        draw_text(img, "Downloading VLM weights" + dots, x + 12, cy, scale=body_scale, color=TEXT)
        bar_x1, bar_x2 = x + 12, x + w - 12
        bar_y1, bar_y2 = cy + 25, cy + 34
        rounded_rect(img, bar_x1, bar_y1, bar_x2, bar_y2, 4, _bgr("#1B2B44"), -1)
        fill_x2 = bar_x1 + max(8.0, (bar_x2 - bar_x1) * frac) if frac > 0 else bar_x1 + 4
        rounded_rect(img, bar_x1, bar_y1, min(bar_x2, fill_x2), bar_y2, 4, AMBER, -1)
        if total_mb > 0:
            pct = frac * 100.0
            draw_text(img, f"{done_mb:.0f} / {total_mb:.0f} MB  ({pct:.0f}%)", x + 12, cy + 42, scale=0.42, color=TEXT)
        else:
            draw_text(img, f"{done_mb:.0f} MB downloaded", x + 12, cy + 42, scale=0.42, color=TEXT)
        fname = str(dl.get("file") or "")
        if fname:
            short = fname if len(fname) <= 30 else "…" + fname[-29:]
            draw_text(img, short, x + 12, cy + 64, scale=0.34, color=MUTED)
        note_lines = wrap_text(
            "One-time ~1.8 GB download from Hugging Face; resumes if interrupted. You can keep using the scanner while it downloads.",
            w - 24, 0.36, max_lines=3,
        )
        for i, ln in enumerate(note_lines):
            draw_text(img, ln, x + 12, cy + 84 + i * 15, scale=0.36, color=DIM)
    elif status in ("queued", "loading"):
        txt = ("Warming up the model" if status == "loading" else "Queued") + dots
        draw_text(img, txt, x + 12, cy, scale=body_scale, color=TEXT)
        draw_text(img, "Loading the 1.7 GB INT4 model into memory.", x + 12, cy + 20, scale=0.35, color=DIM)
    elif status == "thinking":
        partial = str(vlm.get("answer") or "").strip()
        if partial:
            lines = wrap_text(partial, w - 24, body_scale, max_lines=max_lines)
            for i, ln in enumerate(lines):
                draw_text(img, ln, x + 12, cy + i * line_h, scale=body_scale, color=TEXT)
        else:
            draw_text(img, "Thinking" + dots, x + 12, cy, scale=body_scale, color=AMBER)
    elif status == "answer":
        ans = str(vlm.get("answer") or "").strip()
        lines = wrap_text(ans, w - 24, body_scale, max_lines=max_lines) if ans else ["(empty answer)"]
        for i, ln in enumerate(lines):
            draw_text(img, ln, x + 12, cy + i * line_h, scale=body_scale, color=TEXT)
    elif status == "error":
        err = str(vlm.get("error") or "VLM error")
        lines = wrap_text(err, w - 24, 0.38, max_lines=max_lines)
        for i, ln in enumerate(lines):
            draw_text(img, ln, x + 12, cy + i * 16, scale=0.38, color=RED)
    # footer status strip
    fy = y + h - 25
    cv2.line(img, (x + 12, fy - 4), (x + w - 12, fy - 4), _bgr("#1E3049"), 1, cv2.LINE_AA)
    if status == "answer":
        info = f"done in {float(vlm.get('elapsed_s') or 0.0):.1f}s"
        if kind == "summary" and vlm.get("frames"):
            info = f"{int(vlm.get('frames'))} frames | {info}"
        info += f" | local {vlm.get('device', 'CPU')}"
        col = GREEN
    elif status == "error":
        info = f"error | local {vlm.get('device', 'CPU')}"
        col = RED
    elif status == "thinking":
        info = "streaming answer..." if vlm.get("answer") else "analyzing frame..."
        col = AMBER
    elif status == "downloading" or (status == "loading" and dl):
        frac = max(0.0, min(1.0, float((dl or {}).get("fraction") or 0.0)))
        info = f"downloading {frac * 100.0:.0f}% | resumable | one-time"
        col = AMBER
    else:
        info = "warming up model on CPU..." if status == "loading" else "queued"
        col = AMBER
    cv2.circle(img, (x + 17, fy + 7), 3, col, -1, cv2.LINE_AA)
    draw_text(img, info, x + 25, fy, scale=0.35, color=MUTED)


def _render_cloud_panel(img, ctx: DashboardContext):
    fh0, fw0 = ctx.frame.color.shape[:2]
    rect = layout_rects(fw0, fh0)["cloud"]
    x, y, w, h = rect
    vlm = ctx.vlm
    vlm_visible = bool(vlm and str(vlm.get("status") or "idle") != "idle")
    card_w = 286
    gap = 10 if vlm_visible else 0
    cloud_w = w - 20 - (card_w + gap if vlm_visible else 0)
    note = "Qwen3-VL-2B INT4 | local" if vlm_visible else "true colour | [A]/[D] orbit | [V] ask VLM"
    draw_panel_frame(img, rect, "3D RGB-D POINT CLOUD", note, accent=(AMBER if vlm_visible else VIOLET))
    canvas = _pointcloud_canvas(ctx.frame, ctx.measurement, (cloud_w, h - 52), ctx.orbit_deg)
    ox, oy = x + 10, y + 46
    img[oy : oy + canvas.shape[0], ox : ox + canvas.shape[1]] = canvas
    # corner ticks / floor baseline for a technical look
    cv2.line(img, (ox + 14, oy + canvas.shape[0] - 12), (ox + 54, oy + canvas.shape[0] - 12), BORDER, 1, cv2.LINE_AA)
    cv2.line(img, (ox + 14, oy + canvas.shape[0] - 12), (ox + 14, oy + canvas.shape[0] - 38), BORDER, 1, cv2.LINE_AA)
    draw_text(img, f"orbit {ctx.orbit_deg:+.0f}°", ox + 64, oy + canvas.shape[0] - 22, scale=0.38, color=MUTED)
    if cloud_w >= 520:
        draw_text(img, "camera frame · metres", ox + canvas.shape[1] - 18, oy + canvas.shape[0] - 22, scale=0.38, color=DIM, align="right")
    if vlm_visible and vlm is not None:
        _draw_vlm_card(img, x + w - 10 - card_w, y + 46, card_w, h - 52, vlm, ctx.now)


# ---------------------------------------------------------------------------
# Cross-section / fit panel
# ---------------------------------------------------------------------------

def _render_cross_panel(img, ctx: DashboardContext):
    fh0, fw0 = ctx.frame.color.shape[:2]
    rect = layout_rects(fw0, fh0)["cross"]
    x, y, w, h = rect
    m = ctx.measurement
    label = "top-down slice"
    if m.valid:
        label = f"{m.scan_level_label} ring · top-down slice"
    draw_panel_frame(img, rect, "SCAN RING  ·  CROSS-SECTION FIT", label, accent=AMBER)
    px0, py0 = x + 18, y + 50
    pw, ph = 390, h - 66
    ix0 = x + 428
    iw = w - 428 - 16

    valid_plot = bool(m.valid and m.fit is not None and m.ring_xz is not None)
    if not valid_plot:
        # placeholder schematic
        panel_cx, panel_cy = px0 + pw * 0.5, py0 + ph * 0.52
        cv2.ellipse(img, (int(panel_cx), int(panel_cy - 10)), (98, 56), 0, 0, 360, BORDER, 1, cv2.LINE_AA)
        draw_dashed_polyline_closed_ellipse(img, panel_cx, panel_cy - 10, 98, 56, DIM, thickness=1)
        draw_camera_icon(img, panel_cx, py0 + ph - 8, MUTED)
        draw_text(img, "WAITING FOR A VALID RING", panel_cx, panel_cy - 8, scale=0.48, color=MUTED, align="center")
        lines = wrap_text(m.prompt or m.reason or "Sit in front of the camera", iw - 16, 0.43, max_lines=4)
        ly = py0 + 8
        for ln in lines:
            draw_text(img, ln, ix0 + 4, ly, scale=0.43, color=AMBER)
            ly += 20
        ly += 8
        if m.reason:
            draw_text(img, "WHY", ix0 + 4, ly, scale=0.38, color=DIM)
            ly += 18
            for ln in wrap_text(m.reason, iw - 16, 0.40, max_lines=3):
                draw_text(img, ln, ix0 + 4, ly, scale=0.40, color=MUTED)
                ly += 18
        return

    fit = m.fit
    a, b = fit.a, fit.b
    ring_xz = m.ring_xz
    # Fit all geometry inside the plot rect, leaving the top row for the legend,
    # room for the width dimension under it, and space for the D405 glyph at the bottom.
    s = min(pw / (2 * a * 1.42), (ph - 96.0) / (2 * b))
    ccx = px0 + pw * 0.47
    ccy = py0 + 48.0 + b * s

    def W2P(xm, zm_rel):
        return (ccx + xm * s, ccy - zm_rel * s)

    # faint grid / axes
    cv2.line(img, (px0 + 4, int(ccy)), (px0 + pw - 4, int(ccy)), BORDER, 1, cv2.LINE_AA)
    cv2.line(img, (int(ccx), py0 + 2), (int(ccx), py0 + ph - 2), BORDER, 1, cv2.LINE_AA)

    # ellipse polygon: x = a cos t, z = b sin t (front is sin < 0 -> lower on screen)
    ts = np.linspace(0, 2 * math.pi, 181)
    ex = a * np.cos(ts)
    ez = b * np.sin(ts)
    ell_pts = np.array([W2P(x, z) for x, z in zip(ex, ez)], dtype=np.float64)

    # translucent fill of the inferred full ring (blend only the ellipse's bounding box, not the whole HUD)
    ell_i = np.rint(ell_pts).astype(np.int32)
    H_img, W_img = img.shape[:2]
    bx1 = int(np.clip(ell_i[:, 0].min() - 2, 0, W_img - 1))
    bx2 = int(np.clip(ell_i[:, 0].max() + 3, 1, W_img))
    by1 = int(np.clip(ell_i[:, 1].min() - 2, 0, H_img - 1))
    by2 = int(np.clip(ell_i[:, 1].max() + 3, 1, H_img))
    if bx2 > bx1 and by2 > by1:
        roi = img[by1:by2, bx1:bx2]
        overlay_roi = roi.copy()
        cv2.fillPoly(overlay_roi, [ell_i - np.array([bx1, by1], dtype=np.int32)], _bgr("#3A2A0C"))
        cv2.addWeighted(overlay_roi, 0.36, roi, 0.64, 0.0, roi)
    # draw full ellipse: back half dashed, front half solid amber
    front_t = np.linspace(math.pi, 2 * math.pi, 101)
    back_t = np.linspace(0.0, math.pi, 101)
    front_pts = np.array([W2P(a * math.cos(t), b * math.sin(t)) for t in front_t], dtype=np.float64)
    back_pts = np.array([W2P(a * math.cos(t), b * math.sin(t)) for t in back_t], dtype=np.float64)
    draw_dashed_polyline(img, back_pts, AMBER, thickness=2, dash=7.0, gap=5.0)
    draw_polyline_aa(img, front_pts, AMBER, closed=False, thickness=3)

    # measured arc points
    meas_pts = np.array([W2P(float(xr), float(zr)) for xr, zr in ring_xz], dtype=np.float64)
    draw_polyline_aa(img, meas_pts, CYAN, closed=False, thickness=2)
    for i in range(0, len(meas_pts), 2):
        cv2.circle(img, (int(round(meas_pts[i, 0])), int(round(meas_pts[i, 1]))), 2, CYAN, -1, cv2.LINE_AA)
    # centre dot
    cc = W2P(0.0, 0.0)
    cv2.circle(img, (int(round(cc[0])), int(round(cc[1]))), 3, AMBER, -1, cv2.LINE_AA)

    # dimension: head width at z_rel=0 from -a to +a, placed above the ellipse
    y_dim = ccy - b * s - 17
    p_l, p_r = W2P(-a, 0), W2P(a, 0)
    x_l, x_r = p_l[0], p_r[0]
    if y_dim > py0 + 14:
        cv2.line(img, (int(x_l), int(y_dim)), (int(x_r), int(y_dim)), MUTED, 1, cv2.LINE_AA)
        for xx_ in (x_l, x_r):
            cv2.line(img, (int(xx_), int(y_dim) - 4), (int(xx_), int(y_dim) + 4), MUTED, 1, cv2.LINE_AA)
        wlbl = f"head width {2 * a * 100:.1f} cm"
        tw, _ = text_size(wlbl, 0.38, 1)
        midx = 0.5 * (x_l + x_r)
        blend_rect(img, midx - tw / 2 - 6, y_dim - 10, midx + tw / 2 + 6, y_dim + 10, PANEL, alpha=0.92, r=5)
        draw_text(img, wlbl, midx, y_dim - 8, scale=0.38, color=TEXT, align="center")

    # dimension: depth on the right of the ellipse
    x_d = ccx + a * s + 16
    p_top, p_bot = W2P(0, b), W2P(0, -b)
    y_t, y_b = p_top[1], p_bot[1]
    if x_d < px0 + pw - 44:
        cv2.line(img, (int(x_d), int(y_t)), (int(x_d), int(y_b)), MUTED, 1, cv2.LINE_AA)
        for yy_ in (y_t, y_b):
            cv2.line(img, (int(x_d) - 4, int(yy_)), (int(x_d) + 4, int(yy_)), MUTED, 1, cv2.LINE_AA)
        dlbl = f"{2 * b * 100:.1f} cm"
        draw_text(img, dlbl, x_d + 7, 0.5 * (y_t + y_b) - 9, scale=0.38, color=MUTED)

    # legend chips inside plot
    lx = px0 + 2
    ly = py0 - 2
    cv2.circle(img, (int(lx + 5), int(ly + 7)), 3, CYAN, -1, cv2.LINE_AA)
    draw_text(img, "measured front arc", lx + 14, ly, scale=0.36, color=CYAN)
    # second legend entry to the right of first
    lx2 = lx + 152
    draw_dashed_polyline(img, np.array([[lx2, ly + 7], [lx2 + 26, ly + 7]], dtype=np.float64), AMBER, thickness=2, dash=5.0, gap=4.0)
    draw_text(img, "inferred ring", lx2 + 32, ly, scale=0.36, color=AMBER)

    # camera at bottom of plot, with a view arrow pointing to the front of the ring
    cam_y = py0 + ph - 14
    front_pt = W2P(0, -b)
    draw_dashed_line_simple(img, (ccx, cam_y - 13), (front_pt[0], min(front_pt[1] + 6, cam_y - 15)), DIM, thickness=1, dash=4, gap=4)
    draw_camera_icon(img, ccx, cam_y, MUTED)

    # right info column
    rows = [
        ("VISIBLE ARC", _fmt(m.visible_arc_cm, 1, " cm"), CYAN, "measured in 3D"),
        ("FULL HEAD WIDTH", _fmt(m.head_width_cm, 1, " cm"), TEXT, "fitted 2a"),
        ("HEAD DEPTH", _fmt(m.head_depth_cm, 1, " cm"), TEXT, "fitted 2b · inferred"),
        ("FIT ERROR", _fmt(m.fit_rmse_mm, 1, " mm"), GREEN if m.fit_rmse_mm is not None and m.fit_rmse_mm <= 3.5 else AMBER, "front arc RMSE"),
    ]
    ry = py0 - 2
    for lab, val, col, sub in rows:
        draw_text(img, lab, ix0, ry, scale=0.37, color=DIM)
        draw_text(img, val, ix0 + iw, ry - 1, scale=0.60, color=col, align="right", font=FONT_BOLD)
        ry += 34
    # pose row
    draw_text(img, "POSE", ix0, ry, scale=0.37, color=DIM)
    if m.yaw_deg is not None and m.pitch_deg is not None:
        pose_txt = f"{abs(m.yaw_deg):.0f}° / {abs(m.pitch_deg):.0f}° / {abs(m.roll_deg or 0.0):.0f}°"
    else:
        pose_txt = "depth-only"
    draw_text(img, f"yaw {pose_txt}" if m.yaw_deg is None else f"{pose_txt}", ix0 + iw, ry, scale=0.46, color=TEXT, align="right")
    ry += 22
    if m.yaw_deg is not None:
        draw_text(img, "yaw / pitch / roll", ix0 + iw, ry, scale=0.34, color=DIM, align="right")
    draw_text(img, "Back half is inferred from one view.", ix0, py0 + ph - 12, scale=0.36, color=DIM)


def draw_dashed_line_simple(img, p0, p1, color, thickness=1, dash=4.0, gap=4.0):
    draw_dashed_polyline(img, np.array([p0, p1], dtype=np.float64), color, thickness=thickness, dash=dash, gap=gap)


def draw_dashed_polyline_closed_ellipse(img, cx, cy, rx, ry, color, thickness=1):
    t = np.linspace(0, 2 * math.pi, 121)
    pts = np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1)
    draw_dashed_polyline(img, pts, color, thickness=thickness, dash=6.0, gap=5.0, closed=True)


def draw_camera_icon(img, cx, cy, color):
    # small top-down camera glyph: body with lens circle and a forward wedge
    x1, y1, x2, y2 = int(cx - 20), int(cy - 11), int(cx + 20), int(cy + 3)
    rounded_rect(img, x1, y1, x2, y2, 4, PANEL_2, -1)
    rounded_rect(img, x1, y1, x2, y2, 4, color, 1)
    cv2.circle(img, (int(cx), int((y1 + y2) / 2)), 4, color, 1, cv2.LINE_AA)
    draw_text(img, "D405", cx, y2 + 4, scale=0.33, color=color, align="center")


# ---------------------------------------------------------------------------
# Header, metric cards, footer
# ---------------------------------------------------------------------------

def _render_header(img, ctx: DashboardContext):
    cv2.rectangle(img, (0, 0), (UI_W, HEADER_H), _bgr("#0C1525"), -1)
    cv2.line(img, (0, HEADER_H), (UI_W, HEADER_H), BORDER, 1, cv2.LINE_AA)
    # brand mark
    rounded_rect(img, 24, 17, 52, 45, 9, CYAN, -1)
    draw_text(img, "D4", 38, 21, scale=0.50, color=BG, align="center", font=FONT_BOLD, weight=1)
    draw_text(img, "D405 FaceScan", 64, 13, scale=0.72, color=TEXT, font=FONT_BOLD)
    draw_text(img, "RF-DETR · RGB-D face circumference · Intel RealSense D405", 64, 41, scale=0.38, color=MUTED)

    # Clickable view controls (orientation correction + auto suggestion + mirror); keys also work.
    controls = header_control_rects(ctx.rotation, ctx.mirror, ctx.orientation_suggestion)
    rot_r = controls["rotate"]
    draw_chip(
        img, controls["rotate_label"], rot_r[0], rot_r[1], fg=TEXT, bg=PANEL_HI, scale=0.42,
        pad_x=10, pad_y=6, anchor="left", border=CYAN, dot=AMBER, alpha=0.96,
    )
    auto_r = controls["auto"]
    has_sug = ctx.orientation_suggestion is not None
    draw_chip(
        img, controls["auto_label"], auto_r[0], auto_r[1], fg=(TEXT if has_sug else MUTED), bg=(_bgr("#2B2210") if has_sug else PANEL_HI), scale=0.42,
        pad_x=10, pad_y=6, anchor="left", border=(AMBER if has_sug else BORDER), dot=(AMBER if has_sug else DIM), alpha=0.96,
    )
    mir_r = controls["mirror"]
    draw_chip(
        img, controls["mirror_label"], mir_r[0], mir_r[1], fg=TEXT, bg=PANEL_HI, scale=0.42,
        pad_x=10, pad_y=6, anchor="left", border=BORDER, dot=(GREEN if ctx.mirror else DIM), alpha=0.96,
    )

    snap = ctx.detection_snapshot
    # (label, fg, bg, border, dot)
    chips: list[tuple[str, tuple, tuple, tuple | None, tuple | None]] = []
    chips.append(("LIVE", GREEN, _bgr("#0C2A22"), GREEN, GREEN))
    if ctx.recording_s is not None:
        chips.append((f"REC {_mmss(ctx.recording_s)}", _bgr("#FECACA"), _bgr("#3B1114"), RED, RED))
    else:
        chips.append((f"view {ctx.display_fps:.0f} fps", TEXT, PANEL_2, BORDER, MUTED))
    if snap is not None and snap.error is None:
        chips.append((f"det {snap.fps:.1f} fps", TEXT, PANEL_2, BORDER, MUTED))
    chips.append((ctx.model_name, CYAN, _bgr("#0C2A35"), None, None))
    chips.append((ctx.runtime_label, TEXT, PANEL_2, BORDER, None))
    cur_right = UI_W - 24
    for label, fg, bgc, border, dot in reversed(chips):
        tw, th = text_size(label, 0.42)
        wch = tw + 20 + (11 if dot is not None else 0)
        x1 = cur_right - wch
        draw_chip(
            img, label, x1, 18, fg=fg, bg=bgc, scale=0.42, pad_x=10, pad_y=6, anchor="left",
            border=border, dot=dot, alpha=0.95,
        )
        cur_right = x1 - 8

    if ctx.toast and ctx.now < ctx.toast_until:
        draw_chip(img, ctx.toast, UI_W * 0.5, 866, fg=BG, bg=GREEN, scale=0.43, pad_x=14, pad_y=6, anchor="center", alpha=0.98, border=None)


def header_control_rects(rotation: int, mirror: bool, suggestion_rotation: int | None = None) -> dict:
    """Hit rectangles for the clickable header controls (dashboard pixel coordinates)."""
    y = 17
    rot_label = "rotate +90°  [R]"
    auto_label = f"apply {int(suggestion_rotation)}°  [O]" if suggestion_rotation is not None else "auto-rotate  [O]"
    mir_label = f"mirror {'on' if mirror else 'off'}  [M]"
    pad_x, pad_y, gap, dot_w = 10, 6, 7, 11
    rw = text_size(rot_label, 0.42)[0] + 2 * pad_x + dot_w
    aw = text_size(auto_label, 0.42)[0] + 2 * pad_x + dot_w
    mw = text_size(mir_label, 0.42)[0] + 2 * pad_x + dot_w
    h = text_size(rot_label, 0.42)[1] + 2 * pad_y
    x_rot = 448
    x_auto = x_rot + rw + gap
    x_mir = x_auto + aw + gap
    return {
        "rotate": (x_rot, y, x_rot + rw, y + h),
        "auto": (x_auto, y, x_auto + aw, y + h),
        "mirror": (x_mir, y, x_mir + mw, y + h),
        "rotate_label": rot_label,
        "auto_label": auto_label,
        "mirror_label": mir_label,
    }


def point_in_rect(x: float, y: float, rect: tuple[float, float, float, float]) -> bool:
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def _render_metric_cards(img, ctx: DashboardContext):
    m = ctx.measurement
    sm = ctx.smoothed
    valid = bool(m.valid)
    count = int(sm.get("count", 0)) if valid else 0
    use_sm = valid and count > 0

    circ = sm.get("circumference_cm") if use_sm else (m.circumference_cm if valid else None)
    dist = m.distance_cm if valid else None
    width = sm.get("face_width_cm") if use_sm else (m.face_width_cm if valid else None)
    outline = (sm.get("outline_cm") if use_sm else None)
    if outline is None and valid:
        outline = m.outline_cm
    std = sm.get("std_cm") if use_sm else None
    stable = bool(use_sm and sm.get("stable"))

    if not valid:
        stab_state, stab_color = "NO LOCK", DIM
    elif stable:
        stab_state, stab_color = "STABLE", GREEN
    elif m.quality == "poor":
        stab_state, stab_color = "ADJUST", RED
    elif count >= 2:
        stab_state, stab_color = "HOLD STILL", CYAN
    else:
        stab_state, stab_color = "ACQUIRING", AMBER

    if not valid:
        stab_sub = m.prompt or "Waiting for a face and depth"
    elif stable:
        stab_sub = f"C spread ±{std:.2f} cm · {count} frame{'s' if count != 1 else ''}"
    elif m.quality in ("ok", "poor"):
        stab_sub = m.prompt
    elif use_sm and std is not None:
        stab_sub = f"C spread ±{std:.2f} cm · {count} frame{'s' if count != 1 else ''}"
    else:
        stab_sub = "Hold still to build a stable median"

    cards = [
        {
            "label": "FACE CIRCUMFERENCE",
            "value": _fmt(circ, 1), "unit": "cm" if circ is not None else "",
            "sub": (f"Median of {count} frames · back inferred" if use_sm and count >= 2 else ("Single-frame estimate · calibrate vs tape" if valid else "Waiting for a valid RGB-D ring")),
            "accent": AMBER, "badge": "EST.",
        },
        {
            "label": "DISTANCE FROM CAMERA",
            "value": _fmt(dist, 1), "unit": "cm" if dist is not None else "",
            "sub": ("Median depth · sweet spot 15–50 cm" if valid else "No depth on face yet"),
            "accent": CYAN,
            "dot": (GREEN if (valid and dist is not None and 15.0 <= dist <= 53.0) else (AMBER if valid else None)),
        },
        {
            "label": "FACE WIDTH · SCAN RING",
            "value": _fmt(width, 1), "unit": "cm" if width is not None else "",
            "sub": ("Measured 3D chord across the arc" if valid else "Ring width appears here"),
            "accent": GREEN,
        },
        {
            "label": "3D FACE OUTLINE",
            "value": _fmt(outline, 1), "unit": "cm" if outline is not None else "",
            "sub": ("Depth-lifted face-oval perimeter" if outline is not None else ("Depth-only ring · mesh unavailable" if valid else "MediaPipe face oval + depth")),
            "accent": VIOLET,
        },
        {
            "label": "SCAN STABILITY",
            "value": stab_state, "unit": "",
            "sub": stab_sub,
            "accent": stab_color, "word_value": True,  # rendered as a status word
        },
    ]

    for i, card in enumerate(cards):
        x = CARD_X0 + i * (CARD_W + CARD_GAP)
        y = CARD_Y
        rounded_rect(img, x, y, x + CARD_W, y + CARD_H, 14, PANEL, -1)
        rounded_rect(img, x, y, x + CARD_W, y + CARD_H, 14, BORDER, 1)
        # accent rail
        rounded_rect(img, x + 16, y + 15, x + 42, y + 19, 2, card["accent"], -1)
        draw_text(img, card["label"], x + 50, y + 9, scale=0.40, color=MUTED)
        if card.get("badge"):
            draw_chip(img, card["badge"], x + CARD_W - 16, y + 10, fg=AMBER, bg=_bgr("#2A210D"), scale=0.34, pad_x=7, pad_y=3, anchor="right", border=_bgr("#5B4815"))
        if card.get("dot") is not None:
            cv2.circle(img, (x + CARD_W - 22, y + 19), 4, card["dot"], -1, cv2.LINE_AA)
        val = card["value"]
        if card.get("word_value"):
            col = card["accent"]
            draw_text(img, val, x + 16, y + 42, scale=0.80, color=col, font=FONT_BOLD)
        else:
            tw = draw_text(img, val, x + 16, y + 36, scale=1.02, color=TEXT, font=FONT_BOLD)
            if card.get("unit") and val != "—":
                draw_text(img, card["unit"], x + 22 + tw, y + 64, scale=0.52, color=MUTED)
                # sub for circumference adds no extra label; consistent layout
        lines = wrap_text(card["sub"], CARD_W - 32, 0.39, max_lines=1)
        draw_text(img, lines[0] if lines else "", x + 16, y + 92, scale=0.39, color=DIM)


def _render_footer(img, ctx: DashboardContext):
    cv2.line(img, (24, FOOTER_Y - 12), (UI_W - 24, FOOTER_Y - 12), BORDER, 1, cv2.LINE_AA)
    keys = [
        ("S", "save"), ("R", "rotate +90"), ("O", "auto-rotate"), ("M", "mirror"),
        ("Space", "record clip"), ("V", "ask VLM"), ("A / D", "orbit"), ("Up / Dn", "ring"), ("Q", "quit"),
    ]
    kscale = 0.37
    x = 24.0
    y = FOOTER_Y + 2
    kh = 23
    for key, desc in keys:
        tw, th = text_size(key, kscale)
        kw = max(tw + 13, 22)
        rounded_rect(img, x, y, x + kw, y + kh, 5, PANEL_2, -1)
        rounded_rect(img, x, y, x + kw, y + kh, 5, BORDER, 1)
        draw_text(img, key, x + kw / 2, y + (kh - text_size(key, kscale)[1]) / 2.0, scale=kscale, color=TEXT, align="center", font=FONT_BOLD)
        x += kw + 6
        dw = draw_text(img, desc, x, y + (kh - text_size(desc, kscale)[1]) / 2.0, scale=kscale, color=MUTED)
        x += dw + 13
    draw_text(
        img,
        "Single-view estimate · calibrate vs tape · not a medical device",
        UI_W - 24, y + 4, scale=0.38, color=DIM, align="right",
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def display_prompt(m: Measurement, smoothed: dict) -> tuple[str, tuple]:
    if not m.valid:
        return m.prompt or "Waiting for a valid scan", MUTED
    if m.quality in ("good", "ok"):
        if smoothed.get("stable"):
            return "Stable — press S to save this scan", GREEN
        if int(smoothed.get("count") or 0) >= 3:
            return "Hold still — building a stable estimate", CYAN
        return m.prompt or "Hold still", AMBER
    return m.prompt or "Adjust your pose", RED


def render_dashboard(ctx: DashboardContext) -> np.ndarray:
    img = np.empty((UI_H, UI_W, 3), dtype=np.uint8)
    img[:] = BG
    _render_header(img, ctx)
    _render_rgb_panel(img, ctx)
    _render_depth_panel(img, ctx)
    _render_cloud_panel(img, ctx)
    _render_cross_panel(img, ctx)
    _render_metric_cards(img, ctx)
    _render_footer(img, ctx)
    return img
