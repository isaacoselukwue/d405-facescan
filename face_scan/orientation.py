"""Suggestive auto-orientation scoring.

A D405 has no IMU, and a face detector alone often still finds a sideways or
upside-down face.  We combine two signals on each of the four 90-degree
candidate rotations:

1. Face-mesh consistency: MediaPipe's landmark mesh should agree closely with
   the RF-DETR face box (high IoU).  On the true upright rotation it traces the
   whole face; on 180-degree-wrong or sideways candidates it latches onto
   partial features and overlaps poorly.
2. Pose uprightness: the eye-line roll and facial pitch from the mesh should be
   small on the upright candidate.

The result is only a *suggestion*; the UI highlights an apply control and the
user decides.  When the signal is weak or close to the current rotation, no
suggestion is made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .detector import FaceDetection, bbox_iou, pick_primary
from .landmarks import LandmarkResult, pose_from_landmarks

CANDIDATE_ROTATIONS = (0, 90, 180, 270)


@dataclass
class OrientationSuggestion:
    rotation: int
    score: float
    scores: dict[int, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def score_orientation_candidate(
    detections: list[FaceDetection] | None,
    landmarks: list[LandmarkResult] | None,
) -> float:
    """Score how plausible it is that this rotated view is the upright one."""
    primary = pick_primary(detections)
    if primary is None:
        return 0.0
    if not landmarks:
        return 0.0
    best_mesh = 0.0
    for lm in landmarks:
        iou = bbox_iou(lm.bbox, primary.bbox)
        if iou < 0.20:
            continue
        pose = pose_from_landmarks(lm)
        roll = abs(float(pose.roll_deg or 0.0))
        pitch = abs(float(pose.pitch_deg or 0.0))
        yaw = abs(float(pose.yaw_deg or 0.0))
        # Upright candidate: small roll and pitch. Yaw is tolerated (a person may look aside).
        yaw_pen = max(0.0, yaw - 15.0) / 25.0
        frontality = math.exp(-0.5 * ((roll / 20.0) ** 2 + (pitch / 28.0) ** 2 + yaw_pen ** 2))
        full_face_bonus = 0.12 * max(0.0, min(1.0, (iou - 0.62) / 0.30))
        mesh_score = iou * (0.30 + 0.70 * frontality) + full_face_bonus
        best_mesh = max(best_mesh, mesh_score)
    if best_mesh <= 0.0:
        return 0.0
    return float(min(1.0, best_mesh + 0.05 * float(primary.score)))


def choose_orientation_suggestion(
    detections_by_rotation: dict[int, list[FaceDetection]],
    landmarks_by_rotation: dict[int, list[LandmarkResult]],
    current_rotation: int,
    min_score: float = 0.65,
    min_margin: float = 0.18,
    min_runnerup_margin: float = 0.10,
) -> OrientationSuggestion | None:
    """Return a suggested upright rotation, or None if the current view is fine / ambiguous.

    Conservative by design: the best candidate must be strong (>= 0.65), beat the
    current view decisively (>= 0.18), and also beat the best *other* non-current
    candidate (>= 0.10) so that two ambiguous orientations never trigger a flip.
    """
    current_rotation = int(current_rotation) % 360
    scores: dict[int, float] = {}
    for rot in CANDIDATE_ROTATIONS:
        scores[rot] = score_orientation_candidate(
            detections_by_rotation.get(rot, []), landmarks_by_rotation.get(rot, [])
        )
    best_rot = max(scores, key=lambda r: scores[r])
    best_score = scores[best_rot]
    current_score = scores.get(current_rotation, 0.0)
    if best_rot == current_rotation:
        return None
    if best_score < min_score:
        return None
    if best_score - current_score < min_margin:
        return None
    other_scores = [s for r, s in scores.items() if r not in (best_rot, current_rotation)]
    runner_up = max(other_scores) if other_scores else 0.0
    if best_score - runner_up < min_runnerup_margin:
        return None
    return OrientationSuggestion(
        rotation=int(best_rot),
        score=float(best_score),
        scores=scores,
        reasons=[
            f"mesh/box agreement + upright pose score {best_score:.2f} vs current {current_score:.2f}, "
            f"next alternative {runner_up:.2f}"
        ],
    )
