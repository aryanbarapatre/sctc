"""Descriptor-blind pairing and the ranked pose list.

Blind pairing (Eq. P1).  After the pose T is fixed, reference anchors are paired
with probe minutiae by position and direction only:

    cost(e, j) = 0.45 * (p_ej / 20)^2 / 2 + 0.25 * (o_ej / 30 deg)^2 / 2,
    feasible iff p_ej <= 20 px and o_ej <= 30 deg, unmatched cost 0.92,

with p_ej = |p_e - T(x_j)| and o_ej the wrapped direction difference, solved by
the Hungarian algorithm with unmatched states.  No descriptor, quality or
type enters, so the reading location does not depend on descriptor similarity
to the enrolled values.

Pose list.  The matcher's refined hypotheses sorted by score; a hypothesis
within 10 px and 10 degrees of a better one is dropped.
"""
from __future__ import annotations

import numpy as np

from sctc.config import MATCHER
from sctc.matching.assignment import assign_with_unmatched
from sctc.types import RigidTransform, wrap_angle


def blind_pairs(anchor_points, anchor_angles, probe_points, probe_angles, transform: RigidTransform) -> np.ndarray:
    """Eq. (P1): (anchor index, probe index) pairs under ``transform`` (probe -> reference)."""
    ap = np.asarray(anchor_points, float).reshape(-1, 2)
    at = np.asarray(anchor_angles, float).reshape(-1)
    if not len(ap) or not len(probe_points):
        return np.empty((0, 2), dtype=int)
    moved = transform.apply_points(probe_points)
    turned = transform.apply_angles(probe_angles)
    position = np.linalg.norm(ap[:, None, :] - moved[None, :, :], axis=2)
    orientation = np.abs(np.asarray(wrap_angle(at[:, None] - turned[None, :]), dtype=float))
    cost = MATCHER.position_cost_weight * 0.5 * (position / MATCHER.position_gate) ** 2 \
        + MATCHER.orientation_cost_weight * 0.5 * (orientation / MATCHER.orientation_gate) ** 2
    feasible = (position <= MATCHER.position_gate) & (orientation <= MATCHER.orientation_gate)
    return assign_with_unmatched(np.where(feasible, cost, 1000000.0), MATCHER.unmatched_cost)


def pose_list(hypotheses, limit: int) -> list:
    """Distinct refined hypotheses, best score first (ties keep the matcher's order)."""
    ordered = sorted(enumerate(hypotheses), key=lambda x: (-x[1].score, x[0]))
    kept = []
    for _, h in ordered:
        if any(abs(float(wrap_angle(h.transform.rotation - k.transform.rotation))) < MATCHER.hypothesis_rotation_nms
               and float(np.linalg.norm(h.transform.translation - k.transform.translation))
               < MATCHER.hypothesis_translation_nms for k in kept):
            continue
        kept.append(h)
        if len(kept) >= limit:
            break
    return kept
