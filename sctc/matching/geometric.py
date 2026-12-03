"""Descriptor-free pose stage against a small alignment set A.

Proposals (Eq. G1).  Every ordered pair (u, v) of A-minutiae with length in
[12, 300] px is a directed edge with length l, anchor-relative direction
alpha = arg(x_v - x_u) - theta_u and relative direction beta = theta_v - theta_u;
likewise every ordered pair of probe minutiae.  An A-edge and a probe edge are
compatible when |dl| <= 10 px, |d alpha| <= 25 deg and |d beta| <= 25 deg; each
compatible pair proposes the rotation of the edge directions and the
translation aligning the edge midpoints, weighted by
sqrt(q_u q_v q'_u q'_v) exp(-dl^2/2g_l^2 - d alpha^2/2g_a^2 - d beta^2/2g_b^2).
Poses are selected by the kernel density and non-maximum suppression of the
main matcher (``select_poses``).

Refinement and score (Eq. G2).  Each pose alternates blind pairing (Eq. P1)
and the robust rigid fit of the main matcher, twice.  Its score is the
quality-weighted share of A that is paired, times the mean pair affinity
exp(-p^2/2g_p^2 - o^2/2g_o^2).  The pose list is sorted by score.
"""
from __future__ import annotations

import numpy as np

from sctc.config import MATCHER
from sctc.matching.matcher import refine_transform, select_poses
from sctc.matching.pairing import blind_pairs
from sctc.types import Hypothesis, RigidTransform, Template, wrap_angle

MAX_EDGE = 300.0


def all_edges(points: np.ndarray, angles: np.ndarray):
    n = len(points)
    if n < 2:
        return (np.empty(0, int),) * 2 + (np.empty(0),) * 4
    u, v = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    keep = u != v
    u, v = u[keep], v[keep]
    delta = points[v] - points[u]
    length = np.linalg.norm(delta, axis=1)
    ok = (length >= MATCHER.edge_pose_min_length) & (length <= MAX_EDGE)
    u, v, delta, length = u[ok], v[ok], delta[ok], length[ok]
    direction = np.arctan2(delta[:, 1], delta[:, 0])
    return (u, v, length, direction, np.asarray(wrap_angle(direction - angles[u]), float),
            np.asarray(wrap_angle(angles[v] - angles[u]), float))


def geometric_poses(a_points, a_angles, a_quality, probe: Template, limit: int = 8) -> list[Hypothesis]:
    """Ranked, refined poses of ``probe`` against the alignment set (probe -> reference)."""
    ap, at, aq = np.asarray(a_points, float), np.asarray(a_angles, float), np.asarray(a_quality, float)
    ra, rb, rlen, rdir, ralpha, rbeta = all_edges(ap, at)
    pa, pb, plen, pdir, palpha, pbeta = all_edges(probe.points, probe.angles)
    if not len(rlen) or not len(plen):
        return []
    dl = np.abs(rlen[:, None] - plen[None, :])
    da = np.abs(np.asarray(wrap_angle(ralpha[:, None] - palpha[None, :]), float))
    db = np.abs(np.asarray(wrap_angle(rbeta[:, None] - pbeta[None, :]), float))
    left, right = np.where((dl <= MATCHER.edge_pose_length_gate) & (da <= MATCHER.edge_pose_angle_gate)
                           & (db <= MATCHER.edge_pose_orientation_gate))
    if not len(left):
        return []
    weights = np.sqrt(aq[ra[left]] * aq[rb[left]] * probe.quality[pa[right]] * probe.quality[pb[right]]) \
        * np.exp(-0.5 * (dl[left, right] / MATCHER.edge_pose_length_gate) ** 2
                 - 0.5 * (da[left, right] / MATCHER.edge_pose_angle_gate) ** 2
                 - 0.5 * (db[left, right] / MATCHER.edge_pose_orientation_gate) ** 2)
    order = np.argsort(weights, kind="mergesort")[::-1][:4 * MATCHER.max_edge_pose_proposals]
    left, right, weights = left[order], right[order], weights[order]
    rotations = np.asarray(wrap_angle(rdir[left] - pdir[right]), float)
    ref_mid = 0.5 * (ap[ra[left]] + ap[rb[left]])
    probe_mid = 0.5 * (probe.points[pa[right]] + probe.points[pb[right]])
    c, s = np.cos(rotations), np.sin(rotations)
    translations = ref_mid - np.column_stack([c * probe_mid[:, 0] - s * probe_mid[:, 1],
                                              s * probe_mid[:, 0] + c * probe_mid[:, 1]])
    reference = Template(ap, at, np.zeros(len(ap)), aq, np.zeros((len(ap), 48)))
    out = []
    for start in select_poses(rotations, translations, weights, limit):
        transform, pairs = start, np.empty((0, 2), int)
        for _ in range(2):
            pairs = blind_pairs(ap, at, probe.points, probe.angles, transform)
            if len(pairs) < 2:
                break
            transform = refine_transform(reference, probe, pairs, transform)
        pairs = blind_pairs(ap, at, probe.points, probe.angles, transform)
        if len(pairs):
            p = np.linalg.norm(ap[pairs[:, 0]] - transform.apply_points(probe.points[pairs[:, 1]]), axis=1)
            o = np.abs(np.asarray(wrap_angle(at[pairs[:, 0]] - transform.apply_angles(probe.angles[pairs[:, 1]])),
                                  float))
            affinity = np.exp(-0.5 * (p / MATCHER.position_gate) ** 2 - 0.5 * (o / MATCHER.orientation_gate) ** 2)
            score = float(aq[pairs[:, 0]].sum() / aq.sum() * affinity.mean())
        else:
            score = 0.0
        out.append(Hypothesis(score, transform, pairs, score, 0.0))
    out.sort(key=lambda h: -h.score)
    return out
