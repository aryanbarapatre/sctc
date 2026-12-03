"""One-to-one comparison of a reference template with a probe template.

1. Descriptor distance (Eq. M1): d(i, j) = |g_i - g_j|, the Euclidean distance of the
   unit-normalised RCH descriptors.
2. Candidate pairs: mutual top-``candidate_count`` nearest neighbours in d;
   when fewer than ``min_pose_candidates`` exist, the nearest pairs among the
   ``preferred_minutiae`` best-quality minutiae of each side are added.
3. Pose proposals: every candidate pair (rotation = direction difference,
   translation aligning the two minutiae; weight sqrt(q q') exp(-d^2/2g_d^2)),
   plus edge-pair proposals: directed edges to the 8 nearest neighbours within
   [12, 120] px are compatible when their lengths, anchor-relative angles and
   relative directions agree within the edge gates; each compatible edge pair
   proposes the rotation of the edge directions and the translation of the
   edge midpoints.
4. Proposal support: Gaussian kernel density over (rotation, translation);
   the ``max_hypotheses`` best proposals after non-maximum suppression are
   refined.
5. Refinement (``refine_iterations`` + 1 rounds): gated cost (position,
   direction, descriptor, quality, type) -> partial Hungarian assignment ->
   weighted rigid fit (SVD rotation blended 0.7/0.3 with the circular mean of
   direction differences; weighted-median translation).
6. Score: node term (quality- and type-weighted local affinities, normalised by
   sqrt(sum q_ref sum q_probe)) mixed 0.65/0.35 with an edge-consistency term,
   times min(1, |pairs| / min_correspondences).  The best hypothesis is
   returned; every refined hypothesis is kept in ``hypotheses``.
"""
from __future__ import annotations

import numpy as np

from sctc.config import MATCHER
from sctc.matching.assignment import assign_with_unmatched
from sctc.types import Hypothesis, MatchResult, RigidTransform, Template, wrap_angle

_BLOCKED = 1000000.0


def descriptor_distances(reference: Template, probe: Template) -> np.ndarray:
    """Eq. (M1) for every reference/probe minutia pair."""
    geom = np.sum((reference.geometry[:, None, :] - probe.geometry[None, :, :]) ** 2, axis=2)
    return np.sqrt(np.maximum(geom, 0.0))


def _mutual_candidates(distances: np.ndarray, reference_quality, probe_quality) -> np.ndarray:
    n, m = distances.shape
    if n == 0 or m == 0:
        return np.empty((0, 2), dtype=int)
    a_top = np.argsort(distances, axis=1, kind="mergesort")[:, :min(MATCHER.candidate_count, m)]
    b_top = np.argsort(distances, axis=0, kind="mergesort")[:min(MATCHER.candidate_count, n), :]
    pairs = [(i, int(j)) for i in range(n) for j in a_top[i] if i in b_top[:, j]]
    if len(pairs) < MATCHER.min_pose_candidates:
        from sctc.config import MINUTIA
        qa = np.argsort(reference_quality, kind="mergesort")[::-1][:min(MINUTIA.preferred_minutiae, n)]
        qb = np.argsort(probe_quality, kind="mergesort")[::-1][:min(MINUTIA.preferred_minutiae, m)]
        fallback = sorted(((float(distances[i, j]), int(i), int(j)) for i in qa for j in qb),
                          key=lambda value: (value[0], value[1], value[2]))
        existing = set(pairs)
        for _, i, j in fallback:
            if (i, j) not in existing:
                pairs.append((i, j))
                existing.add((i, j))
            if len(pairs) >= MATCHER.min_pose_candidates:
                break
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def directed_edges(template: Template):
    """(source, target, length, direction, anchor-relative angle, relative direction) of local edges."""
    sources, targets, lengths, directions, anchor_angles, deltas = [], [], [], [], [], []
    for source in range(template.count):
        delta = template.points - template.points[source]
        distance = np.linalg.norm(delta, axis=1)
        neighbors = [int(j) for j in np.argsort(distance, kind="mergesort")
                     if j != source and MATCHER.edge_pose_min_length <= distance[j] <= MATCHER.edge_pose_max_length]
        for target in neighbors[:MATCHER.edge_pose_neighbors]:
            direction = float(np.arctan2(delta[target, 1], delta[target, 0]))
            sources.append(source)
            targets.append(target)
            lengths.append(float(distance[target]))
            directions.append(direction)
            anchor_angles.append(float(wrap_angle(direction - template.angles[source])))
            deltas.append(float(wrap_angle(template.angles[target] - template.angles[source])))
    return (np.asarray(sources, dtype=int), np.asarray(targets, dtype=int), np.asarray(lengths, float),
            np.asarray(directions, float), np.asarray(anchor_angles, float), np.asarray(deltas, float))


def edge_pose_proposals(reference: Template, probe: Template, reference_edges=None, probe_edges=None):
    """Rotations, translations and weights proposed by compatible directed edge pairs."""
    ra, rb, rlen, rdir, ralpha, rbeta = directed_edges(reference) if reference_edges is None else reference_edges
    pa, pb, plen, pdir, palpha, pbeta = directed_edges(probe) if probe_edges is None else probe_edges
    if len(rlen) == 0 or len(plen) == 0:
        return np.empty(0), np.empty((0, 2)), np.empty(0)
    length_delta = np.abs(rlen[:, None] - plen[None, :])
    alpha_delta = np.abs(np.asarray(wrap_angle(ralpha[:, None] - palpha[None, :]), dtype=float))
    beta_delta = np.abs(np.asarray(wrap_angle(rbeta[:, None] - pbeta[None, :]), dtype=float))
    compatible = (length_delta <= MATCHER.edge_pose_length_gate) & (alpha_delta <= MATCHER.edge_pose_angle_gate) \
        & (beta_delta <= MATCHER.edge_pose_orientation_gate)
    left, right = np.where(compatible)
    if len(left) == 0:
        return np.empty(0), np.empty((0, 2)), np.empty(0)
    quality = np.sqrt(reference.quality[ra[left]] * reference.quality[rb[left]]
                      * probe.quality[pa[right]] * probe.quality[pb[right]])
    weights = quality * np.exp(-0.5 * (length_delta[left, right] / MATCHER.edge_pose_length_gate) ** 2
                               - 0.5 * (alpha_delta[left, right] / MATCHER.edge_pose_angle_gate) ** 2
                               - 0.5 * (beta_delta[left, right] / MATCHER.edge_pose_orientation_gate) ** 2)
    order = np.argsort(weights, kind="mergesort")[::-1][:MATCHER.max_edge_pose_proposals]
    left, right, weights = left[order], right[order], weights[order]
    rotations = np.asarray(wrap_angle(rdir[left] - pdir[right]), dtype=float)
    ref_mid = 0.5 * (reference.points[ra[left]] + reference.points[rb[left]])
    probe_mid = 0.5 * (probe.points[pa[right]] + probe.points[pb[right]])
    cosine, sine = np.cos(rotations), np.sin(rotations)
    rotated = np.column_stack([cosine * probe_mid[:, 0] - sine * probe_mid[:, 1],
                               sine * probe_mid[:, 0] + cosine * probe_mid[:, 1]])
    return rotations, ref_mid - rotated, weights


def select_poses(rotations, translations, weights, limit: int) -> list[RigidTransform]:
    """Kernel-density support, then greedy non-maximum suppression; at most ``limit`` poses."""
    if len(rotations) == 0:
        return []
    rotation_delta = np.asarray(wrap_angle(rotations[:, None] - rotations[None, :]), dtype=float)
    translation_delta = np.linalg.norm(translations[:, None, :] - translations[None, :, :], axis=2)
    support = np.exp(-0.5 * (rotation_delta / MATCHER.pose_rotation_sigma) ** 2
                     - 0.5 * (translation_delta / MATCHER.pose_translation_sigma) ** 2)
    scores = support @ weights
    order = sorted(range(len(rotations)), key=lambda i: (-scores[i], float(rotations[i]), float(translations[i, 0]),
                                                         float(translations[i, 1])))
    selected: list[int] = []
    for index in order:
        duplicate = any(abs(float(wrap_angle(rotations[index] - rotations[p]))) < MATCHER.hypothesis_rotation_nms
                        and float(np.linalg.norm(translations[index] - translations[p])) < MATCHER.hypothesis_translation_nms
                        for p in selected)
        if not duplicate:
            selected.append(index)
        if len(selected) >= limit:
            break
    return [RigidTransform(rotation=float(rotations[i]), translation=translations[i]) for i in selected]


def pose_hypotheses(reference: Template, probe: Template, distances: np.ndarray, candidates: np.ndarray):
    """Candidate-pair proposals plus edge-pair proposals -> at most ``max_hypotheses`` poses."""
    if len(candidates):
        rotations = np.asarray(wrap_angle(reference.angles[candidates[:, 0]] - probe.angles[candidates[:, 1]]),
                               dtype=float)
    else:
        rotations = np.empty(0, dtype=float)
    translations = np.zeros((len(rotations), 2), dtype=float)
    for index, ((i, j), rotation) in enumerate(zip(candidates, rotations)):
        translations[index] = reference.points[i] - RigidTransform(rotation=float(rotation)).apply_points(
            probe.points[j:j + 1])[0]
    if len(candidates):
        pair_quality = np.sqrt(reference.quality[candidates[:, 0]] * probe.quality[candidates[:, 1]])
        local = distances[candidates[:, 0], candidates[:, 1]]
    else:
        pair_quality, local = np.empty(0), np.empty(0)
    weights = pair_quality * np.exp(-0.5 * (local / MATCHER.descriptor_gate) ** 2)
    edge_rotations, edge_translations, edge_weights = edge_pose_proposals(reference, probe)
    return select_poses(np.concatenate([rotations, edge_rotations]), np.vstack([translations, edge_translations]),
                        np.concatenate([weights, edge_weights]), MATCHER.max_hypotheses)


def cost_matrix(reference: Template, probe: Template, transform: RigidTransform, distances: np.ndarray):
    """Gated assignment cost of every pair under ``transform`` (Eq. M2)."""
    moved = transform.apply_points(probe.points)
    turned = transform.apply_angles(probe.angles)
    position = np.linalg.norm(reference.points[:, None, :] - moved[None, :, :], axis=2)
    orientation = np.abs(np.asarray(wrap_angle(reference.angles[:, None] - turned[None, :]), dtype=float))
    feasible = (position <= MATCHER.position_gate) & (orientation <= MATCHER.orientation_gate) \
        & (distances <= MATCHER.descriptor_gate)
    quality = np.sqrt(reference.quality[:, None] * probe.quality[None, :])
    known = (reference.types[:, None] > 0) & (probe.types[None, :] > 0)
    mismatch = known & (reference.types[:, None] != probe.types[None, :])
    cost = MATCHER.position_cost_weight * 0.5 * (position / MATCHER.position_gate) ** 2 \
        + MATCHER.orientation_cost_weight * 0.5 * (orientation / MATCHER.orientation_gate) ** 2 \
        + MATCHER.descriptor_cost_weight * 0.5 * (distances / MATCHER.descriptor_gate) ** 2 \
        + MATCHER.quality_cost_weight * (1.0 - quality) + MATCHER.type_cost_weight * mismatch.astype(float)
    return np.where(feasible, cost, _BLOCKED)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="mergesort")
    cutoff = 0.5 * float(weights[order].sum())
    index = int(np.searchsorted(np.cumsum(weights[order]), cutoff, side="left"))
    return float(values[order][min(index, len(values) - 1)])


def refine_transform(reference: Template, probe: Template, pairs: np.ndarray, current: RigidTransform) -> RigidTransform:
    """Robust weighted rigid fit of the paired minutiae (Eq. M3)."""
    if len(pairs) < 2:
        return current
    a = reference.points[pairs[:, 0]]
    b = probe.points[pairs[:, 1]]
    weights = np.sqrt(reference.quality[pairs[:, 0]] * probe.quality[pairs[:, 1]])
    residual = np.linalg.norm(a - current.apply_points(b), axis=1)
    weights = np.maximum(weights * np.minimum(1.0, MATCHER.position_gate / np.maximum(residual, 1e-09)), 1e-06)
    weights /= weights.sum()
    center_a = np.sum(a * weights[:, None], axis=0)
    center_b = np.sum(b * weights[:, None], axis=0)
    covariance = (b - center_b).T @ ((a - center_a) * weights[:, None])
    u, _, vt = np.linalg.svd(covariance)
    rotation_matrix = vt.T @ u.T
    if np.linalg.det(rotation_matrix) < 0:
        vt[-1, :] *= -1
        rotation_matrix = vt.T @ u.T
    point_rotation = float(np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))
    delta = np.asarray(wrap_angle(reference.angles[pairs[:, 0]] - probe.angles[pairs[:, 1]]), dtype=float)
    direction_rotation = float(np.arctan2(np.sum(weights * np.sin(delta)), np.sum(weights * np.cos(delta))))
    rotation = float(np.arctan2(0.7 * np.sin(point_rotation) + 0.3 * np.sin(direction_rotation),
                                0.7 * np.cos(point_rotation) + 0.3 * np.cos(direction_rotation)))
    offsets = a - RigidTransform(rotation=rotation).apply_points(b)
    return RigidTransform(rotation=rotation, translation=np.array([_weighted_median(offsets[:, 0], weights),
                                                                   _weighted_median(offsets[:, 1], weights)]))


def edge_score(reference: Template, probe: Template, pairs: np.ndarray) -> float:
    """Quality-weighted consistency of all edges between paired minutiae (Eq. M4b)."""
    if len(pairs) < 2:
        return 0.0
    left, right = np.triu_indices(len(pairs), k=1)
    ia, ib, ja, jb = pairs[left, 0], pairs[left, 1], pairs[right, 0], pairs[right, 1]
    edge_a = reference.points[ja] - reference.points[ia]
    edge_b = probe.points[jb] - probe.points[ib]
    distance_delta = np.abs(np.linalg.norm(edge_a, axis=1) - np.linalg.norm(edge_b, axis=1))
    alpha_a = np.arctan2(edge_a[:, 1], edge_a[:, 0]) - reference.angles[ia]
    alpha_b = np.arctan2(edge_b[:, 1], edge_b[:, 0]) - probe.angles[ib]
    angle_delta = np.abs(np.asarray(wrap_angle(alpha_a - alpha_b), dtype=float))
    values = np.exp(-0.5 * (distance_delta / MATCHER.edge_distance_sigma) ** 2
                    - 0.5 * (angle_delta / MATCHER.edge_angle_sigma) ** 2)
    weights = np.sqrt(reference.quality[ia] * reference.quality[ja] * probe.quality[ib] * probe.quality[jb])
    total = float(np.sum(weights))
    return 0.0 if total <= 1e-12 else float(np.dot(values, weights) / total)


def score_hypothesis(reference: Template, probe: Template, transform: RigidTransform, pairs: np.ndarray,
                     distances: np.ndarray, reference_weights=None):
    """Similarity in [0, 1] of one refined hypothesis (Eq. M4).

    ``reference_weights`` replaces the reference qualities in the node
    normaliser (used only by the survival-weighted variant of the score).
    """
    if len(pairs) < MATCHER.min_correspondences:
        return 0.0, 0.0, 0.0
    moved = transform.apply_points(probe.points[pairs[:, 1]])
    turned = transform.apply_angles(probe.angles[pairs[:, 1]])
    position = np.linalg.norm(reference.points[pairs[:, 0]] - moved, axis=1)
    orientation = np.abs(np.asarray(wrap_angle(reference.angles[pairs[:, 0]] - turned), dtype=float))
    local_distance = distances[pairs[:, 0], pairs[:, 1]]
    quality = np.sqrt(reference.quality[pairs[:, 0]] * probe.quality[pairs[:, 1]])
    known = (reference.types[pairs[:, 0]] > 0) & (probe.types[pairs[:, 1]] > 0)
    same = reference.types[pairs[:, 0]] == probe.types[pairs[:, 1]]
    type_similarity = np.where(known & ~same, MATCHER.type_mismatch_similarity, 1.0)
    local = np.exp(-0.5 * (position / MATCHER.position_gate) ** 2 - 0.5 * (orientation / MATCHER.orientation_gate) ** 2
                   - 0.5 * (local_distance / MATCHER.descriptor_gate) ** 2)
    if reference_weights is None:
        node_weight = quality
        reference_total = float(reference.quality.sum())
    else:
        rw = np.asarray(reference_weights, float)
        node_weight = np.sqrt(rw[pairs[:, 0]] * probe.quality[pairs[:, 1]])
        reference_total = float(rw.sum())
    denominator = np.sqrt(max(reference_total, 1e-12) * max(float(probe.quality.sum()), 1e-12))
    node = float(np.sum(node_weight * type_similarity * local) / denominator)
    edge = edge_score(reference, probe, pairs)
    coverage = min(1.0, len(pairs) / max(MATCHER.min_correspondences, 1))
    score = coverage * (MATCHER.node_score_weight * node + MATCHER.edge_score_weight * edge)
    return float(np.clip(score, 0.0, 1.0)), node, edge


def refine(reference: Template, probe: Template, start: RigidTransform, distances: np.ndarray):
    """Alternate gated assignment and rigid refinement from ``start``."""
    transform, pairs = start, np.empty((0, 2), dtype=int)
    for _ in range(MATCHER.refine_iterations + 1):
        pairs = assign_with_unmatched(cost_matrix(reference, probe, transform, distances), MATCHER.unmatched_cost)
        if len(pairs) < 2:
            break
        transform = refine_transform(reference, probe, pairs, transform)
    return transform, pairs


def compare(reference: Template, probe: Template, *, reference_weights=None) -> MatchResult:
    """Directional comparison: ``reference`` is left, ``probe`` is right; score in [0, 1]."""
    empty = np.empty((0, 2), dtype=int)
    if not reference.valid or not probe.valid:
        return MatchResult(0.0, empty, failure_reason="ghost_template")
    distances = descriptor_distances(reference, probe)
    candidates = _mutual_candidates(distances, reference.quality, probe.quality)
    starts = pose_hypotheses(reference, probe, distances, candidates)
    if not starts:
        return MatchResult(0.0, empty, candidate_count=len(candidates), failure_reason="no_pose_hypothesis")
    best = None
    hypotheses = []
    for start in starts:
        transform, pairs = refine(reference, probe, start, distances)
        score, node, edge = score_hypothesis(reference, probe, transform, pairs, distances, reference_weights)
        hypothesis = Hypothesis(score, transform, pairs, node, edge)
        hypotheses.append(hypothesis)
        key = (score, len(pairs), node, edge)
        if best is None or key > best[0]:
            best = (key, hypothesis)
    h = best[1]
    failure = None if len(h.correspondences) >= MATCHER.min_correspondences \
        else f"insufficient_correspondences:{len(h.correspondences)}"
    return MatchResult(max(h.score, 0.0), h.correspondences, h.transform, h.node, h.edge, len(candidates), failure,
                       tuple(hypotheses))


def local_affinity(reference: Template, probe: Template, result: MatchResult) -> np.ndarray:
    """Per-correspondence affinity r = exp(-(p/g_p)^2/2 - (a/g_a)^2/2 - (d/g_d)^2/2) x type factor (Eq. M5)."""
    pairs = result.correspondences
    if not len(pairs):
        return np.empty(0)
    i, j = pairs.T
    p = np.linalg.norm(reference.points[i] - result.transform.apply_points(probe.points[j]), axis=1)
    a = np.abs(wrap_angle(reference.angles[i] - result.transform.apply_angles(probe.angles[j])))
    d = descriptor_distances(reference, probe)[i, j]
    mismatch = (reference.types[i] > 0) & (probe.types[j] > 0) & (reference.types[i] != probe.types[j])
    r = np.exp(-0.5 * ((p / MATCHER.position_gate) ** 2 + (a / MATCHER.orientation_gate) ** 2
                       + (d / MATCHER.descriptor_gate) ** 2))
    return r * np.where(mismatch, MATCHER.type_mismatch_similarity, 1.0)
