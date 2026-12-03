"""Seventeen deterministic synthetic views of one impression and the view envelope.

View 0 is the impression itself.  The other sixteen apply fixed-seed
perturbations to the minutia set:

* four quality-weighted deletions, P[delete j] = 0.04 + 0.28 (1 - q_j);
* four quality-weighted jitters, position N(0, (3 (1.1 - q_j))^2) in the
  minutia frame and direction N(0, (8 deg (1.1 - q_j))^2);
* four directional overlap masks keeping the 70% of minutiae with the
  smallest projection on axes at 0, 90, 180 and 270 degrees from the
  direction of the best-quality minutia;
* four 4% area-preserving strains about the quality-weighted centroid.

Every view recomputes each anchor's RCH moment on that view's active set (the
anchor itself is always kept).  The envelope is the componentwise linear 10th
and 90th percentile over the 17 views; it is used only to rank enrollment
bits and never alters the matching score.
"""
from __future__ import annotations

import numpy as np

from sctc.config import DESCRIPTOR, VIEWS
from sctc.descriptor.rch import minutia_moments
from sctc.types import Template

VIEW_COUNT = 17


def _canonical_axis(angles: np.ndarray, quality: np.ndarray) -> float:
    if len(angles) == 0:
        return 0.0
    anchor = min(range(len(angles)), key=lambda index: (-quality[index], index))
    return float(angles[anchor])


def _transform_angles(angles: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    direction = np.column_stack([np.cos(angles), np.sin(angles)]) @ matrix.T
    return np.mod(np.arctan2(direction[:, 1], direction[:, 0]), 2.0 * np.pi)


def view_members(points: np.ndarray, angles: np.ndarray, quality: np.ndarray):
    """``(name, points, angles, active)`` for the 17 views."""
    n = len(points)
    everyone = np.ones(n, dtype=bool)
    members = [("identity", points, angles, everyone)]
    deletion = VIEWS.deletion_probability_floor + VIEWS.deletion_probability_quality_weight * (1.0 - quality)
    for index, seed in enumerate(VIEWS.deletion_seeds):
        rng = np.random.default_rng(seed)
        members.append((f"deletion_{index}", points, angles, rng.random(n) >= deletion))
    for index, seed in enumerate(VIEWS.jitter_seeds):
        rng = np.random.default_rng(seed)
        local = rng.normal(size=(n, 2))
        c, s = np.cos(angles), np.sin(angles)
        noise = np.column_stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]])
        weight = 1.1 - quality
        moved = points + VIEWS.jitter_xy_sigma * weight[:, None] * noise
        turned = np.mod(angles + VIEWS.jitter_angle_sigma * weight * rng.normal(size=n), 2.0 * np.pi)
        members.append((f"jitter_{index}", moved, turned, everyone))
    axis = _canonical_axis(angles, quality)
    retain = max(1, int(np.ceil(VIEWS.overlap_fraction * n)))
    center = np.average(points, axis=0, weights=np.maximum(quality, 1e-06)) if n else np.zeros(2)
    for index, direction in enumerate(axis + np.arange(4, dtype=float) * (0.5 * np.pi)):
        unit = np.array([np.cos(direction), np.sin(direction)])
        order = np.argsort((points - center) @ unit, kind="mergesort")
        active = np.zeros(n, dtype=bool)
        active[order[:retain]] = True
        members.append((f"overlap_{index}", points, angles, active))
    m = VIEWS.strain_magnitude
    local_matrices = (np.array([[1.0 + m, 0.0], [0.0, 1.0 - m]]), np.array([[1.0 - m, 0.0], [0.0, 1.0 + m]]),
                      np.array([[1.0, m], [0.0, 1.0]]), np.array([[1.0, -m], [0.0, 1.0]]))
    rotation = np.array([[np.cos(axis), -np.sin(axis)], [np.sin(axis), np.cos(axis)]])
    for index, local_matrix in enumerate(local_matrices):
        matrix = rotation @ local_matrix @ rotation.T
        members.append((f"strain_{index}", (points - center) @ matrix.T + center, _transform_angles(angles, matrix),
                        everyone))
    if len(members) != VIEW_COUNT:
        raise RuntimeError("the view bank must contain exactly 17 members")
    return members


def view_bank(template: Template, *, atom_radius: float = DESCRIPTOR.atom_radius) -> np.ndarray:
    """(17, N, 48) descriptors; view 0 is the template's own descriptor."""
    n = template.count
    members = view_members(template.points, template.angles, template.quality)
    bank = np.zeros((VIEW_COUNT, n, template.dimension))
    bank[0] = template.descriptor
    cache = {(tuple(range(n)), i): template.geometry[i] for i in range(n)}
    for v, (name, points, angles, active) in enumerate(members[1:], 1):
        fixed = name.startswith(("deletion_", "overlap_"))
        groups: dict[tuple[int, ...], list[int]] = {}
        for anchor in range(n):
            keep = active.copy()
            keep[anchor] = True
            groups.setdefault(tuple(int(x) for x in np.flatnonzero(keep)), []).append(anchor)
        for signature, anchors in groups.items():
            indices = np.asarray(signature, int)
            missing = [a for a in anchors if not fixed or (signature, a) not in cache]
            if missing:
                local = [signature.index(a) for a in missing]
                rows = minutia_moments(points[indices], angles[indices], template.quality[indices],
                                       atom_radius=atom_radius, anchors=local)
                for row, anchor in zip(rows, missing):
                    bank[v, anchor] = row
                    if fixed:
                        cache[signature, anchor] = row
            if fixed:
                for anchor in anchors:
                    bank[v, anchor] = cache[signature, anchor]
    return bank


def with_envelope(template: Template, *, atom_radius: float = DESCRIPTOR.atom_radius) -> Template:
    """The template with its 10%/90% view envelope attached."""
    if not template.valid:
        zeros = np.zeros((template.count, template.dimension))
        return Template(template.points, template.angles, template.types, template.quality, template.geometry,
                        template.source_dpi, template.failure_reason, zeros, zeros)
    bank = view_bank(template, atom_radius=atom_radius)
    return Template(template.points, template.angles, template.types, template.quality, template.geometry,
                    template.source_dpi, template.failure_reason,
                    np.quantile(bank, VIEWS.lower_quantile, axis=0, method="linear"),
                    np.quantile(bank, VIEWS.upper_quantile, axis=0, method="linear"))


def overlap_retention(template: Template) -> np.ndarray:
    """Fraction of the four directional overlap masks that keep each minutia."""
    members = view_members(template.points, template.angles, template.quality)
    masks = [active for name, _, _, active in members if name.startswith("overlap_")]
    return np.mean(np.stack(masks).astype(float), axis=0)
