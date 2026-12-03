"""Descriptors at arbitrary anchors and probe coverage.

Anchor operator (Eq. A1).  For an anchor a = (p, theta) in R^2 x S^1 that
need not be a detected minutia, and a minutia set X, D(a; X) is the RCH
moment of ``sctc.descriptor.rch`` computed in the frame of a over the
punctured neighbourhood X \\ B(p, r0) with anchor weight 1:

    M_cmn(a; X) = sum_{j : |x_j - p| > r0} sqrt(q_j) E[ I_j tau_r0(|Z_j|) phi_cmn(Z_j, beta_j) ],
    Z_j = R(theta)^T (x_j - p) + D_j - A,     tau_r0(rho) = 1 - exp(-rho^2 / (2 r0^2)),

with I_j the top-k-within-R inclusion indicator among the punctured
neighbours.  The smooth inner taper tau_r0 removes the jump a neighbour
would otherwise cause when it crosses the inner radius under displacement;
the nominal puncture keeps a minutia sitting on the anchor (the anchor
minutia itself, or a probe minutia found there) out of the ranking.  With
r0 = 0 and the anchor at a minutia, the operator equals the minutia
descriptor except for the anchor-quality factor.

Presence law (Eq. A2; Theorem T1').  If neighbour j is present with
probability q_j independently of everything else, an absent state with
distance beyond R and zero channels is added to its state distribution.  It
never precedes a target and never contributes, so the conditional
Poisson--binomial recursion evaluates the presence-marginalised expectation
exactly at the same cost.

Coverage (Eq. A3).  An anchor is covered by a probe when it lies inside the
convex hull of the probe minutiae and at least ``n_min`` probe minutiae lie
within R of it.
"""
from __future__ import annotations

import numpy as np

from sctc.config import DESCRIPTOR
from sctc.descriptor.rch import atoms, channels, normalise_rows, rank_feature_expectation
from sctc.types import wrap_angle


def anchor_moments(anchor_points, anchor_angles, points, angles, quality, *, r0: float,
                   atom_radius: float = DESCRIPTOR.atom_radius, presence=None) -> np.ndarray:
    """Unit-normalised 48-D RCH rows at each anchor (Eq. A1, optionally A2)."""
    ap = np.asarray(anchor_points, float).reshape(-1, 2)
    at = np.asarray(anchor_angles, float).reshape(-1)
    p = np.asarray(points, float).reshape(-1, 2)
    a = np.asarray(angles, float)
    q = np.asarray(quality, float)
    present = None if presence is None else np.clip(np.asarray(presence, float), 0.0, 1.0)
    states = atoms(atom_radius)
    probability = np.full(len(states), 1.0 / len(states))
    displacement = states[None, None, :, :] - states[:, None, None, :]
    reach = DESCRIPTOR.neighborhood_radius + 2 * np.max(np.linalg.norm(states, axis=1))
    far = 10.0 * DESCRIPTOR.neighborhood_radius + 10.0 * reach
    output = np.zeros((len(ap), DESCRIPTOR.geometry_dim))
    for row in range(len(ap)):
        delta = p - ap[row]
        nominal = np.linalg.norm(delta, axis=1)
        idx = np.flatnonzero((nominal > r0) & (nominal <= reach))
        if not len(idx):
            continue
        c, s = np.cos(at[row]), np.sin(at[row])
        local = delta[idx] @ np.array([[c, -s], [s, c]])
        z = local[None, :, None, :] + displacement
        distance = np.linalg.norm(z, axis=-1)
        alpha = np.arctan2(z[..., 1], z[..., 0])
        beta = wrap_angle(a[idx] - at[row])[None, :, None]
        weight = np.sqrt(q[idx])[None, :, None]
        if r0 > 0:
            weight = weight * (1.0 - np.exp(-distance ** 2 / (2.0 * r0 ** 2)))
        features = channels(distance, alpha, beta, weight)
        neighbor_prob = np.tile(probability, (len(idx), 1))
        if present is not None:
            na, n, ns = distance.shape
            distance = np.concatenate([distance, np.full((na, n, 1), far)], axis=2)
            features = np.concatenate([features, np.zeros((na, n, 1, features.shape[-1]), complex)], axis=2)
            neighbor_prob = np.column_stack([neighbor_prob * present[idx, None], 1.0 - present[idx]])
        result = rank_feature_expectation(distance, features, probability, neighbor_prob,
                                          DESCRIPTOR.neighborhood_k, DESCRIPTOR.neighborhood_radius)
        output[row] = np.stack([result["joint"].real, result["joint"].imag], axis=-1).ravel()
    return normalise_rows(output)


def anchor_descriptors(anchor_points, anchor_angles, points, angles, quality, *, r0: float,
                       atom_radius: float = DESCRIPTOR.atom_radius, presence=None):
    """The descriptor at each anchor (Eq. A1, optionally A2)."""
    return anchor_moments(anchor_points, anchor_angles, points, angles, quality, r0=r0, atom_radius=atom_radius,
                          presence=presence)


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise hull vertices (Andrew's monotone chain)."""
    pts = sorted(map(tuple, np.asarray(points, float)))
    if len(pts) <= 2:
        return np.asarray(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for point in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    for point in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def inside_hull(query: np.ndarray, hull: np.ndarray) -> np.ndarray:
    q = np.asarray(query, float).reshape(-1, 2)
    if len(hull) < 3:
        return np.zeros(len(q), dtype=bool)
    inside = np.ones(len(q), dtype=bool)
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        inside &= (b[0] - a[0]) * (q[:, 1] - a[1]) - (b[1] - a[1]) * (q[:, 0] - a[0]) >= 0
    return inside


def coverage(anchor_points, points, *, n_min: int, radius: float = DESCRIPTOR.neighborhood_radius) -> np.ndarray:
    """Eq. (A3): inside the convex hull of ``points`` and >= n_min of them within ``radius``."""
    ap = np.asarray(anchor_points, float).reshape(-1, 2)
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) < 3:
        return np.zeros(len(ap), dtype=bool)
    counts = (np.linalg.norm(ap[:, None, :] - p[None, :, :], axis=2) <= radius).sum(axis=1)
    return inside_hull(ap, convex_hull(p)) & (counts >= n_min)
