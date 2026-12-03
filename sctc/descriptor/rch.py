"""Rank-conditioned harmonic (RCH) moments.

For an anchor minutia i with position p_i, direction theta_i and quality q_i,
each neighbour j contributes 24 complex harmonic channels

    phi_cmn(z, beta) = exp(-(|z|/R - c)^2 / (2 sigma_r^2)) exp(i(m alpha(z) + n beta)),

with z the neighbour's offset in the anchor frame, alpha(z) its polar angle and
beta = theta_j - theta_i.  The hard descriptor sums the channels of the
k nearest neighbours within radius R.  RCH replaces it by its exact
expectation under a shared-anchor displacement law,

    M_icmn = sum_j sqrt(q_i q_j) E[ I_ij phi_cmn(Z_ij, beta_ij) ],
    Z_ij = u_ij + D_j - A,   A, D_j iid uniform on {(0,0), (+-s,0), (0,+-s)},

where I_ij indicates that j is among the k nearest neighbours of the
displaced anchor (ties by index) and lies within R.  Given the anchor state
and the target state, the other neighbours precede the target independently,
so the number of predecessors is Poisson--binomial and
P[I_ij = 1 | states] = P[N < k] is evaluated exactly by the conditional
recursion (Bernecker et al.; paper Theorem 1).  ``s = 0`` gives the hard
descriptor.  Each row is the 48 real coordinates (real, imaginary
interleaved) normalised to unit length.
"""
from __future__ import annotations

import math

import numpy as np

from sctc.config import DESCRIPTOR
from sctc.types import wrap_angle


def normalise_rows(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 1e-12)


def atoms(radius: float) -> np.ndarray:
    """The five displacement atoms of radius s (one atom at the origin when s = 0)."""
    if radius < 0 or not math.isfinite(radius):
        raise ValueError("atom radius must be finite and non-negative")
    if radius == 0:
        return np.zeros((1, 2))
    return radius * np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])


def displacement_sigma(radius: float) -> float:
    """Per-axis standard deviation of one atom draw: sqrt(2 s^2 / 5)."""
    return math.sqrt(2.0 * radius ** 2 / 5.0)


def rank_feature_expectation(distances, features, anchor_prob, neighbor_prob, k, radius):
    """Exact E[sum_j I_j phi_j] over independent finite anchor and neighbour states.

    ``distances[a, j, t]`` is the distance of neighbour j in state t from the
    anchor in state a; ``features[a, j, t, :]`` its channels.  Returns the
    joint expectation (summed over neighbours) and the conditional inclusion
    probabilities P[I_j = 1 | anchor a, neighbour state t].
    """
    d = np.asarray(distances, float)
    f = np.asarray(features, complex)
    ap = np.asarray(anchor_prob, float)
    npb = np.asarray(neighbor_prob, float)
    if d.ndim != 3 or f.ndim != 4 or f.shape[:3] != d.shape:
        raise ValueError("aligned distance and feature state arrays required")
    na, n, ns = d.shape
    if min(na, n, ns) == 0 or ap.shape != (na,) or npb.shape != (n, ns):
        raise ValueError("nonempty states and aligned probability arrays required")
    if type(k) is not int or k < 1 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("positive k and finite radius required")
    if not np.isfinite(d).all() or (d < 0).any() or not np.isfinite(f).all():
        raise ValueError("finite nonnegative distances and finite features required")
    if not np.isfinite(ap).all() or not np.isfinite(npb).all() or (ap < 0).any() or (npb < 0).any():
        raise ValueError("finite nonnegative probabilities required")
    if abs(ap.sum() - 1) > 1e-12 or np.max(np.abs(npb.sum(axis=1) - 1)) > 1e-12:
        raise ValueError("state probabilities must sum to one")
    k = min(k, n)
    inclusion = np.zeros_like(d)
    # Every (anchor state, target neighbour, target state) with distance <= radius is one independent recursion;
    # all of them advance together over the other neighbours in index order (Theorem 1).
    flat = d.reshape(na, n * ns)
    anchor_index, active = np.nonzero(flat <= radius)
    if len(active):
        targets = flat[anchor_index, active]
        owners = active // ns
        coefficient = np.zeros((len(active), k))
        coefficient[:, 0] = 1.0
        for other in range(n):
            competitor = d[anchor_index, other]                     # (targets, ns)
            preceding = (competitor < targets[:, None]) | (competitor == targets[:, None]) & (other < owners[:, None])
            probability = preceding @ npb[other]
            probability[owners == other] = 0.0
            old = coefficient.copy()
            coefficient *= 1 - probability[:, None]
            coefficient[:, 1:] += old[:, :-1] * probability[:, None]
        inclusion.reshape(na, n * ns)[anchor_index, active] = coefficient.sum(axis=1)
    state_weight = ap[:, None, None] * npb[None, :, :]
    joint_by_neighbor = np.sum((state_weight * inclusion)[:, :, :, None] * f, axis=(0, 2))
    return dict(joint=joint_by_neighbor.sum(axis=0), conditional_inclusion=inclusion)


def channels(distance, alpha, beta, weight):
    """Stack of the 24 complex channels phi_cmn (last axis)."""
    out = []
    for center in DESCRIPTOR.radial_centers:
        radial = np.exp(-0.5 * ((distance / DESCRIPTOR.neighborhood_radius - center) / DESCRIPTOR.radial_sigma) ** 2)
        for m in DESCRIPTOR.angular_harmonics:
            for n in DESCRIPTOR.orientation_harmonics:
                out.append(weight * radial * np.exp(1j * (m * alpha + n * beta)))
    return np.stack(out, axis=-1)


def minutia_moments(points, angles, quality, *, atom_radius: float = DESCRIPTOR.atom_radius,
                    anchors=None) -> np.ndarray:
    """Unit-normalised 48-D RCH rows with each listed minutia as anchor (all by default)."""
    p = np.asarray(points, float)
    a = np.asarray(angles, float)
    q = np.asarray(quality, float)
    if p.ndim != 2 or p.shape[1] != 2 or a.shape != (len(p),) or q.shape != a.shape:
        raise ValueError("aligned points, angles and qualities required")
    if not all(np.isfinite(x).all() for x in (p, a, q)) or (q < 0).any() or (q > 1).any():
        raise ValueError("finite inputs and qualities in [0,1] required")
    rows = np.arange(len(p)) if anchors is None else np.asarray(anchors, dtype=np.intp)
    states = atoms(atom_radius)
    probability = np.full(len(states), 1.0 / len(states))
    output = np.zeros((len(rows), DESCRIPTOR.geometry_dim))
    displacement = states[None, None, :, :] - states[:, None, None, :]
    reach = DESCRIPTOR.neighborhood_radius + 2 * np.max(np.linalg.norm(states, axis=1))
    for row, i in enumerate(rows):
        delta = p - p[i]
        possible = np.linalg.norm(delta, axis=1) <= reach
        possible[i] = False
        idx = np.flatnonzero(possible)
        if not len(idx):
            continue
        c, s = np.cos(a[i]), np.sin(a[i])
        rotation = np.array([[c, -s], [s, c]])
        local = delta[idx] @ rotation
        z = local[None, :, None, :] + displacement
        distance = np.linalg.norm(delta[idx][None, :, None, :] + displacement @ rotation.T, axis=-1)
        alpha = np.arctan2(z[..., 1], z[..., 0])
        beta = wrap_angle(a[idx] - a[i])[None, :, None]
        weight = np.sqrt(q[i] * q[idx])[None, :, None]
        result = rank_feature_expectation(distance, channels(distance, alpha, beta, weight), probability,
                                          np.tile(probability, (len(idx), 1)), DESCRIPTOR.neighborhood_k,
                                          DESCRIPTOR.neighborhood_radius)
        output[row] = np.stack([result["joint"].real, result["joint"].imag], axis=-1).ravel()
    return normalise_rows(output)
