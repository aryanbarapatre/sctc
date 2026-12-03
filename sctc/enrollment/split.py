"""Alignment/coding split and keyed anchors.

Alignment set A (Eq. K1).  Union entries in decreasing predicted survival,
greedily accepted while every accepted entry is at least ``spacing`` px from
the others, until m_A are chosen.  Only A (positions, directions, qualities)
is stored; it serves the pose stage alone.

Coding minutiae.  Every other minutia.  On an enrollment impression these are
the impression's minutiae that are not members of an A-entry; on a probe they
are the probe minutiae left after removing those paired with A under the pose
(Eq. P1).

Keyed anchors (Eq. K2).  A square lattice of pitch 32 px over the bounding box
of the union constellation, restricted to its convex hull; each point is
jittered by U(-8, 8) px per axis and given a direction U(0, 2 pi), all drawn
from an HMAC-SHA-256 stream keyed by K_pair and the record salt.  A different
key gives different anchors, descriptors and bits.
"""
from __future__ import annotations

import hashlib
import hmac

import numpy as np

from sctc.descriptor.anchors import convex_hull, inside_hull

PITCH = 32.0
JITTER = 8.0
SPACING = 24.0
_ANCHOR_DOMAIN = b"SCTC keyed anchors\x00"


def alignment_set(points, pi, m_a: int, spacing: float = SPACING) -> np.ndarray:
    """Indices of the alignment entries (Eq. K1)."""
    order = sorted(range(len(points)), key=lambda i: (-pi[i], i))
    chosen = []
    for i in order:
        if all(np.linalg.norm(points[i] - points[j]) >= spacing for j in chosen):
            chosen.append(i)
        if len(chosen) == m_a:
            break
    return np.array(sorted(chosen), dtype=int)


def _uniforms(pair_key: bytes, salt: bytes, count: int) -> np.ndarray:
    out, counter = bytearray(), 0
    while len(out) < 8 * count:
        out += hmac.new(pair_key, _ANCHOR_DOMAIN + salt + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        counter += 1
    integers = np.frombuffer(bytes(out[:8 * count]), dtype=">u8").astype(np.float64)
    return integers / 2.0 ** 64


def keyed_anchors(points, pair_key: bytes, salt: bytes, pitch: float = PITCH, jitter: float = JITTER):
    """(anchor points, anchor directions) of Eq. (K2)."""
    p = np.asarray(points, float)
    hull = convex_hull(p)
    low, high = p.min(axis=0), p.max(axis=0)
    xs = np.arange(low[0], high[0] + 1e-9, pitch)
    ys = np.arange(low[1], high[1] + 1e-9, pitch)
    lattice = np.array([(x, y) for y in ys for x in xs])
    u = _uniforms(pair_key, salt, 3 * len(lattice)).reshape(-1, 3)
    moved = lattice + (2 * u[:, :2] - 1) * jitter
    keep = inside_hull(moved, hull)
    return moved[keep], (2 * np.pi * u[keep, 2])
