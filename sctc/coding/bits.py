"""Keyed pairwise-comparison bits on 48-dimensional entry descriptors.

A bit compares components a < b of an entry descriptor f through
y_ab = f_a - f_b and a public, population-median threshold tau_ab (Eq. C1):

    B_ab(f) = 1{ f_a - f_b > tau_ab },   tau_ab = median over the population of (f_a - f_b).

Candidates are the first ``pool`` component pairs of a keyed permutation
(``sctc.keys.candidate_order``), excluding the four components that are
identically zero (imaginary parts of the (m, n) = (0, 0) channels).

Envelope reliability (Eq. C2): with the enrolled interval of y_ab,
[L_a - U_b, U_a - L_b], a bit is *stable* when tau_ab lies outside it, and its
normalised margin is

    mu_ab = dist(tau_ab, [L_a - U_b, U_a - L_b]) / ((U_a - L_a) + (U_b - L_b) + epsilon).

Stable candidates are ranked by decreasing mu_ab (ties by keyed rank); bits
0-7 form the entry's first symbol, 8-15 its second, and so on.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from sctc.config import CODE, DESCRIPTOR
from sctc.keys import candidate_order

DIMENSION = DESCRIPTOR.geometry_dim
PAIRS = tuple(combinations(range(DIMENSION), 2))
PAIR_A = np.array([a for a, _ in PAIRS])
PAIR_B = np.array([b for _, b in PAIRS])


def structural_zero_components(radial_centres: int = 4, angular: int = 3, orientation: int = 2) -> tuple[int, ...]:
    """Imaginary parts of the (m, n) = (0, 0) channels: exp(i 0) = 1, so they vanish identically."""
    return tuple(2 * (c * angular * orientation) + 1 for c in range(radial_centres))


STRUCTURAL_ZERO = structural_zero_components()


def candidate_number(a: int, b: int) -> int:
    """Lexicographic index of the pair (a, b), a < b, among all pairs of the descriptor components."""
    return a * (2 * DIMENSION - 1 - a) // 2 + b - a - 1


@dataclass(frozen=True)
class SelectedBit:
    a: int
    b: int
    candidate: int
    value: int
    margin: float


def enrollment_bit(lower: np.ndarray, upper: np.ndarray, a: int, b: int, tau: float) -> int | None:
    """Stable bit from the conservative difference interval, else ``None``."""
    if lower[a] - upper[b] > tau:
        return 1
    if upper[a] - lower[b] < tau:
        return 0
    return None


def stability_margin(lower: np.ndarray, upper: np.ndarray, a: int, b: int, tau: float) -> float:
    """Eq. (C2)."""
    low, high = lower[a] - upper[b], upper[a] - lower[b]
    distance = max(low - tau, tau - high, 0.0)
    width = (upper[a] - lower[a]) + (upper[b] - lower[b])
    return float(distance / (width + CODE.margin_epsilon))


def keyed_pool(pair_key: bytes, salt: bytes, label: str, pool: int = CODE.pool) -> list[tuple[int, int, int]]:
    ordered = candidate_order(pair_key, salt, label, DIMENSION)
    return [p for p in ordered if p[0] not in STRUCTURAL_ZERO and p[1] not in STRUCTURAL_ZERO][:pool]


def entry_bits(lower: np.ndarray, upper: np.ndarray, tau: np.ndarray, pair_key: bytes, salt: bytes, label: str,
               *, capacity: int = CODE.bits_per_symbol * CODE.max_symbols_per_entry,
               pool: int = CODE.pool) -> list[SelectedBit]:
    """Ordered stable bits of one entry (at most ``capacity``)."""
    stable = []
    for rank, (a, b, number) in enumerate(keyed_pool(pair_key, salt, label, pool)):
        t = float(tau[number])
        bit = enrollment_bit(lower, upper, a, b, t)
        if bit is not None:
            stable.append((-stability_margin(lower, upper, a, b, t), rank, (a, b, number), bit))
    stable.sort(key=lambda x: (x[0], x[1]))
    return [SelectedBit(a, b, number, bit, -negative) for negative, _, (a, b, number), bit in stable[:capacity]]


def pack(bits) -> int:
    """MSB-first packing of eight bits into one GF(2^8) symbol."""
    value = 0
    for bit in bits:
        if bit not in (0, 1):
            raise ValueError("bits must be binary")
        value = (value << 1) | int(bit)
    return value


def unpack(byte: int) -> list[int]:
    return [(byte >> (7 - n)) & 1 for n in range(8)]


def population_median_table(descriptors: np.ndarray) -> np.ndarray:
    """tau_ab for all 1,128 pairs from calibration descriptors (rows of length 48)."""
    x = np.asarray(descriptors, dtype=float)
    if x.ndim != 2 or x.shape[1] != DIMENSION or not len(x):
        raise ValueError("descriptor matrix of shape (N, 48) required")
    return np.median(x[:, PAIR_A] - x[:, PAIR_B], axis=0)
