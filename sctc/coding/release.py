"""Ternary release calculus and the predicted release probability.

Symbol p contributes Y_p = +1 when read and correct, 0 when erased and -1
when read and wrong.  For a shortened [n, k] Reed--Solomon code with s
erasures and e errors, unique decoding succeeds iff 2e + s <= n - k; with c
correct symbols n - s = c + e, so (Lemma 1)

    decodable  <=>  S = sum_p Y_p = c - e >= k.                              (Eq. R1)

Entry e carries b_e symbols and survives with probability pi_e.  Given
survival, each of its symbols is erased with probability a and wrong with
probability eps.  Under independent survival the Laurent generating function
of S is (Theorem 2)

    G(z) = prod_e [ (1 - pi_e) + pi_e beta(z)^{b_e} ],
    beta(z) = a + (1 - a) ((1 - eps) z + eps z^{-1}),                      (Eq. R2)

and the predicted single-attempt release probability is
P = sum_{j >= k} [z^j] G(z).  Evaluation is exact by polynomial convolution.
"""
from __future__ import annotations

import numpy as np


def _symbol_law(b: int, a: float, eps: float, n: int) -> np.ndarray:
    base = np.zeros(2 * n + 1)
    base[n] = 1.0
    step = np.array([(1 - a) * eps, a, (1 - a) * (1 - eps)])   # z^-1, z^0, z^+1
    for _ in range(b):
        base = np.convolve(base, step)[1:-1]
    return base


def release_distribution(pi, b, a: float, eps: float, n: int) -> np.ndarray:
    """Exact distribution of S on the support -n..n (Eq. R2)."""
    pi = np.asarray(pi, dtype=float)
    b = np.asarray(b, dtype=int)
    if pi.shape != b.shape or np.any((pi < 0) | (pi > 1)) or np.any(b < 0):
        raise ValueError("aligned probabilities in [0,1] and non-negative counts required")
    if not 0 <= a <= 1 or not 0 <= eps <= 1:
        raise ValueError("a and eps must be probabilities")
    laws = [_symbol_law(c, a, eps, n) for c in range(int(b.max(initial=0)) + 1)]
    total = np.zeros(2 * n + 1)
    total[n] = 1.0
    for p, count in zip(pi, b):
        if count == 0:
            continue
        g = p * laws[count]
        g[n] += 1.0 - p
        total = np.convolve(total, g)[n:-n]
    return total


def release_probability(pi, b, a: float, eps: float, *, k: int, n: int) -> float:
    """P[S >= k] under Eq. (R2)."""
    return float(np.clip(release_distribution(pi, b, a, eps, n)[n + k:].sum(), 0.0, 1.0))


# ----------------------------------------------------------------------------- overlap-mixture law (Eq. R4)
def _entry_polynomial(symbols, n: int) -> np.ndarray:
    """prod_{p in e} beta_p(z) on the support -n..n, symbols = [(a_p, eps_p), ...]."""
    out = np.zeros(2 * n + 1)
    out[n] = 1.0
    for a, eps in symbols:
        out = np.convolve(out, np.array([(1 - a) * eps, a, (1 - a) * (1 - eps)]))[1:-1]
    return out


def mixture_release_distribution(weights, coverage, entry_symbols, n: int) -> np.ndarray:
    """Distribution of S under Eq. (R4).

        G(z) = sum_omega w_omega prod_e [ (1 - c_{e,omega}) + c_{e,omega} prod_{p in e} beta_p(z) ],
        beta_p(z) = a_p + (1 - a_p) ((1 - eps_p) z + eps_p z^{-1}),

    i.e. entries are covered independently *given* the overlap scenario omega
    (Theorem 2 is the special case of a single scenario with homogeneous symbols).
    ``coverage`` has shape (|Omega|, E); ``entry_symbols[e]`` lists (a_p, eps_p).
    Cost O(|Omega| E n^2).
    """
    w = np.asarray(weights, float)
    c = np.asarray(coverage, float)
    polys = [_entry_polynomial(s, n) if s else None for s in entry_symbols]
    total = np.zeros(2 * n + 1)
    for weight, row in zip(w, c):
        if weight <= 0:
            continue
        g = np.zeros(2 * n + 1)
        g[n] = 1.0
        for ce, poly in zip(row, polys):
            if poly is None:
                continue
            factor = ce * poly
            factor[n] += 1.0 - ce
            g = np.convolve(g, factor)[n:-n]
        total += weight * g
    return total


def mixture_release_probability(weights, coverage, entry_symbols, *, k: int, n: int) -> float:
    return float(np.clip(mixture_release_distribution(weights, coverage, entry_symbols, n)[n + k:].sum(), 0.0, 1.0))


def half_plane_masks(points: np.ndarray, directions: int = 8, fractions=(0.5, 0.75)) -> np.ndarray:
    """Omega: full overlap plus, per direction phi and keep fraction f, the entries whose projection on phi is
    at most the f-quantile of the record's entry projections."""
    p = np.asarray(points, float)
    masks = [np.ones(len(p), bool)]
    for i in range(directions):
        phi = 2 * np.pi * i / directions
        projection = p @ np.array([np.cos(phi), np.sin(phi)])
        for f in fractions:
            masks.append(projection <= np.quantile(projection, f))
    return np.array(masks)


def mixture_coverage(weights, masks, pi) -> np.ndarray:
    """c_{e,omega} = kept_omega(e) min(1, pi_e / kappa_e), kappa_e = sum_omega w_omega kept_omega(e)."""
    kept = np.asarray(masks, float)
    kappa = np.asarray(weights, float) @ kept
    return kept * np.minimum(1.0, np.asarray(pi, float) / np.maximum(kappa, 1e-12))[None, :]


def fit_mixture_weights(patterns, masks_per_record, pi_per_record, *, iterations: int = 200) -> np.ndarray:
    """EM over scenario weights from observed coverage patterns (one row per genuine attempt).

    ``patterns[t]`` is the 0/1 coverage vector of attempt t, ``masks_per_record[t]`` its record's (|Omega|, E)
    masks and ``pi_per_record[t]`` the record's survival estimates.  The marginal constraint of
    ``mixture_coverage`` is re-applied at every iteration (generalised EM).
    """
    omega = len(masks_per_record[0])
    w = np.full(omega, 1.0 / omega)
    for _ in range(iterations):
        responsibility = np.zeros(omega)
        for x, masks, pi in zip(patterns, masks_per_record, pi_per_record):
            c = np.clip(mixture_coverage(w, masks, pi), 1e-9, 1 - 1e-9)
            log_like = (np.log(c) * x + np.log1p(-c) * (1 - x)).sum(axis=1) + np.log(np.maximum(w, 1e-300))
            log_like -= log_like.max()
            r = np.exp(log_like)
            responsibility += r / r.sum()
        w = responsibility / len(patterns)
    return w
