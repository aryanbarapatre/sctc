"""Bit reliability from the real enrollment impressions (Eq. C4).

For a pair bit with projection y = f_a - f_b, let y_1..y_m be its values at the
m covering enrollment impressions, ybar their mean, and y' the probe value.
Model y_i, y' ~ N(mu, sigma^2) independently, with a flat prior on mu and a
scaled-inverse-chi-square prior (nu_0, sigma_0^2) on sigma^2.  The posterior
predictive law of y' is Student-t (Gelman et al., Bayesian Data Analysis,
3rd ed., Sections 3.2-3.3):

    y' | y_1..y_m ~ t_nu( ybar, s^2 (1 + 1/m) ),
    nu = nu_0 + m - 1,   s^2 = (nu_0 sigma_0^2 + sum_i (y_i - ybar)^2) / nu,

so the enrolled bit 1{ybar > tau} flips with probability

    p_flip = T_nu( -|ybar - tau| / (s sqrt(1 + 1/m)) ),                          (Eq. C4)

T_nu the Student-t distribution function.  sigma_0^2 is estimated per bit family
from genuine probe-minus-enrollment differences: under the model
y' - ybar ~ N(0, sigma^2 (1 + 1/m)).

Probe confidence of a read bit (no probe-side view bank): |y' - tau| / sigma_0.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t

NU0 = 3.0
FAMILIES = ("geometry", "topology", "cross")


def family(a, b, geometry_dim: int = 48) -> np.ndarray:
    """0 for geometry-geometry, 1 for topology-topology, 2 for cross pairs."""
    a, b = np.asarray(a), np.asarray(b)
    return np.where(b < geometry_dim, 0, np.where(a >= geometry_dim, 1, 2))


def predictive_flip(y: np.ndarray, tau: np.ndarray, sigma0_sq: np.ndarray, nu0: float = NU0):
    """Eq. (C4).  ``y`` has shape (m, B); returns (enrolled bits, p_flip), each of shape (B,)."""
    y = np.atleast_2d(np.asarray(y, float))
    m = y.shape[0]
    if m < 1:
        raise ValueError("at least one observation is required")
    ybar = y.mean(axis=0)
    nu = nu0 + m - 1
    s2 = (nu0 * np.asarray(sigma0_sq, float) + np.sum((y - ybar) ** 2, axis=0)) / nu
    statistic = np.abs(ybar - tau) / np.sqrt(s2 * (1.0 + 1.0 / m))
    return (ybar > tau).astype(int), student_t.cdf(-statistic, nu)


def sigma0_from_differences(differences: np.ndarray, m: np.ndarray, families: np.ndarray) -> np.ndarray:
    """Per-family sigma_0^2 = mean (y' - ybar)^2 / (1 + 1/m) over genuine reads."""
    d = np.asarray(differences, float)
    scale = 1.0 + 1.0 / np.asarray(m, float)
    out = np.zeros(len(FAMILIES))
    for f in range(len(FAMILIES)):
        mask = np.asarray(families) == f
        out[f] = float(np.mean(d[mask] ** 2 / scale[mask])) if mask.any() else 1.0
    return out
