"""Selection-induced agreement: the tilted Gaussian law and bit transfer.

Setting (paper Section V).  A candidate descriptor G ~ N(mu, Sigma) is ranked by
the quadratic selection statistic D_f(x) = (x - f)^T Q (x - f) around the
enrolled descriptor f; write a = f - mu.  A bit is B(x) = 1{<w, x> > tau} with
enrolled sign s = sign(<w, f> - tau).

Tilted law (Theorem S4).  The exponentially tilted law
P_theta(dx) proportional to exp(-theta D_f(x)) P(dx) is Gaussian,

    P_theta = N(mu + T_theta a, Sigma_theta),
    Sigma_theta = (Sigma^{-1} + 2 theta Q)^{-1} = Sigma^{1/2} (I + 2 theta Sigma^{1/2} Q Sigma^{1/2})^{-1} Sigma^{1/2},
    T_theta = 2 theta Sigma_theta Q,                                                         (Eq. T1)

(the second form needs no inverse of Sigma), so a selected candidate agrees with
the enrolled bit with probability

    A(theta) = Phi( s (<w, mu + T_theta a> - tau) / sqrt(w^T Sigma_theta w) ),               (Eq. T2)

and the bit's *transfer* is t_b = s <w, T_theta a> / sqrt(w^T Sigma_theta w).               (Eq. T3)

theta is matched to data through the mean selected distance
E_theta[D | a] = tr(Q Sigma_theta) + a^T (I - T_theta)^T Q (I - T_theta) a.                  (Eq. T4)

The tilted law is exact for soft-min selection; for nearest-of-M it is an
approximation whose accuracy on fingerprints is an empirical question.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Population:
    mu: np.ndarray
    sigma: np.ndarray
    q: np.ndarray                      # diagonal of Q
    sigma_half: np.ndarray             # symmetric square root of Sigma
    eigenvalues: np.ndarray            # of Sigma^{1/2} Q Sigma^{1/2}
    eigenvectors: np.ndarray

    @classmethod
    def fit(cls, descriptors: np.ndarray, q_diagonal: np.ndarray) -> "Population":
        x = np.asarray(descriptors, float)
        mu = x.mean(axis=0)
        sigma = np.cov(x, rowvar=False)
        values, vectors = np.linalg.eigh(sigma)
        half = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T
        q = np.asarray(q_diagonal, float)
        lam, u = np.linalg.eigh(half @ (q[:, None] * half))
        return cls(mu, sigma, q, half, np.clip(lam, 0.0, None), u)

    def tilted(self, theta: float) -> tuple[np.ndarray, np.ndarray]:
        """(Sigma_theta, T_theta) of Eq. (T1)."""
        inner = (self.eigenvectors / (1.0 + 2.0 * theta * self.eigenvalues)) @ self.eigenvectors.T
        sigma_theta = self.sigma_half @ inner @ self.sigma_half
        return sigma_theta, 2.0 * theta * sigma_theta * self.q[None, :]

    def mean_selected_distance(self, theta: float, a: np.ndarray) -> np.ndarray:
        """Eq. (T4) for each row of ``a`` (centred enrolled descriptors)."""
        sigma_theta, t = self.tilted(theta)
        residual = np.atleast_2d(a) @ (np.eye(len(self.q)) - t).T
        return float(np.sum(self.q * np.diag(sigma_theta))) + np.sum(residual ** 2 * self.q, axis=1)

    def solve_theta(self, target: float, a: np.ndarray, *, upper: float = 1e6, iterations: int = 200) -> float:
        """theta >= 0 with mean_e E_theta[D | a_e] = target (bisection on log theta)."""
        if target >= float(np.mean(self.mean_selected_distance(0.0, a))):
            return 0.0
        low, high = 1e-8, upper
        if float(np.mean(self.mean_selected_distance(high, a))) > target:
            return high
        for _ in range(iterations):
            mid = math.sqrt(low * high)
            if float(np.mean(self.mean_selected_distance(mid, a))) > target:
                low = mid
            else:
                high = mid
        return math.sqrt(low * high)


def pair_direction(a: int, b: int, dimension: int = 80) -> np.ndarray:
    w = np.zeros(dimension)
    w[a], w[b] = 1.0, -1.0
    return w


def predicted_agreement(population: Population, theta: float, f: np.ndarray, pairs, tau: np.ndarray,
                        signs: np.ndarray) -> np.ndarray:
    """Eq. (T2) for pair bits (a_i, b_i) with thresholds tau_i and enrolled signs s_i in {-1, +1}."""
    sigma_theta, t = population.tilted(theta)
    mean = population.mu + t @ (np.asarray(f, float) - population.mu)
    ia = np.array([p[0] for p in pairs])
    ib = np.array([p[1] for p in pairs])
    shift = mean[ia] - mean[ib] - np.asarray(tau, float)
    spread = np.sqrt(np.maximum(sigma_theta[ia, ia] + sigma_theta[ib, ib] - 2 * sigma_theta[ia, ib], 1e-300))
    return norm.cdf(np.asarray(signs, float) * shift / spread)


def transfer(population: Population, theta: float, f: np.ndarray, pairs, signs: np.ndarray) -> np.ndarray:
    """Eq. (T3) for pair bits."""
    sigma_theta, t = population.tilted(theta)
    response = t @ (np.asarray(f, float) - population.mu)
    ia = np.array([p[0] for p in pairs])
    ib = np.array([p[1] for p in pairs])
    spread = np.sqrt(np.maximum(sigma_theta[ia, ia] + sigma_theta[ib, ib] - 2 * sigma_theta[ia, ib], 1e-300))
    return np.asarray(signs, float) * (response[ia] - response[ib]) / spread


def first_order_agreement(c: float, m: int, *, quadrature: int = 400) -> float:
    """Theorem S3 for a centred bit: E Phi(c xi_M / sqrt(1 - c^2)), xi_M the maximum of M standard normals."""
    x = np.linspace(-8, 8, quadrature * 4 + 1)
    density = m * norm.pdf(x) * norm.cdf(x) ** (m - 1)
    return float(np.trapezoid(norm.cdf(c * x / math.sqrt(1 - c * c)) * density, x))


def selection_ceiling(alpha0: float, m: int) -> float:
    """Theorem S2: no selection among M independent candidates exceeds 1 - (1 - alpha0)^M."""
    return 1.0 - (1.0 - alpha0) ** m
