"""Ridge-penalised logistic regression (IRLS) and probability-calibration metrics.

SCTC fits two logistic models with this estimator: entry survival
pi_e = P[entry e is re-observed | gate passed] from enrollment-only features
(Eq. S1), and the byte-error model of Eq. (D1).  The estimator maximises

    l(w) = sum_i [y_i log s(x_i'w) + (1 - y_i) log(1 - s(x_i'w))] - (lambda/2) ||w_{1:}||^2

by Newton--Raphson (iteratively reweighted least squares) on standardised
features; the intercept is not penalised.  For lambda > 0 the objective is
strictly concave, so the maximiser is unique.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RIDGE_LAMBDA = 1.0
MAX_ITERATIONS = 100
TOLERANCE = 1e-10


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    e = np.exp(z[~positive])
    out[~positive] = e / (1.0 + e)
    return out


@dataclass(frozen=True)
class LogisticModel:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]          # intercept first
    iterations: int = 0
    converged: bool = True

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != len(self.mean):
            raise ValueError("feature dimension mismatch")
        z = (x - np.asarray(self.mean)) / np.asarray(self.scale)
        w = np.asarray(self.weights)
        return sigmoid(w[0] + z @ w[1:])

    def to_dict(self) -> dict:
        return {"mean": list(self.mean), "scale": list(self.scale), "weights": list(self.weights),
                "iterations": self.iterations, "converged": self.converged}

    @classmethod
    def from_dict(cls, value: dict) -> "LogisticModel":
        model = cls(tuple(float(v) for v in value["mean"]), tuple(float(v) for v in value["scale"]),
                    tuple(float(v) for v in value["weights"]), int(value["iterations"]), bool(value["converged"]))
        if len(model.weights) != len(model.mean) + 1 or len(model.scale) != len(model.mean):
            raise ValueError("inconsistent logistic model")
        if not all(np.isfinite(model.weights)) or min(model.scale) <= 0:
            raise ValueError("invalid logistic model parameters")
        return model


def fit_logistic(x: np.ndarray, y: np.ndarray, *, ridge: float = RIDGE_LAMBDA,
                 sample_weight: np.ndarray | None = None) -> LogisticModel:
    x = np.atleast_2d(np.asarray(x, dtype=float))
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or not len(y) or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("binary labels aligned with features are required")
    if not np.isfinite(x).all():
        raise ValueError("finite features required")
    weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    mean = np.average(x, axis=0, weights=weight)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weight))
    scale = np.where(scale > 1e-12, scale, 1.0)
    design = np.column_stack([np.ones(len(y)), (x - mean) / scale])
    penalty = np.full(design.shape[1], ridge)
    penalty[0] = 0.0
    w = np.zeros(design.shape[1])
    prior = np.clip(np.average(y, weights=weight), 1e-6, 1 - 1e-6)
    w[0] = np.log(prior / (1 - prior))
    converged = False
    iteration = 0
    for iteration in range(1, MAX_ITERATIONS + 1):
        p = sigmoid(design @ w)
        gradient = design.T @ (weight * (y - p)) - penalty * w
        curvature = (design * (weight * p * (1 - p))[:, None]).T @ design + np.diag(penalty)
        step = np.linalg.solve(curvature, gradient)
        w = w + step
        if np.max(np.abs(step)) < TOLERANCE:
            converged = True
            break
    return LogisticModel(tuple(mean), tuple(scale), tuple(w), iteration, converged)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann--Whitney estimate of the area under the ROC curve (ties count one half)."""
    y = np.asarray(y, bool)
    p = np.asarray(p, float)
    positives, negatives = p[y], p[~y]
    if not len(positives) or not len(negatives):
        return float("nan")
    order = np.argsort(np.concatenate([positives, negatives]), kind="mergesort")
    values = np.concatenate([positives, negatives])[order]
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank = np.empty(len(values))
    rank[order] = ranks
    positive_rank_sum = rank[:len(positives)].sum()
    return float((positive_rank_sum - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives)))
