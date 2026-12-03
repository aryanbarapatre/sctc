"""Data contracts: rigid transforms, templates and match results."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sctc.config import DESCRIPTOR


def _readonly(value, *, ndim: int, dtype=float) -> np.ndarray:
    arr = np.array(np.asarray(value, dtype=dtype), copy=True)
    if arr.ndim != ndim:
        raise ValueError(f"expected a {ndim}-D array")
    arr.setflags(write=False)
    return arr


def wrap_angle(angle):
    """Wrap radians to [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class RigidTransform:
    """x -> R(rotation) x + translation; maps probe coordinates into reference coordinates."""
    rotation: float = 0.0
    translation: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def __post_init__(self):
        t = _readonly(self.translation, ndim=1)
        if t.shape != (2,):
            raise ValueError("translation must have shape (2,)")
        object.__setattr__(self, "translation", t)

    @property
    def matrix(self) -> np.ndarray:
        c, s = float(np.cos(self.rotation)), float(np.sin(self.rotation))
        return np.array([[c, -s], [s, c]], dtype=float)

    def apply_points(self, points) -> np.ndarray:
        return np.asarray(points, dtype=float) @ self.matrix.T + self.translation

    def apply_angles(self, angles) -> np.ndarray:
        return np.mod(np.asarray(angles, dtype=float) + self.rotation, 2.0 * np.pi)

    def inverse(self) -> "RigidTransform":
        """x -> R^T (x - t)."""
        c, s = np.cos(-self.rotation), np.sin(-self.rotation)
        return RigidTransform(-self.rotation, -(np.array([[c, -s], [s, c]]) @ np.asarray(self.translation)))

    def after(self, inner: "RigidTransform") -> "RigidTransform":
        """self(inner(x))."""
        c, s = np.cos(self.rotation), np.sin(self.rotation)
        return RigidTransform(self.rotation + inner.rotation,
                              np.array([[c, -s], [s, c]]) @ np.asarray(inner.translation) + np.asarray(self.translation))


@dataclass(frozen=True)
class Template:
    """Selected minutiae, their RCH descriptors and (optionally) a view envelope.

    ``geometry`` holds the 48-D rank-conditioned harmonic descriptor of every
    minutia.  ``lower``/``upper`` are componentwise view quantiles used only for
    enrollment bit reliability; they are ``None`` in verification templates and probes.
    """
    points: np.ndarray
    angles: np.ndarray
    types: np.ndarray
    quality: np.ndarray
    geometry: np.ndarray
    source_dpi: float = 500.0
    failure_reason: str | None = None
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    def __post_init__(self):
        n = len(np.asarray(self.points, float).reshape(-1, 2)) if np.size(self.points) else 0
        shapes = {"points": (n, 2), "angles": (n,), "types": (n,), "quality": (n,),
                  "geometry": (n, DESCRIPTOR.geometry_dim)}
        for name, shape in shapes.items():
            value = np.asarray(getattr(self, name), float)
            if value.size != int(np.prod(shape)):
                raise ValueError(f"template array {name} has the wrong size")
            object.__setattr__(self, name, _readonly(value.reshape(shape), ndim=len(shape)))
        for name in ("lower", "upper"):
            value = getattr(self, name)
            if value is not None:
                arr = _readonly(np.asarray(value, float).reshape(n, self.dimension), ndim=2)
                if not np.isfinite(arr).all():
                    raise ValueError("envelope must be finite")
                object.__setattr__(self, name, arr)
        if (self.lower is None) != (self.upper is None):
            raise ValueError("lower and upper envelope must be given together")
        if self.lower is not None and np.any(self.lower > self.upper):
            raise ValueError("envelope requires lower <= upper")

    @property
    def count(self) -> int:
        return len(self.points)

    @property
    def dimension(self) -> int:
        return DESCRIPTOR.geometry_dim

    @property
    def valid(self) -> bool:
        return self.failure_reason is None and self.count > 0

    @property
    def descriptor(self) -> np.ndarray:
        return self.geometry

    def without_envelope(self) -> "Template":
        return Template(self.points, self.angles, self.types, self.quality, self.geometry, self.source_dpi,
                        self.failure_reason)


def ghost(reason: str) -> Template:
    """Zero-minutia template; every comparison involving it scores zero."""
    return Template(np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, DESCRIPTOR.geometry_dim)),
                    500.0, reason)


@dataclass(frozen=True)
class Hypothesis:
    """One refined pose hypothesis with its assignment and score."""
    score: float
    transform: RigidTransform
    correspondences: np.ndarray
    node: float
    edge: float


@dataclass(frozen=True)
class MatchResult:
    score: float
    correspondences: np.ndarray
    transform: RigidTransform = field(default_factory=RigidTransform)
    node_score: float = 0.0
    edge_score: float = 0.0
    candidate_count: int = 0
    failure_reason: str | None = None
    hypotheses: tuple = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        pairs = _readonly(np.asarray(self.correspondences, dtype=int).reshape(-1, 2), ndim=2, dtype=int)
        object.__setattr__(self, "correspondences", pairs)
        object.__setattr__(self, "score", float(np.clip(self.score, 0.0, 1.0)))

    @property
    def matched_count(self) -> int:
        return len(self.correspondences)
