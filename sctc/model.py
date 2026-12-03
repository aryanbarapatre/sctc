"""Fitted population statistics (the calibration model).

Everything SCTC estimates from data is one canonical JSON document whose
SHA-256 digest is bound into every record:

* ``tau``        population medians of f_a - f_b for all 3,160 pairs (Eq. C1);
* ``survival``   entry-survival logistic model (Eq. S1);
* ``byte_model`` byte-error logistic model (Eq. D1);
* ``law``        symbol law (a, eps) of the release calculus (Eq. R2).

It contains population statistics only: no template, key, secret or
per-subject value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

from sctc import MODEL_SCHEMA
from sctc.coding.bits import PAIRS
from sctc.logistic import LogisticModel


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class Model:
    name: str
    training_datasets: tuple
    tau: np.ndarray
    survival: LogisticModel
    byte_model: LogisticModel
    law_a: float
    law_eps: float
    statistics: dict = field(default_factory=dict)

    def __post_init__(self):
        tau = np.array(self.tau, dtype=float, copy=True)
        if tau.shape != (len(PAIRS),) or not np.isfinite(tau).all():
            raise ValueError("tau must hold one finite value per pair")
        tau.setflags(write=False)
        object.__setattr__(self, "tau", tau)
        if not (0 <= self.law_a <= 1 and 0 <= self.law_eps <= 1):
            raise ValueError("invalid symbol law")

    def to_dict(self) -> dict:
        return {"schema": MODEL_SCHEMA, "name": self.name, "training_datasets": list(self.training_datasets),
                "tau": [float(x) for x in self.tau], "survival": self.survival.to_dict(),
                "byte_model": self.byte_model.to_dict(), "law": {"a": self.law_a, "eps": self.law_eps},
                "statistics": self.statistics}

    @property
    def digest(self) -> str:
        return hashlib.sha256(canonical(self.to_dict())).hexdigest()

    @classmethod
    def from_dict(cls, value: dict) -> "Model":
        keys = {"schema", "name", "training_datasets", "tau", "survival", "byte_model", "law", "statistics"}
        if not isinstance(value, dict) or set(value) != keys or value["schema"] != MODEL_SCHEMA:
            raise ValueError("invalid SCTC model document")
        return cls(str(value["name"]), tuple(value["training_datasets"]), np.asarray(value["tau"], dtype=float),
                   LogisticModel.from_dict(value["survival"]), LogisticModel.from_dict(value["byte_model"]),
                   float(value["law"]["a"]), float(value["law"]["eps"]), value["statistics"])

    def save(self, path) -> None:
        Path(path).write_bytes(canonical(self.to_dict()))

    @classmethod
    def load(cls, path) -> "Model":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
