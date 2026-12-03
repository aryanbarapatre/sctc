"""Fitting the calibration model on training data only.

1. tau: population median of f_a - f_b over every valid training minutia (Eq. C1).
2. Survival: in every gate-passing genuine training attempt, each reference
   entry is labelled 1 when the matcher returns a correspondence for it; a
   ridge logistic model of the eight enrollment-only features (Eq. S1).
3. Byte-error model: training records are enrolled with a provisional model,
   and every read symbol of a gate-passing genuine attempt contributes its six
   regressors and the label "byte differs from the enrolled byte" (Eq. D1).
4. Symbol law (a, eps) of Eq. (R2): the share of read bytes the retention
   rule erases, and the error rate of the retained bytes.

No test-fold image, score or outcome enters any step.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from sctc.coding.bits import population_median_table
from sctc.coding.decoding import BYTE_FEATURES, read_symbols
from sctc.config import CODE
from sctc.enrollment.union import EnrollmentError, UnionReference
from sctc import keys as _keys
from sctc.logistic import LogisticModel, fit_logistic
from sctc.model import Model
from sctc.protect import enroll_reference, gate_passed


@dataclass
class TrainingRecord:
    name: str
    reference: UnionReference
    attempts: list          # genuine (probe template, match) pairs
    material: dict          # app_key, salt, nonce, revocation_nonce, secret (TEST-ONLY values)


def survival_labels(reference: UnionReference, match) -> np.ndarray:
    labels = np.zeros(reference.count)
    for i, _ in match.correspondences:
        labels[int(i)] = 1.0
    return labels


def _flat(dim: int, intercept: float = 0.0) -> LogisticModel:
    return LogisticModel(tuple([0.0] * dim), tuple([1.0] * dim), tuple([intercept] + [0.0] * dim))


def fit_model(name: str, training_datasets, descriptors: np.ndarray, records) -> Model:
    tau = population_median_table(descriptors)
    xs, ys = [], []
    for record in records:
        for probe, match in record.attempts:
            if gate_passed(match):
                xs.append(record.reference.features)
                ys.append(survival_labels(record.reference, match))
    survival = fit_logistic(np.vstack(xs), np.concatenate(ys))
    provisional = Model("provisional", tuple(training_datasets), tau, survival, _flat(len(BYTE_FEATURES), -2.0),
                        0.0, 0.1)
    features, wrong, enrolled_records = [], [], 0
    for record in records:
        m = record.material
        try:
            enrollment = enroll_reference(record.reference, m["app_key"], _keys.DOMAINS.calibration_app, provisional,
                                          salt=m["salt"], nonce=m["nonce"], revocation_nonce=m["revocation_nonce"],
                                          secret=m["secret"])
        except EnrollmentError:
            continue
        enrolled_records += 1
        enrolled = enrollment.diagnostics["enrolled_symbols"]
        selection = enrollment.diagnostics["selection"]
        pi = survival.predict(record.reference.features)
        for probe, match in record.attempts:
            if not gate_passed(match):
                continue
            for p, (status, byte, f) in enumerate(read_symbols(record.reference, selection, probe, match, tau, pi)):
                if status == "observed":
                    features.append(f)
                    wrong.append(float(byte != enrolled[p]))
    x, y = np.vstack(features), np.array(wrong)
    byte_model = fit_logistic(x, y)
    retained = byte_model.predict(x) <= CODE.retain_threshold
    law_a = float(1 - retained.mean())
    law_eps = float(y[retained].mean()) if retained.any() else 0.5
    stats = {"survival_samples": int(sum(len(v) for v in ys)), "survival_rate": float(np.concatenate(ys).mean()),
             "byte_samples": int(len(y)), "byte_error_rate": float(y.mean()), "training_records": enrolled_records,
             "code": {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(CODE).items()}}
    return Model(name, tuple(training_datasets), tau, survival, byte_model, law_a, law_eps, stats)
