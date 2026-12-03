"""Probe symbol reading, retention and generalised-minimum-distance decoding.

Reading.  Symbol p of entry e is read at the probe minutia j paired with e
by the matcher; an entry without a correspondence erases its symbols.  Each
bit is the hard decision 1{f'_a - f'_b > tau_ab} on the probe descriptor f'.

Byte-error model (Eq. D1).  A logistic model predicts
eps_p = P[symbol p wrong | features] from six regressors: mean and minimum of
log(z_ab + 10^-3), where z_ab = |f'_a - f'_b - tau_ab| / ((U'_a - L'_a) + (U'_b - L'_b) + 10^-3)
uses the probe's own view envelope; the correspondence affinity; the probe
minutia quality; the entry's observation fraction m_e / 3; and pi_e.

Retention (Eq. D2).  A read symbol adds +1 or -1 to S and an erased one adds
0, so keeping it raises E[S] iff 1 - 2 eps_p >= 0: retain iff eps_p <= 1/2.

GMD (Forney 1966).  Attempts erase, in addition, the t least reliable
retained symbols for t in the schedule (0, 4, 8, 16, 32); each candidate
is checked by the keyed verifier, and an attempt is made only while the
erasure count stays within n - k.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sctc.coding.rs import Commitment, decode
from sctc.config import CODE
from sctc.matching.matcher import local_affinity

BYTE_FEATURES = ("mean_log_confidence", "min_log_confidence", "affinity", "probe_quality", "observation_fraction",
                 "survival")


def byte_features(z: np.ndarray, affinity: float, quality: float, observation_fraction: float, survival: float):
    logs = np.log(np.asarray(z, float) + CODE.confidence_floor)
    return np.array([logs.mean(), logs.min(), affinity, quality, observation_fraction, survival])


def read_symbols(reference, selection, probe, match, tau: np.ndarray, pi: np.ndarray):
    """Per symbol: (status, hard byte, regressors or None); status 'missing_entry' or 'observed'."""
    affinity = local_affinity(reference.template, probe, match) if match.matched_count else np.empty(0)
    matched = {int(i): (int(j), float(r)) for (i, j), r in zip(match.correspondences, affinity)}
    out = []
    for symbol in selection:
        e = int(symbol["entry"])
        hit = matched.get(e)
        if hit is None:
            out.append(("missing_entry", 0, None))
            continue
        j, r = hit
        q = float(probe.quality[j])
        descriptor = probe.descriptor
        byte, z = 0, []
        for a, b, candidate in symbol["pairs"]:
            d = float(descriptor[j, a] - descriptor[j, b])
            t = float(tau[candidate])
            byte = (byte << 1) | int(d > t)
            w = (probe.upper[j, a] - probe.lower[j, a]) + (probe.upper[j, b] - probe.lower[j, b])
            z.append(abs(d - t) / (w + 1e-3))
        out.append(("observed", byte, byte_features(np.array(z), r, q, reference.observations[e] / 3.0, float(pi[e]))))
    return out


@dataclass(frozen=True)
class ProbeSymbols:
    values: bytes
    erased: tuple
    reasons: tuple
    eps: np.ndarray


def probe_symbols(reference, selection, probe, match, model, pi: np.ndarray, *, retention: bool = True) -> ProbeSymbols:
    observations = read_symbols(reference, selection, probe, match, model.tau, pi)
    values, erased, reasons, eps = bytearray(), [], [], []
    observed = [o[2] for o in observations if o[0] == "observed"]
    predicted = iter(model.byte_model.predict(np.vstack(observed)) if observed else [])
    for p, (status, byte, _) in enumerate(observations):
        values.append(byte)
        if status != "observed":
            erased.append(p)
            reasons.append(status)
            eps.append(float("nan"))
            continue
        e_hat = float(next(predicted))
        eps.append(e_hat)
        if retention and e_hat > CODE.retain_threshold:
            erased.append(p)
            reasons.append("low_confidence")
        else:
            reasons.append(None)
    return ProbeSymbols(bytes(values), tuple(erased), tuple(reasons), np.array(eps))


def decode_gmd(values: bytes, erased, eps: np.ndarray, commitment: Commitment, verifier_key: bytes,
               schedule=CODE.schedule):
    """Returns (decoded result or None, attempts, extra erasures of the accepting attempt)."""
    base = sorted(erased)
    excluded = set(base)
    retained = [p for p in range(len(values)) if p not in excluded]
    retained.sort(key=lambda p: (-float(eps[p]) if np.isfinite(eps[p]) else 0.0, p))
    attempts, last = 0, None
    for extra in schedule:
        erasures = sorted(base + retained[:extra])
        if len(erasures) > commitment.n - commitment.k:
            break
        attempts += 1
        result = decode(values, commitment, erasures, verifier_key=verifier_key)
        if result.accepted:
            return result, attempts, extra
        last = result
    return last, attempts, 0
