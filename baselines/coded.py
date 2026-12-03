"""Coded baselines B1 and B2 and the coding ablations of SCTC, with real Reed--Solomon decoding.

Every scheme shares SCTC's minutiae, union reference, matcher and gate; only the coding layer changes.

  B1           zero-threshold sign bits: the first 32 stable pairs (envelope interval excluding 0) in keyed
               order over all component pairs; RS(48, 16); round-robin allocation over entry labels; one
               decoding with erasures for unmatched entries; no retention.  Our implementation of the classical
               fuzzy commitment idea (Juels and Wattenberg 1999), not those authors' system.
  B2           SCTC's centred, reliability-ranked bits; RS(48, 16); allocation in decreasing survival; one
               decoding with erasures for unmatched entries; no retention.  Reliable-component selection follows
               Tuyls et al. (2005); our implementation.
  fixed48      SCTC bits with retention and GMD, but RS(48, 16) allocated in decreasing survival (ablation).
  single_hard  SCTC variable-length code without retention, one decoding (ablation).

SCTC itself is ``sctc.protect`` (enroll_reference / recover_with_match).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sctc.coding.bits import DIMENSION, enrollment_bit, entry_bits, pack, stability_margin
from sctc.coding.decoding import decode_gmd, read_symbols
from sctc.coding.rs import commit
from sctc.config import CODE
from sctc.keys import candidate_order, entry_label, key_material


@dataclass(frozen=True)
class Scheme:
    name: str
    bits: str              # "centred" | "zero"
    length: str            # "variable" | "fixed48_round_robin" | "fixed48_survival"
    retention: bool
    schedule: tuple


SCHEMES = {
    "B1": Scheme("B1", "zero", "fixed48_round_robin", False, (0,)),
    "B2": Scheme("B2", "centred", "fixed48_survival", False, (0,)),
    "fixed48": Scheme("fixed48", "centred", "fixed48_survival", True, CODE.schedule),
    "single_hard": Scheme("single_hard", "centred", "variable", False, (0,)),
}
FIXED_N = 48


def _zero_threshold_bits(lower, upper, pair_key, salt, label):
    chosen = []
    for a, b, c in candidate_order(pair_key, salt, label, DIMENSION):
        bit = enrollment_bit(lower, upper, a, b, 0.0)
        if bit is not None:
            chosen.append((a, b, c, bit, stability_margin(lower, upper, a, b, 0.0)))
            if len(chosen) == CODE.bits_per_symbol * CODE.max_symbols_per_entry:
                break
    return chosen


def _counts(scheme: Scheme, labels, capacity, pi):
    cap = [min(CODE.max_symbols_per_entry, c) for c in capacity]
    counts = {label: 0 for label in labels}
    if scheme.length == "variable":
        total = 0
        for i in sorted(range(len(labels)), key=lambda i: (-pi[i], labels[i])):
            take = min(cap[i], CODE.budget - total)
            if take > 0:
                counts[labels[i]] = take
                total += take
        return counts if total >= CODE.min_symbols else None
    if sum(cap) < FIXED_N or sum(1 for c in cap if c) < 12:
        return None
    total = 0
    if scheme.length == "fixed48_round_robin":
        order = sorted(range(len(labels)), key=lambda i: labels[i])
        for ordinal in range(CODE.max_symbols_per_entry):
            for i in order:
                if ordinal < cap[i] and total < FIXED_N:
                    counts[labels[i]] += 1
                    total += 1
    else:
        for i in sorted(range(len(labels)), key=lambda i: (-pi[i], labels[i])):
            take = min(cap[i], FIXED_N - total)
            if take > 0:
                counts[labels[i]] = take
                total += take
    return counts if sum(1 for v in counts.values() if v) >= 12 else None


def enroll_scheme(scheme: Scheme, reference, material: dict, app_id: str, model):
    """Selection, allocation and code offset; ``None`` on enrollment failure."""
    keys = key_material(material["app_key"], material["salt"], app_id)
    labels = [entry_label(keys.pair, e) for e in reference.entry_ids]
    lower, upper = reference.template.lower, reference.template.upper
    per_entry = []
    for i in range(reference.count):
        if scheme.bits == "zero":
            chosen = [(a, b, c, bit) for a, b, c, bit, _ in
                      _zero_threshold_bits(lower[i], upper[i], keys.pair, material["salt"], labels[i])]
        else:
            chosen = [(x.a, x.b, x.candidate, x.value) for x in
                      entry_bits(lower[i], upper[i], model.tau, keys.pair, material["salt"], labels[i])]
        per_entry.append(chosen)
    pi = model.survival.predict(reference.features)
    counts = _counts(scheme, labels, [len(c) // CODE.bits_per_symbol for c in per_entry], pi)
    if counts is None:
        return None
    selection, enrolled = [], bytearray()
    order = sorted(range(reference.count), key=lambda i: labels[i])
    for ordinal in range(CODE.max_symbols_per_entry):
        for i in order:
            if ordinal < counts[labels[i]]:
                group = per_entry[i][ordinal * 8:(ordinal + 1) * 8]
                selection.append({"entry": i, "pairs": [[a, b, c] for a, b, c, _ in group]})
                enrolled.append(pack(bit for *_, bit in group))
    commitment, secret = commit(bytes(enrolled), k=CODE.k, verifier_key=keys.verifier, secret=material["secret"])
    return {"selection": selection, "commitment": commitment, "secret": secret, "keys": keys, "pi": pi,
            "n": commitment.n, "enrolled": bytes(enrolled)}


def recover_scheme(scheme: Scheme, state: dict, reference, probe, match, model) -> bool:
    """True iff the probe releases the enrolled secret (gate not applied here)."""
    tau = np.zeros_like(model.tau) if scheme.bits == "zero" else model.tau
    observations = read_symbols(reference, state["selection"], probe, match, tau, state["pi"])
    values = bytes(byte for _, byte, _ in observations)
    erased = [p for p, (status, _, _) in enumerate(observations) if status != "observed"]
    eps = np.zeros(len(observations))
    observed = [p for p, (status, _, _) in enumerate(observations) if status == "observed"]
    if scheme.retention and observed:
        eps[observed] = model.byte_model.predict(np.vstack([observations[p][2] for p in observed]))
        erased = sorted(set(erased) | {p for p in observed if eps[p] > CODE.retain_threshold})
    result, _, _ = decode_gmd(values, erased, eps, state["commitment"], state["keys"].verifier, scheme.schedule)
    return bool(result is not None and result.accepted and result.secret == state["secret"])
