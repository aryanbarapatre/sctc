"""Protected route: three-impression enrollment and one-probe key recovery.

Enrollment (Algorithm 1 of the paper)
    union reference -> keyed entry labels -> stable bits per entry (Eq. C2)
    -> survival pi_e (Eq. S1) -> variable-length allocation: entries in
    decreasing pi_e, b_e = min(4, capacity_e), n = sum b_e <= 255, n >= 48
    -> code offset with shortened RS(n, k) (Eq. R3) -> sealed record.

Recovery (Algorithm 2)
    open record -> compare(reference, probe) -> gate (score >= 0.47 and
    >= 6 correspondences) -> read symbols, byte-error model, retention
    (Eq. D2) -> GMD decoding with keyed verification -> HKDF released key.
"""
from __future__ import annotations

from dataclasses import dataclass
import secrets as _secrets
import struct

import numpy as np

from sctc.coding.bits import candidate_number, entry_bits, pack
from sctc.coding.decoding import decode_gmd, probe_symbols
from sctc.coding.release import release_probability
from sctc.coding.rs import Commitment, commit
from sctc.config import CODE, DESCRIPTOR
from sctc.enrollment.union import FEATURES, EnrollmentError, UnionReference, build_union_reference
from sctc.keys import entry_label, final_key, key_material
from sctc.matching.matcher import compare
from sctc.model import Model
from sctc.record import RecordError, seal, unseal
from sctc.types import Template

_ENTRY = struct.Struct(">" + "d" * (5 + DESCRIPTOR.geometry_dim + len(FEATURES)) + "B")
PAYLOAD_VERSION = 1


@dataclass(frozen=True)
class SealedReference:
    """The part of the union reference that recovery needs (no envelope, no identifiers)."""
    template: Template
    observations: np.ndarray
    features: np.ndarray

    @property
    def count(self) -> int:
        return self.template.count


@dataclass(frozen=True)
class Enrollment:
    record: bytes
    final_key: bytes
    diagnostics: dict


@dataclass(frozen=True)
class Recovery:
    final_key: bytes | None
    accepted: bool
    stage: str
    score: float
    matched: int
    failure_reason: str | None
    values: bytes = b""
    erased: tuple = ()
    reasons: tuple = ()
    eps: tuple = ()
    attempts: int = 0
    extra_erasures: int = 0


def allocate(labels, capacity, pi, model: Model):
    """Variable-length allocation; returns (counts per label, predicted release probability)."""
    order = sorted(range(len(labels)), key=lambda i: (-pi[i], labels[i]))
    counts, total = {label: 0 for label in labels}, 0
    for i in order:
        take = min(CODE.max_symbols_per_entry, capacity[i], CODE.budget - total)
        if take <= 0:
            continue
        counts[labels[i]] = take
        total += take
    if total < CODE.min_symbols:
        raise EnrollmentError(f"symbol_allocation_failed:insufficient symbol capacity {total} < {CODE.min_symbols}")
    b = np.array([counts[label] for label in labels])
    return counts, release_probability(pi, b, model.law_a, model.law_eps, k=CODE.k, n=int(b.sum()))


def _payload(reference: UnionReference, selection, commitment: Commitment) -> bytes:
    t = reference.template
    out = bytearray(struct.pack(">BH", PAYLOAD_VERSION, reference.count))
    for e in range(reference.count):
        out += _ENTRY.pack(*t.points[e], t.angles[e], t.types[e], t.quality[e], *t.geometry[e],
                           *reference.features[e], int(reference.observations[e]))
    out += struct.pack(">HB", commitment.n, commitment.k)
    for symbol in selection:
        out += struct.pack(">B8H", symbol["entry"], *[c for _, _, c in symbol["pairs"]])
    return bytes(out) + commitment.helper + commitment.verifier


def _parse_payload(data: bytes):
    from sctc.coding.bits import PAIRS as pairs
    version, count = struct.unpack_from(">BH", data, 0)
    position = 3
    if version != PAYLOAD_VERSION or not 1 <= count <= 255:
        raise RecordError("invalid sealed payload")
    rows = []
    for _ in range(count):
        rows.append(_ENTRY.unpack_from(data, position))
        position += _ENTRY.size
    rows = np.array(rows, dtype=float)
    f0 = 5 + DESCRIPTOR.geometry_dim
    template = Template(rows[:, 0:2], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5:f0])
    reference = SealedReference(template, rows[:, -1].astype(int), rows[:, f0:f0 + len(FEATURES)])
    n, k = struct.unpack_from(">HB", data, position)
    position += 3
    selection = []
    for _ in range(n):
        values = struct.unpack_from(">B8H", data, position)
        position += 17
        if values[0] >= count or any(c >= len(pairs) for c in values[1:]):
            raise RecordError("invalid symbol address")
        selection.append({"entry": values[0], "pairs": [[*pairs[c], c] for c in values[1:]]})
    helper = data[position:position + n]
    verifier = data[position + n:position + n + 32]
    if position + n + 32 != len(data):
        raise RecordError("invalid sealed payload length")
    return reference, selection, Commitment(n, k, helper, verifier)


def enroll_reference(reference: UnionReference, app_key: bytes, app_id: str, model: Model, *,
                     salt: bytes | None = None, nonce: bytes | None = None, revocation_nonce: bytes | None = None,
                     secret: bytes | None = None) -> Enrollment:
    """Bind a fresh (or given) secret to a union reference.  Fixed random values are for tests only."""
    salt = _secrets.token_bytes(16) if salt is None else salt
    nonce = _secrets.token_bytes(12) if nonce is None else nonce
    revocation_nonce = _secrets.token_bytes(16) if revocation_nonce is None else revocation_nonce
    keys = key_material(app_key, salt, app_id)
    labels = [entry_label(keys.pair, e) for e in reference.entry_ids]
    lower, upper = reference.template.lower, reference.template.upper
    selected = [entry_bits(lower[i], upper[i], model.tau, keys.pair, salt, labels[i]) for i in range(reference.count)]
    capacity = [len(bits) // CODE.bits_per_symbol for bits in selected]
    pi = model.survival.predict(reference.features)
    counts, predicted = allocate(labels, capacity, pi, model)
    order = sorted(range(reference.count), key=lambda i: labels[i])
    selection, enrolled = [], bytearray()
    for ordinal in range(CODE.max_symbols_per_entry):
        for i in order:
            if ordinal < counts[labels[i]]:
                bits = selected[i][ordinal * 8:(ordinal + 1) * 8]
                selection.append({"entry": int(i), "pairs": [[b.a, b.b, b.candidate] for b in bits]})
                enrolled.append(pack(b.value for b in bits))
    for symbol in selection:
        if any(candidate_number(a, b) != c for a, b, c in symbol["pairs"]):
            raise RuntimeError("non-canonical pair address")
    commitment, secret_value = commit(bytes(enrolled), k=CODE.k, verifier_key=keys.verifier, secret=secret)
    record = seal(_payload(reference, selection, commitment), keys=keys, model_digest=model.digest, app_id=app_id,
                  salt=salt, nonce=nonce, revocation_nonce=revocation_nonce)
    diagnostics = {"labels": labels, "pi": pi, "capacity": capacity, "counts": counts, "n": commitment.n,
                   "predicted_success": predicted, "enrolled_symbols": bytes(enrolled), "selection": selection}
    return Enrollment(record, final_key(secret_value, revocation_nonce, app_id), diagnostics)


def open_record(record: bytes, app_key: bytes, app_id: str, model: Model):
    header, keys, payload = unseal(record, app_key=app_key, app_id=app_id, model_digest=model.digest)
    try:
        reference, selection, commitment = _parse_payload(payload)
    except (struct.error, ValueError) as exc:
        raise RecordError("invalid sealed payload") from exc
    return reference, selection, commitment, keys, header.revocation_nonce


def gate_passed(match) -> bool:
    return match.score >= CODE.gate and match.matched_count >= CODE.min_correspondences


def recover_with_match(parts, probe: Template, match, app_id: str, model: Model, *,
                       enforce_gate: bool = True) -> Recovery:
    """Symbols and decoding for a precomputed reference-to-probe match.

    ``enforce_gate=False`` serves only the code-only security measurement.
    """
    reference, selection, commitment, keys, revocation_nonce = parts
    if enforce_gate and not gate_passed(match):
        return Recovery(None, False, "matcher", float(match.score), int(match.matched_count), "matcher_gate_failed")
    pi = model.survival.predict(reference.features)
    symbols = probe_symbols(reference, selection, probe, match, model, pi)
    result, attempts, extra = decode_gmd(symbols.values, symbols.erased, symbols.eps, commitment, keys.verifier)
    if result is None or not result.accepted:
        reason = "decoder_budget_exceeded" if result is None else result.failure_reason
        return Recovery(None, False, "decoder", float(match.score), int(match.matched_count), reason, symbols.values,
                        symbols.erased, symbols.reasons, tuple(symbols.eps), attempts, 0)
    return Recovery(final_key(result.secret, revocation_nonce, app_id), True, "accepted", float(match.score),
                    int(match.matched_count), None, symbols.values, symbols.erased, symbols.reasons,
                    tuple(symbols.eps), attempts, extra)


def recover(probe: Template, record: bytes, app_key: bytes, app_id: str, model: Model) -> Recovery:
    """Authenticate and decrypt first, then compare, gate and decode."""
    try:
        parts = open_record(record, app_key, app_id, model)
    except (RecordError, ValueError) as exc:
        return Recovery(None, False, "record", 0.0, 0, str(exc))
    if not probe.valid:
        return Recovery(None, False, "probe", 0.0, 0, "invalid_probe_template")
    return recover_with_match(parts, probe, compare(parts[0].template, probe), app_id, model)


def enroll(templates, app_key: bytes, app_id: str, model: Model) -> Enrollment:
    """Three impression templates (with view envelopes) -> sealed record and released key."""
    return enroll_reference(build_union_reference(templates), app_key, app_id, model)
