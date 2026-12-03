"""Shortened Reed--Solomon code offset over GF(2^8).

A record with n symbols (48 <= n <= 255) uses the shortened RS(n, k) code
with primitive polynomial 0x11d, generator 2 and first consecutive root 0
(Reed and Solomon 1960; reedsolo implementation).  Binding a uniformly random
k-byte secret m to the enrolled symbol vector z uses the code offset of
Juels and Wattenberg (1999) / Dodis et al. (2004):

    c = RS_n(m),   h = z XOR c                                                (Eq. R3)

Recovery decodes z' XOR h with the probe erasure set; it succeeds iff
2e + s <= n - k (Eq. R1).  A keyed verifier HMAC(K_ver, D || m) accepts the
decoded candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
import hmac
import secrets

from sctc.keys import secret_verifier

N_MIN = 48
N_MAX = 255


def _codec(n: int, k: int):
    from reedsolo import RSCodec
    if not (N_MIN <= n <= N_MAX) or not 1 <= k < n:
        raise ValueError("unsupported shortened RS length")
    return RSCodec(n - k, nsize=255, fcr=0, prim=0x11d, generator=2, c_exp=8)


@dataclass(frozen=True)
class Commitment:
    n: int
    k: int
    helper: bytes
    verifier: bytes

    def __post_init__(self):
        if len(self.helper) != self.n or len(self.verifier) != 32 or not (N_MIN <= self.n <= N_MAX):
            raise ValueError("invalid commitment")


@dataclass(frozen=True)
class Decoded:
    secret: bytes | None
    accepted: bool
    corrected_errors: int | None
    failure_reason: str | None


def commit(symbols: bytes, *, k: int, verifier_key: bytes, secret: bytes | None = None) -> tuple[Commitment, bytes]:
    n = len(symbols)
    message = secrets.token_bytes(k) if secret is None else bytes(secret)
    if len(message) != k:
        raise ValueError("secret length must equal k")
    codeword = bytes(_codec(n, k).encode(message))
    if len(codeword) != n:
        raise RuntimeError("unexpected shortened codeword length")
    helper = bytes(a ^ b for a, b in zip(symbols, codeword))
    return Commitment(n, k, helper, secret_verifier(message, verifier_key)), message


def decode(symbols: bytes, commitment: Commitment, erasures, *, verifier_key: bytes) -> Decoded:
    n, k = commitment.n, commitment.k
    erasures = sorted(set(int(e) for e in erasures))
    if len(symbols) != n or any(not 0 <= e < n for e in erasures):
        raise ValueError("symbol vector and erasures must address the codeword")
    if len(erasures) > n - k:
        return Decoded(None, False, None, "decoder_budget_exceeded")
    received = bytes(a ^ b for a, b in zip(symbols, commitment.helper))
    from reedsolo import ReedSolomonError
    try:
        decoded, _, errata = _codec(n, k).decode(received, erase_pos=erasures)
    except (ReedSolomonError, ValueError, IndexError, ZeroDivisionError):
        return Decoded(None, False, None, "reed_solomon_decode_failed")
    candidate = bytes(decoded)
    errors = len(set(int(x) for x in errata).difference(erasures))
    if 2 * errors + len(erasures) > n - k or len(candidate) != k:
        return Decoded(None, False, errors, "decoder_budget_exceeded")
    if not hmac.compare_digest(secret_verifier(candidate, verifier_key), commitment.verifier):
        return Decoded(None, False, errors, "secret_verifier_mismatch")
    return Decoded(candidate, True, errors, None)
