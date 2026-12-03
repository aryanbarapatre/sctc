"""Key derivation and keyed identifiers.

All subkeys come from one application key K_app through HKDF-SHA-256
(RFC 5869; Krawczyk 2010):

    (K_enc, K_ver, K_pair) = HKDF(K_app, salt, info = D_keys || app_id)

* K_enc  -- AES-256-GCM key of the sealed record payload;
* K_ver  -- HMAC-SHA-256 key of the secret verifier;
* K_pair -- key of the keyed entry labels and the keyed bit-candidate order.

The released key is HKDF(secret, salt = revocation nonce, info = D_final || app_id),
so re-enrolling with a fresh revocation nonce revokes it.  Its 256-bit length
is not a claim of 256 bits of biometric entropy.

Every domain-separation string is read from ``DOMAINS`` at call time.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
from itertools import combinations

from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

import sctc


@dataclass(frozen=True)
class Domains:
    algorithm: str = sctc.ALGORITHM
    keys: bytes = b"SCTC keys sctc-1\x00"
    label: bytes = b"SCTC entry label sctc-1\x00"
    pair_order: bytes = b"SCTC bit-candidate order sctc-1\x00"
    verifier: bytes = b"SCTC secret verifier sctc-1\x00"
    final: bytes = b"SCTC released key sctc-1\x00"
    calibration_app: str = "sctc-calibration"
    subkeys: int = 4                 # number of 32-byte subkeys drawn from HKDF


DOMAINS = Domains()


@dataclass(frozen=True)
class KeySet:
    encryption: bytes
    verifier: bytes
    authentication: bytes            # retained for keyed checks outside the AEAD (unused by the record)
    pair: bytes


def key_material(app_key: bytes, salt: bytes, app_id: str) -> KeySet:
    if not isinstance(app_key, bytes) or len(app_key) < 16:
        raise ValueError("application key must contain at least 16 bytes")
    if not isinstance(app_id, str) or not 1 <= len(app_id.encode()) <= 4096:
        raise ValueError("invalid application identifier")
    material = HKDF(algorithm=SHA256(), length=32 * DOMAINS.subkeys, salt=salt,
                    info=DOMAINS.keys + app_id.encode()).derive(app_key)
    return KeySet(material[:32], material[32:64], material[64:96], material[96:128])


def entry_label(pair_key: bytes, internal_id: str) -> str:
    """Keyed label of an entry; records of one finger under different keys share no labels."""
    return hmac.new(pair_key, DOMAINS.label + internal_id.encode(), hashlib.sha256).hexdigest()[:32]


def final_key(secret: bytes, revocation_nonce: bytes, app_id: str) -> bytes:
    return HKDF(algorithm=SHA256(), length=32, salt=revocation_nonce,
                info=DOMAINS.final + app_id.encode()).derive(secret)


def secret_verifier(secret: bytes, verifier_key: bytes) -> bytes:
    if not verifier_key:
        raise ValueError("verifier key must not be empty")
    return hmac.new(verifier_key, DOMAINS.verifier + bytes(secret), hashlib.sha256).digest()


def candidate_order(pair_key: bytes, salt: bytes, label: str, dimension: int) -> list[tuple[int, int, int]]:
    """HMAC-SHA-256 permutation of all component pairs (a < b): list of (a, b, candidate number).

    Candidate c (the lexicographic index of (a, b)) is ranked by
    HMAC(K_pair, D_order || len(salt) || salt || len(label) || label || c).
    """
    if not pair_key or not salt:
        raise ValueError("pair key and salt must be non-empty")
    identity = label.encode("utf-8")
    prefix = DOMAINS.pair_order + len(salt).to_bytes(4, "big") + salt + len(identity).to_bytes(2, "big") + identity
    ranked = []
    for number, (a, b) in enumerate(combinations(range(dimension), 2)):
        digest = hmac.new(pair_key, prefix + number.to_bytes(4, "big"), hashlib.sha256).digest()
        ranked.append((digest, number, a, b))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [(a, b, number) for _, number, a, b in ranked]
