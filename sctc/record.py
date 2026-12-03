"""Sealed binary record.

Layout (all integers big-endian)::

    header  = MAGIC(4) | len(schema)(1) | schema | len(algorithm)(1) | algorithm
              | model digest(32) | SHA-256(app_id)(32) | salt(16) | nonce(12) | revocation nonce(16)
    record  = header | AES-256-GCM_{K_enc}(nonce, padded payload, associated data = header)

The payload is serialised by the caller, prefixed with its 4-byte length and
zero-padded to ``PAYLOAD_BYTES``, so every record of one schema has the same
length.  The header carries no biometric-derived value.  Authentication is
the AEAD tag alone (NIST SP 800-38D); any change to the header or the
ciphertext makes opening fail.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from sctc import RECORD_SCHEMA
from sctc import keys as _keys
from sctc.keys import KeySet, key_material

MAGIC = b"SCTC"
PAYLOAD_BYTES = 44_032              # 43 KiB; the largest payload (80 entries, n = 255) is 43,752 bytes
TAG_BYTES = 16


class RecordError(ValueError):
    """The record cannot be opened (malformed, wrong key, wrong application, tampered)."""


@dataclass(frozen=True)
class Header:
    schema: str
    algorithm: str
    model_digest: bytes
    app_digest: bytes
    salt: bytes
    nonce: bytes
    revocation_nonce: bytes

    def encode(self) -> bytes:
        schema, algorithm = self.schema.encode(), self.algorithm.encode()
        if len(schema) > 255 or len(algorithm) > 255:
            raise ValueError("identifier too long")
        return (MAGIC + bytes([len(schema)]) + schema + bytes([len(algorithm)]) + algorithm + self.model_digest
                + self.app_digest + self.salt + self.nonce + self.revocation_nonce)

    @classmethod
    def decode(cls, data: bytes) -> tuple["Header", int]:
        if data[:4] != MAGIC:
            raise RecordError("not an SCTC record")
        position = 4
        fields = []
        for _ in range(2):
            if position >= len(data):
                raise RecordError("truncated record header")
            size = data[position]
            fields.append(data[position + 1:position + 1 + size].decode("ascii", errors="strict"))
            position += 1 + size
        rest = data[position:position + 32 + 32 + 16 + 12 + 16]
        if len(rest) != 108:
            raise RecordError("truncated record header")
        header = cls(fields[0], fields[1], rest[:32], rest[32:64], rest[64:80], rest[80:92], rest[92:108])
        return header, position + 108


def app_digest(app_id: str) -> bytes:
    return hashlib.sha256(app_id.encode()).digest()


def seal(payload: bytes, *, keys: KeySet, model_digest: str, app_id: str, salt: bytes, nonce: bytes,
         revocation_nonce: bytes) -> bytes:
    if (len(salt), len(nonce), len(revocation_nonce)) != (16, 12, 16):
        raise ValueError("invalid random value lengths")
    if len(payload) + 4 > PAYLOAD_BYTES:
        raise ValueError("payload exceeds the fixed record size")
    header = Header(RECORD_SCHEMA, _keys.DOMAINS.algorithm, bytes.fromhex(model_digest), app_digest(app_id), salt, nonce,
                    revocation_nonce).encode()
    padded = len(payload).to_bytes(4, "big") + payload + bytes(PAYLOAD_BYTES - 4 - len(payload))
    return header + AESGCM(keys.encryption).encrypt(nonce, padded, header)


def record_length() -> int:
    return len(Header(RECORD_SCHEMA, _keys.DOMAINS.algorithm, bytes(32), bytes(32), bytes(16), bytes(12),
                      bytes(16)).encode()) + PAYLOAD_BYTES + TAG_BYTES


def unseal(record: bytes, *, app_key: bytes, app_id: str, model_digest: str) -> tuple[Header, KeySet, bytes]:
    """Authenticate and decrypt; returns (header, keys, payload).  Raises ``RecordError``."""
    if not isinstance(record, (bytes, bytearray)):
        raise RecordError("record must be bytes")
    record = bytes(record)
    try:
        header, size = Header.decode(record)
    except (UnicodeDecodeError, IndexError) as exc:
        raise RecordError("malformed record header") from exc
    if header.schema != RECORD_SCHEMA or header.algorithm != _keys.DOMAINS.algorithm:
        raise RecordError("unsupported record")
    if header.model_digest != bytes.fromhex(model_digest):
        raise RecordError("record bound to a different calibration model")
    if header.app_digest != app_digest(app_id):
        raise RecordError("application_domain_mismatch")
    if len(record) != size + PAYLOAD_BYTES + TAG_BYTES:
        raise RecordError("invalid record length")
    keys = key_material(app_key, header.salt, app_id)
    try:
        padded = AESGCM(keys.encryption).decrypt(header.nonce, record[size:], record[:size])
    except InvalidTag as exc:
        raise RecordError("record_authentication_failed") from exc
    length = int.from_bytes(padded[:4], "big")
    if length > PAYLOAD_BYTES - 4 or any(padded[4 + length:]):
        raise RecordError("invalid sealed payload")
    return header, keys, padded[4:4 + length]
