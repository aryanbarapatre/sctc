"""Sealed binary record: authentication, binding, constant length, clean header."""
import numpy as np
import pytest

from sctc import RECORD_SCHEMA
from sctc.keys import key_material
from sctc.record import PAYLOAD_BYTES, Header, RecordError, record_length, seal, unseal

DIGEST = "ab" * 32


def _seal(payload=b"payload", app_key=b"k" * 32, app_id="app"):
    salt, nonce, revocation = b"s" * 16, b"n" * 12, b"r" * 16
    return seal(payload, keys=key_material(app_key, salt, app_id), model_digest=DIGEST, app_id=app_id, salt=salt,
                nonce=nonce, revocation_nonce=revocation)


def test_round_trip_and_constant_length():
    record = _seal(b"x" * 10)
    assert len(record) == record_length() == len(_seal(b"y" * 5000))
    header, _, payload = unseal(record, app_key=b"k" * 32, app_id="app", model_digest=DIGEST)
    assert payload == b"x" * 10 and header.schema == RECORD_SCHEMA


@pytest.mark.parametrize("mutation", ["wrong_key", "wrong_app", "wrong_model", "flip_header", "flip_cipher",
                                      "truncate", "extend", "garbage"])
def test_every_mutation_is_rejected(mutation):
    record = _seal()
    kwargs = dict(app_key=b"k" * 32, app_id="app", model_digest=DIGEST)
    if mutation == "wrong_key":
        kwargs["app_key"] = b"z" * 32
    elif mutation == "wrong_app":
        kwargs["app_id"] = "other"
    elif mutation == "wrong_model":
        kwargs["model_digest"] = "cd" * 32
    elif mutation == "flip_header":
        record = record[:-PAYLOAD_BYTES - 40] + bytes([record[-PAYLOAD_BYTES - 40] ^ 1]) + record[-PAYLOAD_BYTES - 39:]
    elif mutation == "flip_cipher":
        record = record[:-5] + bytes([record[-5] ^ 1]) + record[-4:]
    elif mutation == "truncate":
        record = record[:-1]
    elif mutation == "extend":
        record = record + b"\x00"
    else:
        record = b"SCTC" + bytes(np.random.default_rng(0).integers(0, 256, 300, dtype=np.uint8))
    with pytest.raises(RecordError):
        unseal(record, **kwargs)


def test_header_contains_only_key_management_fields():
    record = _seal(b"\x01\x02\x03secret-looking-payload")
    header, size = Header.decode(record)
    assert size == len(record) - PAYLOAD_BYTES - 16
    assert b"secret-looking-payload" not in record
    assert set(vars(header)) == {"schema", "algorithm", "model_digest", "app_digest", "salt", "nonce",
                                 "revocation_nonce"}


def test_payload_size_limit():
    with pytest.raises(ValueError):
        _seal(b"x" * PAYLOAD_BYTES)
