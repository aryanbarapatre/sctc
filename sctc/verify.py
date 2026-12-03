"""Verification route: self-contained single-impression templates and one-to-one similarity.

Template file layout (big-endian)::

    MAGIC "SCTV" | len(schema)(1) | schema | len(algorithm)(1) | algorithm | source dpi (f8)
    | len(failure)(2) | failure reason (UTF-8, empty when valid) | N (u2)
    | N rows of (x, y, theta, type, quality, 48 descriptor components) as f8

A failed enrollment writes a ghost template (N = 0 with a failure reason);
every comparison involving it scores 0.
"""
from __future__ import annotations

import struct

import numpy as np

from sctc import ALGORITHM, TEMPLATE_SCHEMA
from sctc.config import DESCRIPTOR, MINUTIA
from sctc.matching.matcher import compare
from sctc.types import Template

MAGIC = b"SCTV"
_ROW = struct.Struct(">" + "d" * (5 + DESCRIPTOR.geometry_dim))
MAX_TEMPLATE_BYTES = 1_000_000


def encode_template(template: Template) -> bytes:
    schema, algorithm = TEMPLATE_SCHEMA.encode(), ALGORITHM.encode()
    failure = (template.failure_reason or "").encode()
    out = bytearray(MAGIC + bytes([len(schema)]) + schema + bytes([len(algorithm)]) + algorithm)
    out += struct.pack(">dH", float(template.source_dpi), len(failure)) + failure
    out += struct.pack(">H", template.count)
    for i in range(template.count):
        out += _ROW.pack(*template.points[i], template.angles[i], template.types[i], template.quality[i],
                         *template.geometry[i])
    return bytes(out)


def decode_template(data: bytes) -> Template:
    if len(data) > MAX_TEMPLATE_BYTES or data[:4] != MAGIC:
        raise ValueError("not an SCTC template")
    position = 4
    fields = []
    for _ in range(2):
        size = data[position]
        fields.append(data[position + 1:position + 1 + size].decode("ascii"))
        position += 1 + size
    if fields != [TEMPLATE_SCHEMA, ALGORITHM]:
        raise ValueError("unsupported template")
    dpi, failure_size = struct.unpack_from(">dH", data, position)
    position += 10
    failure = data[position:position + failure_size].decode("utf-8") or None
    position += failure_size
    (count,) = struct.unpack_from(">H", data, position)
    position += 2
    if count > MINUTIA.max_minutiae or len(data) != position + count * _ROW.size:
        raise ValueError("invalid template length")
    rows = np.array([_ROW.unpack_from(data, position + i * _ROW.size) for i in range(count)], dtype=float)
    rows = rows.reshape(count, _ROW.size // 8)
    if not np.isfinite(rows).all() or (count and ((rows[:, 4] < 0).any() or (rows[:, 4] > 1).any())):
        raise ValueError("invalid template values")
    return Template(rows[:, 0:2], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5:], float(dpi), failure)


def similarity(left: Template, right: Template) -> float:
    """Similarity in [0, 1]; 0 for any ghost template."""
    return float(compare(left, right).score)
