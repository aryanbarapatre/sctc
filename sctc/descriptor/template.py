"""Template operator: selected minutiae -> per-minutia descriptors.

The descriptor of minutia i is its 48-D RCH moment (``sctc.descriptor.rch``).
Coordinates are rescaled to 500 dpi.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from sctc.config import DESCRIPTOR, MINUTIA
from sctc.descriptor.rch import minutia_moments
from sctc.minutiae import extract_minutiae, select_minutiae
from sctc.types import Template


def normalise_quality(values) -> np.ndarray:
    quality = np.asarray(values, dtype=float)
    if quality.size and float(np.nanmax(quality)) > 1.0:
        quality = quality / 100.0
    return np.clip(np.nan_to_num(quality, nan=0.0), 0.0, 1.0)


def build_template(records: np.ndarray, *, source_dpi: float = 500.0,
                   atom_radius: float = DESCRIPTOR.atom_radius) -> Template:
    """Template from MINDTCT records ``[x, y, theta, type, quality]``."""
    raw = np.asarray(records, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError("minutiae must have columns [x, y, theta, type, quality]")
    if source_dpi <= 0:
        raise ValueError("source_dpi must be positive")
    scale_quality = 100.0 if len(raw) and raw[:, 4].max() > 1 else 1.0
    filtered = select_minutiae(raw, min_quality=MINUTIA.min_quality * scale_quality,
                               dedup_radius=MINUTIA.dedup_radius * source_dpi / MINUTIA.target_dpi)
    scale = MINUTIA.target_dpi / source_dpi
    if len(filtered):
        points = filtered[:, :2] * scale
        angles = np.mod(filtered[:, 2], 2.0 * np.pi)
        quality = normalise_quality(filtered[:, 4])
        types = filtered[:, 3]
    else:
        points, angles, quality, types = np.empty((0, 2)), np.empty(0), np.empty(0), np.empty(0)
    failure = None
    if len(points) < MINUTIA.min_minutiae:
        failure = f"insufficient_minutiae:{len(points)}<{MINUTIA.min_minutiae}"
    geometry = minutia_moments(points, angles, quality, atom_radius=atom_radius)
    return Template(points, angles, types, quality, geometry, float(source_dpi), failure)


def extract(image: str | Path, *, mindtct: str, source_dpi: float = 500.0, envelope: bool = False,
            atom_radius: float = DESCRIPTOR.atom_radius) -> Template:
    """Image -> template; ``envelope=True`` adds the view envelope used at enrollment."""
    template = build_template(extract_minutiae(image, mindtct=mindtct, source_dpi=source_dpi),
                              source_dpi=source_dpi, atom_radius=atom_radius)
    if envelope:
        from sctc.descriptor.views import with_envelope
        template = with_envelope(template, atom_radius=atom_radius)
    return template
