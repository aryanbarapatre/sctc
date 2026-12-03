"""MINDTCT minutia extraction and quality-ordered selection.

MINDTCT (NIST Biometric Image Software) writes ``.xyt`` records
``x y theta quality`` and a detailed ``.min`` file with ridge-ending /
bifurcation types.  SCTC parses both, then selects minutiae:

1. order by decreasing quality (stable);
2. greedy de-duplication: drop a minutia within ``dedup_radius`` of an
   already accepted one;
3. keep minutiae with quality >= ``min_quality``; if fewer than
   ``preferred_minutiae`` remain, keep the best ``preferred_minutiae`` instead;
4. keep at most ``max_minutiae``.

Rows are ``[x, y, theta (radians), type, quality]`` with type 1 = ridge
ending, 2 = bifurcation, 0 = unknown.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from sctc.config import MINUTIA


def _theta_to_radians(theta: float, theta_units: str = "auto") -> float:
    if theta_units not in {"auto", "degrees", "radians"}:
        raise ValueError(f"unsupported theta_units: {theta_units}")
    if theta_units == "degrees" or (theta_units == "auto" and abs(theta) > 2 * math.pi):
        theta = math.radians(theta)
    return theta % (2 * math.pi)


def parse_xyt(path: str | Path, theta_units: str = "auto") -> np.ndarray:
    """Parse ``x y theta quality`` or ``x y theta type quality`` rows."""
    records = []
    for raw_line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        values = [float(p) for p in parts[:5]]
        x, y, theta = values[0], values[1], _theta_to_radians(values[2], theta_units)
        kind, quality = (values[3], values[4]) if len(values) >= 5 else (0.0, values[3])
        records.append([x, y, theta, kind, quality])
    return np.asarray(records, dtype=float) if records else np.empty((0, 5), dtype=float)


def add_types_from_min(xyt: np.ndarray, min_path: str | Path) -> np.ndarray:
    """Copy RIG/BIF types from the ``.min`` file (image y) onto ``.xyt`` rows (flipped y)."""
    arr = np.asarray(xyt, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError("expected rows [x, y, theta, type, quality]")
    path = Path(min_path)
    if not path.exists() or len(arr) == 0:
        return arr.copy()
    text = path.read_text(encoding="utf-8", errors="ignore")
    size = re.search(r"Image\s*\(w,h\)\s*\d+\s+(\d+)", text)
    if not size:
        return arr.copy()
    height = int(size.group(1))
    pattern = re.compile(r"^\s*\d+\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*\d+\s*:\s*[0-9.]+\s*:\s*(RIG|BIF)\s*:", re.MULTILINE)
    kinds = {(int(m.group(1)), height - int(m.group(2))): 1.0 if m.group(3) == "RIG" else 2.0
             for m in pattern.finditer(text)}
    out = arr.copy()
    for i, row in enumerate(out):
        out[i, 3] = kinds.get((int(round(row[0])), int(round(row[1]))), 0.0)
    return out


def select_minutiae(records: np.ndarray, *, min_quality: float, max_minutiae: int = MINUTIA.max_minutiae,
                    preferred_minutiae: int = MINUTIA.preferred_minutiae,
                    dedup_radius: float = MINUTIA.dedup_radius) -> np.ndarray:
    """Quality-ordered de-duplication and selection (steps 1-4 above)."""
    arr = np.asarray(records, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError("expected rows [x, y, theta, type, quality]")
    if max_minutiae <= 0 or preferred_minutiae < 0 or dedup_radius < 0:
        raise ValueError("invalid selection limits")
    if len(arr) == 0:
        return arr.copy()
    ranked = arr[np.argsort(arr[:, 4], kind="mergesort")[::-1]]
    accepted: list[np.ndarray] = []
    for row in ranked:
        if accepted:
            points = np.asarray([item[:2] for item in accepted], dtype=float)
            if np.any(np.linalg.norm(points - row[:2], axis=1) < dedup_radius):
                continue
        accepted.append(row)
    deduplicated = np.asarray(accepted, dtype=float)
    qualified = deduplicated[deduplicated[:, 4] >= min_quality]
    if len(qualified) < min(preferred_minutiae, len(deduplicated)):
        qualified = deduplicated[:max(preferred_minutiae, len(qualified))]
    return qualified[:max_minutiae].astype(float, copy=False)


def _run(mindtct: str, image: Path, out_base: Path) -> subprocess.CompletedProcess:
    if not mindtct or not Path(mindtct).is_absolute():
        raise ValueError("an explicit absolute MINDTCT path is required")
    return subprocess.run([mindtct, str(image), str(out_base)], capture_output=True, text=True, check=False)


def _as_jpeg(image: Path, directory: Path) -> Path:
    from PIL import Image
    converted = directory / f"{image.stem}_mindtct.jpg"
    with Image.open(image) as handle:
        handle.convert("L").save(converted, format="JPEG", quality=100, subsampling=0)
    return converted


def run_mindtct(image: str | Path, *, mindtct: str) -> np.ndarray:
    """All MINDTCT records of one image (unselected), types attached."""
    image = Path(image)
    if not image.exists():
        raise FileNotFoundError(image)
    with tempfile.TemporaryDirectory(prefix="sctc_mindtct_") as tmp:
        directory = Path(tmp)
        out_base = directory / "out"
        proc = _run(mindtct, image, out_base)
        text = f"{proc.stderr} {proc.stdout}".lower()
        if proc.returncode != 0 and ("image type unknown" in text or "not supported" in text):
            out_base = directory / "converted"
            proc = _run(mindtct, _as_jpeg(image, directory), out_base)
        if proc.returncode != 0:
            raise RuntimeError(f"MINDTCT failed with exit code {proc.returncode}")
        xyt = out_base.with_suffix(".xyt")
        if not xyt.exists():
            raise RuntimeError("MINDTCT produced no .xyt output")
        return add_types_from_min(parse_xyt(xyt), out_base.with_suffix(".min"))


def extract_minutiae(image: str | Path, *, mindtct: str, source_dpi: float = 500.0) -> np.ndarray:
    """MINDTCT records after the first selection pass (dedup radius scaled to the source resolution)."""
    return select_minutiae(run_mindtct(image, mindtct=mindtct), min_quality=MINUTIA.min_quality * 100.0,
                           dedup_radius=MINUTIA.dedup_radius * source_dpi / MINUTIA.target_dpi)
