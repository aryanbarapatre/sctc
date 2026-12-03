"""Shared paths, TEST-ONLY key material, template cache and serialisation helpers."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

SCTC_ROOT = Path(__file__).resolve().parents[1]
if str(SCTC_ROOT) not in sys.path:
    sys.path.insert(0, str(SCTC_ROOT))

from sctc import TEMPLATE_SCHEMA  # noqa: E402
from sctc.types import MatchResult, RigidTransform, Template  # noqa: E402

REPO_ROOT = SCTC_ROOT.parent
DATA_ROOT = Path(os.environ.get("SCTC_DATA", REPO_ROOT / "data"))
MINDTCT = Path(os.environ.get("SCTC_MINDTCT", REPO_ROOT / ".local" / "nbis" / "bin" / "mindtct.exe")).resolve()
BOZORTH3 = Path(os.environ.get("SCTC_BOZORTH3", REPO_ROOT / ".local" / "nbis" / "bin" / "bozorth3.exe")).resolve()
RESULTS = SCTC_ROOT / "results"
TEMPLATES = RESULTS / "templates"
APP_ID = "sctc-evaluation"
WORKERS = int(os.environ.get("SCTC_WORKERS", "14"))
DESIGN_EDITIONS = ("FVC2000", "FVC2002")
CONFIRMATION_EDITIONS = ("FVC2004",)
_TEST_DOMAIN = b"SCTC TEST-ONLY deterministic evaluation material"


def test_bytes(label: str, length: int, domain: bytes = _TEST_DOMAIN) -> bytes:
    """TEST-ONLY reproducible key material.  Never use for deployment."""
    out, counter = b"", 0
    while len(out) < length:
        out += hmac.new(domain, f"{label}|{counter}".encode(), hashlib.sha256).digest()
        counter += 1
    return out[:length]


def record_material(dataset_id: str, finger: int, purpose: str, domain: bytes = _TEST_DOMAIN) -> dict:
    stem = f"{dataset_id}|{finger}|{purpose}"
    return {"app_key": test_bytes(stem + "|key", 32, domain), "salt": test_bytes(stem + "|salt", 16, domain),
            "nonce": test_bytes(stem + "|nonce", 12, domain),
            "revocation_nonce": test_bytes(stem + "|revocation", 16, domain),
            "secret": test_bytes(stem + "|secret", 16, domain)}


# ----------------------------------------------------------------------------- template cache
_ARRAYS = ("points", "angles", "types", "quality", "geometry")


def template_to_bytes(template: Template) -> bytes:
    buffer = io.BytesIO()
    meta = json.dumps({"schema": TEMPLATE_SCHEMA, "source_dpi": float(template.source_dpi),
                       "failure_reason": template.failure_reason, "envelope": template.lower is not None})
    extra = {"lower": template.lower, "upper": template.upper} if template.lower is not None else {}
    np.savez_compressed(buffer, meta=np.array(meta), **{k: getattr(template, k) for k in _ARRAYS}, **extra)
    return buffer.getvalue()


def template_from_bytes(data: bytes) -> Template:
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
        if meta.get("schema") != TEMPLATE_SCHEMA:
            raise ValueError("invalid cached template")
        width = archive["geometry"].shape[1] if archive["geometry"].ndim == 2 else 48
        # Caches written before the topology block was removed hold 80 envelope columns; the first 48 are the
        # RCH components, identical to a 48-D build (quantiles are componentwise).
        extra = (archive["lower"][:, :width], archive["upper"][:, :width]) if meta["envelope"] else (None, None)
        return Template(*(archive[k] for k in _ARRAYS), meta["source_dpi"], meta["failure_reason"], *extra)


def template_path(dataset_id: str, stem: str, variant: str = "rch") -> Path:
    return TEMPLATES / variant / dataset_id / f"{stem}.npz"


_CACHE: dict = {}


def load_template(dataset_id: str, stem: str, variant: str = "rch") -> Template:
    key = (variant, dataset_id, stem)
    if key not in _CACHE:
        _CACHE[key] = template_from_bytes(template_path(dataset_id, stem, variant).read_bytes())
    return _CACHE[key]


# ----------------------------------------------------------------------------- matches and JSON
def match_to_dict(result: MatchResult) -> dict:
    return {"score": float(result.score), "pairs": np.asarray(result.correspondences, int).tolist(),
            "rotation": float(result.transform.rotation),
            "translation": [float(x) for x in result.transform.translation], "failure": result.failure_reason,
            "hypotheses": [{"score": float(h.score), "rotation": float(h.transform.rotation),
                            "translation": [float(x) for x in h.transform.translation],
                            "pairs": np.asarray(h.correspondences, int).tolist()} for h in result.hypotheses]}


def match_from_dict(value: dict) -> MatchResult:
    from sctc.types import Hypothesis
    pairs = np.asarray(value["pairs"], dtype=int).reshape(-1, 2)
    hypotheses = tuple(Hypothesis(h["score"], RigidTransform(h["rotation"], np.asarray(h["translation"])),
                                  np.asarray(h["pairs"], dtype=int).reshape(-1, 2), 0.0, 0.0)
                       for h in value.get("hypotheses", ()))
    return MatchResult(value["score"], pairs, RigidTransform(value["rotation"], np.asarray(value["translation"])),
                       failure_reason=value["failure"], hypotheses=hypotheses)


def _default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(f"not serialisable: {type(value)}")


def write_json(path: Path, value) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_default).encode()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def edition_of(dataset_id: str) -> str:
    return dataset_id.split("_")[0]
