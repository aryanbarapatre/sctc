"""Runtime provenance bound into result bundles."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
PINNED = {"numpy": "2.3.5", "scipy": "1.16.3", "Pillow": "12.2.0", "cryptography": "49.0.0",
          "reedsolo": "1.7.0"}
MINDTCT_SHA256 = "3fb6447c46ebace2bfd741f643fa24b616ba7bb2bc436244b97543ed05d56213"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def source_manifest() -> dict[str, str]:
    """SHA-256 of every source file of the package (the bundled manifest when frozen)."""
    if getattr(sys, "frozen", False):
        return json.loads((PACKAGE_ROOT / "assets" / "source_manifest.json").read_text(encoding="utf-8"))
    files = sorted(p for p in PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    return {p.relative_to(PACKAGE_ROOT.parent).as_posix(): sha256_file(p) for p in files}


def runtime_identity(mindtct_path: str | Path | None = None, *, check_pins: bool = True) -> dict:
    packages = {name: metadata.version(name) for name in PINNED}
    if check_pins and packages != PINNED:
        raise RuntimeError(f"pinned dependency mismatch: {packages}")
    manifest = source_manifest()
    out = {"source_manifest_digest": hashlib.sha256(canonical(manifest)).hexdigest(), "packages": packages,
           "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine()}
    if mindtct_path is not None:
        out["mindtct_sha256"] = sha256_file(mindtct_path)
    return out
