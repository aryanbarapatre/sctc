"""Edition-aware admission of FVC Set B proxy databases and evaluation protocols.

Admission fails closed: the edition, database and split must resolve to a
known metadata row; every image must decode as greyscale with the
edition-specific dimensions; the grid must be exactly fingers 101-110 by
impressions 1-8; the dataset identity binds a deterministic digest of encoded
files and of decoded pixels.  Metadata are those published by the
competition organisers (Maio et al., FVC2000/2002/2004 reports).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

METADATA = {
    "FVC2000": {"DB1": (500.0, (300, 300), "low-cost optical"), "DB2": (500.0, (256, 364), "low-cost capacitive"),
                "DB3": (500.0, (448, 478), "optical"), "DB4": (500.0, (240, 320), "synthetic (SFinGe)")},
    "FVC2002": {"DB1": (500.0, (388, 374), "optical"), "DB2": (569.0, (296, 560), "optical"),
                "DB3": (500.0, (300, 300), "capacitive"), "DB4": (500.0, (288, 384), "synthetic (SFinGe)")},
    "FVC2004": {"DB1": (500.0, (640, 480), "optical"), "DB2": (500.0, (328, 364), "optical"),
                "DB3": (512.0, (300, 480), "thermal sweeping"), "DB4": (500.0, (288, 384), "synthetic (SFinGe)")},
}
FINGERS = tuple(range(101, 111))
IMPRESSIONS = tuple(range(1, 9))
ENROLLMENT_IMPRESSIONS = (1, 2, 3)
PROBE_IMPRESSIONS = (4, 5, 6, 7, 8)
LINKAGE_IMPRESSIONS = (4, 5, 6)


class AdmissionError(ValueError):
    """The directory does not match its declared edition-specific identity."""


@dataclass(frozen=True)
class Image_:
    finger: int
    impression: int
    path: Path
    encoded_sha256: str
    decoded_sha256: str

    @property
    def stem(self) -> str:
        return f"{self.finger}_{self.impression}"


@dataclass(frozen=True)
class Dataset:
    dataset_id: str
    edition: str
    database: str
    dpi: float
    size: tuple[int, int]
    sensor: str
    images: tuple[Image_, ...]
    encoded_digest: str
    decoded_digest: str

    def image(self, finger: int, impression: int) -> Image_:
        for item in self.images:
            if item.finger == finger and item.impression == impression:
                return item
        raise KeyError((finger, impression))

    def manifest(self) -> dict:
        return {"dataset_id": self.dataset_id, "edition": self.edition, "database": self.database,
                "dpi": self.dpi, "size": list(self.size), "sensor": self.sensor,
                "encoded_digest": self.encoded_digest, "decoded_digest": self.decoded_digest,
                "images": [{"stem": i.stem, "encoded_sha256": i.encoded_sha256,
                            "decoded_sha256": i.decoded_sha256} for i in self.images]}


def admit(directory: str | Path, edition: str) -> Dataset:
    root = Path(directory)
    match = re.fullmatch(r"DB([1-4])_B", root.name)
    if edition not in METADATA or match is None:
        raise AdmissionError(f"unrecognised edition/database: {edition}/{root.name}")
    database = f"DB{match.group(1)}"
    dpi, size, sensor = METADATA[edition][database]
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".tif", ".tiff", ".bmp", ".png"))
    found = {}
    for path in files:
        parsed = re.fullmatch(r"(\d{3})_(\d)", path.stem)
        if parsed is None:
            raise AdmissionError(f"malformed image name {path.name}")
        key = (int(parsed.group(1)), int(parsed.group(2)))
        if key in found:
            raise AdmissionError(f"duplicate image {path.name}")
        found[key] = path
    expected = {(f, i) for f in FINGERS for i in IMPRESSIONS}
    if set(found) != expected:
        raise AdmissionError(f"incomplete or extra finger/impression grid in {root}")
    images = []
    for (finger, impression) in sorted(found):
        path = found[(finger, impression)]
        raw = path.read_bytes()
        with Image.open(path) as handle:
            handle.load()
            grey = handle.convert("L") if handle.mode != "L" else handle
            if handle.mode not in ("L", "1", "P"):
                raise AdmissionError(f"unexpected image mode {handle.mode} in {path.name}")
            if grey.size != size:
                raise AdmissionError(f"{path.name} has size {grey.size}, expected {size} for {edition} {database}")
            pixels = np.asarray(grey, dtype=np.uint8)
        images.append(Image_(finger, impression, path, hashlib.sha256(raw).hexdigest(),
                             hashlib.sha256(pixels.tobytes() + json.dumps(list(pixels.shape)).encode()).hexdigest()))
    encoded = hashlib.sha256("\n".join(f"{i.stem}:{i.encoded_sha256}" for i in images).encode()).hexdigest()
    decoded = hashlib.sha256("\n".join(f"{i.stem}:{i.decoded_sha256}" for i in images).encode()).hexdigest()
    return Dataset(f"{edition}_{database}_B", edition, database, dpi, size, sensor, tuple(images), encoded, decoded)


def admit_all(data_root: str | Path) -> list[Dataset]:
    datasets = [admit(Path(data_root) / edition.lower() / f"DB{d}_B", edition)
                for edition in ("FVC2000", "FVC2002", "FVC2004") for d in range(1, 5)]
    digests = [d.decoded_digest for d in datasets]
    if len(set(digests)) != len(digests):
        raise AdmissionError("two admitted databases have identical decoded content")
    return datasets


def dense_pairs(dataset: Dataset) -> list[tuple[str, str, bool]]:
    """280 genuine pairs (i < j impressions) and 2,880 cross-finger impostor pairs."""
    pairs = []
    for finger in FINGERS:
        for a, b in combinations(IMPRESSIONS, 2):
            pairs.append((f"{finger}_{a}", f"{finger}_{b}", True))
    for left, right in combinations(FINGERS, 2):
        for a in IMPRESSIONS:
            for b in IMPRESSIONS:
                pairs.append((f"{left}_{a}", f"{right}_{b}", False))
    return pairs


def fvc_pairs(dataset: Dataset) -> list[tuple[str, str, bool]]:
    """FVC-style subset: the 280 genuine pairs and 45 first-impression impostor pairs."""
    genuine = [p for p in dense_pairs(dataset) if p[2]]
    impostor = [(f"{a}_1", f"{b}_1", False) for a, b in combinations(FINGERS, 2)]
    return genuine + impostor


def protected_trials(dataset: Dataset) -> list[tuple[int, str, bool]]:
    """Enroll impressions 1-3 of each finger; probe impressions 4-8 of every finger."""
    return [(enrolled, f"{probe}_{impression}", enrolled == probe)
            for enrolled in FINGERS for probe in FINGERS for impression in PROBE_IMPRESSIONS]
