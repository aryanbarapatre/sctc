"""Edition-aware admission fails closed on dimension, grid and naming errors."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sctc.dataset import AdmissionError, admit, dense_pairs, fvc_pairs, protected_trials


def _write_grid(root: Path, size, *, skip=None, extra=None):
    root.mkdir(parents=True)
    for finger in range(101, 111):
        for impression in range(1, 9):
            if (finger, impression) == skip:
                continue
            Image.fromarray(np.full(size[::-1], finger % 255, dtype=np.uint8)).save(root / f"{finger}_{impression}.tif")
    if extra:
        Image.fromarray(np.zeros(size[::-1], dtype=np.uint8)).save(root / extra)


def test_admits_correct_edition(tmp_path):
    _write_grid(tmp_path / "DB2_B", (256, 364))
    dataset = admit(tmp_path / "DB2_B", "FVC2000")
    assert dataset.dataset_id == "FVC2000_DB2_B" and len(dataset.images) == 80


def test_rejects_wrong_edition_dimensions(tmp_path):
    _write_grid(tmp_path / "DB2_B", (256, 364))
    with pytest.raises(AdmissionError):
        admit(tmp_path / "DB2_B", "FVC2002")      # FVC2002 DB2 is 296 x 560


def test_rejects_incomplete_or_malformed_grid(tmp_path):
    _write_grid(tmp_path / "a" / "DB1_B", (300, 300), skip=(105, 3))
    with pytest.raises(AdmissionError):
        admit(tmp_path / "a" / "DB1_B", "FVC2000")
    _write_grid(tmp_path / "b" / "DB1_B", (300, 300), extra="bad-name.tif")
    with pytest.raises(AdmissionError):
        admit(tmp_path / "b" / "DB1_B", "FVC2000")
    with pytest.raises(AdmissionError):
        admit(tmp_path / "b" / "DB1_B", "FVC1999")


def test_protocol_sizes():
    dense = dense_pairs(None)
    assert sum(p[2] for p in dense) == 280 and sum(not p[2] for p in dense) == 2880
    fvc = fvc_pairs(None)
    assert sum(not p[2] for p in fvc) == 45
    trials = protected_trials(None)
    assert sum(t[2] for t in trials) == 50 and sum(not t[2] for t in trials) == 450
