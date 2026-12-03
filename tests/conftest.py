from pathlib import Path
import os
import sys

import pytest

SCTC_ROOT = Path(__file__).resolve().parents[1]
for path in (SCTC_ROOT, SCTC_ROOT / "experiments"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Optional local resources.  Tests that need them are skipped when absent, so the
# mathematical tests run without fingerprint images or MINDTCT.
MINDTCT = Path(os.environ.get("SCTC_MINDTCT", SCTC_ROOT.parent / ".local" / "nbis" / "bin" / "mindtct.exe"))
DATA = Path(os.environ.get("SCTC_DATA", SCTC_ROOT.parent / "data"))


@pytest.fixture(scope="session")
def mindtct():
    if not MINDTCT.is_file():
        pytest.skip("MINDTCT binary not available")
    return str(MINDTCT.resolve())


@pytest.fixture(scope="session")
def fvc2002_db1():
    root = DATA / "fvc2002" / "DB1_B"
    if not root.is_dir():
        pytest.skip("FVC2002 DB1_B images not available")
    return root
